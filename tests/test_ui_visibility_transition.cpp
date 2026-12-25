/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/event_bridge/event_bridge.hpp"
#include "gui/gui_focus_state.hpp"
#include "gui/gui_manager.hpp"
#include "gui/panel_registry.hpp"
#include "licht_test_support.hpp"
#include "operator/ops/model_alignment_ops.hpp"
#include "p5_session_test_access.hpp"
#include "project/session_state.hpp"
#include "python/python_runtime.hpp"
#include "rendering/rendering_manager.hpp"
#include "scene/scene_manager.hpp"
#include "visualizer/visualizer_impl.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <glm/vec2.hpp>
#include <gtest/gtest.h>
#include <optional>
#include <string>
#include <utility>

namespace lfs::vis {
    namespace {
        struct TabPanel final : gui::IPanel {
            void draw(const gui::PanelDrawContext&) override {}
            // Only panels that draw themselves may float.
            gui::PanelRenderCapabilities renderCapabilities() const override { return {.direct = true}; }
        };
    } // namespace

    class UiVisibilityTransitionTest : public ::testing::Test {
    protected:
        float previous_dpi_ = 1.0f;
        void SetUp() override {
            previous_dpi_ = lfs::python::get_shared_dpi_scale();
            lfs::python::set_shared_dpi_scale(1.0f);
            if (const auto* previous = std::getenv("LFS_HOME"))
                previous_home_ = previous;
#ifdef _WIN32
            (void)_putenv_s("LFS_HOME", temporary_.path.string().c_str());
#else
            (void)setenv("LFS_HOME", temporary_.path.string().c_str(), 1);
#endif
            lfs::event::EventBridge::instance().clear_all();
        }

        void TearDown() override {
            lfs::python::set_shared_dpi_scale(previous_dpi_);
            lfs::event::EventBridge::instance().clear_all();
#ifdef _WIN32
            (void)_putenv_s("LFS_HOME", previous_home_ ? previous_home_->c_str() : "");
#else
            if (previous_home_)
                (void)setenv("LFS_HOME", previous_home_->c_str(), 1);
            else
                (void)unsetenv("LFS_HOME");
#endif
        }

        ViewerOptions projectOptions() const {
            ViewerOptions options;
            options.show_startup_overlay = false;
            options.project_lifecycle_settings_path = temporary_.path / "lifecycle.json";
            return options;
        }

        lfs::test::licht::TemporaryDirectory temporary_{"lfs-ui-visibility"};
        std::optional<std::string> previous_home_;
    };

    TEST_F(UiVisibilityTransitionTest,
           UiVisibilityWaitsForMatchingFrame) {
        VisualizerImpl viewer(projectOptions());
        auto* const gui = viewer.getGuiManager();
        ASSERT_NE(gui, nullptr);

        gui->ui_hidden_ = false;
        gui->viewport_layout_.pos = {20.0f, 30.0f};
        gui->viewport_layout_.size = {640.0f, 480.0f};
        gui->ui_visibility_resize_active_ = true;
        gui->ui_visibility_layout_committed_ = false;
        gui->ui_visibility_target_ready_ = true;
        gui->ui_visibility_target_hidden_ = true;
        viewer.screens().screen().setDockCollapsed(false, true);
        gui->ui_visibility_target_layout_.pos = {0.0f, 0.0f};
        gui->ui_visibility_target_layout_.size = {960.0f, 540.0f};

        gui->commitUiVisibilityTransitionIfFrameReady(false);
        EXPECT_FALSE(gui->ui_hidden_);
        EXPECT_TRUE(gui->panelAnimationVisibility().ui_visible);
        EXPECT_TRUE(viewer.screens().screen().dockCollapsed(false));
        EXPECT_EQ(gui->viewport_layout_.pos, glm::vec2(20.0f, 30.0f));
        EXPECT_EQ(gui->viewport_layout_.size, glm::vec2(640.0f, 480.0f));
        EXPECT_TRUE(gui->ui_visibility_target_ready_);
        EXPECT_FALSE(gui->ui_visibility_layout_committed_);

        gui->commitUiVisibilityTransitionIfFrameReady(true);
        EXPECT_TRUE(gui->ui_hidden_);
        EXPECT_FALSE(gui->panelAnimationVisibility().ui_visible);
        EXPECT_TRUE(viewer.screens().screen().dockCollapsed(false));
        EXPECT_FALSE(viewer.screens().screen().dockCollapsed(true));
        EXPECT_EQ(gui->viewport_layout_.pos, glm::vec2(0.0f, 0.0f));
        EXPECT_EQ(gui->viewport_layout_.size, glm::vec2(960.0f, 540.0f));
        EXPECT_FALSE(gui->ui_visibility_target_ready_);
        EXPECT_TRUE(gui->ui_visibility_layout_committed_);

        // With the chrome hidden, only active point picking should request a
        // new frame for passive mouse motion over this part of the viewport.
        auto& scene = viewer.getSceneManager()->getScene();
        scene.addSplat("Fixed", lfs::test::licht::make_splat(3));
        scene.addSplat("Moving", lfs::test::licht::make_splat(3));
        const glm::vec2 point(240.0f, 260.0f);
        EXPECT_FALSE(gui->passiveMouseMoveNeedsRender(point.x, point.y));
        op::ModelAlignmentOperator alignment;
        ASSERT_TRUE(alignment.begin(viewer.getViewport(), scene, *scene.getNode("Fixed"), *scene.getNode("Moving")));
        EXPECT_TRUE(gui->passiveMouseMoveNeedsRender(point.x, point.y));
        // The last frame may still report that a dock panel owns the pointer.
        auto& focus = gui::guiFocusState();
        const bool previous_capture = focus.want_capture_mouse;
        focus.want_capture_mouse = true;
        EXPECT_TRUE(gui->passiveMouseMoveNeedsRender(point.x, point.y));
        focus.want_capture_mouse = previous_capture;
        constexpr glm::vec2 outside(1200.0f, 260.0f);
        EXPECT_FALSE(gui->passiveMouseMoveNeedsRender(outside.x, outside.y));
        gui->drawn_pointer_in_viewport_ = true;
        EXPECT_TRUE(gui->passiveMouseMoveNeedsRender(outside.x, outside.y));
        gui->drawn_pointer_in_viewport_ = false;
        EXPECT_FALSE(gui->passiveMouseMoveNeedsRender(outside.x, outside.y));
        alignment.setPreview(glm::mat4(1.0f));
        EXPECT_FALSE(gui->passiveMouseMoveNeedsRender(point.x, point.y));
        alignment.end();
        EXPECT_FALSE(gui->passiveMouseMoveNeedsRender(point.x, point.y));

        gui->ui_visibility_resize_active_ = true;
        gui->ui_visibility_layout_committed_ = false;
        gui->ui_visibility_target_ready_ = true;
        gui->ui_visibility_target_hidden_ = false;
        gui->ui_visibility_target_layout_.pos = {20.0f, 30.0f};
        gui->ui_visibility_target_layout_.size = {640.0f, 480.0f};

        gui->commitUiVisibilityTransitionIfFrameReady(false);
        EXPECT_TRUE(gui->ui_hidden_);
        EXPECT_EQ(gui->viewport_layout_.pos, glm::vec2(0.0f, 0.0f));
        EXPECT_EQ(gui->viewport_layout_.size, glm::vec2(960.0f, 540.0f));

        gui->commitUiVisibilityTransitionIfFrameReady(true);
        EXPECT_FALSE(gui->ui_hidden_);
        EXPECT_TRUE(gui->panelAnimationVisibility().ui_visible);
        EXPECT_TRUE(viewer.screens().screen().dockCollapsed(false));
        EXPECT_EQ(gui->viewport_layout_.pos, glm::vec2(20.0f, 30.0f));
        EXPECT_EQ(gui->viewport_layout_.size, glm::vec2(640.0f, 480.0f));
    }

    TEST_F(UiVisibilityTransitionTest,
           UiVisibilityTimeoutCommitsRequestedLayout) {
        VisualizerImpl viewer(projectOptions());
        auto* const gui = viewer.getGuiManager();
        ASSERT_NE(gui, nullptr);
        auto* const rendering = viewer.getRenderingManager();
        ASSERT_NE(rendering, nullptr);

        gui->ui_hidden_ = false;
        gui->viewport_layout_.pos = {25.0f, 35.0f};
        gui->viewport_layout_.size = {640.0f, 480.0f};
        gui->ui_visibility_resize_active_ = true;
        gui->ui_visibility_layout_committed_ = false;
        gui->ui_visibility_target_ready_ = true;
        gui->ui_visibility_target_hidden_ = true;
        gui->ui_visibility_target_layout_.pos = {0.0f, 0.0f};
        gui->ui_visibility_target_layout_.size = {960.0f, 540.0f};
        gui->ui_visibility_deadline_ =
            std::chrono::steady_clock::now() - std::chrono::milliseconds(1);
        rendering->setViewportResizeActive(
            true, ViewportResizeRenderPolicy::FullResolution);

        gui->updateInteractiveTransitionGuard();

        EXPECT_TRUE(gui->ui_hidden_);
        EXPECT_EQ(gui->viewport_layout_.pos, glm::vec2(0.0f, 0.0f));
        EXPECT_EQ(gui->viewport_layout_.size, glm::vec2(960.0f, 540.0f));
        EXPECT_FALSE(gui->ui_visibility_target_ready_);
        EXPECT_FALSE(gui->ui_visibility_resize_active_);
        EXPECT_FALSE(gui->ui_visibility_layout_committed_);
        // Ending an active resize deliberately enters the short settle/debounce
        // phase before the full viewport refresh is considered complete.
        EXPECT_TRUE(rendering->isViewportResizeDeferring());
        EXPECT_TRUE(rendering->hasPendingViewportResizeSettle());
    }

    TEST_F(UiVisibilityTransitionTest, RevealingATabOpensItsDockAndIgnoresFloatingPanels) {
        VisualizerImpl viewer(projectOptions());
        auto* const manager = viewer.getGuiManager();
        ASSERT_NE(manager, nullptr);
        auto& registry = gui::PanelRegistry::instance();
        const std::string id = "test.reveal_tab";
        gui::PanelInfo info;
        info.panel = std::make_shared<TabPanel>();
        info.id = id;
        info.label = "Reveal Tab";
        info.space = gui::PanelSpace::MainPanelTab;
        ASSERT_TRUE(registry.register_panel(std::move(info)));

        const auto collapsed = [&] { return viewer.screens().screen().dockCollapsed(true); };
        const auto collapse = [&] {
            viewer.screens().edit([](screen::Screen& screen) { screen.setDockCollapsed(true, true); });
        };
        collapse();
        ASSERT_TRUE(collapsed());
        manager->focusMainPanelTab("missing.panel");
        EXPECT_TRUE(collapsed());
        manager->focusMainPanelTab(id);
        EXPECT_FALSE(collapsed());

        collapse();
        ASSERT_TRUE(registry.set_panel_space(id, gui::PanelSpace::Floating));
        manager->focusMainPanelTab(id);
        EXPECT_TRUE(collapsed());
        registry.unregister_panel(id);
    }

    TEST_F(UiVisibilityTransitionTest, SideDockCollapseRoundTripsWithoutReplacingPreferredWidths) {
        using namespace lfs::vis::project;
        using lfs::test::licht::json_root;
        using lfs::test::licht::require_result;
        VisualizerImpl viewer(projectOptions());
        P5SessionCaptureTestAccess::initializeInputController(viewer);
        auto& screen = viewer.screens().screen();
        const auto geometry = screen.save()["layout"];
        screen.setDockCollapsed(false, true);
        screen.setDockCollapsed(true, true);
        std::vector<CameraBookmarkProjectState> bookmarks;
        auto captured = require_result(captureGuiSession(viewer, {}, bookmarks));
        auto gui = json_root(captured.gui_layout.dom());
        auto& spaces = gui["layouts"][0]["areas"][0]["spaces"];
        for (const auto& space : spaces) {
            if (space["type"] == "screen" || space["type"] == "fixed_arrangement") {
                EXPECT_EQ(space["opaque_payload"]["left_dock_collapsed"], true);
                EXPECT_EQ(space["opaque_payload"]["right_dock_collapsed"], true);
            }
        }
        viewer.screens().resetToDefault();
        applyGuiSession(viewer, require_result(prepareGuiSessionRestore(captured)), bookmarks);
        EXPECT_TRUE(viewer.screens().screen().dockCollapsed(false));
        EXPECT_TRUE(viewer.screens().screen().dockCollapsed(true));
        EXPECT_EQ(viewer.screens().screen().save()["layout"], geometry);
        // Fixed-layout files written before dock controls default to both sides open.
        for (auto it = spaces.begin(); it != spaces.end();) {
            if ((*it)["type"] == "screen") {
                it = spaces.erase(it);
            } else {
                if ((*it)["type"] == "fixed_arrangement") {
                    (*it)["opaque_payload"].erase("left_dock_collapsed");
                    (*it)["opaque_payload"].erase("right_dock_collapsed");
                }
                ++it;
            }
        }
        captured.gui_layout = require_result(lfs::io::project::GuiLayoutChapter::parse(gui.dump()));
        applyGuiSession(viewer, require_result(prepareGuiSessionRestore(captured)), bookmarks);
        EXPECT_FALSE(viewer.screens().screen().dockCollapsed(false));
        EXPECT_FALSE(viewer.screens().screen().dockCollapsed(true));
    }

    TEST_F(UiVisibilityTransitionTest, UiVisibilityFinishesWithoutWaitingForFullscreenGuard) {
        VisualizerImpl viewer(projectOptions());
        auto* const gui = viewer.getGuiManager();
        ASSERT_NE(gui, nullptr);

        gui->interactive_transition_guard_until_ =
            std::chrono::steady_clock::now() + std::chrono::seconds(3);
        const auto fullscreen_deadline = gui->interactive_transition_guard_until_;
        gui->ui_visibility_deadline_ =
            std::chrono::steady_clock::now() + std::chrono::seconds(1);
        gui->ui_visibility_resize_active_ = true;
        gui->ui_visibility_layout_committed_ = true;

        gui->updateInteractiveTransitionGuard();

        EXPECT_FALSE(gui->ui_visibility_resize_active_);
        EXPECT_FALSE(gui->ui_visibility_layout_committed_);
        EXPECT_EQ(gui->interactive_transition_guard_until_, fullscreen_deadline);
    }

    TEST_F(UiVisibilityTransitionTest, UiVisibilityRequestsFreshFrameWithoutCooldown) {
        VisualizerImpl viewer(projectOptions());
        auto* const gui = viewer.getGuiManager();
        auto* const rendering = viewer.getRenderingManager();
        ASSERT_NE(gui, nullptr);
        ASSERT_NE(rendering, nullptr);

        gui->last_ui_layout_work_pos_ = {0.0f, 30.0f};
        gui->last_ui_layout_work_size_ = {960.0f, 510.0f};
        gui->requestUiVisibilityToggle();
        gui->updateUiVisibilityTransition();

        EXPECT_FALSE(gui->ui_toggle_pending_);
        EXPECT_TRUE(gui->ui_visibility_target_ready_);
        EXPECT_TRUE(gui->ui_visibility_resize_active_);
        EXPECT_EQ(gui->interactive_transition_guard_until_,
                  std::chrono::steady_clock::time_point{});
        EXPECT_NE(rendering->pendingDirtyMask() & DirtyFlag::VIEWPORT, 0);
        const auto plan = rendering->frameDemandLedger().plan(std::chrono::steady_clock::now());
        EXPECT_NE(plan.render_views, 0);
        EXPECT_NE(std::find(plan.details.begin(), plan.details.end(), "ui_visibility"), plan.details.end());

        // A second request must run as soon as the matching frame completes,
        // rather than waiting 750 ms (or three seconds during training).
        gui->commitUiVisibilityTransitionIfFrameReady(true);
        gui->updateInteractiveTransitionGuard();
        gui->requestUiVisibilityToggle();
        gui->updateUiVisibilityTransition();
        EXPECT_FALSE(gui->ui_toggle_pending_);
        EXPECT_FALSE(gui->ui_visibility_target_hidden_);
        EXPECT_TRUE(gui->ui_visibility_target_ready_);
        // Resizing the outer UI preserves the relative widths chosen for the editors.
        auto& screen = viewer.screens().screen();
        const auto preferred = screen.save()["layout"];
        screen.setDockCollapsed(true, true);
        const auto closed = screen.solve({0, 0, 900, 600}, {});
        screen.setDockCollapsed(true, false);
        const auto opened = screen.solve({0, 0, 900, 600}, {});
        ASSERT_TRUE(closed.find(screen.activeView()) && opened.find(screen.activeView()));
        EXPECT_GT(closed.find(screen.activeView())->rect.w, opened.find(screen.activeView())->rect.w);
        EXPECT_EQ(screen.save()["layout"], preferred);
    }

} // namespace lfs::vis
