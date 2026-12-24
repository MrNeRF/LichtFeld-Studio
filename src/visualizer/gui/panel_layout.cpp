/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/panel_layout.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "gui/gui_focus_state.hpp"
#include "gui/panels/python_console_panel.hpp"
#include "python/python_runtime.hpp"
#include "visualizer/app_store.hpp"
#include "visualizer/preferences.hpp"
#include "visualizer_impl.hpp"
#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>

namespace lfs::vis::gui {
    namespace {
        // A drag started elsewhere must keep its pointer through the release frame.
        bool bottomDockResizeHovered(const DockHorizontalLayout& layout, const PanelInputState& input,
                                     const float edge, const float dpi) {
            return layout.containsResizePointer(input.mouse_x, input.mouse_y, edge, dpi) &&
                   (input.mouse_clicked[0] ||
                    (!std::ranges::any_of(input.mouse_down, std::identity{}) &&
                     !std::ranges::any_of(input.mouse_released, std::identity{})));
        }
    } // namespace

    PanelLayoutManager::PanelLayoutManager() = default;

    void PanelLayoutManager::setBottomDockActiveTab(const std::string& id) {
        if (bottom_dock_active_tab_id_ == id)
            return;
        bottom_dock_active_tab_id_ = id;
        lfs::vis::publish_viewport_toolbar_generation();
        lfs::python::request_redraw();
    }

    bool PanelLayoutManager::leftDockResizeHovered(const LeftDockLayout& layout, const PanelInputState& input,
                                                   const float top, const float height) {
        return layout.containsResizePointer(input.mouse_x, input.mouse_y, top, height) &&
               !PanelRegistry::instance().isPositionOverFloatingPanel(
                   input.mouse_x, input.mouse_y, {}, /*include_fill_viewport=*/false);
    }

    void PanelLayoutManager::setShowSequencer(const bool visible) {
        if (show_sequencer_ == visible)
            return;
        show_sequencer_ = visible;
        lfs::vis::publish_viewport_toolbar_generation();
    }

    void PanelLayoutManager::loadState() {
        LayoutState state;
        state.load();
        const auto config_dir = LayoutState::getConfigDir();
        if (!config_dir.empty() && lfs::core::native_fs::exists(config_dir / "layout.json")) {
            auto migrated = captureProjectState();
            migrated.right_panel_width = state.right_panel_width;
            migrated.scene_panel_ratio = state.scene_panel_ratio;
            migrated.python_console_width = state.python_console_width;
            migrated.bottom_dock_height = state.bottom_dock_height;
            migrated.left_dock_width = state.left_dock_width;
            migrated.show_sequencer = state.show_sequencer;
            applyProjectState(migrated);
        } else {
            setShowSequencer(false);
        }
        // Startup defaults seed an empty workspace only. Loading a .licht
        // subsequently applies its GUIL state through applyProjectState().
        const auto defaults = nlohmann::json::parse(UserPreferences::instance().sidebarDefaults());
        auto initial = captureProjectState();
        initial.right_panel_width = defaults.value("right_panel_width", initial.right_panel_width);
        initial.scene_panel_ratio = defaults.value("scene_panel_ratio", initial.scene_panel_ratio);
        initial.active_tab_id = defaults.value("active_tab", initial.active_tab_id);
        applyProjectState(initial);
        previous_bottom_docked_ids_.clear();
        bottom_dock_sync_seeded_ = false;
    }

    PanelLayoutProjectState
    PanelLayoutManager::captureProjectState() const {
        return {
            .right_panel_width = right_panel_preferred_width_,
            .scene_panel_ratio = scene_panel_ratio_,
            .python_console_width = python_console_width_,
            .bottom_dock_height = bottom_dock_height_,
            .left_dock_width = left_dock_preferred_width_,
            .left_dock_collapsed = left_dock_collapsed_,
            .right_dock_collapsed = right_dock_collapsed_,
            .bottom_dock_collapsed = bottom_dock_collapsed_,
            .bottom_dock_extend_left = bottom_dock_extend_left_,
            .bottom_dock_extend_right = bottom_dock_extend_right_,
            .show_sequencer = show_sequencer_,
            .active_tab_id = active_tab_id_,
            .bottom_dock_active_tab_id = bottom_dock_active_tab_id_,
            .tab_scroll_offset = tab_scroll_offset_,
        };
    }

    void PanelLayoutManager::applyProjectState(
        const PanelLayoutProjectState& state) {
        if (std::isfinite(state.right_panel_width) &&
            state.right_panel_width > 0.0f)
            right_panel_width_ = right_panel_preferred_width_ = state.right_panel_width;
        if (std::isfinite(state.scene_panel_ratio))
            scene_panel_ratio_ =
                std::clamp(state.scene_panel_ratio, 0.01f, 0.99f);
        if (std::isfinite(state.python_console_width))
            python_console_width_ = state.python_console_width;
        if (std::isfinite(state.bottom_dock_height) &&
            state.bottom_dock_height > 0.0f)
            bottom_dock_height_ = state.bottom_dock_height;
        if (std::isfinite(state.left_dock_width) &&
            state.left_dock_width > 0.0f)
            left_dock_width_ = left_dock_preferred_width_ = state.left_dock_width;
        setSideDockCollapsed(lfs::core::SideDock::Left, state.left_dock_collapsed);
        setSideDockCollapsed(lfs::core::SideDock::Right, state.right_dock_collapsed);
        setSideDockCollapsed(lfs::core::SideDock::Bottom, state.bottom_dock_collapsed);
        bottom_dock_extend_left_ = state.bottom_dock_extend_left;
        bottom_dock_extend_right_ = state.bottom_dock_extend_right;
        setShowSequencer(state.show_sequencer);
        active_tab_id_ = state.active_tab_id;
        setBottomDockActiveTab(state.bottom_dock_active_tab_id);
        previous_bottom_docked_ids_.clear();
        bottom_dock_sync_seeded_ = false;
        tab_scroll_offset_ = std::isfinite(state.tab_scroll_offset)
                                 ? std::max(0.0f, state.tab_scroll_offset)
                                 : 0.0f;
    }

    void PanelLayoutManager::setSideDockCollapsed(const lfs::core::SideDock side, const bool collapsed) {
        if (side == lfs::core::SideDock::Bottom) {
            const bool was_collapsed = bottom_dock_collapsed_;
            bottom_dock_collapsed_ = collapsed;
            bottom_dock_hovering_edge_ = bottom_dock_resizing_ = false;
            if (collapsed && !was_collapsed) {
                bottom_dock_animating_ = false;
                // Release keyboard/pointer capture held by any bottom-dock panel before hiding it.
                auto& reg = PanelRegistry::instance();
                for (const auto& id : reg.get_panel_names(PanelSpace::BottomDock)) {
                    if (auto panel = reg.get_panel_instance(id))
                        panel->suspendInput();
                }
                guiFocusState().want_capture_keyboard = false;
                guiFocusState().want_text_input = false;
            }
            return;
        }
        const bool right = side == lfs::core::SideDock::Right;
        (right ? right_dock_collapsed_ : left_dock_collapsed_) = collapsed;
        if (right) {
            python_console_resizing_ = python_console_hovering_edge_ = false;
        } else {
            left_dock_resizing_ = left_dock_hovering_edge_ = false;
            if (collapsed)
                left_dock_visible_ = false;
        }
    }

    void PanelLayoutManager::setBottomDockHeight(const float height, const int animate_ms) {
        if (!std::isfinite(height) || height <= 0.0f)
            return;
        const float target = std::max(BOTTOM_DOCK_MIN_HEIGHT, height);
        if (animate_ms <= 0 || std::abs(target - bottom_dock_height_) < 0.5f) {
            bottom_dock_height_ = target;
            bottom_dock_animating_ = false;
            lfs::python::request_redraw();
            return;
        }
        bottom_dock_anim_start_h_ = bottom_dock_height_;
        bottom_dock_anim_target_h_ = target;
        bottom_dock_anim_duration_ms_ = std::clamp(animate_ms, 1, 2000);
        bottom_dock_anim_start_tp_ = std::chrono::steady_clock::now();
        bottom_dock_animating_ = true;
        lfs::python::request_redraw();
    }

    bool PanelLayoutManager::tickBottomDockAnimation() {
        if (!bottom_dock_animating_)
            return false;
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - bottom_dock_anim_start_tp_)
                .count();
        const double t = std::clamp(elapsed_ms / double(std::max(1, bottom_dock_anim_duration_ms_)), 0.0, 1.0);
        const double inv = 1.0 - t;
        const double eased = 1.0 - inv * inv * inv; // cubic ease-out
        bottom_dock_height_ = static_cast<float>(
            bottom_dock_anim_start_h_ + (bottom_dock_anim_target_h_ - bottom_dock_anim_start_h_) * eased);
        if (t >= 1.0) {
            bottom_dock_height_ = bottom_dock_anim_target_h_;
            bottom_dock_animating_ = false;
        }
        return true;
    }

    void PanelLayoutManager::setLeftDockWidth(const float width) {
        if (std::isfinite(width) && width > 0.0f)
            left_dock_width_ = left_dock_preferred_width_ = width;
    }

    bool PanelLayoutManager::syncActiveTab(const std::vector<PanelSummary>& main_tabs,
                                           std::string& focus_panel_name) {
        const std::string prev_tab = active_tab_id_;

        if (!focus_panel_name.empty()) {
            const auto focused_tab = std::find_if(
                main_tabs.begin(), main_tabs.end(), [&](const PanelSummary& tab) {
                    return focus_panel_name == tab.label || focus_panel_name == tab.id;
                });
            if (focused_tab != main_tabs.end()) {
                active_tab_id_ = focused_tab->id;
                focus_panel_name.clear();
            }
        }

        const bool active_valid = std::any_of(
            main_tabs.begin(), main_tabs.end(), [&](const PanelSummary& tab) {
                return tab.id == active_tab_id_;
            });
        if (!active_valid)
            active_tab_id_ = main_tabs.empty() ? std::string{} : main_tabs.front().id;

        if (active_tab_id_ == prev_tab)
            return false;

        tab_scroll_offset_ = 0.0f;
        return true;
    }

    void PanelLayoutManager::renderRightPanel(const UIContext& ctx, const PanelDrawContext& draw_ctx,
                                              bool show_main_panel, bool ui_hidden,
                                              std::unordered_map<std::string, bool>& window_states,
                                              std::string& focus_panel_name,
                                              const PanelInputState& input,
                                              const ScreenState& screen,
                                              const RightPanelRenderDemand demand) {
        LOG_TIMER("gui_render.panel_layout.renderRightPanel");
        cursor_request_ = CursorRequest::None;

        if (!show_main_panel || ui_hidden || screen.work_size.x <= 0 || screen.work_size.y <= 0) {
            python_console_hovering_edge_ = false;
            python_console_resizing_ = false;
            return;
        }

        const float dpi = lfs::python::get_shared_dpi_scale();
        const float panel_h = computeSideDockHeight(lfs::core::SideDock::Right, show_main_panel, ui_hidden, screen);
        const float bottom_dock_h = computeBottomDockReservedHeight(show_main_panel, ui_hidden, screen);
        const float max_w = maxRightPanelWidth(show_main_panel, ui_hidden, screen);
        const float min_w = std::min(RIGHT_PANEL_MIN_VISIBLE_WIDTH * dpi, max_w);

        if (!right_dock_collapsed_)
            right_panel_width_ = std::clamp(right_panel_preferred_width_, min_w, max_w);

        auto& reg = PanelRegistry::instance();
        const bool float_blocks_right_panel =
            reg.isPositionOverFloatingPanel(input.mouse_x, input.mouse_y, {}, /*include_fill_viewport=*/false);
        const auto mask_mouse_input = [&](const PanelInputState& src) {
            PanelInputState masked = src;
            masked.mouse_x = -1.0e9f;
            masked.mouse_y = -1.0e9f;
            for (auto& v : masked.mouse_clicked)
                v = false;
            for (auto& v : masked.mouse_released)
                v = false;
            for (auto& v : masked.mouse_down)
                v = false;
            masked.mouse_wheel = 0.0f;
            masked.mouse_wheel_x = 0.0f;
            masked.mouse_button_events.clear();
            return masked;
        };
        PanelInputState masked_panel_input =
            float_blocks_right_panel ? mask_mouse_input(input) : input;

        const bool python_console_visible = window_states["python_console"];
        if (python_console_visible)
            python_console_width_ = resolvePythonConsoleWidth(screen);

        const float right_panel_x = screen.work_pos.x + screen.work_size.x - getRightPanelWidth();
        const float console_x = right_panel_x - (python_console_visible ? python_console_width_ + PANEL_GAP : 0.0f);

        if (python_console_visible) {
            LOG_TIMER_THRESHOLD("gui_render.panel_layout.right_panel.python_console", 0.25);
            renderDockedPythonConsole(ctx, console_x, std::max(0.0f, screen.work_size.y - bottom_dock_h),
                                      masked_panel_input, screen);
        } else {
            python_console_hovering_edge_ = false;
            python_console_resizing_ = false;
        }

        if (right_dock_collapsed_)
            return;

        const float panel_x = right_panel_x;
        constexpr float PAD = 8.0f;
        const float content_x = panel_x + PAD;
        const float content_w = getRightPanelWidth() - 2.0f * PAD;
        const float content_top = screen.work_pos.y + PAD;

        const float splitter_h = SPLITTER_H * dpi;
        const float tab_content_x = content_x + RIGHT_TAB_BAR_W * dpi;
        const float tab_content_w = std::max(0.0f, content_w - RIGHT_TAB_BAR_W * dpi);
        const float avail_h = panel_h - 2.0f * PAD;

        const float scene_h = scenePanelHeight(avail_h, dpi);

        if (demand.scene_header_live) {
            {
                LOG_TIMER_THRESHOLD("gui_render.panel_layout.scene_header.preload", 0.25);
                reg.render_panels({
                                      .target = PanelRenderTarget::for_space(PanelSpace::SceneHeader),
                                      .mode = PanelRenderMode::DirectPreload,
                                      .width = content_w,
                                      .height = scene_h,
                                      .clip_y_min = content_top,
                                      .clip_y_max = content_top + scene_h,
                                      .input = &masked_panel_input,
                                  },
                                  draw_ctx);
            }
            {
                LOG_TIMER_THRESHOLD("gui_render.panel_layout.scene_header.draw", 0.25);
                reg.render_panels({
                                      .target = PanelRenderTarget::for_space(PanelSpace::SceneHeader),
                                      .mode = PanelRenderMode::Direct,
                                      .x = content_x,
                                      .y = content_top,
                                      .width = content_w,
                                      .height = scene_h,
                                      .clip_y_min = content_top,
                                      .clip_y_max = content_top + scene_h,
                                      .input = &masked_panel_input,
                                  },
                                  draw_ctx);
            }
        } else {
            LOG_TIMER_THRESHOLD("gui_render.panel_layout.scene_header.draw_cached", 0.25);
            reg.render_panels({
                                  .target = PanelRenderTarget::for_space(PanelSpace::SceneHeader),
                                  .mode = PanelRenderMode::DirectCached,
                                  .x = content_x,
                                  .y = content_top,
                                  .width = content_w,
                                  .height = scene_h,
                                  .clip_y_min = content_top,
                                  .clip_y_max = content_top + scene_h,
                                  .input = &masked_panel_input,
                              },
                              draw_ctx);
        }

        std::vector<PanelSummary> main_tabs;
        {
            LOG_TIMER_THRESHOLD("gui_render.panel_layout.main_tabs.lookup", 0.25);
            main_tabs = reg.get_panels_for_space(PanelSpace::MainPanelTab);
        }
        syncActiveTab(main_tabs, focus_panel_name);

        const float tab_content_y = content_top + scene_h + splitter_h + RIGHT_PANEL_SECTION_GAP * dpi;
        const float tab_content_h = std::max(0.0f, content_top + avail_h - tab_content_y);

        if (active_tab_id_.empty()) {
            tab_content_total_h_ = 0.0f;
            tab_scroll_offset_ = 0.0f;
            return;
        }

        const float clip_y_min = tab_content_y;
        const float clip_y_max = tab_content_y + tab_content_h;
        constexpr float kPreloadMaxHeight = 100000.0f;

        float scroll_limit = 0.0f;
        if (demand.active_tab_live) {
            float preloaded_main_h = 0.0f;
            float preloaded_child_h = 0.0f;
            {
                LOG_TIMER_THRESHOLD("gui_render.panel_layout.active_tab.preload", 0.25);
                preloaded_main_h = reg.render_panels({
                                                         .target = PanelRenderTarget::for_panel(active_tab_id_),
                                                         .mode = PanelRenderMode::DirectPreload,
                                                         .width = tab_content_w,
                                                         .height = kPreloadMaxHeight,
                                                         .clip_y_min = clip_y_min,
                                                         .clip_y_max = clip_y_max,
                                                         .input = &masked_panel_input,
                                                     },
                                                     draw_ctx);
            }
            {
                LOG_TIMER_THRESHOLD("gui_render.panel_layout.active_children.preload", 0.25);
                preloaded_child_h = reg.render_panels({
                                                          .target = PanelRenderTarget::for_children(active_tab_id_),
                                                          .mode = PanelRenderMode::DirectPreload,
                                                          .width = tab_content_w,
                                                          .height = kPreloadMaxHeight,
                                                          .clip_y_min = clip_y_min,
                                                          .clip_y_max = clip_y_max,
                                                          .input = &masked_panel_input,
                                                      },
                                                      draw_ctx);
            }
            const float preloaded_total_h = preloaded_main_h + preloaded_child_h;
            scroll_limit = std::max(0.0f, preloaded_total_h - tab_content_h);
            tab_scroll_offset_ = std::clamp(tab_scroll_offset_, 0.0f, scroll_limit);
        } else {
            scroll_limit = std::max(0.0f, tab_content_total_h_ - tab_content_h);
            tab_scroll_offset_ = std::clamp(tab_scroll_offset_, 0.0f, scroll_limit);
        }

        const bool over_tab_content =
            masked_panel_input.mouse_x >= tab_content_x &&
            masked_panel_input.mouse_x < tab_content_x + tab_content_w &&
            masked_panel_input.mouse_y >= tab_content_y &&
            masked_panel_input.mouse_y < tab_content_y + tab_content_h;

        if (over_tab_content && masked_panel_input.mouse_wheel != 0.0f) {
            tab_scroll_offset_ -= masked_panel_input.mouse_wheel * 30.0f;
            tab_scroll_offset_ = std::clamp(tab_scroll_offset_, 0.0f, scroll_limit);
        }

        const float y_cursor = tab_content_y - tab_scroll_offset_;
        float main_h = 0.0f;
        float child_h = 0.0f;
        if (demand.active_tab_live) {
            {
                LOG_TIMER_THRESHOLD("gui_render.panel_layout.active_tab.draw", 0.25);
                main_h = reg.render_panels({
                                               .target = PanelRenderTarget::for_panel(active_tab_id_),
                                               .mode = PanelRenderMode::Direct,
                                               .x = tab_content_x,
                                               .y = y_cursor,
                                               .width = tab_content_w,
                                               .height = kPreloadMaxHeight,
                                               .clip_y_min = clip_y_min,
                                               .clip_y_max = clip_y_max,
                                               .input = &masked_panel_input,
                                           },
                                           draw_ctx);
            }
            {
                LOG_TIMER_THRESHOLD("gui_render.panel_layout.active_children.draw", 0.25);
                child_h = reg.render_panels({
                                                .target = PanelRenderTarget::for_children(active_tab_id_),
                                                .mode = PanelRenderMode::Direct,
                                                .x = tab_content_x,
                                                .y = y_cursor + main_h,
                                                .width = tab_content_w,
                                                .height = kPreloadMaxHeight,
                                                .clip_y_min = clip_y_min,
                                                .clip_y_max = clip_y_max,
                                                .input = &masked_panel_input,
                                            },
                                            draw_ctx);
            }
        } else {
            {
                LOG_TIMER_THRESHOLD("gui_render.panel_layout.active_tab.draw_cached", 0.25);
                main_h = reg.render_panels({
                                               .target = PanelRenderTarget::for_panel(active_tab_id_),
                                               .mode = PanelRenderMode::DirectCached,
                                               .x = tab_content_x,
                                               .y = y_cursor,
                                               .width = tab_content_w,
                                               .height = kPreloadMaxHeight,
                                               .clip_y_min = clip_y_min,
                                               .clip_y_max = clip_y_max,
                                               .input = &masked_panel_input,
                                           },
                                           draw_ctx);
            }
            {
                LOG_TIMER_THRESHOLD("gui_render.panel_layout.active_children.draw_cached", 0.25);
                child_h = reg.render_panels({
                                                .target = PanelRenderTarget::for_children(active_tab_id_),
                                                .mode = PanelRenderMode::DirectCached,
                                                .x = tab_content_x,
                                                .y = y_cursor + main_h,
                                                .width = tab_content_w,
                                                .height = kPreloadMaxHeight,
                                                .clip_y_min = clip_y_min,
                                                .clip_y_max = clip_y_max,
                                                .input = &masked_panel_input,
                                            },
                                            draw_ctx);
            }
        }

        tab_content_total_h_ = main_h + child_h;

        const float max_scroll = std::max(0.0f, tab_content_total_h_ - tab_content_h);
        tab_scroll_offset_ = std::clamp(tab_scroll_offset_, 0.0f, max_scroll);
    }

    void PanelLayoutManager::renderRightPanelCached(const UIContext& ctx,
                                                    const PanelDrawContext& draw_ctx,
                                                    bool show_main_panel, bool ui_hidden,
                                                    std::unordered_map<std::string, bool>& window_states,
                                                    std::string& focus_panel_name,
                                                    const PanelInputState& input,
                                                    const ScreenState& screen) {
        LOG_TIMER("gui_render.panel_layout.renderRightPanel.cached");
        cursor_request_ = CursorRequest::None;

        if (!show_main_panel || ui_hidden || screen.work_size.x <= 0 || screen.work_size.y <= 0) {
            python_console_hovering_edge_ = false;
            python_console_resizing_ = false;
            return;
        }

        const float dpi = lfs::python::get_shared_dpi_scale();
        const float panel_h = computeSideDockHeight(lfs::core::SideDock::Right, show_main_panel, ui_hidden, screen);
        const float bottom_dock_h = computeBottomDockReservedHeight(show_main_panel, ui_hidden, screen);
        const float max_w = maxRightPanelWidth(show_main_panel, ui_hidden, screen);
        const float min_w = std::min(RIGHT_PANEL_MIN_VISIBLE_WIDTH * dpi, max_w);

        if (!right_dock_collapsed_)
            right_panel_width_ = std::clamp(right_panel_preferred_width_, min_w, max_w);

        const bool python_console_visible = window_states["python_console"];
        if (python_console_visible)
            python_console_width_ = resolvePythonConsoleWidth(screen);

        const float right_panel_x = screen.work_pos.x + screen.work_size.x - getRightPanelWidth();
        const float console_x = right_panel_x - (python_console_visible ? python_console_width_ + PANEL_GAP : 0.0f);

        if (python_console_visible) {
            LOG_TIMER_THRESHOLD("gui_render.panel_layout.right_panel.python_console", 0.25);
            renderDockedPythonConsole(ctx, console_x, std::max(0.0f, screen.work_size.y - bottom_dock_h),
                                      input, screen);
        } else {
            python_console_hovering_edge_ = false;
            python_console_resizing_ = false;
        }

        if (right_dock_collapsed_)
            return;

        constexpr float PAD = 8.0f;
        const float content_x = right_panel_x + PAD;
        const float content_w = getRightPanelWidth() - 2.0f * PAD;
        const float content_top = screen.work_pos.y + PAD;

        const float splitter_h = SPLITTER_H * dpi;
        const float tab_content_x = content_x + RIGHT_TAB_BAR_W * dpi;
        const float tab_content_w = std::max(0.0f, content_w - RIGHT_TAB_BAR_W * dpi);
        const float avail_h = panel_h - 2.0f * PAD;
        const float scene_h = scenePanelHeight(avail_h, dpi);

        auto& reg = PanelRegistry::instance();
        {
            LOG_TIMER_THRESHOLD("gui_render.panel_layout.scene_header.draw_cached", 0.25);
            reg.render_panels({
                                  .target = PanelRenderTarget::for_space(PanelSpace::SceneHeader),
                                  .mode = PanelRenderMode::DirectCached,
                                  .x = content_x,
                                  .y = content_top,
                                  .width = content_w,
                                  .height = scene_h,
                                  .clip_y_min = content_top,
                                  .clip_y_max = content_top + scene_h,
                                  .input = &input,
                              },
                              draw_ctx);
        }

        std::vector<PanelSummary> main_tabs;
        {
            LOG_TIMER_THRESHOLD("gui_render.panel_layout.main_tabs.lookup", 0.25);
            main_tabs = reg.get_panels_for_space(PanelSpace::MainPanelTab);
        }
        syncActiveTab(main_tabs, focus_panel_name);

        const float tab_content_y = content_top + scene_h + splitter_h + RIGHT_PANEL_SECTION_GAP * dpi;
        const float tab_content_h = std::max(0.0f, content_top + avail_h - tab_content_y);

        if (active_tab_id_.empty()) {
            tab_content_total_h_ = 0.0f;
            tab_scroll_offset_ = 0.0f;
            return;
        }

        const float clip_y_min = tab_content_y;
        const float clip_y_max = tab_content_y + tab_content_h;
        constexpr float kPreloadMaxHeight = 100000.0f;
        const float max_scroll = std::max(0.0f, tab_content_total_h_ - tab_content_h);
        tab_scroll_offset_ = std::clamp(tab_scroll_offset_, 0.0f, max_scroll);

        const float y_cursor = tab_content_y - tab_scroll_offset_;
        float main_h = 0.0f;
        float child_h = 0.0f;
        {
            LOG_TIMER_THRESHOLD("gui_render.panel_layout.active_tab.draw_cached", 0.25);
            main_h = reg.render_panels({
                                           .target = PanelRenderTarget::for_panel(active_tab_id_),
                                           .mode = PanelRenderMode::DirectCached,
                                           .x = tab_content_x,
                                           .y = y_cursor,
                                           .width = tab_content_w,
                                           .height = kPreloadMaxHeight,
                                           .clip_y_min = clip_y_min,
                                           .clip_y_max = clip_y_max,
                                           .input = &input,
                                       },
                                       draw_ctx);
        }
        {
            LOG_TIMER_THRESHOLD("gui_render.panel_layout.active_children.draw_cached", 0.25);
            child_h = reg.render_panels({
                                            .target = PanelRenderTarget::for_children(active_tab_id_),
                                            .mode = PanelRenderMode::DirectCached,
                                            .x = tab_content_x,
                                            .y = y_cursor + main_h,
                                            .width = tab_content_w,
                                            .height = kPreloadMaxHeight,
                                            .clip_y_min = clip_y_min,
                                            .clip_y_max = clip_y_max,
                                            .input = &input,
                                        },
                                        draw_ctx);
        }

        tab_content_total_h_ = main_h + child_h;
        const float next_max_scroll = std::max(0.0f, tab_content_total_h_ - tab_content_h);
        tab_scroll_offset_ = std::clamp(tab_scroll_offset_, 0.0f, next_max_scroll);
    }

    void PanelLayoutManager::renderBottomDock(const PanelDrawContext& draw_ctx,
                                              const bool show_main_panel,
                                              const bool ui_hidden,
                                              const PanelInputState& input,
                                              const ScreenState& screen) {
        LOG_TIMER("gui_render.panel_layout.renderBottomDock");
        auto& reg = PanelRegistry::instance();
        bottom_dock_active_tab_changed_ = false;
        if (!show_main_panel || ui_hidden || screen.work_size.x <= 0 || screen.work_size.y <= 0) {
            bottom_dock_hovering_edge_ = false;
            bottom_dock_resizing_ = false;
            bottom_dock_visible_ = false;
            bottom_dock_top_y_ = -1.0f;
            bottom_dock_tab_bar_rect_ = {};
            return;
        }

        const auto docked_tabs = reg.get_panel_summaries_for_space(
            PanelSpace::BottomDock, draw_ctx, false);
        bottom_dock_tabs_ = reg.get_panel_summaries_for_space(
            PanelSpace::BottomDock, draw_ctx, true);
        // A workspace without a dock can temporarily hide the previous workspace's
        // companion dock while leaving it enabled for the return to its rail.
        if (const auto rail = reg.get_panel(active_tab_id_);
            rail && !rail->companions.dock.empty() && !reg.is_panel_enabled(rail->companions.dock)) {
            for (const auto& tab : reg.get_panels_for_space(PanelSpace::MainPanelTab)) {
                if (tab.id == active_tab_id_)
                    continue;
                if (const auto other = reg.get_panel(tab.id); other && !other->companions.dock.empty()) {
                    const auto& dock = other->companions.dock;
                    std::erase_if(bottom_dock_tabs_, [&](const PanelSummary& candidate) { return candidate.id == dock; });
                }
            }
        }
        std::unordered_set<std::string> docked_ids;
        docked_ids.reserve(docked_tabs.size());
        for (const auto& tab : docked_tabs)
            docked_ids.insert(tab.id);
        if (bottom_dock_sync_seeded_) {
            for (const auto& tab : docked_tabs) {
                if (bottom_dock_collapsed_ || previous_bottom_docked_ids_.contains(tab.id))
                    continue;

                // Loading a companion in the background must not replace the active workspace's dock.
                const auto rail = reg.get_panel(active_tab_id_);
                if (rail && !rail->companions.dock.empty() && rail->companions.dock != tab.id &&
                    std::ranges::any_of(reg.get_panels_for_space(PanelSpace::MainPanelTab), [&](const PanelSummary& candidate) {
                        const auto owner = reg.get_panel(candidate.id);
                        return owner && owner->companions.dock == tab.id;
                    })) {
                    continue;
                }
                setBottomDockActiveTab(tab.id);
                bottom_dock_active_tab_changed_ = true;
            }
        } else {
            bottom_dock_sync_seeded_ = true;
        }
        previous_bottom_docked_ids_ = std::move(docked_ids);

        const bool active_visible = std::any_of(
            bottom_dock_tabs_.begin(), bottom_dock_tabs_.end(), [&](const PanelSummary& tab) {
                return tab.id == bottom_dock_active_tab_id_;
            });
        if (!active_visible) {
            const std::string next_active = bottom_dock_tabs_.empty()
                                                ? std::string{}
                                                : bottom_dock_tabs_.front().id;
            bottom_dock_active_tab_changed_ = bottom_dock_active_tab_id_ != next_active;
            setBottomDockActiveTab(next_active);
        }
        if (bottom_dock_tabs_.empty()) {
            bottom_dock_hovering_edge_ = false;
            bottom_dock_resizing_ = false;
            bottom_dock_visible_ = false;
            bottom_dock_top_y_ = -1.0f;
            bottom_dock_tab_bar_rect_ = {};
            return;
        }

        const float dpi = lfs::python::get_shared_dpi_scale();
        const auto horizontal_layout =
            computeBottomDockHorizontalLayout(show_main_panel, ui_hidden, screen);
        const float panel_x = horizontal_layout.x;
        const float panel_w = horizontal_layout.width;
        const float max_panel_h = std::min(
            screen.work_size.y * BOTTOM_DOCK_MAX_RATIO,
            screen.work_size.y - MIN_VIEWPORT_HEIGHT * dpi);

        if (panel_w <= 0.0f || max_panel_h <= 0.0f) {
            bottom_dock_hovering_edge_ = false;
            bottom_dock_resizing_ = false;
            bottom_dock_visible_ = false;
            bottom_dock_top_y_ = -1.0f;
            bottom_dock_tab_bar_rect_ = {};
            return;
        }

        if (bottom_dock_collapsed_) {
            bottom_dock_visible_ = true;
            bottom_dock_top_y_ = -1.0f;
            bottom_dock_tab_bar_rect_ = {};
            return;
        }

        const float min_panel_h = std::min(BOTTOM_DOCK_MIN_HEIGHT * dpi, max_panel_h);
        const float default_panel_h = BOTTOM_DOCK_DEFAULT_HEIGHT * dpi;
        bottom_dock_height_ = std::clamp(
            bottom_dock_height_ > 0.0f ? bottom_dock_height_ : default_panel_h,
            min_panel_h,
            max_panel_h);

        const auto mask_mouse_input = [&](const PanelInputState& src) {
            PanelInputState masked = src;
            masked.mouse_x = -1.0e9f;
            masked.mouse_y = -1.0e9f;
            for (auto& v : masked.mouse_clicked)
                v = false;
            for (auto& v : masked.mouse_released)
                v = false;
            for (auto& v : masked.mouse_down)
                v = false;
            masked.mouse_wheel = 0.0f;
            masked.mouse_wheel_x = 0.0f;
            masked.mouse_button_events.clear();
            return masked;
        };

        const bool float_blocks_bottom_dock =
            reg.isPositionOverFloatingPanel(input.mouse_x, input.mouse_y, {}, /*include_fill_viewport=*/false);
        const PanelInputState dock_input =
            float_blocks_bottom_dock && !bottom_dock_resizing_ ? mask_mouse_input(input) : input;

        if (bottom_dock_resizing_ && !dock_input.mouse_down[0])
            bottom_dock_resizing_ = false;

        const float grip_h = DOCK_GRIP_H * dpi;
        float panel_h = bottom_dock_height_;
        float panel_y = screen.work_pos.y + screen.work_size.y - panel_h;

        bottom_dock_hovering_edge_ =
            !float_blocks_bottom_dock && !left_dock_resizing_ &&
            bottomDockResizeHovered(horizontal_layout, dock_input, panel_y, dpi);

        if (bottom_dock_resizing_) {
            const float bottom_y = screen.work_pos.y + screen.work_size.y;
            bottom_dock_height_ = bottom_y - bottom_dock_drag_.edgeAt(
                                                 input.mouse_y, bottom_y - max_panel_h, bottom_y - min_panel_h);
        } else if (bottom_dock_hovering_edge_ && dock_input.mouse_clicked[0]) {
            bottom_dock_resizing_ = true;
            bottom_dock_drag_ = {panel_y, input.mouse_y};
        }

        panel_h = bottom_dock_height_;
        panel_y = screen.work_pos.y + screen.work_size.y - panel_h;

        const float tab_bar_h = TAB_BAR_H * dpi;
        const float tab_separator_h = dpi;
        const float content_y = panel_y + grip_h + tab_bar_h + tab_separator_h;
        const float content_h = std::max(0.0f, panel_h - grip_h - tab_bar_h - tab_separator_h);
        bottom_dock_tab_bar_rect_ = {
            .x = panel_x,
            .y = panel_y + grip_h,
            .width = panel_w,
            .height = tab_bar_h + tab_separator_h,
        };
        {
            LOG_TIMER_THRESHOLD("gui_render.panel_layout.bottom_dock.preload", 0.25);
            reg.render_panels({
                                  .target = PanelRenderTarget::for_panel(bottom_dock_active_tab_id_),
                                  .mode = PanelRenderMode::DirectPreload,
                                  .width = panel_w,
                                  .height = content_h,
                                  .clip_y_min = content_y,
                                  .clip_y_max = panel_y + panel_h,
                                  .input = &dock_input,
                              },
                              draw_ctx);
        }
        bottom_dock_visible_ = true;
        bottom_dock_top_y_ = panel_y;

        {
            LOG_TIMER_THRESHOLD("gui_render.panel_layout.bottom_dock.draw", 0.25);
            reg.render_panels({
                                  .target = PanelRenderTarget::for_panel(bottom_dock_active_tab_id_),
                                  .mode = PanelRenderMode::Direct,
                                  .x = panel_x,
                                  .y = content_y,
                                  .width = panel_w,
                                  .height = content_h,
                                  .input = &dock_input,
                              },
                              draw_ctx);
        }
    }

    void PanelLayoutManager::renderBottomDockCached(const PanelDrawContext& draw_ctx,
                                                    const bool show_main_panel,
                                                    const bool ui_hidden,
                                                    const PanelInputState& input,
                                                    const ScreenState& screen) {
        LOG_TIMER("gui_render.panel_layout.renderBottomDock.cached");
        auto& reg = PanelRegistry::instance();
        if (!show_main_panel || ui_hidden || screen.work_size.x <= 0 || screen.work_size.y <= 0 ||
            bottom_dock_tabs_.empty() || bottom_dock_active_tab_id_.empty()) {
            bottom_dock_hovering_edge_ = false;
            bottom_dock_resizing_ = false;
            bottom_dock_visible_ = false;
            bottom_dock_top_y_ = -1.0f;
            bottom_dock_tab_bar_rect_ = {};
            return;
        }

        const float dpi = lfs::python::get_shared_dpi_scale();
        const auto horizontal_layout =
            computeBottomDockHorizontalLayout(show_main_panel, ui_hidden, screen);
        const float panel_x = horizontal_layout.x;
        const float panel_w = horizontal_layout.width;
        const float max_panel_h = std::min(
            screen.work_size.y * BOTTOM_DOCK_MAX_RATIO,
            screen.work_size.y - MIN_VIEWPORT_HEIGHT * dpi);

        if (panel_w <= 0.0f || max_panel_h <= 0.0f) {
            bottom_dock_hovering_edge_ = false;
            bottom_dock_resizing_ = false;
            bottom_dock_visible_ = false;
            bottom_dock_top_y_ = -1.0f;
            bottom_dock_tab_bar_rect_ = {};
            return;
        }

        if (bottom_dock_collapsed_) {
            bottom_dock_visible_ = true;
            bottom_dock_top_y_ = -1.0f;
            bottom_dock_tab_bar_rect_ = {};
            return;
        }

        const float min_panel_h = std::min(BOTTOM_DOCK_MIN_HEIGHT * dpi, max_panel_h);
        const float default_panel_h = BOTTOM_DOCK_DEFAULT_HEIGHT * dpi;
        bottom_dock_height_ = std::clamp(
            bottom_dock_height_ > 0.0f ? bottom_dock_height_ : default_panel_h,
            min_panel_h,
            max_panel_h);

        const float panel_h = bottom_dock_height_;
        const float panel_y = screen.work_pos.y + screen.work_size.y - panel_h;
        const float grip_h = DOCK_GRIP_H * dpi;
        const bool float_blocks_bottom_dock =
            reg.isPositionOverFloatingPanel(input.mouse_x, input.mouse_y, {}, /*include_fill_viewport=*/false);
        bottom_dock_hovering_edge_ =
            !float_blocks_bottom_dock && !left_dock_resizing_ &&
            bottomDockResizeHovered(horizontal_layout, input, panel_y, dpi);
        const float tab_bar_h = TAB_BAR_H * dpi;
        const float tab_separator_h = dpi;
        const float content_y = panel_y + grip_h + tab_bar_h + tab_separator_h;
        const float content_h = std::max(0.0f, panel_h - grip_h - tab_bar_h - tab_separator_h);
        bottom_dock_tab_bar_rect_ = {
            .x = panel_x,
            .y = panel_y + grip_h,
            .width = panel_w,
            .height = tab_bar_h + tab_separator_h,
        };
        const float drawn_h = reg.render_panels({
                                                    .target = PanelRenderTarget::for_panel(bottom_dock_active_tab_id_),
                                                    .mode = PanelRenderMode::DirectCached,
                                                    .x = panel_x,
                                                    .y = content_y,
                                                    .width = panel_w,
                                                    .height = content_h,
                                                    .input = &input,
                                                },
                                                draw_ctx);
        (void)drawn_h;
        bottom_dock_visible_ = true;
        bottom_dock_top_y_ = panel_y;
    }

    void PanelLayoutManager::renderLeftDock(const PanelDrawContext& draw_ctx,
                                            const bool show_main_panel,
                                            const bool ui_hidden,
                                            const PanelInputState& input,
                                            const ScreenState& screen) {
        LOG_TIMER("gui_render.panel_layout.renderLeftDock");
        auto& reg = PanelRegistry::instance();
        if (!willRenderLeftDock(show_main_panel, ui_hidden, screen)) {
            left_dock_hovering_edge_ = false;
            left_dock_resizing_ = false;
            left_dock_visible_ = false;
            return;
        }

        const float dpi = lfs::python::get_shared_dpi_scale();
        const float panel_h = computeSideDockHeight(lfs::core::SideDock::Left, show_main_panel, ui_hidden, screen);
        const float max_panel_w = maxLeftDockPanelWidth(show_main_panel, ui_hidden, screen);

        const float min_panel_w = std::min(LEFT_DOCK_MIN_WIDTH * dpi, max_panel_w);
        const float default_panel_w = LEFT_DOCK_DEFAULT_WIDTH * dpi;
        left_dock_width_ = std::clamp(
            left_dock_preferred_width_ > 0.0f ? left_dock_preferred_width_ : default_panel_w,
            min_panel_w,
            max_panel_w);

        const auto mask_mouse_input = [&](const PanelInputState& src) {
            PanelInputState masked = src;
            masked.mouse_x = -1.0e9f;
            masked.mouse_y = -1.0e9f;
            for (auto& v : masked.mouse_clicked)
                v = false;
            for (auto& v : masked.mouse_released)
                v = false;
            for (auto& v : masked.mouse_down)
                v = false;
            masked.mouse_wheel = 0.0f;
            masked.mouse_wheel_x = 0.0f;
            masked.mouse_button_events.clear();
            return masked;
        };

        const bool float_blocks_left_dock =
            reg.isPositionOverFloatingPanel(input.mouse_x, input.mouse_y, {}, /*include_fill_viewport=*/false);
        const PanelInputState dock_input =
            float_blocks_left_dock && !left_dock_resizing_ ? mask_mouse_input(input) : input;

        if (left_dock_resizing_ && !dock_input.mouse_down[0])
            left_dock_resizing_ = false;

        const auto dock_layout = computeLeftDockLayout(show_main_panel, ui_hidden, screen);
        float panel_w = left_dock_width_;
        const float panel_x = dock_layout.panel_x;

        left_dock_hovering_edge_ =
            !bottom_dock_hovering_edge_ && !bottom_dock_resizing_ &&
            leftDockResizeHovered(dock_layout, input, screen.work_pos.y, panel_h);

        if (left_dock_resizing_) {
            left_dock_width_ = left_dock_drag_.edgeAt(
                                   input.mouse_x, screen.work_pos.x + min_panel_w,
                                   screen.work_pos.x + max_panel_w) -
                               screen.work_pos.x;
            left_dock_preferred_width_ = left_dock_width_;
        } else if (left_dock_hovering_edge_ && dock_input.mouse_clicked[0]) {
            left_dock_resizing_ = true;
            left_dock_drag_ = {dock_layout.panel_x + panel_w, input.mouse_x};
        }

        if (left_dock_hovering_edge_ || left_dock_resizing_)
            cursor_request_ = CursorRequest::ResizeEW;

        panel_w = left_dock_width_;
        const float content_w = resizeContentWidth(panel_w, dpi);

        float preloaded_h = 0.0f;
        {
            LOG_TIMER_THRESHOLD("gui_render.panel_layout.left_dock.preload", 0.25);
            preloaded_h = reg.render_panels({
                                                .target = PanelRenderTarget::for_space(PanelSpace::LeftDock),
                                                .mode = PanelRenderMode::DirectPreload,
                                                .width = content_w,
                                                .height = panel_h,
                                                .clip_y_min = screen.work_pos.y,
                                                .clip_y_max = screen.work_pos.y + panel_h,
                                                .input = &dock_input,
                                            },
                                            draw_ctx);
        }
        // A live resize can enter this path before the Rml host has a
        // measured height. Do not hide the dock just because preload returned
        // zero; the live draw below establishes visibility after laying out at
        // the new width.
        {
            LOG_TIMER_THRESHOLD("gui_render.panel_layout.left_dock.draw", 0.25);
            const float drawn_h = reg.render_panels({
                                                        .target = PanelRenderTarget::for_space(PanelSpace::LeftDock),
                                                        .mode = PanelRenderMode::Direct,
                                                        .x = panel_x,
                                                        .y = screen.work_pos.y,
                                                        .width = content_w,
                                                        .height = panel_h,
                                                        .input = &dock_input,
                                                    },
                                                    draw_ctx);
            left_dock_visible_ = preloaded_h > 0.0f || drawn_h > 0.0f;
        }
    }

    void PanelLayoutManager::renderLeftDockCached(const PanelDrawContext& draw_ctx,
                                                  const bool show_main_panel,
                                                  const bool ui_hidden,
                                                  const PanelInputState& input,
                                                  const ScreenState& screen) {
        LOG_TIMER("gui_render.panel_layout.renderLeftDock.cached");
        auto& reg = PanelRegistry::instance();
        if (!willRenderLeftDock(show_main_panel, ui_hidden, screen)) {
            left_dock_hovering_edge_ = false;
            left_dock_resizing_ = false;
            left_dock_visible_ = false;
            return;
        }

        const float dpi = lfs::python::get_shared_dpi_scale();
        const float panel_h = computeSideDockHeight(lfs::core::SideDock::Left, show_main_panel, ui_hidden, screen);
        const float max_panel_w = maxLeftDockPanelWidth(show_main_panel, ui_hidden, screen);

        const float min_panel_w = std::min(LEFT_DOCK_MIN_WIDTH * dpi, max_panel_w);
        const float default_panel_w = LEFT_DOCK_DEFAULT_WIDTH * dpi;
        left_dock_width_ = std::clamp(
            left_dock_preferred_width_ > 0.0f ? left_dock_preferred_width_ : default_panel_w,
            min_panel_w,
            max_panel_w);

        const float panel_w = left_dock_width_;
        const float panel_x = computeLeftDockLayout(show_main_panel, ui_hidden, screen).panel_x;
        const float drawn_h = reg.render_panels({
                                                    .target = PanelRenderTarget::for_space(PanelSpace::LeftDock),
                                                    .mode = PanelRenderMode::DirectCached,
                                                    .x = panel_x,
                                                    .y = screen.work_pos.y,
                                                    .width = resizeContentWidth(panel_w, dpi),
                                                    .height = panel_h,
                                                    .input = &input,
                                                },
                                                draw_ctx);
        left_dock_visible_ = drawn_h > 0.0f;
    }

    float PanelLayoutManager::scenePanelHeight(const float avail_h, const float dpi) const {
        // Never more than half the panel, so the properties below keep space on short windows.
        const float min_h = std::min(SCENE_PANEL_MIN_HEIGHT * dpi, avail_h * 0.5f);
        return std::max(min_h, avail_h * scene_panel_ratio_ - SPLITTER_H * dpi * 0.5f);
    }

    void PanelLayoutManager::setScenePanelHeight(float height, float panel_h) {
        const float padding = 16.0f;
        const float avail_h = panel_h - padding;
        if (avail_h > 0)
            scene_panel_ratio_ = std::clamp(
                (height - 8.0f + SPLITTER_H * lfs::python::get_shared_dpi_scale() * 0.5f) / avail_h,
                0.15f, 0.85f);
    }

    void PanelLayoutManager::setRightPanelWidth(float width, const ScreenState& screen) {
        const float max_w = maxRightPanelWidth(true, false, screen);
        const float min_w = std::min(RIGHT_PANEL_MIN_VISIBLE_WIDTH * lfs::python::get_shared_dpi_scale(), max_w);
        right_panel_width_ = right_panel_preferred_width_ = std::clamp(width, min_w, max_w);
    }

    float PanelLayoutManager::maxRightPanelWidth(const bool show_main_panel,
                                                 const bool ui_hidden,
                                                 const ScreenState& screen) const {
        if (!(show_main_panel && !ui_hidden))
            return screen.work_size.x;

        const float dpi = lfs::python::get_shared_dpi_scale();
        const float viewport_min_w = MIN_VIEWPORT_WIDTH * dpi;
        const float right_min_w = RIGHT_PANEL_MIN_VISIBLE_WIDTH * dpi;
        const float panel_budget = std::max(0.0f, screen.work_size.x - viewport_min_w - PANEL_GAP);
        const float left_w = shouldReserveLeftDockWidth()
                                 ? std::min(std::max(0.0f, left_dock_width_),
                                            std::max(0.0f, panel_budget - right_min_w))
                                 : 0.0f;
        const float reserved_w = left_w + viewport_min_w + PANEL_GAP;
        const float effective_min_w = std::min(right_min_w, panel_budget);
        return std::max(effective_min_w,
                        std::min(screen.work_size.x * RIGHT_PANEL_MAX_RATIO,
                                 screen.work_size.x - reserved_w));
    }

    float PanelLayoutManager::maxLeftDockPanelWidth(const bool show_main_panel,
                                                    const bool ui_hidden,
                                                    const ScreenState& screen) const {
        if (!(show_main_panel && !ui_hidden))
            return 0.0f;

        const float dpi = lfs::python::get_shared_dpi_scale();
        const float viewport_min_w = MIN_VIEWPORT_WIDTH * dpi;
        const float panel_budget = std::max(0.0f, screen.work_size.x - viewport_min_w - PANEL_GAP);
        const float right_min_w = right_dock_collapsed_ ? 0.0f : std::min(RIGHT_PANEL_MIN_VISIBLE_WIDTH * dpi, panel_budget);
        const float right_w = std::clamp(getRightPanelWidth(),
                                         right_min_w,
                                         std::max(right_min_w, panel_budget));
        return std::max(0.0f, panel_budget - right_w);
    }

    void PanelLayoutManager::enforceWidthConstraints(const bool show_main_panel,
                                                     const bool ui_hidden,
                                                     const ScreenState& screen) {
        if (!(show_main_panel && !ui_hidden) || screen.work_size.x <= 0.0f)
            return;

        const float dpi = lfs::python::get_shared_dpi_scale();
        const float viewport_min_w = MIN_VIEWPORT_WIDTH * dpi;
        const float panel_budget = std::max(0.0f, screen.work_size.x - viewport_min_w - PANEL_GAP);
        if (right_dock_collapsed_) {
            if (shouldReserveLeftDockWidth())
                left_dock_width_ = std::clamp(left_dock_preferred_width_, 0.0f, panel_budget);
            return;
        }
        const float right_min_w = std::min(RIGHT_PANEL_MIN_VISIBLE_WIDTH * dpi, panel_budget);
        const float right_pref_w = std::max(right_panel_preferred_width_, right_min_w);

        if (shouldReserveLeftDockWidth()) {
            const float left_pref_w = std::max(0.0f, left_dock_preferred_width_);
            const float left_soft_min_w = std::min(LEFT_DOCK_MIN_VISIBLE_WIDTH * dpi,
                                                   std::max(0.0f, panel_budget - right_min_w));
            float left_max_w = std::max(0.0f, panel_budget - right_min_w);
            if (right_pref_w + left_pref_w <= panel_budget) {
                left_dock_width_ = left_pref_w;
                right_panel_width_ = right_pref_w;
            } else {
                left_dock_width_ = std::clamp(left_pref_w, 0.0f, left_max_w);
                if (left_dock_width_ < left_soft_min_w &&
                    panel_budget - left_soft_min_w >= right_min_w) {
                    left_dock_width_ = left_soft_min_w;
                }
                right_panel_width_ = std::clamp(right_pref_w,
                                                right_min_w,
                                                std::max(right_min_w, panel_budget - left_dock_width_));
                left_max_w = std::max(0.0f, panel_budget - right_panel_width_);
                left_dock_width_ = std::min(left_dock_width_, left_max_w);
            }
        } else {
            right_panel_width_ = std::clamp(right_pref_w,
                                            right_min_w,
                                            std::max(right_min_w, panel_budget));
        }
    }

    bool PanelLayoutManager::shouldReserveLeftDockWidth() const {
        return !left_dock_collapsed_ && PanelRegistry::instance().has_panels(PanelSpace::LeftDock);
    }

    bool PanelLayoutManager::willRenderLeftDock(const bool show_main_panel,
                                                const bool ui_hidden,
                                                const ScreenState& screen) const {
        if (!show_main_panel || ui_hidden || screen.work_size.x <= 0 || screen.work_size.y <= 0)
            return false;
        if (!shouldReserveLeftDockWidth())
            return false;
        return maxLeftDockPanelWidth(show_main_panel, ui_hidden, screen) >=
               LEFT_DOCK_MIN_WIDTH * lfs::python::get_shared_dpi_scale();
    }

    float PanelLayoutManager::resolvePythonConsoleWidth(const ScreenState& screen) const {
        const float available = std::max(0.0f, screen.work_size.x - getRightPanelWidth() - PANEL_GAP);
        const float max_width = std::max(0.0f, available - PYTHON_CONSOLE_MIN_WIDTH);
        const float min_width = std::min(PYTHON_CONSOLE_MIN_WIDTH, max_width);
        const float requested = python_console_width_ < 0.0f ? (available - PANEL_GAP) / 2.0f : python_console_width_;
        return std::clamp(requested, min_width, max_width);
    }

    float PanelLayoutManager::computeViewportWidth(const bool show_main_panel,
                                                   const bool ui_hidden,
                                                   const bool python_console_visible,
                                                   const ScreenState& screen) const {
        const float console_w = python_console_visible
                                    ? resolvePythonConsoleWidth(screen) + PANEL_GAP
                                    : 0.0f;

        if (!(show_main_panel && !ui_hidden))
            return screen.work_size.x;

        const float viewport_gap = python_console_visible ? PANEL_GAP : 0.0f;
        return std::max(0.0f, screen.work_size.x - getRightPanelWidth() - console_w - viewport_gap);
    }

    DockHorizontalLayout PanelLayoutManager::computeBottomDockHorizontalLayout(
        const bool show_main_panel,
        const bool ui_hidden,
        const ScreenState& screen) const {
        const bool docked_ui_visible = show_main_panel && !ui_hidden;
        // The first bottom-dock render must use the saved width before it publishes visibility.
        const bool corners_enabled = !bottom_dock_collapsed_;
        const float left_w = docked_ui_visible && !(corners_enabled && bottom_dock_extend_left_)
                                 ? computeLeftDockReservedWidth(show_main_panel, ui_hidden, screen)
                                 : 0.0f;
        const float right_w = docked_ui_visible && !(corners_enabled && bottom_dock_extend_right_) ? getRightPanelWidth() : 0.0f;
        return {
            .x = screen.work_pos.x + left_w,
            .width = std::max(0.0f, screen.work_size.x - left_w - right_w),
        };
    }

    bool PanelLayoutManager::isPositionOverBottomDockResizeEdge(
        const float x, const float y, const bool show_main_panel,
        const bool ui_hidden, const ScreenState& screen) const {
        const float height = computeBottomDockReservedHeight(show_main_panel, ui_hidden, screen);
        return height > 0.0f &&
               computeBottomDockHorizontalLayout(show_main_panel, ui_hidden, screen)
                   .containsResizePointer(x, y, screen.work_pos.y + screen.work_size.y - height,
                                          lfs::python::get_shared_dpi_scale());
    }

    void PanelLayoutManager::toggleBottomDockCorner(const lfs::core::SideDock side) {
        if (side == lfs::core::SideDock::Left)
            bottom_dock_extend_left_ = !bottom_dock_extend_left_;
        else if (side == lfs::core::SideDock::Right)
            bottom_dock_extend_right_ = !bottom_dock_extend_right_;
    }

    float PanelLayoutManager::computeSideDockHeight(const lfs::core::SideDock side, const bool show_main_panel,
                                                    const bool ui_hidden, const ScreenState& screen) const {
        return screen.work_size.y - (bottomDockExtendsTo(side)
                                         ? computeBottomDockReservedHeight(show_main_panel, ui_hidden, screen)
                                         : 0.0f);
    }

    float PanelLayoutManager::computeBottomDockReservedHeight(const bool show_main_panel,
                                                              const bool ui_hidden,
                                                              const ScreenState& screen) const {
        if (!show_main_panel || ui_hidden || !bottom_dock_visible_)
            return 0.0f;

        const float dpi = lfs::python::get_shared_dpi_scale();
        const float max_panel_h = std::min(
            screen.work_size.y * BOTTOM_DOCK_MAX_RATIO,
            screen.work_size.y - MIN_VIEWPORT_HEIGHT * dpi);
        if (max_panel_h <= 0.0f)
            return 0.0f;

        const float default_panel_h = BOTTOM_DOCK_DEFAULT_HEIGHT * dpi;
        if (bottom_dock_collapsed_)
            return 0.0f;
        const float current_h = bottom_dock_height_ > 0.0f ? bottom_dock_height_ : default_panel_h;
        return std::clamp(current_h, std::min(BOTTOM_DOCK_MIN_HEIGHT * dpi, max_panel_h), max_panel_h);
    }

    LeftDockLayout PanelLayoutManager::computeLeftDockLayout(
        const bool show_main_panel, const bool ui_hidden, const ScreenState& screen) const {
        const float dpi = lfs::python::get_shared_dpi_scale();
        const float panel_w = computeLeftDockReservedWidth(show_main_panel, ui_hidden, screen);
        const float edge_x = screen.work_pos.x + panel_w;
        // The 6 dp inset plus 14 dp collapse target must stay clear of the tools.
        constexpr float kSideDockToolbarInset = 22.0f;
        const bool dock_controls = show_main_panel && !ui_hidden &&
                                   PanelRegistry::instance().has_panels(PanelSpace::LeftDock);
        const float toolbar_inset = (dock_controls ? kSideDockToolbarInset : TOOLBAR_INSET) * dpi;
        const auto edge_zone = resizeHitZone(edge_x, dpi);
        return {
            .panel_x = screen.work_pos.x,
            .panel_width = panel_w,
            .toolbar_x = edge_x + toolbar_inset,
            .edge_min_x = edge_zone.min,
            .edge_max_x = edge_zone.max,
        };
    }

    float PanelLayoutManager::computeLeftDockReservedWidth(const bool show_main_panel,
                                                           const bool ui_hidden,
                                                           const ScreenState& screen) const {
        if (!willRenderLeftDock(show_main_panel, ui_hidden, screen))
            return 0.0f;

        const float dpi = lfs::python::get_shared_dpi_scale();
        const float max_panel_w = maxLeftDockPanelWidth(show_main_panel, ui_hidden, screen);
        const float min_panel_w = std::min(LEFT_DOCK_MIN_WIDTH * dpi, max_panel_w);
        const float default_panel_w = LEFT_DOCK_DEFAULT_WIDTH * dpi;
        const float current_w = left_dock_width_ > 0.0f ? left_dock_width_ : default_panel_w;
        return std::clamp(current_w, min_panel_w, max_panel_w);
    }

    ViewportLayout PanelLayoutManager::computeViewportLayout(bool show_main_panel, bool ui_hidden,
                                                             bool python_console_visible,
                                                             const ScreenState& screen) const {
        const float w = computeViewportWidth(show_main_panel, ui_hidden,
                                             python_console_visible, screen);
        const float h = ui_hidden
                            ? screen.work_size.y
                            : screen.work_size.y -
                                  computeBottomDockReservedHeight(show_main_panel, ui_hidden, screen);

        const float left_w = computeLeftDockReservedWidth(show_main_panel, ui_hidden, screen);

        ViewportLayout layout;
        layout.pos = {screen.work_pos.x + left_w, screen.work_pos.y};
        layout.size = {std::max(0.0f, w - left_w), h};
        layout.has_focus = !screen.any_item_active;
        return layout;
    }

    void PanelLayoutManager::renderDockedPythonConsole(const UIContext& ctx, float panel_x, float panel_h,
                                                       const PanelInputState& input, const ScreenState& screen) {
        const float dpi = lfs::python::get_shared_dpi_scale();

        python_console_hovering_edge_ = resizeHitZone(panel_x, dpi).contains(input.mouse_x) &&
                                        input.mouse_y >= screen.work_pos.y &&
                                        input.mouse_y <= screen.work_pos.y + panel_h;

        if (python_console_resizing_ && !input.mouse_down[0])
            python_console_resizing_ = false;

        if (python_console_resizing_) {
            const float max_console_w = screen.work_size.x * PYTHON_CONSOLE_MAX_RATIO;
            const float min_console_w = std::min(PYTHON_CONSOLE_MIN_WIDTH, max_console_w);
            const float right_x = panel_x + python_console_width_;
            python_console_width_ = right_x - python_console_drag_.edgeAt(
                                                  input.mouse_x, right_x - max_console_w,
                                                  right_x - min_console_w);
        } else if (python_console_hovering_edge_ && input.mouse_clicked[0]) {
            python_console_resizing_ = true;
            python_console_drag_ = {panel_x, input.mouse_x};
        }

        if (python_console_hovering_edge_ || python_console_resizing_)
            cursor_request_ = CursorRequest::ResizeEW;

        panels::DrawDockedPythonConsole(ctx, panel_x, screen.work_pos.y, python_console_width_, panel_h, &input);
    }

} // namespace lfs::vis::gui
