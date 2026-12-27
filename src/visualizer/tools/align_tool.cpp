/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "tools/align_tool.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/number_format.hpp"
#include "core/services.hpp"
#include "gui/string_keys.hpp"
#include "operator/operator_registry.hpp"
#include "operator/ops/align_ops.hpp"
#include "operator/ops/model_alignment_ops.hpp"
#include "point_pick_overlay.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/rendering_manager.hpp"
#include "rendering/screen_overlay_renderer.hpp"
#include "scene/scene_manager.hpp"
#include "theme/theme.hpp"
#include <algorithm>
#include <array>
#include <cstdio>

namespace lfs::vis::tools {

    AlignTool::AlignTool() = default;

    bool AlignTool::initialize(const ToolContext& ctx) {
        tool_context_ = &ctx;
        return true;
    }

    void AlignTool::shutdown() {
        setEnabled(false);
        if (op::operators().activeModalId() == op::to_string(op::BuiltinOp::AlignPickPoint)) {
            op::operators().cancelModalOperator();
        }
        restoreGridIfNeeded();
        tool_context_ = nullptr;
        services().alignPointPick().clearPickedPoints();
    }

    void AlignTool::forceGridOn() {
        if (!tool_context_) {
            return;
        }
        auto* const rm = tool_context_->getRenderingManager();
        if (!rm) {
            return;
        }
        auto settings = rm->getSettings();
        saved_show_grid_ = settings.show_grid;
        user_changed_grid_ = false;
        if (!settings.show_grid) {
            settings.show_grid = true;
            rm->updateSettings(settings);
            rm->markDirty(DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);
        }
        grid_override_active_ = true;
    }

    void AlignTool::restoreGridIfNeeded() {
        if (!grid_override_active_) {
            return;
        }
        grid_override_active_ = false;
        if (user_changed_grid_ || !tool_context_) {
            return;
        }
        auto* const rm = tool_context_->getRenderingManager();
        if (!rm) {
            return;
        }
        auto settings = rm->getSettings();
        if (settings.show_grid != saved_show_grid_) {
            settings.show_grid = saved_show_grid_;
            rm->updateSettings(settings);
            rm->markDirty(DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);
        }
    }

    void AlignTool::update(const ToolContext& ctx) {
        if ((isEnabled() && op::operators().isModal(op::BuiltinOp::AlignPickPoint)) ||
            op::operators().isModal(op::BuiltinOp::ModelAlignment)) {
            op::ModalEvent event{};
            event.type = op::ModalEvent::Type::NONE;
            op::operators().dispatchModalEvent(event);
        }
        auto* const rm = ctx.getRenderingManager();
        const auto* alignment = op::ModelAlignmentOperator::active();
        const auto& state = alignment ? alignment->pointState() : services().alignPointPick();
        const bool has_status = state.getStatusMessage() != nullptr;
        if (had_align_status_ && !has_status && rm) {
            rm->markDirty(DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);
        }
        had_align_status_ = has_status;

        if (!isEnabled() || !grid_override_active_ || user_changed_grid_) {
            return;
        }
        if (!rm) {
            return;
        }
        if (!rm->getSettings().show_grid) {
            user_changed_grid_ = true;
        }
    }

    namespace {
        lfs::rendering::OverlayColor alignmentPairColor(const size_t slot) {
            using lfs::rendering::OverlayColor;
            static constexpr std::array pair_colors{
                OverlayColor{0.30f, 0.79f, 1.00f, 1.0f}, // cyan
                OverlayColor{1.00f, 0.71f, 0.24f, 1.0f}, // amber
                OverlayColor{0.82f, 0.58f, 1.00f, 1.0f}, // violet
                OverlayColor{0.51f, 0.88f, 0.39f, 1.0f}, // lime
                OverlayColor{1.00f, 0.46f, 0.62f, 1.0f}, // rose
                OverlayColor{0.20f, 0.86f, 0.69f, 1.0f}, // mint
                OverlayColor{1.00f, 0.91f, 0.37f, 1.0f}, // yellow
                OverlayColor{0.52f, 0.65f, 1.00f, 1.0f}, // blue
                OverlayColor{1.00f, 0.53f, 0.30f, 1.0f}, // orange
                OverlayColor{0.96f, 0.57f, 0.94f, 1.0f}, // magenta
            };

            return pair_colors[slot % pair_colors.size()];
        }

        void drawAlignmentPairs(lfs::rendering::ScreenOverlayRenderer& overlay, const PanelProjection& projection,
                                const op::ModelAlignmentOperator& alignment, SplitViewPanelId panel, float label_size) {
            const auto& points = alignment.pointState().getPickedPoints();
            const auto selected = alignment.pointState().getSelectedPoint();
            const auto side = splitViewPanelIndex(panel);
            for (const auto& pair : alignment.pairs()) {
                const auto point = pair.endpoints[side];
                if (!point)
                    continue;
                const bool highlighted = selected &&
                                         (pair.endpoints[0] == static_cast<size_t>(*selected) ||
                                          pair.endpoints[1] == static_cast<size_t>(*selected));
                drawPointMarker(overlay, projection, points[*point], highlighted, alignmentPairColor(pair.slot),
                                label_size, std::to_string(pair.slot + 1), true);
            }
        }

        void drawEdgeLengthLabels(lfs::rendering::ScreenOverlayRenderer& overlay,
                                  const PanelProjection& panel_proj,
                                  const std::vector<glm::vec3>& points,
                                  const lfs::rendering::OverlayColor& text_color,
                                  const float label_size) {
            if (points.size() < 2) {
                return;
            }

            std::vector<ProjectedScreen> screens;
            screens.reserve(points.size());
            for (const auto& p : points) {
                screens.push_back(projectToScreenChecked(panel_proj, p));
            }

            glm::vec2 centroid_screen(0.0f);
            int valid_count = 0;
            for (const auto& s : screens) {
                if (s.valid) {
                    centroid_screen += s.pos;
                    ++valid_count;
                }
            }
            if (valid_count > 0) {
                centroid_screen /= static_cast<float>(valid_count);
            }

            const size_t n = points.size();
            for (size_t i = 0; i < n; ++i) {
                const size_t j = (i + 1) % n;
                if (!screens[i].valid || !screens[j].valid) {
                    continue;
                }
                if (n == 2 && i > 0) {
                    break;
                }

                const glm::vec2 mid = (screens[i].pos + screens[j].pos) * 0.5f;
                glm::vec2 outward = mid - centroid_screen;
                const float outward_len = glm::length(outward);
                if (outward_len > 1e-3f) {
                    outward = outward / outward_len * 10.0f;
                } else {
                    outward = glm::vec2(0.0f, -10.0f);
                }
                const glm::vec2 label_pos = mid + outward;
                const float len = glm::length(points[j] - points[i]);
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(len));
                drawLabel(overlay, label_pos, buf, text_color, label_size);
            }
        }

        void drawTrianglePreview(lfs::rendering::ScreenOverlayRenderer& overlay,
                                 const PanelProjection& panel_proj,
                                 const glm::vec3& p0,
                                 const glm::vec3& p1,
                                 const glm::vec3& p2,
                                 const op::AlignViewFacing& facing,
                                 const float label_size,
                                 const bool filled,
                                 const std::optional<glm::mat4>& snap_target_world) {
            const glm::vec3 v01 = p1 - p0;
            const glm::vec3 v02 = p2 - p0;
            const glm::vec3 cross_v = glm::cross(v01, v02);
            const float cross_len = glm::length(cross_v);
            if (cross_len <= 1e-6f) {
                return;
            }

            glm::vec3 normal = cross_v / cross_len;
            const glm::vec3 center = (p0 + p1 + p2) / 3.0f;
            if (services().getAlignPreviewEnabled()) {
                if (normal.y < 0.0f)
                    normal = -normal;
            } else {
                op::faceNormalTowardViewer(normal, center, facing);
            }

            bool snapped = false;
            if (services().getAlignAxisSnapEnabled() && snap_target_world) {
                snapped = op::snapAlignNormalToNodeAxes(normal, *snap_target_world);
            }

            const float line_length = glm::max(glm::length(v01) * 0.5f, 0.1f);
            const glm::vec3 normal_end = center + normal * line_length;

            const auto center_projected = projectToScreenChecked(panel_proj, center);
            const auto normal_projected = projectToScreenChecked(panel_proj, normal_end);
            const auto p0_projected = projectToScreenChecked(panel_proj, p0);
            const auto p1_projected = projectToScreenChecked(panel_proj, p1);
            const auto p2_projected = projectToScreenChecked(panel_proj, p2);
            if (!center_projected.valid || !normal_projected.valid ||
                !p0_projected.valid || !p1_projected.valid || !p2_projected.valid) {
                return;
            }
            const glm::vec2 center_screen = center_projected.pos;
            const glm::vec2 normal_screen = normal_projected.pos;
            const glm::vec2 p0_screen = p0_projected.pos;
            const glm::vec2 p1_screen = p1_projected.pos;
            const glm::vec2 p2_screen = p2_projected.pos;

            const ScopedPanelClip panel_clip(overlay, panel_proj);

            constexpr lfs::rendering::OverlayColor YELLOW{1.0f, 1.0f, 0.0f, 1.0f};
            constexpr lfs::rendering::OverlayColor TRI_RED{1.0f, 0.0f, 0.0f, 200.0f / 255.0f};
            constexpr lfs::rendering::OverlayColor TRI_GREEN{0.0f, 1.0f, 0.0f, 200.0f / 255.0f};
            constexpr lfs::rendering::OverlayColor TRI_BLUE{0.0f, 0.0f, 1.0f, 200.0f / 255.0f};

            const auto& t = theme();
            const auto up_color = snapped ? toOverlay(t.palette.primary) : YELLOW;

            if (filled) {
                overlay.addTriangleFilled(p0_screen, p1_screen, p2_screen, toOverlay(t.palette.info, 0.15f));
            }

            overlay.addLine(center_screen, normal_screen, up_color, 4.0f);
            overlay.addCircleFilled(normal_screen, 10.0f, up_color);
            drawLabel(overlay, {normal_screen.x + 12.0f, normal_screen.y - 8.0f},
                      LOC(lichtfeld::Strings::Align::UP), up_color, label_size);
            if (snapped) {
                drawLabel(overlay, {normal_screen.x + 12.0f, normal_screen.y + label_size + 2.0f},
                          LOC(lichtfeld::Strings::Align::SNAPPED), up_color, label_size);
            }

            if (services().getAlignEdgeToAxisEnabled()) {
                // Target direction for the first edge after apply: world +X from centroid.
                const float tick_len = glm::max(line_length * 0.75f, 0.08f);
                const glm::vec3 x_end = center + glm::vec3(tick_len, 0.0f, 0.0f);
                if (const auto x_projected = projectToScreenChecked(panel_proj, x_end); x_projected.valid) {
                    const glm::vec2 x_screen = x_projected.pos;
                    constexpr lfs::rendering::OverlayColor X_COLOR{1.0f, 0.35f, 0.35f, 1.0f};
                    overlay.addLine(center_screen, x_screen, X_COLOR, 3.0f);
                    overlay.addCircleFilled(x_screen, 7.0f, X_COLOR);
                    drawLabel(overlay, {x_screen.x + 10.0f, x_screen.y - 6.0f}, "X", X_COLOR, label_size);
                }
            }

            overlay.addLine(p0_screen, p1_screen, TRI_RED, 2.0f);
            overlay.addLine(p1_screen, p2_screen, TRI_GREEN, 2.0f);
            overlay.addLine(p2_screen, p0_screen, TRI_BLUE, 2.0f);

            drawEdgeLengthLabels(overlay, panel_proj, {p0, p1, p2},
                                 toOverlay(t.overlay.text), label_size);
        }
    } // namespace

    void AlignTool::renderUI([[maybe_unused]] const lfs::vis::gui::UIContext& ui_ctx,
                             [[maybe_unused]] bool* p_open) {
        if (!tool_context_)
            return;
        const auto* renderer = tool_context_->getRenderingManager();
        const auto operation = renderer
                                   ? std::dynamic_pointer_cast<const op::ModelAlignmentOperator>(
                                         op::operators().activeCppModal(op::BuiltinOp::ModelAlignment))
                                   : nullptr;
        const auto* alignment = operation ? operation->session() : nullptr;
        if (!isEnabled() && !alignment)
            return;

        auto* const overlay = getOverlayRenderer(*tool_context_);
        if (!overlay || !overlay->isFrameActive())
            return;

        const auto frame = pointPickOverlayFrame(*tool_context_);
        const auto& panel_proj = frame.panel;
        const auto& mouse_pos = frame.mouse_pos;
        const auto& bounds = tool_context_->getViewportBounds();

        // The HUD and cursor label may span the viewport; world-space geometry clips to its panel.
        const lfs::rendering::ScreenOverlayRenderer::ScopedClipRect clip(
            *overlay,
            {bounds.x, bounds.y},
            {bounds.x + bounds.width, bounds.y + bounds.height});

        const auto& t = theme();
        const float ui_scale = t.fonts.base_size / 13.0f;
        const auto SPHERE_COLOR = toOverlay(t.palette.error);
        const float label_size = std::max(t.fonts.base_size, 14.0f * ui_scale);

        const auto& state = alignment ? operation->pointState() : services().alignPointPick();
        const auto& picked_points = state.getPickedPoints();
        const auto selected_point = state.getSelectedPoint();
        auto* const sm = tool_context_->getSceneManager();
        if (alignment) {
            // Role labels use RmlUi dp. Reserve space at the same UI scale.
            const float role_label_space = 32.0f * getThemeDpiScale();
            const auto& point_state = operation->pointState();
            const auto complete = operation->completePairCount();
            const auto unmatched = operation->pairs().size() - complete;
            const auto progress = unmatched ? LOCF("align.pair_progress_unmatched", complete, unmatched)
                                            : LOCF("align.pair_progress", complete);
            if (!alignment->preview) {
                for (const auto panel : {SplitViewPanelId::Left, SplitViewPanelId::Right}) {
                    const auto projection = pointPickOverlayFrame(*tool_context_, panel).panel;
                    const auto& info = projection.info;
                    const lfs::rendering::ScreenOverlayRenderer::ScopedClipRect pane_clip(
                        *overlay, {info.x, info.y}, {info.x + info.width, info.y + info.height});
                    drawAlignmentPairs(*overlay, projection, *operation, panel, label_size);
                }
                const auto count = picked_points.size();
                if (pointPickHoverAvailable(frame)) {
                    if (const auto point = operation->previewPoint(frame.mouse_pos)) {
                        const auto& info = frame.panel.info;
                        const lfs::rendering::ScreenOverlayRenderer::ScopedClipRect pane_clip(
                            *overlay, {info.x, info.y}, {info.x + info.width, info.y + info.height});
                        const auto slot = operation->nextPointColorSlot(info.panel);
                        drawPointPickPreview(*overlay, frame.panel, *point, alignmentPairColor(slot),
                                             label_size, std::to_string(slot + 1));
                    }
                }
                const auto left = SplitViewPanelId::Left;
                const auto right = SplitViewPanelId::Right;
                auto hint_panel = left;
                std::string hint = LOC(complete >= 3 ? "align.pair_ready" : "align.pair_start_either");
                const auto* target = operation->targetPair(left);
                if (!target) {
                    hint_panel = right;
                    target = operation->targetPair(right);
                }
                if (target) {
                    hint = LOCF(hint_panel == left ? "align.pair_match_left" : "align.pair_mobile", target->slot + 1);
                } else {
                    hint_panel = left;
                }
                auto projection = pointPickOverlayFrame(*tool_context_, hint_panel).panel;
                projection.info.height -= role_label_space;
                auto help = count ? LOCF("align.pair_edit_help",
                                         pointPickShortcut(input::Action::DELETE_SELECTED),
                                         pointPickShortcut(input::Action::UNDO),
                                         pointPickShortcut(input::Action::CANCEL_POLYGON))
                            : operation->canUndoPointEdit()
                                ? LOCF("align.pair_recover_help", pointPickShortcut(input::Action::UNDO))
                                : std::string(LOC("align.auto_help"));
                if (const auto running = operation->autoAlignProgress()) {
                    hint = LOCF("align.auto_running", static_cast<int>(100.0f * *running));
                    help = LOC("align.auto_running_help");
                }
                const auto side = splitViewPanelIndex(hint_panel);
                if (std::ranges::count_if(operation->pairs(), [side](const auto& pair) { return !pair.endpoints[side]; }) > 1) {
                    const auto previous = pointPickShortcut(input::Action::ALIGN_PREVIOUS_PAIR);
                    const auto next = pointPickShortcut(input::Action::ALIGN_NEXT_PAIR);
                    if (!previous.empty() && !next.empty())
                        help += "\n" + LOCF("align.pair_choose_help", previous, next);
                }
                drawPointPickHud(*overlay, projection, hint, progress, point_state.getStatusMessage(), help);
            } else {
                auto projection = pointPickOverlayFrame(
                                      *tool_context_, alignment->compositePanel().value_or(SplitViewPanelId::Right))
                                      .panel;
                if (alignment->display_mode == op::ModelAlignmentDisplayMode::Wipe) {
                    auto& info = projection.info;
                    if (const auto divider = renderer->getSplitDividerScreenX({info.x, info.y}, {info.width, info.height})) {
                        const float left_width = *divider - info.x;
                        const float right_width = info.width - left_width;
                        if (right_width > left_width)
                            info.x = *divider;
                        info.width = std::max(left_width, right_width);
                    }
                }
                projection.info.height -= role_label_space;
                drawPointPickHud(*overlay, projection, LOC("align.pair_preview"),
                                 operation->hasAutoFit() ? std::string(LOC("align.auto_found")) : progress,
                                 &operation->feedback().summary);
            }
            return;
        }
        const bool in_review = picked_points.size() == 3;
        // Review keeps the view captured with the picks. The live triangle uses what the next
        // pick would capture: the pick panel's camera, whichever panel the mouse is over.
        const auto picker = std::dynamic_pointer_cast<const op::AlignPickPointOperator>(
            op::operators().activeCppModal(op::BuiltinOp::AlignPickPoint));
        op::AlignViewFacing facing{panel_proj.viewport.camera.t,
                                   lfs::rendering::cameraBackward(panel_proj.viewport.camera.R),
                                   panel_proj.orthographic};
        if (picker) {
            facing = in_review ? picker->capturedFacing() : picker->pickPanelFacing();
        } else if (in_review) {
            facing.camera_pos = services().getAlignCameraPosition();
        }
        if (const auto* level = picker && picker->autoLevel() ? &*picker->autoLevel() : nullptr) {
            const char* hint = "align.auto_level_uncertain";
            if (!services().getAlignPreviewEnabled())
                hint = "align.auto_level_original";
            else if (level->confidence == geometry::LevelConfidence::PhotosDisagree)
                hint = "align.auto_level_photos_disagree";
            else if (level->confidence == geometry::LevelConfidence::Reliable && level->current == 0)
                hint = "align.auto_level_found";
            std::string help;
            if (services().getAlignPreviewEnabled())
                help = LOCF("align.auto_level_help", pointPickShortcut(input::Action::CANCEL_POLYGON));
            if (services().getAlignPreviewEnabled() && !level->choices[level->current].floor_found)
                help += " " + std::string(LOC("align.auto_level_no_height"));
            drawPointPickHud(*overlay, panel_proj, LOC(hint),
                             LOCF("align.auto_level_direction", level->current + 1, level->choices.size()),
                             services().alignPointPick().getStatusMessage(), help);
            return;
        }
        const auto snap_target_world =
            sm ? op::resolveAlignSnapTargetWorld(*sm) : std::optional<glm::mat4>{};

        drawPointMarkers(*overlay, panel_proj, picked_points, selected_point, SPHERE_COLOR, label_size);

        if (in_review) {
            drawTrianglePreview(*overlay, panel_proj,
                                picked_points[0], picked_points[1], picked_points[2],
                                facing, label_size, true, snap_target_world);
        }

        const auto cancel_key = pointPickShortcut(input::Action::CANCEL_POLYGON);
        const auto hint = services().getAlignPreviewEnabled()
                              ? LOCF("align.hint_preview", cancel_key)
                          : in_review ? LOCF(lichtfeld::Strings::Align::HINT_REVIEW, cancel_key)
                                      : LOCF(lichtfeld::Strings::Align::HINT_PICKING,
                                             pointPickShortcut(input::Action::DELETE_SELECTED),
                                             pointPickShortcut(input::Action::REMOVE_LAST_POINT), cancel_key);
        drawPointPickHud(*overlay, panel_proj, hint,
                         LOCF(lichtfeld::Strings::Align::POINTS_COUNT, lfs::core::format_count(picked_points.size())),
                         services().alignPointPick().getStatusMessage(),
                         in_review ? LOC(services().getAlignEdgeToAxisEnabled() ? "align.edge_on_help" : "align.edge_off_help") : "");

        if (frame.over_gui)
            return;

        bool drew_live_triangle = false;
        if (const auto hover = drawPointPickHover(*overlay, op::BuiltinOp::AlignPickPoint, frame,
                                                  picked_points.size(),
                                                  SPHERE_COLOR, label_size)) {
            const auto& preview_point = *hover;
            if (picked_points.size() == 2) {
                drawTrianglePreview(*overlay, panel_proj,
                                    picked_points[0], picked_points[1], preview_point,
                                    facing, label_size, false, snap_target_world);
                drew_live_triangle = true;
            }
        }

        if (!in_review && !drew_live_triangle && picked_points.size() == 2) {
            const ScopedPanelClip panel_clip(*overlay, panel_proj);
            drawEdgeLengthLabels(*overlay, panel_proj,
                                 {picked_points[0], picked_points[1]},
                                 toOverlay(t.overlay.text), label_size);
        }

        const char* instruction_key = nullptr;
        switch (picked_points.size()) {
        case 0: instruction_key = lichtfeld::Strings::Align::CLICK_1ST; break;
        case 1: instruction_key = lichtfeld::Strings::Align::CLICK_2ND; break;
        case 2: instruction_key = lichtfeld::Strings::Align::CLICK_3RD; break;
        default: break;
        }
        if (instruction_key) {
            drawLabel(*overlay, {mouse_pos.x + 15.0f, mouse_pos.y - 10.0f},
                      LOC(instruction_key), toOverlay(t.overlay.text), label_size);
        }
    }

    void AlignTool::onEnabledChanged(bool enabled) {
        if (tool_context_ && tool_context_->getRenderingManager())
            tool_context_->getRenderingManager()->setExactSurfacePicking(enabled);
        if (enabled) {
            forceGridOn();
        } else {
            if (op::operators().activeModalId() == op::to_string(op::BuiltinOp::AlignPickPoint)) {
                op::operators().cancelModalOperator();
            }
            restoreGridIfNeeded();
            services().alignPointPick().clearPickedPoints();
        }
        if (tool_context_) {
            tool_context_->requestRender();
        }
    }

} // namespace lfs::vis::tools
