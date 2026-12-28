/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "point_pick_overlay.hpp"
#include "gui/gui_focus_state.hpp"
#include "input/sdl_coordinate_utils.hpp"
#include "operator/operator_registry.hpp"
#include "operator/ops/align_ops.hpp"
#include "operator/ops/point_pick_operator.hpp"
#include "operator/ops/scale_distance_ops.hpp"
#include "python/python_runtime.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "theme/theme.hpp"
#include <RmlUi/Core/StringUtilities.h>
#include <algorithm>

namespace lfs::vis::tools {

    namespace {
        [[nodiscard]] bool isIdeographic(const char32_t code) {
            return (code >= 0x2E80 && code <= 0x9FFF) || (code >= 0xF900 && code <= 0xFAFF) ||
                   (code >= 0xFF00 && code <= 0xFFEF);
        }

        [[nodiscard]] bool canBreakBetween(const char32_t before, const char32_t after) {
            constexpr std::u32string_view kNoLineStart = U"\u3001\u3002\uFF0C\uFF0E\uFF1A\uFF1B\uFF01\uFF1F"
                                                         U"\uFF09\u300D\u300F\u3011\u300B\u30FC,.:;!?)/";
            constexpr std::u32string_view kNoLineEnd = U"\uFF08\u300C\u300E\u3010\u300A(/";
            return (isIdeographic(before) || isIdeographic(after)) &&
                   !kNoLineStart.contains(after) && !kNoLineEnd.contains(before);
        }
    } // namespace

    [[nodiscard]] std::string pointPickShortcut(const input::Action action) {
        const auto* const controller = InputController::instance();
        return controller ? controller->getBindings().getLocalizedTriggerDescription(action, input::ToolMode::ALIGN)
                          : std::string{};
    }

    [[nodiscard]] lfs::rendering::ScreenOverlayRenderer* getOverlayRenderer(const ToolContext& ctx) {
        auto* const rm = ctx.getRenderingManager();
        return rm ? rm->getScreenOverlayRenderer() : nullptr;
    }

    void drawLabel(lfs::rendering::ScreenOverlayRenderer& overlay, const glm::vec2& pos,
                   const char* text, const lfs::rendering::OverlayColor& color, float size) {
        const auto extent = overlay.measureText(text, size);
        const glm::vec2 padding(4.0f, 3.0f);
        overlay.addRectFilled(pos - padding, pos + extent + padding,
                              toOverlay(theme().overlay.background, 0.96f));
        overlay.addText(pos, text, color, size);
    }

    std::vector<std::string> wrapHint(lfs::rendering::ScreenOverlayRenderer& overlay,
                                      std::string_view text, float size, float width) {
        std::vector<std::string> lines;
        while (!text.empty()) {
            size_t end = 0, last_break = 0;
            char32_t previous = 0;
            while (end < text.size()) {
                size_t next = end + 1;
                while (next < text.size() && (static_cast<unsigned char>(text[next]) & 0xc0) == 0x80)
                    ++next;
                const auto code = static_cast<char32_t>(
                    Rml::StringUtilities::ToCharacter(text.data() + end, text.data() + text.size()));
                if (end > 0 && canBreakBetween(previous, code))
                    last_break = end;
                if (end > 0 && overlay.measureText(text.substr(0, next), size).x > width)
                    break;
                if (text[end] == ' ')
                    last_break = end;
                previous = code;
                end = next;
            }
            if (end < text.size() && last_break > 0)
                end = last_break;
            lines.emplace_back(text.substr(0, end));
            text.remove_prefix(end);
            while (!text.empty() && text.front() == ' ')
                text.remove_prefix(1);
        }
        return lines;
    }

    [[nodiscard]] std::optional<PanelProjection> resolvePanelProjection(const ToolContext& ctx,
                                                                        const glm::vec2& screen_point,
                                                                        const float fallback_focal_length_mm,
                                                                        const std::optional<SplitViewPanelId> panel) {
        auto* const rm = ctx.getRenderingManager();
        if (!rm) {
            return std::nullopt;
        }

        const auto& bounds = ctx.getViewportBounds();
        const glm::vec2 viewport_pos(bounds.x, bounds.y);
        const glm::vec2 viewport_size(bounds.width, bounds.height);
        const auto panel_info = rm->resolveViewerPanel(
            ctx.getViewport(),
            viewport_pos,
            viewport_size,
            screen_point, panel);
        if (!panel_info || !panel_info->valid()) {
            return std::nullopt;
        }

        PanelProjection proj{};
        proj.info = *panel_info;
        const auto settings = rm->getSettings();
        proj.focal_length_mm = settings.focal_length_mm;
        if (proj.focal_length_mm <= 0.0f) {
            proj.focal_length_mm = fallback_focal_length_mm;
        }
        proj.orthographic = settings.orthographic;
        // Markers are projected in the panel's render pixels.
        proj.ortho_scale = panel_info->renderOrthoScale(settings.ortho_scale);

        proj.viewport = *panel_info->viewport;
        proj.viewport.windowSize = {panel_info->render_width, panel_info->render_height};
        proj.screen_scale_x = panel_info->width / static_cast<float>(std::max(panel_info->render_width, 1));
        proj.screen_scale_y = panel_info->height / static_cast<float>(std::max(panel_info->render_height, 1));
        return proj;
    }

    [[nodiscard]] glm::vec2 renderToScreen(const PanelProjection& proj, const glm::vec2& render_point) {
        return {proj.info.x + render_point.x * proj.screen_scale_x,
                proj.info.y + render_point.y * proj.screen_scale_y};
    }

    [[nodiscard]] ProjectedScreen projectToScreenChecked(const PanelProjection& proj,
                                                         const glm::vec3& world_pos) {
        const auto projected = lfs::rendering::projectWorldPoint(
            proj.viewport.camera.R,
            proj.viewport.camera.t,
            proj.viewport.windowSize,
            world_pos,
            proj.focal_length_mm,
            proj.orthographic,
            proj.ortho_scale);
        if (!projected) {
            return {};
        }
        return {renderToScreen(proj, glm::vec2(projected->x, projected->y)), true};
    }

    [[nodiscard]] float markerScreenRadius(const glm::vec3& world_pos, const PanelProjection& panel_proj) {
        return op::pointPickMarkerScreenRadius(
            world_pos,
            panel_proj.viewport.getViewMatrix(),
            panel_proj.viewport.getProjectionMatrix(panel_proj.focal_length_mm),
            static_cast<float>(panel_proj.viewport.windowSize.y),
            panel_proj.orthographic,
            panel_proj.ortho_scale,
            panel_proj.screen_scale_x,
            panel_proj.screen_scale_y);
    }

    PointPickOverlayFrame pointPickOverlayFrame(const ToolContext& ctx, const std::optional<SplitViewPanelId> panel) {
        float mx = 0.0f;
        float my = 0.0f;
        input::mouseStateInPixels(ctx.getWindow(), &mx, &my);
        const glm::vec2 mouse_pos{mx, my};
        auto* const rendering_manager = ctx.getRenderingManager();
        const float fallback_focal_length_mm = rendering_manager
                                                   ? rendering_manager->getFocalLengthMm()
                                                   : lfs::rendering::DEFAULT_FOCAL_LENGTH_MM;
        const bool over_gui = gui::guiFocusState().want_capture_mouse;

        const auto& bounds = ctx.getViewportBounds();

        const auto panel_proj_opt = resolvePanelProjection(
            ctx,
            mouse_pos,
            fallback_focal_length_mm, panel);

        const glm::ivec2 rendered_size = rendering_manager
                                             ? rendering_manager->getRenderedSize()
                                             : glm::ivec2(0, 0);
        const int fallback_render_width =
            rendered_size.x > 0 ? rendered_size.x : std::max(ctx.getViewport().windowSize.x, 1);
        const int fallback_render_height =
            rendered_size.y > 0 ? rendered_size.y : std::max(ctx.getViewport().windowSize.y, 1);

        PanelProjection panel_proj_fallback{};
        panel_proj_fallback.info.panel = SplitViewPanelId::Left;
        panel_proj_fallback.info.viewport = &ctx.getViewport();
        panel_proj_fallback.info.x = bounds.x;
        panel_proj_fallback.info.y = bounds.y;
        panel_proj_fallback.info.width = bounds.width;
        panel_proj_fallback.info.height = bounds.height;
        panel_proj_fallback.info.render_width = fallback_render_width;
        panel_proj_fallback.info.render_height = fallback_render_height;
        panel_proj_fallback.focal_length_mm = fallback_focal_length_mm;
        if (rendering_manager) {
            const auto settings = rendering_manager->getSettings();
            panel_proj_fallback.focal_length_mm = settings.focal_length_mm;
            panel_proj_fallback.orthographic = settings.orthographic;
            panel_proj_fallback.ortho_scale = panel_proj_fallback.info.renderOrthoScale(settings.ortho_scale);
        }
        panel_proj_fallback.viewport = ctx.getViewport();
        panel_proj_fallback.viewport.windowSize = {fallback_render_width, fallback_render_height};
        panel_proj_fallback.screen_scale_x = bounds.width / static_cast<float>(fallback_render_width);
        panel_proj_fallback.screen_scale_y = bounds.height / static_cast<float>(fallback_render_height);

        return {mouse_pos, panel_proj_opt ? *panel_proj_opt : panel_proj_fallback, panel_proj_opt.has_value(), over_gui};
    }

    void drawPointMarker(lfs::rendering::ScreenOverlayRenderer& overlay, const PanelProjection& panel_proj,
                         const glm::vec3& world, bool selected, const lfs::rendering::OverlayColor& color,
                         float label_size, std::string_view label, bool translucent) {
        const auto projected = projectToScreenChecked(panel_proj, world);
        if (!projected.valid)
            return;
        const ScopedPanelClip panel_clip(overlay, panel_proj);
        const auto& t = theme();
        const auto& screen_pos = projected.pos;
        const float radius = markerScreenRadius(world, panel_proj);
        auto fill = color;
        if (translucent)
            fill.a *= 0.22f;
        overlay.addCircleFilled(screen_pos, radius, fill, 32);
        if (translucent) {
            overlay.addCircleFilled(screen_pos, 2.0f, toOverlay(t.overlay.text), 12);
            overlay.addCircle(screen_pos, radius, toOverlay(t.overlay.background, 0.85f), 32, selected ? 5.0f : 3.5f);
        }
        const auto outline = translucent ? color : (selected ? toOverlay(t.palette.primary) : toOverlay(t.overlay.text));
        overlay.addCircle(screen_pos, radius, outline, 32, selected ? 2.5f : 1.5f);
        const auto label_pos = translucent ? screen_pos + glm::vec2(radius + 4.0f, -6.0f) : screen_pos - glm::vec2(4.0f, 6.0f);
        overlay.addText(label_pos, label, toOverlay(t.overlay.text), label_size);
    }

    void drawPointMarkers(lfs::rendering::ScreenOverlayRenderer& overlay, const PanelProjection& panel_proj,
                          const std::vector<glm::vec3>& points, std::optional<int> selected,
                          const lfs::rendering::OverlayColor& color, float label_size) {
        for (size_t i = 0; i < points.size(); ++i)
            drawPointMarker(overlay, panel_proj, points[i], selected == static_cast<int>(i), color,
                            label_size, std::to_string(i + 1), false);
    }

    void drawPointPickHud(lfs::rendering::ScreenOverlayRenderer& overlay, const PanelProjection& panel_proj,
                          std::string_view hint, const std::string& count_text, const std::string* status,
                          std::string_view option_text) {
        const auto& t = theme();
        const float ui_scale = t.fonts.base_size / 13.0f;
        const float info_x = panel_proj.info.x + 56.0f * ui_scale;
        const float hud_size = std::max(t.fonts.base_size, 14.0f * ui_scale);
        const float padding = 10.0f * ui_scale;
        const float max_width = std::max(40.0f, std::min(560.0f * ui_scale,
                                                         panel_proj.info.width - (info_x - panel_proj.info.x) - 2.0f * padding));
        const auto lines = wrapHint(overlay, hint, hud_size, max_width);
        const auto option_lines = option_text.empty() ? std::vector<std::string>{}
                                                      : wrapHint(overlay, option_text, hud_size, max_width);
        float width = overlay.measureText(count_text, t.fonts.large_size).x;
        for (const auto& line : lines)
            width = std::max(width, overlay.measureText(line, hud_size).x);
        const auto status_lines = status ? wrapHint(overlay, *status, hud_size, max_width)
                                         : std::vector<std::string>{};
        for (const auto& line : status_lines)
            width = std::max(width, overlay.measureText(line, hud_size).x);
        for (const auto& line : option_lines)
            width = std::max(width, overlay.measureText(line, hud_size).x);
        const float line_height = hud_size + 5.0f * ui_scale;
        const float height = t.fonts.large_size + 8.0f * ui_scale +
                             (lines.size() + option_lines.size() + status_lines.size()) * line_height;
        const glm::vec2 hud_pos(info_x, std::max(panel_proj.info.y + padding,
                                                 panel_proj.info.y + panel_proj.info.height - height - padding - 12.0f * ui_scale));
        overlay.addRectFilled(hud_pos - glm::vec2(padding),
                              hud_pos + glm::vec2(width + padding, height + padding),
                              toOverlay(t.overlay.background, 0.96f));
        overlay.addText(hud_pos, count_text.c_str(), toOverlay(t.overlay.text), t.fonts.large_size);
        glm::vec2 text_pos(hud_pos.x, hud_pos.y + t.fonts.large_size + 8.0f * ui_scale);
        for (const auto& line : lines) {
            overlay.addText(text_pos, line.c_str(), toOverlay(t.overlay.text), hud_size);
            text_pos.y += line_height;
        }
        for (const auto& line : option_lines) {
            overlay.addText(text_pos, line.c_str(), toOverlay(t.overlay.text), hud_size);
            text_pos.y += line_height;
        }
        for (const auto& line : status_lines) {
            overlay.addText(text_pos, line.c_str(), toOverlay(t.palette.warning), hud_size);
            text_pos.y += line_height;
        }
    }

    bool pointPickHoverAvailable(const PointPickOverlayFrame& frame) {
        if (!frame.has_panel || frame.over_gui)
            return false;
        const auto* controller = InputController::instance();
        if (!controller || !controller->isCameraNavigating())
            return true;
        if (!controller->isCameraDragging())
            lfs::python::request_redraw_after(1.0 / 60.0);
        return false;
    }

    void drawPointPickPreview(lfs::rendering::ScreenOverlayRenderer& overlay, const PanelProjection& projection,
                              const glm::vec3& point, const lfs::rendering::OverlayColor& color,
                              const float label_size, const std::string_view label) {
        const auto screen = projectToScreenChecked(projection, point);
        if (!screen.valid)
            return;
        const float radius = markerScreenRadius(point, projection);
        const auto& panel = projection.info;
        const glm::vec2 origin(panel.x, panel.y);
        overlay.setSurfaceHover({
            .center = screen.pos,
            .panel = {origin, origin + glm::vec2(panel.width, panel.height)},
            .color = {color.r, color.g, color.b, 0.62f},
            .radius = std::max(26.0f * getThemeDpiScale(), radius + 16.0f * getThemeDpiScale()),
            .view_depth = -(projection.viewport.getViewMatrix() * glm::vec4(point, 1.0f)).z,
            .right_panel = panel.panel == SplitViewPanelId::Right,
        });
        const ScopedPanelClip panel_clip(overlay, projection);
        overlay.addCircleFilled(screen.pos, radius, toOverlay(color, 0.6f), 32);
        overlay.addCircle(screen.pos, radius, toOverlay(theme().palette.text, 0.6f), 32, 1.5f);
        const auto size = overlay.measureText(label, label_size);
        overlay.addText(screen.pos - 0.5f * size, label, toOverlay(theme().palette.text, 0.7f), label_size);
    }

    std::optional<glm::vec3> drawPointPickHover(lfs::rendering::ScreenOverlayRenderer& overlay,
                                                const op::BuiltinOp tool,
                                                const PointPickOverlayFrame& frame,
                                                const size_t point_count,
                                                const lfs::rendering::OverlayColor& color, const float label_size) {
        overlay.addCircle(frame.mouse_pos, 5.0f, toOverlay(color, 0.8f), 16, 2.0f);
        if (!pointPickHoverAvailable(frame))
            return std::nullopt;
        const auto& registry = op::operators();
        std::optional<glm::vec3> point;
        if (const auto picker = std::dynamic_pointer_cast<const op::PointPickOperator>(registry.activeCppModal(tool))) {
            point = picker->previewPoint(frame.mouse_pos);
        } else if (!registry.hasModalOperator()) {
            // These operators become modal on the first press. Sample the first
            // hover with the same operator type, without starting an edit.
            if (tool == op::BuiltinOp::AlignPickPoint)
                point = op::AlignPickPointOperator{}.previewPoint(frame.mouse_pos);
            else if (tool == op::BuiltinOp::ScaleDistancePickPoint)
                point = op::ScaleDistancePickPointOperator{}.previewPoint(frame.mouse_pos);
        }
        if (point)
            drawPointPickPreview(overlay, frame.panel, *point, color, label_size, std::to_string(point_count + 1));
        return point;
    }

} // namespace lfs::vis::tools
