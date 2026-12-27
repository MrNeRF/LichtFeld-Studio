/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "internal/viewport.hpp"
#include "operator/operator_id.hpp"
#include "rendering/screen_overlay_renderer.hpp"
#include "tools/tool_base.hpp"
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace lfs::vis::tools {

    [[nodiscard]] lfs::rendering::OverlayColor toOverlay(const auto& c) {
        return {c.x, c.y, c.z, c.w};
    }

    [[nodiscard]] lfs::rendering::OverlayColor toOverlay(const auto& c, float alpha) {
        return {c.x, c.y, c.z, alpha};
    }

    [[nodiscard]] inline lfs::rendering::OverlayColor toOverlay(const lfs::rendering::OverlayColor& c, float alpha) {
        return {c.r, c.g, c.b, alpha};
    }

    // Splits text into lines no wider than width: at spaces, or next to a Chinese or Japanese
    // character, since those scripts do not separate words.
    [[nodiscard]] LFS_VIS_API std::vector<std::string> wrapHint(
        lfs::rendering::ScreenOverlayRenderer& overlay, std::string_view text, float size, float width);

    struct PanelProjection {
        lfs::vis::RenderingManager::ViewerPanelInfo info{};
        Viewport viewport;
        float focal_length_mm = lfs::rendering::DEFAULT_FOCAL_LENGTH_MM;
        bool orthographic = false;
        float ortho_scale = lfs::rendering::DEFAULT_ORTHO_SCALE;
        float screen_scale_x = 1.0f;
        float screen_scale_y = 1.0f;
    };
    // pos is meaningful only when valid: a point the panel camera cannot project must not be drawn.
    struct ProjectedScreen {
        glm::vec2 pos{-1000.0f, -1000.0f};
        bool valid = false;
    };

    // Clips world-space overlay geometry to the panel it is projected for, so a split view
    // never shows one panel's markers and lines over the other.
    class ScopedPanelClip {
    public:
        ScopedPanelClip(lfs::rendering::ScreenOverlayRenderer& overlay, const PanelProjection& proj)
            : clip_(overlay,
                    {proj.info.x, proj.info.y},
                    {proj.info.x + proj.info.width, proj.info.y + proj.info.height}) {}

    private:
        lfs::rendering::ScreenOverlayRenderer::ScopedClipRect clip_;
    };

    struct PointPickOverlayFrame {
        glm::vec2 mouse_pos;
        PanelProjection panel;
        bool has_panel;
        bool over_gui;
    };

    [[nodiscard]] std::string pointPickShortcut(input::Action action);
    [[nodiscard]] lfs::rendering::ScreenOverlayRenderer* getOverlayRenderer(const ToolContext& ctx);
    void drawLabel(lfs::rendering::ScreenOverlayRenderer& overlay, const glm::vec2& pos,
                   const char* text, const lfs::rendering::OverlayColor& color, float size);
    [[nodiscard]] ProjectedScreen projectToScreenChecked(const PanelProjection& proj, const glm::vec3& world_pos);
    [[nodiscard]] PointPickOverlayFrame pointPickOverlayFrame(const ToolContext& ctx,
                                                              std::optional<SplitViewPanelId> panel = std::nullopt);
    void drawPointMarker(lfs::rendering::ScreenOverlayRenderer& overlay, const PanelProjection& panel_proj,
                         const glm::vec3& world, bool selected, const lfs::rendering::OverlayColor& color,
                         float label_size, std::string_view label, bool translucent = false);
    void drawPointMarkers(lfs::rendering::ScreenOverlayRenderer& overlay, const PanelProjection& panel_proj,
                          const std::vector<glm::vec3>& points, std::optional<int> selected,
                          const lfs::rendering::OverlayColor& color, float label_size);
    void drawPointPickHud(lfs::rendering::ScreenOverlayRenderer& overlay, const PanelProjection& panel_proj,
                          std::string_view hint, const std::string& count_text, const std::string* status,
                          std::string_view option_text = {});
    [[nodiscard]] bool pointPickHoverAvailable(const PointPickOverlayFrame& frame);
    void drawPointPickPreview(lfs::rendering::ScreenOverlayRenderer& overlay, const PanelProjection& projection,
                              const glm::vec3& point, const lfs::rendering::OverlayColor& color,
                              float label_size, std::string_view label);
    [[nodiscard]] std::optional<glm::vec3> drawPointPickHover(lfs::rendering::ScreenOverlayRenderer& overlay,
                                                              op::BuiltinOp tool,
                                                              const PointPickOverlayFrame& frame, size_t point_count,
                                                              const lfs::rendering::OverlayColor& color, float label_size);

} // namespace lfs::vis::tools
