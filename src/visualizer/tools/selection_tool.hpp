/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "tool_base.hpp"
#include <algorithm>
#include <glm/glm.hpp>

namespace lfs::vis::tools {

    class LFS_VIS_API SelectionTool : public ToolBase {
    public:
        SelectionTool();
        ~SelectionTool() override = default;

        [[nodiscard]] std::string_view getName() const override { return "Selection Tool"; }
        [[nodiscard]] std::string_view getDescription() const override { return "Paint to select Gaussians"; }

        bool initialize(const ToolContext& ctx) override;
        void shutdown() override;
        void update(const ToolContext& ctx) override;
        void renderUI(const lfs::vis::gui::UIContext& ui_ctx, bool* p_open) override;

        [[nodiscard]] float getBrushRadius() const { return brush_radius_; }
        void setBrushRadius(float radius) { brush_radius_ = std::clamp(radius, 1.0f, 500.0f); }

        void cancelSelectionGesture();

        // Depth filter: keeps the splats whose depth along the camera axis lies between near
        // and far, across the whole viewport. In an orthographic view near may be negative,
        // since that view also shows splats behind the camera position.
        [[nodiscard]] bool isDepthFilterEnabled() const { return depth_filter_enabled_; }
        [[nodiscard]] float getDepthNear() const { return depth_near_; }
        [[nodiscard]] float getDepthFar() const { return depth_far_; }
        // Half width of an explicitly requested camera-aligned box, 0 for the whole viewport.
        [[nodiscard]] float getDepthFrustumHalfWidth() const { return depth_box_half_width_; }
        void setDepthFilterEnabled(bool enabled);
        // A positive frustum_half_width narrows the range to a camera-aligned box of that half width.
        void setDepthFilterRange(bool enabled, float depth_near, float depth_far, float frustum_half_width = 0.0f);
        // Project restore: takes near and far from a saved depth box. Its lateral extents
        // were never a user setting and are dropped. Leaves the enabled state alone.
        void restoreDepthFilterBox(const glm::vec3& box_min, const glm::vec3& box_max);
        void toggleDepthFilter() { setDepthFilterEnabled(!depth_filter_enabled_); }
        void adjustDepthFar(float scale);
        void syncDepthFilterToCamera(const Viewport& viewport);
        // The split panel the user selects in owns the depth filter; camera navigation in the other panel does not.
        [[nodiscard]] SplitViewPanelId getFilterPanel() const { return filter_panel_; }
        void setFilterPanel(SplitViewPanelId panel);
        void restoreFilterPanel(SplitViewPanelId panel) { filter_panel_ = panel; }

        // Crop filter (use scene crop box/ellipsoid as selection filter)
        [[nodiscard]] bool isCropFilterEnabled() const { return crop_filter_enabled_; }
        void setCropFilterEnabled(bool enabled);
        void toggleCropFilter() { setCropFilterEnabled(!crop_filter_enabled_); }
        [[nodiscard]] bool restrictToSelectedNodes() const {
            return restrict_to_selected_nodes_;
        }
        // Project restore runs after VIEW render state has been staged. Set
        // preference owners without recomputing the saved depth transform from
        // the current camera or emitting an in-progress tool gesture.
        void restoreProjectPreferences(
            float brush_radius,
            bool crop_filter,
            bool depth_filter,
            bool restrict_to_selected_nodes) {
            setBrushRadius(brush_radius);
            crop_filter_enabled_ = crop_filter;
            depth_filter_enabled_ = depth_filter;
            restrict_to_selected_nodes_ =
                restrict_to_selected_nodes;
            armPreserveRestoredRenderState();
        }
        // The configured range outlives a disabled filter, so a project restores it on its own.
        void restoreDepthFilterRange(float depth_near, float depth_far, float frustum_half_width);
        void armPreserveRestoredRenderState() {
            preserve_restored_render_state_ = true;
        }

    protected:
        void onEnabledChanged(bool enabled) override;

    private:
        glm::vec2 last_mouse_pos_{0.0f};
        float brush_radius_ = 20.0f;
        const ToolContext* tool_context_ = nullptr;

        // Depth filter
        bool depth_filter_enabled_ = false;
        float depth_near_ = 0.0f;
        float depth_far_ = kDefaultDepthFilterFar;
        float depth_box_half_width_ = 0.0f;
        SplitViewPanelId filter_panel_ = SplitViewPanelId::Left;

        // Crop filter
        bool crop_filter_enabled_ = false;
        bool restrict_to_selected_nodes_ = true;
        bool preserve_restored_render_state_ = false;

        static constexpr float DEPTH_MIN = kDepthFilterMinRange;
        static constexpr float DEPTH_MAX = kDepthFilterMaxDistance;

        void storeDepthFilterRange(float depth_near, float depth_far, float frustum_half_width, bool signed_near);
        [[nodiscard]] bool orthographicView() const;
        // The one place the filter volume is built, in the frame of the camera it follows.
        [[nodiscard]] DepthFilterVolume depthFilterVolume(const ToolContext& ctx, bool orthographic) const;
        void applySelectionFilterSettings(const ToolContext& ctx) const;
        void applySelectionFilterSettings(const ToolContext& ctx, const Viewport& filter_camera) const;
        void clearSelectionRenderState(const ToolContext& ctx) const;
    };

} // namespace lfs::vis::tools
