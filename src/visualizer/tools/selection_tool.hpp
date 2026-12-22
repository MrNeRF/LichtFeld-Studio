/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "tool_base.hpp"
#include <algorithm>
#include <glm/glm.hpp>
#include <optional>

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

        // Depth filter: keeps splats inside the active 3D depth box in the owner camera frame.
        // By default the GUI uses an automatic finite box so the wireframe outline, dimming,
        // and selection volume match identically; API callers may also request an explicit
        // fixed half-width (> 0) or an explicit unbounded viewport slab (0).
        [[nodiscard]] bool isDepthFilterEnabled() const { return depth_filter_enabled_; }
        [[nodiscard]] float getDepthNear() const { return depth_near_; }
        [[nodiscard]] float getDepthFar() const { return depth_far_; }
        // Explicit half-width override (0 for an unbounded slab or when using automatic finite sizing).
        [[nodiscard]] float getDepthFrustumHalfWidth() const { return depth_box_half_width_.value_or(0.0f); }
        [[nodiscard]] bool usesAutoDepthBox() const { return !depth_box_half_width_.has_value(); }
        [[nodiscard]] bool isDepthRangeConfigured() const { return depth_range_configured_; }
        [[nodiscard]] bool isDepthFilterOrthographic() const { return orthographicView(); }
        // Stable scene-scale reference distance (home camera-to-pivot distance) for UI depth sliders.
        [[nodiscard]] float getDepthFilterReferenceDistance() const;
        void setDepthFilterEnabled(bool enabled);
        // Updates enabled/near/far from the GUI while keeping explicit positive box widths
        // and recovering automatic finite sizing from a 0.0f unbounded slab.
        void setDepthFilterPanelRange(bool enabled, float depth_near, float depth_far);
        // Explicit API setter: 0 selects an unbounded viewport slab; positive selects a fixed box width.
        void setDepthFilterRange(bool enabled, float depth_near, float depth_far, float frustum_half_width = 0.0f);
        // Project restore: takes near and far from a saved depth box. Its lateral extents
        // were never a user setting and are dropped. Leaves the enabled state alone.
        void restoreDepthFilterBox(const glm::vec3& box_min, const glm::vec3& box_max);
        void resetDepthBoxToAuto() { depth_box_half_width_.reset(); }
        void resetDepthFilterForNewScene();
        void syncDepthFilterToRenderSettings(bool update_transform = true) const;
        void toggleDepthFilter();
        void adjustDepthFar(float scale);
        void syncDepthFilterToCamera(const Viewport& viewport);
        // The one per-frame filter update. Runs right before the scene is drawn, so no camera,
        // divider or projection change shows a frame-old box.
        void syncFiltersBeforeRender();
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
        void restoreDepthFilterRange(float depth_near, float depth_far, float frustum_half_width,
                                     bool auto_box = false, bool configured = true);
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
        bool depth_range_configured_ = false;
        float depth_near_ = 0.0f;
        float depth_far_ = kDefaultDepthFilterFar;
        // nullopt = automatic finite box; 0.0f = explicit unbounded slab; >0 = explicit fixed width.
        std::optional<float> depth_box_half_width_;
        SplitViewPanelId filter_panel_ = SplitViewPanelId::Left;

        // Crop filter
        bool crop_filter_enabled_ = false;
        bool restrict_to_selected_nodes_ = true;
        bool preserve_restored_render_state_ = false;

        static constexpr float DEPTH_MIN = kDepthFilterMinRange;
        static constexpr float DEPTH_MAX = kDepthFilterMaxDistance;

        void recoverAutoDepthBoxIfUnbounded();
        void storeDepthFilterRange(float depth_near, float depth_far,
                                   std::optional<float> frustum_half_width, bool signed_near);
        // Enabling in an independent split view hands the box to the focused pane.
        void switchDepthFilter(bool enabled);
        [[nodiscard]] bool orthographicView() const;
        [[nodiscard]] float computeInitialFocusDistance(
            const std::optional<RenderingManager::ViewerPanelInfo>& owner) const;
        // The one place the filter volume is built, in the frame of the camera it follows.
        [[nodiscard]] DepthFilterVolume depthFilterVolume(
            const ToolContext& ctx,
            const RenderSettings& settings,
            const std::optional<RenderingManager::ViewerPanelInfo>& owner,
            bool orthographic) const;
        void applySelectionFilterSettings(const ToolContext& ctx) const;
        void applySelectionFilterSettings(
            const ToolContext& ctx,
            const std::optional<RenderingManager::ViewerPanelInfo>& owner) const;
        void clearSelectionRenderState(const ToolContext& ctx) const;
    };

} // namespace lfs::vis::tools
