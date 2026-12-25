/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "tool_base.hpp"
#include <algorithm>
#include <cstdint>
#include <glm/glm.hpp>
#include <optional>

namespace lfs::vis::tools {

    // Near and far depth of a filter box, whose frame looks down -Z. Nullopt for the box of a
    // view whose range was never set.
    [[nodiscard]] LFS_VIS_API std::optional<DepthFilterRange> depthFilterRangeOfBox(const glm::vec3& box_min,
                                                                                    const glm::vec3& box_max);

    class LFS_VIS_API SelectionTool : public ToolBase {
    public:
        // Camera-to-pivot distance of the default home view.
        static constexpr float kDefaultHomeDistance = 8.544091f;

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

        // Depth filter: keeps splats between the near and far depth inside the screen window
        // of the 3D view. The range is signed in an orthographic view, which also shows what
        // lies behind the camera position.
        [[nodiscard]] bool isDepthFilterEnabled() const { return depth_filter_enabled_; }
        [[nodiscard]] float getDepthNear() const { return depth_near_; }
        [[nodiscard]] float getDepthFar() const { return depth_far_; }
        [[nodiscard]] bool isDepthRangeConfigured() const { return depth_range_configured_; }
        [[nodiscard]] bool isDepthFilterOrthographic() const;
        // Stable scene-scale reference distance (home camera-to-pivot distance) for UI depth sliders.
        [[nodiscard]] float getDepthFilterReferenceDistance() const;
        void setDepthFilterEnabled(bool enabled);
        // The screen window gives the lateral extent. An explicit half width is only reported
        // back until the window is applied again; nullopt or 0 derives it from the window.
        void setDepthFilterRange(bool enabled, float depth_near, float depth_far,
                                 std::optional<float> informational_half_width = std::nullopt);
        // Project restore: takes near and far from a saved depth box and leaves the enabled state alone.
        void restoreDepthFilterBox(const glm::vec3& box_min, const glm::vec3& box_max);
        void resetDepthFilterForNewScene();
        // Writes the filter to the active 3D view, also while the tool is inactive.
        void syncDepthFilterToRenderSettings(bool update_transform = true);
        void toggleDepthFilter() { setDepthFilterEnabled(!depth_filter_enabled_); }
        void adjustDepthFar(float scale);
        void adjustWindowScale(float factor);
        void syncDepthFilterToCamera(ViewId view, const Viewport& viewport);
        void syncViewSettings();
        // The one per-frame filter update. Runs right before the scene is drawn, so no camera,
        // divider or projection change shows a frame-old box.
        void syncFiltersBeforeRender();
        void setDepthWindowDragInProgress(bool in_progress);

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
        void restoreDepthFilterRange(float depth_near, float depth_far, bool configured = true);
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
        ViewId depth_projection_view_ = kNoView;
        bool depth_filter_enabled_ = false;
        bool depth_range_configured_ = false;
        float depth_near_ = 0.0f;
        float depth_far_ = kDefaultDepthFilterFar;
        int depth_window_drag_count_ = 0;
        std::uint64_t depth_projection_generation_ = 0;

        // Crop filter
        bool crop_filter_enabled_ = false;
        bool restrict_to_selected_nodes_ = true;
        bool preserve_restored_render_state_ = false;

        static constexpr float DEPTH_MIN = kDepthFilterMinRange;
        static constexpr float DEPTH_MAX = kDepthFilterMaxDistance;

        void storeDepthFilterRange(float depth_near, float depth_far, bool signed_near);
        void readDepthFilterRange(const RenderSettings& settings);
        [[nodiscard]] float computeInitialFocusDistance() const;
        // Fits the filter box of these settings to the window and camera of the active 3D view.
        void writeDepthFilterBox(RenderSettings& settings,
                                 std::optional<float> informational_half_width = std::nullopt) const;
        void applySelectionFilterSettings(
            const ToolContext& ctx,
            std::optional<float> informational_half_width = std::nullopt);
        void noteOwnDepthWrite(const RenderingManager& rm);
        void clearSelectionRenderState(const ToolContext& ctx) const;
        void refreshDepthNearFarFromProjection(const ToolContext& ctx);
    };

} // namespace lfs::vis::tools
