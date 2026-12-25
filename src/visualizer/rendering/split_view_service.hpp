/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/uuid.hpp"
#include "internal/viewport.hpp"
#include "rendering_types.hpp"
#include <array>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace lfs::vis {
    class SceneManager;
    struct FrameResources;
} // namespace lfs::vis

namespace lfs::core {
    class Camera;
} // namespace lfs::core

namespace lfs::vis {

    namespace detail {
        struct GTComparisonPixelRegion {
            glm::ivec2 origin{0, 0};
            glm::ivec2 full_extent{0, 0};
            std::optional<lfs::rendering::CameraIntrinsics> full_intrinsics;
        };

        struct SplitCompositeContentRect {
            int x = 0;
            int y = 0;
            int width = 0;
            int height = 0;
        };

        struct ResolvedGTCameraView {
            std::shared_ptr<lfs::core::Camera> active_camera;
            int active_view_index = -1;
        };

        [[nodiscard]] LFS_VIS_API glm::mat4 currentSceneTransform(SceneManager* const scene_manager,
                                                                  const int camera_uid);

        [[nodiscard]] LFS_VIS_API std::optional<GTRenderCamera> buildGTRenderCamera(
            const lfs::core::Camera& cam,
            glm::ivec2 render_size,
            const glm::mat4& scene_transform,
            std::optional<GTComparisonPixelRegion> pixel_region = std::nullopt);

        [[nodiscard]] LFS_VIS_API SplitCompositeContentRect resolveSplitCompositeContentRect(
            glm::ivec2 output_size,
            bool letterbox,
            glm::ivec2 content_size);

        [[nodiscard]] LFS_VIS_API glm::ivec2 gtComparisonOutputSize(
            glm::ivec2 viewport_size,
            float render_scale);

        [[nodiscard]] LFS_VIS_API glm::ivec2 gtComparisonPreviewSize(
            const lfs::core::Camera& camera,
            glm::ivec2 viewport_size);

        [[nodiscard]] LFS_VIS_API ResolvedGTCameraView resolveGTComparisonCameraView(
            const std::shared_ptr<lfs::core::Camera>& camera,
            int requested_view_index,
            bool undistort_enabled);
    } // namespace detail

    // What one panel of a split shows instead of the scene's own visibility and poses.
    struct IndependentPanelOverride {
        std::vector<core::Uuid> visible_nodes;
        std::vector<std::pair<core::Uuid, glm::mat4>> transforms;
    };
    struct IndependentSplitOverrides {
        std::array<IndependentPanelOverride, 2> panels;
        bool exact_surface_picking = false;
        bool wipe = false;
    };

    class LFS_VIS_API SplitViewService {
    public:
        struct ModeChangeResult {
            SplitViewMode previous_mode = SplitViewMode::Disabled;
            SplitViewMode current_mode = SplitViewMode::Disabled;
            bool mode_changed = false;
            bool clear_viewport_output = false;
            bool render_settings_changed = false;
            std::optional<bool> restore_equirectangular;
        };

        [[nodiscard]] bool isActive(const RenderSettings& settings) const;
        [[nodiscard]] std::optional<glm::ivec2> gtContentDimensions() const;
        [[nodiscard]] bool isGTComparisonActive(const RenderSettings& settings) const;
        [[nodiscard]] bool isIndependentDualActive(const RenderSettings& settings) const;
        [[nodiscard]] std::optional<std::array<SplitViewPanelLayout, 2>>
        panelLayouts(const RenderSettings& settings, int total_width) const;

        [[nodiscard]] ModeChangeResult toggleMode(RenderSettings& settings,
                                                  SplitViewMode target_mode,
                                                  const Viewport* primary_viewport = nullptr);
        [[nodiscard]] ModeChangeResult setMode(RenderSettings& settings,
                                               SplitViewMode target_mode,
                                               const Viewport* primary_viewport = nullptr);
        [[nodiscard]] ModeChangeResult setNodeComparisonNodes(RenderSettings& settings,
                                                              SceneManager* scene_manager,
                                                              std::optional<int32_t> left_node_id,
                                                              std::optional<int32_t> right_node_id,
                                                              bool enter_comparison = true);
        [[nodiscard]] ModeChangeResult setNodeComparisonNode(RenderSettings& settings,
                                                             SceneManager* scene_manager,
                                                             SplitViewPanelId panel,
                                                             std::optional<int32_t> node_id,
                                                             bool enter_comparison = true);
        [[nodiscard]] ModeChangeResult handleSceneLoaded(RenderSettings& settings);
        [[nodiscard]] ModeChangeResult handleSceneCleared(RenderSettings& settings);
        [[nodiscard]] ModeChangeResult handleComparableNodesChanged(RenderSettings& settings, SceneManager* scene_manager);
        void advanceSplitOffset(RenderSettings& settings);
        [[nodiscard]] SplitViewInfo getInfo() const;
        [[nodiscard]] std::optional<SplitViewInfo> getInfoIfChanged(std::uint64_t& generation) const;
        // Focused panel and the secondary viewport are main-thread-owned state used by
        // input, frame planning, and rendering on the UI thread. Only current_info_ is
        // mutex-protected because it is read from UI/status-bar code outside that path.
        void setFocusedPanel(SplitViewPanelId panel) { focused_panel_ = panel; }
        [[nodiscard]] SplitViewPanelId focusedPanel() const { return focused_panel_; }
        [[nodiscard]] Viewport& secondaryViewport() { return secondary_viewport_; }
        [[nodiscard]] const Viewport& secondaryViewport() const { return secondary_viewport_; }
        void updateInfo(const FrameResources& resources);

    private:
        enum class GTExitBehavior {
            PreserveCurrent,
            RestorePrevious
        };

        [[nodiscard]] bool hasValidGTContext() const;
        [[nodiscard]] ModeChangeResult transitionToMode(RenderSettings& settings,
                                                        SplitViewMode target_mode,
                                                        const Viewport* primary_viewport,
                                                        GTExitBehavior gt_exit_behavior);
        void clear();
        void clearGTContext();

        mutable std::mutex info_mutex_;
        SplitViewInfo current_info_;
        std::uint64_t info_generation_ = 0;
        std::optional<GTComparisonContext> gt_context_;
        bool pre_gt_equirectangular_ = false;
        bool pre_gt_show_camera_frustums_ = false;
        bool gt_forced_camera_frustums_off_ = false;
        SplitViewPanelId focused_panel_ = SplitViewPanelId::Left;
        Viewport secondary_viewport_;
    };

} // namespace lfs::vis
