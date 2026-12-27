/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "internal/viewport.hpp"
#include "rendering_types.hpp"
#include <memory>
#include <mutex>
#include <optional>

namespace lfs::vis {
    class SceneManager;
    struct FrameResources;
} // namespace lfs::vis

namespace lfs::core {
    class Camera;
} // namespace lfs::core

namespace lfs::vis {

    namespace detail {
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
            const glm::mat4& scene_transform);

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

    class LFS_VIS_API SplitViewService {
    public:
        struct SavedViewportProjection {
            float focal_length_mm = lfs::rendering::DEFAULT_FOCAL_LENGTH_MM;
            bool equirectangular = false;
            bool orthographic = false;
            float ortho_scale = lfs::rendering::DEFAULT_ORTHO_SCALE;
        };

        struct ProjectionRestoreResult {
            bool restored = false;
            std::optional<bool> restore_equirectangular;
        };

        struct ModeChangeResult {
            SplitViewMode previous_mode = SplitViewMode::Disabled;
            SplitViewMode current_mode = SplitViewMode::Disabled;
            bool mode_changed = false;
            bool clear_viewport_output = false;
            bool render_settings_changed = false;
            std::optional<bool> restore_equirectangular;
        };

        [[nodiscard]] bool isActive(const RenderSettings& settings) const;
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
        void capturePreCameraViewProjection(const RenderSettings& settings);
        [[nodiscard]] bool hasPreCameraViewProjection() const noexcept { return pre_camera_view_projection_.has_value(); }
        void clearPreCameraViewProjection() noexcept { pre_camera_view_projection_.reset(); }
        [[nodiscard]] ProjectionRestoreResult restorePreCameraViewProjection(RenderSettings& settings);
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
        std::optional<SavedViewportProjection> pre_gt_projection_;
        std::optional<SavedViewportProjection> pre_camera_view_projection_;
        bool pre_gt_equirectangular_ = false;
        bool pre_gt_show_camera_frustums_ = false;
        bool gt_forced_camera_frustums_off_ = false;
        SplitViewPanelId focused_panel_ = SplitViewPanelId::Left;
        Viewport secondary_viewport_;
    };

} // namespace lfs::vis
