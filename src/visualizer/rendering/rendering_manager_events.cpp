/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/error_bus.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/logger.hpp"
#include "core/scene.hpp"
#include "core/services.hpp"
#include "rendering_manager.hpp"
#include "scene/scene_manager.hpp"
#include "viewport_request_builder.hpp"
#include "visualizer/app_store.hpp"
#include <algorithm>
#include <cmath>
#include <utility>

namespace lfs::vis {

    using namespace lfs::core::events;

    namespace {

        [[nodiscard]] constexpr bool hasSceneMutation(const uint32_t flags, const lfs::core::Scene::MutationType type) {
            return (flags & static_cast<uint32_t>(type)) != 0;
        }

        [[nodiscard]] constexpr DirtyMask dirtyMaskForSceneMutations(const uint32_t flags) {
            using Mutation = lfs::core::Scene::MutationType;

            if (flags == 0 || hasSceneMutation(flags, Mutation::CLEARED)) {
                return DirtyFlag::ALL;
            }

            DirtyMask dirty = 0;
            if (hasSceneMutation(flags, Mutation::NODE_ADDED) ||
                hasSceneMutation(flags, Mutation::NODE_REMOVED) ||
                hasSceneMutation(flags, Mutation::VISIBILITY_CHANGED) ||
                hasSceneMutation(flags, Mutation::MODEL_CHANGED)) {
                dirty |= DirtyFlag::SPLATS | DirtyFlag::MESH | DirtyFlag::OVERLAY | DirtyFlag::SPLIT_VIEW;
            }
            if (hasSceneMutation(flags, Mutation::TRANSFORM_CHANGED) ||
                hasSceneMutation(flags, Mutation::NODE_REPARENTED)) {
                dirty |= DirtyFlag::MESH | DirtyFlag::OVERLAY;
            }
            if (hasSceneMutation(flags, Mutation::SELECTION_CHANGED)) {
                dirty |= DirtyFlag::SELECTION | DirtyFlag::OVERLAY;
            }
            if (hasSceneMutation(flags, Mutation::NODE_RENAMED)) {
                dirty |= DirtyFlag::OVERLAY | DirtyFlag::SPLIT_VIEW;
            }

            return dirty == 0 ? DirtyFlag::ALL : dirty;
        }
    } // namespace

    void RenderingManager::setupEventHandlers() {
        event_handlers_.subscribe<cmd::ToggleSplitView>([this](const auto&) { handleToggleSplitView(); });
        event_handlers_.subscribe<cmd::ToggleIndependentSplitView>(
            [this](const auto& event) { handleToggleIndependentSplitView(event); });
        event_handlers_.subscribe<cmd::ToggleGTComparison>([this](const auto&) { handleToggleGTComparison(); });
        event_handlers_.subscribe<cmd::GoToCamView>([this](const auto& event) { handleGoToCamView(event.cam_id); });
        event_handlers_.subscribe<ui::SplitPositionChanged>(
            [this](const auto& event) { handleSplitPositionChanged(event.position); });
        event_handlers_.subscribe<ui::RenderSettingsChanged>(
            [this](const auto& event) { handleRenderSettingsChanged(event); });
        event_handlers_.subscribe<ui::WindowResized>([this](const auto&) { handleWindowResized(); });
        event_handlers_.subscribe<ui::WindowResizeInteraction>(
            [this](const auto& event) { setViewportResizeActive(event.active); });
        event_handlers_.subscribe<ui::GridSettingsChanged>(
            [this](const auto& event) { handleGridSettingsChanged(event); });
        event_handlers_.subscribe<state::TrainingStarted>([this](const auto&) { handleTrainingStarted(); });
        event_handlers_.subscribe<state::TrainingCompleted>([this](const auto&) { handleTrainingCompleted(); });
        event_handlers_.subscribe<state::SceneLoaded>([this](const auto&) { handleSceneLoaded(); });
        event_handlers_.subscribe<state::SceneChanged>(
            [this](const auto& event) { handleSceneChanged(event.mutation_flags); });
        event_handlers_.subscribe<state::SceneCleared>([this](const auto&) { handleSceneCleared(); });
        event_handlers_.subscribe<cmd::SetPLYVisibility>([this](const auto&) { handleNodeVisibilityChanged(); });
        event_handlers_.subscribe<state::PLYAdded>([this](const auto&) { handlePLYAdded(); });
        event_handlers_.subscribe<state::PLYRemoved>([this](const auto&) { handlePLYRemoved(); });
        event_handlers_.subscribe<ui::CropBoxChanged>(
            [this](const auto& event) { handleCropBoxChanged(event.enabled); });
        event_handlers_.subscribe<ui::EllipsoidChanged>(
            [this](const auto& event) { handleEllipsoidChanged(event.enabled); });
        event_handlers_.subscribe<ui::PointCloudModeChanged>(
            [this](const auto& event) { handlePointCloudModeChanged(event); });
    }

    void RenderingManager::handleToggleSplitView() {
        if (independent_panel_overrides_)
            return;
        if (!isNodeComparisonActive()) {
            const auto* const scene_manager = services().sceneOrNull();
            if (!scene_manager || nodeComparisonNodes(scene_manager->getScene()).size() < 2) {
                lfs::ErrorBus::instance().publish(lfs::ErrorNotification{
                    .error = lfs::make_error({
                        .code = lfs::ErrorCode::FailedPrecondition,
                        .domain = lfs::ErrorDomain::Rendering,
                        .severity = lfs::Severity::Info,
                        .user_message = LOC("notification.split_view_requires_two_models"),
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    }),
                    .surface = lfs::ErrorSurface::StatusOnly,
                    .actions = {},
                    .operation_id = lfs::OperationId::generate(),
                });
                return;
            }
        }

        SplitViewService::ModeChangeResult result;
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            result = split_view_service_.toggleMode(settings_, SplitViewMode::NodeComparison);
            markDirty(DirtyFlag::SPLIT_VIEW, lfs::vis::FrameReason::SettingsChange);
        }
        applySplitModeChange(result);
        LOG_INFO("Split view: {}", result.current_mode == SplitViewMode::NodeComparison ? "node comparison mode" : "disabled");
    }

    void RenderingManager::handleToggleIndependentSplitView(const cmd::ToggleIndependentSplitView& event) {
        if (independent_panel_overrides_)
            return;
        if (!event.viewport) {
            return;
        }

        SplitViewService::ModeChangeResult result;
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            result = split_view_service_.toggleMode(settings_, SplitViewMode::IndependentDual, event.viewport);
            syncGridPlanesLocked(settings_.grid_plane);
            markDirty(DirtyFlag::SPLIT_VIEW | DirtyFlag::CAMERA, lfs::vis::FrameReason::CameraMotion);
        }
        applySplitModeChange(result);
        LOG_INFO("Split view: {}", result.current_mode == SplitViewMode::IndependentDual
                                       ? "independent dual-camera mode"
                                       : "disabled");
    }

    void RenderingManager::handleToggleGTComparison() {
        if (independent_panel_overrides_)
            return;
        if (!isGTComparisonActive() && !hasGTComparisonAvailable()) {
            LOG_WARN("GT comparison requires a loaded dataset with source images");
            return;
        }

        SplitViewService::ModeChangeResult result;

        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            result = split_view_service_.toggleMode(settings_, SplitViewMode::GTComparison);
            syncPreCameraViewProjectionFlagLocked();
            markDirty(DirtyFlag::SPLIT_VIEW | DirtyFlag::SPLATS, lfs::vis::FrameReason::SceneChange);
        }

        applySplitModeChange(result);
        if (!splitViewUsesGTComparison(result.current_mode)) {
            invalidateCameraMetricsRequests(true);
        }
    }

    void RenderingManager::restoreSplitViewMode(
        const SplitViewMode mode,
        Viewport& primary_viewport,
        const std::optional<float> position,
        const std::optional<size_t> offset,
        const std::optional<std::optional<int32_t>> left_node_id,
        const std::optional<std::optional<int32_t>> right_node_id) {
        std::vector<SplitViewService::ModeChangeResult>
            changes;
        {
            std::lock_guard<std::mutex> lock(
                settings_mutex_);
            if (position)
                settings_.split_position = std::clamp(*position, 0.0f, 1.0f);
            if (offset)
                settings_.split_view_offset = *offset;
            if (settings_.split_view_mode == mode) {
                if (left_node_id)
                    settings_.split_view_left_node_id = *left_node_id;
                if (right_node_id)
                    settings_.split_view_right_node_id = *right_node_id;
                markDirty(DirtyFlag::SPLIT_VIEW, FrameReason::SettingsChange);
            } else {
                if (settings_.split_view_mode !=
                    SplitViewMode::Disabled) {
                    changes.push_back(
                        split_view_service_.toggleMode(
                            settings_,
                            settings_.split_view_mode,
                            &primary_viewport));
                }
                if (mode != SplitViewMode::Disabled) {
                    changes.push_back(
                        split_view_service_.toggleMode(
                            settings_, mode,
                            &primary_viewport));
                }
                if (offset)
                    settings_.split_view_offset = *offset;
                if (left_node_id)
                    settings_.split_view_left_node_id = *left_node_id;
                if (right_node_id)
                    settings_.split_view_right_node_id = *right_node_id;
                if (mode == SplitViewMode::IndependentDual)
                    syncGridPlanesLocked(settings_.grid_plane);
                syncPreCameraViewProjectionFlagLocked();
                markDirty(DirtyFlag::ALL, lfs::vis::FrameReason::SceneChange);
            }
        }
        for (const auto& change : changes)
            applySplitModeChange(change);
        if (mode != SplitViewMode::GTComparison)
            invalidateCameraMetricsRequests(true);
    }

    void RenderingManager::handleGoToCamView(const int cam_id) {
        setCurrentCameraId(cam_id);
        LOG_DEBUG("Current camera ID set to: {}", cam_id);

        if (isGTComparisonActive() && cam_id >= 0) {
            markDirty(DirtyFlag::SPLIT_VIEW, lfs::vis::FrameReason::SettingsChange);
        }
    }

    void RenderingManager::handleSplitPositionChanged(const float position) {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        settings_.split_position = std::clamp(position, 0.0f, 1.0f);
        LOG_TRACE("Split position changed to: {}", position);
        markDirty(DirtyFlag::SPLIT_POSITION, lfs::vis::FrameReason::SettingsChange);
    }

    void RenderingManager::handleRenderSettingsChanged(const ui::RenderSettingsChanged& event) {
        std::unique_lock<std::mutex> lock(settings_mutex_);
        const bool projection_changed = event.equirectangular &&
                                        (*event.equirectangular != settings_.equirectangular ||
                                         (*event.equirectangular && settings_.orthographic));
        if (event.sh_degree) {
            settings_.sh_degree = *event.sh_degree;
            LOG_TRACE("SH_DEGREE changed to: {}", settings_.sh_degree);
        }
        if (event.focal_length_mm && std::isfinite(*event.focal_length_mm)) {
            settings_.focal_length_mm = std::clamp(*event.focal_length_mm,
                                                   lfs::rendering::MIN_FOCAL_LENGTH_MM,
                                                   lfs::rendering::MAX_FOCAL_LENGTH_MM);
            LOG_TRACE("Focal length changed to: {} mm", settings_.focal_length_mm);
        }
        if (event.scaling_modifier) {
            settings_.scaling_modifier = *event.scaling_modifier;
            LOG_TRACE("Scaling modifier changed to: {}", settings_.scaling_modifier);
        }
        if (event.antialiasing) {
            settings_.antialiasing = *event.antialiasing;
            LOG_TRACE("Antialiasing: {}", settings_.antialiasing ? "enabled" : "disabled");
        }
        if (event.background_color) {
            settings_.background_color = *event.background_color;
            LOG_TRACE("Background color changed");
        }
        if (event.equirectangular) {
            settings_.equirectangular = *event.equirectangular;
            if (settings_.equirectangular) {
                settings_.orthographic = false;
            }
            enforceProjectionBackend(settings_, true);
            LOG_TRACE("Equirectangular rendering: {}", settings_.equirectangular ? "enabled" : "disabled");
        }
        markDirty(DirtyFlag::SPLATS | DirtyFlag::CAMERA | DirtyFlag::BACKGROUND, lfs::vis::FrameReason::SettingsChange);
        lock.unlock();

        if (projection_changed) {
            auto& generation = app_store().render_settings_generation;
            generation.set(generation.get() + 1);
        }
    }

    void RenderingManager::handleWindowResized() {
        LOG_DEBUG("RenderingManager window resize: deferring viewport refresh");
        markDirty(frame_lifecycle_service_.deferViewportRefresh(), lfs::vis::FrameReason::SceneChange);
    }

    void RenderingManager::handleGridSettingsChanged(const ui::GridSettingsChanged& event) {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        const bool grid_was_visible = settings_.show_grid && settings_.grid_opacity > 0.0f;
        settings_.show_grid = event.enabled;
        settings_.grid_plane = clampGridPlane(event.plane);
        settings_.grid_opacity = event.opacity;
        const bool grid_is_visible = settings_.show_grid && settings_.grid_opacity > 0.0f;
        if (split_view_service_.isIndependentDualActive(settings_)) {
            panel_grid_planes_[splitViewPanelIndex(focusedGridPanelLocked())] = settings_.grid_plane;
        } else {
            syncGridPlanesLocked(settings_.grid_plane);
        }
        LOG_TRACE("Grid settings updated - enabled: {}, plane: {}, opacity: {}",
                  event.enabled, settings_.grid_plane, event.opacity);
        const DirtyMask dirty = (!grid_was_visible && grid_is_visible)
                                    ? (DirtyFlag::SPLATS | DirtyFlag::OVERLAY)
                                    : DirtyFlag::OVERLAY;
        markDirty(dirty, lfs::vis::FrameReason::Overlay);
    }

    void RenderingManager::handleTrainingStarted() {
        // When initialization rendered a cached point-cloud preview, invalidate
        // the full frame so the first live pass transitions cleanly to splats.
        if (cached_point_cloud_preview_active_) {
            markDirty(DirtyFlag::ALL, lfs::vis::FrameReason::TrainingProgress);
            return;
        }
        // The worker completion handoff only invalidates overlay state. Any
        // renderer setup is consumed by the next render cadence tick.
        markDirty(DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);
    }

    void RenderingManager::handleTrainingCompleted() {
        // TrainingCompleted is delivered from the training side. Defer Vulkan
        // destruction to renderVulkanFrame, which runs on the Vulkan thread and
        // also has the final trainer/viewer completion ordering in hand.
        vksplat_terminal_release_pending_.store(true, std::memory_order_release);
        markDirty(DirtyFlag::SPLATS | DirtyFlag::CAMERA | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SceneChange);
    }

    void RenderingManager::handleSceneLoaded() {
        LOG_DEBUG("Scene loaded, marking render dirty");
        markDirty(DirtyFlag::ALL, lfs::vis::FrameReason::SceneChange);
        invalidateGTComparisonImageCache();
        invalidateCameraMetricsRequests(true);
        camera_interaction_service_.clearCurrentCamera();
        camera_interaction_service_.clearHoveredCamera();

        SplitViewService::ModeChangeResult result;
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            result = split_view_service_.handleSceneLoaded(settings_);
            syncPreCameraViewProjectionFlagLocked();
            syncGridPlanesLocked(settings_.grid_plane);
        }
        applySplitModeChange(result);
        if (splitViewUsesGTComparison(result.previous_mode) && !splitViewUsesGTComparison(result.current_mode)) {
            LOG_INFO("Scene loaded, disabling GT comparison (camera selection reset)");
        }
    }

    void RenderingManager::disableSelectionIsolation() {
        {
            std::lock_guard lock(settings_mutex_);
            if (!std::exchange(settings_.isolate_selected_gaussians, false))
                return;
        }
        clearSelectionIsolationView();
        auto& generation = app_store().render_settings_generation;
        generation.set(generation.get() + 1);
    }

    void RenderingManager::handleSceneChanged(const uint32_t mutation_flags) {
        auto dirty = dirtyMaskForSceneMutations(mutation_flags);
        using Mutation = lfs::core::Scene::MutationType;
        // Group clearing and selection resets both publish a scene mutation.
        if (hasSceneMutation(mutation_flags, Mutation::SELECTION_CHANGED) && selectionIsolationEnabled()) {
            if (const auto* manager = services().sceneOrNull(); manager && !manager->getScene().hasSelection())
                disableSelectionIsolation();
        }
        if (hasSceneMutation(mutation_flags, Mutation::VISIBILITY_CHANGED) ||
            hasSceneMutation(mutation_flags, Mutation::NODE_REPARENTED) ||
            hasSceneMutation(mutation_flags, Mutation::NODE_REMOVED)) {
            bool should_exit_gt = false;
            bool clear_current_camera = false;
            if (hasSceneMutation(mutation_flags, Mutation::NODE_REMOVED) && isGTComparisonActive()) {
                const auto* const scene_manager = services().sceneOrNull();
                const int current_cam_id = camera_interaction_service_.currentCameraId();
                clear_current_camera =
                    current_cam_id >= 0 &&
                    (!scene_manager || !scene_manager->getScene().getCameraByUid(current_cam_id));
                should_exit_gt = clear_current_camera || !hasGTComparisonAvailable();
            }

            SplitViewService::ModeChangeResult result;
            bool exited_gt = false;
            {
                std::lock_guard<std::mutex> lock(settings_mutex_);
                if (should_exit_gt && split_view_service_.isGTComparisonActive(settings_)) {
                    result = split_view_service_.setMode(settings_, SplitViewMode::Disabled);
                    syncPreCameraViewProjectionFlagLocked();
                    exited_gt = splitViewUsesGTComparison(result.previous_mode) &&
                                !splitViewUsesGTComparison(result.current_mode);
                } else {
                    result = split_view_service_.handleComparableNodesChanged(settings_, services().sceneOrNull());
                }
            }
            if (clear_current_camera) {
                camera_interaction_service_.clearCurrentCamera();
            }
            applySplitModeChange(result);
            if (exited_gt) {
                invalidateCameraMetricsRequests(true);
                dirty |= DirtyFlag::SPLIT_VIEW | DirtyFlag::SPLATS | DirtyFlag::CAMERA;
            } else if (result.mode_changed || result.render_settings_changed) {
                dirty |= DirtyFlag::SPLIT_VIEW;
            }
        }
        markDirty(dirty, lfs::vis::FrameReason::SceneChange);
    }

    void RenderingManager::handleSceneCleared() {
        disableSelectionIsolation();
        releaseSceneRenderResources();
        invalidateCameraMetricsRequests(true);
        SplitViewService::ModeChangeResult result;
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            learned_skybox_.reset();
            learned_skybox_visible_ = true;
            learned_skybox_trainer_ = nullptr;
            auto_enabled_skybox_trainer_ = nullptr;
            skybox_auto_enabled_on_open_ = false;
            project_environment_mode_explicit_ = false;
            (void)releaseTrainingPanoramaLocked();
            if (settings_.environment_mode == EnvironmentBackgroundMode::Skysphere) {
                settings_.environment_mode = EnvironmentBackgroundMode::SolidColor;
            }
            result = split_view_service_.handleSceneCleared(settings_);
            syncPreCameraViewProjectionFlagLocked();
            settings_.raster_backend_before_equirectangular.reset();
            syncGridPlanesLocked(settings_.grid_plane);
        }
        camera_interaction_service_.clearCurrentCamera();
        camera_interaction_service_.clearHoveredCamera();
        applySplitModeChange(result);
        markDirty(DirtyFlag::ALL, lfs::vis::FrameReason::SceneChange);
    }

    void RenderingManager::handleNodeVisibilityChanged() {
        markDirty(DirtyFlag::SPLATS | DirtyFlag::MESH | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SceneChange);
    }

    void RenderingManager::handlePLYAdded() {
        LOG_DEBUG("Node added, marking render dirty");
        markDirty(DirtyFlag::SPLATS | DirtyFlag::MESH | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SceneChange);
    }

    void RenderingManager::handlePLYRemoved() {
        SplitViewService::ModeChangeResult result;
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            result = split_view_service_.handleComparableNodesChanged(settings_, services().sceneOrNull());
            markDirty(DirtyFlag::SPLATS | DirtyFlag::MESH | DirtyFlag::OVERLAY | DirtyFlag::SPLIT_VIEW, lfs::vis::FrameReason::SceneChange);
        }
        applySplitModeChange(result);
        if (result.mode_changed) {
            LOG_DEBUG("Comparable node removed, disabling split view (not enough comparable nodes)");
        }
    }

    void RenderingManager::handleCropBoxChanged(const bool enabled) {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        settings_.use_crop_box = enabled;
        markDirty(DirtyFlag::SPLATS | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SettingsChange);
    }

    void RenderingManager::handleEllipsoidChanged(const bool enabled) {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        settings_.use_ellipsoid = enabled;
        markDirty(DirtyFlag::SPLATS | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SettingsChange);
    }

    void RenderingManager::handlePointCloudModeChanged(const ui::PointCloudModeChanged& event) {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        settings_.point_cloud_mode = event.enabled;
        settings_.voxel_size = event.voxel_size;
        LOG_DEBUG("Point cloud mode: {}, voxel size: {}",
                  event.enabled ? "enabled" : "disabled", event.voxel_size);
        viewport_artifact_service_.clearViewportOutput();
        markDirty(DirtyFlag::SPLATS, lfs::vis::FrameReason::SettingsChange);
    }

} // namespace lfs::vis
