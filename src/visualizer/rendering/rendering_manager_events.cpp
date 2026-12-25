/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/error_bus.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/logger.hpp"
#include "core/scene.hpp"
#include "core/services.hpp"
#include "input/input_controller.hpp"
#include "operator/operator_registry.hpp"
#include "operator/ops/depth_window_ops.hpp"
#include "rendering_manager.hpp"
#include "scene/scene_manager.hpp"
#include "viewport_request_builder.hpp"
#include "visualizer/app_store.hpp"
#include "window/window_manager.hpp"
#include <algorithm>
#include <utility>

namespace lfs::vis {

    using namespace lfs::core::events;

    namespace {
        void cancelDepthWindowDragBeforeSplitModeChange(const SplitViewMode current_mode,
                                                        const SplitViewMode target_mode) {
            if (current_mode == target_mode) {
                return;
            }
            // Entering or leaving GT ends the drag lifetime because GT suspends filtering.
            // Cancel before changing mode so restoration cannot write into the new epoch.
            const bool involves_gt = splitViewUsesGTComparison(current_mode) ||
                                     splitViewUsesGTComparison(target_mode);
            if (!involves_gt) {
                return;
            }
            if (op::operators().activeModalId() == "selection.depth_window_drag") {
                op::operators().cancelModalOperator();
            }
        }

        [[nodiscard]] SplitViewMode toggledSplitViewTarget(const SplitViewMode current_mode,
                                                           const SplitViewMode target_mode) {
            return current_mode == target_mode ? SplitViewMode::Disabled : target_mode;
        }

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
        event_handlers_.subscribe<cmd::ToggleGTComparison>(
            [this](const auto&) { handleToggleGTComparison(); });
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

    SplitViewService::ModeChangeResult RenderingManager::changeSplitMode(
        const ViewId view, const std::optional<SplitViewMode> target_mode, const SplitModeChange& change) {
        SplitViewService::ModeChangeResult result;
        if (!view_source_.viewSettings(view))
            return result;
        auto& state = viewState(view);
        {
            // Hold across cancellation and mode change to exclude drag release sequences.
            // Acquire transition before settings/history locks; release settings before
            // pushing history.
            const auto transition_lock = acquireDepthWindowTransitionLock(view);
            const auto before = trySettingsForView(view);
            if (!before)
                return result;
            if (target_mode)
                cancelDepthWindowDragBeforeSplitModeChange(before->split_view_mode, *target_mode);

            std::lock_guard<std::mutex> lock(settings_mutex_);
            const auto current = view_source_.viewSettings(view);
            if (!current)
                return result;
            RenderSettings settings(settings_, *current);
            result = change(state.split_view_service_, settings);
            if (settings.view() != *current)
                view_source_.editViewSettings(view, [&](ViewSettings& target) { target = settings.view(); });
            applyDepthWindowModeTransitionLocked(current->split_view_mode, settings.split_view_mode, view);
        }
        if (!result.mode_changed && !result.render_settings_changed)
            return result;

        const auto involves = [&result](const SplitViewMode mode) {
            return result.previous_mode == mode || result.current_mode == mode;
        };
        DirtyMask dirty = DirtyFlag::SPLIT_VIEW | DirtyFlag::OVERLAY;
        if (involves(SplitViewMode::GTComparison))
            dirty |= DirtyFlag::SPLATS;
        if (involves(SplitViewMode::IndependentDual))
            dirty |= DirtyFlag::CAMERA;
        markViewDirty(view, dirty, FrameReason::SettingsChange);
        applySplitModeChange(state, result);
        return result;
    }

    void RenderingManager::handleToggleSplitView() {
        const ViewId view = activeViewId();
        if (independentPanelOverrides(view))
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

        const auto result = changeSplitMode(
            view, toggledSplitViewTarget(getSplitViewMode(), SplitViewMode::NodeComparison),
            [](SplitViewService& service, RenderSettings& settings) {
                return service.toggleMode(settings, SplitViewMode::NodeComparison);
            });
        LOG_INFO("Split view: {}", result.current_mode == SplitViewMode::NodeComparison ? "node comparison mode" : "disabled");
    }

    void RenderingManager::handleToggleGTComparison() {
        const ViewId view = activeViewId();
        if (independentPanelOverrides(view))
            return;
        if (!isGTComparisonActive() && !hasGTComparisonAvailable()) {
            LOG_WARN("GT comparison requires a loaded dataset with source images");
            return;
        }

        const auto result = changeSplitMode(
            view, toggledSplitViewTarget(getSplitViewMode(), SplitViewMode::GTComparison),
            [](SplitViewService& service, RenderSettings& settings) {
                return service.toggleMode(settings, SplitViewMode::GTComparison);
            });
        if (splitViewUsesGTComparison(result.current_mode)) {
            // "selection.depth_window_drag" == to_string(BuiltinOp::DepthWindowDrag)
            if (op::operators().activeModalId() == "selection.depth_window_drag") {
                op::operators().cancelModalOperator();
            }
            op::clearDepthWindowHover();
            if (auto* const window = services().windowOrNull()) {
                if (auto* const input = window->inputController()) {
                    input->releaseDepthWindowCursor();
                }
            }
            // Do not reset the drag counter here;
            // beginDepthWindowDrag/endDepthWindowDrag own its lifetime. Pre-transition
            // cancellation and the new epoch handle racing drags; the transition
            // handles their backups.
        }
    }

    void RenderingManager::restoreSplitViewMode(
        const SplitViewMode mode,
        Viewport& primary_viewport,
        const std::optional<float> position,
        const std::optional<size_t> offset,
        const std::optional<std::optional<int32_t>> left_node_id,
        const std::optional<std::optional<int32_t>> right_node_id,
        const ViewId view) {
        (void)changeSplitMode(
            view == kNoView ? activeViewId() : view, mode,
            [&](SplitViewService& service, RenderSettings& settings) {
                auto result = service.setMode(settings, mode, &primary_viewport);
                // Entering or leaving a node comparison resets these.
                if (position)
                    settings.split_position = std::clamp(*position, 0.0f, 1.0f);
                if (offset)
                    settings.split_view_offset = *offset;
                if (left_node_id)
                    settings.split_view_left_node_id = *left_node_id;
                if (right_node_id)
                    settings.split_view_right_node_id = *right_node_id;
                result.render_settings_changed = true;
                return result;
            });
        if (mode != SplitViewMode::GTComparison)
            invalidateCameraMetricsRequests(true);
    }

    void RenderingManager::handleGoToCamView(const int cam_id) {
        setCurrentCameraId(cam_id);
        LOG_DEBUG("Current camera ID set to: {}", cam_id);

        if (isGTComparisonActive() && cam_id >= 0) {
            markViewDirty(view_source_.activeView(), DirtyFlag::SPLIT_VIEW, lfs::vis::FrameReason::SettingsChange);
        }
    }

    void RenderingManager::handleSplitPositionChanged(const float position) {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        auto settings = activeSettingsLocked();
        settings.split_position = std::clamp(position, 0.0f, 1.0f);
        LOG_TRACE("Split position changed to: {}", position);
        markViewDirty(view_source_.activeView(), DirtyFlag::SPLIT_POSITION, lfs::vis::FrameReason::SettingsChange);

        storeActiveSettingsLocked(settings);
    }

    void RenderingManager::handleRenderSettingsChanged(const ui::RenderSettingsChanged& event) {
        std::unique_lock<std::mutex> lock(settings_mutex_);
        auto settings = activeSettingsLocked();
        const bool projection_changed = event.equirectangular &&
                                        (*event.equirectangular != settings.equirectangular ||
                                         (*event.equirectangular && settings.orthographic));
        if (event.sh_degree) {
            settings.sh_degree = *event.sh_degree;
            LOG_TRACE("SH_DEGREE changed to: {}", settings.sh_degree);
        }
        if (event.focal_length_mm) {
            settings.focal_length_mm = *event.focal_length_mm;
            LOG_TRACE("Focal length changed to: {} mm", settings.focal_length_mm);
        }
        if (event.scaling_modifier) {
            settings.scaling_modifier = *event.scaling_modifier;
            LOG_TRACE("Scaling modifier changed to: {}", settings.scaling_modifier);
        }
        if (event.antialiasing) {
            settings.antialiasing = *event.antialiasing;
            LOG_TRACE("Antialiasing: {}",
                      settings.antialiasing ? "enabled" : "disabled");
        }
        if (event.background_color) {
            settings.background_color = *event.background_color;
            LOG_TRACE("Background color changed");
        }
        if (event.equirectangular) {
            settings.equirectangular = *event.equirectangular;
            if (settings.equirectangular)
                settings.orthographic = false;
            LOG_TRACE("Equirectangular rendering: {}",
                      settings.equirectangular ? "enabled" : "disabled");
        }
        if (settings.scene() != settings_)
            markDirty(DirtyFlag::SPLATS | DirtyFlag::CAMERA | DirtyFlag::BACKGROUND, lfs::vis::FrameReason::SettingsChange);
        else
            markViewDirty(view_source_.activeView(), DirtyFlag::SPLATS | DirtyFlag::CAMERA | DirtyFlag::BACKGROUND, lfs::vis::FrameReason::SettingsChange);

        storeActiveSettingsLocked(settings);
        lock.unlock();
        if (projection_changed) {
            auto& generation = app_store().render_settings_generation;
            generation.set(generation.get() + 1);
        }
    }

    void RenderingManager::handleWindowResized() {
        LOG_DEBUG("RenderingManager window resize: deferring viewport refresh");
        std::lock_guard lock(views_mutex_);
        for (auto& [id, view] : view_states_)
            markViewDirty(id, view->frame_lifecycle_service_.deferViewportRefresh(), FrameReason::SceneChange);
    }

    void RenderingManager::handleGridSettingsChanged(const ui::GridSettingsChanged& event) {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        auto settings = activeSettingsLocked();
        settings.show_grid = event.enabled;
        settings.grid_plane = clampGridPlane(event.plane);
        settings.grid_opacity = event.opacity;
        LOG_TRACE("Grid settings updated - enabled: {}, plane: {}, opacity: {}",
                  event.enabled, settings.grid_plane, event.opacity);
        markViewDirty(view_source_.activeView(), DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);

        storeActiveSettingsLocked(settings);
    }

    void RenderingManager::handleTrainingStarted() {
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
        invalidateGTComparisonImageCache(state());
        invalidateCameraMetricsRequests(true);
        camera_interaction_service_.clearCurrentCamera();
        camera_interaction_service_.clearHoveredCamera();

        for (const auto id : knownViews()) {
            const auto settings = trySettingsForView(id);
            if (!settings)
                continue;
            const auto result = changeSplitMode(
                id, splitViewUsesGTComparison(settings->split_view_mode) ? SplitViewMode::Disabled : settings->split_view_mode,
                [](SplitViewService& service, RenderSettings& target) { return service.handleSceneLoaded(target); });
            if (splitViewUsesGTComparison(result.previous_mode) && !splitViewUsesGTComparison(result.current_mode)) {
                LOG_INFO("Scene loaded, disabling GT comparison (camera selection reset)");
            }
        }
        dropViewStates();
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
            updateNodeComparisons();
        }
        markDirty(dirty, lfs::vis::FrameReason::SceneChange);
    }

    bool RenderingManager::updateNodeComparisons() {
        bool mode_changed = false;
        for (const auto id : knownViews()) {
            mode_changed |= changeSplitMode(id, std::nullopt, [](SplitViewService& service, RenderSettings& settings) {
                                return service.handleComparableNodesChanged(settings, services().sceneOrNull());
                            }).mode_changed;
        }
        return mode_changed;
    }

    void RenderingManager::handleSceneCleared() {
        disableSelectionIsolation();
        (void)state(); // the active view counts even before its first frame
        const auto views = knownViews();
        releaseSceneRenderResources();
        invalidateCameraMetricsRequests(true);
        clearLearnedSkybox();
        for (const auto id : views) {
            (void)changeSplitMode(id, SplitViewMode::Disabled, [](SplitViewService& service, RenderSettings& settings) {
                return service.handleSceneCleared(settings);
            });
        }
        camera_interaction_service_.clearCurrentCamera();
        camera_interaction_service_.clearHoveredCamera();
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
        markDirty(DirtyFlag::SPLATS | DirtyFlag::MESH | DirtyFlag::OVERLAY | DirtyFlag::SPLIT_VIEW, lfs::vis::FrameReason::SceneChange);
        if (updateNodeComparisons()) {
            LOG_DEBUG("Comparable node removed, disabling split view (not enough comparable nodes)");
        }
    }

    void RenderingManager::handleCropBoxChanged(const bool enabled) {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        auto settings = activeSettingsLocked();
        settings.use_crop_box = enabled;
        markDirty(DirtyFlag::SPLATS | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SettingsChange);

        storeActiveSettingsLocked(settings);
    }

    void RenderingManager::handleEllipsoidChanged(const bool enabled) {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        auto settings = activeSettingsLocked();
        settings.use_ellipsoid = enabled;
        markDirty(DirtyFlag::SPLATS | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SettingsChange);

        storeActiveSettingsLocked(settings);
    }

    void RenderingManager::handlePointCloudModeChanged(const ui::PointCloudModeChanged& event) {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        auto settings = activeSettingsLocked();
        settings.point_cloud_mode = event.enabled;
        settings.voxel_size = event.voxel_size;
        LOG_DEBUG("Point cloud mode: {}, voxel size: {}",
                  event.enabled ? "enabled" : "disabled", event.voxel_size);
        this->state().viewport_artifact_service_.clearViewportOutput();
        markViewDirty(view_source_.activeView(), DirtyFlag::SPLATS, lfs::vis::FrameReason::SettingsChange);

        storeActiveSettingsLocked(settings);
    }

} // namespace lfs::vis
