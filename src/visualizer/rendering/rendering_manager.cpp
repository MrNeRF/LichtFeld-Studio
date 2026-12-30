/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "rendering_manager.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/error_bus.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/logger.hpp"
#include "core/memory_pressure.hpp"
#include "core/path_utils.hpp"
#include "gui/string_keys.hpp"
#include "point_cloud_vulkan_renderer.hpp"
#include "preferences.hpp"
#include "python/python_runtime.hpp"
#include "rendering/environment_image.hpp"
#include "rendering/export_post_process.hpp"
#include "rendering/ppisp_overrides_utils.hpp"
#include "rendering/rendering.hpp"
#include "rendering/scene_upscaler_registry.hpp"
#include "rendering/selection_ops.hpp"
#include "rendering/viewport_request_builder.hpp"
#include "scene/scene_manager.hpp"
#include "selection/selection_service.hpp"
#include "sequencer/timeline.hpp"
#include "theme/theme.hpp"
#include "training/trainer.hpp"
#include "training/training_manager.hpp"
#include "visualizer/app_store.hpp"
#include "visualizer/visualizer.hpp"
#include "vksplat_viewport_renderer.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <stdexcept>

namespace lfs::vis {

    namespace {
        [[nodiscard]] bool shouldRefreshCameraMetricsForSettings(
            const RenderSettings& old_settings,
            const RenderSettings& new_settings) {
            if (new_settings.camera_metrics_mode == RenderSettings::CameraMetricsMode::Off) {
                return false;
            }

            return old_settings.camera_metrics_mode != new_settings.camera_metrics_mode ||
                   old_settings.apply_appearance_correction != new_settings.apply_appearance_correction ||
                   old_settings.ppisp_mode != new_settings.ppisp_mode ||
                   !ppispOverridesEqual(old_settings.ppisp_overrides, new_settings.ppisp_overrides);
        }

        constexpr auto kVksplatIdleScratchReleaseDelay = std::chrono::seconds{3};

        [[nodiscard]] lfs::Result<void> validateEnvironmentMapForUser(
            const std::filesystem::path& path) {
            try {
                rendering::probeEnvironmentImage(path);
                return {};
            } catch (const std::exception& failure) {
                auto error = lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::InvalidArgument,
                    .domain = lfs::ErrorDomain::App,
                    .user_message = LOCF("runtime.environment_map_failed", core::path_to_utf8(path.filename())),
                    .detail = failure.what(),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
                LOG_WARN("{}", failure.what());
                lfs::ErrorBus::instance().publish(lfs::ErrorNotification{
                    .error = error,
                    .surface = lfs::ErrorSurface::Toast,
                    .actions = {},
                    .operation_id = lfs::OperationId::generate(),
                });
                return lfs::Result<void>::failure(std::move(error));
            }
        }

        [[nodiscard]] bool applySparkLodViewerDefaults(RenderSettings& settings) {
            bool changed = false;

            if (settings.lod_max_splats == 1'500'000) {
                settings.lod_max_splats = DEFAULT_LOD_MAX_SPLATS;
                changed = true;
            }

            if (settings.lod_behind_camera_penalty == 2.0f) {
                settings.lod_behind_camera_penalty = DEFAULT_LOD_BEHIND_CAMERA_FOVEATION;
                changed = true;
            }

            if (settings.lod_cone_inner_degrees == 0.0f &&
                settings.lod_cone_outer_degrees == 0.0f) {
                settings.lod_cone_foveation = DEFAULT_LOD_CONE_FOVEATION;
                settings.lod_cone_inner_degrees = DEFAULT_LOD_CONE_INNER_DEGREES;
                settings.lod_cone_outer_degrees = DEFAULT_LOD_CONE_OUTER_DEGREES;
                changed = true;
            }

            return changed;
        }

        [[nodiscard]] std::expected<RenderingManager::CameraMetricsOverlayState, std::string>
        computeCameraMetricsForCurrentView(TrainerManager& trainer_mgr,
                                           const int camera_id,
                                           const int iteration,
                                           const RenderSettings& settings) {
            const bool include_ssim =
                settings.camera_metrics_mode == RenderSettings::CameraMetricsMode::PSNRSSIM;
            lfs::training::Trainer::CameraMetricsAppearanceConfig appearance{};
            appearance.enabled = settings.apply_appearance_correction;
            appearance.use_controller =
                settings.ppisp_mode == RenderSettings::PPISPMode::AUTO;
            appearance.overrides = toTrainerPPISPOverrides(settings.ppisp_overrides);

            auto metrics =
                trainer_mgr.computeCameraMetricsForCameraId(camera_id, include_ssim, appearance);
            if (!metrics) {
                return std::unexpected(metrics.error());
            }

            return RenderingManager::CameraMetricsOverlayState{
                .camera_id = camera_id,
                .iteration = iteration,
                .psnr = metrics->psnr,
                .ssim = metrics->ssim,
                .used_mask = metrics->used_mask,
                .status = AppStore::CameraMetricsStatus::Available};
        }

        [[nodiscard]] AppStore::CameraMetrics toAppCameraMetrics(
            const RenderingManager::CameraMetricsOverlayState& metrics) {
            return AppStore::CameraMetrics{
                .camera_id = metrics.camera_id,
                .iteration = metrics.iteration,
                .psnr = metrics.psnr,
                .ssim = metrics.ssim,
                .used_mask = metrics.used_mask,
                .status = metrics.status};
        }
    } // namespace

    int RenderingManager::clampGridPlane(const int plane) {
        return std::clamp(plane, 0, 2);
    }

    void RenderingManager::syncGridPlanesLocked(const int plane) {
        panel_grid_planes_.fill(clampGridPlane(plane));
    }

    SplitViewPanelId RenderingManager::focusedGridPanelLocked() const {
        return isSplitWipeActive() ? SplitViewPanelId::Left : split_view_service_.focusedPanel();
    }

    // RenderingManager Implementation
    RenderingManager::RenderingManager() {
        (void)applyRenderingDefaults(settings_, UserPreferences::instance().renderingDefaults(), RenderingDefaultsScope::NewProject);
        viewport_interop_ = std::make_unique<ViewportInteropService>();
        frame_demand_ledger_.request(FrameRequest{.reason = FrameReason::Startup,
                                                  .scope = FrameScope::All,
                                                  .flags = DirtyFlag::ALL,
                                                  .detail = "startup"});
        frame_demand_ledger_.setWakeCallback([this] {
            std::function<void()> wake_callback;
            {
                std::scoped_lock lock(wake_callback_mutex_);
                wake_callback = wake_callback_;
            }
            if (wake_callback)
                wake_callback();
        });
        gt_comparison_image_worker_ = std::jthread([this](std::stop_token stop_token) {
            gtComparisonImageWorkerLoop(stop_token);
        });
        camera_metrics_worker_ = std::jthread([this](std::stop_token stop_token) {
            cameraMetricsWorkerLoop(stop_token);
        });
        setupEventHandlers();
    }

    void RenderingManager::stopCameraMetricsWorker() {
        camera_metrics_worker_.request_stop();
        camera_metrics_cv_.notify_all();
        if (camera_metrics_worker_.joinable()) {
            camera_metrics_worker_.join();
        }
    }

    RenderingManager::~RenderingManager() {
        event_handlers_ = lfs::event::ScopedHandler{};
        invalidateGTComparisonImageCache();
        gt_comparison_image_worker_.request_stop();
        gt_comparison_image_cv_.notify_all();
        if (gt_comparison_image_worker_.joinable()) {
            gt_comparison_image_worker_.join();
        }
        shutdownViewportInterop();
        if (lod_controller_) {
            lod_controller_->setReadyCallback(nullptr);
        }
        stopCameraMetricsWorker();
        lfs::rendering::releaseEnvironmentMapCaches();
    }

    void RenderingManager::setVulkanMeshFrame(VulkanMeshFrame frame) {
        std::lock_guard lock(vulkan_mesh_frame_mutex_);
        if (vksplat_viewport_renderer_) {
            vksplat_viewport_renderer_->retainPublishedSplitImages(
                frame.split_view.enabled ? frame.split_view.left.external_image_view : VK_NULL_HANDLE,
                frame.split_view.enabled ? frame.split_view.right.external_image_view : VK_NULL_HANDLE);
        }
        vulkan_mesh_frame_ = std::move(frame);
    }

    void RenderingManager::clearVulkanMeshFrame() {
        setVulkanMeshFrame({});
    }

    ViewportInteropService& RenderingManager::viewportInterop() {
        assert(viewport_interop_ && "ViewportInteropService not initialized");
        return *viewport_interop_;
    }

    const ViewportInteropService& RenderingManager::viewportInterop() const {
        assert(viewport_interop_ && "ViewportInteropService not initialized");
        return *viewport_interop_;
    }

    void RenderingManager::prepareViewportInterop(VulkanContext& context) {
        viewportInterop().prepareFrame(context, isViewportResizeDeferring());
    }

    bool RenderingManager::viewportDepthOfFieldTrainingBlocked(const SceneManager* scene) {
        const auto* trainer = scene ? scene->getTrainerManager() : nullptr;
        if (!trainer)
            return false;
        const auto state = trainer->getState();
        return state == TrainingState::Starting || state == TrainingState::Running ||
               state == TrainingState::Paused || state == TrainingState::Stopping ||
               trainer->isCompletionPending();
    }

    bool RenderingManager::viewportDepthOfFieldEligible(const RenderSettings& s, const SceneManager* scene) {
        if (!scene || viewportDepthOfFieldTrainingBlocked(scene) ||
            s.equirectangular || s.depth_view || s.normal_view ||
            s.point_cloud_mode || s.show_rings || s.show_center_markers ||
            s.split_view_mode != SplitViewMode::Disabled ||
            sceneUpscalerBackendFromId(s.scene_upscaler).value_or(SceneUpscalerBackend::Native) != SceneUpscalerBackend::Native ||
            s.transparency_mode != lfs::rendering::GaussianTransparencyMode::AlphaBlend ||
            !lfs::rendering::isVkSplatBackend(s.raster_backend)) {
            return false;
        }

        const auto& graph = scene->getScene();
        return scene->hasVisibleSplatModelForRendering() ||
               (!graph.getVisibleMeshes().empty() && !scene->hasVisiblePointCloud());
    }

    bool RenderingManager::viewportDepthOfFieldActive(const RenderSettings& s, const SceneManager* scene) {
        return s.depth_of_field && viewportDepthOfFieldEligible(s, scene);
    }

    bool RenderingManager::viewportCameraEffectsActive(const RenderSettings& s, const SceneManager* scene) {
        return (cameraEffectsNeedDepth(s) || hasChromaticAberration(s)) &&
               viewportDepthOfFieldEligible(s, scene);
    }

    void RenderingManager::advanceCameraAtmosphere(const double seconds) {
        std::lock_guard lock(settings_mutex_);
        const double angle = glm::radians(static_cast<double>(settings_.haze_direction));
        const double travel = seconds * settings_.haze_speed * 0.0015;
        settings_.haze_offset_x += std::cos(angle) * travel;
        settings_.haze_offset_z += std::sin(angle) * travel;
    }

    void RenderingManager::bindViewportInteropParams(VulkanViewportPassParams& params,
                                                     const std::size_t frame_slot,
                                                     const bool export_locked) {
        viewportInterop().bindViewportParams(params, frame_slot, export_locked,
                                             isViewportResizeDeferring());
    }

    void RenderingManager::shutdownViewportInterop(VulkanContext* context) {
        if (viewport_interop_) {
            viewport_interop_->shutdown(context);
        }
    }

    void RenderingManager::setWakeCallback(std::function<void()> callback) {
        std::scoped_lock lock(wake_callback_mutex_);
        wake_callback_ = std::move(callback);
    }

    void RenderingManager::initialize() {
        // Gate on engine_ rather than initialized_: the Vulkan path flips
        // initialized_ on first frame without building the auxiliary engine,
        // and getRenderingEngine() relies on this to lazy-create it on demand.
        if (engine_)
            return;

        LOG_TIMER("RenderingEngine initialization");

        engine_ = lfs::rendering::RenderingEngine::create();
        auto init_result = engine_->initialize();
        if (!init_result) {
            LOG_ERROR("Failed to initialize rendering engine: {}", init_result.error());
            throw std::runtime_error("Failed to initialize rendering engine: " + init_result.error());
        }

        initialized_ = true;
    }

    void RenderingManager::markDirty(const DirtyMask flags, const FrameReason reason, std::string detail) {
        // Splat data or selection may have changed in place unless the reason is SettingsChange.
        if (reason != FrameReason::SettingsChange) {
            if ((flags & DirtyFlag::SPLATS) != 0)
                point_cloud_data_revision_.fetch_add(1, std::memory_order_relaxed);
            if ((flags & DirtyFlag::SELECTION) != 0)
                point_cloud_preview_selection_revision_.fetch_add(1, std::memory_order_relaxed);
        }
        frame_demand_ledger_.request(FrameRequest{.reason = reason,
                                                  .scope = FrameScope::View,
                                                  .views = 1,
                                                  .flags = flags,
                                                  .detail = std::move(detail)});
        dirty_mask_.fetch_or(flags, std::memory_order_relaxed);

        LOG_TRACE("Render marked dirty (flags: 0x{:x}, reason: {})", flags, frameReasonName(reason));
    }

    void RenderingManager::markCameraPoseChanged() {
        markDirty(DirtyFlag::CAMERA, FrameReason::CameraMotion);
    }

    bool RenderingManager::pollDirtyState() {
        if (const DirtyMask animation_dirty = animation_state_.pollDirtyState(); animation_dirty) {
            markDirty(animation_dirty, FrameReason::Overlay);
            return true;
        }
        if (lod_controller_ && lod_controller_->hasReadyResults()) {
            markDirty(DirtyFlag::CAMERA, FrameReason::LodStreaming);
            return true;
        }
        return dirty_mask_.load(std::memory_order_relaxed) != 0;
    }

    void RenderingManager::requestRenderFollowUp() {
        markDirty(DirtyFlag::CAMERA, FrameReason::AsyncCompletion, "lod_results");

        std::function<void()> wake_callback;
        {
            std::scoped_lock lock(wake_callback_mutex_);
            wake_callback = wake_callback_;
        }
        if (wake_callback) {
            wake_callback();
        }
    }

    void RenderingManager::syncCustomPrograms() {
        if (!shader_service_)
            return;
        const auto generation = shader_service_->generation();
        if (shader_sync_generation_ == generation && !shader_service_->hasBindings() && !custom_effect_snapshot_)
            return;
        // Frames plan their hosts, so a service change must reach a drawn frame.
        if (shader_sync_generation_ != generation)
            markDirty(DirtyFlag::SPLATS, FrameReason::AsyncCompletion, "custom_effect");
        shader_sync_generation_ = generation;
        const auto retained = shader_service_->restrictFallback(last_complete_);
        if (!retained)
            last_complete_.reset();
        if (!vksplat_viewport_renderer_)
            return;
        if (shader_device_generation_ != vksplat_viewport_renderer_->deviceGeneration()) {
            shader_device_generation_ = vksplat_viewport_renderer_->deviceGeneration();
            shader_service_->observeDisplay({});
            display_record_.reset();
            shader_service_->deviceReset();
        }
        const auto target = shader_service_->candidate();
        shaders::SnapshotPtr selected;
        rendering::ProgramSetHandle handle;
        const auto wake = [changes = shader_service_->changes(), this] {
            changes->notify();
            std::function<void()> callback;
            {
                std::scoped_lock lock(wake_callback_mutex_);
                callback = wake_callback_;
            }
            if (callback)
                callback();
        };
        for (const auto& snapshot : {target, retained}) {
            if (!snapshot)
                continue;
            auto ready = vksplat_viewport_renderer_->preparePrograms(snapshot->programs, handle, wake, snapshot == target);
            if (!ready) {
                shader_service_->failCandidate(snapshot, ready.error());
                continue;
            }
            if (*ready) {
                selected = snapshot;
                break;
            }
        }
        if (!selected)
            handle.reset();
        if (custom_effect_snapshot_ != selected || live_programs_ != handle) {
            custom_effect_snapshot_ = std::move(selected);
            live_programs_ = std::move(handle);
            ++custom_effect_generation_;
            markDirty(DirtyFlag::SPLATS, FrameReason::AsyncCompletion, "custom_effect");
        }
    }

    RenderingManager::ExportLease RenderingManager::prepareShaderExport(const ExportFrame frame, const core::SplatData* model, const RenderSettings* settings, const bool dynamic) {
        if (!shader_service_ || !shader_service_->hasBindings() || (settings && (settings->point_cloud_mode || ((!model || model->size() == 0) && !dynamic))))
            return {};
        if (!model && !settings && !shader_service_->hasApplicableBindings(sequencer_custom_reveal_))
            return {};
        auto lease = shader_service_->prepareExport({});
        lease.per_frame = dynamic || !model || !settings;
        lease.frame = frame;
        if (!lease.per_frame) {
            auto ready = prepareShaderExport(lease, model, settings);
            if (!ready)
                lease.error = ready.error();
        }
        return lease;
    }

    Status RenderingManager::selectExportPrograms(std::string_view host) {
        const auto& lease = *export_draw_;
        if (lease.ended() || (lease.snapshot && (!lease.programs || lease.programs->generation != vksplat_viewport_renderer_->deviceGeneration())))
            return Status::failure(shadersNotReady());
        if (lease.request && (!lease.snapshot || !std::ranges::contains(lease.snapshot->programs->hosts, host, &shaders::HostProgram::label))) {
            // A host beyond the plan, such as the banded retry of a tile-instance overflow only the draw finds.
            if (!std::ranges::contains(lease.missing, host))
                lease.missing.emplace_back(host);
            return Status::failure(shadersNotReady());
        }
        vksplat_viewport_renderer_->usePrograms(export_draw_->programs);
        return {};
    }

    void RenderingManager::setTemporalSplatTime(const std::optional<double> seconds, const TemporalSplatPreviewTimes& previews) {
        if (temporal_splat_seconds_ == seconds && temporal_preview_times_ == previews)
            return;
        if (auto* scene_manager = services().sceneOrNull()) {
            if (auto* selection = scene_manager->getSelectionService())
                selection->onPlaybackFrameChanged();
        }
        temporal_splat_seconds_ = seconds;
        if (temporal_preview_times_ != previews) {
            temporal_preview_times_ = previews;
            temporal_sample_seconds_.reset();
        }
        markDirty(DirtyFlag::SPLATS, FrameReason::Playback);
    }

    void RenderingManager::setSceneTime(const float seconds) {
        if (scene_time_ == seconds)
            return;
        scene_time_ = seconds;
        if (display_record_ && display_record_->custom)
            markDirty(DirtyFlag::SPLATS, FrameReason::Playback);
    }

    RenderingManager::VulkanFrameResult RenderingManager::renderVulkanFrame(const RenderContext& context) {
        custom_frame_drawing_ = false;
        custom_frame_complete_ = true;
        custom_hosts_planned_.clear();
        if (!vksplat_viewport_renderer_)
            vksplat_viewport_renderer_ = std::make_unique<VksplatViewportRenderer>();
        vksplat_viewport_renderer_->prepare_custom = [this](const auto& prepared, [[maybe_unused]] const auto& request) -> Status {
            if (export_draw_)
                return selectExportPrograms(prepared.hosts.host);
            assert(!request.custom_effect || std::ranges::contains(custom_hosts_planned_, prepared.hosts.host));
            vksplat_viewport_renderer_->usePrograms(live_programs_);
            return {};
        };
        // The viewport can use the HiGS macro-tile replay for interactive DOF.
        // Still exports need the same full-resolution depth as explicit depth captures.
        const bool capture_exact_depth = context.offscreen_capture &&
                                         cameraEffectsNeedDepth(context.settings) &&
                                         !rendering::isGutBackend(rendering::normalizeViewerRasterBackend(
                                             context.settings.raster_backend, context.settings.gut));
        struct DepthCaptureGuard {
            VksplatViewportRenderer* renderer;
            ~DepthCaptureGuard() {
                if (renderer)
                    renderer->setDepthCaptureMode(false);
            }
        } depth_capture{capture_exact_depth ? vksplat_viewport_renderer_.get() : nullptr};
        if (depth_capture.renderer)
            depth_capture.renderer->setDepthCaptureMode(true);
        auto frame = drawVulkanFrame(context);
        if (frame.rendered && context.on_screen) {
            if (custom_frame_drawing_ && custom_frame_complete_)
                last_complete_ = custom_effect_snapshot_;
            if (!display_record_ || display_record_->snapshot != custom_effect_snapshot_ || display_record_->custom != custom_frame_drawing_ || display_record_->complete != custom_frame_complete_) {
                display_record_ = std::make_shared<const shaders::DisplayRecord>(shaders::DisplayRecord{custom_effect_snapshot_, custom_frame_drawing_, live_programs_, custom_frame_complete_});
                if (shader_service_)
                    shader_service_->observeDisplay(display_record_);
            }
        }
        return frame;
    }

    void RenderingManager::attachCustomEffect(SceneRenderState& state, const SceneManager& scene_manager, const float time) const {
        const auto snapshot = export_draw_ ? export_draw_->snapshot : custom_effect_snapshot_;
        if (!snapshot || (!export_draw_ && shader_service_ && snapshot->epoch != shader_service_->projectToken()[0]))
            return;
        const auto scene = shaders::captureEffectScene(scene_manager.getScene(), state.model_transforms.size());
        state.custom_effect = shaders::makeCustomEffectState(*snapshot, scene, time, sequencer_custom_reveal_);
    }

    Error RenderingManager::shaderWaitError(const Error& error, const std::stop_token& stop) {
        // The viewer thread cannot wait for them.
        if (error.code() == ErrorCode::ContractViolation)
            return shadersNotReady();
        using namespace lichtfeld::Strings;
        std::string message =
            error.code() != ErrorCode::Cancelled
                ? LOCF(Runtime::EXPORT_SHADER_UNAVAILABLE, std::string(error.user_message()))
                : LOC(stop.stop_requested() ? Runtime::EXPORT_CANCELLED : Runtime::EXPORT_STOPPED);
        return make_error(ErrorInit{.code = error.code(),
                                    .domain = ErrorDomain::Rendering,
                                    .user_message = std::move(message),
                                    .detection = LFS_SOURCE_SITE_CURRENT()});
    }

    Error RenderingManager::shadersNotReady() {
        return make_error(ErrorInit{.code = ErrorCode::FailedPrecondition,
                                    .domain = ErrorDomain::Rendering,
                                    .user_message = LOC(lichtfeld::Strings::Runtime::EXPORT_SHADER_NOT_READY),
                                    .detection = LFS_SOURCE_SITE_CURRENT()});
    }

    RenderingManager::SplatMotion RenderingManager::displayedSplatMotion() const {
        if (display_record_ && display_record_->custom)
            return SplatMotion::CustomEffect;
        if (sequencer_custom_reveal_ ||
            (sequencer_reveal_ &&
             lfs::sequencer::revealMovesSplats(static_cast<lfs::sequencer::RevealEffect>(sequencer_reveal_->effect))))
            return SplatMotion::Reveal;
        return SplatMotion::None;
    }

    void RenderingManager::notifyAsyncLodResultsReady() {
        requestRenderFollowUp();
    }

    void RenderingManager::setViewportResizeActive(
        const bool active,
        const ViewportResizeRenderPolicy render_policy) {
        if (const DirtyMask dirty = frame_lifecycle_service_.setViewportResizeActive(active, render_policy); dirty) {
            markDirty(dirty, lfs::vis::FrameReason::SceneChange);
            std::function<void()> wake_callback;
            {
                std::scoped_lock lock(wake_callback_mutex_);
                wake_callback = wake_callback_;
            }
            if (wake_callback) {
                wake_callback();
            }
        }
    }

    void RenderingManager::requestResizeTrainingPause(TrainerManager* const trainer_manager) {
        if (resize_training_pause_active_ || !trainer_manager || !trainer_manager->isRunning()) {
            return;
        }

        trainer_manager->pauseTrainingTemporary();
        resize_training_pause_trainer_ = trainer_manager;
        resize_training_pause_active_ = true;
    }

    void RenderingManager::releaseResizeTrainingPause() {
        if (!resize_training_pause_active_) {
            return;
        }

        if (resize_training_pause_trainer_) {
            resize_training_pause_trainer_->resumeTrainingTemporary();
        }
        resize_training_pause_trainer_ = nullptr;
        resize_training_pause_active_ = false;
    }

    void RenderingManager::setLodAvailable(bool available) {
        lod_available_ = available;
        if (available) {
            auto settings = getSettings();
            if (applySparkLodViewerDefaults(settings)) {
                updateSettings(settings, DirtyFlag::ALL);
            }
        }
    }

    void RenderingManager::setLodEnabled(bool enabled) {
        auto settings = getSettings();
        settings.lod_enabled = enabled;
        const bool changed = enabled && applySparkLodViewerDefaults(settings);
        updateSettings(settings, changed ? DirtyFlag::ALL : DirtyFlag::SPLATS);
    }

    SparkLodController::Stats RenderingManager::getLodStats() const {
        SparkLodController::Stats stats;
        if (lod_controller_) {
            stats = lod_controller_->stats();
        }

        bool gpu_selection_eligible = false;
        float render_scale_setting = 1.0f;
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            stats.enabled = settings_.lod_enabled;
            stats.requested_max_splats = settings_.lod_max_splats;
            if (stats.max_splats == 0) {
                stats.max_splats = settings_.lod_max_splats;
            }
            if (stats.lod_render_scale == 0.0f) {
                stats.lod_render_scale = settings_.lod_render_scale;
            }
            stats.behind_camera_penalty = settings_.lod_behind_camera_penalty;
            stats.cone_foveation = settings_.lod_cone_foveation;
            stats.cone_inner_degrees = settings_.lod_cone_inner_degrees;
            stats.cone_outer_degrees = settings_.lod_cone_outer_degrees;
            gpu_selection_eligible = settings_.lod_enabled;
            render_scale_setting = settings_.lod_render_scale;
        }

        if (gpu_selection_eligible && vksplat_viewport_renderer_) {
            const auto gpu = vksplat_viewport_renderer_->gpuLodSelectionStatus();
            if (gpu.active) {
                // The CPU controller is frozen at its bootstrap cut in GPU
                // mode; report the selector's live numbers instead.
                stats.gpu_selection = true;
                stats.selected_splats = gpu.selected;
                stats.output_size = gpu.selected;
                // Effective target = LOD Budget x Render Scale (Spark-style
                // quality scaler); the overlay shows both when they differ.
                stats.max_splats = std::max<size_t>(
                    1,
                    static_cast<size_t>(
                        std::llround(static_cast<double>(stats.requested_max_splats) *
                                     std::max(render_scale_setting, 0.1f))));
                stats.budget_repair_active = false;
                stats.budget_fill_active = false;
                stats.budget_limited = gpu.overflow > 0;
                stats.threshold_limited = gpu.overflow == 0;
                stats.output_limited = false;
                if (stats.pixel_scale_limit > 0.0f) {
                    stats.pixel_scale_limit *= gpu.pixel_scale_feedback;
                }
                if (gpu.chunk_count > 0) {
                    stats.chunk_count = gpu.chunk_count;
                    stats.resident_chunks = gpu.resident_chunks;
                    stats.touched_chunks = gpu.touched_chunks;
                }
                stats.gpu_output_capacity = gpu.capacity;
                stats.gpu_overflow = gpu.overflow;
                stats.gpu_pixel_scale_feedback = gpu.pixel_scale_feedback;
                stats.pool_pages = gpu.pool_pages;
                stats.streaming_jobs = gpu.streaming_jobs;
                stats.miss_chunks = gpu.miss_chunks;
                stats.deferred_requests = gpu.deferred_requests;
                stats.admission_frozen = gpu.admission_frozen;
            }
        }

        stats.available = lod_available_ || stats.has_tree;
        stats.active = stats.has_tree && lod_controller_ != nullptr &&
                       (stats.enabled || stats.full_quality_reference);
        return stats;
    }

    void RenderingManager::releaseSceneModelResources() {
        retireViewportOutput();

        point_cloud_colors_cache_ = {};
        point_cloud_colors_cache_key_ = nullptr;
        point_cloud_colors_cache_size_ = 0;
        ++point_cloud_data_revision_;
        ++point_cloud_preview_selection_revision_;

        if (vksplat_viewport_renderer_) {
            vksplat_viewport_renderer_->releaseSceneResources();
        }
        if (point_cloud_vulkan_renderer_) {
            point_cloud_vulkan_renderer_->reset();
        }
        cached_point_cloud_filters_ = {};
        cached_point_cloud_preview_active_ = false;
        frame_lifecycle_service_.resetModelTracking();
        // The viewport is empty now; draw whatever the scene still holds.
        markDirty(DirtyFlag::ALL, FrameReason::SceneChange);
    }

    void RenderingManager::unbindViewportSceneImage() {
        if (viewport_interop_)
            viewport_interop_->setSceneImage({}, {}, false, 0);
    }

    // Call before a renderer destroys its output images. A cached frame returns the
    // handles kept here, and a GUI-only frame presents the ones the interop holds.
    // Image generations keep counting: an interop slot skips the upload of an image
    // whose generation it has already seen.
    void RenderingManager::retireViewportOutput() {
        if (shader_service_)
            shader_service_->observeDisplay({});
        display_record_.reset();
        viewport_artifact_service_.clearViewportOutput();
        clearVulkanViewportImageState();
        vulkan_viewport_coordinate_size_ = {0, 0};
        clearVulkanMeshFrame();
        unbindViewportSceneImage();
    }

    void RenderingManager::clearVulkanViewportImageState(const glm::ivec2 size,
                                                         const bool flip_y,
                                                         const glm::ivec2 alloc_size) {
        vulkan_viewport_image_.reset();
        vulkan_external_viewport_image_ = VK_NULL_HANDLE;
        vulkan_external_viewport_image_view_ = VK_NULL_HANDLE;
        vulkan_external_viewport_image_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
        vulkan_external_viewport_image_generation_ = 0;
        vulkan_viewport_image_size_ = size;
        vulkan_viewport_image_alloc_size_ = alloc_size.x > 0 && alloc_size.y > 0 ? alloc_size : size;
        vulkan_viewport_image_flip_y_ = flip_y;
    }

    void RenderingManager::releaseSceneRenderResources() {
        clearSelectionIsolationView();
        retireViewportOutput();
        live_programs_.reset();
        vksplat_stale_frame_guard_.onSuccess();
        invalidateGTComparisonImageCache();
        last_logged_vksplat_render_error_.clear();

        point_cloud_colors_cache_ = {};
        point_cloud_colors_cache_key_ = nullptr;
        point_cloud_colors_cache_size_ = 0;
        ++point_cloud_data_revision_;
        ++point_cloud_preview_selection_revision_;

        if (vksplat_viewport_renderer_) {
            vksplat_viewport_renderer_->reset();
        }
        // Renderer reset frees ring cells; clear manager GT ticket state so the
        // next frame does not poll a stale ticket id against a fresh ring.
        gt_async_depth_ticket_ = 0;
        gt_async_refresh_pending_ = false;
        gt_async_depth_dest_ = {};
        gt_async_ticket_mode_ = GTComparisonMode::RGB;
        gt_async_ticket_intrinsics_.reset();
        gt_async_ticket_flip_y_ = false;
        gt_async_ticket_metadata_ = {};
        gt_async_held_display_.reset();
        gt_async_held_flip_y_ = false;
        gt_async_held_metadata_ = {};
        if (point_cloud_vulkan_renderer_) {
            point_cloud_vulkan_renderer_->reset();
        }
        cached_point_cloud_filters_ = {};
        cached_point_cloud_preview_active_ = false;
        frame_lifecycle_service_.resetModelTracking();
        lfs::core::Tensor::trim_memory_pool();
    }

    void RenderingManager::releaseIdleVksplatScratch(const bool training_active) {
        if (!vksplat_viewport_renderer_) {
            vksplat_idle_since_ = {};
            vksplat_scratch_released_ = true;
            return;
        }
        // A parked refresh polls for its turn on the training arena; releasing
        // here would cancel the reservation it is waiting on.
        if (parked_arena_retry_ != 0) {
            return;
        }

        const auto now = std::chrono::steady_clock::now();
        bool under_pressure = lfs::core::MemoryPressureCoordinator::instance().pressure_active();
        if (!under_pressure) {
            if (now - last_arena_pressure_check_ >= ARENA_PRESSURE_CHECK_INTERVAL) {
                const auto* const arena = lfs::core::GlobalArenaManager::instance().try_get_arena();
                last_arena_under_pressure_ = arena != nullptr && arena->is_under_memory_pressure();
                last_arena_pressure_check_ = now;
            }
            under_pressure = last_arena_under_pressure_;
        }
        if (vksplat_scratch_released_ && !under_pressure) {
            // A passive preview claims the shared prefix again but does not end
            // the idle period, so hand the prefix back to the trainer. Private
            // scratch stays allocated for the next preview.
            if (training_active) {
                vksplat_viewport_renderer_->markSharedScratchReclaimEligible();
            }
            return;
        }

        if (vksplat_idle_since_ == std::chrono::steady_clock::time_point{}) {
            vksplat_idle_since_ = now;
        }
        const bool release_private_scratch =
            now - vksplat_idle_since_ >= kVksplatIdleScratchReleaseDelay;
        if (under_pressure || release_private_scratch) {
            // During training the shared arena is owned by FastGS; only mark the
            // viewer prefix reclaimable. In viewer mode release both private and
            // shared scratch and trim cached CUDA pool pages after idle settle.
            vksplat_viewport_renderer_->releaseScratchOnIdle(
                !training_active,
                training_active && (release_private_scratch || under_pressure));
            if (viewport_interop_ && last_vulkan_context_) {
                viewport_interop_->trimIdle(*last_vulkan_context_);
            }
            if (!training_active) {
                lfs::core::Tensor::trim_memory_pool();
            }
            vksplat_idle_since_ = now;
            if (release_private_scratch) {
                vksplat_scratch_released_ = true;
            }
        }
    }

    void RenderingManager::retainVksplatScratch() {
        vksplat_idle_since_ = std::chrono::steady_clock::now();
        vksplat_scratch_released_ = false;
    }

    double RenderingManager::secondsUntilVksplatScratchRelease() const {
        if (!vksplat_viewport_renderer_ || parked_arena_retry_ != 0 || vksplat_scratch_released_ ||
            vksplat_idle_since_ == std::chrono::steady_clock::time_point{})
            return std::numeric_limits<double>::infinity();
        const auto due = vksplat_idle_since_ + kVksplatIdleScratchReleaseDelay;
        return std::max(0.0, std::chrono::duration<double>(due - std::chrono::steady_clock::now()).count());
    }

    lfs::Result<void> RenderingManager::updateSettingsFromUser(const RenderSettings& new_settings) {
        bool validate_environment = false;
        bool orthographic_selected = false;
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            orthographic_selected = new_settings.orthographic && !settings_.orthographic &&
                                    settings_.equirectangular;
            validate_environment = settings_.environment_map_path != new_settings.environment_map_path ||
                                   (settings_.environment_mode != new_settings.environment_mode &&
                                    new_settings.environment_mode == EnvironmentBackgroundMode::Equirectangular);
        }
        if (validate_environment) {
            const auto path = core::utf8_to_path(new_settings.environment_map_path);
            if (const auto result = validateEnvironmentMapForUser(path); !result)
                return result;
        }
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            if (settings_.environment_mode != new_settings.environment_mode) {
                project_environment_mode_explicit_ = true;
            }
            if (settings_.focal_length_mm != new_settings.focal_length_mm ||
                settings_.equirectangular != new_settings.equirectangular ||
                settings_.orthographic != new_settings.orthographic ||
                settings_.ortho_scale != new_settings.ortho_scale) {
                split_view_service_.clearPreCameraViewProjection();
                syncPreCameraViewProjectionFlagLocked();
            }
            skybox_auto_enabled_on_open_ = false;
            if (settings_.environment_mode != new_settings.environment_mode ||
                settings_.environment_map_path != new_settings.environment_map_path ||
                settings_.environment_rotation_degrees != new_settings.environment_rotation_degrees) {
                training_panorama_shown_ = false; // the user took over the environment
            }
        }
        if (new_settings.orthographic && new_settings.equirectangular) {
            auto projection_settings = new_settings;
            // Select the newly enabled projection. Ambiguous requests retain
            // panorama's existing rendering priority.
            if (orthographic_selected) {
                projection_settings.equirectangular = false;
            } else {
                projection_settings.orthographic = false;
            }
            applySettings(projection_settings, DirtyFlag::ALL, true);
        } else {
            applySettings(new_settings, DirtyFlag::ALL, true);
        }
        return {};
    }

    void RenderingManager::restoreSettingsFromProject(const RenderSettings& settings,
                                                      const bool explicit_environment_mode) {
        RenderSettings restored = settings;
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            split_view_service_.clearPreCameraViewProjection();
            syncPreCameraViewProjectionFlagLocked();
            project_environment_mode_explicit_ = explicit_environment_mode;
            if (!explicit_environment_mode &&
                restored.environment_mode == EnvironmentBackgroundMode::SolidColor &&
                skybox_auto_enabled_on_open_ && learned_skybox_ != nullptr) {
                restored.environment_mode = EnvironmentBackgroundMode::Skysphere;
            }
            skybox_auto_enabled_on_open_ = false;
        }
        if (restored.environment_mode == EnvironmentBackgroundMode::Equirectangular) {
            (void)validateEnvironmentMapForUser(
                core::utf8_to_path(restored.environment_map_path));
        }
        updateSettings(restored);
    }

    void RenderingManager::setLearnedSkybox(std::shared_ptr<const lfs::core::SkyboxSHSnapshot> snapshot,
                                            const bool auto_enable_from_solid,
                                            const bool force_from_solid) {
        bool changed = false;
        bool mode_changed = false;
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            learned_skybox_trainer_ = nullptr;
            learned_skybox_visible_ = true;
            if (learned_skybox_ != snapshot &&
                (!learned_skybox_ || !snapshot || learned_skybox_->revision != snapshot->revision ||
                 learned_skybox_->degree != snapshot->degree || learned_skybox_->coeffs != snapshot->coeffs)) {
                learned_skybox_ = std::move(snapshot);
                changed = true;
            }
            if (auto_enable_from_solid && learned_skybox_) {
                skybox_auto_enabled_on_open_ = true;
                if ((!project_environment_mode_explicit_ || force_from_solid) &&
                    settings_.environment_mode == EnvironmentBackgroundMode::SolidColor) {
                    settings_.environment_mode = EnvironmentBackgroundMode::Skysphere;
                    project_environment_mode_explicit_ = false;
                    changed = true;
                    mode_changed = true;
                }
            } else if (!learned_skybox_) {
                skybox_auto_enabled_on_open_ = false;
                if (settings_.environment_mode == EnvironmentBackgroundMode::Skysphere) {
                    settings_.environment_mode = EnvironmentBackgroundMode::SolidColor;
                    changed = true;
                    mode_changed = true;
                }
            } else {
                skybox_auto_enabled_on_open_ = false;
            }
        }
        if (mode_changed) {
            markDirty(DirtyFlag::ALL, FrameReason::SettingsChange);
            auto& generation = app_store().render_settings_generation;
            generation.set(generation.get() + 1);
        } else if (changed) {
            markDirty(DirtyFlag::SPLATS | DirtyFlag::VIEWPORT, FrameReason::SettingsChange);
        }
    }

    void RenderingManager::deactivateAutoSkyboxMode() {
        bool mode_changed = false;
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            skybox_auto_enabled_on_open_ = false;
            if (!project_environment_mode_explicit_ &&
                settings_.environment_mode == EnvironmentBackgroundMode::Skysphere) {
                settings_.environment_mode = EnvironmentBackgroundMode::SolidColor;
                mode_changed = true;
            }
        }
        if (mode_changed) {
            markDirty(DirtyFlag::ALL, FrameReason::SettingsChange);
            auto& generation = app_store().render_settings_generation;
            generation.set(generation.get() + 1);
        }
    }

    void RenderingManager::clearLearnedSkybox() {
        bool changed = false;
        bool mode_changed = false;
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            if (learned_skybox_ != nullptr) {
                learned_skybox_.reset();
                changed = true;
            }
            learned_skybox_trainer_ = nullptr;
            learned_skybox_visible_ = true;
            auto_enabled_skybox_trainer_ = nullptr;
            skybox_auto_enabled_on_open_ = false;
            project_environment_mode_explicit_ = false;
            if (settings_.environment_mode == EnvironmentBackgroundMode::Skysphere) {
                settings_.environment_mode = EnvironmentBackgroundMode::SolidColor;
                changed = true;
                mode_changed = true;
            }
        }
        if (mode_changed) {
            markDirty(DirtyFlag::ALL, FrameReason::SettingsChange);
            auto& generation = app_store().render_settings_generation;
            generation.set(generation.get() + 1);
        } else if (changed) {
            markDirty(DirtyFlag::SPLATS | DirtyFlag::VIEWPORT, FrameReason::SettingsChange);
        }
    }

    void RenderingManager::setEnvironmentMapPathLocked(const std::string& path) {
        if (settings_.environment_map_path == path)
            return;
        settings_.environment_map_path = path;
        environment_map_path_ = std::make_shared<const std::filesystem::path>(core::utf8_to_path(path));
    }

    std::filesystem::path RenderingManager::environmentMapPath() const {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        return *environment_map_path_;
    }

    bool RenderingManager::releaseTrainingPanoramaLocked() {
        training_panorama_path_.clear();
        if (!std::exchange(training_panorama_shown_, false))
            return false;
        const auto previous = std::exchange(before_training_panorama_, {});
        settings_.environment_mode =
            previous.mode == EnvironmentBackgroundMode::Skysphere && !learned_skybox_
                ? EnvironmentBackgroundMode::SolidColor
                : previous.mode;
        settings_.environment_rotation_degrees = previous.rotation_degrees;
        setEnvironmentMapPathLocked(previous.map_path);
        return true;
    }

    void RenderingManager::syncTrainingPanorama(const std::optional<TrainingPanorama>& panorama) {
        bool changed = false;
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            if (panorama) {
                const auto map_path = core::path_to_utf8(panorama->path);
                const auto shows_panorama = [&] {
                    return settings_.environment_mode == EnvironmentBackgroundMode::Equirectangular &&
                           settings_.environment_map_path == map_path;
                };
                if (training_panorama_path_ != map_path) {
                    training_panorama_path_ = map_path;
                    if (!std::exchange(training_panorama_shown_, true)) {
                        before_training_panorama_ = {.mode = settings_.environment_mode,
                                                     .map_path = settings_.environment_map_path,
                                                     .rotation_degrees = settings_.environment_rotation_degrees};
                        // A reopened project already shows it; there is no earlier environment to return to.
                        if (shows_panorama())
                            before_training_panorama_ = {.map_path = std::string(kDefaultEnvironmentMapPath)};
                    }
                }
                if (training_panorama_shown_ &&
                    (!shows_panorama() || settings_.environment_rotation_degrees != panorama->rotation_degrees)) {
                    settings_.environment_mode = EnvironmentBackgroundMode::Equirectangular;
                    settings_.environment_rotation_degrees = panorama->rotation_degrees;
                    setEnvironmentMapPathLocked(map_path);
                    changed = true;
                }
            } else {
                changed = releaseTrainingPanoramaLocked();
            }
        }
        if (changed) {
            markDirty(DirtyFlag::ALL, FrameReason::SettingsChange);
            auto& generation = app_store().render_settings_generation;
            generation.set(generation.get() + 1);
        }
    }

    bool RenderingManager::isEnvironmentModeExplicit() const {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        return project_environment_mode_explicit_;
    }

    bool RenderingManager::hasLearnedSkybox() const {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        return learned_skybox_ != nullptr && learned_skybox_visible_;
    }

    std::shared_ptr<const lfs::core::SkyboxSHSnapshot> RenderingManager::learnedSkyboxSnapshot() const {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        return learned_skybox_visible_ ? learned_skybox_ : nullptr;
    }

    bool RenderingManager::setViewportRenderMode(std::string_view mode) {
        if (mode != "splats" && mode != "points" && mode != "rings" && mode != "centers")
            return false;
        auto settings = getSettings();
        const bool points = mode == "points";
        const bool changed = settings.point_cloud_mode != points;
        settings.point_cloud_mode = points;
        settings.show_rings = mode == "rings";
        settings.show_center_markers = mode == "centers";
        updateSettings(settings, changed && points ? DirtyFlag::ALL : DirtyFlag::SELECTION);
        if (auto* viewer = python::get_visualizer())
            viewer->projectMarkSessionChapterCommitted("VIEW");
        return true;
    }

    void RenderingManager::updateSettings(const RenderSettings& new_settings) {
        updateSettings(new_settings, DirtyFlag::ALL);
    }

    void RenderingManager::updateSettings(const RenderSettings& new_settings, const DirtyMask dirty_flags) {
        applySettings(new_settings, dirty_flags, false);
    }

    void RenderingManager::applySettings(const RenderSettings& new_settings, const DirtyMask dirty_flags,
                                         const bool preserve_atmosphere_phase) {
        RenderSettings sanitized_settings = new_settings;
        // Restored settings retain panorama's rendering priority. Input must
        // use that same projection even when an older project saved both flags.
        const auto lens_value = [](float value, float fallback, float low, float high) {
            return std::isfinite(value) ? std::clamp(value, low, high) : fallback;
        };
        sanitized_settings.focal_length_mm = lens_value(
            sanitized_settings.focal_length_mm,
            lfs::rendering::DEFAULT_FOCAL_LENGTH_MM,
            lfs::rendering::MIN_FOCAL_LENGTH_MM,
            lfs::rendering::MAX_FOCAL_LENGTH_MM);
        sanitized_settings.focus_distance = lens_value(sanitized_settings.focus_distance, 5.0f, 0.01f, 100000.0f);
        sanitized_settings.aperture_fstop = lens_value(sanitized_settings.aperture_fstop, 4.0f, 0.7f, 64.0f);
        sanitized_settings.lens_scene_units_per_meter =
            lens_value(sanitized_settings.lens_scene_units_per_meter, 1.0f, 0.001f, 1000.0f);
        if (sanitized_settings.equirectangular) {
            sanitized_settings.orthographic = false;
        }
        const auto backend = sceneUpscalerBackendFromId(sanitized_settings.scene_upscaler)
                                 .value_or(SceneUpscalerBackend::Native);
        if (!sceneUpscalerPreset(backend, sanitized_settings.scene_upscaler_preset)) {
            sanitized_settings.scene_upscaler_preset = loadSceneUpscalerPresetPreference(
                std::string(sceneUpscalerBackendId(backend)));
        }
        const auto preset = sceneUpscalerPreset(backend, sanitized_settings.scene_upscaler_preset)
                                .value_or(defaultSceneUpscalerPreset(backend));
        sanitized_settings.scene_upscaler = std::string(sceneUpscalerBackendId(backend));
        sanitized_settings.scene_upscaler_preset = std::string(preset.id);
        sanitized_settings.scene_upscaler_scale = preset.input_scale;
        bool clear_metrics = false;
        bool lod_request_changed = false;
        bool lod_enabled_turned_on = false;
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            if (split_view_service_.isGTComparisonActive(settings_) ||
                split_view_service_.isGTComparisonActive(sanitized_settings)) {
                sanitized_settings.show_camera_frustums = false;
            }
            const auto focused_panel_index = splitViewPanelIndex(focusedGridPanelLocked());
            const bool grid_plane_changed = settings_.grid_plane != sanitized_settings.grid_plane;
            const bool grid_turned_visible =
                !(settings_.show_grid && settings_.grid_opacity > 0.0f) &&
                (sanitized_settings.show_grid && sanitized_settings.grid_opacity > 0.0f);
            lod_enabled_turned_on = !settings_.lod_enabled && sanitized_settings.lod_enabled;
            lod_request_changed =
                settings_.lod_enabled != sanitized_settings.lod_enabled ||
                settings_.lod_max_splats != sanitized_settings.lod_max_splats ||
                settings_.lod_render_scale != sanitized_settings.lod_render_scale ||
                settings_.lod_behind_camera_penalty != sanitized_settings.lod_behind_camera_penalty ||
                settings_.lod_cone_foveation != sanitized_settings.lod_cone_foveation ||
                settings_.lod_cone_inner_degrees != sanitized_settings.lod_cone_inner_degrees ||
                settings_.lod_cone_outer_degrees != sanitized_settings.lod_cone_outer_degrees;

            // Update preview color if changed
            if (settings_.selection_color_preview != sanitized_settings.selection_color_preview) {
                const auto& p = sanitized_settings.selection_color_preview;
                lfs::rendering::config::setSelectionPreviewColor(make_float3(p.x, p.y, p.z));
            }

            // Update center marker color (group 0) if changed
            if (settings_.selection_color_center_marker != sanitized_settings.selection_color_center_marker) {
                const auto& m = sanitized_settings.selection_color_center_marker;
                lfs::rendering::config::setSelectionGroupColor(0, make_float3(m.x, m.y, m.z));
            }

            if (sanitized_settings.camera_metrics_mode == RenderSettings::CameraMetricsMode::Off) {
                clear_metrics = true;
            } else if (camera_interaction_service_.currentCameraId() >= 0 &&
                       shouldRefreshCameraMetricsForSettings(settings_, sanitized_settings)) {
                clear_metrics = true;
            }

            const auto previous_backend = settings_.raster_backend;
            const bool previous_gut = settings_.gut;
            // Edits can carry an older snapshot than the rendered frame. Keep
            // live wind displacement in scene units when changing the range.
            const glm::dvec2 wind_displacement =
                glm::dvec2(settings_.haze_offset_x, settings_.haze_offset_z) *
                static_cast<double>(settings_.haze_visibility);
            setEnvironmentMapPathLocked(sanitized_settings.environment_map_path);
            settings_ = sanitized_settings;
            settings_.haze_mode = std::clamp(settings_.haze_mode, 0, 1);
            settings_.haze_strength = lens_value(settings_.haze_strength, 100.0f, 0.0f, 100.0f);
            settings_.haze_visibility = lens_value(settings_.haze_visibility, 20.0f, 0.01f, 100000.0f);
            if (preserve_atmosphere_phase) {
                settings_.haze_offset_x = wind_displacement.x / settings_.haze_visibility;
                settings_.haze_offset_z = wind_displacement.y / settings_.haze_visibility;
            }
            for (double* offset : {&settings_.haze_offset_x, &settings_.haze_offset_z}) {
                if (!std::isfinite(*offset) || std::abs(*offset) > 1.0e6)
                    *offset = 0.0;
            }
            settings_.haze_start = lens_value(settings_.haze_start, 0.0f, 0.0f, 100000.0f);
            settings_.haze_variation = lens_value(settings_.haze_variation, 30.0f, 0.0f, 100.0f);
            settings_.haze_scale = lens_value(settings_.haze_scale, 100.0f, 25.0f, 300.0f);
            settings_.haze_turbulence = lens_value(settings_.haze_turbulence, 45.0f, 0.0f, 100.0f);
            settings_.haze_direction = lens_value(settings_.haze_direction, 0.0f, 0.0f, 360.0f);
            settings_.haze_speed = lens_value(settings_.haze_speed, 0.0f, 0.0f, 100.0f);
            for (int i = 0; i < 3; ++i)
                settings_.haze_color[i] = lens_value(settings_.haze_color[i], default_haze_color[i], 0.0f, 1.0f);
            settings_.chromatic_shift = std::isfinite(settings_.chromatic_shift)
                                            ? std::clamp(settings_.chromatic_shift, 0.0f, max_chromatic_shift)
                                            : default_chromatic_shift;
            settings_.chromatic_edge_bias = std::isfinite(settings_.chromatic_edge_bias)
                                                ? std::clamp(settings_.chromatic_edge_bias, 0.0f, 100.0f)
                                                : default_chromatic_edge_bias;
            const bool gut_toggle_only =
                settings_.raster_backend == previous_backend && settings_.gut != previous_gut;
            settings_.raster_backend = gut_toggle_only
                                           ? lfs::rendering::viewerRasterBackendForGutMode(settings_.gut)
                                           : lfs::rendering::normalizeViewerRasterBackend(
                                                 settings_.raster_backend, settings_.gut);
            settings_.gut = lfs::rendering::isGutBackend(settings_.raster_backend);
            settings_.transparency_mode = static_cast<lfs::rendering::GaussianTransparencyMode>(
                std::clamp(static_cast<int>(settings_.transparency_mode), 0, 2));
            settings_.stochastic_max_frames = std::clamp(settings_.stochastic_max_frames, 1, 1024);
            enforceProjectionBackend(settings_, true);
            sanitizeDepthViewSettings(settings_);
            sanitizeGTComparisonSettings(settings_);
            settings_.grid_plane = clampGridPlane(settings_.grid_plane);
            if (split_view_service_.isIndependentDualActive(settings_)) {
                if (grid_plane_changed) {
                    panel_grid_planes_[focused_panel_index] = settings_.grid_plane;
                }
            } else {
                syncGridPlanesLocked(settings_.grid_plane);
            }
            const DirtyMask effective_dirty =
                grid_turned_visible ? (dirty_flags | DirtyFlag::SPLATS) : dirty_flags;
            markDirty(effective_dirty, lfs::vis::FrameReason::SettingsChange);
        }

        if (lod_request_changed && lod_controller_) {
            lod_controller_->invalidatePendingWork();
        }
        if (lod_enabled_turned_on) {
            lod_controller_needs_sync_traversal_ = true;
        }

        auto& render_settings_generation = app_store().render_settings_generation;
        render_settings_generation.set(render_settings_generation.get() + 1);

        if (clear_metrics) {
            invalidateCameraMetricsRequests(true);
        }
    }

    RenderSettings RenderingManager::getSettings() const {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        return settings_;
    }

    RenderingManager::CameraProjectionSettings RenderingManager::getCameraProjectionSettings() const {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        return {settings_.orthographic, settings_.focal_length_mm, settings_.ortho_scale};
    }

    void RenderingManager::setOrthographicScale(const float scale) {
        // Interactive zoom is bounded by its caller. A fitted or restored scale is taken as
        // it is: a large scene needs less than one pixel per world unit.
        if (!lfs::rendering::isValidOrthoScale(scale))
            return;
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            settings_.ortho_scale = scale;
            markDirty(DirtyFlag::CAMERA, lfs::vis::FrameReason::CameraMotion);
        }
        auto& generation = app_store().render_settings_generation;
        generation.set(generation.get() + 1);
    }

    void RenderingManager::reportSceneUpscalerRuntimeSelection(
        const SceneUpscalerSelection selection) {
        std::lock_guard lock(settings_mutex_);
        if (scene_upscaler_runtime_selection_ == selection)
            return;
        scene_upscaler_runtime_selection_ = selection;
        // Presentation prepares reconstruction after the scene render. Schedule
        // the next render to use the reported resolution, even with an idle camera.
        markDirty(DirtyFlag::VIEWPORT, FrameReason::SettingsChange);
    }

    SceneUpscalerSelection RenderingManager::sceneUpscalerRuntimeSelection() const {
        std::lock_guard lock(settings_mutex_);
        return scene_upscaler_runtime_selection_;
    }

    void RenderingManager::setOrthographic(const bool enabled, const float viewport_height,
                                           const float distance_to_pivot,
                                           const bool preserve_camera_view_projection) {
        std::unique_lock<std::mutex> lock(settings_mutex_);

        if (!preserve_camera_view_projection) {
            split_view_service_.clearPreCameraViewProjection();
            syncPreCameraViewProjectionFlagLocked();
        }

        const bool projection_changed = enabled && settings_.equirectangular;
        if (projection_changed) {
            settings_.equirectangular = false;
            enforceProjectionBackend(settings_, true);
        }

        constexpr float MIN_DISTANCE = 0.01f;

        if (viewport_height <= 0.0f || distance_to_pivot <= MIN_DISTANCE) {
            LOG_WARN("setOrthographic: invalid viewport_height={} or distance={}", viewport_height, distance_to_pivot);
            if (enabled && !settings_.orthographic) {
                settings_.ortho_scale = lfs::rendering::DEFAULT_ORTHO_SCALE;
            }
        } else if (enabled && !settings_.orthographic) {
            const float vfov = lfs::rendering::focalLengthToVFov(settings_.focal_length_mm);
            const float half_tan_fov = std::tan(glm::radians(vfov) * 0.5f);
            settings_.ortho_scale = std::clamp(
                viewport_height / (2.0f * distance_to_pivot * half_tan_fov),
                lfs::rendering::MIN_ORTHO_SCALE, lfs::rendering::MAX_ORTHO_SCALE);
        }

        settings_.orthographic = enabled;
        markDirty(DirtyFlag::CAMERA, lfs::vis::FrameReason::CameraMotion);
        lock.unlock();

        if (projection_changed) {
            auto& generation = app_store().render_settings_generation;
            generation.set(generation.get() + 1);
        }
    }

    void RenderingManager::setOrthographic(const bool enabled, Viewport& primary_viewport,
                                           const bool preserve_camera_view_projection) {
        constexpr float MIN_DISTANCE = 0.01f;
        const auto pivot_depth = [](const Viewport& viewport) {
            const float axial = viewport.camera.pivotViewDepth();
            if (std::isfinite(axial) && axial > MIN_DISTANCE)
                return axial;
            return glm::length(viewport.camera.pivot - viewport.camera.t);
        };

        const auto before = getCameraProjectionSettings();
        const bool independent = isIndependentSplitViewActive();
        const float viewport_height = static_cast<float>(primary_viewport.windowSize.y);
        const float half_tan_fov =
            std::tan(glm::radians(lfs::rendering::focalLengthToVFov(before.focal_length_mm)) * 0.5f);
        const bool valid_lens = viewport_height > 0.0f && std::isfinite(half_tan_fov) && half_tan_fov > 0.0f;

        if (enabled == before.orthographic) {
            setOrthographic(enabled, viewport_height, pivot_depth(primary_viewport),
                            preserve_camera_view_projection);
            return;
        }

        if (enabled) {
            setOrthographic(true, viewport_height, pivot_depth(primary_viewport),
                            preserve_camera_view_projection);
            primary_viewport.ortho_scale_override.reset();
            if (independent) {
                auto& secondary = split_view_service_.secondaryViewport();
                const float depth = pivot_depth(secondary);
                secondary.ortho_scale_override =
                    valid_lens && depth > MIN_DISTANCE
                        ? std::clamp(viewport_height / (2.0f * depth * half_tan_fov),
                                     lfs::rendering::MIN_ORTHO_SCALE, lfs::rendering::MAX_ORTHO_SCALE)
                        : getCameraProjectionSettings().ortho_scale;
            }
            return;
        }

        const auto dolly_to_match = [&](Viewport& viewport) {
            if (!valid_lens)
                return;
            const float scale = viewport.effectiveOrthoScale(before.ortho_scale);
            viewport.camera.setPivotViewDepth(viewport_height / (2.0f * scale * half_tan_fov));
        };
        dolly_to_match(primary_viewport);
        if (independent)
            dolly_to_match(split_view_service_.secondaryViewport());
        setOrthographic(false, viewport_height, pivot_depth(primary_viewport),
                        preserve_camera_view_projection);
        primary_viewport.ortho_scale_override.reset();
    }

    void RenderingManager::capturePreCameraViewProjection() {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        split_view_service_.capturePreCameraViewProjection(settings_);
        syncPreCameraViewProjectionFlagLocked();
    }

    void RenderingManager::restorePreCameraViewProjection() {
        if (!has_pre_camera_view_projection_.load(std::memory_order_acquire)) {
            return;
        }

        SplitViewService::ProjectionRestoreResult restored;
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            restored = split_view_service_.restorePreCameraViewProjection(settings_);
            syncPreCameraViewProjectionFlagLocked();
            if (restored.restored) {
                markDirty(DirtyFlag::SPLATS | DirtyFlag::CAMERA | DirtyFlag::BACKGROUND | DirtyFlag::OVERLAY,
                          lfs::vis::FrameReason::SettingsChange);
            }
        }
        if (!restored.restored) {
            return;
        }
        if (restored.restore_equirectangular) {
            auto event = lfs::core::events::ui::RenderSettingsChanged{};
            event.equirectangular = *restored.restore_equirectangular;
            event.emit();
        }
        auto& generation = app_store().render_settings_generation;
        generation.set(generation.get() + 1);
    }

    float RenderingManager::getFovDegrees() const {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        return lfs::rendering::focalLengthToVFov(settings_.focal_length_mm);
    }

    float RenderingManager::getFocalLengthMm() const {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        return settings_.focal_length_mm;
    }

    void RenderingManager::setFocalLength(const float focal_mm) {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        split_view_service_.clearPreCameraViewProjection();
        syncPreCameraViewProjectionFlagLocked();
        settings_.focal_length_mm = std::clamp(focal_mm,
                                               lfs::rendering::MIN_FOCAL_LENGTH_MM,
                                               lfs::rendering::MAX_FOCAL_LENGTH_MM);
        markDirty(DirtyFlag::CAMERA, lfs::vis::FrameReason::CameraMotion);
    }

    void RenderingManager::advanceSplitOffset() {
        SplitViewService::ModeChangeResult result;
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            split_view_service_.advanceSplitOffset(settings_);
            result = split_view_service_.handleComparableNodesChanged(settings_, services().sceneOrNull());
            markDirty(DirtyFlag::SPLIT_VIEW | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SettingsChange);
        }
        applySplitModeChange(result);
    }

    SplitViewInfo RenderingManager::getSplitViewInfo() const {
        return split_view_service_.getInfo();
    }

    std::optional<SplitViewInfo> RenderingManager::getSplitViewInfoIfChanged(
        std::uint64_t& generation) const {
        return split_view_service_.getInfoIfChanged(generation);
    }

    bool RenderingManager::isSplitViewActive() const {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        return split_view_service_.isActive(settings_);
    }

    bool RenderingManager::isGTComparisonActive() const {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        return split_view_service_.isGTComparisonActive(settings_);
    }

    bool RenderingManager::hasGTComparisonAvailable() const {
        const auto* const scene_manager = services().sceneOrNull();
        if (!scene_manager || !scene_manager->hasDataset()) {
            return false;
        }

        const auto cameras = scene_manager->getScene().getAllCamerasCached();
        return cameras && std::any_of(cameras->begin(), cameras->end(), [](const auto& camera) {
                   return camera && camera->has_image() && !camera->image_path().empty();
               });
    }

    bool RenderingManager::isNodeComparisonActive() const {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        return splitViewUsesNodeComparison(settings_.split_view_mode);
    }

    GTComparisonMode RenderingManager::getGTComparisonMode() const {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        return settings_.gt_comparison_mode;
    }

    SplitViewMode RenderingManager::getSplitViewMode() const {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        return settings_.split_view_mode;
    }

    bool RenderingManager::setSplitViewMode(const SplitViewMode mode, const Viewport* const primary_viewport) {
        if (independent_panel_overrides_) {
            return false;
        }
        if (splitViewUsesGTComparison(mode) && !isGTComparisonActive() && !hasGTComparisonAvailable()) {
            LOG_WARN("GT comparison requires a loaded dataset with source images");
            return false;
        }
        if (mode == SplitViewMode::IndependentDual && !isIndependentSplitViewActive() && !primary_viewport) {
            return false;
        }
        if (splitViewUsesNodeComparison(mode)) {
            const auto* const scene_manager = services().sceneOrNull();
            std::optional<int32_t> left_id;
            std::optional<int32_t> right_id;
            size_t offset = 0;
            {
                std::lock_guard<std::mutex> lock(settings_mutex_);
                left_id = settings_.split_view_left_node_id;
                right_id = settings_.split_view_right_node_id;
                offset = settings_.split_view_offset;
            }
            if (!scene_manager ||
                !resolveNodeComparisonPair(scene_manager->getScene(), offset, left_id, right_id).has_value()) {
                return false;
            }
        }
        SplitViewService::ModeChangeResult result;
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            result = split_view_service_.setMode(settings_, mode, primary_viewport);
            syncPreCameraViewProjectionFlagLocked();
            if (result.current_mode == SplitViewMode::IndependentDual &&
                (result.mode_changed || result.render_settings_changed)) {
                syncGridPlanesLocked(settings_.grid_plane);
            }
            if (result.mode_changed || result.render_settings_changed) {
                if (splitViewUsesGTComparison(result.current_mode) ||
                    splitViewUsesGTComparison(result.previous_mode)) {
                    markDirty(DirtyFlag::SPLIT_VIEW | DirtyFlag::SPLATS | DirtyFlag::OVERLAY,
                              lfs::vis::FrameReason::SceneChange);
                } else if (result.current_mode == SplitViewMode::IndependentDual ||
                           result.previous_mode == SplitViewMode::IndependentDual) {
                    markDirty(DirtyFlag::SPLIT_VIEW | DirtyFlag::CAMERA | DirtyFlag::OVERLAY,
                              lfs::vis::FrameReason::CameraMotion);
                } else {
                    markDirty(DirtyFlag::SPLIT_VIEW | DirtyFlag::OVERLAY,
                              lfs::vis::FrameReason::SettingsChange);
                }
            }
        }
        applySplitModeChange(result);
        if (splitViewUsesGTComparison(result.previous_mode) &&
            !splitViewUsesGTComparison(result.current_mode)) {
            invalidateCameraMetricsRequests(true);
        }
        return true;
    }

    bool RenderingManager::setSplitViewNode(const SplitViewPanelId panel,
                                            const std::optional<int32_t> node_id,
                                            const bool enter_comparison) {
        if (independent_panel_overrides_) {
            return false;
        }
        auto* const scene_manager = services().sceneOrNull();
        if (node_id && *node_id != core::NULL_NODE) {
            if (!scene_manager) {
                return false;
            }
            const auto& scene = scene_manager->getScene();
            const auto* const node = scene.getNodeById(*node_id);
            if (!node || !isNodeComparable(scene, *node)) {
                return false;
            }
        }
        SplitViewService::ModeChangeResult result;
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            result = split_view_service_.setNodeComparisonNode(
                settings_, scene_manager, panel, node_id, enter_comparison);
            if (result.mode_changed || result.render_settings_changed) {
                markDirty(DirtyFlag::SPLIT_VIEW | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SettingsChange);
            }
        }
        applySplitModeChange(result);
        if (splitViewUsesGTComparison(result.previous_mode) &&
            !splitViewUsesGTComparison(result.current_mode)) {
            invalidateCameraMetricsRequests(true);
        }
        return true;
    }

    bool RenderingManager::setSplitViewNodes(const std::optional<int32_t> left_node_id,
                                             const std::optional<int32_t> right_node_id,
                                             const bool enter_comparison) {
        if (independent_panel_overrides_) {
            return false;
        }
        auto* const scene_manager = services().sceneOrNull();
        const auto validate_id = [scene_manager](const std::optional<int32_t> id) {
            if (!id || *id == core::NULL_NODE) {
                return true;
            }
            if (!scene_manager) {
                return false;
            }
            const auto& scene = scene_manager->getScene();
            const auto* const node = scene.getNodeById(*id);
            return node && isNodeComparable(scene, *node);
        };
        if (!validate_id(left_node_id) || !validate_id(right_node_id)) {
            return false;
        }
        SplitViewService::ModeChangeResult result;
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            result = split_view_service_.setNodeComparisonNodes(
                settings_, scene_manager, left_node_id, right_node_id, enter_comparison);
            if (result.mode_changed || result.render_settings_changed) {
                markDirty(DirtyFlag::SPLIT_VIEW | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SettingsChange);
            }
        }
        applySplitModeChange(result);
        if (splitViewUsesGTComparison(result.previous_mode) &&
            !splitViewUsesGTComparison(result.current_mode)) {
            invalidateCameraMetricsRequests(true);
        }
        return true;
    }

    std::pair<std::optional<int32_t>, std::optional<int32_t>> RenderingManager::getSplitViewNodes() const {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        return {settings_.split_view_left_node_id, settings_.split_view_right_node_id};
    }

    bool RenderingManager::isIndependentSplitViewActive() const {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        return split_view_service_.isIndependentDualActive(settings_) && !isSplitWipeActive();
    }

    void RenderingManager::setIndependentPanelOverrides(std::optional<IndependentSplitOverrides> overrides) {
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            independent_panel_overrides_ = std::move(overrides);
            if (split_view_service_.isIndependentDualActive(settings_))
                settings_.grid_plane = panel_grid_planes_[splitViewPanelIndex(focusedGridPanelLocked())];
        }
        markDirty(DirtyFlag::ALL, FrameReason::SceneChange);
    }

    float RenderingManager::getSplitPosition() const {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        return settings_.split_position;
    }

    void RenderingManager::setFocusedSplitPanel(const SplitViewPanelId panel) {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        split_view_service_.setFocusedPanel(panel);
        if (split_view_service_.isIndependentDualActive(settings_)) {
            settings_.grid_plane = panel_grid_planes_[splitViewPanelIndex(focusedGridPanelLocked())];
        }
    }

    int RenderingManager::getGridPlaneForPanel(const SplitViewPanelId panel) const {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        return panel_grid_planes_[splitViewPanelIndex(panel)];
    }

    void RenderingManager::setGridPlaneForPanel(const SplitViewPanelId panel, const int plane) {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        const int clamped_plane = clampGridPlane(plane);
        const bool independent_split_active = split_view_service_.isIndependentDualActive(settings_);
        const auto grid_panel = isSplitWipeActive() ? SplitViewPanelId::Left : panel;
        if (independent_split_active) {
            panel_grid_planes_[splitViewPanelIndex(grid_panel)] = clamped_plane;
        } else {
            syncGridPlanesLocked(clamped_plane);
        }
        if (!independent_split_active || focusedGridPanelLocked() == grid_panel) {
            settings_.grid_plane = clamped_plane;
        }
        markDirty(DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);
    }

    void RenderingManager::clearLatestCameraMetrics() {
        {
            std::lock_guard<std::mutex> lock(camera_metrics_mutex_);
            latest_camera_metrics_.reset();
        }
        app_store().camera_metrics.set(std::optional<AppStore::CameraMetrics>{});
    }

    void RenderingManager::invalidateCameraMetricsRequests(const bool clear_latest) {
        {
            std::lock_guard<std::mutex> lock(camera_metrics_mutex_);
            ++camera_metrics_request_generation_;
            pending_camera_metrics_request_.reset();
            last_camera_metrics_refresh_time_ = {};
            if (clear_latest) {
                latest_camera_metrics_.reset();
            }
        }
        if (clear_latest)
            app_store().camera_metrics.set(std::optional<AppStore::CameraMetrics>{});
    }

    void RenderingManager::queueCameraMetricsRefreshIfStale(SceneManager* const scene_manager) {
        if (!scene_manager) {
            return;
        }

        auto* const trainer_mgr = scene_manager->getTrainerManager();
        if (!trainer_mgr) {
            return;
        }
        const auto* const trainer = trainer_mgr->getTrainer();
        const bool training_session_initialized = trainer && trainer->isInitialized();

        const auto settings = getSettings();
        if (!splitViewUsesGTComparison(settings.split_view_mode) ||
            settings.camera_metrics_mode == RenderSettings::CameraMetricsMode::Off) {
            return;
        }

        const int current_camera_id = camera_interaction_service_.currentCameraId();
        if (current_camera_id < 0) {
            return;
        }

        const int current_iteration = trainer_mgr->getCurrentIteration();
        if (!training_session_initialized) {
            const std::optional<AppStore::CameraMetrics> unavailable =
                AppStore::CameraMetrics::unavailable(current_camera_id, current_iteration, false);
            if (app_store().camera_metrics.get() != unavailable) {
                invalidateCameraMetricsRequests(true);
                app_store().camera_metrics.set(unavailable);
                markDirty(DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);
            }
            return;
        }

        const bool include_ssim =
            settings.camera_metrics_mode == RenderSettings::CameraMetricsMode::PSNRSSIM;
        const auto now = std::chrono::steady_clock::now();

        bool should_queue = false;
        CameraMetricsJobRequest request{
            .trainer_manager = trainer_mgr,
            .camera_id = current_camera_id,
            .iteration = current_iteration,
            .settings = settings};

        auto request_matches = [](const CameraMetricsJobRequest& lhs,
                                  const CameraMetricsJobRequest& rhs) {
            return lhs.trainer_manager == rhs.trainer_manager &&
                   lhs.camera_id == rhs.camera_id &&
                   lhs.iteration == rhs.iteration &&
                   lhs.settings.camera_metrics_mode == rhs.settings.camera_metrics_mode &&
                   lhs.settings.apply_appearance_correction == rhs.settings.apply_appearance_correction &&
                   lhs.settings.ppisp_mode == rhs.settings.ppisp_mode &&
                   ppispOverridesEqual(lhs.settings.ppisp_overrides, rhs.settings.ppisp_overrides);
        };

        std::optional<AppStore::CameraMetrics> cached_app_metrics;
        {
            std::lock_guard<std::mutex> lock(camera_metrics_mutex_);
            const auto cached = std::find_if(
                camera_metrics_cache_.begin(), camera_metrics_cache_.end(),
                [&request_matches, &request](const auto& entry) {
                    return request_matches(entry.request, request);
                });
            if (cached != camera_metrics_cache_.end()) {
                const auto& cached_metrics = cached->metrics;
                const bool metrics_changed =
                    !latest_camera_metrics_ ||
                    latest_camera_metrics_->camera_id != cached_metrics.camera_id ||
                    latest_camera_metrics_->iteration != cached_metrics.iteration ||
                    latest_camera_metrics_->psnr != cached_metrics.psnr ||
                    latest_camera_metrics_->ssim != cached_metrics.ssim ||
                    latest_camera_metrics_->used_mask != cached_metrics.used_mask;
                latest_camera_metrics_ = cached->metrics;
                if (metrics_changed) {
                    cached_app_metrics = toAppCameraMetrics(cached_metrics);
                }
                last_camera_metrics_refresh_time_ = now;
                cached->request = request;
            } else {

                const bool missing_metrics = !latest_camera_metrics_.has_value();
                const bool wrong_camera = latest_camera_metrics_ &&
                                          latest_camera_metrics_->camera_id != current_camera_id;
                const bool stale_iteration = latest_camera_metrics_ &&
                                             latest_camera_metrics_->camera_id == current_camera_id &&
                                             latest_camera_metrics_->iteration != current_iteration;
                const bool missing_ssim = include_ssim && latest_camera_metrics_ &&
                                          latest_camera_metrics_->camera_id == current_camera_id &&
                                          !latest_camera_metrics_->ssim.has_value();
                const bool immediate_refresh = missing_metrics || wrong_camera || missing_ssim;
                const auto refresh_interval = trainer_mgr->isRunning()
                                                  ? CAMERA_METRICS_TRAINING_REFRESH_INTERVAL
                                                  : CAMERA_METRICS_REFRESH_INTERVAL;
                const bool refresh_interval_elapsed =
                    last_camera_metrics_refresh_time_.time_since_epoch().count() == 0 ||
                    (now - last_camera_metrics_refresh_time_) >= refresh_interval;
                const bool same_as_pending =
                    pending_camera_metrics_request_ &&
                    request_matches(*pending_camera_metrics_request_, request);
                const bool same_as_active =
                    active_camera_metrics_request_ &&
                    request_matches(*active_camera_metrics_request_, request);

                if ((immediate_refresh || (stale_iteration && refresh_interval_elapsed)) &&
                    !same_as_pending &&
                    !same_as_active) {
                    request.generation = ++camera_metrics_request_generation_;
                    pending_camera_metrics_request_ = request;
                    last_camera_metrics_refresh_time_ = now;
                    should_queue = true;
                }
            }
        }

        if (cached_app_metrics) {
            app_store().camera_metrics.set(std::move(cached_app_metrics));
            markDirty(DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);
            return;
        }
        if (!should_queue) {
            return;
        }

        camera_metrics_cv_.notify_one();
    }

    void RenderingManager::cameraMetricsWorkerLoop(const std::stop_token stop_token) {
        while (true) {
            CameraMetricsJobRequest request;
            {
                std::unique_lock<std::mutex> lock(camera_metrics_mutex_);
                camera_metrics_cv_.wait(lock, stop_token, [this] {
                    return pending_camera_metrics_request_.has_value();
                });
                if (stop_token.stop_requested()) {
                    return;
                }

                request = *pending_camera_metrics_request_;
                active_camera_metrics_request_ = request;
                pending_camera_metrics_request_.reset();
            }

            auto metrics = computeCameraMetricsForCurrentView(
                *request.trainer_manager,
                request.camera_id,
                request.iteration,
                request.settings);

            bool applied = false;
            std::optional<AppStore::CameraMetrics> app_metrics;
            {
                std::lock_guard<std::mutex> lock(camera_metrics_mutex_);
                if (active_camera_metrics_request_ &&
                    active_camera_metrics_request_->generation == request.generation) {
                    active_camera_metrics_request_.reset();
                }

                if (request.generation == camera_metrics_request_generation_) {
                    if (metrics) {
                        latest_camera_metrics_ = *metrics;
                        const auto same_cached_request = [&](const auto& entry) {
                            return entry.request.trainer_manager == request.trainer_manager &&
                                   entry.request.camera_id == request.camera_id &&
                                   entry.request.iteration == request.iteration &&
                                   entry.request.settings.camera_metrics_mode == request.settings.camera_metrics_mode &&
                                   entry.request.settings.apply_appearance_correction == request.settings.apply_appearance_correction &&
                                   entry.request.settings.ppisp_mode == request.settings.ppisp_mode &&
                                   ppispOverridesEqual(entry.request.settings.ppisp_overrides,
                                                       request.settings.ppisp_overrides);
                        };
                        auto cached = std::find_if(
                            camera_metrics_cache_.begin(), camera_metrics_cache_.end(),
                            same_cached_request);
                        if (cached == camera_metrics_cache_.end()) {
                            camera_metrics_cache_.push_back(
                                {.request = request, .metrics = *metrics});
                        } else {
                            cached->metrics = *metrics;
                            cached->request = request;
                        }
                        while (camera_metrics_cache_.size() > 4) {
                            camera_metrics_cache_.pop_front();
                        }
                        app_metrics = toAppCameraMetrics(*metrics);
                    } else {
                        latest_camera_metrics_.reset();
                        app_metrics = AppStore::CameraMetrics::unavailable(
                            request.camera_id,
                            request.iteration,
                            request.trainer_manager->hasInitializedTrainer());
                    }
                    last_camera_metrics_refresh_time_ = std::chrono::steady_clock::now();
                    applied = true;
                }
            }

            if (applied) {
                app_store().camera_metrics.set(std::move(app_metrics));
                markDirty(DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);
            }
        }
    }

    std::optional<float> RenderingManager::getSplitDividerScreenX(const glm::vec2& viewport_pos,
                                                                  const glm::vec2& viewport_size) const {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        if (!split_view_service_.isActive(settings_) ||
            (splitViewUsesGTComparison(settings_.split_view_mode) &&
             gtComparisonShowsLoss(settings_.gt_comparison_mode))) {
            return std::nullopt;
        }

        const auto content_bounds = getContentBounds(glm::ivec2(
            std::max(static_cast<int>(viewport_size.x), 0),
            std::max(static_cast<int>(viewport_size.y), 0)));
        const int content_width = std::max(static_cast<int>(std::lround(content_bounds.width)), 0);
        if (content_width <= 0) {
            return std::nullopt;
        }

        return viewport_pos.x + content_bounds.x +
               static_cast<float>(splitViewDividerPixel(content_width, settings_.split_position));
    }

    Viewport& RenderingManager::resolvePanelViewport(Viewport& primary_viewport, const SplitViewPanelId panel) {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        if (split_view_service_.isIndependentDualActive(settings_) && !isSplitWipeActive() &&
            panel == SplitViewPanelId::Right) {
            return split_view_service_.secondaryViewport();
        }
        return primary_viewport;
    }

    const Viewport& RenderingManager::resolvePanelViewport(
        const Viewport& primary_viewport,
        const SplitViewPanelId panel) const {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        if (split_view_service_.isIndependentDualActive(settings_) && !isSplitWipeActive() &&
            panel == SplitViewPanelId::Right) {
            return split_view_service_.secondaryViewport();
        }
        return primary_viewport;
    }

    void RenderingManager::applySplitModeChange(const SplitViewService::ModeChangeResult& result) {
        if (!result.mode_changed && !result.render_settings_changed && !result.restore_equirectangular) {
            return;
        }

        if (result.clear_viewport_output) {
            viewport_artifact_service_.clearViewportOutput();
        }
        const bool exited_gt = splitViewUsesGTComparison(result.previous_mode) &&
                               !splitViewUsesGTComparison(result.current_mode);
        if (exited_gt) {
            invalidateGTComparisonImageCache();
        }

        if (result.restore_equirectangular) {
            auto event = lfs::core::events::ui::RenderSettingsChanged{};
            event.equirectangular = *result.restore_equirectangular;
            event.emit();
        }
        if (result.render_settings_changed) {
            const DirtyMask dirty = (exited_gt || result.restore_equirectangular.has_value())
                                        ? (DirtyFlag::SPLATS | DirtyFlag::CAMERA |
                                           DirtyFlag::BACKGROUND | DirtyFlag::OVERLAY)
                                        : DirtyFlag::OVERLAY;
            markDirty(dirty, lfs::vis::FrameReason::SettingsChange);
        }
        auto& render_settings_generation = app_store().render_settings_generation;
        render_settings_generation.set(render_settings_generation.get() + 1);
    }

    Viewport& RenderingManager::resolveFocusedViewport(Viewport& primary_viewport) {
        return resolvePanelViewport(primary_viewport, split_view_service_.focusedPanel());
    }

    const Viewport& RenderingManager::resolveFocusedViewport(const Viewport& primary_viewport) const {
        return resolvePanelViewport(primary_viewport, split_view_service_.focusedPanel());
    }

    void RenderingManager::setCursorPreviewState(const bool active, const float x, const float y, const float radius,
                                                 const bool add_mode, lfs::core::Tensor* selection_tensor,
                                                 const bool saturation_mode, const float saturation_amount,
                                                 const std::optional<SplitViewPanelId> panel,
                                                 const int focused_gaussian_id, const bool highlight_splats) {
        viewport_overlay_service_.setCursorPreview(active, x, y, radius, add_mode, selection_tensor,
                                                   saturation_mode, saturation_amount, panel, focused_gaussian_id,
                                                   highlight_splats);
        if (highlight_splats)
            markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
    }

    void RenderingManager::clearCursorPreviewState() {
        viewport_overlay_service_.clearCursorPreview();
        markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
    }

    void RenderingManager::setRectPreview(float x0, float y0, float x1, float y1, bool add_mode,
                                          const std::optional<SplitViewPanelId> panel,
                                          const bool track_cursor) {
        viewport_overlay_service_.setRect(x0, y0, x1, y1, add_mode, panel, track_cursor);
    }

    void RenderingManager::clearRectPreview() {
        viewport_overlay_service_.clearRect();
    }

    void RenderingManager::setPolygonPreview(const std::vector<std::pair<float, float>>& points, bool closed,
                                             bool add_mode, const std::optional<SplitViewPanelId> panel) {
        viewport_overlay_service_.setPolygon(points, closed, add_mode, panel);
    }

    void RenderingManager::setPolygonPreviewWorldSpace(const std::vector<glm::vec3>& world_points,
                                                       const bool closed, const bool add_mode,
                                                       const std::optional<SplitViewPanelId> panel) {
        viewport_overlay_service_.setPolygonWorldSpace(world_points, closed, add_mode, panel);
    }

    void RenderingManager::clearPolygonPreview() {
        viewport_overlay_service_.clearPolygon();
    }

    void RenderingManager::setLassoPreview(const std::vector<std::pair<float, float>>& points, bool add_mode,
                                           const std::optional<SplitViewPanelId> panel,
                                           const bool track_cursor) {
        viewport_overlay_service_.setLasso(points, add_mode, panel, track_cursor);
    }

    void RenderingManager::clearLassoPreview() {
        viewport_overlay_service_.clearLasso();
    }

    void RenderingManager::clearSelectionPreviews() {
        viewport_overlay_service_.clearSelectionPreviews();
        markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
    }

} // namespace lfs::vis
