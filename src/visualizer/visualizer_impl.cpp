/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "rendering/scene_renderer_factory.hpp"
#if LFS_BUILD_TRAINER
#include "training/trainer.hpp"
#endif
#if LFS_HAS_CUDA
#include "core/cuda_error.hpp"
#endif

#include "core/animatable_property.hpp"
#include "core/crash_handler.hpp"
#include "core/data_loading_service.hpp"
#include "core/error.hpp"
#include "core/error_bus.hpp"
#include "core/error_reporter.hpp"
#include "core/event_bridge/event_bridge.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/executable_path.hpp"
#include "core/gpu_device_runtime.hpp"
#include "core/guarded_task.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/memory_pressure.hpp"
#include "core/path_utils.hpp"
#include "core/resource_messages.hpp"
#include "core/services.hpp"
#include "core/skybox_shell.hpp"
#include "core/tensor_backend.hpp"
#include "gui/error_event_bridge.hpp"
#include "gui/native_panels.hpp"
#include "gui/panel_registry.hpp"
#include "gui/panels/python_console_panel.hpp"
#include "gui/panels/tools_panel.hpp"
#include "gui/panels/windows_console_utils.hpp"
#include "gui/string_keys.hpp"
#include "gui/utils/native_file_dialog.hpp"
#include "io/dataset_scene_import.hpp"
#include "io/project_chapters.hpp"
#include "ipc/render_settings_convert.hpp"
#include "ipc/view_context.hpp"
#include "operation/undo_entry.hpp"
#include "operation/undo_history.hpp"
#include "operator/operator_registry.hpp"
#include "operator/ops/align_ops.hpp"
#include "operator/ops/crop_polygon_ops.hpp"
#include "operator/ops/depth_window_ops.hpp"
#include "operator/ops/edit_ops.hpp"
#include "operator/ops/model_alignment_ops.hpp"
#include "operator/ops/scale_distance_ops.hpp"
#include "operator/ops/scene_ops.hpp"
#include "operator/ops/selection_ops.hpp"
#include "operator/ops/transform_ops.hpp"
#include "preferences.hpp"
#include "project/project_switch_error.hpp"
#include "python/python_runtime.hpp"
#include "python/runner.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/model_renderability.hpp"
#include "rendering/scene_renderer.hpp"
#include "rendering/scene_upscaler_registry.hpp"
#include "rendering/viewport_reference_renderer.hpp"
#include "scene/scene_manager.hpp"
#include "shaders/shader_service.hpp"
#include "tools/align_tool.hpp"
#include "tools/builtin_tools.hpp"
#include "tools/scale_distance_tool.hpp"
#include "tools/selection_tool.hpp"
#include "tools/unified_tool_registry.hpp"
#include "visualizer/app_store.hpp"
#include "visualizer/nodes/modifier_manager.hpp"
#include "visualizer_impl.hpp"
#include "vr/openxr_service.hpp"
#include "window/graphics_context.hpp"
#include <SDL3/SDL_events.h>
#include <SDL3/SDL_messagebox.h>
#include <SDL3/SDL_video.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <tbb/parallel_for.h>
#include <unordered_map>
#include <utility>
#ifdef _WIN32
#include <windows.h>
#endif

namespace lfs::vis {

    using namespace lfs::core::events;

    namespace ErrModalKeys = lichtfeld::Strings::ErrorModal;

    namespace {

        // Generic ErrorBus publisher. Default operation is the frame-loop tag
        // so existing renderer callers stay on kRenderFrame.
        lfs::ErrorNotification makeFrameNotification(const lfs::ErrorCode code,
                                                     const lfs::ErrorDomain domain,
                                                     const lfs::Severity severity,
                                                     const lfs::ErrorSurface surface,
                                                     std::string user_message, std::string detail,
                                                     std::vector<lfs::ErrorAction> actions,
                                                     const lfs::core::SourceSite site,
                                                     const char* operation = gui::error_op::kRenderFrame) {
            lfs::Error base = lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = domain,
                .severity = severity,
                .retryability = lfs::Retryability::NotRetryable,
                .operation_id = lfs::OperationId{},
                .user_message = std::move(user_message),
                .detail = std::move(detail),
                .detection = site,
                .fields = lfs::SmallFields{},
                .native = std::nullopt,
            });
            return lfs::ErrorNotification{
                .error = std::move(base).with_context(operation, site),
                .surface = surface,
                .actions = std::move(actions),
                .operation_id = lfs::OperationId::generate(),
            };
        }

        lfs::ErrorNotification vrNotice(const lfs::ErrorCode code, std::string message,
                                        const lfs::core::SourceSite site) {
            return makeFrameNotification(code, lfs::ErrorDomain::App, lfs::Severity::Warning,
                                         lfs::ErrorSurface::Toast, std::move(message), {}, {}, site, "vr");
        }

        template <typename T>
        [[nodiscard]] lfs::Result<T> visualizerFailure(
            const lfs::ErrorCode code,
            std::string user_message,
            std::string detail,
            const std::string_view field) {
            auto error = lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::App,
                .severity = lfs::Severity::Error,
                .retryability =
                    lfs::Retryability::NotRetryable,
                .operation_id = {},
                .user_message =
                    std::move(user_message),
                .detail = std::move(detail),
                .detection =
                    LFS_SOURCE_SITE_CURRENT(),
                .fields =
                    lfs::SmallFields{}.add(
                        "field", field),
                .native = std::nullopt,
            });
            if constexpr (std::same_as<T, void>) {
                return lfs::Status::failure(
                    std::move(error));
            } else {
                return error;
            }
        }

        using project::isDirtyProjectSwitchError;
        using project::isTrainingProjectSwitchError;

        void wakeEventLoopViaServices() {
            if (auto* const window_manager = services().windowOrNull()) {
                window_manager->wakeEventLoop();
            }
        }

        // The renderer reports the loss of its own device; compute runs on another one.
        [[nodiscard]] bool computeDeviceLost() {
#if LFS_HAS_CUDA
            return core::cuda_device_lost();
#else
            return false;
#endif
        }

        [[nodiscard]] std::string offscreenErrorText(const lfs::Error& error) {
            return std::string(error.detail().empty() ? error.user_message() : error.detail());
        }

        constexpr double kResizeSettleMinWaitSeconds = 0.001;
        // Step of the wait loops that poll a parked arena retry. Never a wake of the full frame loop.
        constexpr double kArenaRetryWaitStepSeconds = 0.001;
        constexpr std::string_view kArenaReadyWake = "arena_ready";
        // The runtime reports session changes only through polled events.
        constexpr double kVrSessionPollSeconds = 0.01;

        constexpr double kTooltipRevealMinWaitSeconds = 0.001;
        constexpr double kScheduledRedrawMinWaitSeconds = 0.001;
        constexpr double kGuiScheduledUpdateMinWaitSeconds = 0.001;
        // Backstop cap for GUI-only continuous demand (python_redraw / gui_animation only).
        // MAILBOX presents never block, so free-running would pin the GPU at full GUI cost.
#if defined(__linux__)
        constexpr auto kWindowResizePaintDemandWindow = std::chrono::milliseconds(160);
#endif

        std::optional<glm::mat3> buildValidatedViewRotation(const glm::vec3& eye,
                                                            const glm::vec3& target,
                                                            const glm::vec3& requested_up) {
            return lfs::rendering::tryMakeVisualizerLookAtRotation(eye, target, requested_up);
        }

        [[nodiscard]] bool shouldPreserveResetTransform(const core::SceneNode& node) {
            return node.type == core::NodeType::DATASET ||
                   node.type == core::NodeType::POINTCLOUD ||
                   node.type == core::NodeType::SPLAT ||
                   node.type == core::NodeType::CROPBOX ||
                   node.type == core::NodeType::ELLIPSOID ||
                   node.type == core::NodeType::CROP_POLYGON;
        }

        [[nodiscard]] std::unordered_map<std::string, glm::mat4> collectResetTransforms(const core::Scene& scene) {
            std::unordered_map<std::string, glm::mat4> transforms;
            for (const auto* node : scene.getNodes()) {
                if (node && shouldPreserveResetTransform(*node)) {
                    transforms.emplace(node->name, node->transform());
                }
            }
            return transforms;
        }

        [[nodiscard]] std::string_view cameraTrainingMaskErrorName(
            const core::Scene::CameraTrainingMaskError error) {
            switch (error) {
            case core::Scene::CameraTrainingMaskError::InvalidCamera:
                return "invalid camera";
            case core::Scene::CameraTrainingMaskError::ExternalPreview:
                return "external preview";
            case core::Scene::CameraTrainingMaskError::DuplicateCamera:
                return "duplicate camera";
            }
            return "unknown reason";
        }

        void cancelRemainingWork(std::vector<Visualizer::WorkItem>& work,
                                 const size_t first,
                                 const std::string_view queue_name,
                                 const std::thread::id owner_thread) noexcept {
            for (size_t i = first; i < work.size(); ++i) {
                if (!work[i].cancel)
                    continue;
                lfs::core::run_guarded<void>(
                    lfs::core::TaskContext{
                        .name = std::format("{}.cancel", queue_name),
                        .domain = lfs::ErrorDomain::Core,
                        .operation_id = lfs::OperationId::generate(),
                        .site = LFS_SOURCE_SITE_CURRENT(),
                        .expected_thread = owner_thread,
                    },
                    [&work, i]() -> lfs::Result<void> {
                        work[i].cancel();
                        return {};
                    },
                    [](lfs::Result<void>&& result) {
                        if (!result) {
                            lfs::core::ErrorReporter::get().report(result.error(), lfs::core::ReportChannel::OwnerLog);
                        }
                    });
            }
        }

        // Posted work is an external callback boundary. A failing item may report
        // through its own promise, but must never unwind the GUI frame loop.
        void runPostedWork(std::vector<Visualizer::WorkItem>& work,
                           const std::string_view queue_name,
                           const std::thread::id owner_thread) noexcept {
            for (size_t i = 0; i < work.size(); ++i) {
                if (!work[i].run)
                    continue;
                bool item_failed = false;
                lfs::core::run_guarded<void>(
                    lfs::core::TaskContext{
                        .name = std::string(queue_name),
                        .domain = lfs::ErrorDomain::Core,
                        .operation_id = lfs::OperationId::generate(),
                        .site = LFS_SOURCE_SITE_CURRENT(),
                        .expected_thread = owner_thread,
                    },
                    [&work, i]() -> lfs::Result<void> {
                        work[i].run();
                        return {};
                    },
                    [&item_failed](lfs::Result<void>&& result) {
                        if (!result) {
                            item_failed = true;
                            lfs::core::ErrorReporter::get().report(result.error(), lfs::core::ReportChannel::OwnerLog);
                        }
                    });
                if (item_failed) {
                    cancelRemainingWork(work, i + 1, queue_name, owner_thread);
                    return;
                }
            }
        }

    } // namespace

    VisualizerImpl::VisualizerImpl(const ViewerOptions& options)
        : options_(options),
          startup_phase_(options.deferred_startup ? StartupPhase::WaitingForFirstPresent : StartupPhase::Ready),
          window_manager_(std::make_unique<WindowManager>(options.title, options.width, options.height,
                                                          options.monitor_x, options.monitor_y,
                                                          options.monitor_width, options.monitor_height)),
          vr_(std::make_unique<vr::OpenXrService>()) {
        viewer_thread_id_ = std::this_thread::get_id();

        LOG_DEBUG("Creating visualizer with window size {}x{}", options.width, options.height);

        // Create scene manager - it creates its own Scene internally
        scene_manager_ = std::make_unique<SceneManager>();

        // Create trainer manager
        trainer_manager_ = std::make_shared<TrainerManager>();
        trainer_manager_->setViewer(this);

        // Create support components
        gui_manager_ = std::make_unique<gui::GuiManager>(this);

        // Create rendering manager with initial antialiasing setting
        rendering_manager_ = std::make_unique<RenderingManager>(screen_service_);
        screen_service_.setViewSettingsChangedCallback([this](const ViewId view) {
            rendering_manager_->markViewDirty(view, DirtyFlag::ALL, FrameReason::SettingsChange);
        });
        callback_cleanup_.add([this] { screen_service_.setViewSettingsChangedCallback(nullptr); });
        rendering_manager_->setWakeCallback([this] {
            wakeMainLoop();
        });
        shader_service_ = std::make_unique<shaders::ShaderService>(
            scene_manager_->getScene(),
            shaders::slangHostLinker(lfs::core::getResourceBaseDir() / "shaders" / "vulkan_rasterizer" / "user" /
                                     "manifest.json"),
            [this] { wakeMainLoop(); });
        gui::panels::PythonConsoleState::getInstance().setShaderChanges(shader_service_->changes());
        rendering_manager_->setShaderService(shader_service_.get());
        gui_manager_->sequencer().setShaderService(shader_service_.get());

        // Keep user viewport defaults while applying startup options.
        auto initial_settings = rendering_manager_->getSettings();
        initial_settings.antialiasing = options.antialiasing;
        initial_settings.scene_upscaler = options.safe_mode
                                              ? "native"
                                              : loadSceneUpscalerPreference();
        initial_settings.scene_upscaler_preset = options.safe_mode
                                                     ? "native"
                                                     : loadSceneUpscalerPresetPreference(
                                                           initial_settings.scene_upscaler);
        if (const auto backend = sceneUpscalerBackendFromId(initial_settings.scene_upscaler)) {
            const auto preset = sceneUpscalerPreset(*backend, initial_settings.scene_upscaler_preset)
                                    .value_or(defaultSceneUpscalerPreset(*backend));
            initial_settings.scene_upscaler_preset = std::string(preset.id);
            initial_settings.scene_upscaler_scale = preset.input_scale;
        }
        initial_settings.gut = options.gut;
        initial_settings.raster_backend = options.gut
                                              ? lfs::rendering::GaussianRasterBackend::ThreeDgut
                                              : lfs::rendering::GaussianRasterBackend::ThreeDgs;
        rendering_manager_->updateSettings(initial_settings);

        // Create data loading service
        data_loader_ = std::make_unique<DataLoadingService>(scene_manager_.get());
        data_loader_->setViewer(this);

        // Create parameter manager (lazy-loads JSON files on first use)
        parameter_manager_ = std::make_unique<ParameterManager>();

        project_lifecycle_ =
            std::make_unique<project::ProjectLifecycle>(
                *this,
                options_.project_lifecycle_settings_path);
        scene_manager_->setCameraMaskSnapshotCallback([this](const auto& uuid) {
            return project_lifecycle_->retainCameraMaskAsset(uuid);
        });
        scene_manager_->setImportLicenseCallback([this](const auto& bytes) {
            if (auto adopted = project_lifecycle_->adoptImportLicense(bytes); !adopted)
                LOG_WARN("Cannot set project license during splat import: {}",
                         lfs::format_for_developer(adopted.error()));
        });

        // Create main loop
        main_loop_ = std::make_unique<MainLoop>();

        // Register services in the service locator
        services().set(scene_manager_.get());
        services().set(trainer_manager_.get());
        services().set(rendering_manager_.get());
        services().set(window_manager_.get());
        services().set(gui_manager_.get());
        services().set(parameter_manager_.get());
        services().set(&editor_context_);
        parameter_manager_->setAutoScheduleReconcileCallback(
            [manager = std::weak_ptr<TrainerManager>(trainer_manager_)] {
                if (const auto locked = manager.lock())
                    locked->requestAutoScheduleReconciliation(true);
            });

        registerBuiltinTools();

        // Initialize operator system
        op::operators().setSceneManager(scene_manager_.get());
        op::registerTransformOperators();
        op::registerAlignOperators();
        op::registerScaleDistanceOperators();
        op::registerSelectionOperators();
        op::registerDepthWindowOperators();
        op::registerCropPolygonOperators();
        op::registerEditOperators();
        op::registerSceneOperators();

        setupPythonBridge();
        setupEventHandlers();
        setupComponentConnections();
    }

    VisualizerImpl::~VisualizerImpl() {
        // Join uploads before Python owners or the graphics device can be torn down.
        if (auto updates = std::atomic_exchange(&point_cloud_updates_, std::shared_ptr<PointCloudUpdateManager>{}))
            updates->shutdown();
        if (vksplat_spirv_preload_future_.valid())
            vksplat_spirv_preload_future_.wait();
        if (data_loader_)
            data_loader_->discardStartupCheckpoint();
        // ProjectLifecycle owns worker threads and calls back into the viewer
        // while shutting down. Destroy it before invalidating the service
        // locator or releasing any of the components it observes.
        project_lifecycle_.reset();
        // Viewport scene descriptor sets sample externally-owned image views
        // (point-cloud / VkSplat / interop). Release those sets before the
        // views are destroyed below.
        if (gui_manager_) {
            gui_manager_->shutdownViewportCompositors();
        }
        offscreen_renderer_.reset();
        if (rendering_manager_) {
            rendering_manager_->releaseSceneModelResources();
            rendering_manager_->setShaderService(nullptr);
        }

        // Clear event handlers before destroying components to prevent use-after-free
        lfs::event::EventBridge::instance().clear_all();
        services().clear();

        // Clear operator system
        op::unregisterEditOperators();
        op::unregisterSceneOperators();
        op::unregisterDepthWindowOperators();
        op::unregisterCropPolygonOperators();
        op::unregisterSelectionOperators();
        op::unregisterScaleDistanceOperators();
        op::unregisterAlignOperators();
        op::unregisterTransformOperators();
        op::operators().clear();

        callback_cleanup_.clear();
        stopForceExitCompletionWatcher();
        UnifiedToolRegistry::instance().clearActiveTool();
        UnifiedToolRegistry::instance().clearActiveSubmode();
        editor_context_.setActiveTool(ToolType::None);
        editor_context_.clearActiveOperator();
        trainer_manager_.reset();
        training_memory_detail::shutdownHeapTrimWorker();
        tool_context_.reset();
        if (gui_manager_) {
            gui_manager_->shutdown();
            // GuiManager owns AsyncTaskManager, which retains a reference to
            // job_registry_. Destroy the GUI while that registry and the
            // window/rendering resources it depends on are still alive.
            gui_manager_.reset();
        }
        // Tear down viewport interop after the viewport pass is reset above, while
        // the window/Vulkan context is still alive. Belt-and-braces again in
        // ~RenderingManager once already shut down.
        if (rendering_manager_) {
            GraphicsContext* context = window_manager_ ? window_manager_->getGraphicsContext() : nullptr;
            rendering_manager_->shutdownViewportInterop(context);
        }
        LOG_DEBUG("Visualizer destroyed");
    }

    void VisualizerImpl::initializeTools() {
        if (tools_initialized_) {
            LOG_TRACE("Tools already initialized, skipping");
            return;
        }

        tool_context_ = std::make_unique<ToolContext>(
            rendering_manager_.get(),
            scene_manager_.get(),
            this,
            window_manager_->getWindow(),
            gui_manager_.get());

        // Connect tool context to input controller
        if (input_controller_) {
            input_controller_->setToolContext(tool_context_.get());
        }

        align_tool_ = std::make_shared<tools::AlignTool>();
        if (!align_tool_->initialize(*tool_context_)) {
            LOG_ERROR("Failed to initialize align tool");
            align_tool_.reset();
        } else if (input_controller_) {
            input_controller_->setAlignTool(align_tool_);
        }

        scale_distance_tool_ = std::make_shared<tools::ScaleDistanceTool>();
        if (!scale_distance_tool_->initialize(*tool_context_)) {
            LOG_ERROR("Failed to initialize scale distance tool");
            scale_distance_tool_.reset();
        } else if (input_controller_) {
            input_controller_->setScaleDistanceTool(scale_distance_tool_);
        }

        selection_tool_ = std::make_shared<tools::SelectionTool>();
        if (!selection_tool_->initialize(*tool_context_)) {
            LOG_ERROR("Failed to initialize selection tool");
            selection_tool_.reset();
        } else if (input_controller_) {
            input_controller_->setSelectionTool(selection_tool_);
        }

        tools_initialized_ = true;
    }

    void VisualizerImpl::setupPythonBridge() {
        python::set_visualizer(this);
        callback_cleanup_.add([] { python::set_visualizer(nullptr); });
        python::set_trainer_manager(trainer_manager_.get());
        callback_cleanup_.add([] { python::set_trainer_manager(nullptr); });
        python::set_parameter_manager(parameter_manager_.get());
        callback_cleanup_.add([] { python::set_parameter_manager(nullptr); });
        python::set_rendering_manager(rendering_manager_.get());
        callback_cleanup_.add([] { python::set_rendering_manager(nullptr); });
        python::set_editor_context(&editor_context_);
        callback_cleanup_.add([] { python::set_editor_context(nullptr); });
        python::set_operator_callbacks(&editor_context_);
        callback_cleanup_.add([] { python::set_operator_callbacks(nullptr); });
        python::set_gui_manager(gui_manager_.get());
        callback_cleanup_.add([] { python::set_gui_manager(nullptr); });
        python::set_main_loop_wake_callback(&wakeEventLoopViaServices);
        callback_cleanup_.add([] { python::set_main_loop_wake_callback(nullptr); });
        core::reactive::Store::set_wake_callback(&wakeEventLoopViaServices);
        callback_cleanup_.add([] { core::reactive::Store::set_wake_callback(nullptr); });
        python::set_scene_generation_callback([](const uint64_t generation) {
            app_store().scene_generation.set(generation);
        });
        callback_cleanup_.add([] { python::set_scene_generation_callback(nullptr); });
        app_store().scene_generation.set(python::get_scene_generation());
        // RuntimeState writes publish view inputs just like native edits. Drain
        // these subscriptions before planning the frame, including Python writes.
        const auto bind_view_input = [this](auto& signal, const DirtyMask flags, const FrameReason reason) {
            auto token = std::make_shared<core::reactive::SubscriptionToken>(
                signal.subscribe([this, flags, reason](const auto&) {
                    rendering_manager_->markDirty(flags, reason, "runtime_state");
                }));
            callback_cleanup_.add([token] { token->reset(); });
        };
        // Scene publishes geometry invalidation directly. Its UI generation also
        // changes for matrices, which must retain the resident splat inputs.
        bind_view_input(app_store().scene_generation, DirtyFlag::MESH | DirtyFlag::OVERLAY, FrameReason::SceneChange);
        bind_view_input(app_store().selection_generation, DirtyFlag::SELECTION | DirtyFlag::OVERLAY, FrameReason::Selection);
        bind_view_input(app_store().render_settings_generation, DirtyFlag::ALL, FrameReason::SettingsChange);
        auto active_tool_poll_cache_token = std::make_shared<core::reactive::SubscriptionToken>(
            app_store().active_tool.subscribe([](const std::string&) {
                gui::PanelRegistry::instance().invalidate_poll_cache();
            }));
        callback_cleanup_.add([active_tool_poll_cache_token] {
            active_tool_poll_cache_token->reset();
        });
        python::set_mesh2splat_callbacks(
            [](std::shared_ptr<core::MeshData> mesh, std::string name, core::Mesh2SplatOptions opts) {
                auto* gm = python::get_gui_manager();
                if (!gm)
                    return;
                gm->asyncTasks().startMesh2Splat(std::move(mesh), name, opts);
            },
            []() -> bool {
                auto* gm = python::get_gui_manager();
                return gm && gm->asyncTasks().isMesh2SplatActive();
            },
            []() -> float {
                auto* gm = python::get_gui_manager();
                return gm ? gm->asyncTasks().getMesh2SplatProgress() : 0.0f;
            },
            []() -> std::string {
                auto* gm = python::get_gui_manager();
                return gm ? gm->asyncTasks().getMesh2SplatStage() : std::string{};
            },
            []() -> std::string {
                auto* gm = python::get_gui_manager();
                return gm ? gm->asyncTasks().getMesh2SplatError() : std::string{};
            });
        callback_cleanup_.add([] { python::set_mesh2splat_callbacks(nullptr, nullptr, nullptr, nullptr, nullptr); });
        python::set_splat_simplify_callbacks(
            [](std::string name, core::SplatSimplifyOptions opts) {
                auto* gm = python::get_gui_manager();
                if (!gm)
                    return;
                gm->asyncTasks().startSplatSimplify(name, opts);
            },
            []() {
                auto* gm = python::get_gui_manager();
                if (gm)
                    gm->asyncTasks().cancelSplatSimplify();
            },
            []() -> bool {
                auto* gm = python::get_gui_manager();
                return gm && gm->asyncTasks().isSplatSimplifyActive();
            },
            []() -> float {
                auto* gm = python::get_gui_manager();
                return gm ? gm->asyncTasks().getSplatSimplifyProgress() : 0.0f;
            },
            []() -> std::string {
                auto* gm = python::get_gui_manager();
                return gm ? gm->asyncTasks().getSplatSimplifyStage() : std::string{};
            },
            []() -> std::string {
                auto* gm = python::get_gui_manager();
                return gm ? gm->asyncTasks().getSplatSimplifyError() : std::string{};
            });
        callback_cleanup_.add([] { python::set_splat_simplify_callbacks(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr); });
        python::set_selected_camera_callback([]() -> int {
            const auto* gm = python::get_gui_manager();
            return gm ? gm->getHighlightedCameraUid() : -1;
        });
        callback_cleanup_.add([] { python::set_selected_camera_callback(nullptr); });
        python::set_invert_masks_callback([]() -> bool {
            auto* pm = python::get_parameter_manager();
            return pm && pm->getActiveParams().invert_masks;
        });
        callback_cleanup_.add([] { python::set_invert_masks_callback(nullptr); });
        python::set_sequencer_callbacks(
            []() {
                const auto* gm = python::get_gui_manager();
                return gm ? gm->isSequencerVisible() : false;
            },
            [](bool visible) {
                if (auto* gm = python::get_gui_manager()) {
                    gm->setSequencerVisible(visible);
                    if (visible)
                        gm->openPanelArea(std::string(gui::native_panels::SEQUENCER_PANEL_ID));
                }
            });
        callback_cleanup_.add([] { python::set_sequencer_callbacks(nullptr, nullptr); });
        python::set_show_sequencer_export_callback([]() {
            auto* gm = python::get_gui_manager();
            if (!gm || !gm->sequencerUI().openExportSettings())
                return false;
            gm->setSequencerVisible(true);
            gm->openPanelArea(std::string(gui::native_panels::SEQUENCER_PANEL_ID));
            return true;
        });
        callback_cleanup_.add([] { python::set_show_sequencer_export_callback(nullptr); });

        python::set_overlay_callbacks(
            []() {
                const auto* gm = python::get_gui_manager();
                return gm ? gm->isDragHovering() : false;
            },
            []() {
                const auto* gm = python::get_gui_manager();
                return gm ? gm->isStartupVisible() : false;
            },
            []() -> python::OverlayExportState {
                const auto* gm = python::get_gui_manager();
                if (!gm)
                    return {};
                python::OverlayExportState state;
                const auto& tasks = gm->asyncTasks();
                state.active = tasks.isExporting();
                state.progress = tasks.getExportProgress();
                state.stage = tasks.getExportStage();
                state.outcome = tasks.getExportOutcome();
                state.path = core::path_to_utf8(tasks.getExportPath());
                state.error = tasks.getExportError();
                state.warning = app_store().export_progress_state.get().warning;
                state.commit_uuid = tasks.getExportCommitUuid();
                const auto fmt = tasks.getExportFormat();
                state.format = fmt == core::ExportFormat::PLY                                                                                                                                              ? "PLY"
                               : (fmt == core::ExportFormat::GALLERY_SCENE || fmt == core::ExportFormat::GALLERY_SOG || fmt == core::ExportFormat::GALLERY_SSOG || fmt == core::ExportFormat::GALLERY_SPZ) ? ".licht"
                               : fmt == core::ExportFormat::SSOG                                                                                                                                           ? "SSOG"
                               : fmt == core::ExportFormat::SOG                                                                                                                                            ? "SOG"
                               : fmt == core::ExportFormat::SPZ                                                                                                                                            ? "SPZ"
                               : fmt == core::ExportFormat::GLB                                                                                                                                            ? "GLB"
                               : fmt == core::ExportFormat::HTML_VIEWER                                                                                                                                    ? "HTML"
                               : fmt == core::ExportFormat::USD                                                                                                                                            ? "USD"
                               : fmt == core::ExportFormat::NUREC_USDZ                                                                                                                                     ? "USDZ"
                               : fmt == core::ExportFormat::RAD                                                                                                                                            ? "RAD"
                               : fmt == core::ExportFormat::COLMAP                                                                                                                                         ? "COLMAP"
                                                                                                                                                                                                           : "file";
                return state;
            },
            []() {
                if (auto* gm = python::get_gui_manager())
                    gm->asyncTasks().cancelExport();
            },
            []() -> python::OverlayImportState {
                const auto* gm = python::get_gui_manager();
                if (!gm)
                    return {};
                python::OverlayImportState state;
                if (const auto project_open =
                        gm->getViewer()->jobs().active(JobType::ProjectOpen);
                    project_open) {
                    state.active = true;
                    state.progress = project_open->progress;
                    state.stage = project_open->stage;
                    state.dataset_type = "project";
                    if (const auto info =
                            gm->getViewer()->projectGetInfo();
                        info && info->path) {
                        state.path = lfs::core::path_to_utf8(
                            info->path->filename());
                    }
                    return state;
                }
                const auto& tasks = gm->asyncTasks();
                state.active = tasks.isImporting();
                state.show_completion = tasks.isImportCompletionShowing();
                state.progress = tasks.getImportProgress();
                state.stage = tasks.getImportStage();
                state.dataset_type = tasks.getImportDatasetType();
                state.path = tasks.getImportPath();
                state.success = tasks.getImportSuccess();
                state.error = tasks.getImportError();
                state.num_images = tasks.getImportNumImages();
                state.num_points = tasks.getImportNumPoints();
                state.seconds_since_completion = tasks.getImportSecondsSinceCompletion();
                return state;
            },
            []() {
                if (auto* gm = python::get_gui_manager())
                    gm->asyncTasks().dismissImport();
            },
            []() -> python::OverlayVideoExportState {
                const auto* gm = python::get_gui_manager();
                if (!gm)
                    return {};
                python::OverlayVideoExportState state;
                const auto& tasks = gm->asyncTasks();
                state.active = tasks.isExportingVideo();
                state.progress = tasks.getVideoExportProgress();
                state.current_frame = tasks.getVideoExportCurrentFrame();
                state.total_frames = tasks.getVideoExportTotalFrames();
                state.stage = tasks.getVideoExportStage();
                return state;
            },
            []() {
                if (auto* gm = python::get_gui_manager())
                    gm->asyncTasks().cancelVideoExport();
            });
        callback_cleanup_.add([] { python::set_overlay_callbacks(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr); });

        python::set_section_draw_callbacks({
            .draw_tools_section = []() {
                auto* gm = python::get_gui_manager();
                if (!gm)
                    return;
                auto* viewer = gm->getViewer();
                if (!viewer)
                    return;
                gui::UIContext ctx{
                    .viewer = viewer,
                    .window_states = nullptr,
                    .editor = python::get_editor_context(),
                    .sequencer_controller = nullptr,
                    .fonts = {}};
                gui::panels::DrawToolsPanel(ctx); },
            .draw_console_button = []() {
                auto* gm = python::get_gui_manager();
                if (!gm)
                    return;
                auto* viewer = gm->getViewer();
                if (!viewer)
                    return;
                gui::UIContext ctx{
                    .viewer = viewer,
                    .window_states = gm->getWindowStates(),
                    .editor = python::get_editor_context(),
                    .sequencer_controller = nullptr,
                    .fonts = {}};
                gui::panels::DrawSystemConsoleButton(ctx); },
            .toggle_system_console = []() {
                auto* gm = python::get_gui_manager();
                if (!gm)
                    return;
                auto* viewer = gm->getViewer();
                if (!viewer)
                    return;
                gui::UIContext ctx{
                    .viewer = viewer,
                    .window_states = gm->getWindowStates(),
                    .editor = python::get_editor_context(),
                    .sequencer_controller = nullptr,
                    .fonts = {}};
                gui::panels::ToggleSystemConsole(ctx); },
        });
        callback_cleanup_.add([] { python::set_section_draw_callbacks({}); });

        python::set_sequencer_timeline_callbacks(
            []() -> bool {
                auto* gm = python::get_gui_manager();
                return gm ? (gm->sequencer().timeline().realKeyframeCount() > 0 ||
                             gm->sequencer().timeline().hasAnimationClip() ||
                             gm->sequencer().timeline().revealClip().has_value())
                          : false;
            },
            [](const std::string& path) -> bool {
                auto* gm = python::get_gui_manager();
                return gm ? gm->sequencer().saveToJson(path) : false;
            },
            [](const std::string& path) -> bool {
                auto* gm = python::get_gui_manager();
                if (!gm)
                    return false;
                const bool loaded = gm->sequencer().loadFromJson(path);
                if (loaded) {
                    lfs::core::events::state::KeyframeListChanged{
                        .count = gm->sequencer().timeline().realKeyframeCount()}
                        .emit();
                }
                return loaded;
            },
            []() {
                if (auto* gm = python::get_gui_manager()) {
                    gm->sequencer().clearKeyframes();
                    lfs::core::events::state::KeyframeListChanged{.count = 0}.emit();
                }
            },
            [](float speed) {
                if (auto* gm = python::get_gui_manager()) {
                    gm->sequencer().setPlaybackSpeed(speed);
                    gm->getSequencerUIState().playback_speed = gm->sequencer().playbackSpeed();
                }
            });
        callback_cleanup_.add([] { python::set_sequencer_timeline_callbacks(nullptr, nullptr, nullptr, nullptr, nullptr); });

        python::set_camera_path_data_callbacks(
            []() -> std::string {
                auto* gm = python::get_gui_manager();
                if (!gm || gm->sequencer().timeline().realKeyframeCount() == 0)
                    return "null";
                const auto& controller = gm->sequencer();
                const auto saved = controller.saveToJson();
                const auto mode = controller.loopMode();
                return nlohmann::json{{"version", 1}, {"keyframes", saved.at("keyframes")}, {"duration", controller.timeline().clipDuration()}, {"loopMode", mode == LoopMode::LOOP ? "loop" : mode == LoopMode::PING_PONG ? "ping_pong"
                                                                                                                                                                                                                           : "once"},
                                      {"playbackSpeed", controller.playbackSpeed()}}
                    .dump();
            },
            [](const std::string& value) -> bool {
                auto* gm = python::get_gui_manager();
                if (!gm)
                    return false;
                try {
                    const auto saved = nlohmann::json::parse(value);
                    if (saved.at("version") != 1)
                        return false;
                    const std::string mode = saved.at("loopMode");
                    if (mode != "once" && mode != "loop" && mode != "ping_pong")
                        return false;
                    const float speed = saved.at("playbackSpeed");
                    if (!std::isfinite(speed) || speed < MIN_PLAYBACK_SPEED || speed > MAX_PLAYBACK_SPEED)
                        return false;
                    // This API replaces the camera path, not generic animation
                    // tracks belonging to node inputs or other scene targets.
                    auto timeline = gm->sequencer().saveToJson();
                    timeline["clip_duration"] = saved.at("duration");
                    timeline["keyframes"] = saved.at("keyframes");
                    if (!gm->sequencer().loadFromJson(timeline))
                        return false;
                    gm->sequencer().setLoopMode(mode == "loop" ? LoopMode::LOOP : mode == "ping_pong" ? LoopMode::PING_PONG
                                                                                                      : LoopMode::ONCE);
                    gm->sequencer().setPlaybackSpeed(speed);
                    gm->getSequencerUIState().playback_speed = speed;
                    lfs::core::events::state::KeyframeListChanged{.count = gm->sequencer().timeline().realKeyframeCount()}.emit();
                    return true;
                } catch (const std::exception& e) {
                    LOG_WARN("Cannot restore camera path: {}", e.what());
                    return false;
                }
            });
        callback_cleanup_.add([] { python::set_camera_path_data_callbacks(nullptr, nullptr); });

        sequencer_ui_state_ = std::make_unique<python::SequencerUIStateData>();
        python::set_sequencer_ui_state_callback([this]() -> python::SequencerUIStateData* {
            auto* gm = python::get_gui_manager();
            if (!gm)
                return nullptr;

            auto& state = gm->getSequencerUIState();
            auto& s = *sequencer_ui_state_;

            // Python writes land on this pointer; apply only fields it changed
            // since the last hand-out so a pure read cannot clobber GUI state.
            if (sequencer_ui_last_handed_out_) {
                const auto& last = *sequencer_ui_last_handed_out_;
                if (s.show_camera_path != last.show_camera_path)
                    state.show_camera_path = s.show_camera_path;
                if (s.snap_to_grid != last.snap_to_grid)
                    state.snap_to_grid = s.snap_to_grid;
                if (s.snap_interval != last.snap_interval)
                    state.snap_interval = s.snap_interval;
                if (s.playback_speed != last.playback_speed) {
                    state.playback_speed = s.playback_speed;
                    gm->sequencer().setPlaybackSpeed(state.playback_speed);
                    state.playback_speed = gm->sequencer().playbackSpeed();
                }
                if (s.follow_playback != last.follow_playback)
                    state.follow_playback = s.follow_playback;
                if (s.show_pip_preview != last.show_pip_preview)
                    state.show_pip_preview = s.show_pip_preview;
                if (s.pip_preview_scale != last.pip_preview_scale)
                    state.pip_preview_scale = s.pip_preview_scale;
                if (s.show_film_strip != last.show_film_strip)
                    state.show_film_strip = s.show_film_strip;
                if (s.equirectangular != last.equirectangular)
                    state.equirectangular = s.equirectangular;
                if (s.sequence_fps != last.sequence_fps)
                    state.sequence_fps = s.sequence_fps;
                if ((s.camera_width != last.camera_width || s.camera_height != last.camera_height) &&
                    s.camera_width >= 1 && s.camera_width <= 8192 && s.camera_height >= 1 && s.camera_height <= 8192) {
                    state.camera_width = s.camera_width;
                    state.camera_height = s.camera_height;
                    projectMarkSessionChapterCommitted("SEQR");
                }
            }

            s.show_camera_path = state.show_camera_path;
            s.snap_to_grid = state.snap_to_grid;
            s.snap_interval = state.snap_interval;
            s.playback_speed = gm->sequencer().playbackSpeed();
            s.follow_playback = state.follow_playback;
            s.show_pip_preview = state.show_pip_preview;
            s.pip_preview_scale = state.pip_preview_scale;
            s.show_film_strip = state.show_film_strip;
            s.equirectangular = state.equirectangular;
            s.sequence_fps = state.sequence_fps;
            s.camera_width = state.camera_width;
            s.camera_height = state.camera_height;
            s.framerate = state.framerate;
            s.framerate_denominator = state.framerate_denominator;
            s.export_fit = state.export_fit;
            const auto sel = gm->sequencer().selectedKeyframe();
            s.selected_keyframe = sel.has_value() ? static_cast<int>(*sel) : -1;
            if (!sequencer_ui_last_handed_out_)
                sequencer_ui_last_handed_out_ = std::make_unique<python::SequencerUIStateData>();
            *sequencer_ui_last_handed_out_ = s;
            return &s;
        });
        callback_cleanup_.add([] { python::set_sequencer_ui_state_callback({}); });

        python::set_pivot_mode_callbacks(
            []() -> int {
                const auto* gm = python::get_gui_manager();
                return gm ? static_cast<int>(gm->gizmo().getPivotMode()) : 0;
            },
            [](int mode) {
                if (auto* gm = python::get_gui_manager())
                    gm->gizmo().setPivotMode(static_cast<PivotMode>(mode));
            });
        callback_cleanup_.add([] { python::set_pivot_mode_callbacks(nullptr, nullptr); });
        python::set_transform_space_callbacks(
            []() -> int {
                const auto* gm = python::get_gui_manager();
                return gm ? static_cast<int>(gm->gizmo().getTransformSpace()) : 0;
            },
            [](int space) {
                if (auto* gm = python::get_gui_manager())
                    gm->gizmo().setTransformSpace(static_cast<TransformSpace>(space));
            });
        callback_cleanup_.add([] { python::set_transform_space_callbacks(nullptr, nullptr); });
        python::set_multi_transform_mode_callbacks(
            []() -> int {
                const auto* gm = python::get_gui_manager();
                return gm ? static_cast<int>(gm->gizmo().getMultiTransformMode()) : 0;
            },
            [](int mode) {
                if (auto* gm = python::get_gui_manager()) {
                    const auto normalized_mode =
                        gui::normalizeMultiTransformMode(static_cast<gui::MultiTransformMode>(mode));
                    gm->gizmo().setMultiTransformMode(normalized_mode);
                }
            });
        callback_cleanup_.add([] { python::set_multi_transform_mode_callbacks(nullptr, nullptr); });
        python::set_thumbnail_callbacks(
            [](const char* video_id) {
                if (auto* gm = python::get_gui_manager())
                    gm->requestThumbnail(video_id);
            },
            []() {
                if (auto* gm = python::get_gui_manager())
                    gm->processThumbnails();
            },
            [](const char* video_id) -> bool {
                const auto* gm = python::get_gui_manager();
                return gm ? gm->isThumbnailReady(video_id) : false;
            },
            [](const char* video_id) -> uint64_t {
                const auto* gm = python::get_gui_manager();
                return gm ? gm->getThumbnailTexture(video_id) : 0;
            });
        callback_cleanup_.add([] { python::set_thumbnail_callbacks(nullptr, nullptr, nullptr, nullptr); });
        python::set_scene_manager(scene_manager_.get());
        callback_cleanup_.add([] { python::set_scene_manager(nullptr); });

        python::set_export_callback([](int format, const char* path, const char** node_names,
                                       int node_count, int sh_degree, bool rad_flip_y,
                                       bool rad_streamable, int spz_version,
                                       bool include_provenance,
                                       bool apply_modifiers,
                                       int lod_levels, float lod_ratio, int chunk_count_k, float chunk_extent, int chunk_min_k, int kmeans_iterations, const lfs::core::TemporalExportOptions& temporal, int sog_version) {
            if (auto* gm = python::get_gui_manager()) {
                std::vector<std::string> names;
                names.reserve(node_count);
                for (int i = 0; i < node_count; ++i) {
                    names.emplace_back(node_names[i]);
                }
                gm->asyncTasks().performExport(
                    static_cast<lfs::core::ExportFormat>(format), lfs::core::utf8_to_path(path), names, sh_degree,
                    {.rad_flip_y = rad_flip_y,
                     .rad_streamable = rad_streamable,
                     .spz_version = spz_version,
                     .sog_version = sog_version,
                     .include_provenance = include_provenance,
                     .apply_modifiers = apply_modifiers,
                     .lod_levels = lod_levels,
                     .lod_ratio = lod_ratio,
                     .chunk_count_k = chunk_count_k,
                     .chunk_extent = chunk_extent,
                     .chunk_min_k = chunk_min_k,
                     .kmeans_iterations = kmeans_iterations,
                     .temporal = temporal});
            }
        });
        callback_cleanup_.add([] { python::set_export_callback(nullptr); });
    }

    void VisualizerImpl::forEachView(const std::function<void(ViewTarget)>& visit) {
        for (const auto id : screen_service_.screen().views())
            visit(findView(id.value));
    }

    ViewTarget VisualizerImpl::activeView() {
        return findView(screen_service_.screen().activeView().value);
    }

    ViewTarget VisualizerImpl::viewAt(const float x, const float y) {
        if (!gui_manager_)
            return {};
        const auto id = gui_manager_->viewAt(x, y);
        return id.valid() ? findView(id.value) : ViewTarget{};
    }

    ViewId VisualizerImpl::viewId(const Viewport& viewport) const {
        for (const auto id : screen_service_.screen().views())
            if (&screen_service_.view3D(id.value)->camera == &viewport)
                return id.value;
        // Align Models draws its second panel with a camera of its own.
        if (const auto* const session = op::modelAlignmentSession();
            session && rendering_manager_ && &rendering_manager_->projectSecondaryViewport(session->view) == &viewport)
            return session->view;
        return kNoView;
    }

    ViewTarget VisualizerImpl::findView(const ViewId id) {
        auto* space = screen_service_.view3D(id);
        if (!space)
            return {};
        ViewTarget target{.id = id, .viewport = &space->camera};
        if (gui_manager_) {
            if (gui_manager_->isUiHidden() && id == screen_service_.screen().activeView().value) {
                const auto layout = gui_manager_->viewportLayout();
                target.pos = layout.pos;
                target.size = layout.size;
            } else if (const auto rect = gui_manager_->screenHost().viewContent(screen::AreaId{id})) {
                target.pos = {rect->x, rect->y};
                target.size = {rect->w, rect->h};
            }
        }
        return target;
    }

    void VisualizerImpl::activateView(const ViewId id) {
        if (screen_service_.screen().activeView().value == id)
            return;
        if (rendering_manager_)
            rendering_manager_->clearSelectionPreviews();
        const bool changed =
            screen_service_.edit([id](screen::Screen& screen) { return screen.setActiveView(screen::AreaId{id}); });
        if (changed && selection_tool_)
            selection_tool_->syncViewSettings();
        if (changed && rendering_manager_)
            rendering_manager_->markViewDirty(id, DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);
    }

    screen::Rect VisualizerImpl::areaRect(const screen::AreaId id) {
        if (gui_manager_)
            return gui_manager_->screenHost().currentAreaRect(id);
        const auto geometry = screens().screen().solve({0.0f, 0.0f, 1.0f, 1.0f}, {});
        if (const auto* area = geometry.find(id))
            return area->rect;
        return {};
    }

    bool VisualizerImpl::runViewCommand(const ViewId id, const std::string_view command) {
        auto* view = screen_service_.view3D(id);
        if (!view)
            return false;
        float height = static_cast<float>(view->camera.windowSize.y);
        if (gui_manager_) {
            if (const auto rect = gui_manager_->screenHost().viewContent(screen::AreaId{id}))
                height = rect->h;
        }
        const auto changed = [this, id] {
            if (rendering_manager_)
                rendering_manager_->markViewDirty(id, DirtyFlag::ALL, lfs::vis::FrameReason::SceneChange);
            return true;
        };
        if (screen::applyViewCommand(*view, command, height)) {
            if (command.starts_with("axis:") || command == "projection")
                rendering_manager_->markCameraCut(id);
            return changed();
        }
        if (command == "home") {
            view->camera.camera.resetToHome();
            rendering_manager_->markCameraCut(id);
            return changed();
        }
        if (command == "set_home") {
            view->camera.camera.saveHomePosition();
            return changed();
        }
        if (command == "reset_home") {
            view->camera.camera.resetHomePosition();
            view->camera.camera.resetToHome();
            rendering_manager_->markCameraCut(id);
            return changed();
        }
        if (command == "frame_all" || command == "frame_selected") {
            activateView(id);
            return input_controller_ && input_controller_->frameView(id, command == "frame_selected");
        }
        if (command == "area:quad") {
            const bool toggled = screen_service_.edit(
                [&](screen::Screen& screen) { return screen.toggleQuadView(screen::AreaId{id}, height * 0.5f); });
            return toggled && changed();
        }
        if (command == "area:side") {
            const bool toggled =
                screen_service_.edit([&](screen::Screen& screen) { return screen.toggleSideView(screen::AreaId{id}); });
            return toggled && changed();
        }
        return false;
    }

    void VisualizerImpl::setupViewContextBridge() {
        if (view_context_bridge_initialized_)
            return;

        view_context_bridge_initialized_ = true;

        vis::set_view_callback([this]() -> std::optional<vis::ViewInfo> {
            if (!rendering_manager_)
                return std::nullopt;

            return makeViewInfo(getViewport(), rendering_manager_->getSettings(), getViewport().windowSize);
        });
        callback_cleanup_.add([] { vis::set_view_callback(nullptr); });

        vis::set_set_view_callback([this](const vis::SetViewParams& params) {
            const glm::vec3 eye(params.eye[0], params.eye[1], params.eye[2]);
            const glm::vec3 target(params.target[0], params.target[1], params.target[2]);
            const glm::vec3 up(params.up[0], params.up[1], params.up[2]);

            const auto rotation = buildValidatedViewRotation(eye, target, up);
            if (!rotation) {
                LOG_WARN("Ignoring set_view request with degenerate or non-finite eye/target/up vectors");
                return;
            }

            getViewport().setViewMatrix(*rotation, eye);
            getViewport().camera.setPivot(target, /*show_indicator=*/false);

            if (rendering_manager_) {
                if (isOnViewerThread())
                    if (auto* alignment = op::ModelAlignmentOperator::active())
                        alignment->syncCamera(getViewport());
                rendering_manager_->markCameraCut(rendering_manager_->activeViewId());
            }
        });
        callback_cleanup_.add([] { vis::set_set_view_callback(nullptr); });

        vis::set_set_fov_callback([this](float fov_degrees) {
            if (rendering_manager_)
                rendering_manager_->setFocalLength(lfs::rendering::vFovToFocalLength(fov_degrees));
        });
        callback_cleanup_.add([] { vis::set_set_fov_callback(nullptr); });

        vis::set_set_ortho_scale_callback([this](std::optional<float> scale) {
            if (rendering_manager_ && scale)
                rendering_manager_->editViewSettings(rendering_manager_->activeViewId(), [&](ViewSettings& settings) { settings.ortho_scale = *scale; });
            if (rendering_manager_)
                rendering_manager_->markCameraPoseChanged(rendering_manager_->activeViewId());
        });
        callback_cleanup_.add([] { vis::set_set_ortho_scale_callback(nullptr); });

        const auto get_screen_positions = [this]() -> std::shared_ptr<lfs::core::Tensor> {
            if (!scene_manager_) {
                return nullptr;
            }
            const bool node_comparison =
                rendering_manager_ && rendering_manager_->isNodeComparisonActive();
            // Idle viewport-render polling must not concatenate a combined model
            // just to decide whether screen positions exist. Selection tools still
            // go through SelectionService.
            if (!node_comparison &&
                !hasRenderableGaussians(scene_manager_->getModelForRendering())) {
                return nullptr;
            }
            if (const auto* tm = scene_manager_->getTrainerManager()) {
                if (tm->isCompletionPending() ||
                    tm->getState() == TrainingState::Stopping) {
                    return nullptr;
                }
            }
            auto* const selection_service = scene_manager_->getSelectionService();
            return selection_service ? selection_service->getScreenPositions() : nullptr;
        };

        vis::set_viewport_render_callback([this, get_screen_positions]() -> std::optional<vis::ViewportRender> {
            if (!rendering_manager_)
                return std::nullopt;

            auto image = rendering_manager_->getViewportImageIfAvailable();
            if (!image)
                return std::nullopt;

            return vis::ViewportRender{std::move(image), get_screen_positions()};
        });
        callback_cleanup_.add([] { vis::set_viewport_render_callback(nullptr); });

        vis::set_capture_viewport_render_callback([this, get_screen_positions]() -> std::optional<vis::ViewportRender> {
            if (!isOnViewerThread()) {
                LOG_ERROR(
                    "Viewport capture requested off the viewer thread; returning empty");
                return std::nullopt;
            }
            if (!rendering_manager_)
                return std::nullopt;

            if (!window_manager_)
                return std::nullopt;
            // Captures re-render the active view with stable ties, as exports do.
            const auto id = screen_service_.activeView();
            auto target = findView(id);
            if (!target.valid())
                return std::nullopt;
            auto& camera = *target.viewport;
            camera.windowSize = glm::max(glm::ivec2(glm::round(target.size)), glm::ivec2(1));
            camera.frameBufferSize = window_manager_->getFramebufferSize();
            ViewportRegion region{target.pos.x, target.pos.y, target.size.x, target.size.y};
            const auto settings = rendering_manager_->settingsForView(id);
            const RenderingManager::RenderContext capture_context{
                .view = id,
                .viewport = camera,
                .settings = settings,
                .screen_size_px = camera.frameBufferSize,
                .viewport_region = &region,
                .scene_manager = scene_manager_.get(),
                .graphics_context = window_manager_->getGraphicsContext(),
                .deterministic_export = true};
            const auto frame = rendering_manager_->renderFrame(capture_context);
            rendering_manager_->publishFrameToInterop(id, frame);
            if (!frame.rendered)
                return std::nullopt;
            auto image = rendering_manager_->captureViewportImage();
            // The next interactive frame resumes its normal transparency mode.
            rendering_manager_->markDirty(DirtyFlag::CAMERA, FrameReason::AsyncCompletion);
            if (!image)
                return std::nullopt;

            return vis::ViewportRender{std::move(image), get_screen_positions()};
        });
        callback_cleanup_.add([] { vis::set_capture_viewport_render_callback(nullptr); });

        vis::set_render_settings_callbacks(
            [this]() -> std::optional<vis::RenderSettingsProxy> {
                return rendering_manager_ ? std::optional{vis::to_proxy(rendering_manager_->getSettings())}
                                          : std::nullopt;
            },
            [this](const vis::RenderSettingsProxy& proxy,
                   const vis::RenderSettingsUpdateIntent intent) {
                if (!rendering_manager_)
                    return;
                auto s = rendering_manager_->getSettings();
                const std::string previous_upscaler = s.scene_upscaler;
                const std::string previous_preset = s.scene_upscaler_preset;
                vis::apply_proxy(s, proxy);
                const auto preset_update =
                    intent.scene_upscaler_explicit && !intent.scene_upscaler_preset_explicit
                        ? SceneUpscalerPresetUpdate::RestoreRememberedForBackend
                        : SceneUpscalerPresetUpdate::UseRequested;
                if (const auto result = rendering_manager_->updateSettingsFromUser(s, preset_update); !result) {
                    wakeMainLoop();
                    throw std::invalid_argument(std::string(result.error().user_message()));
                }
                const auto& applied = rendering_manager_->getSettings();
                if (applied.scene_upscaler != previous_upscaler ||
                    applied.scene_upscaler_preset != previous_preset) {
                    saveSceneUpscalerPreference(applied.scene_upscaler,
                                                applied.scene_upscaler_preset);
                }
                wakeMainLoop();
            });
        vis::set_view_render_settings_callbacks(
            [this]() -> std::optional<vis::RenderSettingsTarget> {
                return screen_service_.read([&](const auto& screen) -> std::optional<vis::RenderSettingsTarget> {
                    const auto view = screen.activeView().value;
                    if (!screen.view(screen::AreaId{view}))
                        return std::nullopt;
                    return vis::RenderSettingsTarget{view, screen_service_.screenEpoch()};
                });
            },
            [this](const vis::RenderSettingsTarget target) -> std::optional<vis::RenderSettingsProxy> {
                if (!rendering_manager_ || target.screen_epoch != screen_service_.screenEpoch())
                    return std::nullopt;
                const auto settings = rendering_manager_->trySettingsForView(target.view);
                return settings ? std::optional{vis::to_proxy(*settings)} : std::nullopt;
            },
            [this](const vis::RenderSettingsTarget target, const vis::RenderSettingsProxy& proxy,
                   const vis::RenderSettingsUpdateIntent intent) -> std::optional<vis::RenderSettingsProxy> {
                if (!rendering_manager_ || target.screen_epoch != screen_service_.screenEpoch())
                    return std::nullopt;
                auto settings = rendering_manager_->trySettingsForView(target.view);
                if (!settings)
                    return std::nullopt;
                const auto previous_upscaler = settings->scene_upscaler;
                const auto previous_preset = settings->scene_upscaler_preset;
                vis::apply_proxy(*settings, proxy);
                const auto preset_update = intent.scene_upscaler_explicit && !intent.scene_upscaler_preset_explicit
                                               ? SceneUpscalerPresetUpdate::RestoreRememberedForBackend
                                               : SceneUpscalerPresetUpdate::UseRequested;
                if (const auto result = rendering_manager_->validateSettingsFromUser(*settings); !result) {
                    wakeMainLoop();
                    throw std::invalid_argument(std::string(result.error().user_message()));
                }
                if (!rendering_manager_->updateSettingsForView(target.view, *settings, DirtyFlag::ALL, preset_update))
                    return std::nullopt;
                const auto applied = rendering_manager_->trySettingsForView(target.view);
                if (!applied)
                    return std::nullopt;
                if (applied->scene_upscaler != previous_upscaler || applied->scene_upscaler_preset != previous_preset)
                    saveSceneUpscalerPreference(applied->scene_upscaler, applied->scene_upscaler_preset);
                wakeMainLoop();
                return vis::to_proxy(*applied);
            });
        callback_cleanup_.add([] { vis::set_view_render_settings_callbacks(nullptr, nullptr, nullptr); });
        callback_cleanup_.add([] { vis::set_render_settings_callbacks(nullptr, nullptr); });
    }

    void VisualizerImpl::setupComponentConnections() {
        // Set up main loop callbacks
        main_loop_->setInitCallback([this]() { return initialize(); });
        main_loop_->setUpdateCallback([this]() { update(); });
        main_loop_->setRenderCallback([this]() { render(); });
        main_loop_->setShutdownCallback([this]() { shutdown(); });
        main_loop_->setShouldCloseCallback([this]() { return allowclose(); });
        main_loop_->setWakeCallback([this] { wakeMainLoop(); });
        main_loop_->setInterruptCallback([this]() {
            // First interrupt is ForceExit: discard, stop
            // training, close. The handler itself only
            // woke this loop; a second interrupt _exit(1)s.
            if (gui_manager_) {
                gui_manager_->setForceExit(true);
                gui_manager_->dismissExitConfirmation();
            }
            if (project_lifecycle_) {
                project_lifecycle_
                    ->markApplicationClosePending();
                project_lifecycle_
                    ->setSuppressTrainingAdoption(true);
            }
            if (trainer_manager_ &&
                (trainer_manager_->isTrainingActive() ||
                 trainer_manager_
                     ->isCompletionPending())) {
                pending_training_action_ =
                    PendingTrainingAction::CloseDiscard;
                trainer_manager_->suppressCompletionNotification();
                if (trainer_manager_->canStop()) {
                    trainer_manager_->stopTraining();
                }
            }
            requestApplicationClose();
        });
        main_loop_->setFrameErrorCallback([this](std::exception_ptr eptr) {
            handleFrameException(std::move(eptr));
        });
        main_loop_->setFrameCompletedCallback([this]() {
            onFrameCompleted();
            if (window_manager_)
                window_manager_->dispatchNativeDrags([this] { return main_loop_->runModalFrame(); });
        });
    }

    void VisualizerImpl::handleFrameException(std::exception_ptr eptr) noexcept {
        try {
            std::rethrow_exception(eptr);
        } catch (const lfs::core::MemoryAllocationError& e) {
            if (lfs::core::gpu_pressure_recovery_blocked(lfs::core::default_gpu_backend())) {
                return;
            }
            const auto fx = frame_state_.on_fault(FrameFault::OomPressure);
            if (fx.run_reclaim_episode) {
                // GPU memory shortage reached the frame loop. Reclaim render-safe
                // caches once and keep running; the next frame is the retry.
                auto& coordinator = lfs::core::MemoryPressureCoordinator::instance();
                const size_t freed = coordinator.run_episode(
                    e.failure(), lfs::core::PressureContext::RenderThread);
                LOG_ERROR("GPU memory pressure during frame (attempt {}): {}. Freed {:.1f} MiB; "
                          "retrying with preview protection if memory is still short.",
                          frame_state_.consecutive_oom_faults(), e.what(),
                          static_cast<double>(freed) / (1024.0 * 1024.0));
            }
            applyFrameStateEffects(fx);
        } catch (const lfs::Exception& e) {
            const auto fault = e.error().code() == lfs::ErrorCode::DeviceLost
                                   ? FrameFault::DeviceLost
                                   : FrameFault::RendererInternal;
            const auto fx = frame_state_.on_fault(fault);
            if (fx.publish_internal_modal) {
                publishRendererInternalModal(e.error());
            } else if (fx.publish_renderer_dead_modal) {
                applyFrameStateEffects(fx);
            } else {
                logRateLimitedFrameError(e);
            }
        } catch (const std::exception& e) {
            // LFS-CENSUS-OK(empty-catch): frame-fault boundary — routes the fault
            // through the FrameStateMachine and surfaces it via ErrorBus/log, not a
            // swallow (the untyped sibling of the lfs::Exception clause above).
            const auto fx = frame_state_.on_fault(FrameFault::RendererInternal);
            if (fx.publish_internal_modal) {
                publishRendererInternalModal(lfs::ErrorCode::Internal, std::string(e.what()));
            } else {
                logRateLimitedFrameError(e);
            }
        } catch (...) {
            const auto fx = frame_state_.on_fault(FrameFault::RendererInternal);
            if (fx.publish_internal_modal) {
                publishRendererInternalModal(lfs::ErrorCode::Internal, "Unknown frame error");
            } else {
                LOG_ERROR("Frame failed with an unknown error");
            }
        }
    }

    void VisualizerImpl::logRateLimitedFrameError(const std::exception& e) noexcept {
        const auto now = std::chrono::steady_clock::now();
        if (last_frame_error_log_.time_since_epoch().count() == 0 ||
            now - last_frame_error_log_ >= std::chrono::seconds(5)) {
            LOG_ERROR("Frame failed: {}{}", e.what(),
                      suppressed_frame_errors_ > 0
                          ? std::format(" ({} similar errors suppressed)", suppressed_frame_errors_)
                          : std::string{});
            last_frame_error_log_ = now;
            suppressed_frame_errors_ = 0;
        } else {
            ++suppressed_frame_errors_;
        }
    }

    void VisualizerImpl::applyFrameStateEffects(const FrameStateMachine::Effects& fx) noexcept {
        if (fx.publish_pressure_toast) {
            lfs::ErrorBus::instance().publish(makeFrameNotification(
                lfs::ErrorCode::ResourceExhausted, lfs::ErrorDomain::Rendering,
                lfs::Severity::Warning, lfs::ErrorSurface::Toast,
                LOC(ErrModalKeys::GPU_PRESSURE_RETRYING), std::string{}, {},
                LFS_SOURCE_SITE_CURRENT()));
        }
        if (fx.publish_oom_modal) {
            LOG_ERROR("Viewport rendering paused: GPU out of memory after {} consecutive "
                      "reclaim attempts failed to recover",
                      frame_state_.consecutive_oom_faults());
            std::vector<lfs::ErrorAction> actions;
            actions.push_back(lfs::ErrorAction{
                .kind = lfs::ErrorActionKind::Retry,
                .label = {},
                .on_invoke = [this](lfs::OperationId) {
                    frame_state_.on_retry_action();
                    if (rendering_manager_)
                        rendering_manager_->markDirty(DirtyFlag::ALL, lfs::vis::FrameReason::SceneChange);
                    wakeMainLoop();
                },
            });
            actions.push_back(gui::openLogAction());
            lfs::ErrorBus::instance().publish(makeFrameNotification(
                lfs::ErrorCode::ResourceExhausted, lfs::ErrorDomain::Rendering, lfs::Severity::Error,
                lfs::ErrorSurface::Modal, LOC(ErrModalKeys::OOM_RENDER_PAUSED), std::string{},
                std::move(actions), LFS_SOURCE_SITE_CURRENT()));
        }
        if (fx.publish_renderer_dead_modal) {
            publishRendererDeadModal(fx.dead_cause);
        }
    }

    std::vector<lfs::ErrorAction> VisualizerImpl::rendererInternalActions() {
        std::vector<lfs::ErrorAction> actions;
        actions.push_back(lfs::ErrorAction{
            .kind = lfs::ErrorActionKind::Retry,
            .label = {},
            .on_invoke = [this](lfs::OperationId) {
                frame_state_.on_retry_action();
                if (rendering_manager_)
                    rendering_manager_->markDirty(DirtyFlag::ALL, lfs::vis::FrameReason::SceneChange);
                wakeMainLoop();
            },
        });
        actions.push_back(lfs::ErrorAction{
            .kind = lfs::ErrorActionKind::StopRenderer,
            .label = {},
            .on_invoke = [this](lfs::OperationId) { frame_state_.on_stop_renderer_action(); },
        });
        actions.push_back(gui::openLogAction());
        return actions;
    }

    // §1.5.2: the lfs::Exception path carries THIS structured error (detection
    // site, native VK info, fields, developer chain) into the notification, not a
    // synthetic one — only the context frame is appended.
    void VisualizerImpl::publishRendererInternalModal(const lfs::Error& error) noexcept {
        LOG_ERROR("Viewport renderer stopped after repeated internal frame errors: {}",
                  lfs::format_for_developer(error));
        lfs::Error contextual = error;
        lfs::ErrorBus::instance().publish(lfs::ErrorNotification{
            .error = std::move(contextual).with_context(gui::error_op::kRenderFrame, LFS_SOURCE_SITE_CURRENT()),
            .surface = lfs::ErrorSurface::Modal,
            .actions = rendererInternalActions(),
            .operation_id = lfs::OperationId::generate(),
        });
    }

    void VisualizerImpl::publishRendererInternalModal(const lfs::ErrorCode code,
                                                      std::string detail) noexcept {
        LOG_ERROR("Viewport renderer stopped after repeated internal frame errors: {}", detail);
        lfs::ErrorBus::instance().publish(makeFrameNotification(
            code, lfs::ErrorDomain::Rendering, lfs::Severity::Error, lfs::ErrorSurface::Modal,
            LOC(ErrModalKeys::RENDERER_FAILED_BODY), std::move(detail), rendererInternalActions(),
            LFS_SOURCE_SITE_CURRENT()));
    }

    void VisualizerImpl::publishRendererDeadModal(const RendererTerminalState cause) noexcept {
        auto* const ctx = window_manager_ ? window_manager_->getGraphicsContext() : nullptr;
        std::string detail = ctx ? ctx->lastError() : std::string{};
        const bool device_lost = cause == RendererTerminalState::DeviceLost;
        const lfs::ErrorCode code =
            device_lost ? lfs::ErrorCode::DeviceLost : lfs::ErrorCode::DeadlineExceeded;
        const char* const body_key = device_lost ? ErrModalKeys::RENDERER_DEVICE_LOST_BODY
                                                 : ErrModalKeys::RENDERER_STALLED_BODY;

        // AMB-P3-1: emit the correlated durable record REGARDLESS — a dead context
        // cannot present the bus modal and the OS dialog can fail on Wayland.
        LOG_ERROR("Renderer terminal ({}): {}", device_lost ? "device lost" : "stalled",
                  detail.empty() ? std::string_view{"no detail"} : std::string_view{detail});

        std::vector<lfs::ErrorAction> actions;
        actions.push_back(gui::openLogAction());
        actions.push_back(lfs::ErrorAction{.kind = lfs::ErrorActionKind::Dismiss});
        lfs::ErrorBus::instance().publish(makeFrameNotification(
            code, lfs::ErrorDomain::Vulkan, lfs::Severity::Fatal, lfs::ErrorSurface::Modal,
            LOC(body_key), detail, std::move(actions), LFS_SOURCE_SITE_CURRENT()));

        const std::string message = std::string(LOC(body_key)) + "\n" + detail;
        core::write_crash_diagnostic(message);
        core::flush_diagnostics_noexcept();
        auto* window = window_manager_ ? window_manager_->getWindow() : nullptr;
        if (!window || std::exchange(renderer_dead_dialog_shown_, true))
            return;

        const char* title = LOC(device_lost ? ErrModalKeys::RENDERER_DEVICE_LOST : ErrModalKeys::RENDERER_STALLED);
        SDL_SetWindowTitle(window, title);
        if ((SDL_GetWindowFlags(window) & SDL_WINDOW_HIDDEN) != 0)
            return;
        auto path = core::crash_diagnostic_path();
        if (path.empty())
            path = core::Logger::default_log_file_path();
        const auto body = message + "\n\n" + path;
#ifdef _WIN32
        MessageBoxW(nullptr, core::utf8_to_wstring(body).c_str(), core::utf8_to_wstring(title).c_str(), MB_ICONERROR | MB_OK);
#else
        if (SDL_GetDisplayForWindow(window))
            SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, title, body.c_str(), window);
#endif
    }

    void VisualizerImpl::onFrameCompleted() noexcept {
        frame_state_.on_frame_success();
        if (auto* const ctx = window_manager_ ? window_manager_->getGraphicsContext() : nullptr) {
            applyFrameStateEffects(frame_state_.on_renderer_terminal(ctx->terminalState()));
        }
        if (frame_state_.state() != FrameStateMachine::State::RendererDead)
            lfs::core::MemoryPressureCoordinator::instance().maybe_recover();
    }

    void VisualizerImpl::beginShutdown([[maybe_unused]] const std::string_view reason) {
        exitVr();
        std::vector<WorkItem> pending_work;
        std::vector<WorkItem> pending_render_work;
        {
            std::lock_guard lock(work_queue_mutex_);
            if (shutdown_started_)
                return;
            shutdown_started_ = true;
            accepting_work_ = false;
            pending_work.swap(work_queue_);
            pending_render_work.swap(render_work_queue_);
        }

        if (auto updates = std::atomic_load(&point_cloud_updates_))
            updates->stop();
        const bool preparing_gpu = startup_phase_ == StartupPhase::PreparingGpu;
        if ((isPreparingStartupGpu() || startup_phase_ == StartupPhase::RestoringCheckpoint) && window_manager_)
            window_manager_->hideWindow();
        if (startupLoadPending())
            startup_phase_ = StartupPhase::Cancelled;
        if (preparing_gpu && options_.deferred_startup->cancel_gpu)
            options_.deferred_startup->cancel_gpu();
        if (data_loader_)
            data_loader_->cancelStartupCheckpoint();

        python::request_plugin_preload_stop();

        for (auto& work : pending_work) {
            if (work.cancel)
                work.cancel();
        }
        for (auto& work : pending_render_work) {
            if (work.cancel)
                work.cancel();
        }
        scene_capture_jobs_.cancelAll(true);
        if (auto* const context = window_manager_ ? window_manager_->getGraphicsContext() : nullptr)
            context->cancelSceneCaptureRequest();
        if (shader_service_)
            shader_service_->stop();

        if (gui_manager_) {
            gui_manager_->asyncTasks().shutdownAprilTagScan();
            gui_manager_->asyncTasks().shutdownExport();
        }

        std::function<void()> shutdown_callback;
        {
            std::lock_guard lock(shutdown_callback_mutex_);
            shutdown_callback = shutdown_requested_callback_;
        }
        if (shutdown_callback)
            shutdown_callback();
    }

    void VisualizerImpl::setupEventHandlers() {
        using namespace lfs::core::events;

        internal::GuiPanelsReady::when(
            [this](const auto& event) {
                gui_session_restore_.onPanelsReady(
                    event.registration_revision);
                tryApplyProjectSessionRestore();
            });

        // NOTE: Training control and project-save commands
        // are now handled by TrainerManager::setupEventHandlers()

        cmd::DetectVr::when([this](const auto&) {
            auto* const context = window_manager_ ? window_manager_->getGraphicsContext() : nullptr;
            if (!context || vr_active_ || !UserPreferences::instance().vrPreferences().enabled)
                return;
            if (!vr_->prepareOn(*context)) {
                lfs::ErrorBus::instance().publish(vrNotice(
                    lfs::ErrorCode::Unavailable, LOCF(vr_->statusKey(), vr_->statusDetail()),
                    LFS_SOURCE_SITE_CURRENT()));
            }
            publishVrState();
        });
        cmd::SetVrActive::when([this](const auto& command) {
            vr_request_ = command.active;
            wakeMainLoop();
        });
        cmd::RecenterVr::when([this](const auto&) { vr_->recenter(); });
        cmd::SnapTurnVr::when([this](const auto& command) { vr_->snapTurn(command.direction); });
        cmd::SetVrPreferences::when([this](const auto& command) {
            auto& preferences = UserPreferences::instance();
            preferences.setVrPreferences({.enabled = command.enabled,
                                          .resolution_scale = command.resolution_scale,
                                          .scene_units_per_meter = command.scene_units_per_meter,
                                          .move_speed = command.move_speed,
                                          .show_hands = command.show_hands},
                                         command.persist);
            const auto applied = preferences.vrPreferences();
            vr_->setMoveSpeed(applied.move_speed);
            vr_->setShowHands(applied.show_hands);
        });

        cmd::ResetTraining::when([this](const auto&) {
            if (!scene_manager_ || !scene_manager_->hasDataset()) {
                LOG_WARN("Cannot reset: no dataset");
                return;
            }
            performReset();
        });

        cmd::NewProject::when([this](const auto& command) {
            handleNewProject(
                command.discard_changes
                    ? ProjectSwitchDisposition::
                          DiscardChanges
                    : ProjectSwitchDisposition::
                          RequireClean,
                command.stop_training);
        });

        const auto publish_project_error =
            [](std::string action, const auto& value,
               const char* operation) {
                if constexpr (std::is_same_v<std::decay_t<decltype(value)>,
                                             lfs::Error>) {
                    LOG_ERROR("{} failed: {}", action,
                              lfs::format_for_developer(value));
                    lfs::Error contextual = value;
                    lfs::ErrorBus::instance().publish(
                        lfs::ErrorNotification{
                            .error = std::move(contextual).with_context(operation, LFS_SOURCE_SITE_CURRENT()),
                            .surface = lfs::ErrorSurface::Toast,
                            .actions = {},
                            .operation_id = lfs::OperationId::generate(),
                        });
                } else {
                    const std::string detail = std::string(value);
                    LOG_ERROR("{} failed: {}", action, detail);
                    lfs::ErrorBus::instance().publish(
                        makeFrameNotification(
                            lfs::ErrorCode::Unavailable,
                            lfs::ErrorDomain::App,
                            lfs::Severity::Error,
                            lfs::ErrorSurface::Toast,
                            std::format("{} failed.", action),
                            detail, {},
                            LFS_SOURCE_SITE_CURRENT(),
                            operation));
                }
            };

        cmd::ProjectCreate::when(
            [this](const auto& command) {
                pending_project_dataset_embed_ = false;
                last_project_create_succeeded_ = false;
                const auto created = handleCreateProject(
                    command.path,
                    command.discard_changes
                        ? ProjectSwitchDisposition::DiscardChanges
                        : ProjectSwitchDisposition::RequireClean,
                    command.stop_training,
                    command.allow_existing_destination_replacement);
                last_project_create_succeeded_ = created.has_value() && !projectCreatePending();
            });

        cmd::SwitchToEditMode::when(
            [this, publish_project_error](const auto&) {
                if (project_lifecycle_) {
                    if (auto prepared =
                            project_lifecycle_
                                ->prepareForEditModeTransition();
                        !prepared) {
                        publish_project_error(
                            "Switch to Edit Mode",
                            prepared.error(),
                            gui::error_op::kProjectSettings);
                        return;
                    }
                    project_lifecycle_
                        ->abandonStoredTrainingSession();
                }
                if (scene_manager_) {
                    scene_manager_->switchToEditMode();
                }
            });

        state::DiskSpaceSaveFailed::when([this](const auto& event) {
            if (!event.is_project_save)
                return;
            auto recover = [this, event] {
                if (!project_lifecycle_)
                    return;
                lfs::SmallFields fields;
                fields.add("required_bytes", static_cast<std::uint64_t>(event.required_bytes));
                fields.add("available_bytes", static_cast<std::uint64_t>(event.available_bytes));
                auto cause = lfs::make_error(lfs::ErrorInit{
                    .code = event.is_disk_space_error ? lfs::ErrorCode::ResourceExhausted : lfs::ErrorCode::Unavailable,
                    .domain = lfs::ErrorDomain::IO,
                    .user_message = event.is_disk_space_error ? lfs::core::DISK_SPACE_SAVE_ERROR_MESSAGE : "",
                    .detail = event.error,
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                    .fields = std::move(fields),
                });
                const auto master = projectGetDisplayInfo().path;
                project_lifecycle_->publishSaveFailure(cause, {.destination = event.path, .save_as = !event.path.empty() && master != event.path});
            };
            if (isOnViewerThread())
                recover();
            else
                (void)postWork({.run = std::move(recover), .cancel = {}});
        });

        cmd::ProjectSave::when(
            [this](const auto& command) {
                project_save_started_ = false;
                auto has_path = projectHasPath();
                if (!has_path) {
                    if (project_lifecycle_)
                        project_lifecycle_->publishSaveFailure(has_path.error(), {.regenerate_preview = command.regenerate_preview});
                    return;
                }
                if (!*has_path) {
                    const auto path =
                        gui::SaveProjectFileDialog(
                            "project.licht", loadProjectLocationPreference());
                    if (path.empty()) {
                        return;
                    }
                    if (auto saved =
                            projectSaveAsFromDialog(
                                path,
                                command.regenerate_preview);
                        !saved) {
                        if (project_lifecycle_)
                            project_lifecycle_->publishSaveFailure(saved.error(), {.destination = path, .save_as = true, .regenerate_preview = command.regenerate_preview, .replace_approved = true});
                        return;
                    }
                    project_save_started_ = true;
                    return;
                }
                if (auto saved = projectSave(
                        command.regenerate_preview);
                    !saved) {
                    if (project_lifecycle_)
                        project_lifecycle_->publishSaveFailure(saved.error(), {.regenerate_preview = command.regenerate_preview});
                    return;
                }
                project_save_started_ = true;
            });

        cmd::ProjectSaveAs::when(
            [this](
                const auto& command) {
                project_save_started_ = false;
                auto path = command.path;
                if (path.empty()) {
                    std::string default_name =
                        "project.licht";
                    std::filesystem::path default_directory =
                        loadProjectLocationPreference();
                    if (auto info = projectGetInfo();
                        info && info->path) {
                        default_name =
                            lfs::core::path_to_utf8(info->path->filename());
                        default_directory =
                            info->path->parent_path();
                    }
                    path =
                        gui::SaveProjectFileDialog(
                            default_name,
                            default_directory);
                }
                if (path.empty()) {
                    return;
                }
                if (auto saved = command.path.empty()
                                     ? projectSaveAsFromDialog(
                                           path, true,
                                           command.fresh_training_start)
                                     : projectSaveAs(
                                           path, true,
                                           command.fresh_training_start);
                    !saved) {
                    if (project_lifecycle_)
                        project_lifecycle_->publishSaveFailure(saved.error(), {.destination = path, .save_as = true, .replace_approved = command.path.empty(), .fresh_training_start = command.fresh_training_start});
                    return;
                }
                project_save_started_ = true;
            });

        cmd::ProjectOpen::when(
            [this](const auto& command) {
                pending_project_dataset_embed_ = false;
                auto path = command.path;
                if (path.empty()) {
                    path =
                        gui::OpenProjectFileDialog();
                }
                if (path.empty()) {
                    return;
                }
                handleOpenProject(
                    path,
                    command.discard_changes
                        ? ProjectSwitchDisposition::
                              DiscardChanges
                        : ProjectSwitchDisposition::
                              RequireClean,
                    command.stop_training,
                    command.keep_asset_manager_open);
            });

        cmd::ProjectCompact::when(
            [this, publish_project_error](
                const auto& command) {
                if (command.cancel_clean) {
                    if (project_lifecycle_)
                        project_lifecycle_->cancelCleanup();
                    return;
                }
                auto expected_commit = lfs::core::Uuid{};
                if (!command.expected_commit.empty()) {
                    auto parsed = lfs::core::Uuid::from_string(command.expected_commit);
                    if (!parsed)
                        return;
                    expected_commit = *parsed;
                }
                auto compacted = command.clean && project_lifecycle_
                                     ? project_lifecycle_->clean(command.destination, expected_commit)
                                     : projectCompact();
                if (command.on_started) {
                    command.on_started(compacted ? std::string{} : std::string(compacted.error().user_message()));
                    return;
                }
                if (!compacted) {
                    publish_project_error(
                        "Compact Project",
                        compacted.error(),
                        gui::error_op::kCompact);
                }
            });

        cmd::ProjectEmbedDataset::when(
            [this, publish_project_error](const auto&) {
                const bool importing =
                    gui_manager_ &&
                    gui_manager_->asyncTasks().isImporting();
                LOG_INFO(
                    "Dataset embed command received (importing={})",
                    importing);
                if (importing || pending_training_action_ == PendingTrainingAction::CreateProject ||
                    pending_training_action_ == PendingTrainingAction::LoadDataset) {
                    pending_project_dataset_embed_ = true;
                    LOG_INFO(
                        "Dataset embedding deferred until dataset load completes");
                    return;
                }
                if (auto embedded = projectEmbedDataset(); !embedded) {
                    publish_project_error(
                        "Embed Dataset in Project", embedded.error(),
                        gui::error_op::kSave);
                }
            });

        state::DatasetLoadCompleted::when(
            [this, publish_project_error](const auto& event) {
                if (!pending_project_dataset_embed_) {
                    return;
                }
                pending_project_dataset_embed_ = false;
                if (event.success) {
                    if (auto embedded = projectEmbedDataset(); !embedded) {
                        auto error = std::move(embedded).error();
                        LOG_ERROR(
                            "Deferred dataset embedding failed: {}",
                            lfs::format_for_developer(error));
                        publish_project_error(
                            "Deferred dataset embedding", error,
                            gui::error_op::kSave);
                    }
                } else {
                    publish_project_error(
                        "Deferred dataset embedding",
                        event.error.value_or(
                            "The dataset load completed unsuccessfully."),
                        gui::error_op::kSave);
                }
            });

        cmd::RequestExit::when([this](const auto&) {
            abandonSaveAndExitAttempt();
            requestApplicationClose();
        });

        cmd::SaveAndExit::when(
            [this, publish_project_error](
                const auto&) {
                auto has_path = projectHasPath();
                if (!has_path) {
                    publish_project_error(
                        "Save Project",
                        has_path.error(),
                        gui::error_op::kSave);
                    abandonSaveAndExitAttempt();
                    return;
                }
                if (!*has_path) {
                    publish_project_error(
                        "Save Project",
                        "The project has no path; use Save As.",
                        gui::error_op::kSave);
                    abandonSaveAndExitAttempt();
                    return;
                }
                if (auto saved = projectSave(false);
                    !saved) {
                    abandonSaveAndExitAttempt();
                    if (project_lifecycle_)
                        project_lifecycle_->publishSaveFailure(saved.error(), {.regenerate_preview = false});
                    return;
                }
                if (gui_manager_) {
                    gui_manager_->dismissExitConfirmation();
                }
                requestApplicationClose();
            });

        cmd::SaveAsAndExit::when(
            [this](const auto&) {
                completeSaveAsAndExit(gui::SaveProjectFileDialog(
                    "project.licht", loadProjectLocationPreference()));
            });

        cmd::CancelExit::when([this](const auto&) {
            if (pending_training_action_ ==
                    PendingTrainingAction::CloseSave ||
                pending_training_action_ ==
                    PendingTrainingAction::
                        CloseDiscard) {
                pending_training_action_ =
                    PendingTrainingAction::None;
                pending_training_action_posted_ =
                    false;
            }
            abandonSaveAndExitAttempt();
        });

        cmd::ForceExit::when([this](const auto& event) {
            if (gui_manager_) {
                gui_manager_->setForceExit(true);
                gui_manager_->dismissExitConfirmation();
            }
            if (project_lifecycle_) {
                project_lifecycle_
                    ->markApplicationClosePending();
                project_lifecycle_
                    ->setSuppressTrainingAdoption(true);
                if (event.discard_autosave) {
                    project_lifecycle_
                        ->markCloseDiscardRequested();
                }
            }
            if (trainer_manager_ &&
                (trainer_manager_->isTrainingActive() ||
                 trainer_manager_
                     ->isCompletionPending())) {
                pending_training_action_ =
                    PendingTrainingAction::CloseDiscard;
                trainer_manager_->suppressCompletionNotification();
                if (trainer_manager_->canStop()) {
                    trainer_manager_->stopTraining();
                }
            }
            requestApplicationClose();
        });

        cmd::StopSaveAndExit::when([this](const auto&) {
            if (trainer_manager_ &&
                (trainer_manager_->isTrainingActive() ||
                 trainer_manager_
                     ->isCompletionPending())) {
                auto has_path = projectHasPath();
                if (!has_path || !*has_path) {
                    const auto path =
                        gui::SaveProjectFileDialog(
                            "project.licht", loadProjectLocationPreference());
                    if (path.empty()) {
                        abandonSaveAndExitAttempt();
                        return;
                    }
                    armStopSaveAndExit(path);
                    return;
                }
                armStopSaveAndExit();
                return;
            }
            auto has_path = projectHasPath();
            if (has_path && *has_path) {
                lfs::core::events::cmd::SaveAndExit{}
                    .emit();
            } else {
                lfs::core::events::cmd::SaveAsAndExit{}
                    .emit();
            }
        });

        cmd::SetReopenLastProject::when(
            [this, publish_project_error](
                const auto& command) {
                if (!project_lifecycle_) {
                    publish_project_error(
                        "Update Project Settings",
                        "Project lifecycle is unavailable.",
                        gui::error_op::kProjectSettings);
                    return;
                }
                if (auto saved =
                        project_lifecycle_
                            ->setReopenLastProject(
                                command.enabled);
                    !saved) {
                    publish_project_error(
                        "Update Project Settings",
                        saved.error(),
                        gui::error_op::kProjectSettings);
                }
            });

        cmd::SetAutoSaveOnClose::when(
            [this, publish_project_error](
                const auto& command) {
                if (!project_lifecycle_) {
                    publish_project_error(
                        "Update Project Settings",
                        "Project lifecycle is unavailable.",
                        gui::error_op::kProjectSettings);
                    return;
                }
                if (auto saved =
                        project_lifecycle_
                            ->setAutoSaveOnClose(
                                command.enabled);
                    !saved) {
                    publish_project_error(
                        "Update Project Settings",
                        saved.error(),
                        gui::error_op::kProjectSettings);
                }
            });

        cmd::SetEmbedDatasetByDefault::when(
            [this, publish_project_error](const auto& command) {
                if (!project_lifecycle_) {
                    publish_project_error(
                        "Update Project Settings",
                        "Project lifecycle is unavailable.",
                        gui::error_op::kProjectSettings);
                    return;
                }
                if (auto saved = project_lifecycle_->setEmbedDatasetByDefault(
                        command.enabled);
                    !saved) {
                    publish_project_error(
                        "Update Project Settings", saved.error(),
                        gui::error_op::kProjectSettings);
                }
            });

        cmd::SetProjectAutosaveInterval::when(
            [this, publish_project_error](
                const auto& command) {
                if (!project_lifecycle_) {
                    publish_project_error(
                        "Update Project Settings",
                        "Project lifecycle is unavailable.",
                        gui::error_op::kProjectSettings);
                    return;
                }
                if (auto saved =
                        project_lifecycle_
                            ->setAutosaveIntervalSeconds(
                                command.seconds);
                    !saved) {
                    publish_project_error(
                        "Update Project Settings",
                        saved.error(),
                        gui::error_op::kProjectSettings);
                }
            });

        // Undo/Redo commands (require command_history_ which lives here)
        cmd::Undo::when([this](const auto&) { undo(); });
        cmd::Redo::when([this](const auto&) { redo(); });

        // NOTE: ui::RenderSettingsChanged, ui::CameraMove, state::SceneChanged,
        // ui::PointCloudModeChanged are handled by RenderingManager::setupEventHandlers()

        state::CombinedModelBuildReady::when([this](const auto& event) {
            postWork({.run = [this, scene = event.scene] {
                if (scene_manager_ && scene == &scene_manager_->getScene() && rendering_manager_)
                    rendering_manager_->markDirty(DirtyFlag::ALL, lfs::vis::FrameReason::SceneChange);
            }});
        });

        // Window redraw requests on scene/mode changes
        state::SceneChanged::when([this](const auto& event) {
            python::set_scene_mutation_flags(event.mutation_flags);
            python::bump_scene_generation();
            if (project_lifecycle_ && event.document_changed) {
                project_lifecycle_->markSceneMutation(
                    event.mutation_flags);
            }
            wakeMainLoop();
        });

        state::SceneReplacing::when([this](const auto&) {
            scene_capture_jobs_.cancelAll();
            if (auto* const context = window_manager_ ? window_manager_->getGraphicsContext() : nullptr)
                context->cancelSceneCaptureRequest();
        });
        state::SceneCleared::when([this](const auto& event) {
            scene_capture_jobs_.cancelAll();
            if (auto* const context = window_manager_ ? window_manager_->getGraphicsContext() : nullptr)
                context->cancelSceneCaptureRequest();
            const bool undoable_delete =
                scene_manager_ && scene_manager_->isUndoableSceneClearInProgress();
            if (!event.from_history && !undoable_delete)
                resetDepthFilters();
        });

        ui::PointCloudModeChanged::when([this](const auto&) {
            wakeMainLoop();
        });

        ui::AppearanceModelLoaded::when([this](const auto& e) {
            if (rendering_manager_) {
                auto settings = rendering_manager_->getSettings();
                settings.apply_appearance_correction = true;
                settings.ppisp_mode =
                    e.has_controller ? RenderSettings::PPISPMode::AUTO : RenderSettings::PPISPMode::MANUAL;
                rendering_manager_->updateSettings(settings);
            }
        });

        // A ready trainer may come from a checkpoint, whose model knows its own filter.
        const auto sync_viewer_mip_filter = [this]([[maybe_unused]] const bool prefer_model) {
#if LFS_BUILD_TRAINER
            const auto* const trainer = trainer_manager_ ? trainer_manager_->getTrainer() : nullptr;
            if (!rendering_manager_ || !trainer)
                return;
            const auto* const model =
                prefer_model && scene_manager_ ? scene_manager_->getScene().getTrainingModel() : nullptr;
            const bool mip_filter = model ? model->is_antialiased() : trainer->getParams().optimization.mip_filter;
            auto settings = rendering_manager_->getSettings();
            if (settings.mip_filter == mip_filter)
                return;

            settings.mip_filter = mip_filter;
            rendering_manager_->updateSettings(settings);
            LOG_INFO("Synced viewer mip filter with {}: {}", model ? "model" : "training", mip_filter ? "enabled" : "disabled");
#endif
        };

        // Trainer ready signal: reflect restored checkpoint / initialized model metadata.
        internal::TrainerReady::when([sync_viewer_mip_filter](const auto&) {
            sync_viewer_mip_filter(/*prefer_model=*/true);
            internal::TrainingReadyToStart{}.emit();
        });

        // Training started - switch to splat rendering without hijacking scene selection
        state::TrainingStarted::when([this, sync_viewer_mip_filter](const auto&) {
            // Keep the completion handoff metadata-only. Rendering consumes the
            // dirty bit on the next frame; no viewport teardown/re-setup occurs here.
            sync_viewer_mip_filter(/*prefer_model=*/false);
            if (gui_manager_ && trainer_manager_ && trainer_manager_->isTemporalTraining()) {
                auto& sequencer = gui_manager_->sequencerUI();
                sequencer.controller().pause();
                gui_manager_->setSequencerVisible(false);
            }

            ui::PointCloudModeChanged{
                .enabled = false,
                .voxel_size = 0.01f}
                .emit();
        });

        state::TrainingResumed::when([sync_viewer_mip_filter](const auto&) {
            sync_viewer_mip_filter(/*prefer_model=*/false);
        });

        // Training completed - update content type
        state::TrainingCompleted::when([this](const auto& event) {
            handleTrainingCompleted(event);
        });

        // File loading commands
        cmd::LoadConfigFile::when([this](const auto& cmd) {
            handleLoadConfigFile(cmd.path);
        });

        // Signal bridge event handlers
        state::TrainingProgress::when([this](const auto& event) {
            training_progress_publisher_.offer(
                {.iteration = event.iteration,
                 .loss = event.loss,
                 .num_gaussians = static_cast<std::int64_t>(event.num_gaussians)},
                std::chrono::steady_clock::now());
        });

        state::TrainingStarted::when([this](const auto& event) {
            auto& store = app_store();
            lfs::core::reactive::BatchUpdate batch(store.store());
            store.trainer_loaded.set(true);
            store.training_running.set(true);
            store.training_state.set("running");
            store.total_iterations.set(event.total_iterations);
            python::update_trainer_loaded(true, event.total_iterations);
            python::update_training_state(true, "running");
        });

        state::TrainingPaused::when([this](const auto& event) {
            training_progress_publisher_.publishFinal(event.iteration, trainer_manager_->getNumSplats());
            auto& store = app_store();
            lfs::core::reactive::BatchUpdate batch(store.store());
            store.training_running.set(false);
            store.training_state.set("paused");
            python::update_training_state(false, "paused");
        });

        state::TrainingResumed::when([](const auto&) {
            auto& store = app_store();
            lfs::core::reactive::BatchUpdate batch(store.store());
            store.training_running.set(true);
            store.training_state.set("running");
            python::update_training_state(true, "running");
        });

        state::TrainingCompleted::when([this](const auto& event) {
            training_progress_publisher_.publishFinal(event.iteration, trainer_manager_->getNumSplats());
            const char* state = !event.success       ? "error"
                                : event.user_stopped ? "stopped"
                                                     : "completed";
            auto& store = app_store();
            lfs::core::reactive::BatchUpdate batch(store.store());
            store.training_running.set(false);
            store.training_state.set(state);
            python::update_training_state(false, state);
        });

        internal::TrainerReady::when([this](const auto&) {
            auto& store = app_store();
            lfs::core::reactive::BatchUpdate batch(store.store());
            store.trainer_loaded.set(true);
            store.training_running.set(false);
            store.training_state.set("ready");
            store.total_iterations.set(trainer_manager_->getTotalIterations());
            store.iteration.set(trainer_manager_->getCurrentIteration());
            store.loss.set(trainer_manager_->getCurrentLoss());
            store.num_gaussians.set(
                static_cast<std::int64_t>(trainer_manager_->getNumSplats()));
            if (const auto last =
                    trainer_manager_->getLastEvaluationMetrics()) {
                store.eval_psnr.set(last->psnr);
                store.eval_ssim.set(last->ssim);
                store.eval_lpips.set(last->lpips);
            }
            python::update_trainer_loaded(true, trainer_manager_->getTotalIterations(),
                                          trainer_manager_->getCurrentIteration());
            python::update_training_state(false, "ready");
        });

        state::EvaluationCompleted::when([](const auto& event) {
            auto& store = app_store();
            lfs::core::reactive::BatchUpdate batch(store.store());
            store.eval_psnr.set(event.psnr);
            store.eval_ssim.set(event.ssim);
            store.eval_lpips.set(event.lpips);
        });

        state::SceneLoaded::when([](const auto& event) {
            app_store().scene_generation.set(python::get_scene_generation());
            const std::string path_utf8 = core::path_to_utf8(event.path);
            python::update_scene(true, path_utf8.c_str());
        });

        state::SceneCleared::when([](const auto&) {
            app_store().scene_generation.set(python::get_scene_generation());
            python::update_scene(false, "");
        });
    }

    bool VisualizerImpl::initialize() {
        if (fully_initialized_) {
            LOG_TRACE("Already fully initialized");
            return true;
        }

        // Initialize window first and ensure it has proper size
        if (!window_initialized_) {
            {
                LOG_TIMER("startup.window_manager.init"); // wraps Vulkan instance/device/swapchain bring-up
                const bool vr_wanted = UserPreferences::instance().vrPreferences().enabled;
                if (vr_wanted && !vr_->prepare())
                    LOG_WARN("VR unavailable: {}", vr_->statusDetail());
                // Without a headset yet, the device is still made fit to join one later.
                const auto* vr_hooks = vr_->available() ? vr_->deviceHooks()
                                       : vr_wanted      ? vr::OpenXrService::lateJoinHooks()
                                                        : nullptr;
                if (!window_manager_->init(vr_hooks)) {
                    startup_error_ = window_manager_->lastError().empty()
                                         ? "Failed to initialize the window or graphics context."
                                         : window_manager_->lastError();
                    return false;
                }
                if (vr_hooks && !window_manager_->deviceHooksError().empty())
                    vr_->setUnavailable(window_manager_->deviceHooksError());
                publishVrState();
            }
            window_initialized_ = true;
            auto* graphics = window_manager_->getGraphicsContext();
            auto allocator = graphics->splatTensorAllocator();
            std::atomic_store(&point_cloud_updates_, std::make_shared<PointCloudUpdateManager>(
                                                         preparePointCloudUpdate(std::move(allocator)), [this] { wakeMainLoop(); }, true));

            window_manager_->pollEvents();
            window_manager_->updateWindowSize();

            getViewport().windowSize = window_manager_->getWindowSize();
            getViewport().frameBufferSize = window_manager_->getFramebufferSize();

            if (getViewport().windowSize.x <= 0 || getViewport().windowSize.y <= 0) {
                LOG_WARN("Window manager returned invalid size, using options fallback: {}x{}",
                         options_.width, options_.height);
                getViewport().windowSize = glm::ivec2(options_.width, options_.height);
                getViewport().frameBufferSize = glm::ivec2(options_.width, options_.height);
            }

            LOG_DEBUG("Window initialized with actual size: {}x{}",
                      getViewport().windowSize.x, getViewport().windowSize.y);
        }

        // Initialize GUI systems.
        if (!gui_initialized_) {
            LOG_TIMER("startup.gui_manager.init");
            gui_manager_->init();
            gui_initialized_ = true;
        }

        // The native window is created hidden so Vulkan can bring up its
        // surface and bootstrap frame. It is safe to expose it now: DPI and
        // persisted window state were resolved by WindowManager::init(), and
        // the GUI manager has installed its focus/input state. Python UI
        // registration is deliberately below this point so the first visible
        // frame is not held up by interpreter startup.
        {
            LOG_TIMER("startup.window.showWindow");
            window_manager_->showWindow();
        }
        // InputController requires the GUI focus state to be initialized.
        if (!input_controller_) {
            input_controller_ = std::make_unique<InputController>(
                window_manager_->getWindow(), *this);
            input_controller_->setViewer(this);
            input_controller_->initialize();
            input_controller_->setTrackpadPreferences(loadTrackpadPreferences());
            window_manager_->setInputController(input_controller_.get());
            python::set_keymap_bindings(&input_controller_->getBindings());
            callback_cleanup_.add([] { python::set_keymap_bindings(nullptr); });
        }

        // Initialize tools AFTER rendering is initialized
        if (!tools_initialized_) {
            initializeTools();
        }

        setupViewContextBridge();

        if (scene_manager_)
            scene_manager_->initSelectionService();

        if (lfs::core::getPythonModuleDir().empty()) {
            LOG_WARN("Python module not found next to executable; skipping Python init");
        } else {
            {
                LOG_TIMER("startup.python.ensure_initialized");
                (void)python::ensure_initialized();
            }
            {
                LOG_TIMER("startup.python.builtin_ui_registered");
                python::ensure_builtin_ui_registered();
            }
        }
        fully_initialized_ = true;
        openStartupProjectIfNeeded();
        return true;
    }

    void VisualizerImpl::openStartupProjectIfNeeded() {
        if (startup_project_open_attempted_ || (options_.startup_project && isPreparingStartupGpu()))
            return;
        startup_project_open_attempted_ = true;
        if (project_lifecycle_)
            project_lifecycle_->openStartupProject(options_.startup_project, true);
    }

    bool VisualizerImpl::isPreparingStartupGpu() const {
        return startup_phase_ == StartupPhase::WaitingForFirstPresent || startup_phase_ == StartupPhase::PreparingGpu;
    }

    bool VisualizerImpl::isPreparingTrainingPreview() const {
        return trainingPreviewDeferred() || startup_phase_ == StartupPhase::RestoringCheckpoint;
    }

    bool VisualizerImpl::startupLoadPending() const {
        return startup_phase_ != StartupPhase::Ready;
    }

    bool VisualizerImpl::startupBlocksInput() const {
        if (isPreparingStartupGpu() && !options_.deferred_startup->block_input_during_gpu_preparation) {
            return options_.startup_project || pending_startup_camera_import_ || pending_startup_checkpoint_ ||
                   !pending_view_paths_.empty() || !pending_dataset_path_.empty() || !pending_slam_capture_path_.empty();
        }
        return startupLoadPending();
    }

    void VisualizerImpl::startStartupGpuPreparation() {
        if (startup_phase_ != StartupPhase::WaitingForFirstPresent)
            return;
        startup_phase_ = StartupPhase::PreparingGpu;
        if (options_.deferred_startup->prepare_gpu)
            options_.deferred_startup->prepare_gpu();
        if (rendering_manager_) {
            rendering_manager_->frameDemandLedger().request(FrameRequest{
                .reason = FrameReason::Startup,
                .scope = FrameScope::Gui,
                .detail = "cuda_warmup_started"});
        }
        wakeMainLoop();
    }

    void VisualizerImpl::syncStartupGpuProgress() {
        std::optional<GpuProgress> progress;
        if (startup_phase_ == StartupPhase::PreparingGpu && options_.deferred_startup->gpu_progress)
            progress = options_.deferred_startup->gpu_progress();
        if (progress == startup_gpu_progress_)
            return;
        startup_gpu_progress_ = progress;
        if (gui_manager_)
            gui_manager_->setStartupGpuProgress(progress);
        if (rendering_manager_) {
            rendering_manager_->frameDemandLedger().request(FrameRequest{
                .reason = FrameReason::Startup,
                .scope = FrameScope::Gui,
                .detail = "gpu_kernel_progress"});
        }
    }

    void VisualizerImpl::advanceStartupLoad() {
        if (startup_phase_ == StartupPhase::WaitingForFirstPresent) {
            const auto now = std::chrono::steady_clock::now();
            if (startup_first_present_deadline_ == std::chrono::steady_clock::time_point{})
                startup_first_present_deadline_ = now + std::chrono::seconds(1);
            const auto flags = window_manager_->getWindow() ? SDL_GetWindowFlags(window_manager_->getWindow()) : 0;
            if ((flags & (SDL_WINDOW_HIDDEN | SDL_WINDOW_MINIMIZED)) != 0 || now >= startup_first_present_deadline_)
                startStartupGpuPreparation();
        }
        const auto fail_startup = [this](std::string reason = {}) {
            if (!reason.empty() && startup_error_.empty())
                startup_error_ = std::move(reason);
            startup_phase_ = StartupPhase::Failed;
            if (options_.deferred_startup->on_finished)
                options_.deferred_startup->on_finished(false);
            window_manager_->requestClose();
            wakeMainLoop();
        };
        if (startup_phase_ == StartupPhase::PreparingGpu) {
            using GpuStatus = ViewerOptions::DeferredStartup::GpuStatus;
            const auto gpu_status = options_.deferred_startup->gpu_status
                                        ? options_.deferred_startup->gpu_status()
                                        : GpuStatus::Ready;
            switch (gpu_status) {
            case GpuStatus::Pending:
                return;
            case GpuStatus::Ready:
                startup_phase_ = StartupPhase::LoadingScene;
                break;
            case GpuStatus::Failed:
                fail_startup();
                return;
            }
        }
        if (startup_phase_ == StartupPhase::RestoringCheckpoint) {
            auto result = data_loader_->pollStartupCheckpoint(
                !project_lifecycle_ || project_lifecycle_->isBlankUntitledSession());
            if (!result)
                return;
            if (!*result) {
                const std::string detail = lfs::format_for_developer(result->error());
                LOG_ERROR("Failed to load checkpoint: {}", detail);
                fail_startup("Failed to load startup checkpoint: " + detail);
                return;
            }
            clearPendingStartupScenePaths();
            startup_phase_ = StartupPhase::LoadingScene;
        }
        if (startup_phase_ != StartupPhase::LoadingScene)
            return;

        openStartupProjectIfNeeded();
        if (const auto path = std::exchange(pending_startup_checkpoint_, std::nullopt)) {
            LOG_INFO("Loading checkpoint: {}", lfs::core::path_to_utf8(*path));
            try {
                data_loader_->startStartupCheckpoint(*path);
                startup_phase_ = StartupPhase::RestoringCheckpoint;
            } catch (const std::exception& e) {
                LOG_ERROR("Could not queue startup checkpoint restore: {}", e.what());
                fail_startup();
            }
            return;
        }
        if (const auto path = std::exchange(pending_startup_camera_import_, std::nullopt)) {
            LOG_INFO("Importing COLMAP cameras: {}", lfs::core::path_to_utf8(*path));
            lfs::core::events::cmd::ImportColmapCameras{.sparse_path = *path}.emit();
        }
    }

    void VisualizerImpl::finishStartupLoad() {
        if (startup_phase_ != StartupPhase::LoadingScene || pending_startup_camera_import_ || pending_startup_checkpoint_ ||
            !pending_view_paths_.empty() || !pending_dataset_path_.empty() || !pending_slam_capture_path_.empty())
            return;

        startup_phase_ = StartupPhase::Ready;
        if (project_lifecycle_)
            project_lifecycle_->runStartupRecoveryScan();
        if (options_.deferred_startup->on_finished)
            options_.deferred_startup->on_finished(true);
        wakeMainLoop();
    }

    void VisualizerImpl::update() {
        const auto update_started_at = std::chrono::steady_clock::now();
        const bool preload_running_at_start = python::is_plugin_preload_running();
        window_manager_->updateWindowSize();

        const auto previous_startup_phase = startup_phase_;
        advanceStartupLoad();
        if (startup_phase_ == StartupPhase::Failed)
            return;
        if (options_.deferred_startup)
            syncStartupGpuProgress();
        const bool startup_scene_ready =
            (startup_phase_ == StartupPhase::Ready && gui_frame_rendered_) || startup_phase_ == StartupPhase::LoadingScene;

        // Completion and allocation validation must also run while minimized.
        if (gui_manager_ && gui_manager_->asyncTasks().hasPendingMainThreadCompletions())
            gui_manager_->asyncTasks().pollImportCompletion();

        if (scene_manager_)
            scene_manager_->syncLearnedSkyboxNode();

        // Shader compiles and publications wake the loop without input.
        rendering_manager_->syncCustomPrograms();

        motion_only_wake_skipped_ =
            !vr_active_ && previous_startup_phase == startup_phase_ && isMotionOnlyWake();
        if (motion_only_wake_skipped_)
            return;

        if (pipeline_cache_flush_due_ && update_started_at >= *pipeline_cache_flush_due_) {
            pipeline_cache_flush_due_.reset();
            if (auto* const context = window_manager_->getGraphicsContext();
                context && context->terminalState() == RendererTerminalState::Running)
                context->flushPipelineCache();
        }

        if (fully_initialized_ && gui_frame_rendered_ && !startupLoadPending() &&
            !startup_plugin_preload_started_) {
            startup_plugin_preload_started_ = true;
            LOG_TIMER("startup.python.preload_plugins_async");
            python::preload_user_plugins_async();
        }

        const auto plugin_load_status = python::get_startup_plugin_load_status();
        if (gui_manager_ &&
            plugin_load_status.revision != startup_plugin_load_status_revision_) {
            const bool plugin_load_started = plugin_load_status.state != "not_started";
            gui_manager_->setStartupPluginLoadState(
                plugin_load_started,
                plugin_load_status.active,
                plugin_load_status.progress,
                plugin_load_status.detail);
            assert(!plugin_load_started || !gui_manager_->isStartupBlockingInput());
            startup_plugin_load_status_revision_ = plugin_load_status.revision;
            if (!plugin_load_status.active) {
                MainLoop::installInterruptHandlers();
            }
        }
        if (startup_plugin_preload_started_ &&
            !gui_panels_ready_emitted_ &&
            project::
                pluginPreloadTerminalForGuiPanels(
                    startup_plugin_preload_started_,
                    plugin_load_status.state)) {
            MainLoop::installInterruptHandlers();
            gui_panels_ready_emitted_ = true;
            internal::GuiPanelsReady{
                .registration_revision =
                    gui::PanelRegistry::instance()
                        .registration_revision()}
                .emit();
        }

        if (auto updates = std::atomic_load(&point_cloud_updates_)) {
            updates->resolveQueued([this](PointCloudUpdateTarget& target, PointCloudUpdateInput& input) {
                auto& scene = getScene();
                if (target.scene != &scene || target.scene_epoch != scene.pointCloudUpdateEpoch() ||
                    target.scene_generation != target.scene_epoch->load(std::memory_order_acquire))
                    throw std::runtime_error("Scene changed before point-cloud preparation");
                const auto* node = scene.getNodeByUuid(target.uuid);
                if (!node || node->type != core::NodeType::POINTCLOUD || node->point_cloud_revision != target.revision ||
                    target.revision->load() != target.expected_revision)
                    throw std::runtime_error("Point-cloud target was removed or replaced");
                target.render_generation = scene.renderGeneration();
                input.transform = scene.getWorldTransform(node->id);
                input.target_visible = scene.isNodeEffectivelyVisible(node->id);
                for (const auto* other : scene.getNodes()) {
                    if (other->uuid == target.uuid) {
                        input.target_index = input.companions.size();
                        continue;
                    }
                    if (other->type != core::NodeType::POINTCLOUD ||
                        !scene.isNodeEffectivelyVisible(other->id))
                        continue;
                    auto cloud = other->evaluated_point_cloud ? other->evaluated_point_cloud : other->point_cloud;
                    if (cloud && cloud->size() > 0)
                        input.companions.push_back({std::move(cloud), scene.getWorldTransform(other->id)});
                }
            });
            updates->publishReady([this](const PointCloudUpdateTarget& target,
                                         const PointCloudUpdateManager::Prepared& prepared,
                                         core::Scene::PointCloudRetirement& retired) {
                auto& scene = getScene();
                if (target.scene != &scene || target.scene_epoch != scene.pointCloudUpdateEpoch() ||
                    target.scene_generation != target.scene_epoch->load(std::memory_order_acquire))
                    throw std::runtime_error("Scene changed before point-cloud publication");
                auto* node = scene.getNodeByUuid(target.uuid);
                if (!node || node->type != core::NodeType::POINTCLOUD ||
                    node->point_cloud_revision != target.revision ||
                    target.revision->load(std::memory_order_acquire) != target.expected_revision ||
                    (prepared.merged && scene.renderGeneration() != target.render_generation))
                    throw std::runtime_error("Point-cloud target was removed or replaced");
                if (trainer_manager_ && trainer_manager_->isTrainingActive())
                    throw std::runtime_error("Cannot replace a point cloud during active training");
                retired = scene.publishNodePointCloud(target.uuid, prepared.cloud, prepared.centroid, prepared.merged);
            });
        }

        // Process MCP work queue
        {
            std::vector<WorkItem> work;
            {
                std::lock_guard lock(work_queue_mutex_);
                work.swap(work_queue_);
            }
            runPostedWork(work, "viewer", viewer_thread_id_);
        }
        if (project_lifecycle_) {
            project_lifecycle_
                ->updateMaintenance();
        }

        if (gui_manager_) {
            const auto& size = gui_manager_->getViewportSize();
            getViewport().windowSize = {static_cast<int>(size.x), static_cast<int>(size.y)};
        } else {
            getViewport().windowSize = window_manager_->getWindowSize();
        }
        getViewport().frameBufferSize = window_manager_->getFramebufferSize();

        updateVrSession();

        // Update editor context state from scene/trainer
        editor_context_.update(scene_manager_.get(), trainer_manager_.get());
        if (trainer_manager_)
            trainer_manager_->syncCropBox();

        if (const auto& viewport = getViewport();
            scene_manager_ && rendering_manager_ && viewport.windowSize.y > 0) {
            // Select tiles for the view's actual projection: orthographic zoom and the
            // all-around equirectangular image change what each tile's error looks like.
            // Every 3D view draws the same streamed model; the active camera picks the
            // detail, and with other views visible nothing is culled to its frustum.
            const auto view = rendering_manager_->settingsForView(rendering_manager_->activeViewId()).view();
            const std::size_t visible_views =
                gui_manager_ ? gui_manager_->visibleViews().size() : screen_service_.screen().views().size();
            scene_manager_->updateTileStreams(
                {.view = viewport.getViewMatrix(),
                 .projection = lfs::rendering::createProjectionMatrixFromFocal(
                     viewport.windowSize, view.focal_length_mm, view.orthographic, view.ortho_scale),
                 .viewport_height = static_cast<float>(viewport.windowSize.y),
                 .vfov_radians = lfs::rendering::focalLengthToVFovRad(view.focal_length_mm),
                 .orthographic = view.orthographic,
                 .ortho_scale = view.ortho_scale,
                 .equirectangular = view.equirectangular,
                 .cull = visible_views <= 1},
                [this] { wakeMainLoop(); });
        }

        if (pending_training_completion_refresh_frames_ > 0 &&
            (!trainer_manager_ || !trainer_manager_->isTrainingActive())) {
            --pending_training_completion_refresh_frames_;
            if (rendering_manager_) {
                rendering_manager_->markDirty(DirtyFlag::ALL, lfs::vis::FrameReason::PythonFrameCallback);
            }
            wakeMainLoop();
        }

        if (tool_context_ && !vr_active_) {
            const bool model_alignment = rendering_manager_ && op::modelAlignmentSession();
            if (!model_alignment && selection_tool_ && selection_tool_->isEnabled())
                selection_tool_->update(*tool_context_);
            if (align_tool_ && (align_tool_->isEnabled() || model_alignment))
                align_tool_->update(*tool_context_);
            if (!model_alignment && scale_distance_tool_ && scale_distance_tool_->isEnabled())
                scale_distance_tool_->update(*tool_context_);
        }

        if (!startup_scene_ready) {
            // Wait for the first GUI frame, GPU preparation and any preceding CLI load.
        } else if (!pending_view_paths_.empty()) {
            auto paths = std::exchange(pending_view_paths_, {});
            LOG_INFO("Loading {} splat file(s)", paths.size());
            if (const auto result = data_loader_->loadSplatFiles(paths); !result) {
                LOG_ERROR("Failed to load startup splat batch: {}", result.error());
            }
        } else if (!pending_slam_capture_path_.empty() && !python::is_plugin_preload_blocking_python()) {
            auto path = std::exchange(pending_slam_capture_path_, {});
            auto calibration_path = std::exchange(pending_slam_calibration_path_, {});
            auto output_path = std::exchange(pending_slam_output_path_, {});
            const bool auto_start = std::exchange(pending_slam_auto_start_, false);
            LOG_INFO("Opening SLAM capture in Camera Tracking: {} (auto_start={})",
                     lfs::core::path_to_utf8(path), auto_start);
            if (!python::open_slam_capture(std::vector<std::filesystem::path>{path}, auto_start, output_path, calibration_path)) {
                LOG_ERROR("Failed to open SLAM capture in Camera Tracking: {}", lfs::core::path_to_utf8(path));
            }
        } else if (!pending_dataset_path_.empty()) {
            auto path = std::exchange(pending_dataset_path_, {});
            const auto& params = data_loader_->getParameters();
            cmd::LoadFile{
                .path = path,
                .is_dataset = true,
                .output_path = params.dataset.output_path,
                .init_path = params.init_path.value_or(std::string{}),
                .add_splat_paths = params.add_splat_paths,
                .add_splat_freeze = params.add_splat_freeze,
                .freeze_lr_scale = params.freeze_lr_scale,
                .exclude_frozen_add_splats_from_export = params.exclude_frozen_add_splats_from_export,
                .centralize_dataset = params.dataset.centralize_dataset,
            }
                .emit();
        }

        finishStartupLoad();

        // Auto-start training if --train flag was passed
        if (pending_auto_train_ && startup_scene_ready && trainer_manager_ && trainer_manager_->canStart()) {
            pending_auto_train_ = false;
            LOG_INFO("Auto-starting training (--train flag)");
            cmd::StartTraining{}.emit();
        }

        const bool preload_running_at_end = python::is_plugin_preload_running();
        // The transition update can also consume pending startup assets (for example,
        // a --view PLY) after it starts the worker. Sample only steady-state preload
        // updates so unrelated startup I/O is not attributed to plugin loading.
        if (preload_running_at_start) {
            plugin_preload_timing_active_ = true;
            plugin_preload_max_update_stall_ = std::max(
                plugin_preload_max_update_stall_,
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - update_started_at));
        }
        if (plugin_preload_timing_active_ && !preload_running_at_end) {
            const double max_stall_ms =
                std::chrono::duration<double, std::milli>(
                    plugin_preload_max_update_stall_)
                    .count();
            LOG_DEBUG("Plugin preload frame budget: max VisualizerImpl::update stall {:.3f} ms",
                      max_stall_ms);
            plugin_preload_timing_active_ = false;
        }
    }

    void VisualizerImpl::processRenderWorkQueue() {
        std::vector<WorkItem> render_work;
        {
            std::lock_guard lock(work_queue_mutex_);
            render_work.swap(render_work_queue_);
        }
        if (render_work.empty())
            return;

        if (frame_state_.state() == FrameStateMachine::State::RendererDead) {
            cancelRemainingWork(render_work, 0, "render", viewer_thread_id_);
            return;
        }
        processing_render_work_ = true;
        runPostedWork(render_work, "render", viewer_thread_id_);
        processing_render_work_ = false;
    }

    bool VisualizerImpl::hasPendingRenderWork() const {
        std::lock_guard lock(work_queue_mutex_);
        return !render_work_queue_.empty();
    }

    bool VisualizerImpl::hasPendingWork() const {
        if (scene_capture_jobs_.hasPending())
            return true;
        std::lock_guard lock(work_queue_mutex_);
        const auto updates = std::atomic_load(&point_cloud_updates_);
        return !work_queue_.empty() || (updates && updates->hasReady());
    }

    bool VisualizerImpl::isMotionOnlyWake() const {
        if (!window_manager_ || !gui_manager_ ||
            python::is_plugin_preload_running() || !has_last_frame_demand_ ||
            last_frame_demand_.needsContinuousLoop() || hasPendingWork() ||
            hasPendingRenderWork() || app_store().store().has_dirty() ||
            python::has_redraw_request())
            return false;

        // pollDirtyState() does not consume the dirty mask. Checking it before
        // the shortcut prevents a scene/model change arriving between frames
        // from being skipped on every subsequent mouse-only wake.
        if (rendering_manager_ && rendering_manager_->pollDirtyState())
            return false;

        if (gui_manager_->needsAnimationFrame() ||
            gui_manager_->secondsUntilTooltipReveal())
            return false;

        const auto& input = window_manager_->frameInput();
        if (!input.had_event || !input.mouse_moved || input.window_event ||
            input.mouse_wheel != 0.0f || input.mouse_down[0] || input.mouse_down[1] ||
            input.mouse_down[2] || !input.mouse_button_events.empty() ||
            !input.keys_pressed.empty() || !input.input_events.empty())
            return false;

        return !gui_manager_->passiveMouseMoveNeedsRender(input.mouse_x, input.mouse_y);
    }

    bool VisualizerImpl::inputFrameRequestsRender() const {
        if (!window_manager_)
            return false;

        const auto& input = window_manager_->frameInput();
        if (!input.had_event)
            return false;
        if (input.window_event)
            return true;

        const bool mouse_button_event = input.mouse_clicked[0] || input.mouse_clicked[1] ||
                                        input.mouse_clicked[2] || input.mouse_released[0] ||
                                        input.mouse_released[1] || input.mouse_released[2];
        const bool keyboard_event = !input.keys_pressed.empty() ||
                                    !input.input_events.empty();
        if (mouse_button_event || keyboard_event || input.mouse_wheel != 0.0f)
            return true;

        if (!input.mouse_moved)
            return false;

        if (input.mouse_down[0] || input.mouse_down[1] || input.mouse_down[2])
            return true;

        if (gui_manager_ && gui_manager_->passiveMouseMoveNeedsRender(input.mouse_x, input.mouse_y)) {
            return true;
        }

        if (selection_tool_ && selection_tool_->isEnabled() && gui_manager_ &&
            gui_manager_->isPositionInViewport(input.mouse_x, input.mouse_y)) {
            return gui_manager_->selectionCursorNeedsRender(input.mouse_x, input.mouse_y);
        }

        const auto targets = window_manager_->inputRouter().pointerTargets(input.mouse_x, input.mouse_y);
        const bool targets_gui = targets.hover_target == input::InputTarget::Gui ||
                                 targets.pointer_target == input::InputTarget::Gui;
        if (!targets_gui)
            return false;

        return !gui_manager_;
    }

    VisualizerImpl::FrameDemand VisualizerImpl::collectFrameDemand(const bool viewport_export_locked,
                                                                   const bool drained_store_dirty) {
        FrameDemand demand;
        demand.viewport_export_locked = viewport_export_locked;
        const bool defer_training_preview = isPreparingTrainingPreview();
        demand.scene_dirty = (!defer_training_preview && rendering_manager_ && rendering_manager_->pollDirtyState()) ||
                             (vr_active_ && vr_->mirror().rendered);
        demand.continuous_input = input_controller_ && input_controller_->needsCameraAnimationFrame();
        const bool plugin_preload_running = python::is_plugin_preload_running();
        const bool scene_playback_active = gui_manager_ &&
                                           gui_manager_->sequencerUI().controller().isPlaying();
        demand.python_animation = !plugin_preload_running &&
                                  (python::has_frame_callback() ||
                                   (scene_playback_active && python::has_scene_time_callback()));
        demand.python_overlay = !plugin_preload_running && python::has_viewport_draw_handlers();
        demand.python_redraw = python::consume_redraw_request();
        demand.gui_animation = (gui_manager_ && gui_manager_->needsAnimationFrame()) || plugin_preload_running;
        if (rendering_manager_) {
            auto& ledger = rendering_manager_->frameDemandLedger();
            if (demand.gui_animation && !gui_animation_demand_.active()) {
                gui_animation_demand_ = ledger.hold(
                    FrameReason::GuiAnimation, FrameScope::Gui, 0, 0, [this] {
                        return (gui_manager_ && gui_manager_->needsAnimationFrame()) ||
                               python::is_plugin_preload_running();
                    },
                    "visible_gui_animation");
            } else if (!demand.gui_animation) {
                gui_animation_demand_.release();
            }
            if (demand.python_animation && !python_animation_demand_.active()) {
                python_animation_demand_ = ledger.hold(
                    FrameReason::PythonFrameCallback, FrameScope::All, 1, DirtyFlag::ALL,
                    [this] {
                        const bool playing = gui_manager_ &&
                                             gui_manager_->sequencerUI().controller().isPlaying();
                        return python::has_frame_callback() ||
                               (playing && python::has_scene_time_callback());
                    },
                    python::has_frame_callback() ? "python_frame_callback"
                                                 : "python_scene_time_callback");
            } else if (!demand.python_animation) {
                python_animation_demand_.release();
            }
        }
        demand.input_event = inputFrameRequestsRender();
        demand.render_work = hasPendingRenderWork();
        demand.store_dirty = drained_store_dirty || app_store().store().has_dirty();
        if (auto* graphics_context = window_manager_ ? window_manager_->getGraphicsContext() : nullptr) {
            demand.swapchain_resize_pending = graphics_context->hasPendingResize();
            demand.swapchain_resize_ready = demand.swapchain_resize_pending &&
                                            graphics_context->pendingResizeReady();
        }
#if defined(__linux__)
        if (window_manager_) {
            demand.window_resize_paint_pending =
                window_manager_->hasRecentWindowSizeChange(kWindowResizePaintDemandWindow);
        }
#endif
        demand.viewport_resize_deferring = rendering_manager_ &&
                                           rendering_manager_->isViewportResizeDeferring();
        demand.viewport_resize_settle_ready = rendering_manager_ &&
                                              rendering_manager_->viewportResizeSettleReady();
        return demand;
    }

    double VisualizerImpl::displayFrameInterval() const {
        const auto now = std::chrono::steady_clock::now();
        if (display_refresh_queried_at_ != std::chrono::steady_clock::time_point{} &&
            now - display_refresh_queried_at_ < std::chrono::seconds(1))
            return gui_animation_frame_interval_;

        display_refresh_queried_at_ = now;
        float refresh_rate = 60.0f;
        if (window_manager_ && window_manager_->getWindow()) {
            const SDL_DisplayID display_id = SDL_GetDisplayForWindow(window_manager_->getWindow());
            if (const SDL_DisplayMode* const mode = SDL_GetCurrentDisplayMode(display_id);
                mode && std::isfinite(mode->refresh_rate) && mode->refresh_rate > 0.0f)
                refresh_rate = mode->refresh_rate;
        }
        refresh_rate = std::clamp(refresh_rate, 30.0f, 240.0f);
        gui_animation_frame_interval_ = 1.0 / static_cast<double>(refresh_rate);
        if (rendering_manager_) {
            rendering_manager_->frameDemandLedger().setDisplayInterval(
                std::chrono::duration_cast<FrameClock::duration>(
                    std::chrono::duration<double>(gui_animation_frame_interval_)));
        }
        return gui_animation_frame_interval_;
    }

    void VisualizerImpl::waitForNextEvent(const bool /*is_training*/, const bool continuous_animation) {
        if (!window_manager_)
            return;
        if (vr_active_ && vr_->running()) {
            // xrWaitFrame paces the headset; desktop deadlines would cap it at the monitor rate.
            window_manager_->pollEvents();
            return;
        }

        std::optional<double> wait_seconds;
        std::string timeout_source = "event";
        const auto consider_timeout = [&wait_seconds, &timeout_source](
                                          const double candidate,
                                          const char* source) {
            if (std::isfinite(candidate) && candidate >= 0.0 &&
                (!wait_seconds || candidate < *wait_seconds)) {
                wait_seconds = candidate;
                timeout_source = source;
            }
        };
        // A wake for posted work can be consumed while a frame is paced.
        if (hasPendingWork())
            consider_timeout(0.0, "viewer_work");
        if (startup_phase_ == StartupPhase::WaitingForFirstPresent)
            consider_timeout(std::max(0.0, std::chrono::duration<double>(
                                               startup_first_present_deadline_ - std::chrono::steady_clock::now())
                                               .count()),
                             "startup_first_present");
        if (startup_phase_ == StartupPhase::RestoringCheckpoint) {
            const auto restore = jobs().active(JobType::StartupCheckpointRestore);
            if (restore && restore->status == JobStatus::CompletionPending)
                consider_timeout(0.0, "startup_checkpoint_completion");
        }
        if (continuous_animation) {
            const double elapsed = std::chrono::duration<double>(
                                       std::chrono::high_resolution_clock::now() - last_frame_time_)
                                       .count();
            consider_timeout(std::max(0.0, displayFrameInterval() - elapsed),
                             "animation_cadence");
        }
        if (rendering_manager_) {
            if (const auto deadline = rendering_manager_->fpsIdleDeadline())
                consider_timeout(secondsUntilFrameDeadline(*deadline, FrameClock::now()), "fps_idle");
            if (const auto deadline = rendering_manager_->frameDemandLedger().nextDeadline(
                    std::chrono::steady_clock::now())) {
                consider_timeout(secondsUntilFrameDeadline(*deadline, std::chrono::steady_clock::now()),
                                 "frame_ledger");
            }
        }
        if (rendering_manager_ && rendering_manager_->hasPendingViewportResizeSettle()) {
            const double settle_wait = rendering_manager_->secondsUntilViewportResizeSettleReady();
            consider_timeout(std::max(kResizeSettleMinWaitSeconds, settle_wait), "resize_settle");
        }
        if (vr_active_)
            consider_timeout(kVrSessionPollSeconds, "vr_session");
        if (rendering_manager_) {
            const double settle_wait = rendering_manager_->secondsUntilCameraSettle();
            if (std::isfinite(settle_wait))
                consider_timeout(std::max(kScheduledRedrawMinWaitSeconds, settle_wait), "camera_settle");
        }
        const bool defer_training_preview = isPreparingTrainingPreview();
        const bool poll_arena_retry = !defer_training_preview && rendering_manager_ &&
                                      rendering_manager_->hasParkedArenaRetry();
        // The window manager ends a wait early for its own work, such as a due swapchain
        // resize, without reporting an event. One frame per display interval picks that up.
        if (poll_arena_retry)
            consider_timeout(displayFrameInterval(), "arena_retry");
        if (defer_training_preview) {
            consider_timeout(0.1, "training_preparation");
        } else if (rendering_manager_ && trainer_manager_ && trainer_manager_->isRunning()) {
            consider_timeout(std::max(kScheduledRedrawMinWaitSeconds,
                                      rendering_manager_->secondsUntilTrainingRefresh()),
                             "training_refresh");
        }
        if (rendering_manager_ && !defer_training_preview && !isPreparingStartupGpu()) {
            const double scratch_wait = rendering_manager_->secondsUntilVksplatScratchRelease();
            if (std::isfinite(scratch_wait))
                consider_timeout(scratch_wait, "scratch_release");
        }
        if (const auto progress_wait =
                training_progress_publisher_.secondsUntilDue(std::chrono::steady_clock::now()))
            consider_timeout(std::max(kScheduledRedrawMinWaitSeconds, *progress_wait),
                             "training_progress");

        // Wake exactly when a pending tooltip is due so the reveal costs a single
        // frame instead of rendering continuously through the hover delay.
        // Also min against RmlUi scheduled-update deadlines (CSS transitions, timers)
        // so finite-delay panels wake on time without gui_animation spin.
        if (gui_manager_) {
            if (const auto tooltip_wait = gui_manager_->secondsUntilTooltipReveal())
                consider_timeout(std::max(kTooltipRevealMinWaitSeconds, *tooltip_wait),
                                 "tooltip_reveal");
            const char* gui_source = nullptr;
            const auto anim_wait = gui_manager_->secondsUntilNextAnimationFrame(&gui_source);
            const std::string gui_timeout_source = gui_source ? std::format("gui.{}", gui_source)
                                                              : "gui_animation";
            if (anim_wait)
                consider_timeout(std::max(kGuiScheduledUpdateMinWaitSeconds, *anim_wait),
                                 gui_timeout_source.c_str());
        }

        // Wake no later than a Python-scheduled redraw deadline (paced overlay animation).
        if (const auto redraw_wait = python::seconds_until_scheduled_redraw())
            consider_timeout(std::max(kScheduledRedrawMinWaitSeconds, *redraw_wait),
                             "python_scheduled_redraw");

        if (pipeline_cache_flush_due_) {
            const double flush_wait = std::chrono::duration<double>(
                                          *pipeline_cache_flush_due_ - std::chrono::steady_clock::now())
                                          .count();
            consider_timeout(std::max(kScheduledRedrawMinWaitSeconds, flush_wait), "pipeline_cache");
        }

        if (poll_arena_retry) {
            // Poll only the arena here. A frame starts once it is ready or another wake is due.
            const auto wait_started = std::chrono::steady_clock::now();
            const bool was_closing = window_manager_->shouldClose();
            double remaining = *wait_seconds;
            do {
                window_manager_->waitEvents(std::min(kArenaRetryWaitStepSeconds, remaining));
                if (window_manager_->frameInput().had_event || hasPendingWork() ||
                    (!was_closing && window_manager_->shouldClose()))
                    break;
                rendering_manager_->pollParkedArenaRetry();
                if (!rendering_manager_->hasParkedArenaRetry()) {
                    timeout_source = kArenaReadyWake;
                    break;
                }
                remaining = *wait_seconds -
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - wait_started).count();
            } while (remaining > 0.0);
        } else {
            window_manager_->waitEvents(wait_seconds);
        }
        last_wake_reason_ = window_manager_->frameInput().had_event ? "event" : "timeout";
        last_wake_timeout_source_ = window_manager_->frameInput().had_event ? "none" : timeout_source;
    }

    void VisualizerImpl::publishVrState() {
        app_store().vr_state.set({.available = vr_->available(), .active = vr_active_, .status_key = vr_->statusKey(), .status_detail = vr_->statusDetail()});
    }

    void VisualizerImpl::updateVrSession() {
        const auto request = std::exchange(vr_request_, std::nullopt);
        if (vr_active_ && request == false) {
            exitVr();
            return;
        }
        if (!vr_active_ && request != true)
            return;
        if (scene_manager_ && scene_manager_->hasVisibleTemporalSplats()) {
            if (vr_active_)
                exitVr();
            lfs::ErrorBus::instance().publish(vrNotice(
                lfs::ErrorCode::Unsupported, LOC("scene.temporal_operation_unavailable"), LFS_SOURCE_SITE_CURRENT()));
            return;
        }
        auto* const context = window_manager_ ? window_manager_->getGraphicsContext() : nullptr;
        const bool training = trainer_manager_ &&
                              (trainer_manager_->isTrainingActive() || trainer_manager_->isCompletionPending());
        const bool blocked = !context || context->terminalState() != RendererTerminalState::Running ||
                             training || !scene_manager_ || scene_manager_->hasDataset() ||
                             op::operators().hasModalOperator() ||
                             (gui_manager_ && (gui_manager_->isViewportExportLocked() || gui_manager_->isModalWindowOpen()));
        if (vr_active_) {
            if (blocked || !vr_->active() ||
                app_store().scene_generation.get() != vr_scene_generation_)
                exitVr();
        } else if (blocked || !hasRenderableGaussians(scene_manager_->getModelForRendering())) {
            lfs::ErrorBus::instance().publish(vrNotice(
                lfs::ErrorCode::FailedPrecondition,
                LOC("vr.enter_blocked"),
                LFS_SOURCE_SITE_CURRENT()));
        } else {
            enterVr();
        }
    }

    void VisualizerImpl::enterVr() {
        const auto& viewport = getViewport();
        if (auto started = vr_->start(*window_manager_->getGraphicsContext(), viewport.getRotationMatrix(),
                                      viewport.getTranslation());
            !started) {
            lfs::ErrorBus::instance().publish(vrNotice(
                lfs::ErrorCode::Unavailable, LOCF("vr.enter_failed", started.error().user_message()),
                LFS_SOURCE_SITE_CURRENT()));
            publishVrState();
            return;
        }
        vr_active_ = true;
        vr_scene_generation_ = app_store().scene_generation.get();
        editor_context_.setVrViewing(true);
        if (input_controller_)
            input_controller_->setVrViewing(true);
        vr_saved_settings_ = rendering_manager_->getSettings();
        rendering_manager_->updateSettings(RenderingManager::vrRenderSettings(*vr_saved_settings_));
        rendering_manager_->clearVulkanMeshFrames();
        scene_capture_jobs_.cancelAll();
        publishVrState();
    }

    void VisualizerImpl::exitVr() {
        vr_->stop();
        if (!vr_active_)
            return;
        vr_active_ = false;
        editor_context_.setVrViewing(false);
        if (input_controller_)
            input_controller_->setVrViewing(false);
        if (rendering_manager_) {
            // The desktop scene image still points at the left eye.
            rendering_manager_->presentVrMirror(rendering_manager_->activeViewId(), {});
            auto* const context = window_manager_ ? window_manager_->getGraphicsContext() : nullptr;
            if (context && context->terminalState() == RendererTerminalState::Running &&
                context->waitForSubmittedFrames())
                rendering_manager_->releaseVrResources();
            if (vr_saved_settings_)
                rendering_manager_->updateSettings(*vr_saved_settings_);
            rendering_manager_->markDirty(DirtyFlag::ALL, FrameReason::SceneChange, "vr_exit");
        }
        vr_saved_settings_.reset();
        last_presented_frame_start_.reset();
        publishVrState();
    }

    bool VisualizerImpl::renderVrFrame() {
        auto* const context = window_manager_->getGraphicsContext();
        const glm::vec3 move = input_controller_ ? input_controller_->vrMovement() : glm::vec3(0.0f);
        const auto frame = vr_->frame(move, [&](const auto& views) {
            return rendering_manager_->renderVrEyes(*context, *scene_manager_, views);
        });
        if (!frame) {
            LOG_ERROR("VR frame failed: {}", frame.error().user_message());
            lfs::ErrorBus::instance().publish(vrNotice(
                lfs::ErrorCode::Unavailable, LOCF("vr.stopped", frame.error().user_message()),
                LFS_SOURCE_SITE_CURRENT()));
        }
        if (!frame || !*frame)
            exitVr();
        publishVrState();
        if (context->terminalState() != RendererTerminalState::Running) {
            applyFrameStateEffects(frame_state_.on_renderer_terminal(context->terminalState()));
            window_manager_->pollEvents();
            return false;
        }
        // Headset frames run every loop; the desktop mirror and UI stay monitor-paced.
        if (vr_active_ && last_presented_frame_start_ && !window_manager_->frameInput().hasUserInput() &&
            std::chrono::duration<double>(std::chrono::steady_clock::now() - *last_presented_frame_start_).count() <
                displayFrameInterval()) {
            window_manager_->pollEvents();
            return false;
        }
        return true;
    }

    std::shared_ptr<core::Tensor> VisualizerImpl::captureOffscreenViewport(const ExportImageRequest& export_request, const int supersampling) {
        const auto aperture = beginApertureExport(export_request, supersampling, false);
        if (!aperture)
            return {};
        bool rendered = false;
        try {
            rendered = renderApertureSample(*aperture, 0);
        } catch (...) {
            releaseApertureExport();
            throw;
        }
        releaseApertureExport();
        return rendered ? std::make_shared<core::Tensor>(encodeApertureExport(*aperture)) : nullptr;
    }

    std::unique_ptr<ApertureExport> VisualizerImpl::beginApertureExport(const ExportImageRequest& export_request,
                                                                        const int supersampling, const bool sample_aperture) {
        if (supersampling < 1 || supersampling > 4)
            throw std::invalid_argument("dof_supersampling must be between 1 and 4");
        const glm::ivec2 size{export_request.width, export_request.height};
        if (export_request.mode == ExportPostProcessMode::Transparent)
            return {};
        if (!isOnViewerThread() || vr_active_ || !rendering_manager_ || !window_manager_ ||
            !gui_manager_ || !scene_manager_ || size.x <= 0 || size.y <= 0) {
            return {};
        }
        auto* const context = window_manager_->getGraphicsContext();
        auto settings = rendering_manager_->getSettings();
        if (!context ||
            ((supersampling != 1 || sample_aperture) && !settings.depth_of_field) ||
            !RenderingManager::viewportCameraEffectsActive(settings, scene_manager_.get())) {
            return {};
        }
        if (context->terminalState() != RendererTerminalState::Running)
            throw std::runtime_error(context->lastError().empty() ? "The viewport renderer is unavailable" : context->lastError());
        if (!offscreen_renderer_)
            offscreen_renderer_ = std::make_unique<OffscreenViewportRenderer>(*context);
        if (!offscreen_renderer_->supported(cameraEffectsNeedDepth(settings)))
            throw std::runtime_error(LOC("ui.viewport_export_camera_effects_unsupported"));
        if (context->hasActiveFrame())
            throw std::runtime_error("Cannot export camera effects while a frame is being drawn");
        if (std::max(size.x, size.y) > std::numeric_limits<int>::max() / supersampling)
            throw std::invalid_argument("Offscreen viewport dimensions exceed the graphics limits");
        const DofSchedule dof_schedule(static_cast<std::uint32_t>(size.y));
        const std::uint64_t dof_scratch_bytes =
            settings.depth_of_field ? dof_schedule.scratchBytes(static_cast<std::uint32_t>(size.x), static_cast<std::uint32_t>(size.y))
                                    : 0;
        if (const auto fits = offscreen_renderer_->checkSize(size * supersampling, dof_scratch_bytes, sample_aperture); !fits)
            throw std::invalid_argument(offscreenErrorText(fits.error()));

        const bool orthographic = export_request.orthographic_override.value_or(settings.orthographic);
        settings.orthographic = orthographic;
        if (export_request.ortho_scale_override &&
            rendering::isValidRasterOrthoScale(*export_request.ortho_scale_override)) {
            settings.ortho_scale = *export_request.ortho_scale_override;
        }
        if (std::isfinite(export_request.focal_length_mm) && export_request.focal_length_mm > 0.0f)
            settings.focal_length_mm = export_request.focal_length_mm;
        if (export_request.mode == ExportPostProcessMode::Opaque)
            settings.environment_mode = EnvironmentBackgroundMode::SolidColor;
        auto aperture = std::make_unique<ApertureExport>(ApertureExport{
            .settings = settings,
            .viewport = getViewport(),
            .size = size,
            .reference_height = export_request.reference_height});
        if (export_request.ortho_scale_override &&
            rendering::isValidRasterOrthoScale(*export_request.ortho_scale_override)) {
            aperture->viewport.ortho_scale_override.reset();
        }
        const glm::ivec2 render_size = size * supersampling;
        aperture->viewport.setViewMatrix(export_request.rotation, export_request.translation);
        aperture->viewport.windowSize = render_size;
        aperture->viewport.frameBufferSize = render_size;
        const int ortho_ref_height =
            export_request.reference_height > 0 ? export_request.reference_height : render_size.y;
        const float render_ortho_scale = aperture->viewport.rasterOrthoScale(
            settings.ortho_scale, render_size.y, static_cast<float>(ortho_ref_height));
        const float ortho_extent_world =
            orthographic ? static_cast<float>(render_size.y) / rendering::sanitizeRasterOrthoScale(render_ortho_scale)
                         : 0.0f;
        rendering::FrameView view;
        view.size = render_size;
        view.focal_length_mm = settings.focal_length_mm;
        view.orthographic = orthographic;
        view.ortho_scale = render_ortho_scale;
        aperture->lens = {.focus_distance = settings.focusDistanceForView(aperture->viewport.getViewMatrix()),
                          .pupil_radius = orthographic ? settings.depthOfFieldOrthoSlope(ortho_extent_world)
                                                       : settings.depthOfFieldPupilRadius(),
                          .intrinsics = view.getCameraIntrinsics(),
                          .output_scale = static_cast<float>(supersampling),
                          .orthographic = orthographic};
        if (sample_aperture) {
            const auto& samples = apertureLattice();
            aperture->samples.assign(samples.begin(), samples.end());
            if (!orthographic) {
                constexpr float largest_cell = 0.125f; // Half extent of a full lattice cell, in pupil radii.
                const float background_radius =
                    aperture->lens.circleOfConfusion(std::numeric_limits<float>::infinity()) / aperture->lens.output_scale;
                if (largest_cell * background_radius > dof_schedule.radius_limit)
                    LOG_WARN("Depth of field export: the background blur of {:.0f} pixels is too wide to fill evenly", background_radius);
            }
        }
        aperture->revision = rendering_manager_->offscreenRevision(*scene_manager_, render_size.y, aperture->reference_height);
        return aperture;
    }

    void VisualizerImpl::requireUnchangedView(const ApertureExport& aperture) const {
        if (aperture.samples.size() == 1)
            return; // A single render cannot disagree with another one.
        if (vr_active_ || !RenderingManager::viewportCameraEffectsActive(aperture.settings, scene_manager_.get()) ||
            rendering_manager_->offscreenRevision(*scene_manager_, aperture.viewport.windowSize.y, aperture.reference_height) != aperture.revision)
            throw std::runtime_error("The scene, playback time or viewport size changed during the export");
    }

    bool VisualizerImpl::renderApertureSample(ApertureExport& aperture, const std::size_t index) {
        requireUnchangedView(aperture);
        const auto& sample = aperture.samples.at(index);
        const bool several = aperture.samples.size() > 1;
        const glm::ivec2 render_size = aperture.viewport.windowSize;
        const auto camera = aperture.lens.apertureCamera(aperture.viewport.getRotationMatrix(), aperture.viewport.getTranslation(), sample.position);
        auto viewport = aperture.viewport;
        viewport.setViewMatrix(viewport.getRotationMatrix(), camera.translation);
        auto lens = aperture.lens;
        lens.intrinsics = camera.intrinsics;
        const glm::vec2 ortho_shear = several && lens.orthographic ? camera.ortho_shear : glm::vec2(0.0f);
        const auto view_state = offscreen_renderer_->begin();
        if (!view_state)
            throw std::runtime_error(offscreenErrorText(view_state.error()));
        const RenderingManager::RenderContext request{
            .view = rendering_manager_->activeViewId(),
            .viewport = viewport,
            .settings = aperture.settings,
            .screen_size_px = render_size,
            .scene_manager = scene_manager_.get(),
            .graphics_context = window_manager_->getGraphicsContext(),
            .deterministic_export = true,
            .offscreen_view = *view_state,
            .offscreen_reference_height = aperture.reference_height,
            .offscreen_render_scale = lens.output_scale,
            .intrinsics_override = several && !lens.orthographic ? std::optional(camera.intrinsics) : std::nullopt,
            .ortho_shear = ortho_shear,
            .ortho_focus_distance = lens.focus_distance};
        const auto output = rendering_manager_->renderFrame(request);
        if (output.offscreen_unsupported)
            return false;
        if (!output.rendered || output.size != render_size)
            throw std::runtime_error("Unable to render the offscreen viewport at the requested size");
        const auto capture = offscreen_renderer_->compose(
            output,
            gui::GuiManager::offscreenViewportDesc(aperture.settings, viewport.getViewMatrix(), lens, render_size.y,
                                                   sample.half_extent, ortho_shear),
            several);
        if (!capture)
            throw std::runtime_error(offscreenErrorText(capture.error()));
        if (capture->width != render_size.x || capture->height != render_size.y)
            throw std::runtime_error("Unexpected offscreen viewport dimensions");
        const auto width = static_cast<std::size_t>(aperture.size.x);
        const auto height = static_cast<std::size_t>(aperture.size.y);
        if (!several && render_size == aperture.size) {
            aperture.image = core::Tensor::empty({height, width, 3}, core::Device::CPU, core::DataType::UInt8);
            auto* dst = aperture.image.ptr<std::uint8_t>();
            for (std::size_t i = 0; i < capture->rgba.size(); i += 4, dst += 3)
                std::memcpy(dst, capture->rgba.data() + i, 3);
            return true;
        }
        // Capture bytes are display encoded. Average light, then encode once for PNG/JPEG.
        static const auto linear = [] {
            std::array<float, 256> values{};
            for (std::size_t i = 0; i < values.size(); ++i)
                values[i] = core::srgb_encoding_to_linear(static_cast<float>(i) / 255.0f);
            return values;
        }();
        aperture.light.resize(width * height, glm::vec3(0.0f));
        const auto stride = static_cast<std::size_t>(capture->width) * 4;
        const auto factor = static_cast<std::size_t>(render_size.x) / width;
        const float weight = sample.weight / static_cast<float>(factor * factor);
        tbb::parallel_for(std::size_t{0}, height, [&](const std::size_t y) {
            for (std::size_t x = 0; x < width; ++x) {
                const auto* source = capture->rgba.data() + (y * stride + x * 4) * factor;
                glm::vec3 sum(0.0f);
                for (std::size_t row = 0; row < factor; ++row) {
                    for (std::size_t column = 0; column < factor; ++column) {
                        const auto* pixel = source + row * stride + column * 4;
                        sum += glm::vec3(linear[pixel[0]], linear[pixel[1]], linear[pixel[2]]);
                    }
                }
                aperture.light[y * width + x] += weight * sum;
            }
        });
        return true;
    }

    core::Tensor VisualizerImpl::encodeApertureExport(ApertureExport& aperture) const {
        requireUnchangedView(aperture);
        if (aperture.light.empty())
            return std::move(aperture.image);
        const auto width = static_cast<std::size_t>(aperture.size.x);
        const auto height = static_cast<std::size_t>(aperture.size.y);
        auto rgb = core::Tensor::empty({height, width, 3}, core::Device::CPU, core::DataType::UInt8);
        tbb::parallel_for(std::size_t{0}, height, [&, dst = rgb.ptr<std::uint8_t>()](const std::size_t y) {
            for (std::size_t i = y * width * 3; i < (y + 1) * width * 3; ++i) {
                const float light = std::clamp(aperture.light[i / 3][static_cast<int>(i % 3)], 0.0f, 1.0f);
                const float encoded = light <= 0.0031308f
                                          ? light * 12.92f
                                          : 1.055f * std::pow(light, 1.0f / 2.4f) - 0.055f;
                dst[i] = static_cast<std::uint8_t>(std::lround(255.0f * encoded));
            }
        });
        return rgb;
    }

    void VisualizerImpl::releaseApertureExport() {
        if (offscreen_renderer_)
            offscreen_renderer_->release();
        rendering_manager_->releasePreviewImageResources();
    }

    bool VisualizerImpl::trainingPreviewDeferred() const {
        return options_.deferred_startup && options_.deferred_startup->defer_first_training_preview &&
               trainer_manager_ &&
               trainer_manager_->isWaitingForFirstTrainingProgress();
    }

    void VisualizerImpl::render() {
        if (startup_phase_ == StartupPhase::Failed || startup_phase_ == StartupPhase::Cancelled)
            return;

        if (computeDeviceLost())
            applyFrameStateEffects(frame_state_.on_renderer_terminal(RendererTerminalState::DeviceLost));
        else if (auto* const ctx = window_manager_ ? window_manager_->getGraphicsContext() : nullptr)
            applyFrameStateEffects(frame_state_.on_renderer_terminal(ctx->terminalState()));
        if (frame_state_.state() == FrameStateMachine::State::RendererDead) {
            atmosphere_animation_demand_.release();
            last_atmosphere_present_.reset();
            exitVr();
            // Keep the CPU event and MCP queues responsive without issuing another GPU frame.
            scene_capture_jobs_.cancelAll();
            if (auto* const context = window_manager_ ? window_manager_->getGraphicsContext() : nullptr)
                context->cancelSceneCaptureRequest();
            processRenderWorkQueue();
            if (window_manager_)
                window_manager_->waitEvents();
            return;
        }

        if (motion_only_wake_skipped_) {
            motion_only_wake_skipped_ = false;
            const bool is_training = trainer_manager_ && trainer_manager_->isTrainingActive();
            waitForNextEvent(is_training, false);
            return;
        }
        if (vr_active_ && !renderVrFrame())
            return;

        // Frames no input asked for (GUI animation, Python redraws, training updates) would run far
        // above the display rate when presenting does not block. Wakes without input start at most
        // one display interval after the last presented frame started; requests stay queued for this
        // frame. Posted work and an arena turn granted to a parked retry end the wait: training
        // blocks on both.
        // Stochastic refinement is finite work, not a periodic animation. Keep
        // polling input between samples, but let available GPU slots advance it.
        const bool refinement_pending = rendering_manager_ &&
                                        rendering_manager_->frameDemandLedger().hasPendingRequest(
                                            FrameReason::StochasticAccumulation);
        // The preceding wait may already have been granted the arena turn.
        const bool arena_ready = last_wake_timeout_source_ == kArenaReadyWake;
        if (!vr_active_ && last_presented_frame_start_ && !refinement_pending && !arena_ready) {
            const auto ready_at = *last_presented_frame_start_ +
                                  std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                      std::chrono::duration<double>(displayFrameInterval()));
            while (!window_manager_->frameInput().hasUserInput() && !window_manager_->shouldClose()) {
                if (hasPendingWork())
                    break;
                double remaining =
                    std::chrono::duration<double>(ready_at - std::chrono::steady_clock::now()).count();
                if (remaining <= 0.0)
                    break;
                if (rendering_manager_ && rendering_manager_->hasParkedArenaRetry() &&
                    !isPreparingTrainingPreview()) {
                    rendering_manager_->pollParkedArenaRetry();
                    if (!rendering_manager_->hasParkedArenaRetry())
                        break;
                    remaining = std::min(remaining, kArenaRetryWaitStepSeconds);
                }
                window_manager_->waitEvents(remaining);
            }
        }
        const auto frame_started_at = std::chrono::steady_clock::now();

        auto now = std::chrono::high_resolution_clock::now();
        float delta_time = std::chrono::duration<float>(now - last_frame_time_).count();
        last_frame_time_ = now;

        // Clamp delta time to prevent huge jumps (min 30 FPS)
        delta_time = std::min(delta_time, 1.0f / 30.0f);

        const bool viewport_export_locked = gui_manager_ && gui_manager_->isViewportExportLocked();
        if (window_manager_) {
            window_manager_->updateWindowSize("render_begin");
        }
        if (viewport_export_locked && window_manager_) {
            window_manager_->pollEvents();
        }

        // Tick Python frame callback for animations
        if (!python::is_plugin_preload_running() && python::has_frame_callback()) {
            python::tick_frame_callback(delta_time);
            if (rendering_manager_) {
                rendering_manager_->markDirty(DirtyFlag::ALL, lfs::vis::FrameReason::SceneChange);
            }
        }

        if (!python::is_plugin_preload_running()) {
            const bool scene_playback_active = gui_manager_ &&
                                               gui_manager_->sequencerUI().controller().isPlaying();
            if (scene_playback_active && python::has_scene_time_callback()) {
                live_scene_clip_time_ += delta_time;
                python::tick_scene_time_callback(live_scene_clip_time_);
                if (rendering_manager_) {
                    rendering_manager_->markDirty(DirtyFlag::ALL, lfs::vis::FrameReason::Playback);
                }
            } else {
                live_scene_clip_time_ = 0.0f;
            }
        }

        // Graph edits from Python or MCP and finished evaluations must not wait for an unrelated
        // frame: ticking submits dirty graphs and installs ready results.
        if (scene_manager_) {
            const auto& scene = scene_manager_->getScene();
            const auto generation = scene.renderGeneration();
            scene_manager_->modifierManager().tick();
            if (rendering_manager_ && scene.renderGeneration() != generation)
                rendering_manager_->markDirty(DirtyFlag::ALL, lfs::vis::FrameReason::SceneChange);
        }

        if (gui_manager_)
            gui_manager_->prepareLayout();

        // Update input controller with viewport bounds
        if (gui_manager_) {
            auto pos = gui_manager_->getViewportPos();
            auto size = gui_manager_->getViewportSize();
            input_controller_->updateViewportBounds(pos.x, pos.y, size.x, size.y);
            if (tool_context_) {
                tool_context_->updateViewportBounds(pos.x, pos.y, size.x, size.y);
            }
        }

        // Update point cloud mode in input controller
        auto* rendering_manager = getRenderingManager();
        if (rendering_manager) {
            const auto& settings = rendering_manager->getSettings();
            input_controller_->setPointCloudMode(settings.point_cloud_mode);
        }

        if (input_controller_) {
            const bool startup_overlay_blocking =
                gui_manager_ && gui_manager_->isStartupBlockingInput();
            if (!viewport_export_locked && !startup_overlay_blocking) {
                input_controller_->update(delta_time);
            }
        }
        // Event pumps may run more than once before an input update. Acknowledge
        // navigation edges only here; diagnostics has its own consuming reader.
        window_manager_->gamepads().consumeNavigationPresses();

        if (gui_manager_) {
            gui_manager_->updateInteractiveTransitions();
        }
        const bool interactive_transition_settling =
            gui_manager_ && gui_manager_->isInteractiveTransitionSettling();

        std::vector<ViewId> visible_views;
        if (gui_manager_) {
            visible_views = gui_manager_->visibleViews();
        } else {
            for (const auto id : screen_service_.screen().views())
                visible_views.push_back(id.value);
        }
        rendering_manager_->retainVisibleViews(visible_views);
        for (const auto id : visible_views) {
            if (const auto target = findView(id); target.valid()) {
                rendering_manager_->requestViewportResize(
                    id, glm::max(glm::ivec2(glm::round(target.size)), glm::ivec2(1)));
            }
        }

        if (gui_manager_) {
            rendering_manager_->setCropboxGizmoActive(gui_manager_->gizmo().isCropboxGizmoActive());
            rendering_manager_->setEllipsoidGizmoActive(gui_manager_->gizmo().isEllipsoidGizmoActive());
            rendering_manager_->setCropPolygonGizmoActive(gui_manager_->gizmo().isCropPolygonGizmoActive());
        }

        bool store_dirty = false;
        {
            LOG_TIMER_THRESHOLD("gui_render.reactive_store_drain", 0.05);
            training_progress_publisher_.flushDue(std::chrono::steady_clock::now());
            store_dirty = app_store().store().drain_dirty_into_frame();
        }

        if (gui_manager_)
            gui_manager_->sequencerUI().tickPlaybackBeforeSceneRender();

        if (selection_tool_ && !vr_active_ && !op::modelAlignmentSession())
            selection_tool_->syncFiltersBeforeRender();

        bool deterministic_scene_capture = false;
        if (scene_capture_jobs_.hasPending()) {
            const bool has_mesh = scene_manager_ &&
                                  !scene_manager_->getScene().getVisibleMeshes().empty();
            if (scene_capture_jobs_.beginFrame(has_mesh)) {
                deterministic_scene_capture = true;
                rendering_manager_->markDirty(DirtyFlag::ALL, FrameReason::AsyncCompletion,
                                              "viewport_capture");
            }
        }

        const bool is_training = trainer_manager_ && trainer_manager_->isTrainingActive();
        const bool defer_training_preview = isPreparingTrainingPreview();
        const bool preview_was_deferred = std::exchange(training_preview_deferred_, defer_training_preview);
        if (rendering_manager_) {
            if (preview_was_deferred && !defer_training_preview)
                rendering_manager_->markDirty(DirtyFlag::ALL, FrameReason::TrainingProgress);
        }
        if (rendering_manager_ && !defer_training_preview) {
            rendering_manager_->pollTrainingRefresh(
                trainer_manager_ && trainer_manager_->isRunning(),
                trainer_manager_ ? trainer_manager_->getCurrentIteration() : 0);
            rendering_manager_->pollParkedArenaRetry();
        }
        const FrameDemand frame_demand = collectFrameDemand(viewport_export_locked, store_dirty);
        auto* const window = window_manager_->getWindow();
        const bool presentable = window && !(SDL_GetWindowFlags(window) & (SDL_WINDOW_MINIMIZED | SDL_WINDOW_HIDDEN));
        const bool atmosphere_drift =
            gui_manager_ && !vr_active_ && !viewport_export_locked && presentable &&
            std::ranges::any_of(visible_views, [this](const ViewId id) {
                const auto settings = rendering_manager_->settingsForView(id);
                return hasCameraAtmosphere(settings) && settings.haze_variation > 0.0f && settings.haze_speed > 0.0f &&
                       RenderingManager::viewportDepthOfFieldEligible(settings, scene_manager_.get());
            });
        if (atmosphere_drift && !atmosphere_animation_demand_.active()) {
            // Only composition changes. The ledger paces attempts even when
            // acquisition fails, and stationary frames reuse the scene buffers.
            atmosphere_animation_demand_ = rendering_manager_->frameDemandLedger().hold(
                FrameReason::Playback, FrameScope::Gui, 0, 0, [] { return true; }, "camera_atmosphere");
        } else if (!atmosphere_drift) {
            atmosphere_animation_demand_.release();
            last_atmosphere_present_.reset();
        }
        rendering_manager_->refreshIdleFps(FrameClock::now());
        auto ledger_plan = rendering_manager_->frameDemandLedger().plan(
            std::chrono::steady_clock::now());
        if (!ledger_plan.present && frame_demand.shouldRenderFrame()) {
            const auto reason = frame_demand.gui_animation                ? FrameReason::GuiAnimation
                                : frame_demand.python_redraw              ? FrameReason::PythonRedraw
                                : frame_demand.python_animation           ? FrameReason::PythonFrameCallback
                                : frame_demand.input_event                ? FrameReason::Input
                                : frame_demand.render_work                ? FrameReason::AsyncCompletion
                                : frame_demand.store_dirty && is_training ? FrameReason::TrainingProgress
                                : frame_demand.store_dirty                ? FrameReason::GuiLayout
                                                                          : FrameReason::SceneChange;
            const auto scope = frame_demand.scene_dirty || frame_demand.continuous_input ||
                                       frame_demand.python_animation
                                   ? FrameScope::View
                                   : FrameScope::Gui;
            rendering_manager_->frameDemandLedger().request(FrameRequest{
                .reason = reason,
                .scope = scope,
                .views = rendering_manager_->visibleViewMask(),
                .flags = scope == FrameScope::View ? rendering_manager_->pendingDirtyMask() : 0,
                .detail = "frame_demand"});
            ledger_plan = rendering_manager_->frameDemandLedger().plan(
                std::chrono::steady_clock::now());
        }
        ledger_plan.render_views &= rendering_manager_->visibleViewMask();
        for (const auto id : visible_views) {
            auto& view = rendering_manager_->viewState(id);
            const auto mask = rendering_manager_->viewMask(id);
            auto dirty = view.dirty_mask_.load(std::memory_order_relaxed);
            // Reactive state updates can change view inputs without publishing a
            // render event. Reconcile those inputs, while preserving existing
            // surgical invalidations and deliberate deferrals.
            if (const auto target = findView(id);
                !dirty && !defer_training_preview && target.valid() && view.has_rendered_input_fingerprint_ &&
                !frame_demand.viewport_export_locked && !frame_demand.viewport_resize_deferring &&
                rendering_manager_->viewInputFingerprint(*target.viewport, scene_manager_.get(), id) !=
                    view.last_rendered_input_fingerprint_)
                dirty = DirtyFlag::ALL;
            planDirtyView(ledger_plan, mask, dirty);
            const auto target = findView(id);
            if (target.valid() && !defer_training_preview && view.has_rendered_input_fingerprint_ && ledger_plan.present &&
                !(ledger_plan.render_views & mask) &&
                (rendering_manager_->viewInputFingerprint(*target.viewport, scene_manager_.get(), id) !=
                     view.last_rendered_input_fingerprint_ ||
                 !view.rendered_settings ||
                 view.rendered_settings->scene() != rendering_manager_->settingsForView(id).scene() ||
                 view.rendered_settings->view() != rendering_manager_->settingsForView(id).view())) {
                rendering_manager_->frameDemandLedger().countStaleView();
                LOG_ERROR("stale view {}: view inputs changed without a view render", id);
            }
        }
        if (defer_training_preview)
            ledger_plan.render_views = 0;
        // Idle scratch maintenance can release CUDA allocations.
        // Leave it until the warmup worker releases the driver.
        if (!vr_active_ && ledger_plan.render_views == 0 && rendering_manager_ &&
            !defer_training_preview && !isPreparingStartupGpu()) {
            rendering_manager_->releaseIdleVksplatScratch(is_training);
        }
        if (gui_frame_rendered_ && !ledger_plan.present) {
            if (scene_capture_jobs_.hasActive())
                scene_capture_jobs_.cancelActive();
            LOG_PERF("loop_idle skip_gui_render=true needs_render={} continuous_input={} py_anim={} py_overlay={} py_redraw={} gui_anim={} input_event={} render_work={} store_dirty={} swapchain_resize_pending={} swapchain_resize_ready={} window_resize_paint_pending={} viewport_resize_deferring={} viewport_resize_settle_ready={} wake_reason={} wake_timeout_source={}",
                     frame_demand.scene_dirty,
                     frame_demand.continuous_input,
                     frame_demand.python_animation,
                     frame_demand.python_overlay,
                     frame_demand.python_redraw,
                     frame_demand.gui_animation,
                     frame_demand.input_event,
                     frame_demand.render_work,
                     frame_demand.store_dirty,
                     frame_demand.swapchain_resize_pending,
                     frame_demand.swapchain_resize_ready,
                     frame_demand.window_resize_paint_pending,
                     frame_demand.viewport_resize_deferring,
                     frame_demand.viewport_resize_settle_ready,
                     last_wake_reason_,
                     last_wake_timeout_source_);
            if (!python::is_plugin_preload_running()) {
                python::flush_signals();
            }
            waitForNextEvent(is_training);
            return;
        }

        const auto camera_frame_started = std::chrono::steady_clock::now();
        const DirtyMask pending_dirty = rendering_manager_->pendingDirtyMask();
        const bool camera_frame = input_controller_ && input_controller_->isCameraNavigating() &&
                                  (frame_demand.continuous_input || (pending_dirty & DirtyFlag::CAMERA));
        const auto& input = window_manager_->frameInput();
        const bool discrete_input = input.window_event || !input.mouse_button_events.empty() ||
                                    !input.input_events.empty() || !input.keys_pressed.empty() ||
                                    input.mouse_wheel != 0.0f || input.mouse_wheel_x != 0.0f;
        const bool camera_animation_only = frame_demand.continuous_input && !input.mouse_moved && !discrete_input &&
                                           !(pending_dirty & ~(DirtyFlag::CAMERA | DirtyFlag::OVERLAY)) &&
                                           !frame_demand.viewport_export_locked && !frame_demand.python_animation &&
                                           !frame_demand.python_overlay && !frame_demand.python_redraw &&
                                           !frame_demand.render_work && !frame_demand.store_dirty &&
                                           !frame_demand.swapchain_resize_pending && !frame_demand.window_resize_paint_pending &&
                                           !frame_demand.viewport_resize_deferring && !frame_demand.viewport_resize_settle_ready &&
                                           !interactive_transition_settling;
        if (gui_frame_rendered_ && camera_animation_only) {
            const double wait = camera_animation_cadence_.secondsUntilReady(camera_frame_started, displayFrameInterval());
            if (wait > 0.0) {
                if (scene_capture_jobs_.hasActive())
                    scene_capture_jobs_.cancelActive();
                // MAILBOX does not pace autonomous camera motion. Keep its
                // invalidation until the next display interval. Fresh pointer
                // and keyboard input bypass this wait and render immediately.
                window_manager_->waitEvents(std::max(0.001, wait));
                last_wake_reason_ = window_manager_->frameInput().had_event ? "event" : "timeout";
                last_wake_timeout_source_ = "camera_animation";
                return;
            }
        }
        if (camera_frame)
            camera_animation_cadence_.startFrame(camera_frame_started);

        rendering_manager_->sampleFrameRates(ledger_plan);
        std::optional<std::chrono::steady_clock::time_point>
            project_frame_started;
        bool capture_view_rendered = false;
        std::vector<std::shared_ptr<python::ViewportPresentationReceipt>> viewport_presentations;
        if (ledger_plan.render_views != 0 && !viewport_export_locked && !interactive_transition_settling &&
            !frame_state_.scene_render_suspended()) {
            if (!python::is_plugin_preload_running() && frame_demand.python_redraw && gui_manager_)
                gui_manager_->syncVisiblePanelsBeforeSceneRender();

            project_frame_started = std::chrono::steady_clock::now();
            const bool preview_refresh_only =
                gui_frame_rendered_ && frame_demand.onlySceneDirty() &&
                rendering_manager_->pendingDirtyMask() == DirtyFlag::SPLATS;
            viewport_presentations = python::capture_viewport_presentations();
            ViewMask rendered_views = 0;
            for (const auto id : visible_views) {
                const auto mask = rendering_manager_->viewMask(id);
                if (!(ledger_plan.render_views & mask))
                    continue;
                auto target = findView(id);
                if (!target.valid())
                    continue;
                auto& camera = *target.viewport;
                camera.windowSize = glm::max(glm::ivec2(glm::round(target.size)), glm::ivec2(1));
                camera.frameBufferSize = window_manager_->getFramebufferSize();
                ViewportRegion region{target.pos.x, target.pos.y, target.size.x, target.size.y};
                // A VR session shows its left eye in the active view; other views keep their image.
                const bool vr_mirror = vr_active_ && id == screen_service_.activeView();
                if (vr_active_ && (!vr_mirror || !vr_->mirror().rendered))
                    continue;
                const auto settings = rendering_manager_->settingsForView(id);
                RenderingManager::RenderContext context{
                    .view = id,
                    .viewport = camera,
                    .settings = settings,
                    .screen_size_px = camera.frameBufferSize,
                    .viewport_region = &region,
                    .scene_manager = scene_manager_.get(),
                    .graphics_context = window_manager_->getGraphicsContext(),
                    .deterministic_export = deterministic_scene_capture,
                    .on_screen = true};
                const auto viewport_frame = vr_mirror ? rendering_manager_->presentVrMirror(id, vr_->mirror())
                                                      : rendering_manager_->renderFrame(context);
                capture_view_rendered = capture_view_rendered || viewport_frame.rendered;
                auto& view = rendering_manager_->viewState(id);
                if (!view.parked_arena_retry_) {
                    // Passive training previews must not restart the idle scratch release timer.
                    if (!(is_training && preview_refresh_only))
                        rendering_manager_->retainVksplatScratch();
                    // An overlay-only refresh returns the cached image and is not a view render.
                    if (viewport_frame.rendered)
                        rendered_views |= mask;
                    view.last_rendered_input_fingerprint_ =
                        rendering_manager_->viewInputFingerprint(camera, scene_manager_.get(), id);
                    view.has_rendered_input_fingerprint_ = true;
                }
                if (gui_manager_ && id == screen_service_.activeView()) {
                    gui_manager_->commitUiVisibilityTransitionIfFrameReady(
                        viewport_frame.matches_viewport_extent);
                }
                rendering_manager_->publishFrameToInterop(id, viewport_frame);
            }
            rendering_manager_->countViewsRendered(rendered_views, ledger_plan);
            if (!capture_view_rendered)
                viewport_presentations.clear();
            if (preview_refresh_only && rendering_manager_->hasParkedArenaRetry()) {
                if (scene_capture_jobs_.hasActive())
                    scene_capture_jobs_.cancelActive();
                waitForNextEvent(is_training);
                return;
            }
        } else if (interactive_transition_settling) {
            LOG_DEBUG("Skipping Vulkan viewport render during interactive transition settle: scene_dirty={}, gui_animation={}, input_event={}, render_work={}, store_dirty={}",
                      frame_demand.scene_dirty,
                      frame_demand.gui_animation,
                      frame_demand.input_event,
                      frame_demand.render_work,
                      frame_demand.store_dirty);
        }
        bool presented_gui_frame = false;
        if (!capture_view_rendered && scene_capture_jobs_.hasActive())
            scene_capture_jobs_.cancelActive();
        if (gui_manager_) {
            LOG_TIMER("VisualizerImpl::render.gui_frame_total_with_swapchain_wait");
            window_manager_->updateWindowSize("pre_gui_render");
            presented_gui_frame = gui_manager_->render();
            if (presented_gui_frame)
                last_presented_frame_start_ = frame_started_at;
            window_manager_->refreshResizeCursor();
            // Count only successful presents, including GUI-only frames.
            if (presented_gui_frame && rendering_manager_) {
                rendering_manager_->countPresentedFrame(ledger_plan);
                python::complete_viewport_presentations(viewport_presentations);
                std::string reasons;
                std::string details;
                DirtyMask flags = 0;
                for (std::size_t i = 0; i < ledger_plan.reasons.size(); ++i) {
                    if (!ledger_plan.reasons.test(i))
                        continue;
                    if (!reasons.empty())
                        reasons += ',';
                    reasons += frameReasonName(static_cast<FrameReason>(i));
                }
                for (const auto view_flags : ledger_plan.view_flags)
                    flags |= view_flags;
                for (const auto& detail : ledger_plan.details) {
                    if (!details.empty())
                        details += ',';
                    details += detail;
                }
                const auto snapshot = rendering_manager_->frameDemandLedger().snapshot();
                if (ledger_plan.reasons.none())
                    LOG_ERROR("Presented GUI frame without a frame-demand reason");
                LOG_PERF("frame #{} reasons={} views=0x{:x} flags=0x{:x} details={} holders={} wait={}",
                         snapshot.frames_presented,
                         reasons.empty() ? "none" : reasons,
                         ledger_plan.render_views,
                         flags,
                         details.empty() ? "none" : details,
                         snapshot.live_holders.size(),
                         last_wake_reason_);
            }
        } else {
            completeSceneCaptureFrame(false);
            processRenderWorkQueue();
        }
        if (presented_gui_frame && atmosphere_drift) {
            if (last_atmosphere_present_) {
                const double elapsed = std::chrono::duration<double>(frame_started_at - *last_atmosphere_present_).count();
                if (elapsed <= 2.0)
                    rendering_manager_->advanceCameraAtmosphere(elapsed);
            }
            last_atmosphere_present_ = frame_started_at;
        } else {
            last_atmosphere_present_.reset();
        }
        if (project_frame_started && project_lifecycle_) {
            project_lifecycle_->noteProjectFrameRendered(
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() -
                    *project_frame_started)
                    .count());
        }

        if (!python::is_plugin_preload_running()) {
            python::flush_signals();
        }
        const bool first_gui_frame = !gui_frame_rendered_;
        if (first_gui_frame) {
            gui_session_restore_.onFirstGuiFrame();
            tryApplyProjectSessionRestore();
        }
        gui_frame_rendered_ = true;
        if (first_gui_frame && project_lifecycle_ && !options_.deferred_startup) {
            project_lifecycle_->runStartupRecoveryScan();
        }
        if (first_gui_frame) {
            pipeline_cache_flush_due_ = std::chrono::steady_clock::now() + std::chrono::seconds(1);
            vksplat_spirv_preload_future_ = std::async(
                std::launch::async, [] { preloadSceneRenderer(); });
        }
        if (scene_manager_ && presented_gui_frame)
            scene_manager_->modifierManager().recordViewerFrame(
                std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - now).count(),
                project_frame_started.has_value());

        // Render-on-demand: demand owns cadence; MAILBOX only retires GPU work.
        // The demand walk is the expensive part of the frame loop (notably the
        // visible Python panel traversal). Reuse the demand collected before the
        // render and refresh only the cheap flags that can be created by the
        // just-finished presentation.
        FrameDemand next_demand = frame_demand;
        next_demand.python_redraw = python::has_redraw_request();
        next_demand.render_work = hasPendingRenderWork() || scene_capture_jobs_.hasPending();
        next_demand.store_dirty = app_store().store().has_dirty();
        last_frame_demand_ = next_demand;
        has_last_frame_demand_ = true;

        // Every autonomous frame waits for its actual animation cadence. Input and
        // worker events wake the same blocking wait immediately.
        if (presented_gui_frame && !vr_active_) {
            if (auto* const graphics_context = window_manager_->getGraphicsContext())
                static_cast<void>(graphics_context->waitForNextFrameSlot());
        }
        if (presented_gui_frame)
            startStartupGpuPreparation();
        waitForNextEvent(is_training, next_demand.needsContinuousLoop());
    }

    bool VisualizerImpl::allowclose() {
        if (!window_manager_->shouldClose()) {
            return false;
        }

        const auto training_blocks_close = [this] {
            if (!trainer_manager_) {
                return false;
            }
            if (trainer_manager_->isCompletionPending()) {
                return true;
            }
            if (!trainer_manager_->isTrainingActive()) {
                return false;
            }
            return !trainer_manager_->isPausedAtCheckpointBaseline();
        };

        const auto finish_close = [this] {
            beginShutdown();
#ifdef WIN32
            const HWND hwnd = GetConsoleWindow();
            Sleep(1);
            const HWND owner = GetWindow(hwnd, GW_OWNER);
            DWORD process_id = 0;
            GetWindowThreadProcessId(hwnd, &process_id);
            if (GetCurrentProcessId() != process_id) {
                ShowWindow(owner ? owner : hwnd, SW_SHOW);
            }
#endif
            return true;
        };

        if (frame_state_.state() == FrameStateMachine::State::RendererDead)
            return finish_close();

        // ForceExit / Discard: skip save. If training is still
        // running, stop and wait (terminal write may still run as
        // crash insurance but is not adopted).
        if (gui_manager_ && gui_manager_->isForceExit()) {
            if (project_lifecycle_) {
                project_lifecycle_
                    ->markApplicationClosePending();
                project_lifecycle_
                    ->setSuppressTrainingAdoption(true);
            }
            if (training_blocks_close()) {
                armForceExitCompletionWatcher();
                if (force_exit_wait_expired_.load(
                        std::memory_order_acquire)) {
                    return finish_close();
                }
                pending_training_action_ =
                    PendingTrainingAction::CloseDiscard;
                trainer_manager_->suppressCompletionNotification();
                if (trainer_manager_->canStop()) {
                    trainer_manager_->stopTraining();
                }
                window_manager_->cancelClose();
                return false;
            }
            return finish_close();
        }

        // Training Running/Paused/Stopping/completion-pending:
        // prompt first; do not stop until the user chooses.
        if (training_blocks_close()) {
            if (project_lifecycle_) {
                project_lifecycle_
                    ->markApplicationClosePending();
            }
            if (pending_training_action_ ==
                    PendingTrainingAction::CloseSave ||
                pending_training_action_ ==
                    PendingTrainingAction::CloseDiscard) {
                window_manager_->cancelClose();
                return false;
            }
            if (!gui_manager_) {
                LOG_ERROR(
                    "Training is active and no GUI prompt is available; refusing to close");
                window_manager_->cancelClose();
                return false;
            }
            if (!gui_manager_->isExitConfirmationPending()) {
                gui_manager_->requestExitConfirmation(
                    true);
            }
            window_manager_->cancelClose();
            return false;
        }

        if (project_lifecycle_) {
            const auto close_save =
                project_lifecycle_
                    ->beginOrPollCloseSave();
            switch (close_save) {
            case project::ProjectLifecycle::
                CloseSaveStatus::NotDirty:
            case project::ProjectLifecycle::
                CloseSaveStatus::Succeeded:
                return finish_close();
            case project::ProjectLifecycle::
                CloseSaveStatus::Saving:
                if (gui_manager_ &&
                    gui_manager_->isForceExit()) {
                    project_lifecycle_
                        ->markApplicationClosePending();
                    project_lifecycle_
                        ->setSuppressTrainingAdoption(
                            true);
                    return finish_close();
                }
                if (!close_save_notice_posted_) {
                    close_save_notice_posted_ = true;
                    lfs::ErrorBus::instance().publish(
                        makeFrameNotification(
                            lfs::ErrorCode::Unavailable,
                            lfs::ErrorDomain::App,
                            lfs::Severity::Info,
                            lfs::ErrorSurface::
                                StatusOnly,
                            "Saving project before exit...",
                            "The window will close after the durable .licht head is published.",
                            {},
                            LFS_SOURCE_SITE_CURRENT()));
                }
                window_manager_->cancelClose();
                return false;
            case project::ProjectLifecycle::
                CloseSaveStatus::Failed: {
                const auto detail = project_lifecycle_->closeSaveError();
                abandonSaveAndExitAttempt();
                project_lifecycle_->publishSaveFailure(lfs::make_error(lfs::ErrorInit{
                                                           .code = lfs::ErrorCode::Unavailable,
                                                           .domain = lfs::ErrorDomain::IO,
                                                           .detail = detail,
                                                           .detection = LFS_SOURCE_SITE_CURRENT()}),
                                                       {.regenerate_preview = false});
                return false;
            }
            case project::ProjectLifecycle::
                CloseSaveStatus::NeedsPrompt:
                break;
            }
        } else {
            return finish_close();
        }

        if (!gui_manager_) {
            LOG_ERROR(
                "A dirty project could not be saved and no GUI prompt is available; refusing to close");
            window_manager_->cancelClose();
            return false;
        }
        if (!gui_manager_->isExitConfirmationPending()) {
            gui_manager_->requestExitConfirmation(false);
        }
        window_manager_->cancelClose();
        return false;
    }

    void VisualizerImpl::shutdown() {
        // On every quit path, before the MCP server joins its handlers: their shader waits end.
        if (shader_service_)
            shader_service_->stop();
        if (trainer_manager_ &&
            (trainer_manager_->isTrainingActive() || trainer_manager_->isCompletionPending())) {
            LOG_CRITICAL("Shutdown reached before the training worker was reaped");
            return;
        }

        beginShutdown();
        if (data_loader_)
            data_loader_->discardStartupCheckpoint();

        // Retire any in-flight Vulkan frames and detach VkSplat/viewport descriptors
        // from CUDA external memory BEFORE hiding the window or destroying the trainer.
        // Otherwise destroying Trainer/SplatData/GlobalArenaManager while a Vulkan frame
        // is still executing causes VK_ERROR_DEVICE_LOST (-4) and a multi-second GPU reset.
        if (gui_manager_) {
            gui_manager_->shutdownViewportCompositors();
        }
        offscreen_renderer_.reset();
        if (rendering_manager_) {
            rendering_manager_->releaseSceneModelResources();
        }
        if (window_manager_) {
            window_manager_->hideWindow();
        }

        if (trainer_manager_) {
            trainer_manager_.reset();
        }
        training_memory_detail::shutdownHeapTrimWorker();

        // Cancel any running modal operator while the tool context is still
        // alive: a modal's cancel/destructor path may reach back into a tool
        // (e.g. the depth-window drag latch), and the tools hold raw pointers
        // to this context.
        op::operators().cancelModalOperator();

        // Clean up tool context
        tool_context_.reset();

        op::undoHistory().clear();

        tools_initialized_ = false;
    }

    void VisualizerImpl::undo() {
        if (scene_manager_) {
            scene_manager_->completePendingSelectionCounts();
        }
        op::undoHistory().undo();
    }

    void VisualizerImpl::redo() {
        if (scene_manager_) {
            scene_manager_->completePendingSelectionCounts();
        }
        op::undoHistory().redo();
    }

    void VisualizerImpl::run() {
        main_loop_->run();
    }

    void VisualizerImpl::setParameters(const lfs::core::param::TrainingParameters& params) {
        data_loader_->setParameters(params);
        if (parameter_manager_) {
            parameter_manager_->setSessionDefaults(params);
        }
        pending_auto_train_ = params.optimization.auto_train && !params.slam_capture_path.has_value();
        if (options_.deferred_startup) {
            pending_startup_camera_import_ = params.import_cameras_path;
            pending_startup_checkpoint_ = params.resume_checkpoint;
        }
        pending_view_paths_ = params.view_paths;
        pending_dataset_path_ = params.dataset.data_path;
        pending_slam_capture_path_ = params.slam_capture_path.value_or(std::filesystem::path{});
        pending_slam_calibration_path_ = params.slam_capture_path ? params.slam_calibration : std::filesystem::path{};
        pending_slam_output_path_ = params.slam_capture_path ? params.dataset.output_path : std::filesystem::path{};
        pending_slam_auto_start_ = params.slam_capture_path.has_value() && params.optimization.auto_train;

        if (params.cli_bg_color_set && rendering_manager_) {
            auto render_settings = rendering_manager_->getSettings();
            const auto& color = params.optimization.bg_color;
            render_settings.background_color = glm::vec3(color[0], color[1], color[2]);
            rendering_manager_->updateSettings(render_settings);
        }
    }

    std::expected<void, std::string> VisualizerImpl::loadPLY(const std::filesystem::path& path) {
        LOG_TIMER("LoadPLY");

        // Ensure full initialization before loading PLY
        // This will only initialize once due to the guard in initialize()
        if (!initialize()) {
            return std::unexpected("Failed to initialize visualizer");
        }

        LOG_INFO("Loading PLY file: {}", lfs::core::path_to_utf8(path));
        if (trainer_manager_ &&
            (trainer_manager_->isTrainingActive() ||
             trainer_manager_->isCompletionPending())) {
            return std::unexpected("Cannot replace the scene until training has stopped.");
        }
        return data_loader_->loadPLY(path);
    }

    std::expected<void, std::string> VisualizerImpl::addSplatFile(const std::filesystem::path& path) {
        if (!initialize()) {
            return std::unexpected("Failed to initialize visualizer");
        }
        try {
            data_loader_->addSplatFileToScene(path);
            return {};
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Failed to add splat file: {}", e.what()));
        }
    }

    std::expected<void, std::string> VisualizerImpl::loadDataset(const std::filesystem::path& path) {
        LOG_TIMER("LoadDataset");

        if (!initialize()) {
            return std::unexpected("Failed to initialize visualizer");
        }

        LOG_INFO("Loading dataset: {}", lfs::core::path_to_utf8(path));
        if (trainer_manager_ &&
            (trainer_manager_->isTrainingActive() ||
             trainer_manager_->isCompletionPending())) {
            return std::unexpected("Cannot replace the scene until training has stopped.");
        }
        if (project_lifecycle_ &&
            project_lifecycle_->hasSourcePath() &&
            !project_lifecycle_->isBlankProject()) {
            // Keep invalid imports from discarding the current project. The
            // loader below still reports validation failures through its events.
            auto params = data_loader_->getParameters();
            params.dataset.data_path = path;
            if (lfs::training::validateDatasetPath(params) &&
                !resetUntitledSessionForReplaceLoad()) {
                return std::unexpected("Failed to reset the project for dataset replacement.");
            }
        }
        return data_loader_->loadDataset(path);
    }

    std::expected<void, std::string> VisualizerImpl::loadCheckpointForTraining(const std::filesystem::path& path) {
        LOG_TIMER("LoadCheckpointForTraining");

        // Ensure full initialization before loading checkpoint
        if (!initialize()) {
            return std::unexpected("Failed to initialize visualizer");
        }

        LOG_INFO("Loading checkpoint for training: {}", lfs::core::path_to_utf8(path));
        auto result = data_loader_->loadCheckpointForTraining(path);
        if (result)
            clearPendingStartupScenePaths();
        return result;
    }

    void VisualizerImpl::clearPendingStartupScenePaths() {
        pending_view_paths_.clear();
        pending_dataset_path_.clear();
        pending_slam_capture_path_.clear();
        pending_slam_calibration_path_.clear();
        pending_slam_output_path_.clear();
        pending_slam_auto_start_ = false;
    }

    void VisualizerImpl::consolidateModels() {
        scene_manager_->consolidateNodeModels();
    }

    std::expected<void, std::string> VisualizerImpl::clearScene() {
        if (!data_loader_) {
            return std::unexpected("No data loader available");
        }

        if (scene_manager_ && scene_manager_->canClearScene() && gui_manager_ &&
            gui_manager_->asyncTasks().deferSceneReplacement([this] {
                if (auto result = clearScene(); !result)
                    LOG_ERROR("Deferred scene clear failed: {}", result.error());
            }))
            return {};
        if (scene_manager_ && scene_manager_->canClearScene()) {
            if (rendering_manager_ && op::modelAlignmentSession())
                op::operators().cancelModalOperator();
            data_loader_->cancelPendingImports();
            if (gui_manager_)
                gui_manager_->asyncTasks().cancelImport(false);
        }
        if (data_loader_->clearScene()) {
            return {};
        }

        if (trainer_manager_ && scene_manager_ &&
            scene_manager_->getContentType() == SceneManager::ContentType::Dataset &&
            !trainer_manager_->canPerform(TrainingAction::ClearScene)) {
            return std::unexpected(
                std::string(trainer_manager_->getActionBlockedReason(TrainingAction::ClearScene)));
        }

        return std::unexpected("Scene clear request was rejected");
    }

    bool VisualizerImpl::shouldDeferProjectSwitchForTraining() const {
        return trainer_manager_ &&
               (trainer_manager_->isTrainingActive() ||
                !trainer_manager_->canPerform(TrainingAction::ClearScene) ||
                trainer_manager_->isCompletionPending());
    }

    void VisualizerImpl::requestStopThenPendingAction() {
        if (!trainer_manager_) {
            return;
        }
        trainer_manager_->suppressCompletionNotification();
        if (trainer_manager_->canStop()) {
            trainer_manager_->stopTraining();
        }
    }

    bool VisualizerImpl::deferLoadFileForTraining(
        const lfs::core::events::cmd::LoadFile& cmd) {
        if (pending_training_action_ ==
                PendingTrainingAction::CloseSave ||
            pending_training_action_ ==
                PendingTrainingAction::CloseDiscard) {
            return true;
        }
        if (pending_training_action_ ==
            PendingTrainingAction::CreateProject) {
            auto queued = cmd;
            queued.stop_training = false;
            pending_load_files_.push_back(std::move(queued));
            return true;
        }
        if (!cmd.stop_training) {
            return false;
        }
        const bool already_queued =
            pending_training_action_ ==
            PendingTrainingAction::LoadDataset;
        if (!already_queued &&
            !shouldDeferProjectSwitchForTraining()) {
            return false;
        }
        auto queued = cmd;
        queued.stop_training = false;
        pending_load_files_.push_back(std::move(queued));
        if (already_queued) {
            return true;
        }
        pending_training_action_ =
            PendingTrainingAction::LoadDataset;
        requestStopThenPendingAction();
        return true;
    }

    bool VisualizerImpl::loadFileWouldReplaceScene(
        const bool is_dataset,
        const bool replace) const {
        if (is_dataset || replace) {
            return true;
        }
        return scene_manager_ &&
               scene_manager_->getContentType() ==
                   SceneManager::ContentType::Dataset;
    }

    bool VisualizerImpl::resetUntitledSessionForReplaceLoad(const bool cancel_pending_import) {
        if (!project_lifecycle_) {
            return true;
        }
        if (project_lifecycle_->isBlankProject()) {
            return true;
        }
        if (project_lifecycle_->isBlankUntitledSession()) {
            return true;
        }
        if (gui_manager_ && cancel_pending_import) {
            gui_manager_->asyncTasks().cancelImport();
        }
        std::optional<lfs::io::project::ParameterManagerSnapshot>
            parameter_snapshot;
        std::optional<ParameterManager::CameraMaskAutoState> camera_mask_auto_state;
        bool parameters_dirty = false;
        if (auto* const param_mgr = getParameterManager();
            param_mgr && param_mgr->ensureLoaded()) {
            parameters_dirty = param_mgr->isDirty();
            camera_mask_auto_state = param_mgr->captureCameraMaskAutoState();
            if (auto captured =
                    param_mgr->capturePendingProjectState();
                captured) {
                parameter_snapshot = std::move(*captured);
            }
        }
        lfs::core::param::TrainingParameters loader_params;
        if (data_loader_) {
            loader_params = data_loader_->getParameters();
        }
        if (auto created = project_lifecycle_->newProject(
                ProjectSwitchDisposition::DiscardChanges, project::ProjectLifecycle::NewProjectPurpose::ReplaceLoad);
            !created) {
            LOG_ERROR(
                "Replace-load session reset failed: {}",
                lfs::format_for_developer(created.error()));
            return false;
        }
        if (auto* const param_mgr = getParameterManager();
            param_mgr && parameter_snapshot) {
            param_mgr->installValidatedPendingProjectState(
                *parameter_snapshot);
            if (camera_mask_auto_state) {
                param_mgr->restoreCameraMaskAutoState(*camera_mask_auto_state);
            }
            if (parameters_dirty) {
                param_mgr->markDirty();
            }
        }
        if (data_loader_) {
            data_loader_->setParameters(loader_params);
        }
        return true;
    }

    bool VisualizerImpl::loadFileWipeWouldNeedConfirmation(
        const bool is_dataset,
        const bool replace,
        const bool discard_changes) {
        if (discard_changes) {
            return false;
        }
        if (!loadFileWouldReplaceScene(is_dataset, replace)) {
            return false;
        }
        const bool dirty =
            project_lifecycle_ &&
            project_lifecycle_->hasDirtyProject();
        const bool training =
            trainer_manager_ &&
            (trainer_manager_->isTrainingActive() ||
             trainer_manager_->isCompletionPending());
        return dirty || training;
    }

    bool VisualizerImpl::preflightLoadFileWipe(
        const lfs::core::events::cmd::LoadFile& cmd) {
        if (!loadFileWipeWouldNeedConfirmation(
                cmd.is_dataset, cmd.replace, cmd.discard_changes)) {
            return false;
        }
        std::function<void(bool)> continue_load;
        // Replay a single dataset request with its options after confirmation.
        if (cmd.preserve_view || cmd.ply_sequence_fps > 0.0f || (cmd.is_dataset && cmd.paths.empty())) {
            continue_load = [cmd](bool stop_training) {
                auto confirmed = cmd;
                confirmed.discard_changes = true;
                confirmed.stop_training = stop_training;
                confirmed.emit();
            };
        }
        lfs::core::events::cmd::ShowLoadFileConfirmation{
            .paths = cmd.paths.empty() ? std::vector<std::filesystem::path>{cmd.path} : cmd.paths,
            .is_dataset = cmd.is_dataset,
            .replace = cmd.replace,
            .user_batch = cmd.user_batch,
            .continue_load = std::move(continue_load)}
            .emit();
        return true;
    }

    void VisualizerImpl::handleNewProject(
        const ProjectSwitchDisposition disposition,
        const bool stop_training) {
        if (pending_training_action_ ==
                PendingTrainingAction::CloseSave ||
            pending_training_action_ ==
                PendingTrainingAction::CloseDiscard) {
            return;
        }
        if (!project_lifecycle_) {
            return;
        }
        if (auto preflight =
                project_lifecycle_
                    ->preflightSwitch(
                        disposition, stop_training);
            !preflight) {
            if (isDirtyProjectSwitchError(
                    preflight.error())) {
                lfs::core::events::cmd::
                    ShowProjectSwitchConfirmation{
                        .new_project = true,
                        .path = {},
                        .stop_training = stop_training}
                        .emit();
                return;
            }
            if (!stop_training &&
                isTrainingProjectSwitchError(
                    preflight.error()) &&
                trainer_manager_ &&
                trainer_manager_->isTrainingActive()) {
                lfs::core::events::cmd::
                    ShowStopTrainingConfirmation{
                        .new_project = true,
                        .path = {},
                        .discard_changes =
                            disposition ==
                            ProjectSwitchDisposition::
                                DiscardChanges}
                        .emit();
                return;
            }
            LOG_ERROR(
                "New Project preflight failed: {}",
                lfs::format_for_developer(
                    preflight.error()));
            lfs::Error contextual = preflight.error();
            lfs::ErrorBus::instance().publish(lfs::ErrorNotification{
                .error = std::move(contextual).with_context(gui::error_op::kNewProject, LFS_SOURCE_SITE_CURRENT()),
                .surface = lfs::ErrorSurface::Toast,
                .actions = {},
                .operation_id = lfs::OperationId::generate(),
            });
            return;
        }
        if (gui_manager_) {
            if (data_loader_)
                data_loader_->rejectPendingImports(LOC("file_drop.cancelled_by_new_project"));
            gui_manager_->asyncTasks().cancelImport(false);
        }

        pending_view_paths_.clear();
        pending_dataset_path_.clear();
        pending_slam_capture_path_.clear();
        pending_slam_calibration_path_.clear();
        pending_slam_output_path_.clear();
        pending_slam_auto_start_ = false;
        pending_auto_train_ = false;
        pending_open_path_.clear();
        if (pending_training_action_ == PendingTrainingAction::Reset) {
            pending_training_action_ = PendingTrainingAction::None;
        }

        if (shouldDeferProjectSwitchForTraining()) {
            pending_training_action_ = PendingTrainingAction::NewProject;
            pending_new_project_disposition_ =
                disposition;
            requestStopThenPendingAction();
            return;
        }

        pending_training_action_ = PendingTrainingAction::None;
        performNewProject(disposition);
    }

    void VisualizerImpl::performNewProject(
        const ProjectSwitchDisposition disposition) {
        keep_asset_manager_open_after_restore_ = false;
        if (!project_lifecycle_) {
            return;
        }
        if (auto created =
                project_lifecycle_->newProject(
                    disposition);
            !created) {
            LOG_ERROR(
                "New Project failed: {}",
                lfs::format_for_developer(
                    created.error()));
            lfs::Error contextual = created.error();
            lfs::ErrorBus::instance().publish(lfs::ErrorNotification{
                .error = std::move(contextual).with_context(gui::error_op::kNewProject, LFS_SOURCE_SITE_CURRENT()),
                .surface = lfs::ErrorSurface::Toast,
                .actions = {},
                .operation_id = lfs::OperationId::generate(),
            });
        }
    }

    lfs::Result<void> VisualizerImpl::handleCreateProject(
        const std::filesystem::path& path,
        const ProjectSwitchDisposition disposition,
        const bool stop_training,
        const bool allow_existing_destination_replacement) {
        if (pending_training_action_ ==
                PendingTrainingAction::CloseSave ||
            pending_training_action_ ==
                PendingTrainingAction::CloseDiscard) {
            return visualizerFailure<void>(
                lfs::ErrorCode::FailedPrecondition,
                "The current project is still being saved.",
                "Project creation waits for the close save to finish",
                "project.save");
        }
        if (!project_lifecycle_) {
            return visualizerFailure<void>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        if (auto destination =
                project_lifecycle_->preflightCreateDestination(
                    path, allow_existing_destination_replacement);
            !destination) {
            LOG_ERROR(
                "Create Project destination preflight failed: {}",
                lfs::format_for_developer(destination.error()));
            if (destination.error().code() !=
                lfs::ErrorCode::AlreadyExists) {
                lfs::Error contextual = destination.error();
                lfs::ErrorBus::instance().publish(lfs::ErrorNotification{
                    .error = std::move(contextual).with_context(gui::error_op::kNewProject, LFS_SOURCE_SITE_CURRENT()),
                    .surface = lfs::ErrorSurface::Toast,
                    .actions = {},
                    .operation_id = lfs::OperationId::generate(),
                });
            }
            return destination;
        }
        if (auto preflight = project_lifecycle_->preflightSwitch(
                disposition, stop_training);
            !preflight) {
            if (isDirtyProjectSwitchError(preflight.error())) {
                lfs::core::events::cmd::ShowProjectSwitchConfirmation{
                    .new_project = true,
                    .path = {},
                    .create_path = path,
                    .allow_existing_destination_replacement =
                        allow_existing_destination_replacement,
                    .stop_training = stop_training}
                    .emit();
                return preflight;
            }
            if (!stop_training &&
                isTrainingProjectSwitchError(preflight.error()) &&
                trainer_manager_ &&
                trainer_manager_->isTrainingActive()) {
                lfs::core::events::cmd::ShowStopTrainingConfirmation{
                    .new_project = true,
                    .path = {},
                    .discard_changes =
                        disposition ==
                        ProjectSwitchDisposition::DiscardChanges,
                    .create_path = path,
                    .allow_existing_destination_replacement =
                        allow_existing_destination_replacement}
                    .emit();
                return preflight;
            }
            LOG_ERROR(
                "Create Project preflight failed: {}",
                lfs::format_for_developer(preflight.error()));
            lfs::Error contextual = preflight.error();
            lfs::ErrorBus::instance().publish(lfs::ErrorNotification{
                .error = std::move(contextual).with_context(gui::error_op::kNewProject, LFS_SOURCE_SITE_CURRENT()),
                .surface = lfs::ErrorSurface::Toast,
                .actions = {},
                .operation_id = lfs::OperationId::generate(),
            });
            return preflight;
        }
        if (gui_manager_) {
            if (data_loader_)
                data_loader_->rejectPendingImports(LOC("file_drop.cancelled_by_project_switch"));
            gui_manager_->asyncTasks().cancelImport(false);
        }
        pending_view_paths_.clear();
        pending_dataset_path_.clear();
        pending_slam_capture_path_.clear();
        pending_slam_calibration_path_.clear();
        pending_slam_output_path_.clear();
        pending_slam_auto_start_ = false;
        pending_auto_train_ = false;
        if (shouldDeferProjectSwitchForTraining()) {
            pending_training_action_ =
                PendingTrainingAction::CreateProject;
            pending_create_project_path_ = path;
            pending_create_allow_existing_destination_replacement_ =
                allow_existing_destination_replacement;
            pending_new_project_disposition_ = disposition;
            requestStopThenPendingAction();
            return visualizerFailure<void>(
                lfs::ErrorCode::FailedPrecondition,
                "The project could not be created yet.",
                "Project creation waits for training to stop",
                "project.create_pending");
        }
        pending_training_action_ = PendingTrainingAction::None;
        pending_create_project_path_.clear();
        pending_create_allow_existing_destination_replacement_ = false;
        return performCreateProject(
            path, disposition, allow_existing_destination_replacement);
    }

    lfs::Result<void> VisualizerImpl::performCreateProject(
        const std::filesystem::path& path,
        const ProjectSwitchDisposition disposition,
        const bool allow_existing_destination_replacement) {
        keep_asset_manager_open_after_restore_ = false;
        if (!project_lifecycle_) {
            return visualizerFailure<void>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        if (auto created = project_lifecycle_->createProjectAt(
                path, disposition,
                allow_existing_destination_replacement);
            !created) {
            LOG_ERROR(
                "Create Project failed: {}",
                lfs::format_for_developer(created.error()));
            lfs::Error contextual = created.error();
            lfs::ErrorBus::instance().publish(lfs::ErrorNotification{
                .error = std::move(contextual).with_context(gui::error_op::kNewProject, LFS_SOURCE_SITE_CURRENT()),
                .surface = lfs::ErrorSurface::Toast,
                .actions = {},
                .operation_id = lfs::OperationId::generate(),
            });
            return created;
        }
        return {};
    }

    void VisualizerImpl::handleOpenProject(
        const std::filesystem::path& path,
        const ProjectSwitchDisposition disposition,
        const bool stop_training,
        const bool keep_asset_manager_open) {
        if (pending_training_action_ ==
                PendingTrainingAction::CloseSave ||
            pending_training_action_ ==
                PendingTrainingAction::CloseDiscard) {
            return;
        }
        if (!project_lifecycle_) {
            return;
        }
        if (auto preflight =
                project_lifecycle_
                    ->preflightSwitch(
                        disposition, stop_training);
            !preflight) {
            if (isDirtyProjectSwitchError(
                    preflight.error())) {
                lfs::core::events::cmd::
                    ShowProjectSwitchConfirmation{
                        .new_project = false,
                        .path = path,
                        .keep_asset_manager_open =
                            keep_asset_manager_open,
                        .stop_training = stop_training}
                        .emit();
                return;
            }
            if (!stop_training &&
                isTrainingProjectSwitchError(
                    preflight.error()) &&
                trainer_manager_ &&
                trainer_manager_->isTrainingActive()) {
                lfs::core::events::cmd::
                    ShowStopTrainingConfirmation{
                        .new_project = false,
                        .path = path,
                        .discard_changes =
                            disposition ==
                            ProjectSwitchDisposition::
                                DiscardChanges,
                        .keep_asset_manager_open =
                            keep_asset_manager_open}
                        .emit();
                return;
            }
            LOG_ERROR(
                "Open Project preflight failed: {}",
                lfs::format_for_developer(
                    preflight.error()));
            lfs::Error contextual = preflight.error();
            lfs::ErrorBus::instance().publish(lfs::ErrorNotification{
                .error = std::move(contextual).with_context(gui::error_op::kOpenProject, LFS_SOURCE_SITE_CURRENT()),
                .surface = lfs::ErrorSurface::Toast,
                .actions = {},
                .operation_id = lfs::OperationId::generate(),
            });
            return;
        }
        if (shouldDeferProjectSwitchForTraining()) {
            pending_training_action_ =
                PendingTrainingAction::OpenProject;
            pending_open_path_ = path;
            pending_open_disposition_ = disposition;
            pending_open_keep_asset_manager_open_ =
                keep_asset_manager_open;
            requestStopThenPendingAction();
            return;
        }

        pending_training_action_ = PendingTrainingAction::None;
        performOpenProject(
            path, disposition,
            keep_asset_manager_open);
    }

    void VisualizerImpl::performOpenProject(
        const std::filesystem::path& path,
        const ProjectSwitchDisposition disposition,
        const bool keep_asset_manager_open) {
        keep_asset_manager_open_after_restore_ =
            keep_asset_manager_open;
        if (auto opened = projectOpen(path, disposition);
            !opened) {
            keep_asset_manager_open_after_restore_ = false;
            if (isDirtyProjectSwitchError(
                    opened.error())) {
                lfs::core::events::cmd::
                    ShowProjectSwitchConfirmation{
                        .new_project = false,
                        .path = path,
                        .keep_asset_manager_open =
                            keep_asset_manager_open}
                        .emit();
                return;
            }
            LOG_ERROR(
                "Open Project failed: {}",
                lfs::format_for_developer(
                    opened.error()));
            lfs::Error contextual = opened.error();
            lfs::ErrorBus::instance().publish(lfs::ErrorNotification{
                .error = std::move(contextual).with_context(gui::error_op::kOpenProject, LFS_SOURCE_SITE_CURRENT()),
                .surface = lfs::ErrorSurface::Toast,
                .actions = {},
                .operation_id = lfs::OperationId::generate(),
            });
        }
    }

    void VisualizerImpl::resetDepthFilters() {
        if (selection_tool_)
            selection_tool_->resetDepthFilterForNewScene();
        if (!rendering_manager_)
            return;
        const ViewSettings defaults;
        for (const auto id : screen_service_.screen().views()) {
            rendering_manager_->editViewSettings(id.value, [&](ViewSettings& settings) {
                settings.depth_filter_enabled = defaults.depth_filter_enabled;
                settings.depth_filter_transform = defaults.depth_filter_transform;
                settings.depth_filter_min = defaults.depth_filter_min;
                settings.depth_filter_max = defaults.depth_filter_max;
            });
        }
    }

    void VisualizerImpl::resetProjectState(const bool reset_panel_registry) {
        if (input_controller_)
            input_controller_->setNavigationUpAxis(NavigationUpAxis::LegacyY);
        resetDepthFilters();
        if (trainer_manager_) {
            trainer_manager_->clearRestoredProjectMetrics();
        }
        if (auto* const param_mgr = services().paramsOrNull()) {
            param_mgr->clearSession();
        }
        // Every project reset clears native schedule state, independent of panel-registry lifetime.
        if (trainer_manager_)
            trainer_manager_->clearAutoScheduleSession();

        if (data_loader_) {
            data_loader_->setParameters({});
        }
        python::bump_scene_generation();

        pending_view_paths_.clear();
        pending_dataset_path_.clear();
        pending_slam_capture_path_.clear();
        pending_slam_calibration_path_.clear();
        pending_slam_output_path_.clear();
        pending_slam_auto_start_ = false;
        pending_auto_train_ = false;
        pending_training_action_ = PendingTrainingAction::None;
        pending_training_action_posted_ = false;
        pending_new_project_disposition_ =
            ProjectSwitchDisposition::RequireClean;
        pending_open_path_.clear();
        pending_open_disposition_ =
            ProjectSwitchDisposition::RequireClean;
        pending_open_keep_asset_manager_open_ = false;
        pending_create_project_path_.clear();
        pending_create_allow_existing_destination_replacement_ = false;
        pending_load_files_.clear();
        gui_session_restore_.clear();
        pending_project_tools_restore_.reset();
        hydration_terminal_restore_ticket_.reset();
        retained_project_session_ = {};
        camera_bookmarks_.clear();
        if (shader_service_)
            shader_service_->clear();
        if (reset_panel_registry) {
            gui::PanelRegistry::instance()
                .reset_project_state();
        }
    }

    lfs::Result<
        lfs::io::project::ProjectSessionChapters>
    VisualizerImpl::captureProjectSession(
        lfs::io::project::ReferencesChapter* references,
        const std::filesystem::path& project_root,
        const std::span<const lfs::core::Uuid>
            omit_node_uuids) const {
        return project::captureGuiSession(
            *this, retained_project_session_,
            camera_bookmarks_, references,
            project_root, omit_node_uuids);
    }

    project::GuiSessionRestoreTicket VisualizerImpl::
        stagePreparedProjectSessionRestore(
            project::PreparedGuiSessionRestore
                prepared) {
        const auto ticket = gui_session_restore_.stagePrepared(
            std::move(prepared));
        tryApplyProjectSessionRestore();
        return ticket;
    }

    void VisualizerImpl::
        tryApplyProjectSessionRestore() {
        auto prepared =
            gui_session_restore_.takeReady(hydration_terminal_restore_ticket_ && gui_session_restore_.isCurrent(*hydration_terminal_restore_ticket_));
        if (!prepared)
            return;
        auto retained = prepared->chapters;
        const auto ticket = prepared->ticket;
        // Asset Manager project drops keep the source panel open, so retain
        // its live width instead of replacing it with the target project's.
        const bool keep_asset_manager_open = std::exchange(
            keep_asset_manager_open_after_restore_, false);
        const bool was_applying_session_restore =
            applying_project_session_restore_.exchange(
                true, std::memory_order_acq_rel);
        project::applyGuiSession(
            *this, *prepared, camera_bookmarks_);
        applying_project_session_restore_.store(
            was_applying_session_restore, std::memory_order_release);
        if (keep_asset_manager_open) {
            auto& panels =
                gui::PanelRegistry::instance();
            panels.set_panel_enabled(
                "lfs.asset_manager", true);
            panels.bring_panel_to_front(
                "lfs.asset_manager");
        }
        pending_project_tools_restore_ =
            std::move(*prepared);
        retained_project_session_ =
            std::move(retained);
        LOG_INFO(
            "Applied GUIL/VIEW/EDTR/SEQR/METR after first GUI frame and panel registration revision {}",
            gui_session_restore_
                .panelsRegistrationRevision());
        // Tools apply from whichever of owner-ready and hydration-terminal
        // finishes last for this ticket.
        if (hydration_terminal_restore_ticket_ == ticket &&
            ticket != 0) {
            tryApplyProjectSessionTools(ticket);
        }
    }

    void VisualizerImpl::tryApplyProjectSessionTools(
        const project::GuiSessionRestoreTicket ticket) {
        if (!pending_project_tools_restore_ ||
            pending_project_tools_restore_->ticket != ticket) {
            return;
        }
        auto prepared =
            std::move(*pending_project_tools_restore_);
        pending_project_tools_restore_.reset();
        editor_context_.update(
            scene_manager_.get(), trainer_manager_.get());
        const bool was_applying_session_restore =
            applying_project_session_restore_.exchange(
                true, std::memory_order_acq_rel);
        project::applyGuiSessionTools(*this, prepared);
        applying_project_session_restore_.store(
            was_applying_session_restore, std::memory_order_release);
    }

    void VisualizerImpl::noteHydrationTerminalForRestoreTicket(
        const project::GuiSessionRestoreTicket ticket) {
        if (ticket == 0)
            return;
        hydration_terminal_restore_ticket_ = ticket;
        tryApplyProjectSessionRestore();
        tryApplyProjectSessionTools(ticket);
    }

    void VisualizerImpl::noteGuiSessionRestoreOwnerReady(
        const std::uint64_t panels_registration_revision) {
        gui_session_restore_.onFirstGuiFrame();
        gui_session_restore_.onPanelsReady(
            panels_registration_revision);
        tryApplyProjectSessionRestore();
    }

    void VisualizerImpl::bindTrainerProjectSnapshotTarget() {
        if (project_lifecycle_) {
            project_lifecycle_->bindTrainerSnapshotTarget();
        }
    }

    void VisualizerImpl::deactivateProjectTools() {
        if (rendering_manager_ && op::modelAlignmentSession())
            op::operators().cancelModalOperator();
        lfs::core::events::tools::SetToolbarTool{
            .tool_mode = static_cast<int>(ToolType::None)}
            .emit();
        editor_context_.setActiveTool(ToolType::None);
        editor_context_.clearActiveOperator();
        UnifiedToolRegistry::instance().clearActiveTool();
    }

    void VisualizerImpl::wakeMainLoop() const {
        if (window_manager_)
            window_manager_->wakeEventLoop();
    }

    bool VisualizerImpl::postWork(WorkItem work) {
        {
            std::lock_guard lock(work_queue_mutex_);
            if (!accepting_work_)
                return false;
            work_queue_.push_back(std::move(work));
        }

        wakeMainLoop();

        return true;
    }

    bool VisualizerImpl::pumpPostedWorkForProjectWrite() {
        if (!isOnViewerThread()) {
            return false;
        }
        std::vector<WorkItem> work;
        {
            std::lock_guard lock(work_queue_mutex_);
            work.swap(work_queue_);
        }
        if (work.empty()) {
            return false;
        }
        runPostedWork(work, "viewer.project_wait", viewer_thread_id_);
        return true;
    }

    bool VisualizerImpl::postRenderWork(WorkItem work) {
        {
            std::lock_guard lock(work_queue_mutex_);
            if (!accepting_work_)
                return false;
            render_work_queue_.push_back(std::move(work));
        }

        wakeMainLoop();

        return true;
    }

    bool VisualizerImpl::postSceneCaptureWork(WorkItem work) {
        if (!acceptsPostedWork())
            return false;
        if (!scene_capture_jobs_.post(std::move(work)))
            return false;
        wakeMainLoop();
        return true;
    }

    void VisualizerImpl::completeSceneCaptureFrame(const bool frame_recorded) {
        if (!scene_capture_jobs_.hasWork())
            return;
        if (scene_capture_jobs_.hasActive()) {
            if (!frame_recorded)
                scene_capture_jobs_.cancelActive();
            else {
                scene_capture_jobs_.completeFrame();
                rendering_manager_->markDirty(DirtyFlag::CAMERA, FrameReason::AsyncCompletion);
            }
        }
        if (scene_capture_jobs_.hasPending())
            wakeMainLoop();
    }

    bool VisualizerImpl::acceptsPostedWork() const {
        std::lock_guard lock(work_queue_mutex_);
        return accepting_work_;
    }

    void VisualizerImpl::setShutdownRequestedCallback(std::function<void()> callback) {
        std::lock_guard lock(shutdown_callback_mutex_);
        shutdown_requested_callback_ = std::move(callback);
    }

    void VisualizerImpl::set_evaluation_weights_preparer(
        std::function<std::optional<core::nn::WeightFile>(bool allow_download)> preparer) {
        trainer_manager_->set_evaluation_weights_preparer(std::move(preparer));
    }

    VisualizerImpl::ProjectTrainingSessionState
    VisualizerImpl::projectTrainingSessionState() const {
        if (!project_lifecycle_) {
            return {};
        }
        const auto session =
            project_lifecycle_->trainingSessionState();
        ProjectTrainingSessionState state;
        state.available = session.available;
        state.iteration = session.iteration;
        state.max_iterations = session.max_iterations;
        state.strategy = session.strategy;
        state.raster_backend = session.raster_backend;
        state.completed = session.completed;
        state.hydrated = session.hydrated;
        state.restoring = session.restoring;
        state.error = session.error;
        return state;
    }

    lfs::Result<void>
    VisualizerImpl::restoreProjectTrainingSession(
        const bool then_start) {
        if (!project_lifecycle_) {
            return visualizerFailure<void>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->restoreTrainingSession(
            then_start);
    }

    std::expected<void, std::string> VisualizerImpl::startTraining() {
#if LFS_BUILD_TRAINER
        if (project_lifecycle_ && project_lifecycle_->isOpenPending())
            return std::unexpected("Wait for project opening before starting training.");
        if (isTrainingStartPending())
            return {};
        if (!trainer_manager_)
            return std::unexpected("Trainer manager not initialized");
        const auto reject = [this](std::string message) {
            static_cast<void>(trainer_manager_->rejectStart(
                message, lfs::ErrorCode::FailedPrecondition));
            return std::unexpected(std::move(message));
        };
        if (!lfs::core::gpu_backend_available(lfs::core::default_gpu_backend())) {
            return reject("Training requires an available GPU");
        }
        // A loading project has no trainer yet; report the load, not the missing dataset.
        if (project_lifecycle_ && project_lifecycle_->isHydrating()) {
            return reject("Project is still loading. Retry Start after loading completes.");
        }
        // Resume and start share the blocked-action check; a paused run must not bypass it.
        const auto action = trainer_manager_->getState() == TrainingState::Paused ? TrainingAction::Resume : TrainingAction::Start;
        if (!trainer_manager_->canPerform(action)) {
            const std::string message =
                trainer_manager_->isFinished()
                    ? std::format(
                          "Training already completed at iteration {}; starting a new training run requires overwrite consent.",
                          trainer_manager_->getCurrentIteration())
                    : std::string(trainer_manager_->getActionBlockedReason(action));
            lfs::ErrorBus::instance().publish(makeFrameNotification(
                lfs::ErrorCode::FailedPrecondition,
                lfs::ErrorDomain::Training,
                lfs::Severity::Error,
                lfs::ErrorSurface::Modal,
                message, message, {}, LFS_SOURCE_SITE_CURRENT(), "training.start"));
            return reject(message);
        }
        if (project_lifecycle_) {
            const auto session =
                project_lifecycle_->trainingSessionState();
            if (session.available && !session.hydrated) {
                if (auto restored =
                        project_lifecycle_
                            ->restoreTrainingSession(false);
                    !restored) {
                    return reject(std::string(restored.error().user_message()));
                }
                return reject("Project training session is being restored. Retry Start after restoration completes.");
            }
        }
        if (trainer_manager_->isPaused()) {
            if (auto preflight = trainer_manager_->preflightStartParameters(); !preflight) {
                return std::unexpected(std::string(preflight.error().user_message()));
            }
            if (project_lifecycle_) {
                if (auto* const trainer = getTrainer()) {
                    const auto policy =
                        trainer->trainer_project_save_policy();
                    if (!policy.on_completion &&
                        !policy.on_stop_or_error &&
                        !policy.at_step_boundaries) {
                        if (auto prepared =
                                project_lifecycle_
                                    ->prepareTrainingStartProjectAsync([this]() -> lfs::Result<void> {
                                        if (trainer_manager_->isPaused()) {
                                            return trainer_manager_->resumeTraining();
                                        }
                                        return {};
                                    });
                            !prepared) {
                            return reject(std::string(prepared.error().user_message()));
                        }
                        return {};
                    }
                }
            }
            if (auto resumed = trainer_manager_->resumeTraining(); !resumed) {
                return std::unexpected(std::string(resumed.error().user_message()));
            }
            return {};
        }
        if (auto preflight =
                trainer_manager_->preflightStartParameters();
            !preflight) {
            return std::unexpected(std::string(preflight.error().user_message()));
        }
        if (trainer_manager_->hasTrainer() && !trainer_manager_->hasInitializedTrainer()) {
            if (auto preflight = trainer_manager_->preflightFreshStart(); !preflight) {
                const std::string message(preflight.error().user_message());
                lfs::ErrorBus::instance().publish(makeFrameNotification(
                    preflight.error().code(),
                    lfs::ErrorDomain::Training,
                    lfs::Severity::Error,
                    lfs::ErrorSurface::Modal,
                    message, message, {}, LFS_SOURCE_SITE_CURRENT(), "training.start"));
                return std::unexpected(message);
            }
        }
        if (project_lifecycle_) {
            if (auto prepared =
                    project_lifecycle_
                        ->prepareTrainingStartProjectAsync([this]() -> lfs::Result<void> {
                            if (!trainer_manager_->startTraining()) {
                                const std::string reason =
                                    trainer_manager_->getLastError().empty()
                                        ? "The training manager rejected the start request."
                                        : trainer_manager_->getLastError();
                                return visualizerFailure<void>(
                                    lfs::ErrorCode::FailedPrecondition,
                                    reason,
                                    "Training start rejected after project preparation", "training.start");
                            }
                            return {};
                        });
                !prepared) {
                return reject(std::string(prepared.error().user_message()));
            }
            return {};
        }
        if (!trainer_manager_->startTraining()) {
            if (const auto typed = trainer_manager_->lastTrainingError()) {
                return std::unexpected(std::string(typed->user_message()));
            }
            if (!trainer_manager_->getLastError().empty()) {
                return std::unexpected(trainer_manager_->getLastError());
            }
            return std::unexpected("The training manager rejected the start request");
        }
        return {};

#else
        if (trainer_manager_)
            (void)trainer_manager_->rejectStart("Training is not included in this build", lfs::ErrorCode::Unavailable);
        return std::unexpected("Training is not included in this build");
#endif
    }

    std::optional<int>
    VisualizerImpl::trainingStartOverwriteConflict() {
        if (!project_lifecycle_) {
            return std::nullopt;
        }
        return project_lifecycle_
            ->trainingStartOverwriteConflict();
    }

    lfs::Result<void>
    VisualizerImpl::projectSave(
        const bool regenerate_preview) {
        if (!project_lifecycle_) {
            return visualizerFailure<void>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->save(
            regenerate_preview);
    }

    lfs::Result<void>
    VisualizerImpl::projectSaveAs(
        const std::filesystem::path& path,
        const bool regenerate_preview) {
        return projectSaveAs(path, regenerate_preview, false);
    }

    lfs::Result<void>
    VisualizerImpl::projectSaveAs(
        const std::filesystem::path& path,
        const bool regenerate_preview,
        const bool fresh_training_start) {
        if (!project_lifecycle_) {
            return visualizerFailure<void>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->saveAs(
            path, regenerate_preview, false,
            fresh_training_start);
    }

    lfs::Result<void>
    VisualizerImpl::projectCreateAt(
        const std::filesystem::path& path,
        const ProjectSwitchDisposition disposition,
        const bool allow_existing_destination_replacement) {
        if (!project_lifecycle_) {
            return visualizerFailure<void>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->createProjectAt(
            path, disposition,
            allow_existing_destination_replacement);
    }

    lfs::Result<void>
    VisualizerImpl::projectSaveAsExplicit(
        const std::filesystem::path& path,
        const bool regenerate_preview) {
        if (!project_lifecycle_) {
            return visualizerFailure<void>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->saveAs(
            path, regenerate_preview, true);
    }

    lfs::Result<void>
    VisualizerImpl::projectSaveAsFromDialog(
        const std::filesystem::path& path,
        const bool regenerate_preview,
        const bool fresh_training_start) {
        if (!project_lifecycle_) {
            return visualizerFailure<void>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->saveAs(
            path, regenerate_preview, true,
            fresh_training_start);
    }

    bool VisualizerImpl::projectContainsEmbeddedSecrets()
        const {
        return project_lifecycle_ &&
               project_lifecycle_->containsEmbeddedSecrets();
    }

    void VisualizerImpl::abandonSaveAndExitAttempt() {
        pending_close_save_path_.reset();
        if (project_lifecycle_) {
            project_lifecycle_->resetCloseSaveAttempt();
        }
        close_save_notice_posted_ = false;
        if (gui_manager_) {
            gui_manager_->setForceExit(false);
            gui_manager_->dismissExitConfirmation();
        }
        if (window_manager_) {
            window_manager_->cancelClose();
        }
    }

    void VisualizerImpl::armStopSaveAndExit(
        std::optional<std::filesystem::path>
            untitled_destination) {
        if (gui_manager_) {
            gui_manager_->setForceExit(false);
            gui_manager_->dismissExitConfirmation();
        }
        if (project_lifecycle_) {
            project_lifecycle_
                ->markApplicationClosePending();
            project_lifecycle_
                ->setSuppressTrainingAdoption(false);
        }
        if (untitled_destination) {
            pending_close_save_path_ =
                *untitled_destination;
            if (project_lifecycle_) {
                project_lifecycle_
                    ->bindTrainerSnapshotTarget(
                        *untitled_destination, true);
            }
        }
        pending_training_action_ =
            PendingTrainingAction::CloseSave;
        if (trainer_manager_) {
            trainer_manager_->suppressCompletionNotification();
            if (trainer_manager_->canStop()) {
                trainer_manager_->stopTraining();
            }
        }
    }

    void VisualizerImpl::completeSaveAsAndExit(
        const std::filesystem::path& path) {
        if (path.empty()) {
            abandonSaveAndExitAttempt();
            return;
        }
        if (auto saved =
                projectSaveAsFromDialog(path, false);
            !saved) {
            abandonSaveAndExitAttempt();
            if (project_lifecycle_)
                project_lifecycle_->publishSaveFailure(saved.error(), {.destination = path, .save_as = true, .regenerate_preview = false, .replace_approved = true});
            return;
        }
        if (gui_manager_) {
            gui_manager_->dismissExitConfirmation();
        }
        requestApplicationClose();
    }

    void VisualizerImpl::armForceExitCompletionWatcher() {
        if (force_exit_watcher_armed_) {
            return;
        }
        force_exit_watcher_armed_ = true;
        force_exit_wait_expired_.store(
            false, std::memory_order_release);
        force_exit_completion_watcher_ = std::jthread(
            [this](const std::stop_token stop) {
                const auto deadline =
                    std::chrono::steady_clock::now() +
                    force_exit_completion_timeout_;
                while (!stop.stop_requested()) {
                    if (!trainer_manager_ ||
                        !trainer_manager_
                             ->isCompletionPending()) {
                        break;
                    }
                    if (std::chrono::steady_clock::now() >=
                        deadline) {
                        force_exit_wait_expired_.store(
                            true,
                            std::memory_order_release);
                        break;
                    }
                    std::this_thread::sleep_for(
                        std::chrono::milliseconds(50));
                }
                if (!stop.stop_requested()) {
                    requestApplicationClose();
                }
            });
    }

    void VisualizerImpl::stopForceExitCompletionWatcher() {
        if (force_exit_completion_watcher_.joinable()) {
            force_exit_completion_watcher_.request_stop();
            force_exit_completion_watcher_.join();
        }
        force_exit_watcher_armed_ = false;
    }

    lfs::Result<ProjectOpenOutcome>
    VisualizerImpl::projectOpen(
        const std::filesystem::path& path,
        const ProjectSwitchDisposition disposition) {
        if (!project_lifecycle_) {
            return visualizerFailure<ProjectOpenOutcome>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->open(
            path, disposition);
    }

    lfs::Result<ProjectInfo>
    VisualizerImpl::projectGetInfo() {
        if (!project_lifecycle_) {
            return visualizerFailure<ProjectInfo>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->info();
    }

    void VisualizerImpl::projectMarkSessionChapterCommitted(
        const std::string_view chapter) {
        if (chapter == "VIEW" && rendering_manager_ && op::modelAlignmentSession())
            return;
        if (project_lifecycle_ &&
            !applying_project_session_restore_.load(
                std::memory_order_acquire)) {
            project_lifecycle_->markSessionChapterCommitted(chapter);
        }
    }

    void VisualizerImpl::recoverDeferredProjectPayloadsAfterUndo(
        std::vector<lfs::core::Uuid> node_uuids) {
        if (project_lifecycle_) {
            project_lifecycle_->recoverDeferredPayloadsAfterUndo(
                std::move(node_uuids));
        }
    }

    ProjectDisplayInfo VisualizerImpl::projectGetDisplayInfo() {
        return project_lifecycle_ ? project_lifecycle_->displayInfo()
                                  : ProjectDisplayInfo{};
    }

    lfs::Result<std::optional<lfs::io::project::ProjectLicense>>
    VisualizerImpl::projectGetLicense() {
        if (!project_lifecycle_) {
            return visualizerFailure<std::optional<lfs::io::project::ProjectLicense>>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->license();
    }

    lfs::Result<void> VisualizerImpl::projectSetLicense(
        const lfs::io::project::ProjectLicense& license) {
        if (!project_lifecycle_) {
            return visualizerFailure<void>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->setLicense(license);
    }

    lfs::Result<void> VisualizerImpl::projectClearLicense() {
        if (!project_lifecycle_) {
            return visualizerFailure<void>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->clearLicense();
    }

    lfs::Result<void> VisualizerImpl::projectSetPreview(
        const std::span<const std::byte> png_bytes,
        const std::filesystem::path& expected_path,
        std::string expected_project_uuid) {
        if (!project_lifecycle_) {
            return visualizerFailure<void>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->setPreview(
            png_bytes, expected_path,
            std::move(expected_project_uuid));
    }

    lfs::Result<void> VisualizerImpl::applyCameraMask(const core::Uuid& uuid, const std::filesystem::path& image, std::shared_ptr<const std::vector<std::byte>> png, int mask_width, int mask_height) {
        if (!project_lifecycle_)
            return visualizerFailure<void>(lfs::ErrorCode::Unavailable, "Project lifecycle is unavailable.", "Cannot apply camera mask without project lifecycle", "project.lifecycle");
        return project_lifecycle_->applyCameraMask(uuid, image, std::move(png), mask_width, mask_height);
    }

    lfs::Result<ProjectWritePoll>
    VisualizerImpl::projectPollWrite() {
        if (!project_lifecycle_) {
            return visualizerFailure<ProjectWritePoll>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->pollWrite();
    }

    lfs::Result<ProjectTrainingSource>
    VisualizerImpl::projectTrainingSource() {
        if (!project_lifecycle_) {
            return visualizerFailure<ProjectTrainingSource>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->trainingSource();
    }

    bool VisualizerImpl::consumeProjectSaveStarted() {
        return project_save_started_.exchange(false);
    }

    bool VisualizerImpl::consumeProjectCreateSucceeded() {
        return std::exchange(last_project_create_succeeded_, false);
    }

    bool VisualizerImpl::projectCreatePending() const {
        return pending_training_action_ ==
               PendingTrainingAction::CreateProject;
    }

    bool VisualizerImpl::projectOpenPending() const {
        return (project_lifecycle_ && project_lifecycle_->isOpenPending()) ||
               (gui_manager_ && gui_manager_->asyncTasks().sceneReplacementPending()) ||
               pending_training_action_ == PendingTrainingAction::OpenProject;
    }

    void VisualizerImpl::projectWaitWrite() {
        if (!project_lifecycle_) {
            return;
        }
        project_lifecycle_->joinPendingWrite();
    }

    lfs::Result<ProjectMenuInfo>
    VisualizerImpl::projectGetMenuInfo() {
        if (!project_lifecycle_) {
            return visualizerFailure<ProjectMenuInfo>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->menuInfo();
    }

    lfs::Result<void>
    VisualizerImpl::projectClearRecentFiles() {
        if (!project_lifecycle_) {
            return visualizerFailure<void>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->clearRecentProjects();
    }

    lfs::Result<void>
    VisualizerImpl::projectRemoveRecentFile(
        const std::filesystem::path& path) {
        if (!project_lifecycle_) {
            return visualizerFailure<void>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->removeRecentProject(path);
    }

    lfs::Result<bool>
    VisualizerImpl::projectIsDirty() {
        if (!project_lifecycle_) {
            return visualizerFailure<bool>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->isDirty();
    }

    lfs::Result<bool>
    VisualizerImpl::projectHasPath() {
        if (!project_lifecycle_) {
            return visualizerFailure<bool>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->hasSourcePath();
    }

    lfs::Result<bool>
    VisualizerImpl::projectIsBlank() {
        if (!project_lifecycle_) {
            return visualizerFailure<bool>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->isBlankProject();
    }

    lfs::Result<void>
    VisualizerImpl::projectCompact() {
        if (!project_lifecycle_) {
            return visualizerFailure<void>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->compact();
    }

    lfs::Result<void> VisualizerImpl::projectEmbedDataset() {
        if (!project_lifecycle_) {
            return visualizerFailure<void>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle is unavailable.",
                "The visualizer did not initialize its project lifecycle service",
                "project.lifecycle");
        }
        return project_lifecycle_->startDatasetEmbed();
    }

    void VisualizerImpl::performReset() {
        assert(scene_manager_ && scene_manager_->hasDataset() && project_lifecycle_);

        const auto report_failure = [](lfs::Error error) {
            LOG_ERROR("Reset failed: {}", lfs::format_for_developer(error));
            lfs::ErrorBus::instance().publish(lfs::ErrorNotification{
                .error = std::move(error).with_context("training.reset", LFS_SOURCE_SITE_CURRENT()),
                .surface = lfs::ErrorSurface::Toast,
                .actions = {},
                .operation_id = lfs::OperationId::generate(),
            });
        };
        // Reset rebuilds from the dataset and never hydrates a stored checkpoint. The stored
        // session, trainer and loader settings change only once the replacement is in place.
        project::ProjectLifecycle::TrainingAdmission admission(*project_lifecycle_);
        if (!admission)
            return;
        if (isTrainingStartPending())
            return;
        // The restore worker would install the old trainer into the reset scene, and
        // hydration would capture the stored session Reset abandons.
        if (project_lifecycle_ && (project_lifecycle_->trainingSessionState().restoring ||
                                   project_lifecycle_->hydrationInFlight())) {
            LOG_WARN("Cannot reset while the project's stored training session is loading");
            return;
        }
        // A checkpoint paused before its first step stays intact until its replacement is ready.
        if (trainer_manager_ && !trainer_manager_->isPausedBeforeFirstStep() &&
            (trainer_manager_->isTrainingActive() || trainer_manager_->isCompletionPending())) {
            trainer_manager_->suppressCompletionNotification();
            if (pending_training_action_ == PendingTrainingAction::None) {
                pending_training_action_ = PendingTrainingAction::Reset;
            }
            if (trainer_manager_->canStop()) {
                trainer_manager_->stopTraining();
            }
            return;
        }
        auto snapshot = project_lifecycle_->prepareTrainerReplacement();
        if (!snapshot) {
            report_failure(snapshot.error());
            return;
        }
        auto source = project_lifecycle_->resolveTrainingResetSource();
        if (!source) {
            report_failure(source.error());
            return;
        }
        PreparedTrainingReset replacement{*project_lifecycle_, std::move(*snapshot), project_lifecycle_->trainingSessionState().available, {}};
        const auto previous_params = data_loader_->getParameters();
        const bool temporal = source->params.temporal_training;
        const auto& path = source->path;

        const auto preserved_camera = getViewport().camera;
        const auto init_path = previous_params.init_path;
        auto reset_params = source->params;
        if (auto* const param_mgr = services().paramsOrNull(); param_mgr && param_mgr->ensureLoaded()) {
            reset_params = param_mgr->createForDataset(path, {});
            reset_params.temporal_training = temporal;
            if (trainer_manager_) {
                reset_params.dataset = trainer_manager_->getEditableDatasetParams();
                reset_params.dataset.data_path = path;
                reset_params.init_path = init_path;
                reset_params.add_splat_paths = previous_params.add_splat_paths;
                reset_params.add_splat_freeze = previous_params.add_splat_freeze;
                reset_params.freeze_lr_scale = previous_params.freeze_lr_scale;
                reset_params.exclude_frozen_add_splats_from_export = previous_params.exclude_frozen_add_splats_from_export;
            }
        }

        if (temporal)
            reset_params.apply_temporal_defaults();
        if (const auto error = reset_params.validate(); !error.empty()) {
            LOG_ERROR("Reset rejected invalid training parameters: {}", error);
            return;
        }

        const auto restore_camera = [this, &preserved_camera]() {
            getViewport().camera = preserved_camera;
            if (selection_tool_ && selection_tool_->isEnabled()) {
                selection_tool_->syncDepthFilterToCamera(screen_service_.activeView(), getViewport());
            }
            if (rendering_manager_) {
                rendering_manager_->markCameraPoseChanged(rendering_manager_->activeViewId());
            }
            ui::CameraMove{
                .rotation = getViewport().getRotationMatrix(),
                .translation = getViewport().getTranslation()}
                .emit();
            wakeMainLoop();
        };

        std::optional<TrainerManager::AutoScheduleSuspension> schedule_suspension;
        if (trainer_manager_)
            schedule_suspension.emplace(
                trainer_manager_->suspendAutoScheduleReconciliation(/*defer_ready_publication=*/true));
        const auto finish_reset = [&] {
            data_loader_->setParameters(reset_params);
            schedule_suspension.reset();
            restore_camera();
        };

        // These options change the loaded dataset rather than the next training run.
        const bool reload_for_dataset_options = !temporal &&
                                                (reset_params.dataset.min_track_length != previous_params.dataset.min_track_length ||
                                                 reset_params.dataset.images != previous_params.dataset.images ||
                                                 reset_params.dataset.centralize_dataset != previous_params.dataset.centralize_dataset);
        struct CameraMask {
            core::Uuid asset;
            std::filesystem::path path;
            std::shared_ptr<const void> owner;
        };
        const auto bind_mask = [](core::SceneNode& node, const CameraMask& mask) {
            node.camera->set_mask_path(mask.path, mask.asset, mask.owner);
            node.mask_path = core::path_to_utf8(mask.path);
        };
        // A checkpoint paused before its first step has no dataset seed to reset in place.
        if (trainer_manager_ && !reload_for_dataset_options &&
            !trainer_manager_->isPausedBeforeFirstStep()) {
            auto& scene = scene_manager_->getScene();
            std::vector<std::pair<core::Uuid, CameraMask>> missing_masks;
            for (const auto* node : scene.getNodes()) {
                if (!node || !node->camera || !node->camera->mask_asset_uuid())
                    continue;
                std::error_code error;
                if (lfs::core::native_fs::is_regular_file(node->camera->mask_path(), error))
                    continue;
                const auto asset = *node->camera->mask_asset_uuid();
                auto materialized = project_lifecycle_->materializeCameraMask(asset);
                if (!materialized) {
                    LOG_ERROR("Reset could not preserve camera mask: {}", lfs::format_for_developer(materialized.error()));
                    return;
                }
                missing_masks.emplace_back(node->uuid, CameraMask{asset, std::move(materialized->path), std::move(materialized->owner)});
            }
            if (const auto reset = trainer_manager_->resetFromCurrentDataset(reset_params, replacement)) {
                if (*reset) {
                    if (!missing_masks.empty()) {
                        core::Scene::Transaction transaction(scene);
                        for (const auto& [uuid, mask] : missing_masks) {
                            if (auto* node = scene.getNodeByUuid(uuid); node && node->camera)
                                bind_mask(*node, mask);
                        }
                        scene.notifyMutation(core::Scene::MutationType::CAMERA_MASK_CHANGED);
                    }
                    scene_manager_->clearSelection();
                    scene_manager_->syncLearnedSkyboxNode();
                    scene_manager_->showDatasetPointCloud();
                    // Undo entries from the old training graph cannot be replayed after reset.
                    op::undoHistory().clear();
                    finish_reset();
                } else {
                    LOG_ERROR("Reset could not restore the training source while preserving the scene");
                    lfs::ErrorBus::instance().publish(makeFrameNotification(
                        lfs::ErrorCode::Unavailable, lfs::ErrorDomain::App, lfs::Severity::Warning,
                        lfs::ErrorSurface::Toast, LOC("selection.operation_failed_generic"),
                        "Reset could not restore the training source while preserving the scene", {},
                        LFS_SOURCE_SITE_CURRENT(), "training.reset"));
                }
                return;
            }
        }

        const auto preserved_transforms = collectResetTransforms(scene_manager_->getScene());
        // A moved project's live cameras still name the dataset root it was saved with.
        const auto reload_image_path = [&source](const core::Camera& camera) {
            auto image = camera.image_path().lexically_normal();
            if (source->moved_from.empty())
                return image;
            const auto relative = image.lexically_relative(source->moved_from);
            if (relative.empty() || *relative.begin() == "..")
                return image;
            return (source->moved_to / relative).lexically_normal();
        };
        const auto ordered_cameras = [](const core::Scene& scene) {
            std::vector<const core::SceneNode*> nodes;
            for (const auto* node : scene.getNodes()) {
                if (node && node->type == core::NodeType::CAMERA && node->camera && !node->isExternalPreview())
                    nodes.push_back(node);
            }
            std::stable_sort(nodes.begin(), nodes.end(), [](const auto* a, const auto* b) {
                return core::CameraReloadIdentities::less(*a->camera, *b->camera);
            });
            return nodes;
        };
        core::CameraSplitByIdentity preserved_split;
        std::set<core::CameraReloadIdentity> disabled;
        std::map<core::CameraReloadIdentity, CameraMask> masks;
        core::CameraReloadIdentities identities;
        for (const auto* node : ordered_cameras(scene_manager_->getScene())) {
            const auto identity = identities.next(*node->camera, reload_image_path(*node->camera));
            preserved_split.emplace(identity, node->camera->split());
            if (!node->training_enabled)
                disabled.insert(identity);
            if (!node->camera->mask_asset_uuid())
                continue;
            const auto asset = *node->camera->mask_asset_uuid();
            auto materialized = project_lifecycle_->materializeCameraMask(asset);
            if (!materialized) {
                report_failure(materialized.error());
                return;
            }
            masks.emplace(identity, CameraMask{asset, std::move(materialized->path), std::move(materialized->owner)});
        }

        // The saved split survives unchanged evaluation settings. Changed settings apply the
        // editable stride as given, as an explicit stride would.
        const bool keep_split = (reset_params.optimization.holds_out_eval_images() ==
                                     source->params.optimization.holds_out_eval_images() &&
                                 reset_params.dataset.test_every == source->params.dataset.test_every);
        if (!keep_split) {
            core::param::merge_explicit_json_overlay(
                reset_params.overrides.dataset_json,
                std::format(R"({{"test_every":{}}})", reset_params.dataset.test_every));
        }
        const auto* const split = keep_split && !temporal ? &preserved_split : nullptr;

        replacement.prepare_scene = [&](core::Scene& scene) -> lfs::Status {
            const auto prepare_error = [](const std::string_view message) {
                return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::FailedPrecondition,
                    .domain = lfs::ErrorDomain::Training,
                    .user_message = std::string(message),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            };
            core::Scene::Transaction transaction(scene);
            for (const auto& [name, transform] : preserved_transforms) {
                if (scene.getNode(name))
                    scene.setNodeTransform(name, transform);
            }
            core::CameraReloadIdentities restored;
            std::vector<core::Scene::CameraTrainingFlag> flags;
            size_t bound = 0;
            for (const auto* node : ordered_cameras(scene)) {
                const auto key = restored.next(*node->camera, node->camera->image_path());
                if (disabled.contains(key))
                    flags.push_back({.camera_id = node->id, .enabled = false});
                if (const auto mask = masks.find(key); mask != masks.end()) {
                    bind_mask(*scene.getNodeByUuid(node->uuid), mask->second);
                    if (node->camera->mask_asset_uuid() != mask->second.asset ||
                        node->camera->mask_path() != mask->second.path)
                        return prepare_error("Reset could not bind a project camera mask");
                    ++bound;
                }
            }
            if (flags.size() != disabled.size() || bound != masks.size())
                return prepare_error("Reset could not match all disabled or masked cameras");
            if (!flags.empty()) {
                if (const auto result = scene.setCameraTrainingFlags(flags); !result)
                    return prepare_error(cameraTrainingMaskErrorName(result.error()));
            }
            return {};
        };

        auto result = scene_manager_->loadDataset(path, reset_params, split, &replacement);
        if (!result && init_path && !init_path->empty()) {
            auto retry = reset_params;
            retry.init_path.reset();
            result = scene_manager_->loadDataset(path, retry, split, &replacement);
            reset_params.optimization.mask_mode = retry.optimization.mask_mode;
        }
        if (!result) {
            LOG_ERROR("Reset reload failed: {}", result.error());
            restore_camera();
            return;
        }
        finish_reset();
    }

    void VisualizerImpl::handleLoadConfigFile(const std::filesystem::path& path) {
        const bool dataset_editable = !trainer_manager_ || trainer_manager_->isDatasetEditable();
        const bool is_temporal = trainer_manager_ && trainer_manager_->isTemporalTraining();
        auto candidate = parameter_manager_->previewConfigFileImport(path, dataset_editable, is_temporal);
        if (!candidate) {
            state::ConfigLoadFailed{.path = path, .error = std::string(candidate.error().detail())}.emit();
            return;
        }
        if (dataset_editable && scene_manager_ &&
            (scene_manager_->hasDataset() || scene_manager_->getScene().hasTrainingData())) {
            if (auto status = scene_manager_->reconcileCameraMasksForConfigImport(
                    candidate->dataset.camera_masks, candidate->dataset.images);
                !status) {
                state::ConfigLoadFailed{.path = path, .error = std::string(status.error().user_message())}.emit();
                return;
            }
        }
        parameter_manager_->importTrainingParams(
            *candidate, candidate->overrides.has_optimization_key("mask_mode"));
        if (scene_manager_ &&
            (scene_manager_->hasDataset() || scene_manager_->getScene().hasTrainingData())) {
            scene_manager_->reconcileAutoMaskModeAfterConfigImport();
        } else {
            parameter_manager_->syncCameraMaskAutoMode(
                !candidate->dataset.camera_masks.empty(), false, false);
        }
        parameter_manager_->markDirty();

        // Bump scene generation so all panels (e.g. training panel) pick up
        // the new parameter values.  Without this, importing a config after a
        // dataset is already loaded leaves the UI showing stale defaults.
        python::bump_scene_generation();
        if (trainer_manager_)
            trainer_manager_->requestAutoScheduleReconciliation();
        // The scene generation is a view input: refresh it once after import.
        if (rendering_manager_)
            rendering_manager_->markDirty(DirtyFlag::ALL, FrameReason::SceneChange);
    }

    void VisualizerImpl::handleTrainingCompleted([[maybe_unused]] const state::TrainingCompleted& event) {
        if (!isOnViewerThread()) {
            (void)postWork({
                .run = [this, event] { handleTrainingCompleted(event); },
                .cancel = {},
            });
            return;
        }
        if (scene_manager_) {
            auto& scene = scene_manager_->getScene();
            if (const auto* model_node = scene.getNodeByUuid(scene.getTrainingModelNodeUuid());
                model_node && !model_node->visible) {
                scene.setNodeVisibility(model_node->id, true);
            }
            scene_manager_->syncLearnedSkyboxNode();
        }

        pending_training_completion_refresh_frames_ = 3;
        if (rendering_manager_) {
            rendering_manager_->markDirty(DirtyFlag::ALL, lfs::vis::FrameReason::SceneChange);
        }
        wakeMainLoop();
        schedulePendingTrainingAction();
    }

    void VisualizerImpl::schedulePendingTrainingAction() {
        if (pending_training_action_ == PendingTrainingAction::None || pending_training_action_posted_) {
            return;
        }
        pending_training_action_posted_ = postWork({
            .run = [this] { performPendingTrainingAction(); },
            .cancel = [this] { pending_training_action_posted_ = false; },
        });
    }

    void VisualizerImpl::performPendingTrainingAction() {
        pending_training_action_posted_ = false;
        const auto action = std::exchange(pending_training_action_, PendingTrainingAction::None);
        switch (action) {
        case PendingTrainingAction::Reset:
            performReset();
            break;
        case PendingTrainingAction::NewProject:
            performNewProject(
                pending_new_project_disposition_);
            pending_new_project_disposition_ =
                ProjectSwitchDisposition::
                    RequireClean;
            break;
        case PendingTrainingAction::CreateProject: {
            const auto path = std::exchange(
                pending_create_project_path_, {});
            const auto disposition = std::exchange(
                pending_new_project_disposition_,
                ProjectSwitchDisposition::RequireClean);
            const bool allow_existing = std::exchange(
                pending_create_allow_existing_destination_replacement_,
                false);
            if (!path.empty()) {
                const auto created = performCreateProject(
                    path, disposition, allow_existing);
                last_project_create_succeeded_ = created.has_value() && !projectCreatePending();
                if (!created) {
                    pending_load_files_.clear();
                    pending_project_dataset_embed_ = false;
                    break;
                }
                if (!pending_load_files_.empty()) {
                    pending_training_action_ =
                        PendingTrainingAction::LoadDataset;
                    schedulePendingTrainingAction();
                }
            }
            break;
        }
        case PendingTrainingAction::OpenProject: {
            const auto path =
                std::exchange(
                    pending_open_path_, {});
            const auto disposition =
                std::exchange(
                    pending_open_disposition_,
                    ProjectSwitchDisposition::
                        RequireClean);
            const bool keep_asset_manager_open =
                std::exchange(
                    pending_open_keep_asset_manager_open_,
                    false);
            if (!path.empty()) {
                performOpenProject(
                    path, disposition,
                    keep_asset_manager_open);
            }
            break;
        }
        case PendingTrainingAction::LoadDataset: {
            auto commands =
                std::exchange(
                    pending_load_files_, {});
            if (commands.empty()) {
                break;
            }
            auto command = std::move(commands.front());
            commands.erase(commands.begin());
            auto remaining = std::move(commands);
            command.stop_training = false;
            command.emit();
            if (!remaining.empty()) {
                pending_load_files_ = std::move(remaining);
                pending_training_action_ = PendingTrainingAction::LoadDataset;
            }
            break;
        }
        case PendingTrainingAction::CloseSave: {
            if (pending_close_save_path_) {
                const auto path =
                    std::exchange(
                        pending_close_save_path_,
                        std::nullopt);
                completeSaveAsAndExit(*path);
                break;
            }
            auto has_path = projectHasPath();
            if (has_path && *has_path) {
                lfs::core::events::cmd::SaveAndExit{}
                    .emit();
            } else {
                lfs::core::events::cmd::SaveAsAndExit{}
                    .emit();
            }
            break;
        }
        case PendingTrainingAction::CloseDiscard:
            if (gui_manager_) {
                gui_manager_->setForceExit(true);
            }
            if (project_lifecycle_) {
                project_lifecycle_
                    ->markApplicationClosePending();
                project_lifecycle_
                    ->setSuppressTrainingAdoption(true);
            }
            requestApplicationClose();
            break;
        case PendingTrainingAction::None:
            break;
        }
    }

    void VisualizerImpl::requestApplicationClose() {
        if (window_manager_) {
            window_manager_->requestClose();
        }
        wakeMainLoop();
    }

} // namespace lfs::vis
