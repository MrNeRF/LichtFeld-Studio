/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "python_runtime.hpp"
#include "core/logger.hpp"
#include "core/modal_event.hpp"
#include "core/operator_callbacks.hpp"
#include "gil.hpp"
#include "visualizer/visualizer.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_set>

#include "python_compat.hpp"

namespace lfs::python {

    namespace {
        class AtomicBoolResetGuard {
            std::atomic<bool>& flag_;

        public:
            explicit AtomicBoolResetGuard(std::atomic<bool>& flag) noexcept
                : flag_(flag) {}

            ~AtomicBoolResetGuard() {
                flag_.store(false, std::memory_order_release);
            }

            AtomicBoolResetGuard(const AtomicBoolResetGuard&) = delete;
            AtomicBoolResetGuard& operator=(const AtomicBoolResetGuard&) = delete;
            AtomicBoolResetGuard(AtomicBoolResetGuard&&) = delete;
            AtomicBoolResetGuard& operator=(AtomicBoolResetGuard&&) = delete;
        };

        PyBridge g_bridge{};

        ExportCallback g_export_callback = nullptr;
        DrawPopupsCallback g_popup_draw_callback = nullptr;
        HasPopupsCallback g_popup_has_callback = nullptr;
        EnsureInitializedCallback g_ensure_initialized_callback = nullptr;

        // Graphics-thread callback queue (set once during module init, before any reader threads)
        std::thread::id g_graphics_thread_id{};
        std::mutex g_graphics_callbacks_mutex;
        std::vector<std::function<void()>> g_graphics_callbacks;
        std::vector<std::weak_ptr<ViewportPresentationReceipt>> g_viewport_presentations;

        // Sequencer callbacks
        IsSequencerVisibleCallback g_is_sequencer_visible_cb = nullptr;
        SetSequencerVisibleCallback g_set_sequencer_visible_cb = nullptr;
        ShowSequencerExportCallback g_show_sequencer_export_cb = nullptr;

        // Overlay state callbacks
        IsDragHoveringCallback g_is_drag_hovering_cb = nullptr;
        IsStartupVisibleCallback g_is_startup_visible_cb = nullptr;
        GetExportStateCallback g_get_export_state_cb = nullptr;
        CancelExportCallback g_cancel_export_cb = nullptr;
        GetImportStateCallback g_get_import_state_cb = nullptr;
        DismissImportCallback g_dismiss_import_cb = nullptr;
        GetVideoExportStateCallback g_get_video_export_state_cb = nullptr;
        CancelVideoExportCallback g_cancel_video_export_cb = nullptr;

        // Sequencer timeline callbacks
        HasKeyframesCallback g_has_keyframes_cb = nullptr;
        SaveCameraPathCallback g_save_camera_path_cb = nullptr;
        GetCameraPathDataCallback g_get_camera_path_data_cb = nullptr;
        SetCameraPathDataCallback g_set_camera_path_data_cb = nullptr;
        LoadCameraPathCallback g_load_camera_path_cb = nullptr;
        ClearKeyframesCallback g_clear_keyframes_cb = nullptr;
        SetPlaybackSpeedCallback g_set_playback_speed_cb = nullptr;

        // Menu bar UI callbacks
        ShowPythonConsoleCallback g_show_python_console_cb = nullptr;
        SceneGenerationCallback g_scene_generation_cb = nullptr;

        // Section drawing callbacks
        SectionDrawCallbacks g_section_draw_callbacks;
        GetSequencerUIStateCallback g_get_sequencer_ui_state_cb;

        // Pivot mode callbacks
        GetPivotModeCallback g_get_pivot_mode_cb = nullptr;
        SetPivotModeCallback g_set_pivot_mode_cb = nullptr;

        // Transform space callbacks
        GetTransformSpaceCallback g_get_transform_space_cb = nullptr;
        SetTransformSpaceCallback g_set_transform_space_cb = nullptr;

        // Multi-transform mode callbacks
        GetMultiTransformModeCallback g_get_multi_transform_mode_cb = nullptr;
        SetMultiTransformModeCallback g_set_multi_transform_mode_cb = nullptr;

        // Thumbnail callbacks
        RequestThumbnailCallback g_request_thumbnail_cb = nullptr;
        ProcessThumbnailsCallback g_process_thumbnails_cb = nullptr;
        IsThumbnailReadyCallback g_is_thumbnail_ready_cb = nullptr;
        GetThumbnailTextureCallback g_get_thumbnail_texture_cb = nullptr;

        // Viewport overlay callbacks
        GetUIListInstanceCallback g_uilist_instance_cb = nullptr;
        WrapUIListLayoutCallback g_uilist_layout_cb = nullptr;
        HasViewportDrawHandlersCallback g_has_viewport_draw_handlers_cb = nullptr;
        InvokeViewportOverlayCallback g_invoke_viewport_overlay_cb = nullptr;
        SyncViewportOverlayDocumentCallback g_sync_viewport_overlay_document_cb = nullptr;
        ViewportOverlayDocumentUnloadCallback g_viewport_overlay_document_unload_cb = nullptr;

        // Selection sub-mode (shared between C++ toolbar and Python operator)
        std::atomic<int> g_selection_submode{0};

        // Note: Operator callbacks (cancel, invoke, modal event) are now stored in EditorContext
        // to avoid static variable duplication across shared libraries (RTLD_LOCAL issue)

        // Operation context (short-lived, per-call)
        // Thread-safety: Set/cleared only via SceneContextGuard RAII, accessed from single thread
        core::Scene* g_scene_for_python = nullptr;

        ApplicationSceneContext g_app_scene_context;
        std::atomic<vis::Visualizer*> g_visualizer{nullptr};
        std::atomic<vis::TrainerManager*> g_trainer_manager{nullptr};
        std::atomic<vis::ParameterManager*> g_parameter_manager{nullptr};
        std::atomic<vis::RenderingManager*> g_rendering_manager{nullptr};
        // EditorContext pointer for public API (type-erased to avoid CUDA deps in this file)
        std::atomic<void*> g_editor_context{nullptr};
        // Same pointer cast to IOperatorCallbacks* for callback dispatch (EditorContext implements this interface)
        std::atomic<lfs::core::IOperatorCallbacks*> g_operator_callbacks{nullptr};
        std::atomic<vis::gui::GuiManager*> g_gui_manager{nullptr};
        std::atomic<vis::SceneManager*> g_scene_manager{nullptr};
        std::atomic<vis::SelectionService*> g_selection_service{nullptr};
        std::atomic<vis::input::InputBindings*> g_keymap_bindings{nullptr};
        std::atomic<bool> g_gil_state_ready{false};

        // Main thread GIL state - stored here in the shared library
        // to ensure single copy across all modules
        std::atomic<PyThreadState*> g_main_thread_state{nullptr};

        // Initialization guards - must be in shared library
        std::once_flag g_py_init_once;
        std::once_flag g_redirect_once;
        std::atomic<bool> g_plugins_loaded{false};

        constexpr float DEFAULT_DPI_SCALE{1.0f};

        CreateTextureFn g_create_texture{nullptr};
        DeleteTextureFn g_delete_texture{nullptr};
        MaxTextureSizeFn g_max_texture_size_fn{nullptr};
        void* g_view_context_state{nullptr};
        float g_shared_dpi_scale{DEFAULT_DPI_SCALE};
        void* g_rml_manager{nullptr};
        RmlContextDestroyFn g_rml_context_destroy_handler{nullptr};
        RmlPanelHostOps g_rml_panel_host_ops{};
        RmlDocRegisterCallback g_rml_doc_register_cb{nullptr};
        RmlDocUnregisterCallback g_rml_doc_unregister_cb{nullptr};

        // Viewport bounds (set by gui_manager each frame)
        // Protected by mutex for multi-field atomicity
        struct ViewportBounds {
            std::mutex mutex;
            float x{0}, y{0}, w{0}, h{0};
            bool is_set{false};
        };
        ViewportBounds g_viewport;

        // Thread-local frame context for unified access
        thread_local PyContext g_frame_context;
        thread_local OverlayDrawContext g_overlay_draw_context;

        // Cached state updated via signal bridge
        std::atomic<bool> g_has_selection{false};
        std::atomic<bool> g_is_training{false};

        // Redraw request: immediate flag + optional deadline (steady_clock ns since epoch).
        // Sentinel max() means no scheduled deadline. CAS-min keeps the earliest deadline.
        constexpr int64_t kNoRedrawDeadlineNs = std::numeric_limits<int64_t>::max();
        std::atomic<bool> g_redraw_requested{false};
        std::atomic<int64_t> g_redraw_deadline_ns{kNoRedrawDeadlineNs};
        std::atomic<uint64_t> g_redraw_generation{0};
        std::atomic<uint64_t> g_pre_scene_panel_sync_generation{0};
        MainLoopWakeCallback g_main_loop_wake_callback = nullptr;
        std::mutex g_startup_plugin_load_status_mutex;
        StartupPluginLoadStatus g_startup_plugin_load_status;

        [[nodiscard]] int64_t steady_now_ns() {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        }
    } // namespace

    // Bridge API
    void set_bridge(const PyBridge& b) { g_bridge = b; }
    const PyBridge& bridge() { return g_bridge; }

    // Keymap bindings
    void set_keymap_bindings(vis::input::InputBindings* bindings) { g_keymap_bindings.store(bindings); }
    vis::input::InputBindings* get_keymap_bindings() { return g_keymap_bindings.load(); }

    void set_context(const PyContext& ctx) {
        g_frame_context = ctx;

        // Derived state from signal bridge atomics
        g_frame_context.cached_has_selection = g_has_selection.load(std::memory_order_relaxed);
        g_frame_context.cached_is_training = g_is_training.load(std::memory_order_relaxed);

        // Override scene_generation from atomic state
        g_frame_context.scene_generation = g_app_scene_context.generation();

        // UI state from callbacks (fallback to stored values if no callback)
        if (g_get_pivot_mode_cb) {
            g_frame_context.pivot_mode = g_get_pivot_mode_cb();
        }
        if (g_get_transform_space_cb) {
            g_frame_context.transform_space = g_get_transform_space_cb();
        }
        if (g_get_multi_transform_mode_cb) {
            g_frame_context.multi_transform_mode = g_get_multi_transform_mode_cb();
        }
        g_frame_context.selection_submode = g_selection_submode.load();
    }

    const PyContext& context() { return g_frame_context; }

    std::shared_ptr<ViewportPresentationReceipt> request_viewport_presentation() {
        std::erase_if(g_viewport_presentations, [](const auto& weak) {
            const auto receipt = weak.lock();
            return !receipt || !receipt->pending;
        });
        auto receipt = std::make_shared<ViewportPresentationReceipt>();
        g_viewport_presentations.emplace_back(receipt);
        return receipt;
    }

    std::vector<std::shared_ptr<ViewportPresentationReceipt>> capture_viewport_presentations() {
        std::vector<std::shared_ptr<ViewportPresentationReceipt>> result;
        for (const auto& weak : g_viewport_presentations) {
            if (auto receipt = weak.lock(); receipt && receipt->pending)
                result.push_back(std::move(receipt));
        }
        return result;
    }

    void complete_viewport_presentations(
        const std::vector<std::shared_ptr<ViewportPresentationReceipt>>& receipts) {
        const auto now = steady_now_ns();
        for (const auto& receipt : receipts) {
            receipt->presented_ns.store(static_cast<uint64_t>(now), std::memory_order_release);
            receipt->pending = false;
        }
    }

    // Redraw request mechanism
    void request_redraw() {
        const bool was_requested = g_redraw_requested.exchange(true, std::memory_order_acq_rel);
        g_redraw_generation.fetch_add(1, std::memory_order_acq_rel);
        if (!was_requested && g_main_loop_wake_callback)
            g_main_loop_wake_callback();
    }

    void request_redraw_after(double delay_seconds) {
        if (std::isnan(delay_seconds) || delay_seconds <= 0.0) {
            request_redraw();
            return;
        }

        const double delay_ns_d = delay_seconds * 1'000'000'000.0;
        const int64_t delay_ns =
            delay_ns_d >= static_cast<double>(std::numeric_limits<int64_t>::max())
                ? std::numeric_limits<int64_t>::max()
                : static_cast<int64_t>(delay_ns_d);
        const int64_t now = steady_now_ns();
        // Saturating add to avoid overflow on far-future delays.
        const int64_t target =
            (delay_ns > kNoRedrawDeadlineNs - now) ? kNoRedrawDeadlineNs : (now + delay_ns);

        // CAS-min: keep the earlier of any pending deadline and this one.
        int64_t current = g_redraw_deadline_ns.load(std::memory_order_acquire);
        bool installed_earlier = false;
        while (target < current) {
            if (g_redraw_deadline_ns.compare_exchange_weak(
                    current, target, std::memory_order_acq_rel, std::memory_order_acquire)) {
                installed_earlier = true;
                break;
            }
        }

        g_redraw_generation.fetch_add(1, std::memory_order_acq_rel);
        // Wake so waitForNextEvent re-mins against the new deadline (worker-thread safe).
        if (installed_earlier && g_main_loop_wake_callback)
            g_main_loop_wake_callback();
    }

    bool has_redraw_request() {
        if (g_redraw_requested.load(std::memory_order_acquire))
            return true;
        const int64_t deadline = g_redraw_deadline_ns.load(std::memory_order_acquire);
        if (deadline == kNoRedrawDeadlineNs)
            return false;
        return deadline <= steady_now_ns();
    }

    bool consume_redraw_request() {
        // Clear immediate flag. A future (not-yet-due) deadline must survive: consume
        // can run on mouse-motion-filtered wakes without rendering a GUI frame.
        const bool immediate = g_redraw_requested.exchange(false, std::memory_order_acq_rel);

        bool due = false;
        int64_t deadline = g_redraw_deadline_ns.load(std::memory_order_acquire);
        const int64_t now = steady_now_ns();
        while (deadline != kNoRedrawDeadlineNs && deadline <= now) {
            if (g_redraw_deadline_ns.compare_exchange_weak(
                    deadline, kNoRedrawDeadlineNs, std::memory_order_acq_rel,
                    std::memory_order_acquire)) {
                due = true;
                break;
            }
            // deadline reloaded by CAS failure; re-check against a fresh now only if needed
            if (deadline != kNoRedrawDeadlineNs && deadline > steady_now_ns())
                break;
        }

        return immediate || due;
    }

    std::optional<double> seconds_until_scheduled_redraw() {
        const int64_t deadline = g_redraw_deadline_ns.load(std::memory_order_acquire);
        if (deadline == kNoRedrawDeadlineNs)
            return std::nullopt;
        const int64_t now = steady_now_ns();
        if (deadline <= now)
            return std::nullopt; // already due — reported via has_redraw_request()
        return static_cast<double>(deadline - now) * 1e-9;
    }

    uint64_t redraw_request_generation() {
        return g_redraw_generation.load(std::memory_order_acquire);
    }

    void request_pre_scene_panel_sync() {
        g_pre_scene_panel_sync_generation.store(redraw_request_generation(),
                                                std::memory_order_release);
    }

    uint64_t pre_scene_panel_sync_generation() {
        return g_pre_scene_panel_sync_generation.load(std::memory_order_acquire);
    }

    void set_main_loop_wake_callback(MainLoopWakeCallback cb) {
        g_main_loop_wake_callback = cb;
    }

    void set_startup_plugin_load_status(const StartupPluginLoadStatus& status) {
        {
            std::lock_guard lock(g_startup_plugin_load_status_mutex);
            const auto revision = g_startup_plugin_load_status.revision + 1;
            g_startup_plugin_load_status = status;
            g_startup_plugin_load_status.revision = revision;
        }
        request_redraw();
    }

    StartupPluginLoadStatus get_startup_plugin_load_status() {
        std::lock_guard lock(g_startup_plugin_load_status_mutex);
        return g_startup_plugin_load_status;
    }

    // Operation context (short-lived)
    void set_scene_for_python(core::Scene* scene) { g_scene_for_python = scene; }
    core::Scene* get_scene_for_python() { return g_scene_for_python; }

    void set_trainer_manager(vis::TrainerManager* tm) { g_trainer_manager.store(tm); }
    vis::TrainerManager* get_trainer_manager() { return g_trainer_manager.load(); }

    void set_visualizer(vis::Visualizer* viewer) { g_visualizer.store(viewer); }
    vis::Visualizer* get_visualizer() { return g_visualizer.load(); }

    void markProjectSessionChapterCommitted(
        const std::string_view chapter) {
        auto* const viewer = get_visualizer();
        if (!viewer)
            return;
        if (viewer->isOnViewerThread()) {
            viewer->projectMarkSessionChapterCommitted(chapter);
            return;
        }
        // Panel callbacks can be deferred until after session restore returns.
        if (viewer->projectSessionRestoreInProgress())
            return;
        if (!viewer->acceptsPostedWork())
            return;
        const std::string chapter_copy(chapter);
        viewer->postWork({.run = [viewer, chapter_copy] {
            if (get_visualizer() == viewer &&
                !viewer->projectSessionRestoreInProgress())
                viewer->projectMarkSessionChapterCommitted(chapter_copy);
        }});
    }

    void set_parameter_manager(vis::ParameterManager* pm) { g_parameter_manager.store(pm); }
    vis::ParameterManager* get_parameter_manager() { return g_parameter_manager.load(); }

    void set_rendering_manager(vis::RenderingManager* rm) { g_rendering_manager.store(rm); }
    vis::RenderingManager* get_rendering_manager() { return g_rendering_manager.load(); }

    void set_editor_context(vis::EditorContext* ec) {
        g_editor_context.store(ec);
    }
    vis::EditorContext* get_editor_context() { return static_cast<vis::EditorContext*>(g_editor_context.load()); }

    void set_operator_callbacks(core::IOperatorCallbacks* callbacks) {
        g_operator_callbacks.store(callbacks);
    }

    void set_gui_manager(vis::gui::GuiManager* gm) { g_gui_manager.store(gm); }
    vis::gui::GuiManager* get_gui_manager() { return g_gui_manager.load(); }

    namespace {
        std::atomic<vis::gui::GlobalContextMenu*> g_global_context_menu{nullptr};
    }

    void set_global_context_menu(vis::gui::GlobalContextMenu* cm) { g_global_context_menu.store(cm); }
    vis::gui::GlobalContextMenu* get_global_context_menu() { return g_global_context_menu.load(); }

    namespace {
        Mesh2SplatStartFn g_m2s_start;
        std::function<bool()> g_m2s_active;
        std::function<float()> g_m2s_progress;
        std::function<std::string()> g_m2s_stage;
        std::function<std::string()> g_m2s_error;
    } // namespace

    void set_mesh2splat_callbacks(Mesh2SplatStartFn start,
                                  std::function<bool()> is_active,
                                  std::function<float()> get_progress,
                                  std::function<std::string()> get_stage,
                                  std::function<std::string()> get_error) {
        g_m2s_start = std::move(start);
        g_m2s_active = std::move(is_active);
        g_m2s_progress = std::move(get_progress);
        g_m2s_stage = std::move(get_stage);
        g_m2s_error = std::move(get_error);
    }

    void invoke_mesh2splat_start(std::shared_ptr<core::MeshData> mesh, const std::string& name,
                                 const core::Mesh2SplatOptions& options) {
        if (g_m2s_start)
            g_m2s_start(std::move(mesh), name, options);
    }

    bool invoke_mesh2splat_active() { return g_m2s_active ? g_m2s_active() : false; }
    float invoke_mesh2splat_progress() { return g_m2s_progress ? g_m2s_progress() : 0.0f; }
    std::string invoke_mesh2splat_stage() { return g_m2s_stage ? g_m2s_stage() : std::string{}; }
    std::string invoke_mesh2splat_error() { return g_m2s_error ? g_m2s_error() : std::string{}; }

    namespace {
        SplatSimplifyStartFn g_splat_simplify_start;
        std::function<void()> g_splat_simplify_cancel;
        std::function<bool()> g_splat_simplify_active;
        std::function<float()> g_splat_simplify_progress;
        std::function<std::string()> g_splat_simplify_stage;
        std::function<std::string()> g_splat_simplify_error;
        std::mutex g_camera_selection_operation_mutex;
        std::string g_camera_selection_operation;
        uint64_t g_camera_selection_group_id = 0;
    } // namespace

    void set_splat_simplify_callbacks(SplatSimplifyStartFn start,
                                      std::function<void()> cancel,
                                      std::function<bool()> is_active,
                                      std::function<float()> get_progress,
                                      std::function<std::string()> get_stage,
                                      std::function<std::string()> get_error) {
        g_splat_simplify_start = std::move(start);
        g_splat_simplify_cancel = std::move(cancel);
        g_splat_simplify_active = std::move(is_active);
        g_splat_simplify_progress = std::move(get_progress);
        g_splat_simplify_stage = std::move(get_stage);
        g_splat_simplify_error = std::move(get_error);
    }

    void invoke_splat_simplify_start(const std::string& name, const core::SplatSimplifyOptions& options) {
        if (g_splat_simplify_start)
            g_splat_simplify_start(name, options);
    }

    void invoke_splat_simplify_cancel() {
        if (g_splat_simplify_cancel)
            g_splat_simplify_cancel();
    }

    bool invoke_splat_simplify_active() { return g_splat_simplify_active ? g_splat_simplify_active() : false; }
    float invoke_splat_simplify_progress() { return g_splat_simplify_progress ? g_splat_simplify_progress() : 0.0f; }
    std::string invoke_splat_simplify_stage() { return g_splat_simplify_stage ? g_splat_simplify_stage() : std::string{}; }
    std::string invoke_splat_simplify_error() { return g_splat_simplify_error ? g_splat_simplify_error() : std::string{}; }

    void set_camera_selection_operation(std::string operation) {
        const std::lock_guard lock(g_camera_selection_operation_mutex);
        g_camera_selection_operation = std::move(operation);
    }

    std::string get_camera_selection_operation() {
        const std::lock_guard lock(g_camera_selection_operation_mutex);
        return g_camera_selection_operation;
    }

    void set_camera_selection_group_id(const uint64_t group_id) {
        const std::lock_guard lock(g_camera_selection_operation_mutex);
        g_camera_selection_group_id = group_id;
    }

    uint64_t get_camera_selection_group_id() {
        const std::lock_guard lock(g_camera_selection_operation_mutex);
        return g_camera_selection_group_id;
    }

    namespace {
        GetSelectedCameraUidCallback g_get_selected_camera_cb = nullptr;
        GetInvertMasksCallback g_get_invert_masks_cb = nullptr;
    } // namespace

    void set_selected_camera_callback(GetSelectedCameraUidCallback cb) {
        g_get_selected_camera_cb = cb;
    }

    void set_invert_masks_callback(GetInvertMasksCallback cb) {
        g_get_invert_masks_cb = cb;
    }

    int get_selected_camera_uid() {
        return g_get_selected_camera_cb ? g_get_selected_camera_cb() : -1;
    }

    bool get_invert_masks() {
        return g_get_invert_masks_cb ? g_get_invert_masks_cb() : false;
    }

    void set_sequencer_callbacks(IsSequencerVisibleCallback get_cb, SetSequencerVisibleCallback set_cb) {
        g_is_sequencer_visible_cb = get_cb;
        g_set_sequencer_visible_cb = set_cb;
    }

    bool is_sequencer_visible() {
        return g_is_sequencer_visible_cb ? g_is_sequencer_visible_cb() : false;
    }

    void set_sequencer_visible(bool visible) {
        if (g_set_sequencer_visible_cb)
            g_set_sequencer_visible_cb(visible);
    }

    void set_show_sequencer_export_callback(ShowSequencerExportCallback cb) {
        g_show_sequencer_export_cb = cb;
    }

    bool show_sequencer_export() {
        return g_show_sequencer_export_cb ? g_show_sequencer_export_cb() : false;
    }

    void set_overlay_callbacks(IsDragHoveringCallback drag_cb,
                               IsStartupVisibleCallback startup_cb,
                               GetExportStateCallback export_cb,
                               CancelExportCallback cancel_cb,
                               GetImportStateCallback import_cb,
                               DismissImportCallback dismiss_import_cb,
                               GetVideoExportStateCallback video_cb,
                               CancelVideoExportCallback cancel_video_cb) {
        g_is_drag_hovering_cb = drag_cb;
        g_is_startup_visible_cb = startup_cb;
        g_get_export_state_cb = export_cb;
        g_cancel_export_cb = cancel_cb;
        g_get_import_state_cb = import_cb;
        g_dismiss_import_cb = dismiss_import_cb;
        g_get_video_export_state_cb = video_cb;
        g_cancel_video_export_cb = cancel_video_cb;
    }

    bool is_drag_hovering() {
        return g_is_drag_hovering_cb ? g_is_drag_hovering_cb() : false;
    }

    bool is_startup_visible() {
        return g_is_startup_visible_cb ? g_is_startup_visible_cb() : false;
    }

    OverlayExportState get_export_state() {
        return g_get_export_state_cb ? g_get_export_state_cb() : OverlayExportState{};
    }

    void cancel_export() {
        if (g_cancel_export_cb)
            g_cancel_export_cb();
    }

    OverlayImportState get_import_state() {
        return g_get_import_state_cb ? g_get_import_state_cb() : OverlayImportState{};
    }

    void dismiss_import() {
        if (g_dismiss_import_cb)
            g_dismiss_import_cb();
    }

    OverlayVideoExportState get_video_export_state() {
        return g_get_video_export_state_cb ? g_get_video_export_state_cb() : OverlayVideoExportState{};
    }

    void cancel_video_export() {
        if (g_cancel_video_export_cb)
            g_cancel_video_export_cb();
    }

    void set_sequencer_timeline_callbacks(
        HasKeyframesCallback has_keyframes_cb,
        SaveCameraPathCallback save_path_cb,
        LoadCameraPathCallback load_path_cb,
        ClearKeyframesCallback clear_cb,
        SetPlaybackSpeedCallback set_speed_cb) {
        g_has_keyframes_cb = has_keyframes_cb;
        g_save_camera_path_cb = save_path_cb;
        g_load_camera_path_cb = load_path_cb;
        g_clear_keyframes_cb = clear_cb;
        g_set_playback_speed_cb = set_speed_cb;
    }

    bool has_keyframes() {
        return g_has_keyframes_cb ? g_has_keyframes_cb() : false;
    }

    bool save_camera_path(const std::string& path) {
        return g_save_camera_path_cb ? g_save_camera_path_cb(path) : false;
    }

    void set_camera_path_data_callbacks(GetCameraPathDataCallback get_cb, SetCameraPathDataCallback set_cb) {
        g_get_camera_path_data_cb = get_cb;
        g_set_camera_path_data_cb = set_cb;
    }

    std::string get_camera_path_data() {
        return g_get_camera_path_data_cb ? g_get_camera_path_data_cb() : "null";
    }

    bool set_camera_path_data(const std::string& value) {
        return g_set_camera_path_data_cb ? g_set_camera_path_data_cb(value) : false;
    }

    bool load_camera_path(const std::string& path) {
        return g_load_camera_path_cb ? g_load_camera_path_cb(path) : false;
    }

    void clear_keyframes() {
        if (g_clear_keyframes_cb)
            g_clear_keyframes_cb();
    }

    void set_playback_speed(float speed) {
        if (g_set_playback_speed_cb)
            g_set_playback_speed_cb(speed);
    }

    void set_show_python_console_callback(ShowPythonConsoleCallback cb) {
        g_show_python_console_cb = cb;
    }

    void show_python_console() {
        if (g_show_python_console_cb)
            g_show_python_console_cb();
    }

    void set_section_draw_callbacks(const SectionDrawCallbacks& callbacks) {
        g_section_draw_callbacks = callbacks;
    }

    void draw_tools_section() {
        if (g_section_draw_callbacks.draw_tools_section)
            g_section_draw_callbacks.draw_tools_section();
    }

    void draw_console_button() {
        if (g_section_draw_callbacks.draw_console_button)
            g_section_draw_callbacks.draw_console_button();
    }

    void toggle_system_console() {
        if (g_section_draw_callbacks.toggle_system_console)
            g_section_draw_callbacks.toggle_system_console();
    }

    void set_sequencer_ui_state_callback(GetSequencerUIStateCallback cb) {
        g_get_sequencer_ui_state_cb = std::move(cb);
    }

    SequencerUIStateData* get_sequencer_ui_state() {
        return g_get_sequencer_ui_state_cb ? g_get_sequencer_ui_state_cb() : nullptr;
    }

    void set_pivot_mode_callbacks(GetPivotModeCallback get_cb, SetPivotModeCallback set_cb) {
        g_get_pivot_mode_cb = get_cb;
        g_set_pivot_mode_cb = set_cb;
    }

    int get_pivot_mode() {
        return g_get_pivot_mode_cb ? g_get_pivot_mode_cb() : 0;
    }

    void set_pivot_mode(int mode) {
        if (g_set_pivot_mode_cb)
            g_set_pivot_mode_cb(mode);
    }

    void set_transform_space_callbacks(GetTransformSpaceCallback get_cb, SetTransformSpaceCallback set_cb) {
        g_get_transform_space_cb = get_cb;
        g_set_transform_space_cb = set_cb;
    }

    int get_transform_space() {
        return g_get_transform_space_cb ? g_get_transform_space_cb() : 0;
    }

    void set_transform_space(int space) {
        if (g_set_transform_space_cb)
            g_set_transform_space_cb(space);
    }

    void set_multi_transform_mode_callbacks(GetMultiTransformModeCallback get_cb, SetMultiTransformModeCallback set_cb) {
        g_get_multi_transform_mode_cb = get_cb;
        g_set_multi_transform_mode_cb = set_cb;
    }

    int get_multi_transform_mode() {
        return g_get_multi_transform_mode_cb ? g_get_multi_transform_mode_cb() : 0;
    }

    void set_multi_transform_mode(int mode) {
        if (g_set_multi_transform_mode_cb)
            g_set_multi_transform_mode_cb(mode);
    }

    void set_scene_manager(vis::SceneManager* sm) { g_scene_manager.store(sm); }
    vis::SceneManager* get_scene_manager() { return g_scene_manager.load(); }

    void set_selection_service(vis::SelectionService* ss) { g_selection_service.store(ss); }
    vis::SelectionService* get_selection_service() { return g_selection_service.load(); }

    // Application context (long-lived)
    void ApplicationSceneContext::set(core::Scene* scene) {
        scene_.store(scene);
        mutation_flags_.store(0, std::memory_order_release);
        const uint64_t generation = generation_.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (g_scene_generation_cb)
            g_scene_generation_cb(generation);
    }

    core::Scene* ApplicationSceneContext::get() const { return scene_.load(); }

    uint64_t ApplicationSceneContext::generation() const { return generation_.load(); }

    uint32_t ApplicationSceneContext::mutation_flags() const {
        return mutation_flags_.load(std::memory_order_acquire);
    }

    uint32_t ApplicationSceneContext::consume_mutation_flags() {
        return mutation_flags_.exchange(0, std::memory_order_acq_rel);
    }

    void ApplicationSceneContext::bump() {
        const uint64_t generation = generation_.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (g_scene_generation_cb)
            g_scene_generation_cb(generation);
    }

    void ApplicationSceneContext::set_mutation_flags(const uint32_t flags) {
        mutation_flags_.fetch_or(flags, std::memory_order_acq_rel);
    }

    void set_application_scene(core::Scene* scene) { g_app_scene_context.set(scene); }

    core::Scene* get_application_scene() { return g_app_scene_context.get(); }

    uint64_t get_scene_generation() { return g_app_scene_context.generation(); }

    uint32_t get_scene_mutation_flags() { return g_app_scene_context.mutation_flags(); }

    uint32_t consume_scene_mutation_flags() { return g_app_scene_context.consume_mutation_flags(); }

    void bump_scene_generation() { g_app_scene_context.bump(); }

    void set_scene_mutation_flags(const uint32_t flags) {
        g_app_scene_context.set_mutation_flags(flags);
    }

    void set_scene_generation_callback(SceneGenerationCallback cb) {
        g_scene_generation_cb = cb;
    }

    void set_gil_state_ready(const bool ready) { g_gil_state_ready.store(ready, std::memory_order_release); }
    bool is_gil_state_ready() { return g_gil_state_ready.load(std::memory_order_acquire); }

    void set_main_thread_state(void* state) {
        g_main_thread_state.store(static_cast<PyThreadState*>(state), std::memory_order_release);
    }

    void* get_main_thread_state() {
        return g_main_thread_state.load(std::memory_order_acquire);
    }

    void acquire_gil_main_thread() {
        PyThreadState* state = g_main_thread_state.exchange(nullptr, std::memory_order_acq_rel);
        if (state) {
            PyEval_RestoreThread(state);
        }
    }

    void release_gil_main_thread() {
        PyThreadState* state = PyEval_SaveThread();
        g_main_thread_state.store(state, std::memory_order_release);
    }

    // Initialization guards
    void call_once_py_init(std::function<void()> fn) {
        std::call_once(g_py_init_once, std::move(fn));
    }

    void call_once_redirect(std::function<void()> fn) {
        std::call_once(g_redirect_once, std::move(fn));
    }

    void mark_plugins_loaded() { g_plugins_loaded.store(true, std::memory_order_release); }
    bool are_plugins_loaded() { return g_plugins_loaded.load(std::memory_order_acquire); }

    void set_ui_texture_service(const CreateTextureFn create, const DeleteTextureFn del, const MaxTextureSizeFn max_size) {
        assert(create && del && max_size);
        g_create_texture = create;
        g_delete_texture = del;
        g_max_texture_size_fn = max_size;
    }

    void require_ui_texture_creation_thread() {
        if (!on_graphics_thread()) {
            throw std::runtime_error(
                "UI texture creation must run on the graphics thread; defer icon or "
                "image loading until a panel draw callback");
        }
    }

    TextureResult create_ui_texture(const unsigned char* data, const int w, const int h, const int channels) {
        if (!g_create_texture)
            return {0, w, h};
        require_ui_texture_creation_thread();
        return g_create_texture(data, w, h, channels);
    }

    void delete_ui_texture(const uint64_t texture_id) {
        if (!g_delete_texture || texture_id == 0)
            return;
        g_delete_texture(texture_id);
    }

    int get_max_texture_size() {
        assert(g_max_texture_size_fn);
        return g_max_texture_size_fn();
    }

    void set_view_context_state(void* state) {
        g_view_context_state = state;
    }

    void* get_view_context_state() {
        return g_view_context_state;
    }

    void set_shared_dpi_scale(float scale) {
        g_shared_dpi_scale = scale;
    }

    float get_shared_dpi_scale() {
        return g_shared_dpi_scale;
    }

    void set_rml_manager(void* manager) {
        g_rml_manager = manager;
    }

    void* get_rml_manager() {
        return g_rml_manager;
    }

    void set_rml_context_destroy_handler(RmlContextDestroyFn fn) {
        g_rml_context_destroy_handler = fn;
    }

    RmlContextDestroyFn get_rml_context_destroy_handler() {
        return g_rml_context_destroy_handler;
    }

    void set_rml_panel_host_ops(const RmlPanelHostOps& ops) {
        g_rml_panel_host_ops = ops;
    }

    const RmlPanelHostOps& get_rml_panel_host_ops() {
        return g_rml_panel_host_ops;
    }

    void set_rml_doc_registry_callbacks(RmlDocRegisterCallback reg_cb,
                                        RmlDocUnregisterCallback unreg_cb) {
        g_rml_doc_register_cb = reg_cb;
        g_rml_doc_unregister_cb = unreg_cb;
    }

    void register_rml_document(const char* name, void* doc) {
        if (g_rml_doc_register_cb)
            g_rml_doc_register_cb(name, doc);
    }

    void unregister_rml_document(const char* name) {
        if (g_rml_doc_unregister_cb)
            g_rml_doc_unregister_cb(name);
    }

    namespace {
        RmlDocPendingCallback rml_doc_pending_callback = nullptr;
    }

    void set_rml_doc_pending_callback(RmlDocPendingCallback callback) {
        rml_doc_pending_callback = callback;
    }

    bool has_pending_rml_document_updates(void* doc) {
        return doc && rml_doc_pending_callback && rml_doc_pending_callback(doc, false);
    }

    bool consume_pending_rml_document_updates(void* doc) {
        return doc && rml_doc_pending_callback && rml_doc_pending_callback(doc, true);
    }

    void set_ensure_initialized_callback(EnsureInitializedCallback cb) {
        g_ensure_initialized_callback = cb;
    }

    lfs::ErrorCode error_code_from_string(std::string_view token) noexcept {
        using C = lfs::ErrorCode;
        if (token == "Cancelled")
            return C::Cancelled;
        if (token == "InvalidArgument")
            return C::InvalidArgument;
        if (token == "BoundsViolation")
            return C::BoundsViolation;
        if (token == "FailedPrecondition")
            return C::FailedPrecondition;
        if (token == "NotFound")
            return C::NotFound;
        if (token == "PermissionDenied")
            return C::PermissionDenied;
        if (token == "AlreadyExists")
            return C::AlreadyExists;
        if (token == "ResourceExhausted")
            return C::ResourceExhausted;
        if (token == "DeadlineExceeded")
            return C::DeadlineExceeded;
        if (token == "Unavailable")
            return C::Unavailable;
        if (token == "DataLoss")
            return C::DataLoss;
        if (token == "Unsupported")
            return C::Unsupported;
        if (token == "DeviceLost")
            return C::DeviceLost;
        if (token == "ContractViolation")
            return C::ContractViolation;
        return C::Internal;
    }

    lfs::ErrorDomain error_domain_from_string(std::string_view token) noexcept {
        using D = lfs::ErrorDomain;
        if (token == "Core")
            return D::Core;
        if (token == "Tensor")
            return D::Tensor;
        if (token == "IO")
            return D::IO;
        if (token == "Training")
            return D::Training;
        if (token == "Rendering")
            return D::Rendering;
        if (token == "Vulkan")
            return D::Vulkan;
        if (token == "CUDA")
            return D::CUDA;
        if (token == "Python")
            return D::Python;
        if (token == "MCP")
            return D::MCP;
        if (token == "TCP")
            return D::TCP;
        if (token == "Preprocess")
            return D::Preprocess;
        if (token == "Sequencer")
            return D::Sequencer;
        if (token == "App")
            return D::App;
        return D::Python;
    }

    namespace {
        std::string py_object_to_utf8(PyObject* obj) {
            if (!obj)
                return {};
            PyObject* str = PyObject_Str(obj);
            if (!str) {
                PyErr_Clear();
                return {};
            }
            std::string out;
            if (const char* text = PyUnicode_AsUTF8(str)) {
                out = text;
            } else {
                PyErr_Clear();
            }
            Py_DECREF(str);
            return out;
        }

        std::string format_python_traceback(PyObject* type, PyObject* value, PyObject* tb) {
            std::string message;
            PyObject* traceback_module = PyImport_ImportModule("traceback");
            if (!traceback_module) {
                PyErr_Clear();
                return message;
            }
            PyObject* format_exception = PyObject_GetAttrString(traceback_module, "format_exception");
            if (format_exception && PyCallable_Check(format_exception)) {
                PyObject* args = PyTuple_Pack(3, type ? type : Py_None,
                                              value ? value : Py_None, tb ? tb : Py_None);
                PyObject* lines = args ? PyObject_CallObject(format_exception, args) : nullptr;
                if (lines) {
                    PyObject* empty = PyUnicode_FromString("");
                    PyObject* joined = empty ? PyUnicode_Join(empty, lines) : nullptr;
                    if (joined) {
                        if (const char* text = PyUnicode_AsUTF8(joined))
                            message = text;
                        Py_DECREF(joined);
                    }
                    Py_XDECREF(empty);
                    Py_DECREF(lines);
                } else {
                    PyErr_Clear();
                }
                Py_XDECREF(args);
            } else {
                PyErr_Clear();
            }
            Py_XDECREF(format_exception);
            Py_DECREF(traceback_module);
            return message;
        }

        // Name alone is not identity: only asyncio's CancelledError (and the
        // lichtfeld re-export) mean cancellation. An unrelated user class merely
        // named CancelledError must stay Internal, not vanish as benign Cancelled.
        bool is_cancelled_exception(PyObject* type, const std::string& py_type_name) {
            if (py_type_name != "CancelledError")
                return false;
            PyObject* module_attr = type ? PyObject_GetAttrString(type, "__module__") : nullptr;
            if (!module_attr) {
                PyErr_Clear();
                return false;
            }
            std::string module;
            if (const char* text = PyUnicode_AsUTF8(module_attr))
                module = text;
            Py_DECREF(module_attr);
            return module == "asyncio" || module.starts_with("asyncio.") ||
                   module == "concurrent.futures" || module.starts_with("concurrent.futures.") ||
                   module == "lichtfeld";
        }
    } // namespace

    lfs::Error error_from_python(lfs::core::SourceSite site, lfs::OperationId op) noexcept {
#ifndef NDEBUG
        assert(PyGILState_Check() && "error_from_python requires the GIL held");
#endif
        PyObject* type = nullptr;
        PyObject* value = nullptr;
        PyObject* tb = nullptr;
        PyErr_Fetch(&type, &value, &tb);
        PyErr_NormalizeException(&type, &value, &tb);

        lfs::ErrorCode code = lfs::ErrorCode::Internal;
        lfs::ErrorDomain domain = lfs::ErrorDomain::Python;
        std::string user_message;
        std::string detail;
        std::string py_type_name;
        bool round_tripped = false;

        try {
            if (type) {
                PyObject* name = PyObject_GetAttrString(type, "__name__");
                if (name) {
                    if (const char* text = PyUnicode_AsUTF8(name))
                        py_type_name = text;
                    Py_DECREF(name);
                } else {
                    PyErr_Clear();
                }
            }

            // Round-trip: a re-raised lichtfeld.Error carries string .code/.domain.
            if (value) {
                PyObject* lf = PyImport_ImportModule("lichtfeld");
                if (lf) {
                    PyObject* err_type = PyObject_GetAttrString(lf, "Error");
                    if (err_type) {
                        const int is_lf = PyObject_IsInstance(value, err_type);
                        if (is_lf > 0) {
                            PyObject* code_attr = PyObject_GetAttrString(value, "code");
                            PyObject* domain_attr = PyObject_GetAttrString(value, "domain");
                            if (code_attr && PyUnicode_Check(code_attr) &&
                                domain_attr && PyUnicode_Check(domain_attr)) {
                                if (const char* c = PyUnicode_AsUTF8(code_attr))
                                    code = error_code_from_string(c);
                                if (const char* d = PyUnicode_AsUTF8(domain_attr))
                                    domain = error_domain_from_string(d);
                                round_tripped = true;
                            }
                            Py_XDECREF(code_attr);
                            Py_XDECREF(domain_attr);
                            if (!round_tripped)
                                PyErr_Clear(); // a missing .code/.domain left an AttributeError pending
                        } else if (is_lf < 0) {
                            PyErr_Clear();
                        }
                        Py_DECREF(err_type);
                    } else {
                        PyErr_Clear();
                    }
                    Py_DECREF(lf);
                } else {
                    PyErr_Clear();
                }
            }

            if (!round_tripped) {
                const auto matches = [&](PyObject* exc) {
                    return type && exc && PyErr_GivenExceptionMatches(type, exc);
                };
                if (matches(PyExc_KeyboardInterrupt) || is_cancelled_exception(type, py_type_name)) {
                    code = lfs::ErrorCode::Cancelled;
                } else if (matches(PyExc_MemoryError)) {
                    code = lfs::ErrorCode::ResourceExhausted;
                } else if (matches(PyExc_FileNotFoundError)) {
                    code = lfs::ErrorCode::NotFound;
                } else if (matches(PyExc_TypeError) || matches(PyExc_ValueError)) {
                    code = lfs::ErrorCode::InvalidArgument;
                } else {
                    code = lfs::ErrorCode::Internal;
                }
            }

            user_message = py_object_to_utf8(value);
            detail = format_python_traceback(type, value, tb);
            if (detail.empty())
                detail = user_message;
        } catch (...) {
            // LFS-CENSUS-OK(empty-catch): noexcept boundary; a formatting failure
            // degrades to whatever fields were already captured.
        }

        Py_XDECREF(type);
        Py_XDECREF(value);
        Py_XDECREF(tb);

        lfs::SmallFields fields;
        if (!py_type_name.empty())
            fields.add("py_type", py_type_name);

        return lfs::make_error({
            .code = code,
            .domain = domain,
            .severity = lfs::Severity::Error,
            .operation_id = op,
            .user_message = std::move(user_message),
            .detail = lfs::truncate_utf8_safe(std::move(detail), lfs::kMaxDeveloperStringBytes),
            .detection = site,
            .fields = std::move(fields),
        });
    }

    std::string extract_python_error() {
        if (!PyErr_Occurred()) {
            return "(unknown error)";
        }
        const lfs::Error error = error_from_python(LFS_SOURCE_SITE_CURRENT());
        std::string detail(error.detail());
        if (detail.empty())
            detail = std::string(error.user_message());
        if (detail.empty())
            detail = "(unknown error)";
        return detail;
    }

    void invoke_python_cleanup() {
        if (g_bridge.cleanup) {
            g_bridge.cleanup();
        }
    }

    void shutdown_python_ui_resources() {
        if (g_bridge.shutdown_ui_resources) {
            g_bridge.shutdown_ui_resources();
        }
    }

    std::vector<MenuBarEntry> get_menu_bar_entries() {
        if (g_ensure_initialized_callback)
            g_ensure_initialized_callback();

        if (!g_bridge.get_menu_bar_entries)
            return {};

        if (!can_acquire_gil())
            return {};

        const GilAcquire gil;
        std::vector<MenuBarEntry> result;
        g_bridge.get_menu_bar_entries(
            [](const char* idname, const char* label, int order, void* ctx) {
                auto* vec = static_cast<std::vector<MenuBarEntry>*>(ctx);
                vec->push_back({idname, label, order});
            },
            &result);

        return result;
    }

    void collect_menu_content(const std::string& idname, MenuItemVisitor visitor, void* user_data) {
        if (!g_bridge.collect_menu_content)
            return;
        if (!can_acquire_gil())
            return;
        if (g_bridge.prepare_ui)
            g_bridge.prepare_ui();
        const GilAcquire gil;
        g_bridge.collect_menu_content(idname.c_str(), visitor, user_data);
    }

    void execute_menu_callback(const std::string& idname, int callback_index) {
        if (!g_bridge.execute_menu_callback)
            return;
        if (!can_acquire_gil())
            return;
        if (g_bridge.prepare_ui)
            g_bridge.prepare_ui();
        const GilAcquire gil;
        g_bridge.execute_menu_callback(idname.c_str(), callback_index);
    }

    void draw_python_modals(lfs::core::Scene* scene) {
        if (!g_bridge.draw_modals)
            return;
#ifndef NDEBUG
        assert(Py_IsInitialized() && "Python not initialized before draw_python_modals");
#endif
        if (!can_acquire_gil())
            return;

        if (g_bridge.prepare_ui)
            g_bridge.prepare_ui();

        const SceneContextGuard scene_guard(scene);
        {
            const GilAcquire gil;
            g_bridge.draw_modals();
        }
    }

    bool has_python_modals() {
        if (!g_bridge.has_modals)
            return false;

        if (!can_acquire_gil())
            return false;
        const GilAcquire gil;
        return g_bridge.has_modals();
    }

    namespace {
        ModalEnqueueCallback g_modal_enqueue_callback;
    }

    void set_modal_enqueue_callback(ModalEnqueueCallback cb) { g_modal_enqueue_callback = std::move(cb); }
    const ModalEnqueueCallback& get_modal_enqueue_callback() { return g_modal_enqueue_callback; }

    void set_popup_draw_callback(DrawPopupsCallback cb) { g_popup_draw_callback = cb; }
    void set_popup_has_callback(HasPopupsCallback cb) { g_popup_has_callback = cb; }

    bool has_python_popups() {
        return g_popup_draw_callback && g_popup_has_callback && g_popup_has_callback();
    }

    void draw_python_popups(lfs::core::Scene* scene) {
        if (!g_popup_draw_callback)
            return;

        assert(Py_IsInitialized());
        if (!can_acquire_gil())
            return;

        if (g_bridge.prepare_ui)
            g_bridge.prepare_ui();

        const SceneContextGuard scene_guard(scene);
        {
            const GilAcquire gil;
            g_popup_draw_callback();
        }
    }

    void set_export_callback(ExportCallback cb) { g_export_callback = cb; }

    void invoke_export(int format, const std::string& path,
                       const std::vector<std::string>& node_names, int sh_degree,
                       bool rad_flip_y,
                       bool rad_streamable,
                       int spz_version,
                       bool include_provenance,
                       bool apply_modifiers,
                       int lod_levels, float lod_ratio, int chunk_count_k, float chunk_extent, int chunk_min_k, int kmeans_iterations, const lfs::core::TemporalExportOptions& temporal, int sog_version) {
        if (!g_export_callback)
            return;

        std::vector<const char*> names_ptrs;
        names_ptrs.reserve(node_names.size());
        for (const auto& name : node_names) {
            names_ptrs.push_back(name.c_str());
        }
        g_export_callback(format, path.c_str(), names_ptrs.data(),
                          static_cast<int>(names_ptrs.size()), sh_degree,
                          rad_flip_y,
                          rad_streamable,
                          spz_version,
                          include_provenance, apply_modifiers, lod_levels, lod_ratio, chunk_count_k, chunk_extent, chunk_min_k, kmeans_iterations, temporal, sog_version);
    }

    void cancel_active_operator() {
        static std::atomic<bool> in_cancel{false};

        bool expected = false;
        if (!in_cancel.compare_exchange_strong(expected, true))
            return;
        const AtomicBoolResetGuard reset_guard(in_cancel);

        auto* callbacks = g_operator_callbacks.load();
        if (!callbacks || !callbacks->hasCancelOperatorCallback())
            return;

        if (!can_acquire_gil())
            return;

        try {
            const GilAcquire gil;
            callbacks->cancelOperator();
        } catch (const std::exception& e) {
            LOG_ERROR("cancel_active_operator callback failed: {}", e.what());
        } catch (...) {
            LOG_ERROR("cancel_active_operator callback failed with unknown exception");
        }
    }

    bool invoke_operator(const std::string& operator_id) {
        static std::atomic<bool> in_invoke{false};

        bool expected = false;
        if (!in_invoke.compare_exchange_strong(expected, true))
            return false;
        const AtomicBoolResetGuard reset_guard(in_invoke);

        auto* callbacks = g_operator_callbacks.load();
        if (!callbacks || !callbacks->hasInvokeOperatorCallback())
            return false;

        if (!can_acquire_gil())
            return false;

        try {
            const GilAcquire gil;
            return callbacks->invokeOperator(operator_id.c_str());
        } catch (const std::exception& e) {
            LOG_ERROR("invoke_operator '{}' callback failed: {}", operator_id, e.what());
        } catch (...) {
            LOG_ERROR("invoke_operator '{}' callback failed with unknown exception", operator_id);
        }
        return false;
    }

    // Selection sub-mode
    void set_selection_submode(int mode) { g_selection_submode.store(mode); }
    int get_selection_submode() { return g_selection_submode.load(); }

    bool dispatch_modal_event(const ModalEvent& event) {
        auto* callbacks = g_operator_callbacks.load();
        if (!callbacks || !callbacks->hasModalEventCallback()) {
            return false;
        }

        // Convert python::ModalEvent to core::ModalEvent
        lfs::core::ModalEvent core_evt{};
        core_evt.type = static_cast<lfs::core::ModalEvent::Type>(event.type);
        core_evt.x = event.x;
        core_evt.y = event.y;
        core_evt.delta_x = event.delta_x;
        core_evt.delta_y = event.delta_y;
        core_evt.button = event.button;
        core_evt.action = event.action;
        core_evt.key = event.key;
        core_evt.mods = event.mods;
        core_evt.scroll_x = event.scroll_x;
        core_evt.scroll_y = event.scroll_y;
        core_evt.over_gui = event.over_gui;

        if (!can_acquire_gil())
            return false;
        const GilAcquire gil;
        return callbacks->dispatchModalEvent(core_evt);
    }

    void set_viewport_bounds(float x, float y, float w, float h) {
        std::lock_guard lock(g_viewport.mutex);
        g_viewport.x = x;
        g_viewport.y = y;
        g_viewport.w = w;
        g_viewport.h = h;
        g_viewport.is_set = true;
    }

    void get_viewport_bounds(float& x, float& y, float& w, float& h) {
        if (g_overlay_draw_context.viewport_bounds) {
            const auto& bounds = *g_overlay_draw_context.viewport_bounds;
            x = bounds[0];
            y = bounds[1];
            w = bounds[2];
            h = bounds[3];
            return;
        }
        std::lock_guard lock(g_viewport.mutex);
        x = g_viewport.x;
        y = g_viewport.y;
        w = g_viewport.w;
        h = g_viewport.h;
    }

    bool has_viewport_bounds() {
        if (g_overlay_draw_context.viewport_bounds)
            return true;
        std::lock_guard lock(g_viewport.mutex);
        return g_viewport.is_set;
    }

    void set_overlay_draw_context(const OverlayDrawContext context) {
        g_overlay_draw_context = context;
    }

    OverlayDrawContext get_overlay_draw_context() {
        return g_overlay_draw_context;
    }

    void set_graphics_thread_id(std::thread::id id) { g_graphics_thread_id = id; }

    bool on_graphics_thread() {
        return g_graphics_thread_id != std::thread::id{} &&
               std::this_thread::get_id() == g_graphics_thread_id;
    }

    void schedule_graphics_callback(std::function<void()> fn) {
        std::lock_guard lock(g_graphics_callbacks_mutex);
        g_graphics_callbacks.push_back(std::move(fn));
    }

    bool has_pending_graphics_callbacks() {
        std::lock_guard lock(g_graphics_callbacks_mutex);
        return !g_graphics_callbacks.empty();
    }

    void flush_graphics_callbacks() {
        std::vector<std::function<void()>> pending;
        {
            std::lock_guard lock(g_graphics_callbacks_mutex);
            pending.swap(g_graphics_callbacks);
        }
        for (auto& fn : pending)
            fn();
    }

    void set_thumbnail_callbacks(RequestThumbnailCallback request_cb,
                                 ProcessThumbnailsCallback process_cb,
                                 IsThumbnailReadyCallback ready_cb,
                                 GetThumbnailTextureCallback texture_cb) {
        g_request_thumbnail_cb = request_cb;
        g_process_thumbnails_cb = process_cb;
        g_is_thumbnail_ready_cb = ready_cb;
        g_get_thumbnail_texture_cb = texture_cb;
    }

    void request_thumbnail(const std::string& video_id) {
        if (g_request_thumbnail_cb) {
            g_request_thumbnail_cb(video_id.c_str());
        }
    }

    void process_thumbnails() {
        if (g_process_thumbnails_cb) {
            g_process_thumbnails_cb();
        }
    }

    bool is_thumbnail_ready(const std::string& video_id) {
        if (g_is_thumbnail_ready_cb) {
            return g_is_thumbnail_ready_cb(video_id.c_str());
        }
        return false;
    }

    uint64_t get_thumbnail_texture(const std::string& video_id) {
        if (g_get_thumbnail_texture_cb) {
            return g_get_thumbnail_texture_cb(video_id.c_str());
        }
        return 0;
    }

    namespace {
        std::mutex g_keyboard_capture_mutex;
        std::unordered_set<std::string> g_keyboard_capture_owners;
    } // namespace

    void request_keyboard_capture(const std::string& owner_id) {
        std::lock_guard lock(g_keyboard_capture_mutex);
        g_keyboard_capture_owners.insert(owner_id);
    }

    void release_keyboard_capture(const std::string& owner_id) {
        std::lock_guard lock(g_keyboard_capture_mutex);
        g_keyboard_capture_owners.erase(owner_id);
    }

    bool has_keyboard_capture_request() {
        std::lock_guard lock(g_keyboard_capture_mutex);
        return !g_keyboard_capture_owners.empty();
    }

    namespace {
        InvalidatePollCacheCallback g_invalidate_poll_cache_cb = nullptr;
    } // namespace

    void set_invalidate_poll_cache_callback(InvalidatePollCacheCallback cb) {
        g_invalidate_poll_cache_cb = cb;
    }

    void invalidate_poll_caches(uint8_t dependency) {
        if (g_invalidate_poll_cache_cb) {
            g_invalidate_poll_cache_cb(dependency);
        }
    }

    namespace {
        SignalBridgeCallbacks g_signal_bridge_callbacks;
    } // namespace

    void set_signal_bridge_callbacks(const SignalBridgeCallbacks& callbacks) {
        g_signal_bridge_callbacks = callbacks;
    }

    void update_training_progress(int iteration, float loss, std::size_t num_gaussians) {
        if (g_signal_bridge_callbacks.training_progress) {
            g_signal_bridge_callbacks.training_progress(iteration, loss, num_gaussians);
        }
    }

    void update_training_state(bool is_training, const char* state) {
        g_is_training.store(is_training, std::memory_order_relaxed);
        if (g_signal_bridge_callbacks.training_state) {
            g_signal_bridge_callbacks.training_state(is_training, state);
        }
    }

    void update_trainer_loaded(bool has_trainer, int max_iterations, int initial_iteration) {
        if (g_signal_bridge_callbacks.trainer_loaded) {
            g_signal_bridge_callbacks.trainer_loaded(has_trainer, max_iterations, initial_iteration);
        }
    }

    void update_scene(bool has_scene, const char* path) {
        if (g_signal_bridge_callbacks.scene) {
            g_signal_bridge_callbacks.scene(has_scene, path);
        }
    }

    void update_selection(bool has_selection, int count) {
        g_has_selection.store(has_selection, std::memory_order_relaxed);
        if (g_signal_bridge_callbacks.selection) {
            g_signal_bridge_callbacks.selection(has_selection, count);
        }
    }

    void flush_signals() {
        if (g_signal_bridge_callbacks.flush) {
            g_signal_bridge_callbacks.flush();
        }
    }

    void set_uilist_callbacks(GetUIListInstanceCallback get_instance, WrapUIListLayoutCallback wrap_layout) {
        g_uilist_instance_cb = get_instance;
        g_uilist_layout_cb = wrap_layout;
    }

    void* wrap_uilist_layout(void* layout) {
        return g_uilist_layout_cb ? g_uilist_layout_cb(layout) : nullptr;
    }

    void* get_uilist_instance(const char* id) {
        return g_uilist_instance_cb ? g_uilist_instance_cb(id) : nullptr;
    }

    void set_viewport_overlay_callbacks(HasViewportDrawHandlersCallback has_cb,
                                        InvokeViewportOverlayCallback invoke_cb) {
        g_has_viewport_draw_handlers_cb = has_cb;
        g_invoke_viewport_overlay_cb = invoke_cb;
    }

    void set_viewport_overlay_document_sync_callback(SyncViewportOverlayDocumentCallback sync_cb) {
        g_sync_viewport_overlay_document_cb = sync_cb;
    }

    void set_viewport_overlay_document_unload_callback(
        ViewportOverlayDocumentUnloadCallback unload_cb) {
        g_viewport_overlay_document_unload_cb = unload_cb;
    }

    bool has_viewport_draw_handlers() {
        return g_has_viewport_draw_handlers_cb && g_has_viewport_draw_handlers_cb();
    }

    bool sync_viewport_overlay_document(void* document) {
        return document && g_sync_viewport_overlay_document_cb &&
               g_sync_viewport_overlay_document_cb(document);
    }

    void notify_viewport_overlay_document_unloaded() {
        if (g_viewport_overlay_document_unload_cb)
            g_viewport_overlay_document_unload_cb();
    }

    void invoke_viewport_overlay(const float* view_matrix, const float* proj_matrix,
                                 const float* vp_pos, const float* vp_size,
                                 const float* cam_pos, const float* cam_fwd,
                                 void* overlay_renderer,
                                 void* draw_list) {
        if (g_invoke_viewport_overlay_cb) {
            g_invoke_viewport_overlay_cb(view_matrix, proj_matrix, vp_pos, vp_size,
                                         cam_pos, cam_fwd, overlay_renderer, draw_list);
        }
    }

    static std::function<void(float)> g_scene_time_callback;
    static std::mutex g_scene_time_mutex;

    void set_scene_time_callback(std::function<void(float)> callback) {
        // Callback destruction can acquire the GIL; never do it under this lock.
        {
            std::lock_guard lock(g_scene_time_mutex);
            g_scene_time_callback.swap(callback);
        }
    }

    void clear_scene_time_callback() {
        std::function<void(float)> previous;
        {
            std::lock_guard lock(g_scene_time_mutex);
            previous.swap(g_scene_time_callback);
        }
    }

    bool has_scene_time_callback() {
        std::lock_guard lock(g_scene_time_mutex);
        return g_scene_time_callback != nullptr;
    }

    void tick_scene_time_callback(float clip_time) {
        std::function<void(float)> cb;
        {
            std::lock_guard lock(g_scene_time_mutex);
            cb = g_scene_time_callback;
        }
        if (cb) {
            const GilAcquire gil;
            try {
                cb(clip_time);
            } catch (const std::exception& e) {
                LOG_ERROR("Scene-time callback error: {}", e.what());
            }
        }
    }

} // namespace lfs::python
