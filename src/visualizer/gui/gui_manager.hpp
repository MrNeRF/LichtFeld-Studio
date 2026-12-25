/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "gui/line_renderer.hpp"

#include "core/error_bus.hpp"
#include "core/events.hpp"
#include "core/export.hpp"
#include "gui/async_task_manager.hpp"
#include "gui/gizmo_manager.hpp"
#include "gui/global_context_menu.hpp"
#include "gui/gui_error_consumer.hpp"
#include "gui/gui_input.hpp"
#include "gui/panel_registry.hpp"
#include "gui/panels/menu_bar.hpp"
#include "gui/perf_sampler.hpp"
#include "gui/rml_menu_bar.hpp"
#include "gui/rml_modal_overlay.hpp"
#include "gui/rml_progress_overlay.hpp"
#include "gui/rml_shell_frame.hpp"
#include "gui/rml_status_bar.hpp"
#include "gui/rml_template_browser.hpp"
#include "gui/rml_toast_overlay.hpp"
#include "gui/rml_viewport_overlay.hpp"
#include "gui/rmlui/preview_texture_status.hpp"
#include "gui/rmlui/rmlui_manager.hpp"
#include "gui/scene_tree_session.hpp"
#include "gui/screen_host.hpp"
#include "gui/selection_cursor.hpp"
#include "gui/sequencer_ui_manager.hpp"
#include "gui/sequencer_ui_state.hpp"
#include "gui/startup_overlay.hpp"
#include "gui/ui_context.hpp"
#include "gui/utils/drag_drop_native.hpp"
#include "rendering/render_target_id.hpp"
#include "rendering/rendering_manager.hpp"
#include "rendering/viewport_reference_renderer.hpp"
#include "visualizer/app_store.hpp"
#include "visualizer/gui/video_widget_interface.hpp"
#include <bitset>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct SDL_Cursor;

namespace lfs::vis::op {
    class ModelAlignmentTest;
}

namespace lfs::vis {
    class OrthographicZoomTest;
    class WindowInputDispatchTest;
    class VisualizerImpl;
    class SequencerFrameDemandTest_PropagatesPlaybackStreamAndPreviewDemand_Test;
    class WindowManager;
    class GraphicsImportErrorScope;
    struct CameraOptics;
    class VisualizerImplResetTest_RecoveryDeclineKeepsSidecarSuppressesRepeatAndExplicitSaveDeletesIt_Test;
    class VisualizerImplResetTest_NewProjectClearsRecoveryPromptPendingSoNextOpenProceeds_Test;
    class VisualizerImplResetTest_RecoveredPublishUsesRecoveredCommitKind_Test;
    class VisualizerImplResetTest_RecoveredProjectSwitchDeletesTempOnlyAfterReplacement_Test;
    class VisualizerImplResetTest_FailedNewProjectKeepsRecoveredSessionTemp_Test;
    class VisualizerImplResetTest_RecoveredCloseDeletesTempAfterDocumentTeardown_Test;
    class VisualizerImplResetTest_StartupOffersRecoveryAfterUncleanShutdown_Test;
    class VisualizerImplResetTest_StartupWithCleanLastSessionLeavesBlankSession_Test;
    class VisualizerImplResetTest_UiVisibilityWaitsForMatchingFrame_Test;
    class UiVisibilityTransitionTest_UiVisibilityWaitsForMatchingFrame_Test;
    class UiVisibilityTransitionTest_BottomDockActivationFollowsPendingLayoutAndIgnoresFloatingPanels_Test;
    class VisualizerImplResetTest_UiVisibilityTimeoutCommitsRequestedLayout_Test;
    class UiVisibilityTransitionTest_UiVisibilityTimeoutCommitsRequestedLayout_Test;
    class UiVisibilityTransitionTest_UiVisibilityFinishesWithoutWaitingForFullscreenGuard_Test;
    class UiVisibilityTransitionTest_UiVisibilityRequestsFreshFrameWithoutCooldown_Test;
    class VisualizerImplResetTest_RecoveryDismissalPersistsAndNewerCandidateIsOffered_Test;
    class VisualizerImplResetTest_RecoverThenCleanQuitDoesNotReoffer_Test;
    class VisualizerImplResetTest_RecoverThenDiscardExitRemovesMasterSidecar_Test;
    class VisualizerImplResetTest_RecoverThenCrashStillOffersRecovery_Test;
    class VisualizerImplResetTest_RecoverThenAutosaveEditsForNextRecovery_Test;
    class VisualizerImplResetTest_StartupOffersScratchRecoveryAsUntitled_Test;
    class VisualizerImplResetTest_StartupSweepsEmptyScratchAndDoesNotOffer_Test;
    class VisualizerImplResetTest_StartupPrunesOlderUnlockedScratchFilesAfterOffer_Test;
    class VisualizerImplResetTest_StartupScansLegacyRecoveryDirectory_Test;
    class VisualizerImplResetTest_RecoverTempWithSidecarThenDiscardExitLeavesNoTempFiles_Test;
    class VisualizerImplResetTest_RecoverLegacyScratchThenSaveAsRemovesLegacyFile_Test;
    class VisualizerImplResetTest_FileAssociationPromptDefersUntilStartupAndSplashFinish_Test;

    namespace gui {
        class NativeScenePanel;

        LFS_VIS_API void openPreferencesPanel(std::string section = {});
        [[nodiscard]] LFS_VIS_API std::string consumePreferencesSectionRequest();

        struct GuiHitTestResult {
            bool blocks_pointer = false;
            bool blocks_mouse_button = false;
            bool takes_keyboard_focus = false;
        };

        struct GuiInputState {
            bool has_keyboard_focus = false;
            bool text_input_active = false;
            bool modal_open = false;
        };

        class LFS_VIS_API GuiManager {
        public:
            // The composition inputs of one offscreen render: background and camera effects.
            [[nodiscard]] static ViewportFrameDesc offscreenViewportDesc(
                const RenderSettings& settings, const glm::mat4& view, const CameraOptics& lens,
                std::uint32_t render_height, glm::vec2 aperture_half_extent,
                glm::vec2 ortho_shear = {0.0f, 0.0f});
            void beginImportRenderCheck();
            void endImportRenderCheck();
            std::optional<std::string> pollImportRenderCheck(const core::Uuid& provisional_node);
            void discardImportMesh(uint64_t mesh_id);
            GuiManager(VisualizerImpl* viewer);
            ~GuiManager();

            // Lifecycle
            void init();
            void shutdown();
            // Drop viewport-pass GPU objects (descriptor sets that sample external
            // scene image views) while the Vulkan context is still alive.
            void shutdownViewportCompositors();
            [[nodiscard]] bool render();
            void updateInteractiveTransitions();
            [[nodiscard]] bool isInteractiveTransitionSettling() const;
            void syncVisiblePanelsBeforeSceneRender();
            // Called by camera-thumbnail workers. It schedules one coalesced
            // overlay refresh; only workers wake the GUI for the first pending
            // batch.
            void notifyCameraThumbnailReady(bool defer = false);
            // Called after a bounded main-thread upload batch. The next frame
            // is requested immediately while decoded thumbnails remain ready.
            void notifyCameraThumbnailBatchReady();
            [[nodiscard]] PreviewTextureStatus previewTextureStatus(const std::string& source, Rml::Context* context = nullptr) const;
            void setRmlResizeDeferring(bool defer) { rmlui_manager_.setResizeDeferring(defer); }
            void prepareInput();
            void prepareLayout();
            bool processNativeWindowEvent(const SDL_Event& event) { return rmlui_manager_.processNativeWindowEvent(event); }
            bool requestNativeWindowCapture(const std::string& panel_id, std::function<void(lfs::Result<WindowCapture>)> callback) {
                return rmlui_manager_.requestNativeWindowCapture(panel_id, std::move(callback));
            }
            RmlUIManager::InputDispatchResult dispatchInputEvent(const SDL_Event& event);
            [[nodiscard]] RmlUIManager& rmluiManager() { return rmlui_manager_; }
            void ensureCjkFontsLoaded() { rmlui_manager_.ensureCjkFontsLoaded(); }

            // Sub-manager access
            [[nodiscard]] AsyncTaskManager& asyncTasks() { return async_tasks_; }
            [[nodiscard]] const AsyncTaskManager& asyncTasks() const { return async_tasks_; }
            void enqueueModal(lfs::core::ModalRequest request);
            void openTemplateBrowser(core::Uuid target, std::string save_tree = {});
            [[nodiscard]] RmlModalOverlay* modalOverlay() { return rml_modal_overlay_.get(); }
            [[nodiscard]] const RmlModalOverlay* modalOverlay() const {
                return rml_modal_overlay_.get();
            }
            void enqueueToast(ToastRequest request);
            [[nodiscard]] GizmoManager& gizmo() { return gizmo_manager_; }
            [[nodiscard]] const GizmoManager& gizmo() const { return gizmo_manager_; }
            [[nodiscard]] bool isSequencerVisible() const { return sequencer_visible_; }
            void setSequencerVisible(bool visible);
            // Runs the overlay's Python document sync on the next frame even when no
            // store change or UI event would trigger it.
            void requestViewportOverlaySync() { rml_viewport_overlay_.requestDocumentSync(); }
            void focusMainPanelTab(std::string panel_id) { revealPanel(panel_id); }
            // Shows an enabled area panel: opens its editor unless it is open, and expands a
            // collapsed dock around it.
            void openPanelArea(const std::string& id);
            // Height in window pixels of the area that shows a bottom panel; 0 without one.
            [[nodiscard]] float bottomAreaHeight() const;
            void setBottomAreaHeight(float height);
            [[nodiscard]] GlobalContextMenu& globalContextMenu() { return *global_context_menu_; }
            [[nodiscard]] ScreenHost& screenHost() { return screen_host_; }
            [[nodiscard]] const ScreenHost& screenHost() const { return screen_host_; }

            // State queries
            bool needsAnimationFrame(bool include_export_progress = true) const;
            // Min finite scheduled GUI animation/update delay (seconds). Used by the
            // idle wait path so CSS transitions / timers wake on time without spinning.
            [[nodiscard]] std::optional<double> secondsUntilNextAnimationFrame(
                const char** source = nullptr) const;
            [[nodiscard]] bool isViewportExportLocked() const;

            // Window visibility
            void showWindow(const std::string& name, bool show = true);

            // Viewport region access
            glm::vec2 getViewportPos() const;
            glm::vec2 getViewportSize() const;
            // Only the active view carries the overlay with the top bar.
            [[nodiscard]] float splitTopBarClearance(const ViewId view) const noexcept {
                return view == viewport_layout_.view ? rml_viewport_overlay_.splitTopBarClearance() : 0.0f;
            }
            [[nodiscard]] float splitDividerTopClearance(const ViewId view) const noexcept {
                return view == viewport_layout_.view ? rml_viewport_overlay_.effectiveSplitDividerClearance() : 0.0f;
            }
            void commitUiVisibilityTransitionIfFrameReady(bool frame_ready);
            [[nodiscard]] bool isUiHidden() const { return ui_hidden_; }
            [[nodiscard]] ViewportLayout viewportLayout() const { return viewport_layout_; }
            [[nodiscard]] std::vector<ViewId> visibleViews() const;
            [[nodiscard]] screen::AreaId viewAt(float x, float y) const;
            bool isPositionInViewport(double x, double y) const;
            bool isPositionOverFloatingPanel(double x, double y) const;
            [[nodiscard]] GuiHitTestResult hitTestPointer(double x, double y) const;
            // Event-time press hit shared by input routing and frame ownership.
            [[nodiscard]] GuiHitTestResult hitTestMouseButton(double x, double y) const;
            [[nodiscard]] GuiInputState inputState() const;

            bool isForceExit() const { return force_exit_; }
            void setForceExit(bool value) { force_exit_ = value; }

            [[nodiscard]] SequencerController& sequencer() { return sequencer_ui_.controller(); }
            [[nodiscard]] const SequencerController& sequencer() const { return sequencer_ui_.controller(); }
            [[nodiscard]] SequencerUIManager& sequencerUI() { return sequencer_ui_; }
            [[nodiscard]] const SequencerUIManager& sequencerUI() const { return sequencer_ui_; }

            [[nodiscard]] panels::SequencerUIState& getSequencerUIState() { return sequencer_ui_state_; }
            [[nodiscard]] const panels::SequencerUIState& getSequencerUIState() const { return sequencer_ui_state_; }

            [[nodiscard]] VisualizerImpl* getViewer() const { return viewer_; }
            [[nodiscard]] std::unordered_map<std::string, bool>* getWindowStates() { return &window_states_; }
            [[nodiscard]] const std::unordered_map<std::string, bool>&
            getWindowStates() const {
                return window_states_;
            }
            [[nodiscard]] bool selectAllSceneNodesIfFocused();
            [[nodiscard]] bool toggleSceneSelectionVisibilityIfFocused();
            [[nodiscard]] bool toggleSceneSelectionTrainingIfFocused();
            [[nodiscard]] bool groupSelectedSceneNodesIfFocused();
            [[nodiscard]] bool ungroupSelectedSceneNodeIfFocused();
            [[nodiscard]] bool requestDeleteSceneSelectionIfAvailable();
            [[nodiscard]] SceneTreeSessionChrome captureSceneTreeChrome(
                const lfs::core::Scene& scene) const;
            void applySceneTreeChrome(const SceneTreeSessionChrome& chrome);
            void resetSceneTreeChrome();
            void setTabStripScroll(float value);

            void requestExitConfirmation(
                bool training_in_progress = false);
            void openPreferences();
            [[nodiscard]] std::expected<void, std::string> resetLayout();
            [[nodiscard]] std::expected<void, std::string> resetWindowState();
            void dismissExitConfirmation();
            void noteExitPopupMirror(bool open);
            bool isExitConfirmationPending() const;

            bool isCapturingInput() const;
            bool isModalWindowOpen() const;
            [[nodiscard]] bool isHardwareSelectionRingActive() const;
            [[nodiscard]] bool selectionCursorNeedsRender(float mouse_x, float mouse_y) const;
            [[nodiscard]] SDL_Cursor* pipetteCursor() const noexcept { return pipette_cursor_; }
            [[nodiscard]] bool passiveMouseMoveNeedsRender(float mouse_x, float mouse_y) const;
            [[nodiscard]] std::optional<double> secondsUntilTooltipReveal() const;
            [[nodiscard]] bool isStartupVisible() const { return startup_overlay_.isVisible(); }
            void dismissStartupOverlay() { startup_overlay_.dismiss(); }
            [[nodiscard]] bool isStartupBlockingInput() const;
            [[nodiscard]] bool isStartupLoadPending() const;
            [[nodiscard]] bool shouldDeferFileAssociationPrompt() const;
            void setStartupPluginLoadState(bool started, bool active, float progress,
                                           const std::string& stage);
            void setStartupGpuProgress(std::optional<GpuProgress> progress);
            // Rebuild static @tr: RML content after a runtime language switch.
            // The reload is deferred until no RML interaction is active.
            void requestLocalizationUiRefresh();
            void captureMouseButton(int button, int mods, double x, double y, std::optional<int> chord_key = std::nullopt);
            void captureMouseButtonRelease(int button);
            void captureMouseMove(double x, double y);

            // Thumbnail system (delegates to MenuBar)
            void requestThumbnail(const std::string& video_id);
            void processThumbnails();
            bool isThumbnailReady(const std::string& video_id) const;
            uint64_t getThumbnailTexture(const std::string& video_id) const;

            int getHighlightedCameraUid() const;

            // Drag-drop state for overlays
            [[nodiscard]] bool isDragHovering() const { return drag_drop_hovering_; }

            // Used by native panel wrappers
            void renderSelectionOverlays(const UIContext& ctx);
            void renderViewportDecorations();

        private:
            std::string import_render_error_;
            std::unique_ptr<GraphicsImportErrorScope> import_error_capture_;
            friend class lfs::vis::WindowInputDispatchTest;
            friend class lfs::vis::op::ModelAlignmentTest;
            friend class lfs::vis::SequencerFrameDemandTest_PropagatesPlaybackStreamAndPreviewDemand_Test;
            friend class lfs::vis::VisualizerImplResetTest_RecoveryDeclineKeepsSidecarSuppressesRepeatAndExplicitSaveDeletesIt_Test;
            friend class lfs::vis::VisualizerImplResetTest_NewProjectClearsRecoveryPromptPendingSoNextOpenProceeds_Test;
            friend class lfs::vis::VisualizerImplResetTest_RecoveredPublishUsesRecoveredCommitKind_Test;
            friend class lfs::vis::VisualizerImplResetTest_RecoveredProjectSwitchDeletesTempOnlyAfterReplacement_Test;
            friend class lfs::vis::VisualizerImplResetTest_FailedNewProjectKeepsRecoveredSessionTemp_Test;
            friend class lfs::vis::VisualizerImplResetTest_RecoveredCloseDeletesTempAfterDocumentTeardown_Test;
            friend class lfs::vis::VisualizerImplResetTest_StartupOffersRecoveryAfterUncleanShutdown_Test;
            friend class lfs::vis::VisualizerImplResetTest_StartupWithCleanLastSessionLeavesBlankSession_Test;
            friend class lfs::vis::VisualizerImplResetTest_UiVisibilityWaitsForMatchingFrame_Test;
            friend class lfs::vis::UiVisibilityTransitionTest_UiVisibilityWaitsForMatchingFrame_Test;
            friend class lfs::vis::UiVisibilityTransitionTest_BottomDockActivationFollowsPendingLayoutAndIgnoresFloatingPanels_Test;
            friend class lfs::vis::VisualizerImplResetTest_UiVisibilityTimeoutCommitsRequestedLayout_Test;
            friend class lfs::vis::UiVisibilityTransitionTest_UiVisibilityTimeoutCommitsRequestedLayout_Test;
            friend class lfs::vis::UiVisibilityTransitionTest_UiVisibilityFinishesWithoutWaitingForFullscreenGuard_Test;
            friend class lfs::vis::UiVisibilityTransitionTest_UiVisibilityRequestsFreshFrameWithoutCooldown_Test;
            friend class lfs::vis::VisualizerImplResetTest_RecoveryDismissalPersistsAndNewerCandidateIsOffered_Test;
            friend class lfs::vis::VisualizerImplResetTest_RecoverThenCleanQuitDoesNotReoffer_Test;
            friend class lfs::vis::VisualizerImplResetTest_RecoverThenDiscardExitRemovesMasterSidecar_Test;
            friend class lfs::vis::VisualizerImplResetTest_RecoverThenCrashStillOffersRecovery_Test;
            friend class lfs::vis::VisualizerImplResetTest_RecoverThenAutosaveEditsForNextRecovery_Test;
            friend class lfs::vis::VisualizerImplResetTest_StartupOffersScratchRecoveryAsUntitled_Test;
            friend class lfs::vis::VisualizerImplResetTest_StartupSweepsEmptyScratchAndDoesNotOffer_Test;
            friend class lfs::vis::VisualizerImplResetTest_StartupPrunesOlderUnlockedScratchFilesAfterOffer_Test;
            friend class lfs::vis::VisualizerImplResetTest_StartupScansLegacyRecoveryDirectory_Test;
            friend class lfs::vis::VisualizerImplResetTest_RecoverTempWithSidecarThenDiscardExitLeavesNoTempFiles_Test;
            friend class lfs::vis::VisualizerImplResetTest_RecoverLegacyScratchThenSaveAsRemovesLegacyFile_Test;
            friend class lfs::vis::VisualizerImplResetTest_FileAssociationPromptDefersUntilStartupAndSplashFinish_Test;
            [[nodiscard]] ViewportLayout activeViewportLayout(const ScreenState& screen) const;
            void syncEditorFlags();
            void applyScreenCursor(screen::GestureCursor cursor);
            [[nodiscard]] ViewportFrameDesc buildViewportFrameDesc(
                ViewId id, glm::uvec2 extent, std::size_t frame_slot) const;

            friend class lfs::vis::OrthographicZoomTest;
            void setupEventHandlers();
            void applyDefaultStyle();
            void initMenuBar();
            void registerNativePanels();
            void updateInputOverrides(const PanelInputState& input, bool mouse_in_viewport);
            void applyUiScale(float scale);
            void rebuildFonts(float scale);
            void initCustomCursors();
            void destroyCustomCursors();
            void applyRmlCursorRequest(RmlCursorRequest req);
            void updateFloatingPanelCursorVisibility();
            void renderFloatingPanelDragCursor();
            void destroyFloatingPanelDragCursorGeometry();
            void prepareSelectionRingCursor(float mouse_x, float mouse_y);

            struct SelectionRingCursorKey {
                int radius_px = 0;
                std::size_t theme_signature = 0;
                SelectionCursorColor color;
                SelectionCursorOperation operation = SelectionCursorOperation::Replace;

                bool operator==(const SelectionRingCursorKey&) const = default;
            };

            struct SelectionRingCursorParameters {
                SelectionRingCursorKey key;
                SelectionCursorOperation operation = SelectionCursorOperation::Replace;
            };

            [[nodiscard]] std::optional<SelectionRingCursorParameters>
            selectionRingCursorParameters(float mouse_x, float mouse_y) const;
            [[nodiscard]] std::optional<SelectionRingCursorParameters>
            computeSelectionRingCursorParameters(float mouse_x, float mouse_y) const;
            struct SelectionRingCursorCache {
                bool valid = false;
                std::uint64_t frame_serial = 0;
                std::optional<SelectionRingCursorParameters> parameters;
            };
            struct DevResourceScanResult {
                std::unordered_map<std::string, std::filesystem::file_time_type> file_times;
                bool rml_changed = false;
                bool locale_changed = false;
                bool scan_failed = false;
            };
            void initDevResourceHotReload();
            void pollDevResourceHotReload();
            static DevResourceScanResult scanDevResourceFilesSnapshot(
                std::filesystem::path rml_dir,
                std::filesystem::path locale_dir,
                std::unordered_map<std::string, std::filesystem::file_time_type> previous_times,
                bool detect_changes);
            void launchDevResourceScan(bool detect_changes = true);
            bool consumeDevResourceScanResult();
            bool shouldDeferDevResourceHotReload() const;
            bool reloadLocalizationResources();
            void reloadRmlResources();
            [[nodiscard]] bool cameraThumbnailRefreshDue(
                std::chrono::steady_clock::time_point now) const;
            bool consumeCameraThumbnailRefresh();

            [[nodiscard]] bool isVramHudOverlayVisible() const;
            [[nodiscard]] PanelAnimationVisibility panelAnimationVisibility() const;
            [[nodiscard]] bool drainGraphicsFramesForInteractiveTransition(
                lfs::vis::WindowManager& window_manager,
                const char* transition_name);
            void applyInteractiveTransitionCooldown(
                std::chrono::steady_clock::time_point& next_allowed_at,
                std::chrono::steady_clock::time_point now,
                bool training_active);
            void queueUiVisibilityToggle();
            void queueSideDockToggle(lfs::core::SideDock side);
            void revealPanel(const std::string& id);
            // Edits the screen on the viewer thread; `edit` returns whether the layout changed.
            void editScreenAreas(const std::function<bool(screen::Screen&)>& edit);
            // Editors of the open areas that show bottom panels, the timeline last.
            [[nodiscard]] std::vector<std::string> bottomPanelEditors() const;
            // Closes every open bottom area, or opens the ones it closed before.
            void toggleBottomAreas();
            void requestUiVisibilityToggle();
            void updateUiVisibilityTransition();
            void commitUiVisibilityTransition(bool matched_frame);
            void queueFullscreenToggle();
            void requestFullscreenToggle();
            void updateFullscreenTransition();
            enum class InteractiveTransitionTrainingPolicy {
                KeepRunning,
                PauseAndResume,
            };
            void beginInteractiveTransitionGuard(InteractiveTransitionTrainingPolicy training_policy);
            void updateInteractiveTransitionGuard();
            void endInteractiveTransitionGuard();

            struct EditorContextUpdateStamp {
                bool valid = false;
                bool has_scene_manager = false;
                bool has_trainer_manager = false;
                bool has_dataset = false;
                bool has_training_model = false;
                bool trainer_running = false;
                bool trainer_paused = false;
                bool trainer_finished = false;
                std::uint64_t scene_generation = 0;
                std::uint64_t selection_generation = 0;
                std::uint64_t scene_node_count = 0;

                bool operator==(const EditorContextUpdateStamp&) const = default;
            };

            // Core dependencies
            VisualizerImpl* viewer_;

            // Owned components
            std::unique_ptr<RmlModalOverlay> rml_modal_overlay_;
            std::unique_ptr<RmlTemplateBrowser> rml_template_browser_;
            std::unique_ptr<RmlProgressOverlay> rml_progress_overlay_;
            std::unique_ptr<RmlToastOverlay> rml_toast_overlay_;
            std::unique_ptr<lfs::gui::IVideoExtractorWidget> video_widget_;

            // UI state only
            std::unordered_map<std::string, bool> window_states_;
            bool show_main_panel_ = true;
            bool show_vram_hud_ = false;
            bool perf_hud_expanded_ = true;
            bool perf_hud_visible_published_ = false;
            PerfSampler perf_sampler_;
            std::chrono::steady_clock::time_point last_hud_sample_{};
            bool last_hud_expanded_ = false;
            std::chrono::steady_clock::time_point ui_visibility_deadline_{};
            bool ui_toggle_pending_ = false;
            bool ui_visibility_resize_active_ = false;
            bool ui_visibility_layout_committed_ = false;
            bool ui_visibility_target_ready_ = false;
            bool ui_visibility_target_hidden_ = false;
            ViewportLayout ui_visibility_target_layout_{};
            std::chrono::steady_clock::time_point fullscreen_toggle_next_allowed_at_{};
            std::chrono::steady_clock::time_point interactive_transition_guard_until_{};
            bool fullscreen_toggle_pending_ = false;
            bool fullscreen_target_state_ = false;
            bool interactive_transition_resume_training_ = false;
            bool interactive_transition_pause_pending_ = false;
            std::optional<AppStore::GTMetricsOverlayConfig> published_gt_metrics_overlay_config_;
            bool menu_labels_synced_ = false;
            std::uint64_t synced_menu_entries_version_ = 0;
            std::uint64_t synced_menu_language_generation_ = 0;

            // Panel layout and viewport
            bool sequencer_visible_ = false;
            std::vector<std::string> hidden_bottom_editors_;
            ViewportLayout viewport_layout_;
            bool force_exit_ = false;
            bool exit_confirmation_requested_ = false;
            bool exit_confirmation_dismissed_ = false;

            std::unique_ptr<MenuBar> menu_bar_;

            panels::SequencerUIState sequencer_ui_state_;
            SequencerUIManager sequencer_ui_;
            GizmoManager gizmo_manager_;

            std::string focus_panel_name_;
            bool ui_hidden_ = false;

            // Font storage
            FontSet::FontHandle font_regular_ = nullptr;
            FontSet::FontHandle font_bold_ = nullptr;
            FontSet::FontHandle font_heading_ = nullptr;
            FontSet::FontHandle font_small_ = nullptr;
            FontSet::FontHandle font_section_ = nullptr;
            FontSet::FontHandle font_monospace_ = nullptr;
            FontSet::FontHandle mono_fonts_[FontSet::MONO_SIZE_COUNT] = {};
            float mono_font_scales_[FontSet::MONO_SIZE_COUNT] = {};
            FontSet buildFontSet() const;

            // Async task management
            AsyncTaskManager async_tasks_;

            StartupOverlay startup_overlay_;
            RmlShellFrame rml_shell_frame_;
            RmlViewportOverlay rml_viewport_overlay_;
            RmlMenuBar rml_menu_bar_;
            bool menu_pointer_capture_active_ = false;
            bool startup_overlay_pointer_capture_active_ = false;
            RmlStatusBar rml_status_bar_;
            std::unique_ptr<GlobalContextMenu> global_context_menu_;
            ScreenHost screen_host_;
            bool deferred_startup_work_pending_ = false;
            bool first_render_completed_ = false;

            // Native drag-drop handler
            NativeDragDrop drag_drop_;
            bool drag_drop_hovering_ = false;

            // DPI scaling
            float current_ui_scale_ = 1.0f;
            float pending_ui_scale_ = 0.0f;

            bool cuda_unavailable_notified_ = false;

            // File association prompt (Windows only, one-shot)
            bool file_association_checked_ = false;
            void promptFileAssociation();

            // RmlUI integration
            RmlUIManager rmlui_manager_;
            std::shared_ptr<lfs::vis::ViewportReferenceResources> viewport_compositor_resources_;
            std::unordered_map<ViewId, std::unique_ptr<lfs::vis::ViewportReferenceRenderer>> viewport_compositors_;
            std::unordered_map<ViewId, RenderTargetId> viewport_pass_targets_;
            std::unordered_map<ViewId, std::vector<LineRendererCommand>> view_overlay_commands_;
            bool vulkan_gui_ = false;
            SDL_Cursor* pipette_cursor_ = nullptr;
            SDL_Cursor* selection_add_cursor_ = nullptr;
            SDL_Cursor* selection_remove_cursor_ = nullptr;
            SDL_Cursor* selection_intersect_cursor_ = nullptr;
            SDL_Cursor* last_selection_cursor_ = nullptr;
            SDL_Cursor* selection_ring_cursor_ = nullptr;
            SDL_Cursor* selection_ring_cursor_pending_destroy_ = nullptr;
            mutable SelectionRingCursorKey selection_ring_cursor_key_;
            mutable bool selection_ring_cursor_attempted_ = false;
            mutable SelectionRingCursorCache selection_ring_cursor_cache_;
            mutable std::size_t selection_ring_theme_signature_ = 0;
            mutable bool selection_ring_theme_signature_valid_ = false;
            std::vector<uint8_t> selection_add_badge_pixels_;
            std::vector<uint8_t> selection_remove_badge_pixels_;
            std::vector<uint8_t> selection_intersect_badge_pixels_;
            int selection_badge_width_ = 0;
            int selection_badge_height_ = 0;
            bool floating_panel_cursor_hidden_ = false;
            Rml::CompiledGeometryHandle floating_panel_drag_cursor_geometry_ = 0;
            float floating_panel_drag_cursor_geometry_scale_ = 0.0f;

            // Native panel wrapper storage (registered with PanelRegistry)
            std::vector<std::shared_ptr<IPanel>> native_panel_storage_;
            std::shared_ptr<NativeScenePanel> native_scene_panel_;
            SceneTreeSessionChrome pending_scene_tree_chrome_;
            uint64_t panel_frame_serial_ = 0;
            uint8_t ui_layout_settle_frames_ = 0;
            bool ui_layout_changed_during_resize_ = false;
            EditorContextUpdateStamp last_editor_context_update_stamp_;
            glm::vec2 last_ui_layout_work_pos_{-1.0f, -1.0f};
            glm::vec2 last_ui_layout_work_size_{-1.0f, -1.0f};
            bool last_ui_layout_ui_hidden_ = false;
            std::uint64_t last_ui_layout_screen_generation_ = 0;
            uint64_t last_ui_layout_panel_visibility_revision_ = 0;
            std::optional<bool> console_flag_seen_;
            std::optional<bool> sequencer_flag_seen_;
            // Axis widget hover in the last drawn frame (see GizmoManager::viewportGizmoHover).
            int drawn_viewport_gizmo_hover_ = -1;
            bool drawn_pointer_in_viewport_ = false;
            bool dock_resize_interaction_active_ = false;
            std::uint64_t last_pre_scene_panel_sync_generation_ = 0;

            std::atomic<bool> camera_thumbnail_refresh_pending_{false};
            std::atomic<std::int64_t> camera_thumbnail_refresh_due_ns_{0};
            std::atomic<std::int64_t> camera_thumbnail_last_refresh_ns_{0};

            struct DevResourceWatchState {
                bool enabled = false;
                std::filesystem::path rml_dir;
                std::filesystem::path locale_dir;
                std::unordered_map<std::string, std::filesystem::file_time_type> file_times;
                std::chrono::steady_clock::time_point next_scan{};
                std::future<DevResourceScanResult> scan_future;
                bool pending_rml_reload = false;
                bool pending_locale_reload = false;
            };

            DevResourceWatchState dev_resource_watch_;
            bool pending_localization_ui_refresh_ = false;
            std::uint64_t localized_rml_language_generation_ = std::numeric_limits<std::uint64_t>::max();
            mutable std::filesystem::path random_init_preview_cached_init_path_;
            mutable bool random_init_preview_has_gaussian_init_ = false;

            // Native ErrorBus surfacing (Phase 8). Declared last so
            // error_subscription_ unsubscribes before any other member (the
            // modal overlay included) is torn down; error_consumer_ outlives
            // its subscription per the frozen lifetime rule.
            std::unique_ptr<GuiErrorConsumer> error_consumer_;
            lfs::Subscription error_subscription_;
        };
    } // namespace gui
} // namespace lfs::vis
