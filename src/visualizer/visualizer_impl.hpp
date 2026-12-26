/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/editor_context.hpp"
#include "core/error_codes.hpp"
#include "core/frame_state_machine.hpp"
#include "core/job_registry.hpp"
#include "core/main_loop.hpp"
#include "core/parameter_manager.hpp"
#include "core/parameters.hpp"
#include "core/training_manager.hpp"
#include "core/training_progress_publisher.hpp"
#include "gui/gui_manager.hpp"
#include "input/camera_animation_cadence.hpp"
#include "input/input_controller.hpp"
#include "input/view_targets.hpp"
#include "internal/viewport.hpp"
#include "project/project_lifecycle.hpp"
#include "project/session_state.hpp"
#include "rendering/camera_optics.hpp"
#include "rendering/rendering.hpp"
#include "rendering/rendering_manager.hpp"
#include "scene/point_cloud_updates.hpp"
#include "scene/scene_manager.hpp"
#include "screen/screen_service.hpp"
#include "tools/tool_base.hpp"
#include "visualizer/scene_capture_job_queue.hpp"
#include "visualizer/visualizer.hpp"
#include "window/window_manager.hpp"
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

struct SDL_Window;

class DepthWindowDragLifecycleTest;

namespace lfs::python {
    struct SequencerUIStateData;
} // namespace lfs::python

namespace lfs::vis::gui {
    class CollisionJobsTest;
}

namespace lfs::vis {
    class SceneManager;
    namespace vr {
        class OpenXrService;
    } // namespace vr
} // namespace lfs::vis

namespace lfs::vis {
    class DataLoadingService;
    class OffscreenViewportRenderer;

    // Borrowed only for the synchronous replacement. The document and trainer
    // become current together, before any Ready or scene load notification.
    struct PreparedTrainingReset {
        project::ProjectLifecycle& lifecycle;
        project::ProjectLifecycle::PreparedTrainingSnapshot snapshot;
        bool preserve_schedule;
        std::function<lfs::Status(core::Scene&)> prepare_scene;
    };

    namespace shaders {
        class ShaderService;
    } // namespace shaders

    namespace tools {
        class AlignTool;
        class ScaleDistanceTool;
        class SelectionTool;
    } // namespace tools

    // A still export averaged over one or more aperture samples. It copies the view
    // and settings and holds no graphics resources, so any thread may destroy it.
    struct ApertureExport {
        RenderSettings settings;
        Viewport viewport; // Unshifted, in render pixels.
        CameraOptics lens{};
        std::vector<ApertureSample> samples{{.weight = 1.0f}}; // One sample at the center is the whole pupil.
        glm::ivec2 size{0};
        int reference_height = 0;
        RenderingManager::OffscreenRevision revision{};
        std::vector<glm::vec3> light{}; // Linear sum at the output size.
        core::Tensor image{};           // The capture itself, when nothing is averaged.
    };

    class LFS_VIS_API VisualizerImpl : public Visualizer, public ViewTargets {
        friend class SequencerFrameDemandTest_PropagatesPlaybackStreamAndPreviewDemand_Test;
        friend class SequencerFrameDemandTest_AppendedNumberedSourcesPlayIndependentlyAndRestore_Test;
        friend class gui::GuiManager;
        friend class gui::AsyncTaskManager;
        friend class gui::CollisionJobsTest;

    public:
        explicit VisualizerImpl(const ViewerOptions& options);
        ~VisualizerImpl() override;

        void run() override;
        [[nodiscard]] std::string lastStartupError() const override { return startup_error_; }
        void setParameters(const lfs::core::param::TrainingParameters& params) override;
        std::expected<void, std::string> loadPLY(const std::filesystem::path& path) override;
        std::expected<void, std::string> addSplatFile(const std::filesystem::path& path) override;
        std::expected<void, std::string> loadDataset(const std::filesystem::path& path) override;
        std::expected<void, std::string> loadCheckpointForTraining(const std::filesystem::path& path) override;
        void consolidateModels() override;
        [[nodiscard]] std::expected<void, std::string> clearScene() override;
        core::Scene& getScene() override { return scene_manager_->getScene(); }
        [[nodiscard]] const core::Scene& getScene() const {
            return scene_manager_->getScene();
        }
        std::shared_ptr<PointCloudUpdateManager> pointCloudUpdates() override { return std::atomic_load(&point_cloud_updates_); }
        bool postWork(WorkItem work) override;
        bool pumpPostedWorkForProjectWrite() override;
        bool postRenderWork(WorkItem work);
        bool postSceneCaptureWork(WorkItem work);
        [[nodiscard]] bool hasActiveSceneCaptureJob() const noexcept {
            return scene_capture_jobs_.hasActive();
        }
        void completeSceneCaptureFrame(bool frame_recorded);
        [[nodiscard]] bool isOnViewerThread() const override {
            return std::this_thread::get_id() == viewer_thread_id_;
        }
        [[nodiscard]] bool acceptsPostedWork() const override;
        [[nodiscard]] bool isProcessingRenderWork() const {
            assert(isOnViewerThread());
            return processing_render_work_;
        }
        void setShutdownRequestedCallback(std::function<void()> callback) override;
        void set_evaluation_weights_preparer(
            std::function<std::optional<core::nn::WeightFile>(bool allow_download)> preparer) override;
        std::expected<void, std::string> startTraining() override;
        [[nodiscard]] bool isPreparingStartupGpu() const;
        [[nodiscard]] bool startupBlocksInput() const;
        [[nodiscard]] bool isPreparingTrainingPreview() const;
        [[nodiscard]] bool isTrainingStartPending() const {
            return project_lifecycle_ && project_lifecycle_->isTrainingStartPending();
        }
        bool cancelTrainingStartPreparation() {
            return project_lifecycle_ && project_lifecycle_->cancelTrainingStartPreparation();
        }
        [[nodiscard]] ProjectTrainingSessionState
        projectTrainingSessionState() const override;
        lfs::Result<void>
        restoreProjectTrainingSession(bool then_start = false) override;
        [[nodiscard]] std::optional<int>
        trainingStartOverwriteConflict() override;
        lfs::Result<void>
        projectSave(bool regenerate_preview = true) override;
        lfs::Result<void>
        projectSaveAs(const std::filesystem::path& path,
                      bool regenerate_preview = true) override;
        lfs::Result<void>
        projectSaveAs(const std::filesystem::path& path,
                      bool regenerate_preview,
                      bool fresh_training_start);
        lfs::Result<void>
        projectCreateAt(
            const std::filesystem::path& path,
            ProjectSwitchDisposition disposition =
                ProjectSwitchDisposition::RequireClean,
            bool allow_existing_destination_replacement = false) override;
        lfs::Result<void> projectSaveAsExplicit(
            const std::filesystem::path& path,
            bool regenerate_preview = true);
        // Returns true when the load was queued behind a trainer stop.
        bool deferLoadFileForTraining(
            const lfs::core::events::cmd::LoadFile& cmd);
        [[nodiscard]] bool loadFileWipeWouldNeedConfirmation(
            bool is_dataset,
            bool replace,
            bool discard_changes) override;
        // True when confirmation was emitted and the caller must not load.
        bool preflightLoadFileWipe(const lfs::core::events::cmd::LoadFile& cmd);
        [[nodiscard]] bool loadFileWouldReplaceScene(
            bool is_dataset,
            bool replace) const;
        bool resetUntitledSessionForReplaceLoad(bool cancel_pending_import = true);
        lfs::Result<ProjectOpenOutcome>
        projectOpen(
            const std::filesystem::path& path,
            ProjectSwitchDisposition disposition =
                ProjectSwitchDisposition::RequireClean) override;
        lfs::Result<void>
        projectCompact() override;
        lfs::Result<void> projectEmbedDataset() override;
        lfs::Result<bool>
        projectIsDirty() override;
        lfs::Result<bool>
        projectHasPath() override;
        lfs::Result<bool>
        projectIsBlank() override;
        lfs::Result<ProjectInfo>
        projectGetInfo() override;
        void projectMarkSessionChapterCommitted(std::string_view chapter) override;
        [[nodiscard]] bool projectSessionRestoreInProgress() const override {
            return applying_project_session_restore_.load(std::memory_order_acquire);
        }
        void recoverDeferredProjectPayloadsAfterUndo(
            std::vector<lfs::core::Uuid> node_uuids);
        ProjectDisplayInfo projectGetDisplayInfo() override;
        lfs::Result<std::optional<lfs::io::project::ProjectLicense>>
        projectGetLicense() override;
        lfs::Result<void> projectSetLicense(
            const lfs::io::project::ProjectLicense& license) override;
        lfs::Result<void> projectClearLicense() override;
        lfs::Result<void>
        projectSetPreview(
            std::span<const std::byte> png_bytes,
            const std::filesystem::path& expected_path = {},
            std::string expected_project_uuid = {}) override;
        lfs::Result<ProjectWritePoll>
        projectPollWrite() override;
        lfs::Result<void> applyCameraMask(const lfs::core::Uuid& camera_uuid, const std::filesystem::path& image, std::shared_ptr<const std::vector<std::byte>> png, int mask_width, int mask_height) override;
        lfs::Result<ProjectTrainingSource>
        projectTrainingSource() override;
        bool consumeProjectSaveStarted() override;
        bool consumeProjectCreateSucceeded() override;
        bool projectCreatePending() const override;
        [[nodiscard]] bool projectOpenPending() const override;
        void projectWaitWrite() override;
        lfs::Result<ProjectMenuInfo>
        projectGetMenuInfo() override;
        lfs::Result<void>
        projectClearRecentFiles() override;
        lfs::Result<void>
        projectRemoveRecentFile(const std::filesystem::path& path) override;
        [[nodiscard]] bool projectContainsEmbeddedSecrets() const;

        // Getters for GUI (delegating to state manager)
        lfs::training::Trainer* getTrainer() const { return trainer_manager_->getTrainer(); }

        // Component access
        TrainerManager* getTrainerManager() { return trainer_manager_.get(); }
        const TrainerManager* getTrainerManager() const {
            return trainer_manager_.get();
        }
        SceneManager* getSceneManager() override { return scene_manager_.get(); }
        const SceneManager* getSceneManager() const { return scene_manager_.get(); }
        SDL_Window* getWindow() const { return window_manager_->getWindow(); }
        WindowManager* getWindowManager() { return window_manager_.get(); }
        const WindowManager* getWindowManager() const {
            return window_manager_.get();
        }
        shaders::ShaderService* getShaderService() { return shader_service_.get(); }
        const shaders::ShaderService* getShaderService() const { return shader_service_.get(); }
        RenderingManager* getRenderingManager() override { return rendering_manager_.get(); }
        const RenderingManager* getRenderingManager() const {
            return rendering_manager_.get();
        }
        gui::GuiManager* getGuiManager() { return gui_manager_.get(); }
        const gui::GuiManager* getGuiManager() const {
            return gui_manager_.get();
        }
        [[nodiscard]] JobRegistry& jobs() noexcept {
            return job_registry_;
        }
        [[nodiscard]] const JobRegistry& jobs() const noexcept {
            return job_registry_;
        }
        [[nodiscard]] std::shared_ptr<core::Tensor> captureOffscreenViewport(const ExportImageRequest& export_request, int supersampling) override;
        // The steps of that capture, on the viewer thread. Sampling the aperture takes one render
        // per sample, which the caller posts one by one so that the viewer stays responsive.
        // Null when the composited path is ineligible.
        [[nodiscard]] std::unique_ptr<ApertureExport> beginApertureExport(const ExportImageRequest& export_request,
                                                                          int supersampling, bool sample_aperture);
        // False when the composited path cannot draw the scene. The caller releases the export, also after an error.
        [[nodiscard]] bool renderApertureSample(ApertureExport& aperture, std::size_t index);
        [[nodiscard]] core::Tensor encodeApertureExport(ApertureExport& aperture) const;
        void releaseApertureExport();
        // The active 3D view's camera.
        const Viewport& getViewport() const { return screen_service_.activeView3D().camera; }
        Viewport& getViewport() { return screen_service_.activeView3D().camera; }
        [[nodiscard]] screen::ScreenService& screens() { return screen_service_; }
        [[nodiscard]] const screen::ScreenService& screens() const { return screen_service_; }

        // ViewTargets
        [[nodiscard]] ViewTarget activeView() override;
        [[nodiscard]] ViewTarget viewAt(float x, float y) override;
        [[nodiscard]] ViewTarget findView(ViewId id) override;
        [[nodiscard]] ViewId viewId(const Viewport& viewport) const override;
        void forEachView(const std::function<void(ViewTarget)>& visit) override;
        [[nodiscard]] std::uint64_t viewEpoch() const override { return screen_service_.screenEpoch(); }
        void activateView(ViewId id) override;
        // Runs a named command on one 3D view: frame_all, frame_selected,
        // area:quad. Returns false for unknown commands or views.
        [[nodiscard]] screen::Rect areaRect(screen::AreaId id);
        bool runViewCommand(ViewId id, std::string_view command) override;
        // Until every view renders on its own, the renderer's settings carry the
        // active view's half; this keeps the two in step each frame.
        [[nodiscard]] lfs::Result<
            lfs::io::project::ProjectSessionChapters>
        captureProjectSession(
            lfs::io::project::ReferencesChapter*
                references = nullptr,
            const std::filesystem::path& project_root =
                {},
            std::span<const lfs::core::Uuid>
                omit_node_uuids = {}) const;
        [[nodiscard]] project::GuiSessionRestoreTicket
        stagePreparedProjectSessionRestore(
            project::PreparedGuiSessionRestore prepared);
        [[nodiscard]] bool
        isProjectSessionRestorePending() const noexcept {
            return gui_session_restore_.hasPending() ||
                   pending_project_tools_restore_.has_value();
        }
        void tryApplyProjectSessionTools(
            project::GuiSessionRestoreTicket ticket);
        void noteHydrationTerminalForRestoreTicket(
            project::GuiSessionRestoreTicket ticket);
        void noteGuiSessionRestoreOwnerReady(
            std::uint64_t panels_registration_revision);
        void deactivateProjectTools();
        void bindTrainerProjectSnapshotTarget();
        // FPS monitoring
        [[nodiscard]] float getAverageFPS() const {
            return rendering_manager_ ? rendering_manager_->getAverageFPS() : 0.0f;
        }

        tools::AlignTool* getAlignTool() {
            return align_tool_.get();
        }

        const tools::AlignTool* getAlignTool() const {
            return align_tool_.get();
        }

        tools::ScaleDistanceTool* getScaleDistanceTool() {
            return scale_distance_tool_.get();
        }

        const tools::ScaleDistanceTool* getScaleDistanceTool() const {
            return scale_distance_tool_.get();
        }

        tools::SelectionTool* getSelectionTool() {
            return selection_tool_.get();
        }

        const tools::SelectionTool* getSelectionTool() const {
            return selection_tool_.get();
        }

        InputController* getInputController() {
            return input_controller_.get();
        }
        const InputController* getInputController() const {
            return input_controller_.get();
        }

        DataLoadingService* getDataLoader() {
            return data_loader_.get();
        }
        ParameterManager* getParameterManager() {
            return parameter_manager_.get();
        }
        const ParameterManager* getParameterManager() const {
            return parameter_manager_.get();
        }

        EditorContext& getEditorContext() { return editor_context_; }
        const EditorContext& getEditorContext() const { return editor_context_; }

        // Undo/Redo
        void undo();
        void redo();

        // GUI manager
        std::unique_ptr<gui::GuiManager> gui_manager_;
        JobRegistry job_registry_;
        friend class AlignDepthIntegrationTest;
        friend class gui::GuiManager;
        friend class project::ProjectLifecycle;
        friend class ::DepthWindowDragLifecycleTest;
        friend class DepthWindowPanelsInteractionTest;
        friend class DepthWindowGtHookTest;
        friend class P5SessionCaptureTestAccess;
        friend class TrainerManager;
        friend struct SaveRecoveryTestAccess;
        friend class CollisionProjectOpenTest;
        friend class StoredSessionResetTest;
        friend void installSessionTestInputController(VisualizerImpl& viewer);
        friend class McpSceneExportTest_ShutdownCancelsAndDrainsActiveArchive_Test;
        friend class VisualizerImplResetTest_AprilTagJobShutdownSettlesPendingRequestWaiter_Test;
        friend class VisualizerImplResetTest_StartupReadinessDefersSceneAndServices_Test;
        friend class VisualizerImplResetTest_ClosingStartupCancelsPreparationBeforeServices_Test;
        friend class VisualizerImplResetTest_FileAssociationPromptDefersUntilStartupAndSplashFinish_Test;
        friend class VisualizerImplResetTest_DirectSplatLoadRejectsActiveTrainingWithoutConsent_Test;
        friend class VisualizerImplResetTest_DirectSplatLoadWithoutActiveTrainingStillReplacesScene_Test;
        friend class VisualizerImplResetTest_ActiveProjectPreviewWritePreservesEditsAndQueuesSave_Test;
        friend class VisualizerImplResetTest_ProjectSaveLeavesTransientNodesOut_Test;
        friend class VisualizerImplResetTest_EditModeDepthBoxWorksAfterSelectWasRequestedDuringTraining_Test;
        friend class VisualizerImplResetTest_AsyncTrainingBindReturnsBeforeSlowWriteAndCoalescesStarts_Test;
        friend class VisualizerImplResetTest_AsyncTrainingBindFailureDoesNotStart_Test;
        friend class VisualizerImplResetTest_AsyncTrainingBindCloseDoesNotStart_Test;
        friend class VisualizerImplResetTest_AsyncViewerTrainingStartCanBeCanceledBeforeInitialization_Test;
        friend class VisualizerImplResetTest_AsyncTrainingBindCancelDoesNotStart_Test;
        friend class VisualizerImplResetTest_AsyncTrainingBoundProjectPropagatesStartRejection_Test;

        friend class VisualizerImplResetTest_AsyncTrainingBindWaitsForAutosave_Test;
        friend class VisualizerImplResetTest_AsyncTrainingBindTrainerReplacementCancels_Test;
        friend class VisualizerImplResetTest_AsyncPausedPreparationCancelPreservesSession_Test;
        friend class VisualizerImplResetTest_AsyncPreparationCancelDrainsDeferredLoad_Test;
        friend class VisualizerImplResetTest_AsyncPausedExplicitPreparationAdoptsItsSnapshot_Test;

        friend class VisualizerImplResetTest_OpenWithoutRestoreKeepsCheckpointBytesOnSave_Test;
        friend class VisualizerImplResetTest_StartWhileProjectIsLoadingReturnsRetryReason_Test;
        friend class VisualizerImplResetTest_LazyCheckpointReopenPreservesAppearance_Test;
        friend class VisualizerImplResetTest_StoredSessionAtPrmsIterationsReportsCompleted_Test;
        friend class VisualizerImplResetTest_StoredSessionBelowPrmsIterationsReportsNotCompleted_Test;
        friend class VisualizerImplResetTest_StoredPausedSessionReportsSavedGutAndCap_Test;
        friend class VisualizerImplResetTest_StopStoredSessionWithoutResumingKeepsCheckpointAndEntersEditMode_Test;
        friend class VisualizerImplResetTest_OpenWithoutRestoreKeepsCheckpointBytesOnAutosave_Test;
        friend class VisualizerImplResetTest_CreateProjectAtWritesBindsAndRegistersMru_Test;
        friend class VisualizerImplResetTest_CreateProjectAtRefusesExistingDestination_Test;
        friend class VisualizerImplResetTest_CreateProjectAtOverwriteReplacesExistingAtomically_Test;
        friend class VisualizerImplResetTest_CreateProjectAtOverwriteLeavesUnreadableFileAndScene_Test;
        friend class VisualizerImplResetTest_ProjectCreateEventWithoutOverwritePreservesOpenScene_Test;
        friend class VisualizerImplResetTest_CreateProjectAtRejectsScratchAndUnpublishedPaths_Test;
        friend class VisualizerImplResetTest_CreateProjectRequireCleanFailsOnDirtySession_Test;
        friend class VisualizerImplResetTest_TrainingStartAutoCreateSuffixesOnCollision_Test;
        friend class VisualizerImplResetTest_DatasetLoadIntoBlankCreatedProjectKeepsBinding_Test;
        friend class VisualizerImplResetTest_ProjectCreateOnDirtyEmitsCreatePath_Test;
        friend class VisualizerImplResetTest_ProjectCreateOnDirtyForwardsOverwriteAuthorization_Test;
        friend class VisualizerImplResetTest_StartupScansLegacyWorkingTmpDirectory_Test;
        friend class VisualizerImplResetTest_StartupPruneNeverTouchesProjectLocation_Test;
        friend class VisualizerImplResetTest_ScratchDirectoryFollowsProjectLocationPreference_Test;
        friend class VisualizerImplResetTest_ScratchDirectoryFallsBackToRootWhenProjectLocationUnusable_Test;
        friend class VisualizerImplResetTest_StartupRecoveryScansRootAndProjectLocationScratch_Test;
        friend class VisualizerImplResetTest_UntitledAutosaveDiskFullModalNamesFolder_Test;
        friend class VisualizerImplResetTest_AutosaveDiskFullModalShowsOncePerFailureStreak_Test;
        friend class VisualizerImplResetTest_ScratchLocationProbeRunsOffCallingThread_Test;
        friend class VisualizerImplResetTest_ProjectCreateWhileTrainingPromptsWithCreatePath_Test;
        friend class VisualizerImplResetTest_ProjectCreateStopTrainingDefersWithoutBinding_Test;
        friend class VisualizerImplResetTest_DeferredCreateLateCollisionDropsQueuedLoads_Test;
        friend class VisualizerImplResetTest_RecoveredScratchSaveStillRefusesAndStaysOutOfMru_Test;
        friend class VisualizerImplResetTest_EditModeWithoutHydratedSessionRetainsCheckpointHistory_Test;
        friend class VisualizerImplResetTest_RestoreThenTrainWritesNewCheckpoint_Test;
        friend class VisualizerImplResetTest_HeadlessOpenPrintsHydrationStagesWhenBenchPathSet_Test;
        friend class VisualizerImplResetTest_ResetTrainingPreservesExplicitInitPath_Test;
        friend class VisualizerImplResetTest_FreshTrainingStartSaveAsDropsCheckpointHistory_Test;
        friend class VisualizerImplResetTest_FailedFreshTrainingStartSaveAsPreservesSourceHistory_Test;
        friend class VisualizerImplResetTest_ResetTrainingStopsTrainerDuringStarting_Test;
        friend class VisualizerImplResetTest_DirtyProjectSwitchRequiresExplicitDiscardAuthorization_Test;
        friend class VisualizerImplResetTest_NewProjectDirtyGateRunsBelowEveryCommandEntry_Test;
        friend class VisualizerImplResetTest_NewProjectWhileTrainingPromptsInsteadOfErroring_Test;
        friend class VisualizerImplResetTest_NewProjectStopTrainingThenSwitchWritesNoProject_Test;
        friend class VisualizerImplResetTest_OpenProjectWhileTrainingPromptsInsteadOfErroring_Test;
        friend class VisualizerImplResetTest_OpenProjectStopTrainingThenSwitchWritesNoProject_Test;
        friend class VisualizerImplResetTest_NewProjectWhileCompletionPendingStillErrors_Test;
        friend class VisualizerImplResetTest_ProjectOpenApiWhileTrainingStillErrors_Test;
        friend class VisualizerImplResetTest_FileExitWithDefaultSettingsNeedsPrompt_Test;
        friend class VisualizerImplResetTest_FileExitRoutesThroughCloseSaveWhenAutoSaveOnCloseEnabled_Test;
        friend class VisualizerImplResetTest_CloseSavePendingActionSkipsPreviewRegen_Test;
        friend class VisualizerImplResetTest_SaveAsAndExitContinuesAfterProjectWriteCompletes_Test;
        friend class VisualizerImplResetTest_SaveAsAndExitClearsSelectionDirtyBaseline_Test;
        friend class VisualizerImplResetTest_SaveAsAndExitClearsParameterDirtyBaseline_Test;
        friend class VisualizerImplResetTest_DialogSaveAsReplacesExistingFirstSave_Test;
        friend class VisualizerImplResetTest_McpExplicitSaveAsReplacesExistingFirstSave_Test;
        friend class VisualizerImplResetTest_McpImplicitSaveAsReportsTypedFailure_Test;
        friend class VisualizerImplResetTest_CancelExitAndNextWindowAttemptRecoverFromFailedCloseSave_Test;
        friend class VisualizerImplResetTest_RecoveryDeclineKeepsSidecarSuppressesRepeatAndExplicitSaveDeletesIt_Test;
        friend class VisualizerImplResetTest_NewProjectClearsRecoveryPromptPendingSoNextOpenProceeds_Test;
        friend class VisualizerImplResetTest_RecoveredPublishUsesRecoveredCommitKind_Test;
        friend class VisualizerImplResetTest_AutosaveStartsAfterFirstSaveAsWithoutReopen_Test;
        friend class VisualizerImplResetTest_CleanProjectWorksAfterFirstSaveWithoutReopen_Test;
        friend class VisualizerImplResetTest_AsyncCaptureKeepsNewerSceneDirty_Test;
        friend class PayloadRecaptureTest;
        friend class VisualizerImplResetTest_AutosaveSkipsWhileManualProjectWriteJobIsRunning_Test;
        friend class VisualizerImplResetTest_RecoveredProjectSwitchDeletesTempOnlyAfterReplacement_Test;
        friend class VisualizerImplResetTest_FailedNewProjectKeepsRecoveredSessionTemp_Test;
        friend class VisualizerImplResetTest_RecoveredCloseDeletesTempAfterDocumentTeardown_Test;
        friend class VisualizerImplResetTest_ProjectWriteSettlementCompletesBeforeNextDocumentWrite_Test;
        friend class VisualizerImplResetTest_TrainingSnapshotCleanupTerminalizesProjectWrite_Test;
        friend class VisualizerImplResetTest_TrainingSnapshotPrepareFailureTerminalizesProjectWrite_Test;
        friend class VisualizerImplResetTest_TrainingSnapshotSupersedeTerminalizesOldAndCompletesNew_Test;
        friend class VisualizerImplResetTest_TrainingSnapshotCancelTerminalizesBeforeSettlement_Test;
        friend class VisualizerImplResetTest_FailedAutosaveSettlementAppliesBackoffBeforeRetry_Test;
        friend class VisualizerImplResetTest_PendingCloseSuppressesBackgroundAutosave_Test;
        friend class VisualizerImplResetTest_StoppingTrainerBlocksAutosave_Test;
        friend class VisualizerImplResetTest_IdleMaintenanceKeepsEverySave_Test;
        friend class VisualizerImplResetTest_SessionSoftDirtyDoesNotPromptButArmsAutosave_Test;
        friend class VisualizerImplResetTest_SceneEditStillPromptsAndArmsAutosave_Test;
        friend class VisualizerImplResetTest_ParametersUnchangedRoundTripStaysClean_Test;
        friend class VisualizerImplResetTest_ParametersValueChangeIsHardDirty_Test;
        friend class VisualizerImplResetTest_BaselineIdleCheckpointTrainerClosesWithoutTrainingPrompt_Test;
        friend class VisualizerImplResetTest_ProgressedPausedTrainerStillBlocksCleanClose_Test;
        friend class VisualizerImplResetTest_CloseSaveRoutesTrainingSnapshotToLiveDocument_Test;
        friend class VisualizerImplResetTest_TrainerOwnedSaveTargetsLiveDocumentPath_Test;
        friend class VisualizerImplResetTest_StartTrainingUntitledCreatesRealProjectInProjectLocation_Test;
        friend class VisualizerImplResetTest_PrepareTrainingStartProjectSucceedsAfterInitPlyLoad_Test;
        friend class VisualizerImplResetTest_InvalidStartReturnsReasonBeforeCreatingProject_Test;
        friend class VisualizerImplResetTest_StartTrainingWithCliOutputPathBindsProjectThere_Test;
        friend class VisualizerImplResetTest_UntitledTrainingSnapshotAdoptionRegistersProjectInMru_Test;
        friend class VisualizerImplResetTest_SaveAsAfterAutoCreatedTrainingKeepsOriginalAndCheckpoint_Test;
        friend class VisualizerImplResetTest_UntitledStartConflictNeverReportsExistingOutputProject_Test;
        friend class VisualizerImplResetTest_CompletedAutoCreatedTrainingSavesRealMasterOnClose_Test;
        friend class VisualizerImplResetTest_SaveSucceedsOnAutoCreatedTrainingProject_Test;
        friend class VisualizerImplResetTest_LightAutosaveWritesSidecarNextToAutoCreatedProject_Test;
        friend class VisualizerImplResetTest_ProjectLocationPreferenceGovernsTrainingAutoCreate_Test;
        friend class VisualizerImplResetTest_StartupPrunesOlderUnlockedScratchFilesAfterOffer_Test;
        friend class VisualizerImplResetTest_StartupScansLegacyRecoveryDirectory_Test;
        friend class VisualizerImplResetTest_PausedUngrantedStartTrainingGrantsAndBinds_Test;
        friend class VisualizerImplResetTest_PausedGrantedStartTrainingDoesNotRecreateProject_Test;
        friend class VisualizerImplResetTest_StartConflictSeesDiskCheckpointAfterTrainerReplacement_Test;
        friend class VisualizerImplResetTest_SaveAsRoutesThroughFinishedTrainer_Test;
        friend class VisualizerImplResetTest_SaveWhilePausedTrainingRoutesThroughLiveTrainer_Test;
        friend class VisualizerImplResetTest_SaveWhilePausedNoWorkerTrainerCompletes_Test;
        friend class VisualizerImplResetTest_SaveWhileStoppingStillBlocksUntilSnapshotPublished_Test;
        friend class VisualizerImplResetTest_SaveWhileTrainerWriterInFlightQueuesUntilCompletion_Test;
        friend class VisualizerImplResetTest_SaveAsWhilePausedTrainingRoutesThroughLiveTrainer_Test;
        friend class VisualizerImplResetTest_SaveAsRoutesThroughFailedTerminalSnapshotAftermath_Test;
        friend class VisualizerImplResetTest_InfoSurvivesFailedTerminalSnapshotAftermath_Test;
        friend class VisualizerImplResetTest_AdoptCompletedTrainingSnapshotSkipsOpenWhenCountersEqual_Test;
        friend class VisualizerImplResetTest_AdoptedStepBoundaryPublishRebasesAutosaveBase_Test;
        friend class VisualizerImplResetTest_LightAutosaveRebasesWhenSnapshotCountersMissNewMaster_Test;
        friend class VisualizerImplResetTest_ExplicitSaveAfterUnadoptedTrainerAppendUsesCurrentHead_Test;
        friend class VisualizerImplResetTest_ExplicitSaveAfterTrainerRewriteUsesCurrentHead_Test;
        friend class VisualizerImplResetTest_UntitledTrainerRewriteAdoptThenSaveAsUsesCurrentHead_Test;
        friend class VisualizerImplResetTest_TrainingAutosaveIsLightOnlyAndRecoversSpecifiedCkpt_Test;
        friend class VisualizerImplResetTest_TrainingAutosaveWithoutSpecifiedCkptStillWritesLightChapters_Test;
        friend class VisualizerImplResetTest_CancelExitDuringCloseSaveDoesNotClose_Test;
        friend class VisualizerImplResetTest_ProjectGetInfoSucceedsDuringCloseSave_Test;
        friend class VisualizerImplResetTest_ProjectGetInfoSucceedsWithUnboundPausedTrainer_Test;
        friend class VisualizerImplResetTest_FailedSaveAsAndExitResetsCloseLatches_Test;
        friend class VisualizerImplResetTest_ForceExitWhileSavingDoesNotWaitForSettlement_Test;
        friend class VisualizerImplResetTest_ForceExitWhileStoppingArmsWatcher_Test;
        friend class VisualizerImplResetTest_OpenAndNewProjectClearSuppressAdoption_Test;
        friend class VisualizerImplResetTest_ExitConfirmationPendingOwnedByGuiManager_Test;
        friend class VisualizerImplResetTest_StopSaveAndExitBindsUntitledDestinationBeforeStop_Test;
        friend class VisualizerImplResetTest_InfoDoesNotMutateDocumentUntilExplicitSync_Test;
        friend class VisualizerImplResetTest_BoundCheckpointIterationCacheSkipsHeaderWhenWarm_Test;
        friend class VisualizerImplResetTest_SelectedGaussiansAndSelectionToolSurviveSaveAndReopen_Test;
        friend class VisualizerImplResetTest_DatasetProjectWithoutCheckpointReloadsTrainer_Test;
        friend class VisualizerImplResetTest_DatasetProjectWithoutCheckpointOpensReady_Test;
        friend class VisualizerImplResetTest_HydratedDatasetReopenMarksDeletedImageMissing_Test;
        friend class VisualizerImplResetTest_HydratedDatasetReopenIncludesRestoredImage_Test;
        friend class VisualizerImplResetTest_HydratedDatasetReopenAllImagesMissingDoesNotCrash_Test;
        friend class VisualizerImplResetTest_MissingDatasetProjectArmsRelocationInsteadOfImport_Test;
        friend class VisualizerImplResetTest_RelocateProjectDatasetRestoresTrainerFromNewRoot_Test;
        friend class VisualizerImplResetTest_RelocateTemporalDatasetPreservesManifestNameAndStaticPreferences_Test;
        friend class VisualizerImplResetTest_RelocateRejectsFolderWithoutDatasetElements_Test;
        friend class VisualizerImplResetTest_OpeningAnotherProjectClearsPendingRelocation_Test;
        friend class VisualizerImplResetTest_MissingCheckpointDatasetProjectArmsRelocationInsteadOfInstall_Test;
        friend class VisualizerImplResetTest_RelocateCheckpointProjectDatasetRestoresTrainerFromNewRoot_Test;
        friend class VisualizerImplResetTest_DatasetProjectWithoutReferenceIsNotRecoveredFromContainingDirectory_Test;
        friend class VisualizerImplResetTest_NonDatasetProjectInsideDatasetRootIsNotReimported_Test;
        friend class VisualizerImplResetTest_OpeningAnotherProjectAfterHydratedCameraRestoreReplacesTrainer_Test;
        friend class VisualizerImplResetTest_NonDatasetSaveDoesNotBindStaleDatasetPath_Test;
        friend class VisualizerImplResetTest_TrainingCheckpointReopenRestoresPausedResumableState_Test;
        friend class VisualizerImplResetTest_MissingBackgroundImageRestoreDisablesResume_Test;
        friend class VisualizerImplResetTest_AvailableBackgroundImageRestoreKeepsResume_Test;
        friend class StoredSessionRestoreTest_CompletionPublishesOnViewerThread_Test;
        friend class VisualizerImplResetTest_ErrorFinishedCheckpointProjectReopensPausedAndResumable_Test;
        friend class VisualizerImplResetTest_CompletedCheckpointProjectStillReopensFinished_Test;
        friend class VisualizerImplResetTest_StoredTrainingBackendComesFromCheckpointBeforeTrainerRestore_Test;
        friend class VisualizerImplResetTest_EditModeSaveRetainsUnboundCheckpointHistory_Test;
        friend class VisualizerImplResetTest_ReopenedTwoSplatProjectBuildsExternalCombinedModel_Test;
        friend class VisualizerImplResetTest_ForceExitDiscardDeletesAutosaveSidecarOnTeardown_Test;
        friend class VisualizerImplResetTest_EmergencyForceExitKeepsAutosaveSidecarOnTeardown_Test;
        friend class VisualizerImplResetTest_CleanCloseDeletesAutosaveSidecarOnTeardown_Test;
        friend class VisualizerImplResetTest_DiscardSwitchDeletesOldProjectAutosaveSidecar_Test;
        friend class VisualizerImplResetTest_DiscardSamePathReopenSkipsRecoveryPromptAndDeletesSidecar_Test;
        friend class VisualizerImplResetTest_DirtyRequireCleanSwitchKeepsAutosaveSidecar_Test;
        friend class VisualizerImplResetTest_NewProjectDiscardDeletesAutosaveSidecar_Test;
        friend class VisualizerImplResetTest_StartupOffersRecoveryAfterUncleanShutdown_Test;
        friend class VisualizerImplResetTest_StartupWithCleanLastSessionLeavesBlankSession_Test;
        friend class VisualizerImplResetTest_UntitledDirtySessionAutosavesToScratch_Test;
        friend class VisualizerImplResetTest_AutosaveSkipsUnchangedSelectionCapture_Test;
        friend class VisualizerImplResetTest_BlankUntitledSessionUpdateMaintenanceWritesNoScratch_Test;
        friend class VisualizerImplResetTest_DirtyUntitledSessionUpdateMaintenanceWritesScratch_Test;
        friend class VisualizerImplResetTest_DirtyUntitledSessionUpdateMaintenanceWaitsForAutosaveQuietPeriod_Test;
        friend class VisualizerImplResetTest_SaveAsMigratesScratchAutosaveToSidecar_Test;
        friend class VisualizerImplResetTest_SaveAsSettlesCompletedSidecarAutosave_Test;
        friend class VisualizerImplResetTest_RecoveryDismissalPersistsAndNewerCandidateIsOffered_Test;
        friend class VisualizerImplResetTest_RecoverThenCleanQuitDoesNotReoffer_Test;
        friend class VisualizerImplResetTest_RecoverThenDiscardExitRemovesMasterSidecar_Test;
        friend class VisualizerImplResetTest_RecoverThenCrashStillOffersRecovery_Test;
        friend class VisualizerImplResetTest_RecoverThenAutosaveEditsForNextRecovery_Test;
        friend class VisualizerImplResetTest_StartupOffersScratchRecoveryAsUntitled_Test;
        friend class VisualizerImplResetTest_StartupSweepsEmptyScratchAndDoesNotOffer_Test;
        friend class VisualizerImplResetTest_RecoverTempWithSidecarThenDiscardExitLeavesNoTempFiles_Test;
        friend class VisualizerImplResetTest_RecoverLegacyScratchThenSaveAsRemovesLegacyFile_Test;
        friend class VisualizerImplResetTest_StartTrainingWaitsOutInFlightScratchAutosave_Test;
        friend class VisualizerImplResetTest_SaveAsAfterUntitledTrainingRoutesThroughFinishedTrainer_Test;
        friend class VisualizerImplResetTest_StandaloneCheckpointFirstBindingRetriesAfterWriterLockFailure_Test;
        friend class VisualizerImplResetTest_LoadFileStopTrainingDefersDatasetLoad_Test;
        friend class VisualizerImplResetTest_LoadFileStopTrainingDefersSplatLoadUntilTrainerStops_Test;
        friend class VisualizerImplResetTest_LoadFileStopTrainingDefersWholeBatchInOrder_Test;
        friend class VisualizerImplResetTest_LoadDatasetApiDoesNotDeferOrPrompt_Test;
        friend class VisualizerImplResetTest_DatasetApiReplacementKeepsPreviousProjectFile_Test;
        friend class VisualizerImplResetTest_DatasetApiLoadIntoBlankProjectKeepsBinding_Test;
        friend class VisualizerImplResetTest_ForceExitDiscardOnAutoCreatedProjectLeavesProjectAndNoAutosave_Test;
        friend class VisualizerImplResetTest_DatasetLoadIntoTitledProjectStartsUntitledSessionAndKeepsProjectFile_Test;
        friend class VisualizerImplResetTest_DatasetLoadPreservesImportParameters_Test;
        friend class VisualizerImplResetTest_DatasetLoadIntoTrainedAutoCreatedProjectStartsUntitledSessionAndKeepsProjectFile_Test;
        friend class DatasetEmbedIntegrationTest_DatasetEmbedJobLifecycleAndResume_Test;
        friend class DatasetEmbedIntegrationTest_DatasetEmbedCancelLeavesConsistentManifest_Test;
        friend class DatasetEmbedIntegrationTest_DatasetEmbedExtractionReopenIsIdempotent_Test;
        friend class DatasetEmbedIntegrationTest_CreateLoadDeferredDatasetEmbedCompletes_Test;
        friend class DatasetEmbedIntegrationTest_ProjectInfoReportsLiveDatasetBeforeFirstSave_Test;
        friend class VisualizerImplResetTest_SplatDropOntoTitledDatasetProjectStartsUntitledSessionAndKeepsProjectFile_Test;
        friend class VisualizerImplResetTest_DroppedProjectReplacesCurrentDuringHydration_Test;
        friend class VisualizerImplResetTest_DroppedProjectReplacesCurrentAfterHydration_Test;
        friend class VisualizerImplResetTest_SplatAddOntoSplatSceneKeepsTitledProject_Test;
        friend class VisualizerImplResetTest_PreTrainingProjectSaveRestoresCameraEnabledAndHidden_Test;
        friend class VisualizerImplResetTest_PostTrainingProjectSaveRestoresCameraEnabledAndHidden_Test;
        friend class VisualizerImplResetTest_CaptureOmitsPlySequenceClipAndCollapsedUuid_Test;
        friend class VisualizerImplResetTest_SequencerCaptureDropsRemovedTailAndPreservesExtensions_Test;
        friend class VisualizerImplResetTest_NavigationVerticalRoundTripPreservesPosesAndGridChoices_Test;
        friend class VisualizerImplResetTest_AssetManagerProjectRestorePreservesLeftDockWidth_Test;
        friend class VisualizerImplResetTest_SaveAsAssignsNewProjectIdentity_Test;
        friend class VisualizerImplResetTest_SaveAfterSourceRemovalKeepsLiveSceneEdits_Test;

        // Allow ToolContext to access GUI manager for logging
        friend class ToolContext;

    private:
        lfs::Result<void> projectSaveAsFromDialog(
            const std::filesystem::path& path,
            bool regenerate_preview,
            bool fresh_training_start = false);
        void abandonSaveAndExitAttempt();
        void armStopSaveAndExit(
            std::optional<std::filesystem::path>
                untitled_destination = std::nullopt);
        void completeSaveAsAndExit(
            const std::filesystem::path& path);
        void armForceExitCompletionWatcher();
        void stopForceExitCompletionWatcher();

        // Main loop callbacks
        bool initialize();
        void update();
        [[nodiscard]] bool trainingPreviewDeferred() const;
        [[nodiscard]] bool startupLoadPending() const;
        void startStartupGpuPreparation();
        void syncStartupGpuProgress();
        void advanceStartupLoad();
        void finishStartupLoad();
        void openStartupProjectIfNeeded();
        void clearPendingStartupScenePaths();
        void render();
        void shutdown();
        bool allowclose();
        void wakeMainLoop() const;

        // VR viewing: enter/exit requests apply at the start of the next update.
        void updateVrSession();
        void enterVr();
        void exitVr();
        // Submits one headset frame; false when the desktop frame should be skipped.
        bool renderVrFrame();
        void publishVrState();

        // Frame exception boundary. Contains an OOM or other error escaping a
        // frame so the loop never aborts: OOM triggers one render-safe pressure
        // episode, other errors escalate under a rate limit.
        void handleFrameException(std::exception_ptr eptr) noexcept;
        void onFrameCompleted() noexcept;
        // Executes the FrameStateMachine's publish effects on the UI thread
        // (pressure toast, OOM-paused modal, renderer-dead modal + OS dialog).
        void applyFrameStateEffects(const FrameStateMachine::Effects& effects) noexcept;
        // Internal-terminal modal carrying the caught fault's code and developer
        // detail; renderer-dead modal (+ AMB-P3-1 OS dialog) for a lost/stalled
        // renderer that can no longer present its own obituary.
        void publishRendererInternalModal(lfs::ErrorCode code, std::string detail) noexcept;
        void publishRendererInternalModal(const lfs::Error& error) noexcept;
        std::vector<lfs::ErrorAction> rendererInternalActions();
        void publishRendererDeadModal(RendererTerminalState cause) noexcept;
        void logRateLimitedFrameError(const std::exception& e) noexcept;

        // Event system
        void setupEventHandlers();
        void setupComponentConnections();
        void handleTrainingCompleted(const lfs::core::events::state::TrainingCompleted& event);
        void handleLoadConfigFile(const std::filesystem::path& path);
        void handleNewProject(
            ProjectSwitchDisposition disposition,
            bool stop_training = false);
        void performNewProject(
            ProjectSwitchDisposition disposition);
        [[nodiscard]] lfs::Result<void>
        handleCreateProject(
            const std::filesystem::path& path,
            ProjectSwitchDisposition disposition,
            bool stop_training = false,
            bool allow_existing_destination_replacement = false);
        [[nodiscard]] lfs::Result<void>
        performCreateProject(
            const std::filesystem::path& path,
            ProjectSwitchDisposition disposition,
            bool allow_existing_destination_replacement = false);
        void handleOpenProject(
            const std::filesystem::path& path,
            ProjectSwitchDisposition disposition,
            bool stop_training = false,
            bool keep_asset_manager_open = false);
        void performOpenProject(
            const std::filesystem::path& path,
            ProjectSwitchDisposition disposition,
            bool keep_asset_manager_open = false);
        [[nodiscard]] bool
        shouldDeferProjectSwitchForTraining() const;
        void requestStopThenPendingAction();
        void schedulePendingTrainingAction();
        void performPendingTrainingAction();
        void requestApplicationClose();
        void performReset();
        // A new scene starts without a depth filter in every 3D view.
        void resetDepthFilters();
        void resetProjectState(bool reset_panel_registry = true);
        void tryApplyProjectSessionRestore();

        // Tool initialization
        void initializeTools();

        // Subsystem wiring
        void setupPythonBridge();
        void setupViewContextBridge();
        void beginShutdown(std::string_view reason = "Viewer is shutting down");
        void processRenderWorkQueue();
        [[nodiscard]] bool hasPendingWork() const;
        [[nodiscard]] bool hasPendingRenderWork() const;
        [[nodiscard]] bool inputFrameRequestsRender() const;

        struct FrameDemand {
            bool viewport_export_locked = false;
            bool scene_dirty = false;
            bool continuous_input = false;
            bool python_animation = false;
            bool python_overlay = false;
            bool python_redraw = false;
            bool gui_animation = false;
            bool input_event = false;
            bool render_work = false;
            bool store_dirty = false;
            bool swapchain_resize_pending = false;
            bool swapchain_resize_ready = false;
            bool window_resize_paint_pending = false;
            bool viewport_resize_deferring = false;
            bool viewport_resize_settle_ready = false;

            [[nodiscard]] bool shouldRenderFrame() const {
                return viewport_export_locked || scene_dirty || continuous_input ||
                       python_animation || python_redraw ||
                       gui_animation || input_event || render_work ||
                       store_dirty || swapchain_resize_ready || window_resize_paint_pending ||
                       viewport_resize_settle_ready;
            }

            [[nodiscard]] bool onlySceneDirty() const {
                return scene_dirty && !viewport_export_locked && !continuous_input &&
                       !python_animation && !python_redraw &&
                       !gui_animation && !input_event && !render_work &&
                       !store_dirty && !swapchain_resize_ready && !window_resize_paint_pending &&
                       !viewport_resize_settle_ready;
            }

            [[nodiscard]] bool needsContinuousLoop() const {
                const bool resize_deferral_throttles_animation =
                    viewport_resize_deferring ||
                    (swapchain_resize_pending && !swapchain_resize_ready);
                return scene_dirty || continuous_input || python_animation ||
                       python_redraw ||
                       (gui_animation && !resize_deferral_throttles_animation) ||
                       render_work || viewport_export_locked || store_dirty ||
                       swapchain_resize_ready || window_resize_paint_pending ||
                       viewport_resize_settle_ready;
            }
        };

        [[nodiscard]] FrameDemand collectFrameDemand(bool viewport_export_locked,
                                                     bool drained_store_dirty);
        [[nodiscard]] bool isMotionOnlyWake() const;
        [[nodiscard]] double displayFrameInterval() const;
        void waitForNextEvent(bool is_training, bool continuous_animation = false);

        class CallbackCleanup {
            std::vector<std::function<void()>> cleanups_;

        public:
            void add(std::function<void()> fn) { cleanups_.push_back(std::move(fn)); }
            void clear() {
                for (auto it = cleanups_.rbegin(); it != cleanups_.rend(); ++it)
                    (*it)();
                cleanups_.clear();
            }
            ~CallbackCleanup() { clear(); }
            CallbackCleanup() = default;
            CallbackCleanup(const CallbackCleanup&) = delete;
            CallbackCleanup& operator=(const CallbackCleanup&) = delete;
        };

        // Options
        enum class StartupPhase { WaitingForFirstPresent,
                                  PreparingGpu,
                                  LoadingScene,
                                  RestoringCheckpoint,
                                  Ready,
                                  Failed,
                                  Cancelled };
        ViewerOptions options_;
        StartupPhase startup_phase_;
        std::optional<std::filesystem::path> pending_startup_camera_import_;
        std::optional<std::filesystem::path> pending_startup_checkpoint_;
        std::chrono::steady_clock::time_point startup_first_present_deadline_{};

        // Core components
        screen::ScreenService screen_service_;
        std::unique_ptr<WindowManager> window_manager_;
        // After the window, so the VR session ends before its Vulkan device.
        std::unique_ptr<vr::OpenXrService> vr_;
        bool vr_active_ = false;
        std::optional<bool> vr_request_;
        std::uint64_t vr_scene_generation_ = 0;
        std::optional<RenderSettings> vr_saved_settings_;
        std::unique_ptr<InputController> input_controller_;
        std::unique_ptr<RenderingManager> rendering_manager_;
        std::unique_ptr<OffscreenViewportRenderer> offscreen_renderer_;
        void requireUnchangedView(const ApertureExport& aperture) const;
        DemandToken gui_animation_demand_;
        DemandToken python_animation_demand_;
        DemandToken atmosphere_animation_demand_;
        std::optional<FrameClock::time_point> last_atmosphere_present_;
        std::unique_ptr<SceneManager> scene_manager_;
        // Reads the scene; declared after it so it is destroyed first.
        std::unique_ptr<shaders::ShaderService> shader_service_;
        std::shared_ptr<TrainerManager> trainer_manager_;
        std::unique_ptr<DataLoadingService> data_loader_;
        std::unique_ptr<ParameterManager> parameter_manager_;
        std::unique_ptr<MainLoop> main_loop_;

        // Frame exception boundary state (viewer thread only).
        friend class VisualizerImplResetTest_RendererDeadCancelsGpuWorkWithoutDrawing_Test;
        FrameStateMachine frame_state_;
        bool renderer_dead_dialog_shown_ = false;
        uint64_t suppressed_frame_errors_ = 0;
        std::chrono::steady_clock::time_point last_frame_error_log_{};

        // Tools
        std::shared_ptr<tools::AlignTool> align_tool_;
        std::shared_ptr<tools::ScaleDistanceTool> scale_distance_tool_;
        std::shared_ptr<tools::SelectionTool> selection_tool_;
        std::unique_ptr<ToolContext> tool_context_;

        // Centralized editor state
        EditorContext editor_context_;

        mutable std::mutex work_queue_mutex_;
        std::shared_ptr<PointCloudUpdateManager> point_cloud_updates_;
        std::vector<WorkItem> work_queue_;
        std::vector<WorkItem> render_work_queue_;
        SceneCaptureJobQueue scene_capture_jobs_;
        std::thread::id viewer_thread_id_;
        bool accepting_work_ = true;
        bool shutdown_started_ = false;
        bool processing_render_work_ = false;

        std::mutex shutdown_callback_mutex_;
        std::function<void()> shutdown_requested_callback_;

        CallbackCleanup callback_cleanup_;

        // State tracking
        bool fully_initialized_ = false;
        bool window_initialized_ = false;
        mutable std::chrono::steady_clock::time_point display_refresh_queried_at_{};
        mutable double gui_animation_frame_interval_ = 1.0 / 60.0;
        CameraAnimationCadence camera_animation_cadence_;
        std::optional<std::chrono::steady_clock::time_point> last_presented_frame_start_;
        bool gui_initialized_ = false;
        bool tools_initialized_ = false;
        bool view_context_bridge_initialized_ = false;
        bool pending_auto_train_ = false;
        enum class PendingTrainingAction : std::uint8_t {
            None,
            Reset,
            NewProject,
            CreateProject,
            OpenProject,
            LoadDataset,
            CloseSave,
            CloseDiscard,
        };
        PendingTrainingAction pending_training_action_ = PendingTrainingAction::None;
        bool pending_training_action_posted_ = false;
        ProjectSwitchDisposition
            pending_new_project_disposition_ =
                ProjectSwitchDisposition::RequireClean;
        std::filesystem::path pending_open_path_;
        std::filesystem::path pending_create_project_path_;
        bool pending_create_allow_existing_destination_replacement_ =
            false;
        bool last_project_create_succeeded_ = false;
        ProjectSwitchDisposition
            pending_open_disposition_ =
                ProjectSwitchDisposition::RequireClean;
        bool pending_open_keep_asset_manager_open_ = false;
        bool keep_asset_manager_open_after_restore_ = false;
        std::atomic_bool applying_project_session_restore_ = false;
        std::vector<lfs::core::events::cmd::LoadFile>
            pending_load_files_;
        int pending_training_completion_refresh_frames_ = 0;
        bool gui_frame_rendered_ = false;
        bool motion_only_wake_skipped_ = false;
        bool training_preview_deferred_ = false;
        std::string last_wake_reason_ = "startup";
        std::string last_wake_timeout_source_ = "none";
        FrameDemand last_frame_demand_{};
        bool has_last_frame_demand_ = false;
        std::optional<std::chrono::steady_clock::time_point> pipeline_cache_flush_due_;
        std::future<void> vksplat_spirv_preload_future_;
        bool startup_plugin_preload_started_ = false;
        bool startup_project_open_attempted_ = false;
        bool close_save_notice_posted_ = false;
        std::atomic<bool> project_save_started_{false};
        TrainingProgressPublisher training_progress_publisher_;
        bool pending_project_dataset_embed_ = false;
        std::optional<std::filesystem::path>
            pending_close_save_path_;
        std::jthread force_exit_completion_watcher_;
        std::atomic<bool> force_exit_wait_expired_{false};
        bool force_exit_watcher_armed_ = false;
        std::chrono::milliseconds
            force_exit_completion_timeout_{30000};
        bool gui_panels_ready_emitted_ = false;
        std::uint64_t startup_plugin_load_status_revision_ = 0;
        std::optional<GpuProgress> startup_gpu_progress_;
        std::string startup_error_;
        bool plugin_preload_timing_active_ = false;
        std::chrono::nanoseconds plugin_preload_max_update_stall_{};
        std::chrono::high_resolution_clock::time_point last_frame_time_ = std::chrono::high_resolution_clock::now();
        float live_scene_clip_time_ = 0.0f;
        std::unique_ptr<python::SequencerUIStateData> sequencer_ui_state_;
        std::unique_ptr<python::SequencerUIStateData> sequencer_ui_last_handed_out_;
        std::vector<std::filesystem::path> pending_view_paths_;
        std::filesystem::path pending_dataset_path_;
        std::filesystem::path pending_slam_capture_path_;
        std::filesystem::path pending_slam_calibration_path_;
        std::filesystem::path pending_slam_output_path_;
        bool pending_slam_auto_start_ = false;
        project::GuiSessionRestoreCoordinator
            gui_session_restore_;
        std::optional<project::PreparedGuiSessionRestore>
            pending_project_tools_restore_;
        std::optional<project::GuiSessionRestoreTicket>
            hydration_terminal_restore_ticket_;
        lfs::io::project::ProjectSessionChapters
            retained_project_session_;
        std::vector<
            project::CameraBookmarkProjectState>
            camera_bookmarks_;
        std::unique_ptr<project::ProjectLifecycle>
            project_lifecycle_;
    };

} // namespace lfs::vis
