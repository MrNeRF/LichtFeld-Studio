/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#pragma once

#include "core/error.hpp"
#include "core/export.hpp"
#include "core/move_only_function.hpp"
#include "core/uuid.hpp"
#include "io/project_document.hpp"
#include "io/project_recovery.hpp"
#include "visualizer/core/job_registry.hpp"
#include "visualizer/visualizer.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace lfs::training {
    class Trainer;
}

namespace lfs::vis {
    namespace op {
        struct CameraMaskAssetSnapshot;
    }
    class VisualizerImpl;
    class CollisionProjectOpenTest;
    class StoredSessionResetTest;
    class PayloadRecaptureTest;
    class StoredSessionRestoreTest_CompletionPublishesOnViewerThread_Test;
    class VisualizerImplResetTest_AsyncViewerTrainingStartCanBeCanceledBeforeInitialization_Test;
    class VisualizerImplResetTest_AsyncTrainingBindCancelDoesNotStart_Test;
    class VisualizerImplResetTest_AsyncTrainingBoundProjectPropagatesStartRejection_Test;

    class VisualizerImplResetTest_AsyncTrainingBindReturnsBeforeSlowWriteAndCoalescesStarts_Test;
    class VisualizerImplResetTest_AsyncTrainingBindFailureDoesNotStart_Test;
    class VisualizerImplResetTest_AsyncTrainingBindCloseDoesNotStart_Test;
    class VisualizerImplResetTest_AsyncTrainingBindWaitsForAutosave_Test;
    class VisualizerImplResetTest_AsyncTrainingBindTrainerReplacementCancels_Test;
    class VisualizerImplResetTest_AsyncPausedPreparationCancelPreservesSession_Test;
    class VisualizerImplResetTest_AsyncPreparationCancelDrainsDeferredLoad_Test;
    class VisualizerImplResetTest_AsyncPausedExplicitPreparationAdoptsItsSnapshot_Test;

    class VisualizerImplResetTest_ActiveProjectPreviewWritePreservesEditsAndQueuesSave_Test;
    class VisualizerImplResetTest_AsyncCaptureKeepsNewerSceneDirty_Test;
    class VisualizerImplResetTest_AutosaveStartsAfterFirstSaveAsWithoutReopen_Test;
    class VisualizerImplResetTest_SaveAsSettlesCompletedSidecarAutosave_Test;
    class VisualizerImplResetTest_AutosaveSkipsWhileManualProjectWriteJobIsRunning_Test;
    class VisualizerImplResetTest_RecoveryDeclineKeepsSidecarSuppressesRepeatAndExplicitSaveDeletesIt_Test;
    class VisualizerImplResetTest_NewProjectClearsRecoveryPromptPendingSoNextOpenProceeds_Test;
    class VisualizerImplResetTest_RecoveredProjectSwitchDeletesTempOnlyAfterReplacement_Test;
    class VisualizerImplResetTest_FailedNewProjectKeepsRecoveredSessionTemp_Test;
    class VisualizerImplResetTest_RecoveredCloseDeletesTempAfterDocumentTeardown_Test;
    class VisualizerImplResetTest_ProjectWriteSettlementCompletesBeforeNextDocumentWrite_Test;
    struct SaveRecoveryTestAccess;
    class VisualizerImplResetTest_TrainingSnapshotCleanupTerminalizesProjectWrite_Test;
    class VisualizerImplResetTest_TrainingSnapshotPrepareFailureTerminalizesProjectWrite_Test;
    class VisualizerImplResetTest_TrainingSnapshotSupersedeTerminalizesOldAndCompletesNew_Test;
    class VisualizerImplResetTest_TrainingSnapshotCancelTerminalizesBeforeSettlement_Test;
    class VisualizerImplResetTest_FailedAutosaveSettlementAppliesBackoffBeforeRetry_Test;
    class VisualizerImplResetTest_PendingCloseSuppressesBackgroundAutosave_Test;
    class VisualizerImplResetTest_StoppingTrainerBlocksAutosave_Test;
    class VisualizerImplResetTest_IdleMaintenanceKeepsEverySave_Test;
    class VisualizerImplResetTest_NavigationVerticalRoundTripPreservesPosesAndGridChoices_Test;
    class VisualizerImplResetTest_SessionSoftDirtyDoesNotPromptButArmsAutosave_Test;
    class VisualizerImplResetTest_SceneEditStillPromptsAndArmsAutosave_Test;
    class VisualizerImplResetTest_ParametersUnchangedRoundTripStaysClean_Test;
    class VisualizerImplResetTest_ParametersValueChangeIsHardDirty_Test;
    class VisualizerImplResetTest_BaselineIdleCheckpointTrainerClosesWithoutTrainingPrompt_Test;
    class VisualizerImplResetTest_ProgressedPausedTrainerStillBlocksCleanClose_Test;
    class VisualizerImplResetTest_CloseSaveRoutesTrainingSnapshotToLiveDocument_Test;
    class VisualizerImplResetTest_TrainerOwnedSaveTargetsLiveDocumentPath_Test;
    class VisualizerImplResetTest_StartTrainingUntitledCreatesRealProjectInProjectLocation_Test;
    class VisualizerImplResetTest_StartTrainingWithCliOutputPathBindsProjectThere_Test;
    class VisualizerImplResetTest_UntitledTrainingSnapshotAdoptionRegistersProjectInMru_Test;
    class VisualizerImplResetTest_SaveAsAfterAutoCreatedTrainingKeepsOriginalAndCheckpoint_Test;
    class VisualizerImplResetTest_FreshTrainingStartSaveAsDropsCheckpointHistory_Test;
    class VisualizerImplResetTest_FailedFreshTrainingStartSaveAsPreservesSourceHistory_Test;
    class VisualizerImplResetTest_UntitledStartConflictNeverReportsExistingOutputProject_Test;
    class VisualizerImplResetTest_CompletedAutoCreatedTrainingSavesRealMasterOnClose_Test;
    class VisualizerImplResetTest_SaveSucceedsOnAutoCreatedTrainingProject_Test;
    class VisualizerImplResetTest_LightAutosaveWritesSidecarNextToAutoCreatedProject_Test;
    class VisualizerImplResetTest_ProjectLocationPreferenceGovernsTrainingAutoCreate_Test;
    class VisualizerImplResetTest_StartupPrunesOlderUnlockedScratchFilesAfterOffer_Test;
    class VisualizerImplResetTest_StartupScansLegacyRecoveryDirectory_Test;
    class VisualizerImplResetTest_StartConflictSeesDiskCheckpointAfterTrainerReplacement_Test;
    class VisualizerImplResetTest_SaveAsRoutesThroughFinishedTrainer_Test;
    class VisualizerImplResetTest_SaveWhilePausedTrainingRoutesThroughLiveTrainer_Test;
    class VisualizerImplResetTest_SaveWhilePausedNoWorkerTrainerCompletes_Test;
    class VisualizerImplResetTest_SaveWhileStoppingStillBlocksUntilSnapshotPublished_Test;
    class VisualizerImplResetTest_SaveWhileTrainerWriterInFlightQueuesUntilCompletion_Test;
    class VisualizerImplResetTest_SaveAsWhilePausedTrainingRoutesThroughLiveTrainer_Test;
    class VisualizerImplResetTest_SaveAsRoutesThroughFailedTerminalSnapshotAftermath_Test;
    class VisualizerImplResetTest_InfoSurvivesFailedTerminalSnapshotAftermath_Test;
    class VisualizerImplResetTest_AdoptCompletedTrainingSnapshotSkipsOpenWhenCountersEqual_Test;
    class VisualizerImplResetTest_AdoptedStepBoundaryPublishRebasesAutosaveBase_Test;
    class VisualizerImplResetTest_LightAutosaveRebasesWhenSnapshotCountersMissNewMaster_Test;
    class VisualizerImplResetTest_ExplicitSaveAfterUnadoptedTrainerAppendUsesCurrentHead_Test;
    class VisualizerImplResetTest_ExplicitSaveAfterTrainerRewriteUsesCurrentHead_Test;
    class VisualizerImplResetTest_UntitledTrainerRewriteAdoptThenSaveAsUsesCurrentHead_Test;
    class VisualizerImplResetTest_TrainingAutosaveIsLightOnlyAndRecoversSpecifiedCkpt_Test;
    class VisualizerImplResetTest_TrainingAutosaveWithoutSpecifiedCkptStillWritesLightChapters_Test;
    class VisualizerImplResetTest_CancelExitDuringCloseSaveDoesNotClose_Test;
    class VisualizerImplResetTest_ProjectGetInfoSucceedsDuringCloseSave_Test;
    class VisualizerImplResetTest_ProjectGetInfoSucceedsWithUnboundPausedTrainer_Test;
    class VisualizerImplResetTest_FailedSaveAsAndExitResetsCloseLatches_Test;
    class VisualizerImplResetTest_ForceExitWhileSavingDoesNotWaitForSettlement_Test;
    class VisualizerImplResetTest_OpenAndNewProjectClearSuppressAdoption_Test;
    class VisualizerImplResetTest_InfoDoesNotMutateDocumentUntilExplicitSync_Test;
    class VisualizerImplResetTest_BoundCheckpointIterationCacheSkipsHeaderWhenWarm_Test;
    class VisualizerImplResetTest_ForceExitDiscardDeletesAutosaveSidecarOnTeardown_Test;
    class VisualizerImplResetTest_EmergencyForceExitKeepsAutosaveSidecarOnTeardown_Test;
    class VisualizerImplResetTest_CleanCloseDeletesAutosaveSidecarOnTeardown_Test;
    class VisualizerImplResetTest_DiscardSwitchDeletesOldProjectAutosaveSidecar_Test;
    class VisualizerImplResetTest_DiscardSamePathReopenSkipsRecoveryPromptAndDeletesSidecar_Test;
    class VisualizerImplResetTest_DirtyRequireCleanSwitchKeepsAutosaveSidecar_Test;
    class VisualizerImplResetTest_NewProjectDiscardDeletesAutosaveSidecar_Test;
    class VisualizerImplResetTest_StartupOffersRecoveryAfterUncleanShutdown_Test;
    class VisualizerImplResetTest_StartupWithCleanLastSessionLeavesBlankSession_Test;
    class VisualizerImplResetTest_UntitledDirtySessionAutosavesToScratch_Test;
    class VisualizerImplResetTest_AutosaveSkipsUnchangedSelectionCapture_Test;
    class VisualizerImplResetTest_BlankUntitledSessionUpdateMaintenanceWritesNoScratch_Test;
    class VisualizerImplResetTest_DirtyUntitledSessionUpdateMaintenanceWritesScratch_Test;
    class VisualizerImplResetTest_DirtyUntitledSessionUpdateMaintenanceWaitsForAutosaveQuietPeriod_Test;
    class VisualizerImplResetTest_SaveAsMigratesScratchAutosaveToSidecar_Test;
    class VisualizerImplResetTest_RecoveryDismissalPersistsAndNewerCandidateIsOffered_Test;
    class VisualizerImplResetTest_RecoverThenCleanQuitDoesNotReoffer_Test;
    class VisualizerImplResetTest_RecoverThenDiscardExitRemovesMasterSidecar_Test;
    class VisualizerImplResetTest_RecoverThenCrashStillOffersRecovery_Test;
    class VisualizerImplResetTest_RecoverThenAutosaveEditsForNextRecovery_Test;
    class VisualizerImplResetTest_StartupOffersScratchRecoveryAsUntitled_Test;
    class VisualizerImplResetTest_StartupSweepsEmptyScratchAndDoesNotOffer_Test;
    class VisualizerImplResetTest_RecoverTempWithSidecarThenDiscardExitLeavesNoTempFiles_Test;
    class VisualizerImplResetTest_RecoverLegacyScratchThenSaveAsRemovesLegacyFile_Test;
    class VisualizerImplResetTest_StartTrainingWaitsOutInFlightScratchAutosave_Test;
    class VisualizerImplResetTest_SaveAsAfterUntitledTrainingRoutesThroughFinishedTrainer_Test;
    class VisualizerImplResetTest_StandaloneCheckpointFirstBindingRetriesAfterWriterLockFailure_Test;
    class VisualizerImplResetTest_ForceExitDiscardOnAutoCreatedProjectLeavesProjectAndNoAutosave_Test;
    class VisualizerImplResetTest_DatasetLoadIntoTitledProjectStartsUntitledSessionAndKeepsProjectFile_Test;
    class VisualizerImplResetTest_DatasetLoadIntoTrainedAutoCreatedProjectStartsUntitledSessionAndKeepsProjectFile_Test;
    class VisualizerImplResetTest_SplatDropOntoTitledDatasetProjectStartsUntitledSessionAndKeepsProjectFile_Test;
    class VisualizerImplResetTest_OpenWithoutRestoreKeepsCheckpointBytesOnAutosave_Test;
    class VisualizerImplResetTest_CreateProjectAtWritesBindsAndRegistersMru_Test;
    class VisualizerImplResetTest_CreateProjectAtRefusesExistingDestination_Test;
    class VisualizerImplResetTest_CreateProjectAtRejectsScratchAndUnpublishedPaths_Test;
    class VisualizerImplResetTest_CreateProjectRequireCleanFailsOnDirtySession_Test;
    class VisualizerImplResetTest_TrainingStartAutoCreateSuffixesOnCollision_Test;
    class VisualizerImplResetTest_DatasetLoadIntoBlankCreatedProjectKeepsBinding_Test;
    class VisualizerImplResetTest_ProjectCreateOnDirtyEmitsCreatePath_Test;
    class VisualizerImplResetTest_StartupScansLegacyWorkingTmpDirectory_Test;
    class VisualizerImplResetTest_StartupPruneNeverTouchesProjectLocation_Test;
    class VisualizerImplResetTest_ScratchDirectoryFollowsProjectLocationPreference_Test;
    class VisualizerImplResetTest_ScratchDirectoryFallsBackToRootWhenProjectLocationUnusable_Test;
    class VisualizerImplResetTest_StartupRecoveryScansRootAndProjectLocationScratch_Test;
    class VisualizerImplResetTest_UntitledAutosaveDiskFullModalNamesFolder_Test;
    class VisualizerImplResetTest_AutosaveDiskFullModalShowsOncePerFailureStreak_Test;
    class VisualizerImplResetTest_ScratchLocationProbeRunsOffCallingThread_Test;
    class VisualizerImplResetTest_ProjectCreateWhileTrainingPromptsWithCreatePath_Test;
    class VisualizerImplResetTest_RecoveredScratchSaveStillRefusesAndStaysOutOfMru_Test;
} // namespace lfs::vis

namespace lfs::vis::project {

    struct ProjectMruEntry {
        lfs::core::Uuid project_uuid;
        std::filesystem::path last_known_path;

        friend bool operator==(const ProjectMruEntry&,
                               const ProjectMruEntry&) = default;
    };

    struct DismissedRecoveryEntry {
        std::filesystem::path sidecar_path;
        std::uint64_t autosave_sequence = 0;
        lfs::core::Uuid commit_uuid;

        friend bool operator==(const DismissedRecoveryEntry&,
                               const DismissedRecoveryEntry&) = default;
    };

    struct ProjectLifecycleSettings {
        bool reopen_last_project = true;
        bool auto_save_on_close = false;
        bool embed_dataset_by_default = false;
        std::uint64_t autosave_interval_seconds = 5 * 60;
        std::uint64_t autosave_dirty_epoch_threshold = 20;
        std::uint64_t autosave_quiet_seconds = 2;
        std::vector<ProjectMruEntry> mru;
        std::vector<DismissedRecoveryEntry> dismissed_recovery;

        friend bool operator==(const ProjectLifecycleSettings&,
                               const ProjectLifecycleSettings&) = default;
    };

    [[nodiscard]] LFS_VIS_API lfs::Result<ProjectLifecycleSettings>
    loadProjectLifecycleSettings(const std::filesystem::path& path);
    [[nodiscard]] LFS_VIS_API lfs::Result<void>
    saveProjectLifecycleSettings(
        const std::filesystem::path& path,
        const ProjectLifecycleSettings& settings);
    [[nodiscard]] LFS_VIS_API std::filesystem::path
    resolveProjectMruPath(const std::filesystem::path& path);
    LFS_VIS_API void pruneMissingMruEntries(
        ProjectLifecycleSettings& settings);
    LFS_VIS_API void rememberProject(
        ProjectLifecycleSettings& settings,
        const lfs::core::Uuid& project_uuid,
        const std::filesystem::path& path);

    struct SaveIntent {
        std::filesystem::path destination{};
        bool autosave = false;
        bool save_as = false;
        bool regenerate_preview = true;
        bool replace_approved = false;
        bool fresh_training_start = false;
    };

    class LFS_VIS_API ProjectLifecycle {
    public:
        friend class lfs::vis::StoredSessionRestoreTest_CompletionPublishesOnViewerThread_Test;
        enum class CloseSaveStatus {
            NotDirty,
            NeedsPrompt,
            Saving,
            Succeeded,
            Failed,
        };

        explicit ProjectLifecycle(
            VisualizerImpl& viewer,
            std::optional<std::filesystem::path>
                settings_path = std::nullopt);
        ~ProjectLifecycle();
        void publishSaveFailure(const lfs::Error& cause, SaveIntent intent = {});

        ProjectLifecycle(const ProjectLifecycle&) = delete;
        ProjectLifecycle& operator=(const ProjectLifecycle&) = delete;

        [[nodiscard]] lfs::Result<ProjectOpenOutcome>
        open(
            const std::filesystem::path& path,
            ProjectSwitchDisposition disposition =
                ProjectSwitchDisposition::RequireClean);
        [[nodiscard]] lfs::Result<void>
        save(bool regenerate_preview);
        [[nodiscard]] lfs::Result<void>
        saveAs(const std::filesystem::path& path,
               bool regenerate_preview,
               bool allow_existing_destination_replacement = false,
               bool fresh_training_start = false);
        [[nodiscard]] lfs::Result<void>
        compact();
        void cancelCleanup();
        [[nodiscard]] lfs::Result<void> clean(
            const std::filesystem::path& destination, const lfs::core::Uuid& expected_commit);
        // An explicit New Project resets Camera Tracking. An import that replaces
        // the scene preserves tracking and any export delivering its result.
        enum class NewProjectPurpose { NewDocument,
                                       ReplaceLoad };
        [[nodiscard]] lfs::Result<void>
        newProject(
            ProjectSwitchDisposition disposition = ProjectSwitchDisposition::RequireClean,
            NewProjectPurpose purpose = NewProjectPurpose::NewDocument);
        [[nodiscard]] lfs::Result<void>
        createProjectAt(
            const std::filesystem::path& path,
            ProjectSwitchDisposition disposition =
                ProjectSwitchDisposition::RequireClean,
            bool allow_existing_destination_replacement = false);
        // Normalize, reject scratch/unpublished paths, and inspect an
        // existing destination without mutating the live scene or file.
        [[nodiscard]] lfs::Result<void>
        preflightCreateDestination(
            const std::filesystem::path& path,
            bool allow_existing_destination_replacement = false);
        [[nodiscard]] bool isDirty();
        [[nodiscard]] bool hasSourcePath() const;
        [[nodiscard]] std::shared_ptr<lfs::io::project::ProjectDocument>
        boundDocument() const noexcept {
            return document_;
        }
        [[nodiscard]] std::uint64_t documentEpoch() const noexcept {
            return epoch_.load(std::memory_order_acquire);
        }
        [[nodiscard]] std::array<std::uint64_t, 2> documentSceneRevision() const noexcept {
            return {documentEpoch(), scene_mutation_serial_.load(std::memory_order_acquire)};
        }
        void recoverDeferredPayloadsAfterUndo(
            std::vector<lfs::core::Uuid> node_uuids);
        [[nodiscard]] bool isScratchBoundSession() const;
        [[nodiscard]] bool isBlankProject() const;
        [[nodiscard]] bool isHydrating() const;
        [[nodiscard]] bool isBlankUntitledSession() const;
        [[nodiscard]] lfs::Result<ProjectInfo> info();
        [[nodiscard]] ProjectDisplayInfo displayInfo();
        [[nodiscard]] lfs::Result<std::optional<lfs::io::project::ProjectLicense>>
        license();
        [[nodiscard]] lfs::Result<void>
        setLicense(const lfs::io::project::ProjectLicense& license);
        [[nodiscard]] lfs::Result<void> adoptImportLicense(
            const std::optional<std::vector<uint8_t>>& license_bytes);
        [[nodiscard]] lfs::Result<void> clearLicense();
        [[nodiscard]] lfs::Result<void>
        setPreview(std::span<const std::byte> png_bytes,
                   const std::filesystem::path& expected_path = {},
                   std::string expected_project_uuid = {});
        [[nodiscard]] ProjectWritePoll pollWrite();
        [[nodiscard]] lfs::Result<void> applyCameraMask(const lfs::core::Uuid& camera_uuid, const std::filesystem::path& image, std::shared_ptr<const std::vector<std::byte>> png, int mask_width, int mask_height);
        [[nodiscard]] lfs::Result<lfs::io::project::ResolvedCameraMask> materializeCameraMask(const lfs::core::Uuid& asset_uuid) const;
        [[nodiscard]] std::shared_ptr<op::CameraMaskAssetSnapshot> retainCameraMaskAsset(const lfs::core::Uuid& asset_uuid);
        [[nodiscard]] lfs::Result<ProjectTrainingSource> trainingSource();
        void joinPendingWrite();
        [[nodiscard]] ProjectMenuInfo menuInfo() const;
        [[nodiscard]] lfs::Result<void>
        preflightSwitch(
            ProjectSwitchDisposition disposition,
            bool allow_active_training = false);

        void openStartupProject(
            const std::optional<std::filesystem::path>& explicit_path,
            bool defer_recovery_scan = false);
        void runStartupRecoveryScan();
        void markSceneMutation(std::uint32_t mutation_flags);
        void markSessionChapterCommitted(std::string_view chapter);
        void updateMaintenance();
        void noteProjectFrameRendered(double render_ms);
        [[nodiscard]] bool hasDirtyProject();
        [[nodiscard]] bool isOpenPending() const noexcept {
            return pending_collision_open_ != nullptr;
        }
        [[nodiscard]] lfs::Result<void>
        setReopenLastProject(bool enabled);
        [[nodiscard]] lfs::Result<void>
        setAutoSaveOnClose(bool enabled);
        [[nodiscard]] lfs::Result<void>
        setEmbedDatasetByDefault(bool enabled);
        [[nodiscard]] lfs::Result<void> startDatasetEmbed();
        [[nodiscard]] lfs::Result<void>
        clearRecentProjects();
        [[nodiscard]] lfs::Result<void>
        removeRecentProject(
            const std::filesystem::path& path);
        [[nodiscard]] lfs::Result<void>
        setAutosaveIntervalSeconds(
            std::uint64_t seconds);
        [[nodiscard]] bool containsEmbeddedSecrets() const;
        [[nodiscard]] CloseSaveStatus
        beginOrPollCloseSave();
        void resetCloseSaveAttempt();
        [[nodiscard]] std::string
        closeSaveError() const;
        void markApplicationClosePending();
        void markCloseDiscardRequested();
        [[nodiscard]] bool isApplicationClosePending() const;
        void setSuppressTrainingAdoption(bool suppress);
        void bindTrainerSnapshotTarget(
            std::optional<std::filesystem::path> destination =
                std::nullopt,
            bool allow_existing_destination_replacement = false);
        [[nodiscard]] lfs::Result<void>
        prepareTrainingStartProject();
        // GUI callers continue on the scene-owner thread after the durable bind.
        // Repeated requests while preparation is pending are coalesced.
        [[nodiscard]] lfs::Result<void>
        prepareTrainingStartProjectAsync(std::function<lfs::Result<void>()> on_ready);
        [[nodiscard]] bool isTrainingStartPending() const {
            return pending_training_start_active_.load(std::memory_order_acquire);
        }
        bool cancelTrainingStartPreparation();
        // Returns the blocking conflict a fresh training start would overwrite, if any:
        // the bound checkpoint iteration of the open titled project (in memory or
        // on the titled master), or -1 when an existing titled master is unreadable.
        // Untitled and scratch-bound sessions never report a conflict.
        [[nodiscard]] std::optional<int>
        trainingStartOverwriteConflict();
        [[nodiscard]] lfs::Result<void>
        prepareForEditModeTransition();
        // Adopts the trainer's completed snapshots, and refuses while its project
        // writer still owns the next durable generation. Edit Mode releases the
        // trainer only after this succeeds.
        [[nodiscard]] lfs::Result<void>
        prepareForTrainerRelease();
        // Restore may be requested outside the viewer thread. Hold this admission
        // through Reset publication, or through the launch of a restore worker.
        class TrainingAdmission {
        public:
            explicit TrainingAdmission(ProjectLifecycle& owner) : flag_(owner.training_admission_), admitted_(!flag_.test_and_set()) {}
            TrainingAdmission(const TrainingAdmission&) = delete;
            ~TrainingAdmission() {
                if (admitted_)
                    flag_.clear();
            }
            explicit operator bool() const { return admitted_; }

        private:
            std::atomic_flag& flag_;
            bool admitted_;
        };

        struct PreparedTrainingSnapshot {
            std::shared_ptr<lfs::io::project::ProjectDocument> document;
            std::filesystem::path path;
            std::uint64_t count = 0;
            bool adopted = false;
        };
        [[nodiscard]] lfs::Result<PreparedTrainingSnapshot> prepareTrainerReplacement();
        void commitTrainingSnapshot(PreparedTrainingSnapshot prepared, bool replacing = false);

        struct TrainingSessionState {
            bool available = false;
            int iteration = 0;
            int max_iterations = 0;
            std::string strategy;
            bool completed = false;
            bool hydrated = false;
            bool restoring = false;
            std::string error;
            std::string raster_backend;
        };

        [[nodiscard]] TrainingSessionState
        trainingSessionState() const;
        [[nodiscard]] lfs::Result<void>
        restoreTrainingSession(bool then_start = false);
        // Restore continuations queued for the abandoned session no longer run.
        void abandonStoredTrainingSession();
        // An opened project's display hydration, which captures its stored
        // training session on completion, is still running.
        [[nodiscard]] bool hydrationInFlight() const;

        // What Reset rebuilds a fresh trainer from. Never hydrates the stored
        // checkpoint trainer or changes the stored session.
        struct TrainingResetSource {
            std::filesystem::path path; // dataset root, or the temporal capture manifest
            // After the project's dataset moved, the live cameras still name moved_from
            // while the reloaded ones name moved_to. Both are empty otherwise.
            std::filesystem::path moved_from;
            std::filesystem::path moved_to;
            // Settings the live cameras were split and scheduled with.
            lfs::core::param::TrainingParameters params;
        };
        [[nodiscard]] lfs::Result<TrainingResetSource>
        resolveTrainingResetSource() const;

        [[nodiscard]] std::optional<std::filesystem::path>
        pendingDatasetRelocationPath() const;
        bool relocateProjectDataset(
            const std::filesystem::path& new_root,
            std::string* error_message = nullptr);

    private:
        friend class lfs::vis::CollisionProjectOpenTest;
        friend class lfs::vis::StoredSessionResetTest;
        friend class lfs::vis::VisualizerImplResetTest_ActiveProjectPreviewWritePreservesEditsAndQueuesSave_Test;
        friend class lfs::vis::VisualizerImplResetTest_AsyncTrainingBindReturnsBeforeSlowWriteAndCoalescesStarts_Test;
        friend class lfs::vis::VisualizerImplResetTest_AsyncTrainingBindFailureDoesNotStart_Test;
        friend class lfs::vis::VisualizerImplResetTest_AsyncTrainingBindCloseDoesNotStart_Test;
        friend class lfs::vis::VisualizerImplResetTest_AsyncViewerTrainingStartCanBeCanceledBeforeInitialization_Test;
        friend class lfs::vis::VisualizerImplResetTest_AsyncTrainingBindCancelDoesNotStart_Test;
        friend class lfs::vis::VisualizerImplResetTest_AsyncTrainingBoundProjectPropagatesStartRejection_Test;

        friend class lfs::vis::VisualizerImplResetTest_AsyncTrainingBindWaitsForAutosave_Test;
        friend class lfs::vis::VisualizerImplResetTest_AsyncTrainingBindTrainerReplacementCancels_Test;
        friend class lfs::vis::VisualizerImplResetTest_AsyncPausedPreparationCancelPreservesSession_Test;
        friend class lfs::vis::VisualizerImplResetTest_AsyncPreparationCancelDrainsDeferredLoad_Test;
        friend class lfs::vis::VisualizerImplResetTest_AsyncPausedExplicitPreparationAdoptsItsSnapshot_Test;

        friend class lfs::vis::VisualizerImplResetTest_AutosaveStartsAfterFirstSaveAsWithoutReopen_Test;
        friend class lfs::vis::VisualizerImplResetTest_SaveAsSettlesCompletedSidecarAutosave_Test;
        friend class lfs::vis::VisualizerImplResetTest_AsyncCaptureKeepsNewerSceneDirty_Test;
        friend class lfs::vis::PayloadRecaptureTest;
        friend class lfs::vis::VisualizerImplResetTest_AutosaveSkipsWhileManualProjectWriteJobIsRunning_Test;
        friend class lfs::vis::VisualizerImplResetTest_RecoveryDeclineKeepsSidecarSuppressesRepeatAndExplicitSaveDeletesIt_Test;
        friend class lfs::vis::VisualizerImplResetTest_NewProjectClearsRecoveryPromptPendingSoNextOpenProceeds_Test;
        friend class lfs::vis::VisualizerImplResetTest_RecoveredProjectSwitchDeletesTempOnlyAfterReplacement_Test;
        friend class lfs::vis::VisualizerImplResetTest_FailedNewProjectKeepsRecoveredSessionTemp_Test;
        friend class lfs::vis::VisualizerImplResetTest_RecoveredCloseDeletesTempAfterDocumentTeardown_Test;
        friend class lfs::vis::VisualizerImplResetTest_ProjectWriteSettlementCompletesBeforeNextDocumentWrite_Test;
        friend struct lfs::vis::SaveRecoveryTestAccess;
        friend class lfs::vis::VisualizerImplResetTest_TrainingSnapshotCleanupTerminalizesProjectWrite_Test;
        friend class lfs::vis::VisualizerImplResetTest_TrainingSnapshotPrepareFailureTerminalizesProjectWrite_Test;
        friend class lfs::vis::VisualizerImplResetTest_TrainingSnapshotSupersedeTerminalizesOldAndCompletesNew_Test;
        friend class lfs::vis::VisualizerImplResetTest_TrainingSnapshotCancelTerminalizesBeforeSettlement_Test;
        friend class lfs::vis::VisualizerImplResetTest_FailedAutosaveSettlementAppliesBackoffBeforeRetry_Test;
        friend class lfs::vis::VisualizerImplResetTest_PendingCloseSuppressesBackgroundAutosave_Test;
        friend class lfs::vis::VisualizerImplResetTest_StoppingTrainerBlocksAutosave_Test;
        friend class lfs::vis::VisualizerImplResetTest_IdleMaintenanceKeepsEverySave_Test;
        friend class lfs::vis::VisualizerImplResetTest_NavigationVerticalRoundTripPreservesPosesAndGridChoices_Test;
        friend class lfs::vis::VisualizerImplResetTest_SessionSoftDirtyDoesNotPromptButArmsAutosave_Test;
        friend class lfs::vis::VisualizerImplResetTest_SceneEditStillPromptsAndArmsAutosave_Test;
        friend class lfs::vis::VisualizerImplResetTest_ParametersUnchangedRoundTripStaysClean_Test;
        friend class lfs::vis::VisualizerImplResetTest_ParametersValueChangeIsHardDirty_Test;
        friend class lfs::vis::VisualizerImplResetTest_BaselineIdleCheckpointTrainerClosesWithoutTrainingPrompt_Test;
        friend class lfs::vis::VisualizerImplResetTest_ProgressedPausedTrainerStillBlocksCleanClose_Test;
        friend class lfs::vis::VisualizerImplResetTest_CloseSaveRoutesTrainingSnapshotToLiveDocument_Test;
        friend class lfs::vis::VisualizerImplResetTest_TrainerOwnedSaveTargetsLiveDocumentPath_Test;
        friend class lfs::vis::VisualizerImplResetTest_StartTrainingUntitledCreatesRealProjectInProjectLocation_Test;
        friend class lfs::vis::VisualizerImplResetTest_StartTrainingWithCliOutputPathBindsProjectThere_Test;
        friend class lfs::vis::VisualizerImplResetTest_UntitledTrainingSnapshotAdoptionRegistersProjectInMru_Test;
        friend class lfs::vis::VisualizerImplResetTest_SaveAsAfterAutoCreatedTrainingKeepsOriginalAndCheckpoint_Test;
        friend class lfs::vis::VisualizerImplResetTest_FreshTrainingStartSaveAsDropsCheckpointHistory_Test;
        friend class lfs::vis::VisualizerImplResetTest_FailedFreshTrainingStartSaveAsPreservesSourceHistory_Test;
        friend class lfs::vis::VisualizerImplResetTest_UntitledStartConflictNeverReportsExistingOutputProject_Test;
        friend class lfs::vis::VisualizerImplResetTest_CompletedAutoCreatedTrainingSavesRealMasterOnClose_Test;
        friend class lfs::vis::VisualizerImplResetTest_SaveSucceedsOnAutoCreatedTrainingProject_Test;
        friend class lfs::vis::VisualizerImplResetTest_LightAutosaveWritesSidecarNextToAutoCreatedProject_Test;
        friend class lfs::vis::VisualizerImplResetTest_ProjectLocationPreferenceGovernsTrainingAutoCreate_Test;
        friend class lfs::vis::VisualizerImplResetTest_StartupPrunesOlderUnlockedScratchFilesAfterOffer_Test;
        friend class lfs::vis::VisualizerImplResetTest_StartupScansLegacyRecoveryDirectory_Test;
        friend class lfs::vis::VisualizerImplResetTest_StartConflictSeesDiskCheckpointAfterTrainerReplacement_Test;
        friend class lfs::vis::VisualizerImplResetTest_SaveAsRoutesThroughFinishedTrainer_Test;
        friend class lfs::vis::VisualizerImplResetTest_SaveWhilePausedTrainingRoutesThroughLiveTrainer_Test;
        friend class lfs::vis::VisualizerImplResetTest_SaveWhilePausedNoWorkerTrainerCompletes_Test;
        friend class lfs::vis::VisualizerImplResetTest_SaveWhileStoppingStillBlocksUntilSnapshotPublished_Test;
        friend class lfs::vis::VisualizerImplResetTest_SaveWhileTrainerWriterInFlightQueuesUntilCompletion_Test;
        friend class lfs::vis::VisualizerImplResetTest_SaveAsWhilePausedTrainingRoutesThroughLiveTrainer_Test;
        friend class lfs::vis::VisualizerImplResetTest_SaveAsRoutesThroughFailedTerminalSnapshotAftermath_Test;
        friend class lfs::vis::VisualizerImplResetTest_InfoSurvivesFailedTerminalSnapshotAftermath_Test;
        friend class lfs::vis::VisualizerImplResetTest_AdoptCompletedTrainingSnapshotSkipsOpenWhenCountersEqual_Test;
        friend class lfs::vis::VisualizerImplResetTest_AdoptedStepBoundaryPublishRebasesAutosaveBase_Test;
        friend class lfs::vis::VisualizerImplResetTest_LightAutosaveRebasesWhenSnapshotCountersMissNewMaster_Test;
        friend class lfs::vis::VisualizerImplResetTest_ExplicitSaveAfterUnadoptedTrainerAppendUsesCurrentHead_Test;
        friend class lfs::vis::VisualizerImplResetTest_ExplicitSaveAfterTrainerRewriteUsesCurrentHead_Test;
        friend class lfs::vis::VisualizerImplResetTest_UntitledTrainerRewriteAdoptThenSaveAsUsesCurrentHead_Test;
        friend class lfs::vis::VisualizerImplResetTest_TrainingAutosaveIsLightOnlyAndRecoversSpecifiedCkpt_Test;
        friend class lfs::vis::VisualizerImplResetTest_TrainingAutosaveWithoutSpecifiedCkptStillWritesLightChapters_Test;
        friend class lfs::vis::VisualizerImplResetTest_CancelExitDuringCloseSaveDoesNotClose_Test;
        friend class lfs::vis::VisualizerImplResetTest_ProjectGetInfoSucceedsDuringCloseSave_Test;
        friend class lfs::vis::VisualizerImplResetTest_ProjectGetInfoSucceedsWithUnboundPausedTrainer_Test;
        friend class lfs::vis::VisualizerImplResetTest_FailedSaveAsAndExitResetsCloseLatches_Test;
        friend class lfs::vis::VisualizerImplResetTest_ForceExitWhileSavingDoesNotWaitForSettlement_Test;
        friend class lfs::vis::VisualizerImplResetTest_OpenAndNewProjectClearSuppressAdoption_Test;
        friend class lfs::vis::VisualizerImplResetTest_InfoDoesNotMutateDocumentUntilExplicitSync_Test;
        friend class lfs::vis::VisualizerImplResetTest_BoundCheckpointIterationCacheSkipsHeaderWhenWarm_Test;
        friend class lfs::vis::VisualizerImplResetTest_ForceExitDiscardDeletesAutosaveSidecarOnTeardown_Test;
        friend class lfs::vis::VisualizerImplResetTest_EmergencyForceExitKeepsAutosaveSidecarOnTeardown_Test;
        friend class lfs::vis::VisualizerImplResetTest_CleanCloseDeletesAutosaveSidecarOnTeardown_Test;
        friend class lfs::vis::VisualizerImplResetTest_DiscardSwitchDeletesOldProjectAutosaveSidecar_Test;
        friend class lfs::vis::VisualizerImplResetTest_DiscardSamePathReopenSkipsRecoveryPromptAndDeletesSidecar_Test;
        friend class lfs::vis::VisualizerImplResetTest_DirtyRequireCleanSwitchKeepsAutosaveSidecar_Test;
        friend class lfs::vis::VisualizerImplResetTest_NewProjectDiscardDeletesAutosaveSidecar_Test;
        friend class lfs::vis::VisualizerImplResetTest_StartupOffersRecoveryAfterUncleanShutdown_Test;
        friend class lfs::vis::VisualizerImplResetTest_StartupWithCleanLastSessionLeavesBlankSession_Test;
        friend class lfs::vis::VisualizerImplResetTest_UntitledDirtySessionAutosavesToScratch_Test;
        friend class lfs::vis::VisualizerImplResetTest_AutosaveSkipsUnchangedSelectionCapture_Test;
        friend class lfs::vis::VisualizerImplResetTest_BlankUntitledSessionUpdateMaintenanceWritesNoScratch_Test;
        friend class lfs::vis::VisualizerImplResetTest_DirtyUntitledSessionUpdateMaintenanceWritesScratch_Test;
        friend class lfs::vis::VisualizerImplResetTest_DirtyUntitledSessionUpdateMaintenanceWaitsForAutosaveQuietPeriod_Test;
        friend class lfs::vis::VisualizerImplResetTest_SaveAsMigratesScratchAutosaveToSidecar_Test;
        friend class lfs::vis::VisualizerImplResetTest_RecoveryDismissalPersistsAndNewerCandidateIsOffered_Test;
        friend class lfs::vis::VisualizerImplResetTest_RecoverThenCleanQuitDoesNotReoffer_Test;
        friend class lfs::vis::VisualizerImplResetTest_RecoverThenDiscardExitRemovesMasterSidecar_Test;
        friend class lfs::vis::VisualizerImplResetTest_RecoverThenCrashStillOffersRecovery_Test;
        friend class lfs::vis::VisualizerImplResetTest_RecoverThenAutosaveEditsForNextRecovery_Test;
        friend class lfs::vis::VisualizerImplResetTest_StartupOffersScratchRecoveryAsUntitled_Test;
        friend class lfs::vis::VisualizerImplResetTest_StartupSweepsEmptyScratchAndDoesNotOffer_Test;
        friend class lfs::vis::VisualizerImplResetTest_RecoverTempWithSidecarThenDiscardExitLeavesNoTempFiles_Test;
        friend class lfs::vis::VisualizerImplResetTest_RecoverLegacyScratchThenSaveAsRemovesLegacyFile_Test;
        friend class lfs::vis::VisualizerImplResetTest_StartTrainingWaitsOutInFlightScratchAutosave_Test;
        friend class lfs::vis::VisualizerImplResetTest_SaveAsAfterUntitledTrainingRoutesThroughFinishedTrainer_Test;
        friend class lfs::vis::VisualizerImplResetTest_StandaloneCheckpointFirstBindingRetriesAfterWriterLockFailure_Test;
        friend class lfs::vis::VisualizerImplResetTest_ForceExitDiscardOnAutoCreatedProjectLeavesProjectAndNoAutosave_Test;
        friend class lfs::vis::VisualizerImplResetTest_DatasetLoadIntoTitledProjectStartsUntitledSessionAndKeepsProjectFile_Test;
        friend class lfs::vis::VisualizerImplResetTest_DatasetLoadIntoTrainedAutoCreatedProjectStartsUntitledSessionAndKeepsProjectFile_Test;
        friend class lfs::vis::VisualizerImplResetTest_SplatDropOntoTitledDatasetProjectStartsUntitledSessionAndKeepsProjectFile_Test;
        friend class lfs::vis::VisualizerImplResetTest_OpenWithoutRestoreKeepsCheckpointBytesOnAutosave_Test;
        friend class lfs::vis::VisualizerImplResetTest_CreateProjectAtWritesBindsAndRegistersMru_Test;
        friend class lfs::vis::VisualizerImplResetTest_CreateProjectAtRefusesExistingDestination_Test;
        friend class lfs::vis::VisualizerImplResetTest_CreateProjectAtRejectsScratchAndUnpublishedPaths_Test;
        friend class lfs::vis::VisualizerImplResetTest_CreateProjectRequireCleanFailsOnDirtySession_Test;
        friend class lfs::vis::VisualizerImplResetTest_TrainingStartAutoCreateSuffixesOnCollision_Test;
        friend class lfs::vis::VisualizerImplResetTest_DatasetLoadIntoBlankCreatedProjectKeepsBinding_Test;
        friend class lfs::vis::VisualizerImplResetTest_ProjectCreateOnDirtyEmitsCreatePath_Test;
        friend class lfs::vis::VisualizerImplResetTest_StartupScansLegacyWorkingTmpDirectory_Test;
        friend class lfs::vis::VisualizerImplResetTest_StartupPruneNeverTouchesProjectLocation_Test;
        friend class lfs::vis::VisualizerImplResetTest_ScratchDirectoryFollowsProjectLocationPreference_Test;
        friend class lfs::vis::VisualizerImplResetTest_ScratchDirectoryFallsBackToRootWhenProjectLocationUnusable_Test;
        friend class lfs::vis::VisualizerImplResetTest_StartupRecoveryScansRootAndProjectLocationScratch_Test;
        friend class lfs::vis::VisualizerImplResetTest_UntitledAutosaveDiskFullModalNamesFolder_Test;
        friend class lfs::vis::VisualizerImplResetTest_AutosaveDiskFullModalShowsOncePerFailureStreak_Test;
        friend class lfs::vis::VisualizerImplResetTest_ScratchLocationProbeRunsOffCallingThread_Test;
        friend class lfs::vis::VisualizerImplResetTest_ProjectCreateWhileTrainingPromptsWithCreatePath_Test;
        friend class lfs::vis::VisualizerImplResetTest_RecoveredScratchSaveStillRefusesAndStaysOutOfMru_Test;
        enum class Hydration {
            Empty,
            ShellReady,
            Hydrating,
            Complete,
            Failed,
        };

        enum class CloseSaveState {
            Idle,
            Saving,
            Succeeded,
            Failed,
        };

        enum class ProjectWritePurpose {
            None,
            GeometryCapture,
            Autosave,
            ExplicitSave,
            SaveAs,
            CloseSave,
            Compaction,
            TrainingAutosave,
            TrainingExplicitSave,
            TrainingCloseSave,
            DatasetEmbed,
            Thumbnail,
        };

        using DeclinedRecoveryIdentity = DismissedRecoveryEntry;

        struct RecoveryCandidate {
            std::filesystem::path master_path;
            std::filesystem::path selected_path;
            std::uint64_t autosave_sequence = 0;
            lfs::core::Uuid commit_uuid;
            lfs::core::Uuid snapshot_uuid;
            std::uint64_t wallclock_unix_ns = 0;
            bool untitled_scratch = false;
        };

        enum class DocumentSyncMode {
            Default,
            Autosave,
            LightTrainingAutosave,
        };

        struct PendingSplatCapture {
            lfs::core::Uuid uuid;
            std::uint64_t payload_serial = 0;
            std::unique_ptr<lfs::io::project::AsyncSplatCapture>
                capture;
        };

        struct CompletedSplatCapture {
            lfs::core::Uuid uuid;
            std::uint64_t payload_serial = 0;
            lfs::io::project::SplatChapterPayload payload;
        };

        void offerStartupCrashRecovery();
        [[nodiscard]] std::vector<RecoveryCandidate>
        inspectStartupRecoveryCandidates();
        void applyStartupRecoveryScan();
        [[nodiscard]] std::optional<RecoveryCandidate>
        selectStartupRecoveryCandidate();
        void enqueueRecoveryPrompt(
            RecoveryCandidate candidate,
            ProjectSwitchDisposition disposition,
            std::uint64_t previous_autosave_sequence);
        void handleRecoverySkip(
            const RecoveryCandidate& candidate);
        [[nodiscard]] bool isRecoveryDismissed(
            const DeclinedRecoveryIdentity& identity) const;
        void persistRecoveryDismissal(
            const DeclinedRecoveryIdentity& identity);
        [[nodiscard]] lfs::Result<void>
        openScratchRecovered(
            const std::filesystem::path& scratch_path,
            ProjectSwitchDisposition disposition);
        [[nodiscard]] lfs::Result<void>
        adoptRecoveredScratchAsTempSession();
        [[nodiscard]] std::filesystem::path
        scratchAutosaveDirectory() const;
        [[nodiscard]] bool isScratchPath(
            const std::filesystem::path& path) const;
        [[nodiscard]] std::vector<std::filesystem::path>
        scratchDirectories() const;
        void freezeTempProjectDirectory();
        void settleScratchLocationCheck();
        void pruneUnlockedScratchFilesExcept(
            const std::optional<std::filesystem::path>& keep);
        void joinScratchPrune();
        [[nodiscard]] std::optional<
            lfs::io::project::WriterLockLease>
        snapshotWriterLease(
            const std::filesystem::path& destination) const;
        void removeScratchAutosave();
        [[nodiscard]] lfs::Result<void>
        ensureScratchAutosaveBinding();
        [[nodiscard]] lfs::Result<void>
        lockScratchAutosave();
        [[nodiscard]] lfs::Result<void>
        synchronizeDocumentFromViewer();
        [[nodiscard]] lfs::Result<void>
        synchronizeDocumentFromViewer(DocumentSyncMode mode);
        [[nodiscard]] lfs::Result<void>
        startAsyncSplatCaptures(std::vector<PendingSplatCapture> captures,
                                std::uint64_t scene_serial);
        [[nodiscard]] lfs::Result<void>
        openMaster(
            const std::filesystem::path& path,
            ProjectSwitchDisposition disposition,
            lfs::core::MoveOnlyFunction<lfs::Result<void>()> after_open = {});
        lfs::Result<void> finishScratchRecovery();
        struct PreparedOpen;
        struct PendingCollisionOpen {
            std::atomic<bool> done{false};
            lfs::Result<void> result;
            lfs::core::MoveOnlyFunction<lfs::Result<void>()> install;
            JobHandle job;
            std::uint64_t epoch = 0;
            std::uint64_t scene_serial = 0;
            std::uint64_t parameter_serial = 0;
            std::array<std::uint64_t, 2> shader_token{};
            std::jthread worker;
        };
        std::unique_ptr<PendingCollisionOpen> pending_collision_open_;
        void settleCollisionOpen();
        lfs::Result<void> commitOpen(PreparedOpen&& prepared);
        lfs::Result<void> finishRecovered(
            const std::filesystem::path& master, const std::filesystem::path& sidecar,
            const std::filesystem::path& temporary, lfs::io::project::RecoverySession session);
        bool deferCollisionSwitch(lfs::core::MoveOnlyFunction<lfs::Result<void>()>&& retry);
        [[nodiscard]] bool collisionSwitchPending() const;
        [[nodiscard]] lfs::Result<void>
        openRecovered(
            const std::filesystem::path& master_path,
            const std::filesystem::path& sidecar_path,
            ProjectSwitchDisposition disposition);
        [[nodiscard]] lfs::Result<void>
        startAutosave();
        [[nodiscard]] lfs::Result<void>
        startDocumentWrite(
            ProjectWritePurpose purpose,
            std::shared_ptr<
                lfs::io::project::ProjectDocument>
                document,
            std::filesystem::path destination,
            lfs::io::project::
                ProjectDocumentSaveOptions options,
            std::optional<
                lfs::io::project::
                    ProjectDocumentAutosaveOptions>
                autosave = std::nullopt);
        [[nodiscard]] lfs::Result<void>
        startCompaction(bool clean = false,
                        const std::filesystem::path& destination = {},
                        const lfs::core::Uuid& expected_commit = {});
        [[nodiscard]] lfs::Result<void>
        startTrainingWrite(
            ProjectWritePurpose purpose,
            std::uint64_t request_id,
            std::filesystem::path master_path,
            std::uint64_t dirty_epoch,
            std::uint64_t scene_serial);
        [[nodiscard]] lfs::Result<void>
        startLiveTrainingSnapshotWrite(
            ProjectWritePurpose purpose,
            bool regenerate_preview);
        [[nodiscard]] bool
        isTrainingCheckpointStale() const;
        [[nodiscard]] bool
        canFlushFinishedTrainerSnapshot() const;
        // The loaded dataset's folder: the scene's, else the trainer's; empty
        // without a dataset.
        [[nodiscard]] std::filesystem::path loadedDatasetPath() const;
        // Keep these guards before snapshot adoption, without duplicating them
        // in the display reader. nullopt means the document needs further checks.
        [[nodiscard]] std::optional<bool> dirtyProjectPreflight() const;
        [[nodiscard]] bool hasDirtyProjectAfterPreflight() const;
        [[nodiscard]] bool hasDirtyProjectForDisplay() const;
        void queueProjectWriteSettlement(
            JobHandle handle);
        void settleProjectWrite();
        void processPendingTrainingStart();
        [[nodiscard]] lfs::Result<void>
        prepareTrainingStartProject(bool wait_for_write);
        void refreshStorageStats();
        void resetMaintenanceClocks();
        void resetSaveRecovery();
        void retryFailedSave(const SaveIntent& intent);
        void attemptAutosave();
        void clearAutosaveFailureBackoff();
        void scheduleAutosaveFailureBackoff();
        [[nodiscard]] bool
        isBackgroundAutosaveSuppressed() const;
        [[nodiscard]] bool
        isTrainingWriteWindowOpen() const;
        void cancelBackgroundAutosaveIfRunning();
        [[nodiscard]] lfs::Result<void>
        waitOutBackgroundAutosaveForExplicitSave();
        [[nodiscard]] lfs::Result<void>
        waitOutTrainerPublishForExplicitSave();
        [[nodiscard]] bool
        queueExplicitSaveIfTrainerWriterInFlight(bool regenerate_preview);
        [[nodiscard]] bool
        queueExplicitSaveIfNonWaitableProjectWriteInFlight(
            bool regenerate_preview);
        void processPendingExplicitSave();
        void processPendingThumbnailWrite();
        [[nodiscard]] lfs::Result<std::vector<std::byte>>
        explicitSavePreviewPng(bool regenerate_preview);
        void clearPendingExplicitPreview();
        [[nodiscard]] lfs::Result<void>
        startThumbnailWrite();
        [[nodiscard]] lfs::Result<void> thumbnailWriteAllowed() const;
        [[nodiscard]] lfs::Result<void>
        ensureDocumentMatchesBoundMaster();
        [[nodiscard]] lfs::Result<void>
        rebaseOntoCurrentMasterHead();
        void cleanupRecoverySession();
        void removeDiscardedAutosaveArtifacts(
            const std::filesystem::path& master);
        enum class TrainingSnapshotAdoption {
            Automatic,
            BeforeExplicitSave,
            WriteSettlement
        };
        [[nodiscard]] lfs::Result<void>
        adoptCompletedTrainingSnapshot(TrainingSnapshotAdoption reason = TrainingSnapshotAdoption::Automatic);

        template <typename SnapshotMetrics>
        [[nodiscard]] lfs::Result<void>
        prepareTrainingSnapshot(const SnapshotMetrics& metrics, TrainingSnapshotAdoption reason, PreparedTrainingSnapshot& prepared);
        [[nodiscard]] lfs::Result<void>
        bindUntitledSessionToMaster(
            const std::filesystem::path& destination,
            bool allow_existing_destination_replacement = false,
            bool wait_for_write = true);
        void resetAdoptedSnapshotCountOnServiceRestart(
            std::uint64_t completed_snapshots);
        [[nodiscard]] lfs::Result<void>
        adoptSettledTrainerPublishOntoCurrentMaster();
        [[nodiscard]] lfs::Result<std::vector<std::byte>>
        capturePreviewPng() const;
        [[nodiscard]] lfs::Result<void>
        launchHydration(
            std::shared_ptr<lfs::io::project::ProjectDocument> document,
            std::uint64_t epoch,
            std::uint64_t selection_mutation_serial,
            std::vector<lfs::core::Uuid> selected_node_uuids,
            std::uint64_t restore_ticket);
        [[nodiscard]] lfs::Result<void>
        persistSettings();
        void stopHydrationThreads(bool cancel_open_job = true);
        void markHydrationFailed(
            std::uint64_t epoch,
            const std::string& detail,
            std::string user_message = {});
        [[nodiscard]] static std::string
        hydrationName(Hydration state);

        struct PendingDatasetRelocation {
            std::filesystem::path missing_path;
            std::optional<std::filesystem::path> temporal_manifest;
            std::uint64_t open_epoch = 0;
            std::function<void(const std::filesystem::path&)>
                retry;
        };

        void tryInstallTrainerFromHydratedProject(
            SceneManager& scene_manager,
            lfs::io::project::ProjectDocument& document,
            const lfs::io::project::ProjectDocumentHydrationReport&
                report,
            const std::function<void(const std::string&)>&
                on_failure = {});
        // Returns whether a dataset-only session can build its trainer now.
        bool captureStoredTrainingSession(
            const lfs::io::project::ProjectDocumentHydrationReport&
                report);
        void clearStoredTrainingSession();
        void launchStoredTrainingSessionRestore(
            std::uint64_t epoch);
        [[nodiscard]] bool keepStoredCheckpointChapters() const;
        void beginPendingDatasetRelocation(
            std::filesystem::path missing_path,
            std::optional<std::filesystem::path> temporal_manifest,
            std::function<void(const std::filesystem::path&)>
                retry);
        void armMissingDatasetReload(
            std::filesystem::path missing_path,
            std::filesystem::path output_path,
            std::filesystem::path rebase_from);
        void armMissingCheckpointDataset(
            std::filesystem::path missing_path,
            lfs::core::Uuid checkpoint_uuid,
            const lfs::core::param::TrainingParameters&
                ckpt_params,
            int expected_iteration);
        void cancelPendingDatasetRelocation(
            std::uint64_t epoch);
        void enqueueMissingDatasetDialog(
            std::uint64_t epoch);
        void enqueueInvalidDatasetDialog(
            std::uint64_t epoch,
            const std::filesystem::path& chosen_path,
            const std::string& detail);
        void handleLocateDatasetPicker(
            std::uint64_t epoch);
        [[nodiscard]] bool isDatasetRelocationCurrent(
            std::uint64_t epoch) const;

        VisualizerImpl& viewer_;
        std::shared_ptr<lfs::io::project::ProjectDocument> document_;
        ProjectLifecycleSettings settings_;
        mutable std::mutex settings_mutex_;
        std::filesystem::path settings_path_;
        std::filesystem::path temp_project_directory_;
        std::filesystem::path root_temp_project_directory_;
        std::filesystem::path location_temp_project_directory_;
        struct ScratchLocationCheck {
            std::atomic<bool> done{false};
            lfs::Status status;
        };
        // Write probe of the project location; runs off the UI thread.
        std::function<lfs::Status(const std::filesystem::path&)>
            scratch_location_probe_;
        std::shared_ptr<ScratchLocationCheck> scratch_location_check_;
        std::filesystem::path legacy_recovery_directory_;
        std::filesystem::path legacy_working_tmp_directory_;
        bool isolated_scratch_storage_ = false;
        bool settings_persistence_enabled_ = true;
        std::atomic<std::uint64_t> epoch_{0};
        std::atomic<std::uint64_t> scene_mutation_serial_{0};
        // Advances only on MODEL_CHANGED, the mutations that alter payload bytes.
        std::atomic<std::uint64_t> payload_mutation_serial_{0};
        std::uint64_t active_restore_ticket_ = 0;
        std::atomic<std::uint64_t>
            selection_mutation_serial_{0};
        std::optional<std::uint64_t>
            last_captured_selection_serial_;
        std::atomic<Hydration> hydration_{Hydration::Empty};
        std::atomic<bool> scene_dirty_{false};
        std::atomic<bool> payload_dirty_{false};
        std::chrono::steady_clock::time_point
            last_autosave_at_;
        std::chrono::steady_clock::time_point
            last_mutation_at_;
        std::chrono::steady_clock::time_point
            next_storage_check_at_;
        std::chrono::steady_clock::time_point
            autosave_retry_not_before_{};
        std::chrono::steady_clock::time_point
            project_open_started_at_{};
        std::chrono::steady_clock::time_point
            hydration_committed_at_{};
        bool project_first_render_pending_ = false;
        std::uint64_t
            autosave_failure_backoff_seconds_ = 0;
        std::uint64_t
            last_autosaved_dirty_epoch_ = 0;
        std::uint64_t
            last_autosaved_scene_serial_ = 0;
        std::optional<std::uint64_t>
            last_autosaved_parameter_serial_;
        bool autosave_quiesce_logged_ = false;
        std::uint64_t autosave_sequence_ = 0;
        bool autosave_memory_warning_published_ = false;
        std::optional<std::filesystem::path> autosave_failure_destination_;
        bool autosave_failure_prompts_suppressed_ = false;
        std::shared_ptr<int> recovery_actions_;
        SaveIntent project_write_intent_;
        std::atomic_flag training_admission_{};
        std::atomic<bool> pending_training_start_active_{false};
        std::function<lfs::Result<void>()> pending_training_start_;
        std::weak_ptr<lfs::io::project::ProjectDocument> pending_training_document_;
        std::uint64_t pending_training_trainer_generation_ = 0;
        bool pending_training_cancel_settlement_ = false;
        std::optional<lfs::Error> pending_training_error_;
        bool pending_training_write_started_ = false;
        int pending_training_bind_attempts_ = 0;
        bool application_close_pending_ = false;
        bool close_discard_requested_ = false;
        bool suppress_training_adoption_ = false;
        std::uint64_t
            project_write_autosave_sequence_ = 0;
        std::optional<JobHandle>
            project_write_job_;
        std::optional<JobHandle>
            project_open_job_;
        ProjectWritePurpose
            project_write_purpose_ =
                ProjectWritePurpose::None;
        // Pin the trainer through viewer-side settlement, including the interval
        // after its writer finishes and before the waiter is joined.
        std::shared_ptr<lfs::training::Trainer> training_write_owner_;
        std::jthread project_write_thread_;
        std::mutex pending_splat_capture_mutex_;
        std::vector<CompletedSplatCapture>
            completed_splat_captures_;
        // payload_mutation_serial_ at each node's last SPLT capture.
        std::unordered_map<lfs::core::Uuid, std::uint64_t>
            captured_splat_serials_;
        std::array<std::uint64_t, 2> captured_shader_token_{}, project_write_shader_token_{}, last_autosaved_shader_token_{};
        std::uint64_t
            project_write_dirty_epoch_ = 0;
        std::uint64_t
            project_write_scene_serial_ = 0;
        std::uint64_t
            project_write_parameter_serial_ = 0;
        std::filesystem::path
            project_write_destination_;
        std::string last_project_write_error_;
        std::optional<lfs::ErrorCode> last_project_write_error_code_;
        std::optional<lfs::Error> last_project_write_typed_error_;
        lfs::io::project::ProjectStorageStats
            storage_stats_;
        bool cleanup_in_progress_ = false;
        bool compaction_suggested_ = false;
        bool compaction_suggestion_reported_ =
            false;
        std::optional<std::filesystem::path>
            recovered_master_path_;
        std::optional<std::filesystem::path>
            recovery_session_path_;
        std::optional<
            lfs::io::project::RecoverySession>
            recovery_session_;
        bool recovery_prompt_pending_ = false;
        bool startup_recovery_scan_pending_ = false;
        std::mutex startup_recovery_scan_mutex_;
        std::optional<std::vector<RecoveryCandidate>>
            startup_recovery_scan_candidates_;
        std::atomic<bool> startup_recovery_scan_ready_{false};
        std::jthread startup_recovery_scan_thread_;
        std::atomic<bool> scratch_prune_running_{false};
        std::jthread scratch_prune_thread_;
        std::uint64_t recovery_prompt_generation_ = 0;
        std::optional<RecoveryCandidate>
            pending_recovery_candidate_;
        std::optional<DeclinedRecoveryIdentity>
            declined_recovery_;
        std::optional<std::filesystem::path>
            scratch_autosave_path_;
        std::optional<
            lfs::io::project::WriterLockLease>
            scratch_lock_;
        mutable std::mutex
            document_access_mutex_;
        std::optional<ProjectInfo>
            cached_project_info_;
        std::optional<ProjectDisplayInfo>
            cached_project_display_info_;
        const lfs::io::project::ProjectDocument*
            cached_project_display_document_ = nullptr;
        std::uint64_t
            adopted_training_snapshot_count_ = 0;
        std::string
            last_unadoptable_training_snapshot_warning_;
        mutable std::optional<int>
            cached_bound_checkpoint_iteration_;
        enum class StoredTrainingKind : std::uint8_t {
            None,
            Checkpoint,
            DatasetScene,
        };
        StoredTrainingKind stored_training_kind_ =
            StoredTrainingKind::None;
        std::optional<lfs::core::Uuid>
            stored_checkpoint_uuid_;
        std::filesystem::path stored_dataset_output_path_;
        std::atomic<bool> training_session_hydrated_{false};
        std::atomic<bool> training_session_restoring_{false};
        std::atomic<bool> restore_then_start_{false};
        // Viewer thread. Advances when the stored session is abandoned.
        std::uint64_t training_session_generation_ = 0;
        // The project and stored session a continuation was queued for are current.
        [[nodiscard]] bool storedSessionCurrent(std::uint64_t epoch, std::uint64_t session) const;
        // Resume resolves the stored checkpoint's dataset with its own dataset path.
        std::filesystem::path stored_dataset_hint_;
        mutable std::mutex training_session_mutex_;
        std::string training_session_error_;
        int stored_max_iterations_ = 0;
        std::string stored_strategy_;
        std::string stored_raster_backend_;
        bool stored_completed_ = false;
        mutable std::mutex thread_mutex_;
        std::vector<std::jthread> hydration_threads_;
        std::atomic<CloseSaveState>
            close_save_state_{CloseSaveState::Idle};
        std::optional<bool> pending_explicit_save_regenerate_preview_;
        std::vector<std::byte> pending_preview_png_;
        std::filesystem::path pending_preview_path_;
        std::string pending_preview_project_uuid_;
        std::uint64_t pending_preview_generation_ = 0;
        std::uint64_t in_flight_preview_generation_ = 0;
        mutable std::mutex close_save_mutex_;
        std::string close_save_error_;
        std::string hydration_error_;
        std::optional<PendingDatasetRelocation>
            pending_dataset_relocation_;
    };

} // namespace lfs::vis::project
