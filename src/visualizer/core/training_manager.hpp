/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/camera_metrics.hpp"
#include "core/error_latch.hpp"
#include "core/event_bridge/event_bridge.hpp"
#include "core/export.hpp"
#include "core/nn/weight_file.hpp"
#include "core/parameters.hpp"
#include "core/splat_exportable_storage.hpp"
#include "io/session_chapters.hpp"
#include "lfs/training/vram_ledger.hpp"
#include "training/auto_schedule_policy.hpp"
#include "training/training_cropbox_mask.hpp"
#if LFS_BUILD_TRAINER
#include "training/trainer.hpp"
#endif
#include <condition_variable>
namespace lfs::training {
    class Trainer;
}
#include "core/training_state.hpp"
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string_view>
#include <thread>
#include <typeindex>
#include <utility>
#include <vector>

namespace lfs::core {
    class Scene;
}

class TrainingSceneInitConcurrencyTest;
class TrainingManagerCapacityTest;

namespace lfs::vis {

    namespace training_memory_detail {
        using ClearTrainerTrimHook = void (*)() noexcept;
        LFS_VIS_API void setClearTrainerTrimHookForTesting(ClearTrainerTrimHook hook) noexcept;
        LFS_VIS_API void shutdownHeapTrimWorker() noexcept;
    } // namespace training_memory_detail

    // Forward declarations
    class VisualizerImpl;
    struct PreparedTrainingReset;
    class ParameterManager;
    class GraphicsExternalTensorStorage;
    class VisualizerImplResetTest_ForceExitWhileStoppingArmsWatcher_Test;
    class VisualizerImplResetTest_NewProjectWhileCompletionPendingStillErrors_Test;
    class VisualizerImplResetTest_SaveWhilePausedTrainingRoutesThroughLiveTrainer_Test;
    class VisualizerImplResetTest_SaveWhileStoppingStillBlocksUntilSnapshotPublished_Test;
    class VisualizerImplResetTest_SaveAsWhilePausedTrainingRoutesThroughLiveTrainer_Test;
    class VisualizerImplResetTest_AsyncPausedExplicitPreparationAdoptsItsSnapshot_Test;
    class VisualizerImplResetTest_FirstTrainingProgressTracksSessionTransitions_Test;
    class VisualizerImplResetTest_EditModeDepthBoxWorksAfterSelectWasRequestedDuringTraining_Test;

    class LFS_VIS_API TrainerManager {
        friend class VisualizerImplResetTest_AsyncPausedExplicitPreparationAdoptsItsSnapshot_Test;
        friend class VisualizerImplResetTest_FirstTrainingProgressTracksSessionTransitions_Test;
        friend class VisualizerImplResetTest_EditModeDepthBoxWorksAfterSelectWasRequestedDuringTraining_Test;

    public:
        // Legacy State enum for backwards compatibility
        // Use TrainingState from training_state.hpp for new code
        using State = TrainingState;

        TrainerManager();
        ~TrainerManager();

        // Delete copy operations
        TrainerManager(const TrainerManager&) = delete;
        TrainerManager& operator=(const TrainerManager&) = delete;

        // Allow move operations
        TrainerManager(TrainerManager&&) = default;
        TrainerManager& operator=(TrainerManager&&) = default;

        // Setup and teardown
#if LFS_BUILD_TRAINER
        void setTrainer(std::unique_ptr<lfs::training::Trainer> trainer);
        void setTrainerFromCheckpoint(std::shared_ptr<lfs::training::Trainer> trainer, int checkpoint_iteration);
#endif
        [[nodiscard]] bool clearTrainer();
        [[nodiscard]] std::shared_ptr<lfs::training::Trainer> retainTrainerForProjectWrite() const;
        // No value when the current trainer has no scene source it can reset in place.
        [[nodiscard]] std::optional<bool> resetFromCurrentDataset(const core::param::TrainingParameters& params, PreparedTrainingReset& reset);
        bool hasTrainer() const;
        [[nodiscard]] bool isTemporalTraining() const;
        [[nodiscard]] std::uint64_t trainerGeneration() const {
            return trainer_generation_.load(std::memory_order_acquire);
        }
        [[nodiscard]] bool isDatasetEditable() const;
        [[nodiscard]] bool canChangeStrategy(std::string_view strategy) const;
        [[nodiscard]] bool rejectsIterationLimit(std::size_t iterations) const;
        [[nodiscard]] std::string validateTemporalOptimizationEdit(const core::param::OptimizationParameters& candidate) const;
        [[nodiscard]] bool isFixedTemporalProperty(std::string_view property) const;
        [[nodiscard]] bool canChangeProperty(const core::prop::PropertyMeta& meta,
                                             const std::any& current_value,
                                             const std::any& new_value) const;

        // Link to viewer for notifications
        void setViewer(VisualizerImpl* viewer) { viewer_ = viewer; }

        // Link to scene for data access (Scene-based trainer mode)
        void setScene(core::Scene* scene) { scene_ = scene; }
        // Publishes the training crop box to the trainer from the thread that owns the scene.
        void syncCropBox();
        // With "Crop to ROI at end" on, the training crop box that exports of the training model are cropped to.
        // Read on the thread that owns the scene.
        [[nodiscard]] std::optional<lfs::training::TrainingCropBoxGeometry> exportCropBox() const;
        [[nodiscard]] const core::Scene* getScene() const { return scene_; }

        // Training control
        using EvaluationWeightsPreparer =
            std::function<std::optional<core::nn::WeightFile>(bool allow_download)>;

        void set_evaluation_weights_preparer(EvaluationWeightsPreparer preparer) {
            evaluation_weights_preparer_ = std::move(preparer);
        }

        bool startTraining();
        [[nodiscard]] lfs::Status
        preflightStartParameters();
        [[nodiscard]] lfs::Error
        rejectStart(std::string message, lfs::ErrorCode code);
        [[nodiscard]] lfs::Result<void> preflightFreshStart();
        // Wait for the off-thread initialization phase. Callers must not be the
        // viewer thread; the GUI start path intentionally returns in Starting.
        [[nodiscard]] lfs::Result<void> waitForInitialization();
        void beginTrainingStartPreparation();
        void finishTrainingStartPreparation(std::optional<lfs::Error> error = std::nullopt);
        void pauseTraining();
        lfs::Status resumeTraining();
        void stopTraining();
        bool requestSaveProject();
        // Suppress the completion notification modal for the next TrainingCompleted
        // dispatch (stop initiated by New Project / app close / reset, issue #1604).
        void suppressCompletionNotification() { suppress_completion_notification_.store(true, std::memory_order_relaxed); }

        // Temporary pause for short synchronization-sensitive operations; does not change UI state.
        void pauseTrainingTemporary();
        void resumeTrainingTemporary();

        // State machine access
        [[nodiscard]] const TrainingStateMachine& getStateMachine() const { return state_machine_; }
        [[nodiscard]] bool canPerform(TrainingAction action) const;
        [[nodiscard]] std::string_view getActionBlockedReason(TrainingAction action) const;
        [[nodiscard]] std::string_view getResourceBlockedReason(TrainingAction action) const;

        using AutoScheduleResult = AutoSchedulePolicy::Result;
        using PreparedAutoSchedule = AutoSchedulePolicy::Prepared;
        [[nodiscard]] AutoScheduleResult reconcileTrainingSchedule(bool surface_failure = true);
        [[nodiscard]] PreparedAutoSchedule prepareTrainingScheduleForMask(
            std::span<const core::Scene::CameraTrainingFlag> mask, bool mask_will_change);
        [[nodiscard]] AutoScheduleResult commitPreparedTrainingSchedule(PreparedAutoSchedule prepared);
        void requestAutoScheduleReconciliation(bool defer = false);
        [[nodiscard]] bool autoScheduleLocked() const { return auto_schedule_policy_.locked(); }
        [[nodiscard]] bool autoScheduleStaticManualOverride() const {
            return auto_schedule_policy_.staticManualOverride();
        }
        [[nodiscard]] std::string autoScheduleUnresolvedError() const;
        [[nodiscard]] std::uint64_t autoScheduleGeneration() const {
            return auto_schedule_policy_.generation();
        }
        [[nodiscard]] AutoScheduleResult setAutoScheduleLocked(bool locked, bool resume_manual = false);
        [[nodiscard]] bool restoreAutoScheduleLocked(bool locked);
        [[nodiscard]] AutoScheduleResult clearAutoScheduleManualOverrideAndReconcile();
        [[nodiscard]] AutoScheduleResult applyLegacyAutoScaleSteps(size_t image_count, bool resume_manual = false);
        void syncAutoScheduleMarkerToCurrentScene();
        void markAutoScheduleStaticManualOverride();
        // A Reset of a stored static project keeps the saved schedule when it differs
        // from the automatic one. Call after the trainer binds its dataset and before
        // deferred Ready publication reconciles the schedule.
        void preserveStaticScheduleOnReset();
        void clearAutoScheduleSession();

        class AutoScheduleSuspension {
        public:
            AutoScheduleSuspension() = default;
            explicit AutoScheduleSuspension(TrainerManager& manager, bool defer_ready_publication = false);
            AutoScheduleSuspension(const AutoScheduleSuspension&) = delete;
            AutoScheduleSuspension& operator=(const AutoScheduleSuspension&) = delete;
            AutoScheduleSuspension(AutoScheduleSuspension&& other) noexcept;
            AutoScheduleSuspension& operator=(AutoScheduleSuspension&& other) noexcept;
            ~AutoScheduleSuspension();

        private:
            TrainerManager* manager_ = nullptr;
            bool defer_ready_publication_ = false;
        };

        [[nodiscard]] AutoScheduleSuspension suspendAutoScheduleReconciliation(
            bool defer_ready_publication = false);

        // State queries (delegate to the state machine). getState() overlays
        // a stored, not-yet-hydrated project session as Paused or Finished.
        [[nodiscard]] TrainingState getState() const;
        [[nodiscard]] bool isRunning() const { return state_machine_.isInState(TrainingState::Running); }
        [[nodiscard]] bool isPaused() const { return state_machine_.isInState(TrainingState::Paused); }
        [[nodiscard]] bool isFinished() const { return state_machine_.isInState(TrainingState::Finished); }
        [[nodiscard]] bool isTrainingActive() const { return state_machine_.isActive(); }
        // Whether the training loop may still change the model: running, or paused or stopping before the
        // loop has reached the iteration boundary where it honours the request.
        [[nodiscard]] bool isModelChanging() const;
        [[nodiscard]] bool canStart() const { return canPerform(TrainingAction::Start); }
        [[nodiscard]] bool canPause() const { return canPerform(TrainingAction::Pause); }
        [[nodiscard]] bool canResume() const { return canPerform(TrainingAction::Resume); }
        [[nodiscard]] bool canStop() const { return canPerform(TrainingAction::Stop); }
        [[nodiscard]] bool canReset() const { return canPerform(TrainingAction::Reset); }
        [[nodiscard]] bool isCompletionPending() const {
            return completion_pending_.load(std::memory_order_acquire);
        }
        // True while a training completion is pending (running or paused
        // mid-run). The reaper steals training_thread_ immediately, so
        // joinable() is not the live-worker signal. Checkpoint-installed
        // paused trainers have no worker and report false.
        [[nodiscard]] bool hasLiveTrainingThread() const;
        [[nodiscard]] bool isPublishingFinalSnapshot() const {
            return isCompletionPending() && !isTrainingActive();
        }
        [[nodiscard]] bool isPausedAtCheckpointBaseline() const;
        // A stored checkpoint paused before any step ran here: hydrated at its baseline, or
        // presented without a trainer. Releasing it needs no stop.
        [[nodiscard]] bool isPausedBeforeFirstStep() const {
            return isPausedAtCheckpointBaseline() || (!trainer_ && isPaused());
        }
        [[nodiscard]] std::optional<int> checkpointBaselineIteration() const {
            return checkpoint_baseline_iteration_;
        }

        // Progress information - directly query trainer
        [[nodiscard]] bool isWaitingForFirstTrainingProgress() const;
        int getCurrentIteration() const;
        float getCurrentLoss() const;
        int getTotalIterations() const;
        int getNumSplats() const;
        int getMaxGaussians() const;
        // VRAM densification can still grow into, while a trainer runs.
        std::optional<lfs::training::DensificationVramRoom> getDensificationVramRoom() const;
        std::vector<size_t> getSaveSteps() const;
        void setSaveSteps(std::vector<size_t> save_steps);
        const char* getStrategyType() const;
        bool isGutEnabled() const;

        // Time tracking
        float getElapsedSeconds() const;
        float getEstimatedRemainingSeconds() const;

        // Loss buffer management (this needs to be stored)
        std::deque<float> getLossBuffer() const;
        void updateLoss(float loss);

        // PSNR buffer management
        struct EvaluationMetricsSnapshot {
            int iteration = 0;
            float psnr = 0.0f;
            float ssim = 0.0f;
            std::optional<float> lpips;
        };

        std::deque<float> getPSNRBuffer() const;
        void updatePSNR(float psnr);
        void updateEvaluationMetrics(int iteration, float psnr, float ssim, std::optional<float> lpips);
        std::optional<EvaluationMetricsSnapshot> getLastEvaluationMetrics() const;
        void clearEvaluationMetrics();
        [[nodiscard]] lfs::io::project::MetricsChapter
        captureProjectMetrics() const;
        void restoreProjectMetrics(
            const lfs::io::project::MetricsChapter& metrics);
        void clearRestoredProjectMetrics();
        // Loss and evaluation history belong to the run that recorded them.
        void clearMetricHistory();
        void publishStoredSessionPresentation();

        // Access to trainer (for rendering, etc.)
#if LFS_BUILD_TRAINER
        lfs::training::Trainer* getTrainer() { return trainer_.get(); }
        const lfs::training::Trainer* getTrainer() const { return trainer_.get(); }
#else
        constexpr lfs::training::Trainer* getTrainer() { return nullptr; }
        constexpr const lfs::training::Trainer* getTrainer() const { return nullptr; }
#endif

        // Splat exportable storage — populated when training starts with a viewer
        // active. The viewer's vksplat renderer imports the same physical block
        // for zero-copy interop. nullptr if running headless or fallback.
        const lfs::core::SplatExportableStorage* splatExportableStorage() const {
            return splat_storage_.has_value() ? &*splat_storage_ : nullptr;
        }

        // Wait for training to complete (blocking)
        [[nodiscard]] bool waitForCompletion();

        // Get last error message
        const std::string& getLastError() const { return last_error_; }

        // Most recent training failure as a typed error. During an
        // active run this may briefly differ from the legacy getLastError()
        // string, which keeps its exact current lifecycle for the deprecation
        // window.
        [[nodiscard]] std::optional<lfs::Error> lastTrainingError() const {
            return last_training_error_.get();
        }

        // Camera access
        std::expected<lfs::training::CameraMetricsSnapshot, std::string> computeCameraMetricsForCameraId(
            int camera_id,
            bool include_ssim,
            const lfs::training::CameraMetricsAppearanceConfig& appearance) const;
        [[nodiscard]] bool hasInitializedTrainer() const;
        // True for the whole life of a trainer that was initialized with pose refinement.
        // Later edits of the parameter do not stop the refinement from moving cameras.
        [[nodiscard]] bool isPoseOptimizationActive() const noexcept {
            return active_run_pose_opt_.load(std::memory_order_acquire);
        }

        // Pending parameters (editable in Ready state, applied on start)
        lfs::core::param::OptimizationParameters& getEditableOptParams() { return pending_opt_params_; }
        const lfs::core::param::OptimizationParameters& getEditableOptParams() const { return pending_opt_params_; }
        lfs::core::param::DatasetConfig& getEditableDatasetParams();
        const lfs::core::param::DatasetConfig& getEditableDatasetParams() const;
        [[nodiscard]] lfs::core::param::TrainingParameters getEditableTrainingParams(
            const ParameterManager& parameter_manager) const;
        [[nodiscard]] lfs::core::param::TrainingParameters pendingTrainingParams(const lfs::core::param::TrainingParameters& previous_params) const;
        // Empty when the parameters were applied, else why they were refused.
        [[nodiscard]] std::string applyPendingParams();

    private:
        // Rejection message when the training model node streams its splats.
        [[nodiscard]] std::optional<std::string> streamedTrainingModelReason() const;

        [[nodiscard]] AutoScheduleResult executeAutoSchedule(
            ParameterManager& parameters,
            const AutoSchedulePolicy::PrepareOptions& options);
        friend class SceneManager;
        struct PreparedTrainer {
            explicit PreparedTrainer(std::shared_ptr<lfs::training::Trainer> replacement);
            std::shared_ptr<lfs::training::Trainer> trainer;
            core::param::OptimizationParameters optimization;
            core::param::DatasetConfig dataset;
            bool default_mask = false;
            bool default_mask_from_camera_masks = false;
            PreparedTrainingReset* reset = nullptr;
            void bindParameters() const;
        };
        [[nodiscard]] bool retireTrainer(PreparedTrainer* replacement, bool restore_training_poses = false);
        void installTrainer(PreparedTrainer prepared);
        void notifyUnusedCameraMasks();
        void notifySkysphereNotice();

        struct TrainingCompletionData {
            int iteration = 0;
            float final_loss = 0.0f;
            float elapsed_seconds = 0.0f;
            bool success = false;
            bool user_stopped = false;
            bool resource_exhausted = false;
            FinishReason reason = FinishReason::None;
            std::optional<std::string> error;
            std::optional<lfs::Error> typed_error;
        };

        friend class VisualizerImplResetTest_ForceExitWhileStoppingArmsWatcher_Test;
        friend class VisualizerImplResetTest_NewProjectWhileCompletionPendingStillErrors_Test;
        friend class VisualizerImplResetTest_SaveWhilePausedTrainingRoutesThroughLiveTrainer_Test;
        friend class VisualizerImplResetTest_SaveWhileStoppingStillBlocksUntilSnapshotPublished_Test;
        friend class VisualizerImplResetTest_SaveAsWhilePausedTrainingRoutesThroughLiveTrainer_Test;
        friend class ::TrainingSceneInitConcurrencyTest;
        friend class ::TrainingManagerCapacityTest;

        // Training initialization and execution thread functions
        void trainingInitializationThreadFunc(std::stop_token stop_token);
        void trainingThreadFunc(std::stop_token stop_token);
        // After a completed run, on the training thread, with the viewer keeping the main splat.
        [[nodiscard]] lfs::Status refitSessionColors(std::stop_token stop_token);
        [[nodiscard]] lfs::Result<void>
        initializeTrainingOnWorker(std::stop_token stop_token);
        void runOnSceneOwnerThread(std::function<void()> run, std::function<void()> cancel);
        void launchTrainingThread();
        void completionReaperLoop(std::stop_token stop_token);
        void finishTrainingThreadJoin();
        void dispatchTrainingPaused(int iteration);
        void dispatchTrainingCompleted(TrainingCompletionData completion);
        // State management
        void handleTrainingComplete(bool success, const std::string& error = "",
                                    bool resource_exhausted = false,
                                    const std::optional<lfs::Error>& typed_error = std::nullopt);
        void setupEventHandlers();
        void setupStateMachineCallbacks();
        [[nodiscard]] AutoSchedulePolicy::PrepareOptions autoSchedulePrepareOptions(
            std::span<const core::Scene::CameraTrainingFlag> mask, bool mask_will_change,
            bool resume_manual = false, bool force = false) const;
        void finishAutoScheduleSuspension(bool defer_ready_publication);
        void finalizeReadyPublication();
        void publishReadySchedulePresentation();
        void publishAutoScheduleResult(const AutoScheduleResult& result, bool surface_failure);
        [[nodiscard]] bool currentManualScheduleValid() const;
        bool revalidateObsoleteAutoScheduleError();

        struct PendingFreshStartSnapshot {
            lfs::core::param::TrainingParameters params;
            std::vector<std::shared_ptr<core::Camera>> eligible_cameras;
            bool refresh_evaluation_split = false;
        };
        [[nodiscard]] lfs::Result<PendingFreshStartSnapshot> validateAndCaptureFreshStart();
        [[nodiscard]] lfs::Result<void> validateFreshStartSnapshot(
            const PendingFreshStartSnapshot& snapshot) const;
        [[nodiscard]] std::optional<int> pendingFreshStartTotalIterations() const;

        [[nodiscard]] lfs::Result<lfs::core::SplatTensorAllocator> createTrainingSplatTensorAllocator(
            const lfs::core::param::TrainingParameters& params,
            std::size_t min_capacity);
        [[nodiscard]] static std::size_t initialSplatLiveEstimate(
            const lfs::core::param::TrainingParameters& params,
            std::size_t min_capacity) noexcept;

        // Install densify-time grow/rebind hook on the training model.
        void installExportableCapacityEnsure(lfs::core::SplatData& model);
        // Install densify barrier on the live trainer (no-op
        // when there is no exportable block / no trainer).
        void installExportableDensifyBarrier();
        // Body of the capacity-ensure hook (member so rebind cannot destroy the
        // running std::function target mid-call).
        [[nodiscard]] bool growExportableForDensify(std::size_t needed_rows);

        [[nodiscard]] bool beginExportableDensifyBarrier();
        [[nodiscard]] bool endExportableDensifyBarrier();

        // Member variables
#if LFS_BUILD_TRAINER
        std::shared_ptr<lfs::training::Trainer> trainer_;
        struct ResetSeed;
        std::unique_ptr<ResetSeed> reset_seed_;
#else
        static constexpr lfs::training::Trainer* trainer_ = nullptr;
#endif
        EvaluationWeightsPreparer evaluation_weights_preparer_;
        std::unique_ptr<std::jthread> initialization_thread_;
        std::unique_ptr<std::jthread> training_thread_;
        std::optional<std::stop_source> training_stop_source_;
        std::mutex training_thread_mutex_;
        std::condition_variable training_thread_cv_;
        bool initialization_thread_done_ = true;
        std::mutex initialization_mutex_;
        std::condition_variable initialization_cv_;
        bool initialization_complete_ = true;
        bool training_preparation_pending_ = false;
        std::optional<lfs::Error> initialization_error_;
        std::mutex initialization_gate_mutex_;
        std::condition_variable initialization_gate_cv_;
        bool initialization_gate_open_ = true;
        bool initialization_main_step_failed_ = false;
        std::atomic<bool> initialization_pause_requested_{false};
        std::jthread completion_reaper_;
        // Handlers capture this, so the destructor removes them from the process-wide bridge.
        std::vector<std::pair<std::type_index, lfs::event::HandlerId>> event_handlers_;
        VisualizerImpl* viewer_ = nullptr;
        core::Scene* scene_ = nullptr;
        std::function<bool(std::function<void()>, std::function<void()>)> test_scene_owner_poster_;
        std::optional<lfs::core::SplatExportableStorage> splat_storage_;
        std::shared_ptr<GraphicsExternalTensorStorage> splat_interop_parent_;
        lfs::core::SplatTensorAllocator splat_interop_allocator_;
        // Nesting depth for densify-window Vulkan exclusion.
        int exportable_densify_barrier_depth_ = 0;

        // State machine (single source of truth for state)
        TrainingStateMachine state_machine_;
        AutoSchedulePolicy auto_schedule_policy_;
        std::uint32_t ready_publication_defer_depth_ = 0;
        bool deferred_ready_publication_ = false;
        bool finalizing_ready_publication_ = false;
        mutable std::mutex pending_fresh_start_mutex_;
        std::optional<PendingFreshStartSnapshot> pending_fresh_start_;
        std::string last_error_;
        core::ErrorLatch last_training_error_;
        mutable std::mutex state_mutex_;
        mutable std::mutex trainer_lifetime_mutex_;
        std::atomic<std::uint64_t> trainer_generation_{0};
        std::atomic<bool> active_run_pose_opt_{false};

        // Synchronization
        std::condition_variable completion_cv_;
        std::mutex completion_mutex_;
        bool training_joined_ = true;
        std::optional<TrainingCompletionData> pending_completion_;
        std::atomic<bool> completion_pending_{false};
        std::atomic<bool> suppress_completion_notification_{false};

        static constexpr int COMPLETION_TIMEOUT_SEC = 30;
        static constexpr int MAX_LOSS_POINTS = 200;
        std::deque<float> loss_buffer_;
        mutable std::mutex loss_buffer_mutex_;
        static constexpr int MAX_PSNR_POINTS = 200;
        std::deque<float> psnr_buffer_;
        mutable std::mutex psnr_buffer_mutex_;
        std::mutex temporary_pause_mutex_;
        std::uint32_t temporary_pause_depth_ = 0;
        bool temporary_pause_initially_paused_ = false;
        bool temporary_pause_resume_in_flight_ = false;
        std::optional<EvaluationMetricsSnapshot> last_eval_metrics_;
        std::vector<EvaluationMetricsSnapshot>
            evaluation_history_;
        mutable std::mutex eval_metrics_mutex_;

        // Training time tracking
        std::chrono::steady_clock::time_point training_start_time_;
        std::chrono::steady_clock::duration accumulated_training_time_{0};

        lfs::core::param::OptimizationParameters pending_opt_params_;
        lfs::core::param::DatasetConfig pending_dataset_params_;
        std::optional<int> checkpoint_baseline_iteration_;
        std::optional<std::chrono::steady_clock::duration>
            restored_accumulated_training_time_;
        std::optional<lfs::io::project::TrainingFinishReason>
            restored_finish_reason_;
        // Frozen at Start so worker-side application cannot observe a newer
        // ParameterManager state than the one synchronously validated.
        std::optional<lfs::core::param::TrainingParameters>
            start_params_candidate_;
        bool restored_finish_published_ = false;
        bool stored_session_presentation_active_ = false;
        bool stored_session_presentation_completed_ = false;
        bool stored_session_presentation_gut_ = false;
        int stored_session_presentation_iteration_ = 0;
        int stored_session_presentation_max_iterations_ = 0;
        int stored_session_presentation_max_cap_ = 0;
        std::string stored_session_presentation_strategy_;

        [[nodiscard]] FinishReason resolvedRestoredFinishReason() const;
        [[nodiscard]] lfs::core::param::TrainingParameters pendingParamsCandidate() const;
        void applyRestoredCheckpointPresentation();
        void publishRestoredTrainingStore();
        void clearStoredSessionPresentation();
    };

} // namespace lfs::vis
