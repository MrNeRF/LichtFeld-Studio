/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "camera_outlier_detector.hpp"
#include "checkpoint.hpp"
#include "components/background_sh.hpp"
#include "components/bilateral_grid.hpp"
#include "components/calibration_correction.hpp"
#include "components/camera_pose_refinement.hpp"
#include "components/capture_sessions.hpp"
#include "components/corner_wedges.hpp"
#include "components/popspa_controller.hpp"
#include "components/ppisp.hpp"
#include "components/ppisp_controller_pool.hpp"
#include "components/temporal_motion.hpp"
#include "components/temporal_motion_state.hpp"
#include "core/camera.hpp"
#include "core/error.hpp"
#include "core/event_bridge/control_boundary.hpp"
#include "core/exif.hpp"
#include "core/nn/weight_file.hpp"
#include "core/parameters.hpp"
#include "core/skybox_shell.hpp"
#include "core/temporal_splat_row.hpp"
#include "core/tensor.hpp"
#include "dataset.hpp"
#include "io/project_recovery.hpp"
#include "io/sidecar_discovery.hpp"
#include "kernels/depth_loss.hpp"
#include "kernels/gradient_residual.hpp"
#include "kernels/multiview.hpp"
#include "kernels/thin_structure.hpp"
#include "lfs/kernels/ssim.cuh"
#include "lidar_prior_projector.hpp"
#include "losses/mask_loss.hpp"
#include "losses/photometric_loss.hpp"
#include "metrics/metrics.hpp"
#include "optimizer/scheduler.hpp"
#include "progress.hpp"
#include "project_snapshot_chapters.hpp"
#include "strategies/istrategy.hpp"
#include "training_cropbox_mask.hpp"
#include "training_snapshot_service.hpp"
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <future>
#include <istream>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <stop_token>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lfs::core {
    class Scene;
}

namespace lfs::vis {
    class StoredSessionResetTest;
    struct SaveRecoveryTestAccess;
    class VisualizerImplResetTest_TrainingSnapshotCleanupTerminalizesProjectWrite_Test;
    class VisualizerImplResetTest_TrainingSnapshotPrepareFailureTerminalizesProjectWrite_Test;
    class VisualizerImplResetTest_TrainingSnapshotSupersedeTerminalizesOldAndCompletesNew_Test;
    class VisualizerImplResetTest_CloseSaveRoutesTrainingSnapshotToLiveDocument_Test;
    class VisualizerImplResetTest_TrainerOwnedSaveTargetsLiveDocumentPath_Test;
    class VisualizerImplResetTest_StartConflictSeesDiskCheckpointAfterTrainerReplacement_Test;
    class VisualizerImplResetTest_SaveAsRoutesThroughFinishedTrainer_Test;
    class VisualizerImplResetTest_SaveWhilePausedTrainingRoutesThroughLiveTrainer_Test;
    class VisualizerImplResetTest_SaveWhilePausedNoWorkerTrainerCompletes_Test;
    class VisualizerImplResetTest_SaveWhileStoppingStillBlocksUntilSnapshotPublished_Test;
    class VisualizerImplResetTest_SaveWhileTrainerWriterInFlightQueuesUntilCompletion_Test;
    class VisualizerImplResetTest_TemporaryPauseRequestIsObservedAtNextSafePoint_Test;
    class VisualizerImplResetTest_SaveAsWhilePausedTrainingRoutesThroughLiveTrainer_Test;
    class VisualizerImplResetTest_AsyncPausedExplicitPreparationAdoptsItsSnapshot_Test;
    class VisualizerImplResetTest_FirstTrainingProgressTracksSessionTransitions_Test;
    class VisualizerImplResetTest_SaveAsRoutesThroughFailedTerminalSnapshotAftermath_Test;
    class VisualizerImplResetTest_InfoSurvivesFailedTerminalSnapshotAftermath_Test;
    class VisualizerImplResetTest_AdoptCompletedTrainingSnapshotSkipsOpenWhenCountersEqual_Test;
    class VisualizerImplResetTest_AdoptedStepBoundaryPublishRebasesAutosaveBase_Test;
    class VisualizerImplResetTest_LightAutosaveRebasesWhenSnapshotCountersMissNewMaster_Test;
    class VisualizerImplResetTest_ExplicitSaveAfterUnadoptedTrainerAppendUsesCurrentHead_Test;
    class VisualizerImplResetTest_ExplicitSaveAfterTrainerRewriteUsesCurrentHead_Test;
    class VisualizerImplResetTest_UntitledTrainerRewriteAdoptThenSaveAsUsesCurrentHead_Test;
    class VisualizerImplResetTest_EditModeSaveRetainsUnboundCheckpointHistory_Test;
    class VisualizerImplResetTest_UntitledTrainingSnapshotAdoptionRegistersProjectInMru_Test;
    class VisualizerImplResetTest_SaveAsAfterAutoCreatedTrainingKeepsOriginalAndCheckpoint_Test;
    class VisualizerImplResetTest_FreshTrainingStartSaveAsDropsCheckpointHistory_Test;
    class VisualizerImplResetTest_FailedFreshTrainingStartSaveAsPreservesSourceHistory_Test;
    class VisualizerImplResetTest_CompletedAutoCreatedTrainingSavesRealMasterOnClose_Test;
    class VisualizerImplResetTest_SaveAsAfterUntitledTrainingRoutesThroughFinishedTrainer_Test;
    class VisualizerImplResetTest_StandaloneCheckpointFirstBindingRetriesAfterWriterLockFailure_Test;
    class VisualizerImplResetTest_FinishedTrainingStartReportsOverwriteConflict_Test;
} // namespace lfs::vis

namespace lfs::vis::project {
    class ProjectLifecycle;
}

namespace lfs::training::kernels {
    struct CameraLossRecord;
}

namespace lfs::training {
    class AdamOptimizer;
    struct TrainerBilateralGridTestAccess;
    struct TrainerHoldoutAppearanceTestAccess;
    struct TrainerRetryTestAccess;
    struct TrainerCropboxMaskTestAccess;
    struct PPISPFileMetadata;

    // With --undistort: replaces each camera of `cameras` that is trained through pinhole views by its views.
    // `legacy_uids`, if given, receives for every view whose id changed the id earlier versions gave it
    // (largest scene uid + 1 + 6 * photograph uid + view), by which their checkpoints index per-camera state.
    lfs::Status expand_camera_views(const lfs::core::Scene& scene,
                                    std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
                                    std::unordered_map<int, int>* legacy_uids = nullptr);

    // One instance per export. The prediction and appearance-mode decisions are
    // snapshotted on band 0 and shared by every full-width band.
    struct PPISPExport {
        lfs::core::Tensor thumbnail_chw;
        int thumbnail_stride = 1;
        lfs::core::Tensor prediction;
        bool snapshot_initialized = false;
        bool ppisp_active = false;
        bool use_controller = false;
        bool combined_exposure = false;
        bool use_grid = false;
    };

    struct PPISPViewportOverrides {
        // Exposure
        float exposure_offset = 0.0f;

        // Vignetting
        bool vignette_enabled = true;
        float vignette_strength = 1.0f;

        // Color correction
        float wb_temperature = 0.0f;
        float wb_tint = 0.0f;
        float color_red_x = 0.0f;
        float color_red_y = 0.0f;
        float color_green_x = 0.0f;
        float color_green_y = 0.0f;
        float color_blue_x = 0.0f;
        float color_blue_y = 0.0f;

        // CRF
        float gamma_multiplier = 1.0f;
        float gamma_red = 0.0f;
        float gamma_green = 0.0f;
        float gamma_blue = 0.0f;
        float crf_toe = 0.0f;
        float crf_shoulder = 0.0f;

        [[nodiscard]] bool isIdentity() const {
            return exposure_offset == 0.0f && vignette_enabled && vignette_strength == 1.0f &&
                   wb_temperature == 0.0f && wb_tint == 0.0f && color_red_x == 0.0f && color_red_y == 0.0f &&
                   color_green_x == 0.0f && color_green_y == 0.0f && color_blue_x == 0.0f && color_blue_y == 0.0f &&
                   gamma_multiplier == 1.0f && gamma_red == 0.0f && gamma_green == 0.0f && gamma_blue == 0.0f &&
                   crf_toe == 0.0f && crf_shoulder == 0.0f;
        }
    };

    class Trainer {
    public:
        struct GTLoadConfigSnapshot {
            int resize_factor = 1;
            int max_width = 0;
            bool undistort = false;
            bool dataset_loaded = false;
            std::shared_ptr<const lfs::io::video::CubeLut> input_lut; // as resolved for the loaded dataset
        };

        struct CameraMetricsAppearanceConfig {
            bool enabled = false;
            PPISPViewportOverrides overrides{};
            bool use_controller = true;
        };

        struct CameraMetricsSnapshot {
            float psnr = 0.0f;
            std::optional<float> ssim;
            bool used_mask = false;
        };

        struct CameraMetricsInputCacheEntry {
            struct MaskFileStamp {
                bool exists = false;
                std::uintmax_t size = 0;
                std::int64_t mtime_ticks = 0;
                bool operator==(const MaskFileStamp&) const = default;
            };
            int camera_uid = -1;
            std::filesystem::path image_path;
            std::filesystem::path mask_path;
            std::vector<std::filesystem::path> extra_mask_paths;
            std::vector<MaskFileStamp> mask_file_stamps;
            std::uint64_t mask_revision = 0;
            GTLoadConfigSnapshot gt_config{};
            int mask_mode = 0;
            bool use_alpha_as_mask = false;
            bool invert_masks = false;
            float mask_threshold = 0.0f;
            bool undistort_prepared = false;
            int eval_space = 0;
            int eval_bit_depth = 0;
            std::array<float, 3> bg_color{};
            EvaluationViewInputs inputs;
            std::uint64_t last_used = 0;
        };

        static constexpr const char* kTerminalSaveOperation = "project.terminal_save";
        struct ScheduledSaveFailure {
            std::uint64_t request_id;
            int iteration;
            std::filesystem::path destination;
            lfs::Error error;
        };
        [[nodiscard]] std::optional<ScheduledSaveFailure> take_scheduled_save_failure();

        struct ProjectSnapshotRuntimeMetrics {
            TrainingSnapshotServiceMetrics capture;
            std::filesystem::path last_path;
            std::string last_writer_error;
            std::optional<lfs::Error> last_writer_typed_error;
            double pre_snapshot_step_mean_ms = 0.0;
            double post_resume_step_mean_ms = 0.0;
            double post_resume_step_regression_percent = 0.0;
            int pre_snapshot_step_first_iteration = 0;
            int pre_snapshot_step_last_iteration = 0;
            std::size_t pre_snapshot_step_samples = 0;
            int post_resume_step_first_iteration = 0;
            int post_resume_step_last_iteration = 0;
            std::size_t post_resume_step_samples = 0;
            bool step_regression_gate_evaluated = false;
            bool step_regression_within_gate = false;
            bool writer_in_flight = false;
            bool writer_failed_before_publish = false;
            bool request_pending = false;
            std::uint64_t
                last_completed_request_id = 0;
            std::uint64_t
                last_failed_request_id = 0;
            std::uint64_t
                last_autosave_sequence = 0;
            bool last_completed_was_autosave =
                false;
        };

        enum class ProjectSnapshotWriteKind {
            Explicit,
            Autosave,
        };
        /**
         * @brief Constructor - takes Scene reference (Scene owns all data)
         *
         * Scene provides:
         * - Training model via getTrainingModel() (SplatData)
         * - Cameras via getAllCameras() (from CAMERA nodes)
         */
        Trainer(lfs::core::Scene& scene);

        // Delete copy operations
        Trainer(const Trainer&) = delete;

        Trainer& operator=(const Trainer&) = delete;

        // Allow move operations
        Trainer(Trainer&&) = default;

        Trainer& operator=(Trainer&&) = default;

        ~Trainer();

        struct TemporalInitialization {
            std::span<const TemporalMotion> motion;
        };

        // Initialize trainer - must be called before training
        std::expected<void, std::string> initialize(
            const lfs::core::param::TrainingParameters& params,
            std::vector<std::shared_ptr<core::Camera>> capture_cameras = {},
            std::optional<TemporalInitialization> temporal = std::nullopt,
            bool defer_initial_publication = false);

        // A staged checkpoint keeps the model and camera objects when the
        // graph is transferred to the live scene. A trainer not yet initialized
        // only moves its scene binding.
        void adoptRestoredScene(lfs::core::Scene& scene);
        void publishInitialTrainingState(bool reporting_best_effort = false);

        [[nodiscard]] std::optional<core::TemporalSplatTimeRange> temporal_observation_range() const { return temporal_range_; }

        // Check if trainer is initialized
        bool isInitialized() const { return initialized_.load(); }
        // The leading rows of the model that are its noise infill, cached for the row count the UI polls.
        std::size_t noise_infill_row_count() const { return noise_infill_row_count_.load(std::memory_order_relaxed); }

        // Main training method with stop token support
        [[nodiscard]] lfs::Status train(std::stop_token stop_token = {});

        // Scores the model at the current iteration and writes the report; nothing is trained or saved.
        [[nodiscard]] lfs::Status evaluate_current_model();

        // Control methods for GUI interaction
        void request_pause() { pause_requested_ = true; }
        void request_resume() { pause_requested_ = false; }
        [[nodiscard]] std::uint64_t
        request_project_save(
            std::filesystem::path path = {},
            std::vector<std::byte> preview_png = {},
            std::optional<ProjectSnapshotDocumentContext>
                document_context = std::nullopt);
        // Queue helper used by request-machinery tests. Production training
        // autosave is light-only (ProjectLifecycle::startAutosave) and must
        // never reach GPU checkpoint capture; consume/prepare fail closed.
        [[nodiscard]] std::uint64_t
        request_project_autosave(
            std::filesystem::path master_path,
            lfs::core::Uuid
                base_explicit_commit_uuid,
            std::uint64_t autosave_sequence,
            std::optional<
                ProjectSnapshotDocumentContext>
                document_context =
                    std::nullopt);
        void cancel_project_snapshot_request(
            std::uint64_t request_id,
            const lfs::Error& reason);
        void set_recovery_session(
            lfs::io::project::RecoverySession session) {
            recovery_session_.emplace(
                std::move(session));
        }
        void request_stop() { stop_requested_ = true; }

        bool is_paused() const { return is_paused_.load(); }
        bool is_running() const { return is_running_.load(); }
        bool has_stopped() const { return stop_requested_.load(); }
        bool is_saving_model() const { return saving_model_.load(std::memory_order_acquire); }

        // Set Python script paths to execute once before training; scripts register per-iteration callbacks.
        void set_python_scripts(std::vector<std::filesystem::path> scripts) {
            python_scripts_ = std::move(scripts);
        }

        // The photos' capture days, neediest first by each day's mean latest training loss.
        [[nodiscard]] std::vector<CaptureSession> capture_sessions() const;
        // The scores of the run's latest completed evaluation, each held-out view's among them.
        [[nodiscard]] const std::optional<EvalMetrics>& latest_evaluation() const { return latest_evaluation_; }

        // Get current training state
        struct TemporalFrameProgress {
            int index;
            int total;
        };
        bool isTemporalTraining() const {
            std::lock_guard lock(params_mutex_);
            return params_.temporal_training;
        }
        // Called on the trainer thread at the reporting or post-step boundary.
        std::optional<core::TemporalFrameSample> currentTemporalSample() const {
            if (!temporal_range_)
                return std::nullopt;
            const auto frame = activeTemporalFrame();
            if (frame.index == 0)
                return std::nullopt;
            return core::TemporalFrameSample{frame.index, frame.total, activeTemporalSeconds()};
        }
        double activeTemporalSeconds() const { return active_temporal_seconds_.load(std::memory_order_relaxed); }
        TemporalFrameProgress activeTemporalFrame() const { return active_temporal_frame_.load(std::memory_order_relaxed); }
        int get_current_iteration() const { return current_iteration_.load(); }
        [[nodiscard]] bool hasCompletedFirstTrainingStep() const noexcept;
        void resetFirstTrainingStep() noexcept {
            first_training_step_.store(FirstTrainingStep::NotRecorded, std::memory_order_release);
        }

        int get_progress_iteration() const {
            return is_running() ? project_snapshot_iteration() : get_current_iteration();
        }
        int get_total_iterations() const;
        [[nodiscard]] size_t get_train_dataset_size() const noexcept { return train_dataset_size_; }
        std::filesystem::path get_output_path() const { return getParams().dataset.output_path; }
        float get_current_loss() const { return current_loss_.load(); }
        bool fillCameraLossColors(const std::vector<std::shared_ptr<const lfs::core::Camera>>& cameras,
                                  std::vector<std::array<float, 3>>& colors) const;
        [[nodiscard]] std::uint64_t cameraLossColorGeneration() const;

        // just for viewer to get model
        const IStrategy& get_strategy() const { return *strategy_; }

        // Mutable access for controlled callbacks (e.g., Python control layer)
        IStrategy& get_strategy_mutable() { return *strategy_; }

        // Allow viewer to lock for rendering
        std::shared_mutex& getRenderMutex() const { return render_mutex_; }
        // Held shared by viewer/metric readers around their model read and
        // exclusive by the trainer around the non-refining in-place optimizer
        // step, so a reader can never observe a half-written model. Distinct from
        // render_mutex_ (taken only on refining/topology steps) and never held
        // across a synchronous readback, so it avoids the startup deadlock that
        // gating render_mutex_ every step would hit. The GPU edges still order the
        // actual reads/writes; this lock just makes their setup mutually
        // exclusive.
        std::shared_mutex& getModelAccessMutex() const { return model_access_mutex_; }

        // GPU-side model-read handshake. Call both under a shared lock on
        // getRenderMutex(), bracketing every GPU read of the live model enqueued
        // on reader_stream: beginModelRead orders the reads after the last
        // consistent parameter state; endModelRead records the reads so the next
        // optimizer step waits for them (GPU-side, no CPU blocking).
        std::uint64_t beginModelRead(cudaStream_t reader_stream);
        void endModelRead(cudaStream_t reader_stream);

        cudaStream_t trainingStream() const { return training_stream_; }

        // Reverse edge for the zero-copy viewport: the viewer's render-complete
        // timeline imported into CUDA, plus the latest timeline value covering
        // submits that bound live training storage. The trainer waits the value
        // on its stream before the next step's in-place writes.
        void setViewerReleaseFence(cudaExternalSemaphore_t semaphore);
        void publishViewerBorrow(uint64_t value);

        lfs::core::param::TrainingParameters getParams() const {
            std::lock_guard<std::mutex> lock(params_mutex_);
            return params_;
        }
        bool setParams(const lfs::core::param::TrainingParameters& params);

        // The viewer publishes the training crop box from the thread that owns the scene, so the
        // training thread never reads scene nodes while they are being edited. Without a
        // publisher (headless) the trainer reads the scene itself at each step.
        void setCropBoxSnapshot(std::optional<TrainingCropBoxGeometry> geometry);
        // With crop_to_cropbox on, the training crop box that exports of the trained model are cropped to.
        [[nodiscard]] std::optional<TrainingCropBoxGeometry> export_cropbox() const;
        void set_lpips_weights_preparer(std::function<std::optional<core::nn::WeightFile>()> preparer);
        void setSplatTensorAllocator(lfs::core::SplatTensorAllocator allocator) {
            splat_tensor_allocator_ = std::move(allocator);
        }

        /// densify re-encodes pad-dropped q16 into the live
        /// exportable block. TrainerManager installs begin/end that drop the
        /// Vulkan import for the exclusive densify window and re-import after
        /// commit — same exclusion principle as growExportableForDensify.
        /// Headless leaves both empty (no-op).
        void setExportableDensifyBarrier(std::function<bool()> begin,
                                         std::function<bool()> end) {
            exportable_densify_barrier_begin_ = std::move(begin);
            exportable_densify_barrier_end_ = std::move(end);
        }

        enum class ExportableDensifyBarrierBegin {
            NotInstalled,
            Acquired,
            Failed,
        };

        /// Begin densify-window Vulkan exclusion. Headless callers proceed on
        /// NotInstalled; Failed means the mutation must be aborted.
        [[nodiscard]] ExportableDensifyBarrierBegin beginExportableDensifyBarrier();
        /// Release one nesting level. A failed outermost callback is logged and
        /// stops training because the post-mutation device state is not known safe.
        [[nodiscard]] bool endExportableDensifyBarrier();

        void setOnIterationStart(std::function<void()> cb) { on_iteration_start_ = std::move(cb); }
        void setOnPaused(std::function<void(int)> cb) { on_paused_ = std::move(cb); }

        lfs::core::Scene* getScene() const { return scene_; }
        std::shared_ptr<lfs::io::PipelinedImageLoader> getActiveImageLoader() const;
        // Builds the GPU image decoders in the background so the first training batch skips their setup.
        void prewarm_image_decoders();
        void restore_camera_poses_before_reset();
        GTLoadConfigSnapshot getGTLoadConfigSnapshot() const;
        std::expected<CameraMetricsSnapshot, std::string> computeCameraMetrics(
            lfs::core::Camera& camera,
            bool include_ssim,
            CameraMetricsAppearanceConfig appearance);

        /// Apply PPISP correction to a rendered image for viewport display
        /// @param rgb rendered image [C,H,W] or [H,W,C]
        /// @param camera_uid camera UID (-1 for novel view)
        /// @param overrides user-controlled adjustments (exposure, vignette, WB, gamma)
        /// @param use_controller if true, use controller for novel views; if false, use learned params
        /// @return corrected image, or input if PPISP not enabled
        lfs::core::Tensor applyPPISPForViewport(const lfs::core::Tensor& rgb, int camera_uid,
                                                const PPISPViewportOverrides& overrides = {},
                                                bool use_controller = true, PPISPRegion region = {},
                                                PPISPExport* image_export = nullptr) const;

        /// Check if PPISP is enabled, initialized, and ready for rendering
        bool hasPPISP() const {
            const auto params = getParams();
            return ppisp_ != nullptr && params.optimization.ppisp_active() && ppisp_->isFinalized();
        }

        /// Held-out eval appearance hook is installed iff PPISP was enabled and finalized.
        [[nodiscard]] bool hasEvalAppearance() const {
            return evaluator_ && evaluator_->has_appearance();
        }

        /// Check if PPISP controller is enabled and ready for novel views
        bool hasPPISPController() const {
            const auto params = getParams();
            return ppisp_controller_pool_ != nullptr && params.optimization.ppisp_use_controller;
        }

        PPISPControllerPool* getPPISPControllerPool() const { return ppisp_controller_pool_.get(); }
        const CalibrationCorrection* getCalibrationCorrection() const { return calibration_correction_.get(); }
        enum class SkyboxState : std::uint8_t {
            Off,
            Active,
        };

        enum class SkyboxNotice : std::uint8_t {
            None,
            WeakDetectionNeutral,
        };

        // The learned skysphere of --bg-mode skysphere; null until a run uses that mode.
        const BackgroundSH* getSkybox() const { return skybox_.get(); }
        [[nodiscard]] SkyboxState skybox_state() const noexcept {
            return skybox_state_.load(std::memory_order_acquire);
        }
        [[nodiscard]] bool skybox_active() const noexcept {
            return skybox_state() == SkyboxState::Active;
        }
        [[nodiscard]] lfs::core::param::BackgroundMode effective_bg_mode(
            const lfs::core::param::OptimizationParameters& opt) const noexcept {
            if (opt.bg_mode == lfs::core::param::BackgroundMode::Skysphere &&
                lidar_enclosed_random_bg_.load(std::memory_order_acquire)) {
                return lfs::core::param::BackgroundMode::Random;
            }
            return opt.bg_mode;
        }
        [[nodiscard]] SkyboxNotice skybox_notice() const noexcept {
            return skybox_notice_.load(std::memory_order_acquire);
        }
        struct EquirectBackgroundView {
            std::filesystem::path path;
            // Yaw in degrees (viewport environment rotation convention): the startup estimate while
            // bg_equirect_auto_rotation is on and it succeeded, else bg_equirect_rotation.
            float rotation_degrees = 0.0f;
        };
        // The panorama `optimization` trains against, turned by this trainer's estimate when it was made for the same
        // image; nullopt in any other background mode.
        [[nodiscard]] std::optional<EquirectBackgroundView> equirect_background_view(
            const lfs::core::param::OptimizationParameters& optimization) const;
        [[nodiscard]] float equirect_background_rotation() const;
        // Thread-safe host snapshot of the learned skysphere coefficients for viewport rendering.
        [[nodiscard]] std::shared_ptr<const lfs::core::SkyboxSHSnapshot> skybox_snapshot() const;
        [[nodiscard]] lfs::core::SkyboxShellOptions export_shell_options() const;
        PPISP* getPPISP() const { return ppisp_.get(); }
        std::unique_ptr<PPISP> takePPISP() { return std::move(ppisp_); }
        std::unique_ptr<PPISPControllerPool> takePPISPControllerPool() { return std::move(ppisp_controller_pool_); }

        // Project persistence. Standalone LFKP files are import-only; saves
        // always publish a .licht generation.
        // Trainer-initiated project writes are off by default; the owner that
        // manages project persistence opts in per trigger. Explicit save requests
        // (request_project_save / save_project_to with a destination) are not
        // affected by this policy.
        struct TrainerProjectSavePolicy {
            bool on_completion = false;      // terminal save when training reaches its target
            bool on_stop_or_error = false;   // terminal save on user stop or training error
            bool at_step_boundaries = false; // save_steps + sparsity phase boundary
        };
        void set_trainer_project_save_policy(TrainerProjectSavePolicy policy);
        void set_project_snapshot_payload_bindings(
            lfs::io::project::ScenePayloadBindings bindings);
        [[nodiscard]] TrainerProjectSavePolicy
        trainer_project_save_policy() const;
        [[nodiscard]] std::optional<std::filesystem::path>
        bound_project_path() const;
        void set_live_project_snapshot(
            std::optional<std::filesystem::path> path,
            std::function<std::optional<
                ProjectSnapshotDocumentContext>()>
                context_provider = {},
            std::optional<std::filesystem::path> headless_source_path = std::nullopt);
        [[nodiscard]] bool can_flush_project_snapshot() const {
            return project_snapshot_service_ && strategy_ &&
                   scene_;
        }
        void restore_current_loss(const float loss) {
            current_loss_.store(loss);
        }
        std::expected<std::filesystem::path, std::string>
        save_project_to(
            const std::filesystem::path& path,
            int iteration,
            std::optional<ProjectSnapshotDocumentContext>
                document_context = std::nullopt);
        // Runs the save hooks waiting in the hook queue, and only those, in order, on this
        // thread: for where no step drains the queue. Training calls it while paused; an owner
        // that saves through the trainer while no training thread runs calls it once the save
        // settles. Call it with no lock held.
        void run_save_hooks();
        // Whether run_save_hooks() is running them now. A hook can ask for the trainer to be
        // released, and the trainer must outlive its hooks: an owner refuses then.
        [[nodiscard]] bool is_running_save_hooks() const {
            return save_hooks_running_.load(std::memory_order_acquire) > 0;
        }
        std::expected<int, std::string> load_checkpoint(const std::filesystem::path& checkpoint_path);
        CheckpointLoadResult load_checkpoint(
            std::istream& source,
            std::uint64_t source_bytes,
            std::string_view source_name = "embedded CKPT",
            lfs::core::SplatData* preloaded_model = nullptr,
            bool scene_poses_from_checkpoint = false);
        [[nodiscard]] ProjectSnapshotRuntimeMetrics
        get_project_snapshot_metrics() const;
        [[nodiscard]] std::optional<std::uint64_t>
        acknowledge_superseded_unpublished_writer_failure(
            std::uint64_t adopted_snapshots);

        // Orderly shutdown - GPU sync, wait for async saves, release resources. Idempotent.
        void shutdown();

    private:
        friend class lfs::vis::StoredSessionResetTest;
        friend struct lfs::vis::SaveRecoveryTestAccess;
        friend class lfs::vis::VisualizerImplResetTest_TrainingSnapshotCleanupTerminalizesProjectWrite_Test;
        friend class lfs::vis::VisualizerImplResetTest_TrainingSnapshotPrepareFailureTerminalizesProjectWrite_Test;
        friend class lfs::vis::VisualizerImplResetTest_TrainingSnapshotSupersedeTerminalizesOldAndCompletesNew_Test;
        friend class lfs::vis::VisualizerImplResetTest_CloseSaveRoutesTrainingSnapshotToLiveDocument_Test;
        friend class lfs::vis::VisualizerImplResetTest_TrainerOwnedSaveTargetsLiveDocumentPath_Test;
        friend class lfs::vis::VisualizerImplResetTest_StartConflictSeesDiskCheckpointAfterTrainerReplacement_Test;
        friend class lfs::vis::VisualizerImplResetTest_SaveAsRoutesThroughFinishedTrainer_Test;
        friend class lfs::vis::VisualizerImplResetTest_SaveWhilePausedTrainingRoutesThroughLiveTrainer_Test;
        friend class lfs::vis::VisualizerImplResetTest_SaveWhilePausedNoWorkerTrainerCompletes_Test;
        friend class lfs::vis::VisualizerImplResetTest_SaveWhileStoppingStillBlocksUntilSnapshotPublished_Test;
        friend class lfs::vis::VisualizerImplResetTest_SaveWhileTrainerWriterInFlightQueuesUntilCompletion_Test;
        friend class lfs::vis::VisualizerImplResetTest_TemporaryPauseRequestIsObservedAtNextSafePoint_Test;
        friend class lfs::vis::VisualizerImplResetTest_SaveAsWhilePausedTrainingRoutesThroughLiveTrainer_Test;
        friend class lfs::vis::VisualizerImplResetTest_AsyncPausedExplicitPreparationAdoptsItsSnapshot_Test;
        friend class lfs::vis::VisualizerImplResetTest_FirstTrainingProgressTracksSessionTransitions_Test;
        friend class lfs::vis::VisualizerImplResetTest_SaveAsRoutesThroughFailedTerminalSnapshotAftermath_Test;
        friend class lfs::vis::VisualizerImplResetTest_InfoSurvivesFailedTerminalSnapshotAftermath_Test;
        friend class lfs::vis::VisualizerImplResetTest_AdoptCompletedTrainingSnapshotSkipsOpenWhenCountersEqual_Test;
        friend class lfs::vis::VisualizerImplResetTest_AdoptedStepBoundaryPublishRebasesAutosaveBase_Test;
        friend class lfs::vis::VisualizerImplResetTest_LightAutosaveRebasesWhenSnapshotCountersMissNewMaster_Test;
        friend class lfs::vis::VisualizerImplResetTest_ExplicitSaveAfterUnadoptedTrainerAppendUsesCurrentHead_Test;
        friend class lfs::vis::VisualizerImplResetTest_ExplicitSaveAfterTrainerRewriteUsesCurrentHead_Test;
        friend class lfs::vis::VisualizerImplResetTest_UntitledTrainerRewriteAdoptThenSaveAsUsesCurrentHead_Test;
        friend class lfs::vis::VisualizerImplResetTest_EditModeSaveRetainsUnboundCheckpointHistory_Test;
        friend class lfs::vis::VisualizerImplResetTest_UntitledTrainingSnapshotAdoptionRegistersProjectInMru_Test;
        friend class lfs::vis::VisualizerImplResetTest_SaveAsAfterAutoCreatedTrainingKeepsOriginalAndCheckpoint_Test;
        friend class lfs::vis::VisualizerImplResetTest_FreshTrainingStartSaveAsDropsCheckpointHistory_Test;
        friend class lfs::vis::VisualizerImplResetTest_FailedFreshTrainingStartSaveAsPreservesSourceHistory_Test;
        friend class lfs::vis::VisualizerImplResetTest_CompletedAutoCreatedTrainingSavesRealMasterOnClose_Test;
        friend class lfs::vis::VisualizerImplResetTest_SaveAsAfterUntitledTrainingRoutesThroughFinishedTrainer_Test;
        friend class lfs::vis::VisualizerImplResetTest_StandaloneCheckpointFirstBindingRetriesAfterWriterLockFailure_Test;
        friend class lfs::vis::VisualizerImplResetTest_FinishedTrainingStartReportsOverwriteConflict_Test;
        friend class lfs::vis::project::ProjectLifecycle;
        friend struct TrainerBilateralGridTestAccess;
        friend struct TrainerHoldoutAppearanceTestAccess;
        friend struct TrainerRetryTestAccess;
        friend struct TrainerCameraErrorTestAccess;
        friend struct TrainerCropboxMaskTestAccess;
        friend struct TrainerPausedProgressTestAccess;
        friend struct TrainerCameraLossTestAccess;
        friend struct TrainerDepthAnchorTestAccess;
        friend struct TrainerViewIdTestAccess;
        friend struct TrainerSkyVoteTestAccess;

        // Helper for deferred event emission to prevent deadlocks
        struct DeferredEvents {
            std::vector<std::function<void()>> events;

            template <typename Event>
            void add(Event&& e) {
                events.push_back([e = std::move(e)]() { e.emit(); });
            }

            ~DeferredEvents() {
                for (auto& e : events)
                    e();
            }
        };

        // Frozen: .codex_tmp/error-architecture-analysis.md Section 7.3.
        enum class StepDisposition : std::uint8_t { Continue,
                                                    Stop,
                                                    AccumulatedView };
        enum class StepPhase : std::uint8_t {
            AcquireData,
            Forward,
            Loss,
            Backward,
            OptimizerCommit,
            RefinementCommit,
            Publish,
            TerminalCleanup
        };
        enum class RetryDecision : std::uint8_t { DoNotRetry,
                                                  RetryForwardOnce };
        // What is left of a training step that ran out of memory.
        enum class StepOomRecovery : std::uint8_t { Fail,
                                                    RetryIteration,
                                                    SkipRest };

        // epoch here is a trainer-lifetime persistent-commit counter
        // (mutation_epoch_), NOT a dataset/sampler epoch. The main training
        // loop uses InfiniteRandomSampler, which has no finite epoch concept.
        struct MutationStamp {
            std::uint64_t iteration;
            std::uint64_t epoch;
            StepPhase phase;
            bool persistent_commit;
            // A refine that ran out of VRAM was cut back to the rows it started from.
            bool refine_undone = false;
        };

        // Returns the background color to use at a given iteration
        lfs::core::Tensor& background_for_step(int iter);

        // Returns the resized background image for the given camera dimensions
        // Returns empty tensor if no background image is set
        lfs::core::Tensor get_background_image_for_camera(int width, int height);
        void clearBackgroundImageCache();
        lfs::core::Tensor get_edge_weight_map(const lfs::core::Tensor& gt_image,
                                              const lfs::core::Tensor& photometric_mask);
        void clearEdgeWeightCache();
        core::Tensor get_thin_structure_map(int camera_uid, const core::Tensor& image, float weight,
                                            const core::Tensor& photometric_mask = {});
        void clear_thin_structure_cache();
        friend struct TrainerThinStructureTestAccess;
        friend struct TrainerGradientResidualTestAccess;
        friend struct TrainerMaskSupervisionTestAccess;
        friend struct TrainerMaskPolicyTestAccess;
        friend struct TrainerBlurTolerantSsimTestAccess;
        friend struct TrainerBackgroundTestAccess;

        // Release GPU state that is only needed while a train step is active.
        // The model, optimizer, and source background image remain resident so
        // a finished/stopped trainer can be resumed without reinitialization.
        void release_training_transient_state_at_boundary();

        lfs::core::Tensor get_random_background_for_camera(int width, int height, int iteration);

        // --bg-mode equirectangular: the panorama in bg_image_base_ sampled along each pixel's world ray of `camera`,
        // into `buffer` (reused when its shape fits), at width x height or the camera's own size when they are 0. Empty
        // when no panorama is loaded.
        lfs::core::Tensor get_equirect_background_for_camera(const lfs::core::Camera& camera,
                                                             lfs::core::Tensor& buffer, bool gut,
                                                             int width = 0, int height = 0);
        // Runs the estimate below once per panorama when bg_equirect_auto_rotation wants it. It decodes images and masks
        // from disk, so only the training thread calls it, without render_mutex_ or params_mutex_ held.
        void estimate_equirect_background_rotation_if_due();
        // Estimates the yaw of `panorama` from sky-masked training views.
        void estimate_equirect_background_rotation(const lfs::core::param::TrainingParameters& params,
                                                   const lfs::core::Tensor& panorama);
        [[nodiscard]] float equirect_rotation_locked() const; // caller holds params_mutex_

        BackgroundSH& ensure_skybox();
        void publish_skybox_snapshot(const std::optional<lfs::core::SkyboxShellBounds>& shell_bounds = std::nullopt);
        void clear_skybox_snapshot();
        struct SkyboxMaskCoverageCache {
            const void* dataset = nullptr;
            size_t camera_count = 0;
            lfs::core::param::MaskMode mask_mode = lfs::core::param::MaskMode::None;
            bool use_alpha_as_mask = false;
            std::uint64_t mask_revision = 0;
            bool any_masked = false;
            bool all_masked = false;
        };
        mutable std::optional<SkyboxMaskCoverageCache> skybox_mask_coverage_cache_;
        [[nodiscard]] SkyboxMaskCoverageCache resolve_skybox_mask_coverage() const;
        [[nodiscard]] bool any_skybox_segment_masks() const;
        [[nodiscard]] bool all_skybox_segment_masks() const;
        [[nodiscard]] bool has_skybox_segment_masks() const { return any_skybox_segment_masks(); }
        [[nodiscard]] bool eligible_for_sfm_support() const;
        [[nodiscard]] bool eligible_for_sfm_seed_rejection() const;
        void compute_sky_capture_volume();
        void resolve_skybox_state_after_load(bool saved_enclosed, bool had_skybox_block);
        void evaluate_lidar_enclosure_switch();
        void evaluate_solid_bg_hole_sealing();
        void detect_fisheye_aperture_guards();
        void apply_fisheye_aperture_guard_mask(const lfs::core::Camera& camera,
                                               lfs::core::Tensor& mask,
                                               cudaStream_t stream);
        [[nodiscard]] SourceMaskPolicy sky_source_masks_for_run(
            const lfs::core::param::OptimizationParameters& opt) const;
        // The photometric mask the loss of a Segment or SegmentAndIgnore view reads; empty for the other modes.
        // The view's mask as the loader delivered it, or else as read from disk; invalid without one.
        [[nodiscard]] lfs::core::Tensor training_mask(
            lfs::core::Camera& camera, const lfs::core::param::OptimizationParameters& opt);
        [[nodiscard]] std::optional<BackgroundSHMask> skybox_segment_mask(
            lfs::core::Camera& camera, const lfs::core::param::OptimizationParameters& opt);
        // The learned sky behind `camera`. With a segment mask its kept pixels show the random background of
        // `iteration` instead, which keeps the object from turning transparent.
        lfs::core::Tensor get_skybox_background_for_camera(const lfs::core::Camera& camera, int iteration,
                                                           const BackgroundSHMask* mask);

        // Protected method for processing a single training step

        struct CameraBatch {
            size_t size = 1;
            size_t completed = 0;
            bool committed = false;
            core::Tensor loss;
            TemporalRasterTensors temporal_pose;
            TemporalRasterTensors fastgs_temporal_gradients;
        };
        [[nodiscard]] lfs::Result<StepDisposition> train_step(
            int iter,
            lfs::core::Camera* cam,
            lfs::core::Tensor gt_image,
            CameraBatch& batch,
            std::stop_token stop_token);

        [[nodiscard]] static RetryDecision classify_forward_retry(
            const lfs::Error& forward_error, MutationStamp stamp, unsigned attempts) noexcept;
        [[nodiscard]] static StepOomRecovery classify_step_oom(
            const lfs::Error& step_error, MutationStamp failed) noexcept;
        [[nodiscard]] lfs::Status recover_from_oom(const lfs::Error& cause);
        void post_backward_or_undo(int iter, RenderOutput& render_output, bool& refine_undone);

        void setActiveImageLoader(std::shared_ptr<lfs::io::PipelinedImageLoader> loader);
        int get_regular_iterations() const;
        int get_active_sparsify_steps() const;
        int get_sparsity_boundary_iteration() const;
        lfs::core::param::OptimizationParameters get_runtime_optimization_params() const;
        void sync_strategy_optimization_params();
        [[nodiscard]] bool popspa_enabled() const;
        [[nodiscard]] bool popspa_optimizing() const noexcept;
        [[nodiscard]] lfs::Status advance_popspa_boundaries(int completed_iteration, std::stop_token stop_token);
        void initialize_popspa_optimizer();
        AdamOptimizer& active_gaussian_optimizer();
        [[nodiscard]] lfs::core::param::OptimizationParameters popspa_step_parameters() const;
        void preserve_active_popspa_parameters(lfs::core::param::TrainingParameters& update) const;
        void preserve_active_mask_preprocessing(lfs::core::param::TrainingParameters& update) const;
        std::optional<lfs::core::param::TrainingParameters> consume_pending_params_locked(
            bool& bg_image_path_changed,
            bool& bg_setting_changed,
            bool& mask_setting_changed,
            bool& aperture_guard_setting_changed,
            std::string& validation_error);
        void consume_popspa_project_snapshot(int completed_iteration);
        std::expected<void, std::string> initialize_camera_loss_heatmap(
            const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras);
        // Records the losses of one step on the GPU and publishes the frustum colors from time to time.
        // `mask_penalty` is the part of `image_loss` that is no photometric loss.
        void update_camera_loss_heatmap(const lfs::core::Camera& camera, int iter,
                                        const lfs::core::Tensor& total_loss,
                                        const lfs::core::Tensor& image_loss = {},
                                        const lfs::core::Tensor& mask_penalty = {});
        // Outlier photos color their frustums and are named in the log once per run; training never uses the flags.
        void start_camera_outlier_detection(std::span<const size_t> drawn_views);
        void reset_camera_outlier_baseline(int iter);
        // sessions.tsv in the output folder when the photos span two or more capture days.
        [[nodiscard]] lfs::Status write_capture_sessions_report() const;
        // Read once per photograph when training is set up; a camera the map lacks reads its own.
        [[nodiscard]] lfs::core::PhotoExif photograph_exif(const lfs::core::Camera& camera) const;

        // The gradient residual on the raw render. It is added into the render gradient after the appearance
        // backward, so it needs no image-sized gradient of its own.
        struct RawGradientResidual {
            lfs::core::Tensor raw;
            lfs::core::Tensor target;
            lfs::core::Tensor pixel_weight, measure;
        };

        struct PhotometricLossResult {
            lfs::core::Tensor loss;
            lfs::core::Tensor grad_corrected;
            std::optional<lfs::training::kernels::DecoupledRawGradient> raw_gradient;
            std::optional<RawGradientResidual> raw_residual;
        };

        // MRNF trains with blur-tolerant SSIM (kernels::blur_tolerant_loss) at the blur sigma of the photo's size;
        // sets blur_sigma_ for this step, 0 = plain SSIM, and logs each photo size's sigma once.
        void select_blur_tolerant_ssim(const lfs::core::param::OptimizationParameters& params,
                                       const lfs::core::Tensor& gt_image, bool in_popspa);

        // Compute photometric loss AND gradient manually (no autograd)
        // Returns GPU tensors for loss and gradients (avoid sync!)
        std::expected<PhotometricLossResult, std::string> compute_photometric_loss_with_gradient(
            const lfs::core::Tensor& corrected,
            const lfs::core::Tensor& gt_image,
            const lfs::core::param::OptimizationParameters& opt_params,
            const lfs::core::Tensor& raw_rendered,
            int iteration = 0, CalibrationCorrection* fit = nullptr,
            kernels::DensifyMap densify_map = kernels::DensifyMap::Both);

        void add_gradient_residual(
            const core::Tensor& corrected, const core::Tensor& target,
            const core::Tensor& raw, const core::Tensor& pixel_weight,
            const core::param::OptimizationParameters& params, int iteration,
            core::Tensor& loss, core::Tensor& grad_corrected, std::optional<RawGradientResidual>& raw_residual, const core::Tensor& measure = {});

        struct MaskLossResult {
            lfs::core::Tensor loss;
            lfs::core::Tensor grad_corrected;
            std::optional<lfs::training::kernels::DecoupledRawGradient> raw_gradient;
            std::optional<RawGradientResidual> raw_residual;
            lfs::core::Tensor grad_alpha;
            lfs::core::Tensor normal_pixel_weight;
            lfs::core::Tensor photometric_pixel_weight;
            // Already included in loss; retain it when replacing only the image terms for ROI reporting.
            lfs::core::Tensor mask_regularization_loss;
        };

        // Masked photometric loss with optional alpha gradient
        std::expected<MaskLossResult, std::string> compute_photometric_loss_with_mask(
            const lfs::core::Tensor& corrected,
            const lfs::core::Tensor& gt_image,
            const lfs::core::Tensor& mask,
            const lfs::core::Tensor& roi_weight,
            const lfs::core::Tensor& alpha,
            const lfs::core::param::OptimizationParameters& opt_params,
            const lfs::core::Tensor& raw_rendered,
            const lfs::core::Tensor& structure_map = {},
            int iteration = 0, CalibrationCorrection* fit = nullptr, const FaceWeights& face = {},
            kernels::DensifyMap densify_map = kernels::DensifyMap::Both);

        // Refresh and validate masks exist for all cameras when mask mode is enabled
        lfs::Status refresh_masks_from_dataset();
        std::expected<void, std::string> validate_masks();

        // Returns GPU tensor for loss (avoid sync!)
        std::expected<lfs::core::Tensor, std::string> compute_scale_reg_loss(
            lfs::core::SplatData& splatData,
            AdamOptimizer& optimizer,
            const lfs::core::param::OptimizationParameters& opt_params);

        // Returns GPU tensor for loss (avoid sync!)
        std::expected<lfs::core::Tensor, std::string> compute_opacity_reg_loss(
            lfs::core::SplatData& splatData,
            AdamOptimizer& optimizer,
            const lfs::core::param::OptimizationParameters& opt_params);

        // The crop box from the published snapshot or the scene.
        [[nodiscard]] std::optional<TrainingCropBoxGeometry> current_cropbox() const;
        // Crop box for this step, from the published snapshot or the scene.
        void refresh_cropbox_snapshot();
        // Adam steps of splats that this view does not see inside, in front of or behind the
        // crop box are scaled by cropbox_lr_scale.
        void install_cropbox_view_damping(
            lfs::core::SplatData& model,
            AdamOptimizer& optimizer,
            const lfs::core::Camera& camera);
        // The photo's corner wedges at its training size, found on its first step at that size; null when it has none
        // or has alpha, which tells the scene itself.
        const CornerWedges* corner_wedges_of(const lfs::core::Camera& camera, const lfs::core::Tensor& photo);
        // Refine, sampling and keep scores of splats that no training camera sees inside, in
        // front of or behind the crop box are scaled by cropbox_lr_scale, and new splats are
        // split between the ROI and the rest by cropbox_growth_inside.
        void install_cropbox_score_damping(
            lfs::core::SplatData& model,
            AdamOptimizer& optimizer);
        // Removes the splats outside the training crop box (inside it when inverse).
        [[nodiscard]] lfs::Status crop_to_training_cropbox();
        // Removes splats lying outside the materialized skybox shell sphere (for both LiDAR and SfM).
        [[nodiscard]] lfs::Status fit_model_inside_skybox(int terminal_iteration);
        void initialize_lidar_priors(bool want_depth_priors, bool want_normal_priors);
        void clear_lidar_buffers();
        static constexpr int kLidarPriorStride = 4;
        [[nodiscard]] bool lidar_surface_clamp_active(int iter) const;
        [[nodiscard]] bool lidar_depth_prior_active(int iter) const;
        [[nodiscard]] bool lidar_prior_step_due(int iter) const;
        [[nodiscard]] bool lidar_depth_anchor_due(int iter) const;
        [[nodiscard]] float effective_lidar_flatness_ratio(int iter, float configured_ratio) const;
        size_t enforce_lidar_support_shell(
            const lfs::core::param::OptimizationParameters& step_params,
            int iter,
            bool readback_count = false);
        // Whether the camera stands inside the crop box (host pose, no device read).
        [[nodiscard]] bool cropbox_contains_camera(const lfs::core::Camera& camera) const;
        [[nodiscard]] bool morton_reorder_due(int iter) const;
        void maybe_morton_reorder(int iter);
        [[nodiscard]] bool normal_supervision_active(int iter) const {
            return params_.optimization.normal_supervision_active(iter);
        }
        [[nodiscard]] bool is_lidar_training_mode() const noexcept {
            return lidar_priors_active_ ||
                   params_.optimization.use_lidar_priors ||
                   params_.optimization.lidar_solid_field ||
                   params_.optimization.lidar_depth_weight > 0.0f ||
                   lfs::core::param::canonical_training_profile_name(
                       params_.optimization.training_profile) ==
                       lfs::core::param::kTrainingProfileLidar;
        }

        // Cleanup method for re-initialization
        void cleanup();
        [[nodiscard]] lfs::Result<core::TemporalSplatTimeRange> compute_temporal_range() const;
        [[nodiscard]] lfs::Status initialize_temporal_state(TemporalInitialization input);

        lfs::Result<int> camera_slot_count() const;
        // After a checkpoint load: per-camera state that indexes views by the ids of earlier versions is renamed
        // (PPISP) or restarted with a warning (bilateral grid).
        void adopt_legacy_view_uids();
        lfs::Result<std::unique_ptr<CalibrationCorrection>> create_calibration_correction(
            bool force_per_photograph = false) const;
        lfs::Status initialize_calibration_correction();
        void init_physical_lens_slots();
        void apply_physical_lens_calibration_step(int slot);
        void log_physical_lens_calibration(int iteration) const;
        std::expected<void, std::string> initialize_bilateral_grid();
        void configure_ppisp_vignetting(const lfs::core::param::TrainingParameters* override_params = nullptr,
                                        bool render_lock_held = false);
        std::expected<void, std::string> initialize_ppisp();
        std::expected<void, std::string> initialize_ppisp_controller();
        std::expected<void, std::string> apply_ppisp_sidecar_if_configured();
        struct PPISPSidecarMappings {
            std::vector<int> frame_mapping;
            std::vector<int> camera_mapping;
        };
        std::expected<PPISPSidecarMappings, std::string> build_ppisp_sidecar_mappings(
            const PPISP& loaded_ppisp,
            const PPISPFileMetadata& metadata,
            const std::filesystem::path& sidecar_path) const;
        [[nodiscard]] bool is_ppisp_frozen() const {
            const auto params = getParams();
            return params.optimization.ppisp_active() &&
                   params.optimization.ppisp_freeze_from_sidecar;
        }
        [[nodiscard]] bool should_apply_ppisp_sidecar_on_init() const {
            const auto params = getParams();
            return params.optimization.ppisp_active() &&
                   params.optimization.ppisp_freeze_from_sidecar &&
                   !params.resume_checkpoint.has_value() &&
                   !params.resume_project.has_value() &&
                   !params.optimization.ppisp_sidecar_path.empty();
        }
        [[nodiscard]] PPISPControllerPool* controller_pool_for_save(int iteration) const;
        struct HoldoutAppearanceCache;
        void reset_evaluation_appearance();
        lfs::core::Tensor applyPPISPForEval(const lfs::core::Tensor& rgb, const lfs::core::Camera& cam,
                                            HoldoutAppearanceCache* cache = nullptr) const;
        // PPISP camera index of a view: its training frame's camera, else its own camera when PPISP knows it, else 0.
        [[nodiscard]] int ppisp_camera_index(int camera_uid, int camera_id) const;
        [[nodiscard]] bool has_multiview_undistort_views() const;
        [[nodiscard]] int ppisp_frame_uid(const lfs::core::Camera& cam) const;
        void log_eval_appearance() const;
        void evaluate_at(int iteration, std::stop_token stop_token = {});
        // With --pose-opt each held-out camera is refitted to the model first (RefittedCameraPoses).
        EvalMetrics evaluate_model(int iteration, lfs::io::PipelinedImageLoader* image_loader,
                                   std::function<bool()> on_view_boundary);
        void flush_empty_ignore_mask_warning();
        bool service_evaluation_controls(int iteration, std::stop_token stop_token);
        [[nodiscard]] lfs::core::param::TrainingParameters params_for_project_snapshot() const;
        [[nodiscard]] std::function<void(std::uint64_t)> release_image_cache_for_snapshot() const;
        [[nodiscard]] TrainingProgress::Phase get_progress_phase(
            int iter,
            bool in_controller_phase = false) const;

        // Handle control requests
        void handle_control_requests(int iter, std::stop_token stop_token = {});
        void reserve_project_hook_chapters();
        void prepare_project_snapshot_at_safe_point(
            int capture_iteration,
            const std::filesystem::path& path,
            std::vector<std::byte> preview_png = {},
            std::uint64_t request_id = 0,
            ProjectSnapshotWriteKind write_kind =
                ProjectSnapshotWriteKind::Explicit,
            lfs::core::Uuid
                base_explicit_commit_uuid = {},
            std::uint64_t autosave_sequence = 0,
            // A prepare made a step ahead, prepared again at its iteration if refused:
            // its refusal is not the save's, so the save hooks are not told of it.
            bool retried_if_refused = false);
        [[nodiscard]] lfs::Result<
            std::shared_ptr<ProjectSnapshotChapters>>
        reserve_project_snapshot_chapters() const;
        [[nodiscard]] lfs::Result<void>
        initialize_project_snapshot_service();
        void capture_project_snapshot_at_safe_point(int iteration);
        void consume_requested_project_snapshot(int iteration, std::optional<std::uint64_t> only_request = {});
        // What the save hooks are told of one save as it starts.
        [[nodiscard]] HookContext save_hook_context(
            int iteration, const lfs::core::Uuid& snapshot_uuid,
            const std::filesystem::path& path, bool standalone,
            ProjectSnapshotWriteKind write_kind);
        // A save given up on before its writer started: queues its start, and its end, not ok.
        void queue_refused_save(const HookContext& ctx, std::string error);
        // Several --save-project-at-iter iterations with --save-project-path
        // write one standalone project each; a single one keeps saving through
        // the regular snapshot path.
        [[nodiscard]] bool saves_standalone_projects() const {
            return params_.save_project_at_iteration.size() > 1 && !params_.save_project_path.empty();
        }
        [[nodiscard]] std::filesystem::path standalone_project_path(int iteration) const;
        // Starts writing <stem>_<iteration>.licht, holding only this iteration's
        // checkpoint. Failures are kept in project_at_iteration_error_.
        void save_standalone_project(int iteration);
        // Requires project_snapshot_mutex_.
        void record_project_at_iteration_failure_locked(
            int iteration, const std::filesystem::path& path, std::string_view reason,
            lfs::ErrorCode code = lfs::ErrorCode::Internal);
        [[nodiscard]] int project_snapshot_iteration() const;
        void attach_live_document_context(
            std::optional<ProjectSnapshotDocumentContext>&
                document_context) const;
        void observe_training_step_duration(
            int iteration,
            double elapsed_ms,
            bool topology_changed);
        void join_finished_project_writer();
        void wait_for_project_writer();
        void finish_project_writer();
        std::uint64_t enqueue_project_save(std::filesystem::path path, std::vector<std::byte> preview_png,
                                           std::optional<ProjectSnapshotDocumentContext> document_context, std::optional<int> scheduled_iteration);
        void supersede_project_request_locked(std::uint64_t request_id);
        void fail_project_request_locked(
            std::uint64_t request_id,
            std::string_view message, std::optional<lfs::Error> error = {});
        void abandon_pending_project_requests(
            std::string_view reason);
        void clear_prepared_project_request();
        void apply_pending_params_at_safe_point();
        void apply_param_side_effects(
            const lfs::core::param::TrainingParameters& params,
            bool background_image_path_changed,
            bool bg_setting_changed,
            bool mask_setting_changed,
            bool aperture_guard_setting_changed);

        void updateGTLoadConfigSnapshot();
        void clearActiveImageLoader();

        struct CameraLossHeatmapState {
            std::vector<int> camera_uids;
            std::unordered_map<int, std::size_t> uid_to_slot;
            // Colours are per photograph: the views of one share its entry, any other camera has its own.
            std::vector<std::size_t> slot_entry;
            std::unordered_map<int, std::size_t> photograph_to_entry;
            lfs::core::Tensor losses_gpu; // kernels::CameraLossRecord per slot
            lfs::core::Tensor losses_cpu; // its last copy, as of `snapshot_iter`
            std::size_t snapshot_iter = 0;
            std::vector<std::array<float, 3>> published_colors;
            std::vector<uint8_t> published_valid;
            std::uint64_t published_generation = 0;
            mutable std::shared_mutex snapshot_mutex;
            cudaStream_t copy_stream = nullptr;
            cudaEvent_t ready_event = nullptr;
            cudaEvent_t done_event = nullptr;
            bool copy_in_flight = false;
            bool dirty = false;
            std::unique_ptr<CameraOutlierDetector> outliers; // training thread only
            std::vector<std::size_t> outlier_slots;          // the detector's camera -> its slot

            ~CameraLossHeatmapState();
            [[nodiscard]] std::vector<kernels::CameraLossRecord> read_losses() const;
        };

        std::shared_ptr<CameraLossHeatmapState> getCameraLossHeatmap() const;
        // Without `wait` it starts a copy of the losses now and then and publishes it in a later step.
        void publish_camera_loss_heatmap(CameraLossHeatmapState& heatmap, int iter, bool wait = false);
        void publish_camera_loss_snapshot(CameraLossHeatmapState& heatmap);
        [[nodiscard]] bool camera_outlier_check_due(const CameraLossHeatmapState& heatmap, std::size_t iter) const;
        void setCameraLossHeatmap(std::shared_ptr<CameraLossHeatmapState> heatmap);
        std::expected<void, std::string> ensureModelTensorAllocatorStorage(
            lfs::core::SplatData& model,
            std::string_view reason);

        lfs::core::Scene* scene_ = nullptr;
        std::shared_ptr<CameraDataset> train_dataset_;
        std::optional<core::TemporalSplatTimeRange> temporal_range_;
        std::shared_ptr<CameraDataset> val_dataset_;
        std::unordered_map<int, lfs::core::PhotoExif> photograph_exif_;
        std::shared_ptr<lfs::io::PipelinedImageLoader> active_image_loader_;
        // Released once train() has built its loader, which then holds the decoders.
        std::future<std::unique_ptr<lfs::io::ImageDecoderWarmup>> image_decoder_warmup_;
        std::unique_ptr<IStrategy> strategy_;
        // Hot-loop reads use params_ without locking. Active updates therefore
        // coalesce here and are installed only by the worker at safe boundaries.
        mutable std::mutex params_mutex_;
        lfs::core::param::TrainingParameters params_;
        std::optional<lfs::core::param::TrainingParameters> pending_params_;
        // Guarded by params_mutex_; the local loader owns this policy while set.
        bool mask_preprocessing_active_ = false;
        lfs::io::MaskDiscoveryCache mask_discovery_cache_;
        lfs::core::SplatTensorAllocator splat_tensor_allocator_;

        lfs::core::Tensor background_{};
        lfs::core::Tensor bg_mix_buffer_;
        lfs::core::Tensor bg_image_base_{}; // Original background image [C, H, W]
        struct BackgroundImageCacheEntry {
            lfs::core::Tensor tensor;
            size_t allocation_bytes = 0;
            uint64_t last_used = 0;
        };
        // Resized backgrounds are bounded by physical bucket size, not entry count.
        static constexpr size_t BG_IMAGE_CACHE_BUDGET_BYTES = 256ULL * 1024 * 1024;
        std::unordered_map<uint64_t, BackgroundImageCacheEntry> bg_image_cache_;
        size_t bg_image_cache_bytes_ = 0;
        uint64_t bg_image_cache_clock_ = 0;
        lfs::core::Tensor random_bg_buffer_{};         // Reusable buffer for random background
        lfs::core::Tensor solid_penalty_grad_alpha_{}; // Reusable [H, W] buffer for SolidColor penalty
        lfs::core::Tensor equirect_bg_buffer_{};       // Reusable [3, H, W] panorama background for training views
        std::atomic<float> equirect_estimated_rotation_{0.0f};
        std::atomic<bool> equirect_rotation_estimated_{false};
        std::atomic<bool> equirect_rotation_attempted_{false}; // reset when bg_image_path changes
        // --bg-mode skybox: the learned sky and its reusable [3, H, W] renders for training and evaluation.
        std::unique_ptr<BackgroundSH> skybox_;
        std::atomic<SkyboxState> skybox_state_{SkyboxState::Off};
        std::atomic<SkyboxNotice> skybox_notice_{SkyboxNotice::None};
        std::atomic<bool> lidar_enclosed_random_bg_{false};
        bool lidar_scene_enclosed_ = false;
        std::optional<std::array<float, 3>> cached_lidar_up_axis_;
        std::atomic<bool> solid_bg_hole_sealing_enabled_{false};
        bool user_edited_bg_ = false;
        bool skybox_disable_nullspace_reg_ = false;
        std::array<float, 3> sky_capture_center_{0.0f, 0.0f, 0.0f};
        float sky_capture_radius_ = 0.0f;
        float sky_camera_extent_ = 0.0f;
        lfs::core::Tensor skybox_bg_buffer_{};
        lfs::core::Tensor eval_skybox_bg_buffer_{};
        lfs::core::Tensor skybox_black_bg_{};
        mutable std::mutex skybox_snapshot_mutex_;
        std::shared_ptr<const lfs::core::SkyboxSHSnapshot> skybox_snapshot_;
        std::uint64_t skybox_snapshot_revision_ = 0;
        std::unique_ptr<TrainingProgress> progress_;
        size_t train_dataset_size_ = 0;
        std::shared_ptr<CameraLossHeatmapState> camera_loss_heatmap_;
        // Decided once per run: views of split photographs, clips, LiDAR priors and a skybox all train at full
        // resolution only, and a run never switches resolution from one drawn camera to the next.
        bool coarse_curriculum_allowed_for_run_ = false;
        bool coarse_phase_active_ = false;

        // Pre-loaded mask from pipelined dataloader (used in train_step)
        // Sidecars are not ring-backed; if that changes, carry their ring lease here too.
        lfs::core::Tensor pipelined_mask_;
        std::uint64_t pipelined_mask_revision_ = 0;
        struct FisheyeApertureGuard {
            float cx_norm = 0.5f;
            float cy_norm = 0.5f;
            float r_norm = 0.0f; // Relative to min(width, height)
        };
        struct FisheyeApertureCacheKey {
            int camera_id = -1;
            int height = 0;
            int width = 0;
            int dtype = 0;
            bool operator==(const FisheyeApertureCacheKey&) const = default;
        };
        struct FisheyeApertureCacheKeyHash {
            size_t operator()(const FisheyeApertureCacheKey& k) const noexcept {
                size_t h = std::hash<int>{}(k.camera_id);
                h ^= std::hash<int>{}(k.height) + 0x9e3779b9u + (h << 6) + (h >> 2);
                h ^= std::hash<int>{}(k.width) + 0x9e3779b9u + (h << 6) + (h >> 2);
                h ^= std::hash<int>{}(k.dtype) + 0x9e3779b9u + (h << 6) + (h >> 2);
                return h;
            }
        };
        std::unordered_map<int, FisheyeApertureGuard> fisheye_aperture_guards_;
        std::unordered_map<FisheyeApertureCacheKey, lfs::core::Tensor, FisheyeApertureCacheKeyHash>
            fisheye_aperture_guard_masks_;
        std::uint64_t fisheye_aperture_mask_revision_ = 0;
        bool fisheye_aperture_guards_valid_ = false;
        lfs::core::Tensor pipelined_depth_;
        lfs::core::Tensor pipelined_normal_;
        // Whether the pipelined depth and normals travelled at their own size, and the size their
        // request named, which the loss fits them to.
        int pipelined_prior_target_width_ = 0;
        int pipelined_prior_target_height_ = 0;
        bool pipelined_depth_own_size_ = false;
        bool pipelined_normal_own_size_ = false;
        bool pipelined_normal_failed_ = false;
        std::optional<bool> pipelined_prior_step_hint_ = std::nullopt;

        // Bilateral grid for appearance modeling (optional)
        std::unique_ptr<BilateralGrid> bilateral_grid_;

        // PPISP for physically-plausible ISP appearance modeling (optional)
        std::unique_ptr<PPISP> ppisp_;
        // --pose-opt; null when off.
        std::unique_ptr<CalibrationCorrection> calibration_correction_;
        struct PhysicalLensSlotState {
            CalibrationCorrection::PhysicalLensParams nominal;
            CalibrationCorrection::PhysicalLensParams current;
            float last_max_total_px = 0.0f;
            int updates = 0;
            bool active = false;
        };
        std::vector<PhysicalLensSlotState> physical_lens_slots_;
        std::unique_ptr<CameraPoseRefinement> pose_refinement_;
        std::vector<core::CameraViewGroup> held_out_pose_groups_;
        // Train-set EXIF EV mean used by seed_exposure (0.5 * (ev - mean)). Unset
        // when the seed was skipped or disabled; eval then uses exposure 0.
        std::optional<float> ppisp_exif_exposure_mean_;
        std::optional<EvalMetrics> latest_evaluation_;
        mutable std::atomic<int> eval_ppisp_applied_{0};
        mutable std::atomic<int> eval_ppisp_exif_{0};
        mutable std::atomic<int> eval_ppisp_nearest_{0};
        mutable std::atomic<int> eval_ppisp_nearest_exif_{0};
        mutable std::atomic<int> eval_shared_calib_applied_{0};
        mutable std::atomic<int> eval_bilateral_transfer_applied_{0};

        // PPISP controller pool for novel-view distillation.
        // Shared CNN and per-camera FC weights for memory efficiency
        std::unique_ptr<PPISPControllerPool> ppisp_controller_pool_;

        POPSpaController popspa_controller_;
        std::unique_ptr<AdamOptimizer> popspa_optimizer_;
        bool popspa_dataset_validated_ = false;
        std::atomic<int> popspa_completed_iteration_{-1};

        std::unique_ptr<TrainingSnapshotService>
            project_snapshot_service_;
        lfs::io::project::ScenePayloadBindings
            project_snapshot_payload_bindings_;
        std::optional<PreparedTrainingSnapshot>
            prepared_project_snapshot_;
        std::shared_ptr<ProjectSnapshotChapters>
            prestaged_project_chapters_;
        // Independent of coalesced explicit requests; reserved before the
        // target POPSpa step, or by a standalone save, and consumed only by
        // its CLI capture.
        std::shared_ptr<ProjectSnapshotChapters>
            popspa_cli_project_chapters_;
        std::uint64_t
            prestaged_project_request_id_ = 0;
        std::filesystem::path prepared_project_path_;
        std::vector<std::byte>
            prepared_project_preview_png_;
        int prepared_project_iteration_ = 0;
        std::uint64_t
            prepared_project_request_id_ = 0;
        ProjectSnapshotWriteKind
            prepared_project_write_kind_ =
                ProjectSnapshotWriteKind::
                    Explicit;
        lfs::core::Uuid
            prepared_project_base_commit_uuid_;
        std::uint64_t
            prepared_project_autosave_sequence_ = 0;
        lfs::core::Uuid project_uuid_;
        std::jthread project_writer_thread_;
        std::atomic<bool> project_writer_done_{true};
        std::atomic<bool> project_writer_in_flight_{false};
        mutable std::mutex project_snapshot_mutex_;
        std::atomic<int> save_hooks_running_{0};
        std::optional<std::filesystem::path>
            requested_project_path_;
        std::vector<std::byte>
            requested_project_preview_png_;
        std::optional<std::uint64_t>
            requested_project_request_id_;
        ProjectSnapshotWriteKind
            requested_project_write_kind_ =
                ProjectSnapshotWriteKind::
                    Explicit;
        lfs::core::Uuid
            requested_project_base_commit_uuid_;
        std::uint64_t
            requested_project_autosave_sequence_ = 0;
        std::uint64_t
            next_project_snapshot_request_id_ = 1;
        std::uint64_t
            last_completed_project_request_id_ =
                0;
        std::uint64_t
            last_failed_project_request_id_ = 0;
        std::uint64_t
            last_completed_autosave_sequence_ = 0;
        std::optional<
            lfs::io::project::RecoverySession>
            recovery_session_;
        bool last_completed_was_autosave_ =
            false;
        TrainingStepRegressionTracker
            project_step_regression_;
        std::filesystem::path last_project_snapshot_path_;
        // Step saves drain the previous writer before enqueueing another.
        struct ScheduledSave {
            std::uint64_t request_id;
            int iteration;
            std::filesystem::path destination;
        };
        std::optional<ScheduledSave> scheduled_save_;
        std::optional<ScheduledSaveFailure> scheduled_save_failure_;
        bool writer_failed_before_publish_ = false;
        std::string last_project_writer_error_;
        std::optional<lfs::Error>
            last_project_writer_typed_error_;
        std::optional<std::filesystem::path>
            live_project_path_;
        // Used only to seed a fresh headless destination; never a GUI context.
        std::optional<std::filesystem::path> headless_project_source_path_;
        std::shared_ptr<lfs::io::project::ProjectReader> retained_project_source_;
        TrainerProjectSavePolicy trainer_project_save_policy_{};
        std::function<std::optional<
            ProjectSnapshotDocumentContext>()>
            live_document_context_provider_;
        lfs::io::project::TrainingFinishReason
            pending_snapshot_finish_reason_ =
                lfs::io::project::
                    TrainingFinishReason::None;

        // Persistent photometric loss (workspace reuse across iterations)
        lfs::training::losses::PhotometricLoss photometric_loss_;
        // Bound between a FastGS forward and its backward: scratch the loss reads only before the
        // backward, taken from the frame's phase slice. Empty otherwise.
        std::function<char*(size_t)> loss_step_scratch_;
        // This step's blur-tolerant SSIM sigma (select_blur_tolerant_ssim), 0 = plain SSIM.
        float blur_sigma_ = 0.0f;
        std::vector<std::pair<int, int>> blur_sigma_logged_sizes_; // width, height

        // Cached GPU scalar to avoid per-iteration allocation
        core::Tensor loss_accumulator_;
        size_t last_morton_size_ = 0;
        int last_morton_iter_ = 0;
        // persistent FastGS scale/opacity reg loss scalars (filled in fused bwd)
        core::Tensor fused_scale_reg_loss_;
        core::Tensor fused_opacity_reg_loss_;
        core::Tensor fused_erank_reg_loss_;
        core::Tensor fused_dc_reg_loss_;
        core::Tensor fused_sh_rest_reg_loss_;
        core::Tensor color_variance_loss_;
        float train_frame_scale_ = 1.0f;
        // Crop box (ROI) state: the snapshot for this step, the published one, and per-step masks.
        std::optional<TrainingCropBoxGeometry> cropbox_;
        mutable std::mutex cropbox_publish_mutex_;
        std::optional<TrainingCropBoxGeometry> cropbox_published_;
        std::atomic<bool> cropbox_published_mode_{false};
        core::Tensor cropbox_view_reject_;
        core::Tensor cropbox_score_reject_;
        core::Tensor cropbox_roi_rows_;
        core::Tensor cropbox_camera_centres_;
        core::Tensor roi_camera_rays_;
        core::Tensor depth_loss_scalar_;
        core::Tensor depth_loss_grad_;
        core::Tensor depth_loss_grad_alpha_;
        core::Tensor depth_loss_partials_;
        core::Tensor normal_loss_scalar_;
        core::Tensor normal_loss_grad_;
        core::Tensor normal_loss_partials_;
        core::Tensor normal_consistency_scalar_;
        core::Tensor normal_consistency_partials_;
        core::Tensor normal_prior_depth_scalar_;
        core::Tensor roi_weight_map_;
        struct PhotoCornerWedges {
            int height = 0;
            int width = 0;
            std::optional<CornerWedges> wedges;
        };
        std::unordered_map<int, PhotoCornerWedges> corner_wedges_;
        // The reported loss measures the image inside the crop box: its weight map (outside 0)
        // and the forward-only L1/D-SSIM over it, on loss readback iterations.
        core::Tensor roi_report_weight_map_;
        lfs::training::kernels::MaskedL1SSIMValueWorkspace roi_report_loss_;
        kernels::GradientResidualWorkspace roi_report_residual_;
        losses::MaskPreprocessWorkspace roi_report_mask_;
        core::Tensor roi_report_structure_weight_;
        // Dataset-level normal-prior convention, resolved once at startup
        bool normal_prior_flip_yz_ = false;
        bool normal_prior_world_space_ = false;
        bool normal_prior_usable_ = true;
        bool normal_prior_srgb_ = false;
        // Prior-world -> reconstruction-world rotation (row-major), identity
        // for camera-space priors.
        std::array<float, 9> normal_prior_world_rotation_{1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
        std::unordered_map<int, lfs::training::kernels::DepthAnchor> depth_anchors_;
        std::optional<std::uint64_t> depth_anchor_seed_;
        // View uid -> the uid earlier versions gave that view, for views whose uid changed.
        std::unordered_map<int, int> legacy_view_uids_;
        struct ParentCharts {
            std::vector<core::UndistortParams> lenses;
            std::vector<int> views;
            std::vector<core::Camera*> cameras;
            int lens_group_id = -1;
            float domain_area = 0;
            float retained_scale = 1;
            // Bit j: face j keeps photometric mass under an Ignore mask. The sampler draws drawn_faces.
            std::uint8_t active_faces = 0x3f;
            std::uint8_t drawn_faces = 0x3f;
            // Draws spread over the drawn faces only, so each stands for a larger share of the photograph.
            float drawn_share() const {
                const auto faces = static_cast<unsigned>(lenses.size());
                return static_cast<float>(std::popcount(drawn_faces & ((1u << faces) - 1u))) / static_cast<float>(faces);
            }
            std::vector<uint64_t> mask_revisions;
            float threshold = 0;
            bool invert = false;
            bool use_alpha = false;
            core::param::MaskMode mode = core::param::MaskMode::None;
        };
        std::unordered_map<int, ParentCharts> parent_charts_;
        std::map<std::tuple<int, uint64_t, uint64_t, uint64_t, int, uint32_t, bool, bool>, std::pair<float, std::uint8_t>>
            parent_mask_area_cache_;
        int grid_tv_samples_ = 0;
        // The mask file all views of a photograph share, read ahead: its content digest and decoded mask.
        struct MaskFile {
            std::optional<std::array<uint64_t, 3>> digest;
            core::Tensor decoded;
        };
        void update_mask_area(ParentCharts& group, const core::param::OptimizationParameters& opt, MaskFile ahead = {});
        // Dataset indices of the training views to draw, empty to draw all of them.
        std::vector<size_t> drawn_training_views();
        bool depth_anchor_fit_attempted_ = false;
        lfs::training::kernels::DepthPriorType resolved_depth_prior_ =
            lfs::training::kernels::DepthPriorType::Auto;
        std::unique_ptr<LidarPriorProjector> lidar_prior_projector_;
        bool lidar_priors_active_ = false;
        int last_freespace_sweep_iter_ = 0;
        core::Tensor lidar_depth_buffer_;
        core::Tensor lidar_normal_buffer_;
        core::Tensor lidar_normal_conf_buffer_;
        core::Tensor lidar_fused_depth_buffer_;
        core::Tensor lidar_fused_depth_weight_;
        core::Tensor lidar_fused_normal_buffer_;
        core::Tensor lidar_fused_normal_weight_;
        std::unordered_map<int, lfs::training::kernels::DepthAnchor> lidar_mono_depth_anchors_;
        std::unordered_map<int, int> lidar_mono_depth_anchor_attempts_;
        int lidar_mono_depth_anchors_accepted_ = 0;
        int lidar_mono_depth_anchors_rejected_ = 0;
        std::optional<bool> lidar_mono_normals_aligned_;
        core::Tensor lidar_fg_mask_;
        core::Tensor lidar_fg_bwd_mask_;
        core::Tensor lidar_behind_porous_mask_;
        core::Tensor lidar_solid_only_mask_;
        core::Tensor lidar_solid_depth_buffer_;
        core::Tensor lidar_band_depth_buffer_;
        core::Tensor lidar_seal_depth_buffer_;
        core::Tensor sfm_fg_seal_mask_;
        core::Tensor sfm_fg_bwd_mask_;
        core::Tensor sfm_seal_depth_buffer_;
        // Whether the sky votes retire floaters this step.
        [[nodiscard]] bool sky_floater_prune_due(int iter, bool refining,
                                                 const core::param::OptimizationParameters& opt) const;
        // Retires the splats the votes show as sky when due, and starts a new vote window on refinement, which can
        // replace splats in place. Every step path calls it before refinement changes the splats.
        void spend_sky_votes(int iter, bool refining, const core::param::OptimizationParameters& opt);
        void reset_training_log_stats();
        void maybe_log_training_progress(int iter, int total_iters);
        void log_training_summary(int terminal_iteration, int total_iters, bool user_stopped);
        std::vector<float> pending_void_means_;
        std::vector<float> pending_void_colors_;
        std::vector<float> pending_void_log_scales_;

        // Periodic training progress milestone & accumulated maintenance stats.
        std::chrono::steady_clock::time_point train_log_start_{};
        std::chrono::steady_clock::time_point train_log_last_time_{};
        std::optional<std::chrono::steady_clock::time_point> train_log_paused_at_{};
        std::chrono::steady_clock::duration train_log_paused_total_{};
        int train_log_start_iter_ = 0;
        int train_log_last_iter_ = 0;
        size_t sky_floater_pruned_total_ = 0;
        size_t sky_floater_prune_runs_total_ = 0;
        size_t sky_floater_pruned_window_ = 0;
        size_t sky_floater_prune_runs_window_ = 0;
        bool sky_final_audit_done_ = false;
        bool ppisp_fullres_warmstart_reset_done_ = false;
        size_t void_seeds_injected_total_ = 0;
        size_t void_seed_runs_total_ = 0;
        size_t void_seeds_injected_window_ = 0;
        size_t void_seed_runs_window_ = 0;

        // Pre-allocated SSIM-map workspace for densification error maps.
        lfs::training::kernels::SSIMMapWorkspace densification_ssim_workspace_;
        // masked / decoupled / fused / pure-SSIM workspaces live in
        // photometric_loss_.arena() (mutually exclusive, single grow-only region).

        // Mask preprocess workspace: photometric weight / opacity penalty / alpha-consistent
        // (fused kernels; grow-only for allocation-free steady state when masks/ROI on).
        lfs::training::losses::MaskPreprocessWorkspace mask_preprocess_workspace_;
        bool empty_ignore_mask_warned_ = false;
        bool empty_ignore_mask_checked_once_ = false;
        core::Tensor empty_ignore_mask_flag_dev_;
        std::function<void()> pause_pose_restore_hook_;
        std::function<void()> pause_pose_reapply_hook_;

        // Pre-allocated error map buffer for densification (avoids per-iteration allocation)
        core::Tensor densification_error_map_;

        // Reusable buffer for Sobel edge map (lfs edge-importance densification)
        core::Tensor edge_map_buffer_;
        uint64_t edge_weight_preprocessing_generation_ = 0;
        bool edge_weight_scoring_active_ = false;
        bool composite_target_alpha_ = false;

        // Cameras arrive shuffled, so only the photometric and densification lookups of one step share a map.
        struct ThinStructureMapKey {
            int camera_uid;
            size_t height;
            size_t width;
            uint64_t preprocessing_generation;
            const void* mask_data;
            kernels::MaskPhotoMode mask_mode;
            float mask_threshold;
            bool invert_masks;
            bool operator==(const ThinStructureMapKey&) const = default;
        };
        std::optional<ThinStructureMapKey> thin_structure_map_key_;
        kernels::RidgeWorkspace thin_structure_workspace_;
        kernels::GradientResidualWorkspace gradient_residual_workspace_;
        core::Tensor thin_structure_map_buffer_;
        core::Tensor thin_structure_weight_buffer_;

        // Metrics evaluator - handles all evaluation logic
        std::unique_ptr<lfs::training::MetricsEvaluator> evaluator_;
        std::function<std::optional<core::nn::WeightFile>()> lpips_weights_preparer_;
        std::optional<lfs::Error> deferred_evaluation_error_;
        // Failed standalone --save-project-at-iter saves; they fail the run at
        // its end. Guarded by project_snapshot_mutex_: writers record their own.
        std::optional<lfs::Error> project_at_iteration_error_;

        // Single mutex that protects the model during training
        mutable std::shared_mutex render_mutex_;
        mutable std::shared_mutex model_access_mutex_;

        // Mutex for initialization to ensure thread safety
        mutable std::mutex init_mutex_;
        mutable std::mutex active_image_loader_mutex_;
        mutable std::mutex camera_loss_heatmap_mutex_;
        mutable std::mutex gt_load_config_mutex_;
        mutable std::mutex camera_metrics_input_cache_mutex_;
        std::list<CameraMetricsInputCacheEntry> camera_metrics_input_cache_;
        std::uint64_t camera_metrics_input_cache_clock_ = 0;

        // Control flags for thread communication
        std::atomic<bool> pause_requested_{false};
        std::atomic<bool> stop_requested_{false};
        std::atomic<bool> is_paused_{false};
        std::atomic<bool> is_running_{false};
        std::atomic<bool> evaluation_active_{false};
        std::atomic<std::size_t> noise_infill_row_count_{0};
        std::atomic<bool> saving_model_{false};
        std::atomic<bool> ready_to_start_{false};
        void activateInitializationGlobals();
        void configureTrainingImageCache();
        void releaseInitializationGlobals();
        bool owns_training_pool_budget_ = false;
        bool staged_initialization_ = false;
        std::atomic<bool> initialized_{false};
        std::atomic<bool> shutdown_complete_{false};

        // Current training state
        std::atomic<double> active_temporal_seconds_{-1.0};
        std::atomic<TemporalFrameProgress> active_temporal_frame_{TemporalFrameProgress{0, 0}};
        std::atomic<int> current_iteration_{0};
        std::atomic<float> current_loss_{0.0f};

        // Monotonic, never rolls back. Incremented at the frozen persistent
        // commit boundaries and embedded in terminal MutationStamp context.
        std::uint64_t mutation_epoch_ = 0;
        // The elongation clamp that a committed step ended on.
        struct ElongationClamp {
            std::uint64_t epoch;
            int iter;
            float max_ratio;
            float min_thickness;
            bool crop_frozen;
            bool has_frozen;

            bool operator==(const ElongationClamp&) const = default;
        };
        // Lets steady-state steps skip a clamp of every Gaussian that would change nothing.
        std::optional<ElongationClamp> last_elongation_clamp_;
        // Where the last failed train_step stopped.
        MutationStamp failed_step_{};

        // Async callback system
        std::function<void()> callback_;
        std::atomic<bool> callback_busy_{false};
        cudaStream_t callback_stream_ = nullptr;

        // Dedicated stream for all training-thread GPU work, installed as the
        // thread's current stream in train().
        cudaStream_t training_stream_ = nullptr;

        // Non-blocking stream for on-demand GUI metric renders
        // (computeCameraMetrics, called from the UI thread). Lets PSNR/SSIM
        // tensor work overlap training and keeps the metric render's arena
        // frame off a device-sync fallback.
        cudaStream_t metrics_stream_ = nullptr;

        // Trainer↔viewer GPU handshake. Forward edge: params_ready_event_ marks
        // a consistent end-of-step parameter state; readers wait on it before
        // enqueuing reads (beginModelRead). Reverse edges: reader_done ring
        // events plus the viewer's exported release fence gate the next step's
        // in-place writes behind in-flight reads — GPU-side only, no CPU stall.
        // Lock order: render_mutex_ → stream_sync_mutex_ (leaf; only CUDA
        // record/wait calls under it).
        static constexpr size_t READER_DONE_RING = 8;
        cudaEvent_t params_ready_event_ = nullptr;
        bool params_ready_recorded_ = false;
        std::uint64_t params_ready_revision_ = 0;
        std::array<cudaEvent_t, READER_DONE_RING> reader_done_events_{};
        uint32_t reader_done_head_ = 0;
        uint32_t reader_done_pending_ = 0;
        cudaExternalSemaphore_t viewer_release_semaphore_ = nullptr;
        std::atomic<uint64_t> viewer_borrow_value_{0};
        uint64_t viewer_borrow_waited_ = 0;
        mutable std::mutex stream_sync_mutex_;

        // Sidecar (depth/normal) ready-events whose training-stream wait was
        // rejected: ownership moves here instead of destroying at the failure
        // site, since the stream may not be quiescent at that point. Reaped in
        // destroySyncPrimitives(), after shutdown() has synchronized
        // training_stream_. Only ever touched from the training thread (push)
        // and after it has joined (drain) — no lock needed.
        std::vector<cudaEvent_t> orphaned_sidecar_events_;

        void createCudaResources();
        void createSyncPrimitives();
        void destroySyncPrimitives();
        // Brings every row up to the last step: pending lazy Adam steps, then valid rotations when LiDAR priors are on.
        // Reading or rewriting the whole model outside the rasterizer needs it first. The caller keeps model
        // readers out; publish_settled_model does that itself and hands the result to the readers.
        void settle_model();
        void publish_settled_model();
        void recordParamsReady();
        void waitForModelReaders();
        void fitDepthAnchors(size_t cameras_with_depth);

        // Async loss readback: the periodic loss sample is copied D2H into a
        // small pinned ring and polled on later iterations instead of stalling
        // the pipeline with .item(). NaN/Inf detection lags by at most
        // LOSS_RING * LOSS_SYNC_INTERVAL iterations.
        static constexpr size_t LOSS_RING = 4;
        static constexpr int LOSS_SYNC_INTERVAL = 10;
        [[nodiscard]] static bool is_loss_readback_iteration(const int iter) {
            return iter % LOSS_SYNC_INTERVAL == 0 || iter == 1;
        }
        struct LossReadbackSlot {
            float* pinned = nullptr; // [loss, weight of the reported region]
            cudaEvent_t done = nullptr;
            int iter = 0;
            std::optional<core::TemporalFrameSample> temporal;
            bool in_flight = false;
        };
        std::array<LossReadbackSlot, LOSS_RING> loss_slots_{};
        size_t loss_slot_head_ = 0;
        cudaEvent_t first_training_step_event_ = nullptr;
        enum class FirstTrainingStep { NotRecorded,
                                       Recorded,
                                       Complete };
        mutable std::atomic<FirstTrainingStep> first_training_step_{FirstTrainingStep::NotRecorded};

        // Always-compiled fault-injection seam used only by the OOM
        // recovery tests. Empty in production, where cudaDeviceSynchronize is
        // called directly.
        std::function<cudaError_t()> recovery_sync_for_testing_;

        // `region_weight` is the pixel weight behind a crop box loss; a sample whose view
        // misses the box is not reported.
        core::Tensor report_region_image_loss(const core::Tensor& corrected, const core::Tensor& raw,
                                              const core::Tensor& target, const core::Tensor& mask,
                                              const core::Tensor& region, const core::Tensor& structure_map,
                                              const core::param::OptimizationParameters& params, int iteration,
                                              const core::Tensor& mask_regularization_loss = {});
        void submitLossReadback(const lfs::core::Tensor& total_loss, int iter,
                                const lfs::core::Tensor& region_weight = {});
        std::expected<void, std::string> harvestLossReadbacks(bool drain, bool in_controller_phase);

        int invisible_iteration_streak_ = 0;
        bool depth_seed_init_completed_ = false;
        [[nodiscard]] std::optional<lfs::Error> check_invisible_iteration(int iter);

        // Python control scripts (file paths) to execute before training starts
        std::vector<std::filesystem::path> python_scripts_;

        std::function<void()> on_iteration_start_;
        std::function<void(int)> on_paused_;
        std::function<bool()> exportable_densify_barrier_begin_;
        std::function<bool()> exportable_densify_barrier_end_;
        int exportable_densify_barrier_depth_ = 0;
        GTLoadConfigSnapshot gt_load_config_snapshot_;
    };

    enum class StaleTrainerDefaultRecovery : std::uint8_t {
        FailLoudly,
        RelocateAndFirstSave,
    };

    [[nodiscard]] constexpr StaleTrainerDefaultRecovery
    stale_trainer_default_recovery(
        const bool adopt_container_identity,
        const bool open_failed,
        const std::optional<lfs::ErrorCode> save_error) noexcept {
        if (!adopt_container_identity) {
            return StaleTrainerDefaultRecovery::FailLoudly;
        }
        if (open_failed ||
            save_error == lfs::ErrorCode::Unsupported) {
            return StaleTrainerDefaultRecovery::
                RelocateAndFirstSave;
        }
        return StaleTrainerDefaultRecovery::FailLoudly;
    }

    [[nodiscard]] lfs::Result<std::filesystem::path>
    relocate_unreadable_trainer_default_project(
        const std::filesystem::path& destination,
        const lfs::Error& cause);

    // Test hooks for the crop box damping masks.
    struct TrainerCropboxMaskTestAccess {
        static void refresh(Trainer& t) { t.refresh_cropbox_snapshot(); }
        static void install_view(Trainer& t, core::SplatData& model, AdamOptimizer& optimizer,
                                 const core::Camera& camera) {
            t.install_cropbox_view_damping(model, optimizer, camera);
        }
        static void install_score(Trainer& t, core::SplatData& model, AdamOptimizer& optimizer) {
            t.install_cropbox_score_damping(model, optimizer);
        }
        static void set_cropbox_lr_scale(Trainer& t, float scale) {
            t.params_.optimization.cropbox_lr_scale = scale;
        }
        [[nodiscard]] static bool contains_camera(const Trainer& t, const core::Camera& camera) {
            return t.cropbox_contains_camera(camera);
        }
        [[nodiscard]] static const std::optional<TrainingCropBoxGeometry>& snapshot(const Trainer& t) {
            return t.cropbox_;
        }
    };
} // namespace lfs::training
