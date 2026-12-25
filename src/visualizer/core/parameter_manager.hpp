/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"
#include "core/export.hpp"
#include "core/optimization_step_schedule.hpp"
#include "core/parameters.hpp"
#include "io/project_chapters.hpp"
#include <array>
#include <atomic>
#include <expected>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace lfs::core {
    class Scene;
}

namespace lfs::vis {

    // Session defaults come from the most recent explicit source (CLI, JSON, checkpoint/import); current params are user-editable.
    class LFS_VIS_API ParameterManager {
    public:
        class PreparedAutoScale {
        private:
            friend class ParameterManager;
            std::array<lfs::core::param::OptimizationParameters, 3> candidates_;
            lfs::io::project::TemporalAutoStates temporal_auto_;
            std::uint64_t source_serial_ = 0;
            bool mrnf_steps_pinned_ = false;
            bool changed_ = false;
        };

        struct StepScheduleEligibility {
            bool temporal = false;
            bool undistort = false;
            std::optional<size_t> effective_count;

            friend bool operator==(const StepScheduleEligibility&,
                                   const StepScheduleEligibility&) = default;
        };

        struct StepScheduleState {
            std::array<nlohmann::json, 3> schedules;
            lfs::io::project::TemporalAutoStates temporal_auto;

            [[nodiscard]] size_t estimatedDynamicBytes() const;

            friend bool operator==(const StepScheduleState&, const StepScheduleState&) = default;
        };

        enum class AutoScaleCommitResult : uint8_t {
            Unchanged,
            Applied,
            Stale,
        };

        std::expected<void, std::string> ensureLoaded();

        [[nodiscard]] lfs::core::param::OptimizationParameters& getCurrentParams(std::string_view strategy);
        [[nodiscard]] const lfs::core::param::OptimizationParameters& getCurrentParams(std::string_view strategy) const;
        [[nodiscard]] lfs::core::param::OptimizationParameters copySessionParams(std::string_view strategy = {});

        [[nodiscard]] lfs::core::param::DatasetConfig& getDatasetConfig() { return dataset_config_; }
        [[nodiscard]] const lfs::core::param::DatasetConfig& getDatasetConfig() const { return dataset_config_; }
        [[nodiscard]] lfs::core::param::DatasetConfig copyDatasetConfig() const {
            std::lock_guard lock(params_mutex_);
            return dataset_config_;
        }
        void setDatasetConfig(lfs::core::param::DatasetConfig config) {
            std::lock_guard lock(params_mutex_);
            dataset_config_ = std::move(config);
        }
        void setDatasetDataPathAndCameraMasks(std::filesystem::path data_path,
                                              std::vector<lfs::core::param::CameraMaskSpec> specs) {
            std::lock_guard lock(params_mutex_);
            dataset_config_.data_path = std::move(data_path);
            dataset_config_.camera_masks = std::move(specs);
        }
        void setDatasetCameraMasks(std::vector<lfs::core::param::CameraMaskSpec> specs) {
            std::lock_guard lock(params_mutex_);
            dataset_config_.camera_masks = std::move(specs);
        }
        template <typename F>
        decltype(auto) modifyDatasetConfig(F&& fn) {
            std::lock_guard lock(params_mutex_);
            return fn(dataset_config_);
        }

        // Reset current to session defaults
        void resetToDefaults(std::string_view strategy = "");

        // Restore built-in defaults and clear cached dataset configuration.
        void clearSession();
        void restoreActiveParamsIfUnchanged(std::uint64_t serial, const lfs::core::param::OptimizationParameters& accepted);

        // Set or replace session defaults from explicit params.
        void setSessionDefaults(const lfs::core::param::TrainingParameters& params);

        // Set current params (e.g., from loaded checkpoint)

        // Import params: overwrites both session and current for active strategy
        void importParams(const lfs::core::param::OptimizationParameters& params);

        // Parse and validate an editable configuration file without mutating live state.
        [[nodiscard]] std::expected<lfs::core::param::TrainingParameters, lfs::Error> previewConfigFileImport(
            const std::filesystem::path& path, bool import_dataset = true, bool temporal_training = false) const;

        // Import editable configuration, preserving loaded dataset paths and omitted fields.
        std::expected<void, lfs::Error> importConfigFile(const std::filesystem::path& path, bool import_dataset = true, bool temporal_training = false);

        // Import a fully resolved training configuration (e.g., checkpoint restore).
        void importTrainingParams(const lfs::core::param::TrainingParameters& params, bool mask_mode_explicit = true);

        [[nodiscard]] const std::string& getActiveStrategy() const { return active_strategy_; }
        void setActiveStrategy(std::string_view strategy);

        [[nodiscard]] lfs::core::param::OptimizationParameters& getActiveParams();
        [[nodiscard]] const lfs::core::param::OptimizationParameters& getActiveParams() const;

        [[nodiscard]] static float imageCountScaler(size_t image_count) noexcept;
        [[nodiscard]] static size_t temporalTargetIterations(size_t distinct_times);
        // Whether the trainer is inside a run. Such a run keeps the schedule it started with.
        [[nodiscard]] static bool runInProgress();
        // The classic schedule for parameters that hold the automatic one, with the steps the user edited scaled to it.
        [[nodiscard]] static lfs::core::param::OptimizationParameters classicSchedule(
            const lfs::core::param::OptimizationParameters& automatic);
        // Puts MRNF on the classic schedule, for a user who takes over the steps. Does nothing during a run.
        void useClassicSchedule();
        // Switches MRNF to the fast or the linear schedule. Fast discards a typed iteration count and the step lock of
        // the command line. Does nothing for other strategies, unknown names and during a run.
        void setTrainingSchedule(std::string_view schedule);
        // Lets auto-scaling replace default steps that came from a config file or an older project.
        void releaseImportedSteps();
        [[nodiscard]] bool isCliStepLocked(std::string_view strategy) const;
        [[nodiscard]] StepScheduleState captureStepScheduleState() const;
        [[nodiscard]] bool canRestoreStepScheduleState(
            const StepScheduleState& expected_current,
            const StepScheduleState& target) const;
        [[nodiscard]] bool restoreStepScheduleStateIfMatching(
            const StepScheduleState& expected_current,
            const StepScheduleState& target);

        // `default_mask_from_camera_masks`: removing the last camera mask turns masking off again.
        void bindTrainingDataset(core::param::DatasetConfig dataset, bool temporal, bool restoring_project = false,
                                 bool default_mask = false, bool default_mask_from_camera_masks = false);
        [[nodiscard]] bool temporalAutoManual() const;
        [[nodiscard]] PreparedAutoScale prepareAutoScaleSteps(
            size_t image_count, std::optional<size_t> temporal_distinct_times = std::nullopt,
            bool resume_manual = false) const;
        [[nodiscard]] AutoScaleCommitResult commitAutoScaleSteps(PreparedAutoScale prepared);
        void autoScaleSteps(size_t image_count, const core::Scene* temporal_scene = nullptr, bool resume_manual = false);

        [[nodiscard]] lfs::core::param::TrainingParameters createForDataset(
            const std::filesystem::path& data_path,
            const std::filesystem::path& output_path) const;

        [[nodiscard]] bool applyDatasetMaskDefault(bool dataset_has_masks, bool preview = false,
                                                   bool from_camera_masks = false);
        void syncCameraMaskAutoMode(bool has_camera_masks,
                                    bool any_dataset_file_mask,
                                    bool any_camera_has_alpha);
        void clearCameraMasksAndReconcile();
        using CameraMaskAutoState = std::array<bool, lfs::io::project::temporal_auto_roles.size()>;
        [[nodiscard]] CameraMaskAutoState captureCameraMaskAutoState() const {
            std::lock_guard lock(params_mutex_);
            return mask_mode_auto_from_camera_masks_;
        }
        void restoreCameraMaskAutoState(const CameraMaskAutoState& state) {
            std::lock_guard lock(params_mutex_);
            mask_mode_auto_from_camera_masks_ = state;
        }

        [[nodiscard]] bool isLoaded() const { return loaded_; }

        [[nodiscard]] lfs::Result<lfs::io::project::ParameterManagerSnapshot>
        capturePendingProjectState() const;
        [[nodiscard]] static lfs::Result<void>
        validatePendingProjectState(
            const lfs::io::project::ParameterManagerSnapshot& snapshot);
        // Restores only ParameterManager's role-qualified next-run/session
        // values. It deliberately has no TrainerManager dependency and cannot
        // alter an active trainer.
        lfs::Result<void> restorePendingProjectState(
            const lfs::io::project::ParameterManagerSnapshot& snapshot);
        // Phase-B install for a snapshot already accepted by
        // validatePendingProjectState during transactional project-open Phase A.
        void installValidatedPendingProjectState(
            const lfs::io::project::ParameterManagerSnapshot& snapshot);

        void markDirty() {
            dirty_serial_.fetch_add(1, std::memory_order_acq_rel);
            dirty_.store(true, std::memory_order_release);
        }
        [[nodiscard]] bool isDirty() const { return dirty_.load(std::memory_order_acquire); }
        bool consumeDirty() { return dirty_.exchange(false, std::memory_order_acq_rel); }
        [[nodiscard]] std::uint64_t dirtySerial() const {
            return dirty_serial_.load(std::memory_order_acquire);
        }
        [[nodiscard]] std::uint64_t scheduleRevision() const noexcept {
            return schedule_revision_.load(std::memory_order_acquire);
        }
        void bumpScheduleRevision() noexcept {
            schedule_revision_.fetch_add(1, std::memory_order_acq_rel);
        }
        void clearDirtyIfUnchanged(const std::uint64_t serial) {
            if (dirty_serial_.load(std::memory_order_acquire) == serial)
                dirty_.store(false, std::memory_order_release);
        }

        [[nodiscard]] lfs::core::param::OptimizationParameters copyActiveParams() const {
            std::lock_guard lock(params_mutex_);
            return getActiveParams();
        }

        template <typename F>
        void modifyActiveParams(F&& fn, std::optional<std::string_view> manual_temporal_strategy = std::nullopt) {
            bool reconcile_needed = false;
            const bool run_in_progress = runInProgress();
            {
                std::lock_guard lock(params_mutex_);
                lfs::io::project::TemporalAutoState* state = nullptr;
                std::optional<nlohmann::json> source;
                if (manual_temporal_strategy) {
                    state = &temporal_auto_[temporalRoleIndex(*manual_temporal_strategy)];
                    if (!state->source)
                        source = core::param::capture_step_schedule(getCurrentParams(*manual_temporal_strategy));
                }
                const std::string previous_strategy = active_strategy_;
                auto& active = getActiveParams();
                const auto previous_mask_modes = maskModesLocked();
                const bool previous_undistort = active.undistort;
                const float previous_image_scaler = active.image_count_scaler;
                const std::string previous_schedule = active.training_schedule;
                const bool previous_scaler_enabled = active.steps_scaler > 0.0f;
                const bool previous_automatic_support = mrnf_current_.supports_automatic_schedule();
                std::optional<lfs::core::param::OptimizationParameters> automatic;
                if (mrnf_current_.fast_schedule && !run_in_progress)
                    automatic = mrnf_current_;
                fn(active);
                const bool training_schedule_changed = active.training_schedule != previous_schedule;
                if (automatic)
                    leaveAutomaticScheduleOnIterationEdit(*automatic);
                if (training_schedule_changed && !run_in_progress && &active == &mrnf_current_)
                    applyTrainingScheduleLocked(std::string(active.training_schedule));
                const auto mask_modes = maskModesLocked();
                for (size_t role = 0; role < mask_modes.size(); ++role) {
                    if (mask_modes[role] != previous_mask_modes[role]) {
                        mask_mode_explicit_[role] = true;
                        mask_mode_auto_from_camera_masks_[role] = false;
                    }
                }
                const auto& updated_active = getActiveParams();
                const bool strategy_changed = active_strategy_ != previous_strategy;
                const bool undistort_changed = updated_active.undistort != previous_undistort;
                const bool automatic_support_changed =
                    mrnf_current_.supports_automatic_schedule() != previous_automatic_support;
                const bool baseline_changed = strategy_changed || automatic_support_changed ||
                                              training_schedule_changed ||
                                              updated_active.image_count_scaler != previous_image_scaler ||
                                              (updated_active.steps_scaler > 0.0f) != previous_scaler_enabled;
                if (baseline_changed)
                    bumpScheduleRevision();
                reconcile_needed = undistort_changed || strategy_changed || automatic_support_changed ||
                                   training_schedule_changed;
                if (state) {
                    if (source)
                        state->source = std::move(source);
                    state->manual = true;
                }
                markDirty();
            }
            if (reconcile_needed)
                requestScheduleReconciliation();
        }

        void setAutoScheduleReconcileCallback(std::function<void()> callback) {
            std::lock_guard lock(auto_schedule_callback_mutex_);
            auto_schedule_reconcile_callback_ = std::move(callback);
        }

    private:
        // Call without params_mutex_.
        void requestScheduleReconciliation() const {
            std::function<void()> callback;
            {
                std::lock_guard lock(auto_schedule_callback_mutex_);
                callback = auto_schedule_reconcile_callback_;
            }
            if (callback)
                callback();
        }
        [[nodiscard]] StepScheduleState captureStepScheduleStateLocked() const;
        [[nodiscard]] std::optional<std::array<lfs::core::param::OptimizationParameters, 3>>
        buildRestoredStepScheduleCandidatesLocked(
            const StepScheduleState& expected_current,
            const StepScheduleState& target) const;
        static size_t temporalRoleIndex(std::string_view strategy);
        // A typed iteration count selects the classic schedule. `before` is the MRNF preset before the edit.
        void leaveAutomaticScheduleOnIterationEdit(const lfs::core::param::OptimizationParameters& before);
        // Gives MRNF the steps of the named schedule.
        void applyTrainingScheduleLocked(std::string_view schedule);
        // Current mask modes in temporal_auto_roles order.
        [[nodiscard]] std::array<lfs::core::param::MaskMode, lfs::io::project::temporal_auto_roles.size()>
        maskModesLocked() const;
        lfs::io::project::TemporalAutoStates temporal_auto_;
        std::filesystem::path temporal_auto_dataset_;
        bool loaded_ = false;
        std::optional<std::string> cli_step_locked_strategy_;
        // The MRNF steps come from a config file or an older project, so auto-scaling keeps the classic schedule. A count
        // the user types selects the linear schedule instead.
        bool mrnf_steps_pinned_ = false;
        std::string active_strategy_ = std::string(lfs::core::param::kStrategyMRNF);

        // Session defaults
        lfs::core::param::OptimizationParameters mcmc_session_;
        lfs::core::param::OptimizationParameters mrnf_session_;
        lfs::core::param::OptimizationParameters igs_session_;

        // Current params (user-editable)
        lfs::core::param::OptimizationParameters mcmc_current_;
        lfs::core::param::OptimizationParameters mrnf_current_;
        lfs::core::param::OptimizationParameters igs_current_;

        // Logical REFS bindings are part of each role, not derivable from
        // the path-bearing runtime parameter structs. Keep them alongside
        // the live slots so a training safe-point can preserve inactive
        // sessions without consulting serialized PRMS.
        lfs::io::project::ParameterManagerSnapshot::
            ReferenceBindings mcmc_session_references_;
        lfs::io::project::ParameterManagerSnapshot::
            ReferenceBindings mrnf_session_references_;
        lfs::io::project::ParameterManagerSnapshot::
            ReferenceBindings igs_session_references_;
        lfs::io::project::ParameterManagerSnapshot::
            ReferenceBindings mcmc_current_references_;
        lfs::io::project::ParameterManagerSnapshot::
            ReferenceBindings mrnf_current_references_;
        lfs::io::project::ParameterManagerSnapshot::
            ReferenceBindings igs_current_references_;

        // Dataset config (CLI overrides JSON defaults)
        lfs::core::param::DatasetConfig dataset_config_;
        lfs::core::param::ServerConfig server_config_;
        std::vector<lfs::core::param::OutputFormat> export_formats_;

        mutable std::mutex params_mutex_;
        // Per temporal_auto_roles entry: the user, CLI or an imported value chose the mask mode.
        // Follows editable session state across dataset reloads; reset and clear drop the choice.
        std::array<bool, lfs::io::project::temporal_auto_roles.size()> mask_mode_explicit_{};
        // Tracks mask modes automatically promoted from None -> Ignore solely because UI static
        // camera masks were added, so clearing them only reverts automatic promotion.
        std::array<bool, lfs::io::project::temporal_auto_roles.size()> mask_mode_auto_from_camera_masks_{};
        mutable std::mutex auto_schedule_callback_mutex_;
        std::function<void()> auto_schedule_reconcile_callback_;
        std::atomic<bool> dirty_{false};
        std::atomic<std::uint64_t> dirty_serial_{0};
        std::atomic<std::uint64_t> schedule_revision_{0};
    };

} // namespace lfs::vis
