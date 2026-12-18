/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "auto_schedule_policy.hpp"

namespace lfs::vis {

    AutoSchedulePolicy::Prepared AutoSchedulePolicy::prepare(
        ParameterManager& parameters, const core::Scene& scene,
        const PrepareOptions& options) {
        Prepared prepared;
        {
            std::lock_guard lock(mutex_);
            if (suspension_depth_ > 0) {
                reconciliation_pending_ = true;
                prepared.outcome_ = Outcome::Skipped;
                return prepared;
            }
            if (!options.eligible || (!options.force && !locked_) ||
                (!options.force && !options.temporal && !options.resume_manual && static_manual_override_)) {
                prepared.outcome_ = Outcome::Skipped;
                return prepared;
            }
            prepared.policy_revision_ = revision_;
        }

        if (!options.force && options.temporal && parameters.temporalAutoManual()) {
            prepared.outcome_ = Outcome::Skipped;
            return prepared;
        }
        const auto active = parameters.copyActiveParams();
        const auto schedule_revision = parameters.scheduleRevision();
        const auto list_gen = scene.cameraListGeneration();
        const auto training_gen = scene.cameraTrainingGeneration();
        const bool effective_undistort = !options.temporal && active.undistort;

        if (!options.force && options.mask_overrides.empty() && !options.mask_will_change) {
            std::lock_guard lock(mutex_);
            if (revision_ != prepared.policy_revision_) {
                prepared.outcome_ = Outcome::Stale;
                return prepared;
            }
            if (!unresolved_error_ && marker_ && marker_->generation_tracked &&
                marker_->temporal == options.temporal &&
                marker_->undistort == effective_undistort &&
                marker_->strategy == active.strategy &&
                marker_->camera_list_generation == list_gen &&
                marker_->camera_training_generation == training_gen &&
                marker_->schedule_revision == schedule_revision &&
                (options.temporal ||
                 parameters.isCliStepLocked(active.strategy) ||
                 active.image_count_scaler == ParameterManager::imageCountScaler(marker_->static_count))) {
                prepared.outcome_ = Outcome::Unchanged;
                return prepared;
            }
        }

        std::optional<size_t> temporal_times;
        size_t image_count = 0;
        if (options.temporal) {
            auto times = scene.getProspectiveTrainingCaptureTimes(options.mask_overrides);
            if (!times) {
                prepared.outcome_ = Outcome::Failed;
                prepared.error_ = std::string(times.error().user_message());
                prepared.param_serial_ = parameters.dirtySerial();
                return prepared;
            }
            image_count = scene.getProspectiveTrainingViewCount(false, options.mask_overrides);
            if (image_count == 0 || times->empty()) {
                prepared.outcome_ = Outcome::Skipped;
                return prepared;
            }
            temporal_times = times->size();
            prepared.marker_ = Prepared::Marker{
                .temporal = true,
                .undistort = false,
                .static_count = 0,
                .strategy = active.strategy,
                .camera_list_generation = list_gen,
                .camera_training_generation = training_gen +
                                              static_cast<std::uint64_t>(options.mask_will_change),
                .schedule_revision = schedule_revision,
                .generation_tracked = true,
            };
        } else {
            image_count = scene.getProspectiveTrainingViewCount(effective_undistort, options.mask_overrides);
            if (image_count == 0) {
                prepared.outcome_ = Outcome::Skipped;
                return prepared;
            }
            prepared.marker_ = Prepared::Marker{
                .temporal = false,
                .undistort = effective_undistort,
                .static_count = image_count,
                .strategy = active.strategy,
                .camera_list_generation = list_gen,
                .camera_training_generation = training_gen +
                                              static_cast<std::uint64_t>(options.mask_will_change),
                .schedule_revision = schedule_revision,
                .generation_tracked = true,
            };
        }

        const bool active_scaler_matches =
            options.temporal ||
            parameters.isCliStepLocked(active.strategy) ||
            active.image_count_scaler == ParameterManager::imageCountScaler(image_count);
        {
            std::lock_guard lock(mutex_);
            if (revision_ != prepared.policy_revision_) {
                prepared.outcome_ = Outcome::Stale;
                return prepared;
            }
            const bool same_exact = marker_ && *marker_ == prepared.marker_ && active_scaler_matches;
            const bool same_static_count =
                !options.temporal && marker_ && !marker_->temporal &&
                marker_->static_count == image_count &&
                marker_->undistort == effective_undistort &&
                marker_->strategy == active.strategy &&
                marker_->schedule_revision == schedule_revision &&
                active_scaler_matches;
            if (!options.force && !unresolved_error_ && (same_exact || same_static_count)) {
                if (options.mask_will_change && (!marker_ || *marker_ != prepared.marker_)) {
                    prepared.marker_only_ = true;
                    prepared.outcome_ = Outcome::Applied;
                    return prepared;
                }
                prepared.outcome_ = Outcome::Unchanged;
                return prepared;
            }
        }

        prepared.param_serial_ = parameters.dirtySerial();
        prepared.clear_static_manual_override_ = !options.temporal && options.resume_manual;
        try {
            prepared.parameters_.emplace(
                parameters.prepareAutoScaleSteps(image_count, temporal_times, options.resume_manual));
            prepared.outcome_ = Outcome::Applied;
        } catch (const std::invalid_argument& error) {
            prepared.outcome_ = Outcome::Failed;
            prepared.error_ = error.what();
        }
        return prepared;
    }

    AutoSchedulePolicy::Prepared AutoSchedulePolicy::prepareForCount(
        ParameterManager& parameters, const size_t image_count,
        const PrepareOptions& options) {
        Prepared prepared;
        {
            std::lock_guard lock(mutex_);
            if (suspension_depth_ > 0) {
                reconciliation_pending_ = true;
                prepared.outcome_ = Outcome::Skipped;
                return prepared;
            }
            if (!options.eligible || (!options.force && !locked_) ||
                (!options.force && !options.resume_manual && static_manual_override_)) {
                prepared.outcome_ = Outcome::Skipped;
                return prepared;
            }
            prepared.policy_revision_ = revision_;
        }
        if (image_count == 0) {
            prepared.outcome_ = Outcome::Skipped;
            return prepared;
        }

        const auto active = parameters.copyActiveParams();
        const auto schedule_revision = parameters.scheduleRevision();
        prepared.marker_ = Prepared::Marker{
            .temporal = false,
            .undistort = active.undistort,
            .static_count = image_count,
            .strategy = active.strategy,
            .camera_list_generation = 0,
            .camera_training_generation = 0,
            .schedule_revision = schedule_revision,
            .generation_tracked = false,
        };
        const bool active_scaler_matches =
            parameters.isCliStepLocked(active.strategy) ||
            active.image_count_scaler == ParameterManager::imageCountScaler(image_count);
        {
            std::lock_guard lock(mutex_);
            if (revision_ != prepared.policy_revision_) {
                prepared.outcome_ = Outcome::Stale;
                return prepared;
            }
            if (!options.force && !options.resume_manual && !unresolved_error_ && marker_ &&
                !marker_->temporal && marker_->static_count == image_count &&
                marker_->undistort == active.undistort &&
                marker_->strategy == active.strategy &&
                marker_->schedule_revision == schedule_revision &&
                active_scaler_matches) {
                prepared.outcome_ = Outcome::Unchanged;
                return prepared;
            }
        }

        prepared.param_serial_ = parameters.dirtySerial();
        prepared.clear_static_manual_override_ = options.resume_manual;
        try {
            prepared.parameters_.emplace(
                parameters.prepareAutoScaleSteps(image_count, std::nullopt, options.resume_manual));
            prepared.outcome_ = Outcome::Applied;
        } catch (const std::invalid_argument& error) {
            prepared.outcome_ = Outcome::Failed;
            prepared.error_ = error.what();
        }
        return prepared;
    }

    AutoSchedulePolicy::Result AutoSchedulePolicy::commit(
        ParameterManager& parameters, Prepared prepared) {
        if (prepared.outcome_ != Outcome::Applied) {
            return Result{.outcome = prepared.outcome_, .error = std::move(prepared.error_)};
        }

        std::lock_guard lock(mutex_);
        if (revision_ != prepared.policy_revision_)
            return Result{.outcome = Outcome::Stale, .error = {}};
        if (prepared.marker_only_) {
            marker_ = std::move(prepared.marker_);
            ++revision_;
            return Result{
                .outcome = Outcome::Unchanged,
                .error = {},
                .observable_state_changed = false,
            };
        }
        const auto committed = parameters.commitAutoScaleSteps(std::move(*prepared.parameters_));
        if (committed == ParameterManager::AutoScaleCommitResult::Stale)
            return Result{.outcome = Outcome::Stale, .error = {}};

        const bool error_cleared = unresolved_error_.has_value();
        const bool override_cleared = prepared.clear_static_manual_override_ && static_manual_override_;
        if (prepared.clear_static_manual_override_)
            static_manual_override_ = false;
        marker_ = std::move(prepared.marker_);
        unresolved_error_.reset();
        ++revision_;
        return Result{
            .outcome = committed == ParameterManager::AutoScaleCommitResult::Applied
                           ? Outcome::Applied
                           : Outcome::Unchanged,
            .error = {},
            .observable_state_changed = error_cleared || override_cleared ||
                                        committed == ParameterManager::AutoScaleCommitResult::Applied,
        };
    }

    AutoSchedulePolicy::Result AutoSchedulePolicy::recordFailure(Prepared prepared) {
        if (prepared.outcome_ != Outcome::Failed)
            return Result{.outcome = prepared.outcome_, .error = std::move(prepared.error_)};
        std::lock_guard lock(mutex_);
        if (revision_ != prepared.policy_revision_)
            return Result{.outcome = Outcome::Stale, .error = {}};
        const bool changed = !unresolved_error_ || unresolved_error_->message != prepared.error_;
        unresolved_error_ = UnresolvedError{
            .message = prepared.error_,
            .param_serial = prepared.param_serial_,
            .automatic = true,
        };
        if (changed)
            ++revision_;
        return Result{
            .outcome = Outcome::Failed,
            .error = std::move(prepared.error_),
            .observable_state_changed = changed,
        };
    }

    void AutoSchedulePolicy::bindDataset(const std::filesystem::path& path) {
        std::lock_guard lock(mutex_);
        bindDatasetLocked(path);
    }

    void AutoSchedulePolicy::bindDatasetLocked(const std::filesystem::path& path) {
        if (marker_dataset_ == path)
            return;
        marker_dataset_ = path;
        marker_.reset();
        static_manual_override_ = false;
        unresolved_error_.reset();
        ++revision_;
    }

    void AutoSchedulePolicy::clearSession() {
        std::lock_guard lock(mutex_);
        marker_.reset();
        marker_dataset_.clear();
        static_manual_override_ = false;
        unresolved_error_.reset();
        ++revision_;
    }

    void AutoSchedulePolicy::invalidateMarker() {
        std::lock_guard lock(mutex_);
        if (!marker_)
            return;
        marker_.reset();
        ++revision_;
    }

    void AutoSchedulePolicy::syncMarkerToRestoredSchedule(
        const ParameterManager& parameters, const core::Scene& scene, const bool temporal) {
        const auto active = parameters.copyActiveParams();
        const bool effective_undistort = !temporal && active.undistort;
        const size_t static_count = temporal ? 0 : scene.getActiveTrainingViewCount(effective_undistort);
        Prepared::Marker synced{
            .temporal = temporal,
            .undistort = effective_undistort,
            .static_count = static_count,
            .strategy = active.strategy,
            .camera_list_generation = scene.cameraListGeneration(),
            .camera_training_generation = scene.cameraTrainingGeneration(),
            .schedule_revision = parameters.scheduleRevision(),
            .generation_tracked = true,
        };
        std::lock_guard lock(mutex_);
        marker_ = std::move(synced);
        unresolved_error_.reset();
        reconciliation_pending_ = false;
        ++revision_;
    }

    bool AutoSchedulePolicy::locked() const {
        std::lock_guard lock(mutex_);
        return locked_;
    }

    void AutoSchedulePolicy::setLocked(const bool locked) {
        std::lock_guard lock(mutex_);
        if (locked_ == locked)
            return;
        locked_ = locked;
        ++revision_;
    }

    bool AutoSchedulePolicy::staticManualOverride() const {
        std::lock_guard lock(mutex_);
        return static_manual_override_;
    }

    void AutoSchedulePolicy::setStaticManualOverride(const bool manual) {
        std::lock_guard lock(mutex_);
        if (static_manual_override_ == manual)
            return;
        static_manual_override_ = manual;
        ++revision_;
    }

    void AutoSchedulePolicy::clearStaticManualOverrideAndMarker() {
        std::lock_guard lock(mutex_);
        if (!static_manual_override_ && !marker_)
            return;
        static_manual_override_ = false;
        marker_.reset();
        ++revision_;
    }

    std::string AutoSchedulePolicy::unresolvedError() const {
        std::lock_guard lock(mutex_);
        return unresolved_error_ ? unresolved_error_->message : std::string{};
    }

    bool AutoSchedulePolicy::clearUnresolvedError() {
        std::lock_guard lock(mutex_);
        if (!unresolved_error_)
            return false;
        unresolved_error_.reset();
        ++revision_;
        return true;
    }

    bool AutoSchedulePolicy::clearUnresolvedErrorIfObsolete(
        const bool manual_mode, const bool manual_valid) {
        std::lock_guard lock(mutex_);
        if (!unresolved_error_)
            return false;
        if (!manual_valid)
            return false;
        if (!manual_mode && locked_ && !static_manual_override_)
            return false;
        unresolved_error_.reset();
        ++revision_;
        return true;
    }

    std::uint64_t AutoSchedulePolicy::generation() const {
        std::lock_guard lock(mutex_);
        return revision_;
    }

    bool AutoSchedulePolicy::shouldRelock(const bool locked, const bool temporal_manual) const {
        std::lock_guard lock(mutex_);
        return locked_ != locked || (locked && (temporal_manual || static_manual_override_));
    }

    void AutoSchedulePolicy::finishRelock() {
        std::lock_guard lock(mutex_);
        locked_ = true;
        static_manual_override_ = false;
        ++revision_;
    }

    void AutoSchedulePolicy::suspend() {
        std::lock_guard lock(mutex_);
        ++suspension_depth_;
    }

    bool AutoSchedulePolicy::resume() {
        std::lock_guard lock(mutex_);
        if (suspension_depth_ == 0)
            return false;
        --suspension_depth_;
        if (suspension_depth_ != 0 || !reconciliation_pending_)
            return false;
        reconciliation_pending_ = false;
        return true;
    }

} // namespace lfs::vis
