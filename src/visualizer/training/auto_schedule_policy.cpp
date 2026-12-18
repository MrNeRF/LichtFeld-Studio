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
                (!options.force && !options.temporal && static_manual_override_)) {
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

        std::optional<size_t> temporal_times;
        size_t image_count = 0;
        if (options.temporal) {
            auto times = scene.getProspectiveTrainingCaptureTimes(options.mask_overrides);
            if (!times) {
                prepared.outcome_ = Outcome::Failed;
                prepared.error_ = std::string(times.error().user_message());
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
                .strategy = active.strategy,
                .camera_list_generation = scene.cameraListGeneration(),
                .camera_training_generation = scene.cameraTrainingGeneration() +
                                              static_cast<std::uint64_t>(options.mask_will_change),
            };
        } else {
            image_count = scene.getProspectiveTrainingViewCount(active.undistort, options.mask_overrides);
            if (image_count == 0) {
                prepared.outcome_ = Outcome::Skipped;
                return prepared;
            }
            prepared.marker_ = Prepared::Marker{
                .temporal = false,
                .static_count = image_count,
                .strategy = {},
            };
        }

        {
            std::lock_guard lock(mutex_);
            if (revision_ != prepared.policy_revision_) {
                prepared.outcome_ = Outcome::Stale;
                return prepared;
            }
            if (!options.force && unresolved_error_.empty() && marker_ &&
                *marker_ == prepared.marker_) {
                prepared.outcome_ = Outcome::Unchanged;
                return prepared;
            }
        }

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

    AutoSchedulePolicy::Result AutoSchedulePolicy::commit(
        ParameterManager& parameters, Prepared prepared) {
        if (prepared.outcome_ != Outcome::Applied) {
            return Result{.outcome = prepared.outcome_, .error = std::move(prepared.error_)};
        }

        std::lock_guard lock(mutex_);
        if (revision_ != prepared.policy_revision_)
            return Result{.outcome = Outcome::Stale, .error = {}};
        const auto committed = parameters.commitAutoScaleSteps(std::move(*prepared.parameters_));
        if (committed == ParameterManager::AutoScaleCommitResult::Stale)
            return Result{.outcome = Outcome::Stale, .error = {}};

        const bool error_cleared = !unresolved_error_.empty();
        marker_ = std::move(prepared.marker_);
        unresolved_error_.clear();
        ++revision_;
        return Result{
            .outcome = committed == ParameterManager::AutoScaleCommitResult::Applied
                           ? Outcome::Applied
                           : Outcome::Unchanged,
            .error = {},
            .observable_state_changed = error_cleared ||
                                        committed == ParameterManager::AutoScaleCommitResult::Applied,
        };
    }

    AutoSchedulePolicy::Result AutoSchedulePolicy::recordFailure(Prepared prepared) {
        if (prepared.outcome_ != Outcome::Failed)
            return Result{.outcome = prepared.outcome_, .error = std::move(prepared.error_)};
        std::lock_guard lock(mutex_);
        if (revision_ != prepared.policy_revision_)
            return Result{.outcome = Outcome::Stale, .error = {}};
        const bool changed = unresolved_error_ != prepared.error_;
        unresolved_error_ = prepared.error_;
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
        unresolved_error_.clear();
        ++revision_;
    }

    void AutoSchedulePolicy::clearSession() {
        std::lock_guard lock(mutex_);
        marker_.reset();
        marker_dataset_.clear();
        static_manual_override_ = false;
        unresolved_error_.clear();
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
        return unresolved_error_;
    }

    std::uint64_t AutoSchedulePolicy::generation() const {
        std::lock_guard lock(mutex_);
        return revision_;
    }

    bool AutoSchedulePolicy::shouldRelock(const bool locked, const bool temporal_manual) const {
        std::lock_guard lock(mutex_);
        return locked_ != locked || (locked && temporal_manual);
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
