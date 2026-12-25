/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "parameter_manager.hpp"
#include "core/logger.hpp"
#include "core/optimization_properties.hpp"
#include "core/optimization_step_schedule.hpp"
#include "core/scene.hpp"
#include "core/services.hpp"
#include "core/training_manager.hpp"
#include "io/project_chapters.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <set>

namespace lfs::vis {

    namespace {
        lfs::Error parameter_project_error(const lfs::ErrorCode code,
                                           std::string message) {
            return lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::App,
                .severity = lfs::Severity::Error,
                .retryability = lfs::Retryability::NotRetryable,
                .operation_id = {},
                .user_message = message,
                .detail = std::move(message),
                .detection = LFS_SOURCE_SITE_CURRENT(),
                .fields = {},
                .native = std::nullopt,
            });
        }

        bool apply_scaler_to_params(lfs::core::param::OptimizationParameters& p, const float new_scaler) {
            const bool enabled = p.steps_scaler > 0.0f;
            const float user_scaler = enabled ? p.steps_scaler / p.image_count_scaler : 1.0f;
            const float ratio = enabled ? new_scaler / p.image_count_scaler : new_scaler;
            const float steps_scaler = user_scaler * new_scaler;
            const bool changed = p.image_count_scaler != new_scaler || p.steps_scaler != steps_scaler;
            const bool rescale = ratio != 1.0f;
            if (rescale)
                p.scale_steps(ratio);
            p.image_count_scaler = new_scaler;
            p.steps_scaler = steps_scaler;
            return changed || rescale;
        }

        using core::param::OptimizationParameters;

        // Moves the steps the user edited from one schedule to another: `current` started out as `previous`, and the
        // steps in which they differ replace those of `next`, times `ratio`.
        void carry_step_edits(const OptimizationParameters& current, const OptimizationParameters& previous,
                              OptimizationParameters& next, const double ratio) {
            const auto scaled = [ratio](const size_t step) {
                return static_cast<size_t>(std::llround(std::min(static_cast<double>(step) * ratio, 0x1p62)));
            };
            for (const auto& field : core::param::step_counts) {
                if (current.*field.member != previous.*field.member)
                    next.*field.member = std::max(field.minimum, scaled(current.*field.member));
            }
            for (const auto& field : core::param::step_lists) {
                if (current.*field.member == previous.*field.member)
                    continue;
                std::set<size_t> steps;
                for (const size_t step : current.*field.member) {
                    if (const size_t moved = scaled(step); moved > 0)
                        steps.insert(moved);
                }
                (next.*field.member).assign(steps.begin(), steps.end());
            }
            for (const auto member : {&OptimizationParameters::exposure_correction_grid_start_iter,
                                      &OptimizationParameters::ppisp_warmup_steps}) {
                if (current.*member != previous.*member)
                    next.*member = current.*member;
            }
        }

        double iteration_ratio(const OptimizationParameters& next, const OptimizationParameters& previous) {
            return static_cast<double>(next.iterations) / static_cast<double>(previous.iterations);
        }

        OptimizationParameters unedited_automatic(OptimizationParameters p) {
            p.apply_automatic_schedule(core::param::views_for_image_count_scaler(p.image_count_scaler));
            return p;
        }

        OptimizationParameters unedited_classic(OptimizationParameters p) {
            p.apply_classic_mrnf_schedule_defaults(p.image_count_scaler);
            return p;
        }

        // Whether the iteration count is the classic default for the dataset, so no one chose it.
        bool has_default_iterations(const OptimizationParameters& p) {
            return std::abs(p.steps_scaler - p.image_count_scaler) <= 1e-4f * p.image_count_scaler &&
                   p.iterations == unedited_classic(p).iterations;
        }

        bool apply_automatic_schedule_to_params(OptimizationParameters& p, const size_t image_count) {
            if (p.fast_schedule && p.image_count_scaler == core::param::image_count_scaler_for_views(image_count))
                return false;
            const auto previous = p.fast_schedule ? unedited_automatic(p) : unedited_classic(p);
            auto next = p;
            next.apply_automatic_schedule(image_count);
            carry_step_edits(p, previous, next, iteration_ratio(next, previous));
            p = std::move(next);
            return true;
        }

        OptimizationParameters temporal_schedule(const OptimizationParameters& source, const size_t target) {
            if (source.iterations == target)
                return source;
            auto scaled = source.scaled_to_iterations(target);
            const float user_scaler = source.steps_scaler > 0.f ? source.steps_scaler / source.image_count_scaler : 1.f;
            scaled.image_count_scaler = scaled.steps_scaler / user_scaler;
            return scaled;
        }

        OptimizationParameters scale_temporal_preset(const OptimizationParameters& current,
                                                     const nlohmann::json& source_fields,
                                                     const size_t target) {
            auto source = current;
            restore_step_schedule(source, source_fields);
            auto next = temporal_schedule(source, target);
            // Detect edits relative to the schedule Auto presented at this budget.
            // Recompute untouched fields from the original to avoid repeated rounding.
            const auto previous = temporal_schedule(source, current.iterations);
            std::optional<OptimizationParameters> edited;
            const auto keep_edit = [&](auto member) {
                if (current.*member != previous.*member) {
                    if (!edited)
                        edited = temporal_schedule(current, target);
                    next.*member = (*edited).*member;
                }
            };
            for (const auto& field : core::param::step_counts)
                keep_edit(field.member);
            for (const auto& field : core::param::step_lists)
                keep_edit(field.member);
            return next;
        }
    } // namespace

    std::expected<void, std::string> ParameterManager::ensureLoaded() {
        if (loaded_)
            return {};

        mcmc_session_ = lfs::core::param::OptimizationParameters::mcmc_defaults();
        mcmc_current_ = mcmc_session_;
        mrnf_session_ = lfs::core::param::OptimizationParameters::mrnf_defaults();
        mrnf_current_ = mrnf_session_;
        igs_session_ = lfs::core::param::OptimizationParameters::igs_plus_defaults();
        igs_current_ = igs_session_;
        dataset_config_.loading_params = lfs::core::param::LoadingParams{};

        loaded_ = true;
        return {};
    }

    lfs::Result<lfs::io::project::ParameterManagerSnapshot>
    ParameterManager::capturePendingProjectState() const {
        std::lock_guard lock(params_mutex_);
        if (!loaded_) {
            return parameter_project_error(
                lfs::ErrorCode::FailedPrecondition,
                "ParameterManager is not loaded");
        }
        return lfs::io::project::ParameterManagerSnapshot{
            .cli_step_locked_strategy = cli_step_locked_strategy_,
            .mask_mode_explicit = mask_mode_explicit_,
            .active_strategy = active_strategy_,
            .mcmc_session = mcmc_session_,
            .mrnf_session = mrnf_session_,
            .igs_session = igs_session_,
            .mcmc_current = mcmc_current_,
            .mrnf_current = mrnf_current_,
            .igs_current = igs_current_,
            .mcmc_session_references =
                mcmc_session_references_,
            .mrnf_session_references =
                mrnf_session_references_,
            .igs_session_references =
                igs_session_references_,
            .mcmc_current_references =
                mcmc_current_references_,
            .mrnf_current_references =
                mrnf_current_references_,
            .igs_current_references =
                igs_current_references_,
            .temporal_auto = temporal_auto_,
            .dataset = dataset_config_,
        };
    }

    lfs::Result<void>
    ParameterManager::validatePendingProjectState(
        const lfs::io::project::ParameterManagerSnapshot& snapshot) {
        if (!lfs::core::param::is_valid_strategy_name(snapshot.active_strategy)) {
            return lfs::Result<void>::failure(parameter_project_error(
                lfs::ErrorCode::InvalidArgument,
                "Pending project strategy is invalid"));
        }
        const std::array params{
            &snapshot.mcmc_session,
            &snapshot.mrnf_session,
            &snapshot.igs_session,
            &snapshot.mcmc_current,
            &snapshot.mrnf_current,
            &snapshot.igs_current,
        };
        for (const auto* value : params) {
            if (const std::string error = value->validate(); !error.empty()) {
                return lfs::Result<void>::failure(parameter_project_error(
                    lfs::ErrorCode::InvalidArgument,
                    "Pending project parameters are invalid: " + error));
            }
        }
        for (size_t i = 0; i < snapshot.temporal_auto.size(); ++i) {
            const auto& source = snapshot.temporal_auto[i].source;
            const auto role = io::project::temporal_auto_roles[i];
            if (source && !core::param::valid_temporal_step_source(role, *source))
                return lfs::Status::failure(parameter_project_error(lfs::ErrorCode::InvalidArgument, std::format("Invalid temporal source schedule for {}", role)));
        }
        const bool role_mismatch =
            snapshot.mcmc_session.strategy !=
                lfs::core::param::kStrategyMCMC ||
            snapshot.mcmc_current.strategy !=
                lfs::core::param::kStrategyMCMC ||
            !lfs::core::param::is_mrnf_strategy(
                snapshot.mrnf_session.strategy) ||
            !lfs::core::param::is_mrnf_strategy(
                snapshot.mrnf_current.strategy) ||
            snapshot.igs_session.strategy !=
                lfs::core::param::kStrategyIGSPlus ||
            snapshot.igs_current.strategy !=
                lfs::core::param::kStrategyIGSPlus;
        if (role_mismatch) {
            return lfs::Result<void>::failure(parameter_project_error(
                lfs::ErrorCode::InvalidArgument,
                "Pending project preset is stored under the wrong strategy role"));
        }
        if (const std::string error = snapshot.dataset.validate(); !error.empty()) {
            return lfs::Result<void>::failure(parameter_project_error(
                lfs::ErrorCode::InvalidArgument,
                "Pending project dataset parameters are invalid: " + error));
        }
        return {};
    }

    void ParameterManager::installValidatedPendingProjectState(
        const lfs::io::project::ParameterManagerSnapshot& snapshot) {
        std::lock_guard lock(params_mutex_);
        cli_step_locked_strategy_ = snapshot.cli_step_locked_strategy;
        active_strategy_ = std::string(
            lfs::core::param::canonical_strategy_name(snapshot.active_strategy));
        mcmc_session_ = snapshot.mcmc_session;
        mrnf_session_ = snapshot.mrnf_session;
        igs_session_ = snapshot.igs_session;
        mcmc_current_ = snapshot.mcmc_current;
        mrnf_current_ = snapshot.mrnf_current;
        igs_current_ = snapshot.igs_current;
        mcmc_session_references_ =
            snapshot.mcmc_session_references;
        mrnf_session_references_ =
            snapshot.mrnf_session_references;
        igs_session_references_ =
            snapshot.igs_session_references;
        mcmc_current_references_ =
            snapshot.mcmc_current_references;
        mrnf_current_references_ =
            snapshot.mrnf_current_references;
        igs_current_references_ =
            snapshot.igs_current_references;
        temporal_auto_ = snapshot.temporal_auto;
        // A project of an older version that already had a dataset keeps the schedule it was saved with.
        mrnf_steps_pinned_ = mrnf_current_.supports_automatic_schedule() && !mrnf_current_.fast_schedule &&
                             (!snapshot.dataset.data_path.empty() || mrnf_current_.image_count_scaler != 1.0f);
        temporal_auto_dataset_.clear();
        dataset_config_ = snapshot.dataset;
        mask_mode_explicit_ = snapshot.mask_mode_explicit;
        mask_mode_auto_from_camera_masks_ = {};
        if (!dataset_config_.camera_masks.empty()) {
            for (size_t role = 0; role < lfs::io::project::temporal_auto_roles.size(); ++role) {
                const auto& role_params = getCurrentParams(lfs::io::project::temporal_auto_roles[role]);
                mask_mode_auto_from_camera_masks_[role] =
                    !mask_mode_explicit_[role] &&
                    role_params.mask_mode == core::param::MaskMode::Ignore;
            }
        }
        loaded_ = true;
        dirty_.store(false, std::memory_order_release);
        bumpScheduleRevision();
    }

    lfs::Result<void> ParameterManager::restorePendingProjectState(
        const lfs::io::project::ParameterManagerSnapshot& snapshot) {
        if (auto valid =
                validatePendingProjectState(snapshot);
            !valid) {
            return valid;
        }
        installValidatedPendingProjectState(snapshot);
        return {};
    }

    lfs::core::param::OptimizationParameters& ParameterManager::getCurrentParams(const std::string_view strategy) {
        if (strategy == "mcmc")
            return mcmc_current_;
        if (lfs::core::param::is_mrnf_strategy(strategy))
            return mrnf_current_;
        if (strategy == "igs+")
            return igs_current_;
        return mrnf_current_;
    }

    const lfs::core::param::OptimizationParameters& ParameterManager::getCurrentParams(const std::string_view strategy) const {
        if (strategy == "mcmc")
            return mcmc_current_;
        if (lfs::core::param::is_mrnf_strategy(strategy))
            return mrnf_current_;
        if (strategy == "igs+")
            return igs_current_;
        return mrnf_current_;
    }

    lfs::core::param::OptimizationParameters ParameterManager::copySessionParams(const std::string_view strategy) {
        ensureLoaded().value();

        std::lock_guard lock(params_mutex_);
        const std::string_view resolved_strategy = strategy.empty() ? std::string_view(active_strategy_) : strategy;
        if (resolved_strategy == "mcmc")
            return mcmc_session_;
        if (lfs::core::param::is_mrnf_strategy(resolved_strategy))
            return mrnf_session_;
        if (resolved_strategy == "igs+")
            return igs_session_;
        return mrnf_session_;
    }

    void ParameterManager::resetToDefaults(const std::string_view strategy) {
        std::lock_guard lock(params_mutex_);
        if (strategy.empty()) {
            temporal_auto_ = {};
            mask_mode_explicit_ = {};
            mask_mode_auto_from_camera_masks_ = {};
        } else {
            if (core::param::is_valid_strategy_name(strategy)) {
                temporal_auto_[temporalRoleIndex(strategy)] = {};
                mask_mode_explicit_[temporalRoleIndex(strategy)] = false;
                mask_mode_auto_from_camera_masks_[temporalRoleIndex(strategy)] = false;
            }
        }
        if (strategy.empty() || strategy == "mcmc") {
            mcmc_current_ = mcmc_session_;
            mcmc_current_references_ =
                mcmc_session_references_;
        }
        if (strategy.empty() || lfs::core::param::is_mrnf_strategy(strategy)) {
            mrnf_current_ = mrnf_session_;
            mrnf_current_references_ =
                mrnf_session_references_;
        }
        if (strategy.empty() || strategy == "igs+") {
            igs_current_ = igs_session_;
            igs_current_references_ =
                igs_session_references_;
        }
        bumpScheduleRevision();
    }

    void ParameterManager::restoreActiveParamsIfUnchanged(const std::uint64_t serial, const lfs::core::param::OptimizationParameters& accepted) {
        std::lock_guard lock(params_mutex_);
        if (dirtySerial() != serial)
            return;
        setActiveStrategy(accepted.strategy);
        auto& current = getActiveParams();
        auto restored = accepted;
        for (const auto& property : core::param::temporal_calibration_properties())
            restored.*property.field = current.*property.field;
        current = std::move(restored);
        bumpScheduleRevision();
        markDirty();
    }

    void ParameterManager::clearSession() {
        if (const auto result = ensureLoaded(); !result) {
            LOG_ERROR("Failed to load params: {}", result.error());
            return;
        }

        std::lock_guard lock(params_mutex_);
        temporal_auto_ = {};
        temporal_auto_dataset_.clear();
        cli_step_locked_strategy_.reset();
        mrnf_steps_pinned_ = false;
        active_strategy_ = std::string(lfs::core::param::kStrategyMRNF);
        mcmc_session_ = lfs::core::param::OptimizationParameters::mcmc_defaults();
        mcmc_current_ = mcmc_session_;
        mrnf_session_ = lfs::core::param::OptimizationParameters::mrnf_defaults();
        mrnf_current_ = mrnf_session_;
        igs_session_ = lfs::core::param::OptimizationParameters::igs_plus_defaults();
        igs_current_ = igs_session_;
        mcmc_session_references_ = {};
        mrnf_session_references_ = {};
        igs_session_references_ = {};
        mcmc_current_references_ = {};
        mrnf_current_references_ = {};
        igs_current_references_ = {};
        dataset_config_ = lfs::core::param::DatasetConfig{};
        dataset_config_.centralize_dataset = "off";
        dataset_config_.loading_params = lfs::core::param::LoadingParams{};
        server_config_ = lfs::core::param::ServerConfig{};
        export_formats_.clear();
        mask_mode_explicit_ = {};
        mask_mode_auto_from_camera_masks_ = {};
        dirty_.store(false, std::memory_order_release);
        bumpScheduleRevision();
    }

    void ParameterManager::setSessionDefaults(const lfs::core::param::TrainingParameters& params) {
        if (const auto result = ensureLoaded(); !result) {
            LOG_ERROR("Failed to load params: {}", result.error());
            return;
        }
        std::lock_guard lock(params_mutex_);
        const auto& opt = params.optimization;
        if (!opt.strategy.empty())
            setActiveStrategy(opt.strategy);

        cli_step_locked_strategy_ = (params.cli_iterations_set || params.cli_step_values_set)
                                        ? std::optional(active_strategy_)
                                        : std::nullopt;

        auto* session = &mrnf_session_;
        auto* current = &mrnf_current_;
        auto* session_references =
            &mrnf_session_references_;
        auto* current_references =
            &mrnf_current_references_;
        if (active_strategy_ == "mcmc") {
            session = &mcmc_session_;
            current = &mcmc_current_;
            session_references =
                &mcmc_session_references_;
            current_references =
                &mcmc_current_references_;
        } else if (active_strategy_ == "igs+") {
            session = &igs_session_;
            current = &igs_current_;
            session_references =
                &igs_session_references_;
            current_references =
                &igs_current_references_;
        }
        temporal_auto_[temporalRoleIndex(active_strategy_)] = {};
        const bool mask_mode_explicit = params.overrides.has_optimization_key("mask_mode");
        mask_mode_explicit_[temporalRoleIndex(active_strategy_)] = mask_mode_explicit;
        mask_mode_auto_from_camera_masks_[temporalRoleIndex(active_strategy_)] =
            !mask_mode_explicit && !params.dataset.camera_masks.empty() &&
            opt.mask_mode == core::param::MaskMode::Ignore;
        if (core::param::is_mrnf_strategy(active_strategy_))
            mrnf_steps_pinned_ = !opt.fast_schedule && core::param::has_explicit_steps(params.overrides);
        *session = opt;
        *current = opt;
        *session_references = {};
        *current_references = {};

        // Apply CLI overrides to dataset config
        const auto& ds = params.dataset;
        server_config_ = params.server;
        if (ds.resize_factor > 0)
            dataset_config_.resize_factor = ds.resize_factor;
        if (ds.max_width >= 0)
            dataset_config_.max_width = ds.max_width;
        if (!ds.images.empty())
            dataset_config_.images = ds.images;
        if (ds.test_every > 0)
            dataset_config_.test_every = ds.test_every;
        if (ds.dataloader_seed >= 0)
            dataset_config_.dataloader_seed = ds.dataloader_seed;
        dataset_config_.loading_params = ds.loading_params;
        dataset_config_.timelapse_images = ds.timelapse_images;
        dataset_config_.timelapse_every = ds.timelapse_every;
        dataset_config_.invert_masks = ds.invert_masks;
        dataset_config_.mask_threshold = ds.mask_threshold;
        dataset_config_.camera_masks = ds.camera_masks;
        dataset_config_.output_path_explicit = ds.output_path_explicit;
        if (ds.output_path_explicit) {
            dataset_config_.output_path = ds.output_path;
        }
        export_formats_ = params.export_formats;
        bumpScheduleRevision();
    }

    void ParameterManager::importParams(const lfs::core::param::OptimizationParameters& params) {
        std::lock_guard lock(params_mutex_);
        cli_step_locked_strategy_.reset();
        if (!params.strategy.empty()) {
            setActiveStrategy(params.strategy);
        }
        temporal_auto_[temporalRoleIndex(active_strategy_)] = {};
        mask_mode_explicit_[temporalRoleIndex(active_strategy_)] = true;
        mask_mode_auto_from_camera_masks_[temporalRoleIndex(active_strategy_)] = false;
        if (active_strategy_ == "mcmc") {
            mcmc_session_ = params;
            mcmc_current_ = params;
            mcmc_session_references_ = {};
            mcmc_current_references_ = {};
        } else if (lfs::core::param::is_mrnf_strategy(active_strategy_)) {
            mrnf_session_ = params;
            mrnf_current_ = params;
            mrnf_steps_pinned_ = !params.fast_schedule;
            mrnf_session_references_ = {};
            mrnf_current_references_ = {};
        } else if (active_strategy_ == "igs+") {
            igs_session_ = params;
            igs_current_ = params;
            igs_session_references_ = {};
            igs_current_references_ = {};
        }
        bumpScheduleRevision();
        LOG_INFO("Imported params: strategy={}, iter={}, sh={}", params.strategy, params.iterations, params.sh_degree);
    }

    std::expected<lfs::core::param::TrainingParameters, lfs::Error> ParameterManager::previewConfigFileImport(
        const std::filesystem::path& path, const bool import_dataset, const bool temporal_training) const {
        const auto current_dataset = copyDatasetConfig();
        auto defaults = createForDataset(current_dataset.data_path, current_dataset.output_path);
        defaults.temporal_training = temporal_training;
        auto candidate = lfs::core::param::read_training_parameters_from_json(path, defaults);
        if (!candidate)
            return std::unexpected(candidate.error());

        if (!import_dataset)
            candidate->dataset = current_dataset;
        // Config files change settings, not the loaded dataset or its output destination.
        candidate->dataset.data_path = current_dataset.data_path;
        candidate->dataset.output_path = current_dataset.output_path;
        candidate->dataset.output_path_explicit = current_dataset.output_path_explicit;
        candidate->optimization.apply_step_scaling();
        if (const auto error = candidate->optimization.validate(); !error.empty())
            return std::unexpected(parameter_project_error(lfs::ErrorCode::InvalidArgument, "Scaled config: " + error));
        if (temporal_training) {
            if (const auto error = candidate->validate_temporal_options(); !error.empty())
                return std::unexpected(parameter_project_error(lfs::ErrorCode::InvalidArgument, error));
        }
        return candidate;
    }

    std::expected<void, lfs::Error> ParameterManager::importConfigFile(const std::filesystem::path& path, const bool import_dataset, const bool temporal_training) {
        auto candidate = previewConfigFileImport(path, import_dataset, temporal_training);
        if (!candidate)
            return std::unexpected(candidate.error());
        // Only a mask_mode key in the file is an explicit choice.
        importTrainingParams(*candidate, candidate->overrides.has_optimization_key("mask_mode"));
        syncCameraMaskAutoMode(!candidate->dataset.camera_masks.empty(), false, false);
        markDirty();
        return {};
    }

    void ParameterManager::importTrainingParams(const lfs::core::param::TrainingParameters& params,
                                                const bool mask_mode_explicit) {
        if (const auto result = ensureLoaded(); !result) {
            LOG_ERROR("Failed to load params: {}", result.error());
            return;
        }

        std::lock_guard lock(params_mutex_);
        cli_step_locked_strategy_.reset();
        if (!params.optimization.strategy.empty()) {
            setActiveStrategy(params.optimization.strategy);
        }

        temporal_auto_[temporalRoleIndex(active_strategy_)] = {};
        mask_mode_explicit_[temporalRoleIndex(active_strategy_)] = mask_mode_explicit;
        mask_mode_auto_from_camera_masks_[temporalRoleIndex(active_strategy_)] = false;
        const auto assign = [&](auto& slot) {
            auto opt = params.optimization;
            if (params.temporal_training) {
                for (const auto& property : core::param::temporal_calibration_properties())
                    opt.*property.field = slot.*property.field;
            }
            slot = std::move(opt);
        };
        if (active_strategy_ == "mcmc") {
            assign(mcmc_session_);
            assign(mcmc_current_);
            mcmc_session_references_ = {};
            mcmc_current_references_ = {};
        } else if (lfs::core::param::is_mrnf_strategy(active_strategy_)) {
            assign(mrnf_session_);
            assign(mrnf_current_);
            // A config file lists the keys it sets; a restored run lists none and keeps its schedule.
            mrnf_steps_pinned_ = !mrnf_current_.fast_schedule &&
                                 (params.overrides.optimization_json.empty() ||
                                  core::param::has_explicit_steps(params.overrides));
            mrnf_session_references_ = {};
            mrnf_current_references_ = {};
        } else if (active_strategy_ == "igs+") {
            assign(igs_session_);
            assign(igs_current_);
            igs_session_references_ = {};
            igs_current_references_ = {};
        }

        dataset_config_ = params.dataset;
        server_config_ = params.server;
        export_formats_ = params.export_formats;
        dirty_.store(false, std::memory_order_release);
        bumpScheduleRevision();

        LOG_INFO("Imported training params: strategy={}, iter={}, images={}, resize={}",
                 params.optimization.strategy,
                 params.optimization.iterations,
                 dataset_config_.images,
                 dataset_config_.resize_factor);
    }

    void ParameterManager::setActiveStrategy(const std::string_view strategy) {
        if (const auto canonical_strategy = lfs::core::param::canonical_strategy_name(strategy);
            !canonical_strategy.empty() && active_strategy_ != canonical_strategy) {
            active_strategy_ = std::string(canonical_strategy);
            bumpScheduleRevision();
        }
    }

    lfs::core::param::OptimizationParameters& ParameterManager::getActiveParams() {
        return getCurrentParams(active_strategy_);
    }

    const lfs::core::param::OptimizationParameters& ParameterManager::getActiveParams() const {
        return getCurrentParams(active_strategy_);
    }

    float ParameterManager::imageCountScaler(const size_t image_count) noexcept {
        return core::param::image_count_scaler_for_views(image_count);
    }

    size_t ParameterManager::temporalTargetIterations(const size_t distinct_times) {
        constexpr size_t steps_per_time = 100;
        constexpr size_t minimum_steps = 6000;
        if (distinct_times > std::numeric_limits<int>::max() / steps_per_time)
            throw std::invalid_argument("Temporal iteration count exceeds the trainer limit");
        return std::max(minimum_steps, distinct_times * steps_per_time);
    }

    bool ParameterManager::runInProgress() {
        const auto* const trainer = services().trainerOrNull();
        return trainer && (trainer->isTrainingActive() ||
                           (trainer->hasTrainer() && !trainer->isFinished() && trainer->getCurrentIteration() > 0));
    }

    lfs::core::param::OptimizationParameters ParameterManager::classicSchedule(
        const lfs::core::param::OptimizationParameters& automatic) {
        const auto previous = unedited_automatic(automatic);
        auto classic = unedited_classic(automatic);
        carry_step_edits(automatic, previous, classic, iteration_ratio(classic, previous));
        return classic;
    }

    void ParameterManager::useClassicSchedule() {
        if (runInProgress())
            return;
        std::lock_guard lock(params_mutex_);
        if (!mrnf_current_.fast_schedule)
            return;
        mrnf_current_ = classicSchedule(mrnf_current_);
        mrnf_current_.training_schedule = std::string(core::param::kTrainingScheduleLinear);
        bumpScheduleRevision();
        markDirty();
    }

    void ParameterManager::setTrainingSchedule(const std::string_view schedule) {
        const auto canonical = core::param::canonical_training_schedule_name(schedule);
        if (canonical.empty() || runInProgress())
            return;
        {
            std::lock_guard lock(params_mutex_);
            if (!core::param::is_mrnf_strategy(active_strategy_))
                return;
            applyTrainingScheduleLocked(canonical);
            bumpScheduleRevision();
            markDirty();
        }
        requestScheduleReconciliation();
    }

    void ParameterManager::applyTrainingScheduleLocked(const std::string_view schedule) {
        const auto canonical = core::param::canonical_training_schedule_name(schedule);
        if (canonical.empty())
            return;
        auto& params = mrnf_current_;
        params.training_schedule = std::string(canonical);
        if (canonical == core::param::kTrainingScheduleLinear) {
            if (params.fast_schedule)
                params = classicSchedule(params);
            return;
        }
        mrnf_steps_pinned_ = false;
        if (cli_step_locked_strategy_ == core::param::kStrategyMRNF)
            cli_step_locked_strategy_.reset();
        // Clips train on the classic schedule, so the choice waits for the next still dataset.
        if (!params.supports_automatic_schedule() || params.fast_schedule || !temporal_auto_dataset_.empty())
            return;
        const size_t views = core::param::views_for_image_count_scaler(params.image_count_scaler);
        // Edits move along with the default steps, but nothing carries over from a typed run length.
        if (params.iterations == unedited_classic(params).iterations)
            apply_automatic_schedule_to_params(params, views);
        else
            params.apply_automatic_schedule(views);
    }

    void ParameterManager::releaseImportedSteps() {
        std::lock_guard lock(params_mutex_);
        mrnf_steps_pinned_ = false;
    }

    void ParameterManager::leaveAutomaticScheduleOnIterationEdit(
        const lfs::core::param::OptimizationParameters& before) {
        auto& edited = mrnf_current_;
        if (!edited.fast_schedule || edited.iterations == before.iterations)
            return;
        auto classic = edited;
        classic.apply_classic_mrnf_schedule_defaults(before.image_count_scaler);
        carry_step_edits(edited, before, classic, 1.0);
        edited = std::move(classic);
        // The classic default is a choice too when someone types it.
        edited.training_schedule = std::string(core::param::kTrainingScheduleLinear);
    }

    bool ParameterManager::isCliStepLocked(const std::string_view strategy) const {
        std::lock_guard lock(params_mutex_);
        return cli_step_locked_strategy_ &&
               lfs::core::param::canonical_strategy_name(strategy) == *cli_step_locked_strategy_;
    }

    namespace {
        size_t estimateJsonDynamicBytes(const nlohmann::json& value) {
            if (value.is_string())
                return value.get_ref<const std::string&>().capacity();
            if (value.is_array()) {
                size_t bytes = value.size() * sizeof(nlohmann::json);
                for (const auto& element : value)
                    bytes += estimateJsonDynamicBytes(element);
                return bytes;
            }
            if (value.is_object()) {
                size_t bytes = value.size() * (sizeof(std::string) + sizeof(nlohmann::json));
                for (const auto& [key, child] : value.items())
                    bytes += key.capacity() + estimateJsonDynamicBytes(child);
                return bytes;
            }
            return 0;
        }
    } // namespace

    size_t ParameterManager::StepScheduleState::estimatedDynamicBytes() const {
        size_t bytes = 0;
        for (const auto& schedule : schedules)
            bytes += estimateJsonDynamicBytes(schedule);
        for (const auto& entry : temporal_auto) {
            if (entry.source)
                bytes += estimateJsonDynamicBytes(*entry.source);
        }
        return bytes;
    }

    ParameterManager::StepScheduleState ParameterManager::captureStepScheduleStateLocked() const {
        // Undo brings back the schedule choice along with its steps.
        const auto capture = [](const OptimizationParameters& params) {
            auto fields = core::param::capture_step_schedule(params);
            fields["training_schedule"] = params.training_schedule;
            return fields;
        };
        return StepScheduleState{
            .schedules = {capture(mcmc_current_), capture(mrnf_current_), capture(igs_current_)},
            .temporal_auto = temporal_auto_,
        };
    }

    ParameterManager::StepScheduleState ParameterManager::captureStepScheduleState() const {
        std::lock_guard lock(params_mutex_);
        return captureStepScheduleStateLocked();
    }

    std::optional<std::array<lfs::core::param::OptimizationParameters, 3>>
    ParameterManager::buildRestoredStepScheduleCandidatesLocked(
        const StepScheduleState& expected_current,
        const StepScheduleState& target) const {
        if (captureStepScheduleStateLocked() != expected_current)
            return std::nullopt;
        std::array<lfs::core::param::OptimizationParameters, 3> candidates = {
            mcmc_current_, mrnf_current_, igs_current_};
        try {
            for (size_t i = 0; i < candidates.size(); ++i) {
                core::param::restore_step_schedule(candidates[i], target.schedules[i]);
                target.schedules[i].at("training_schedule").get_to(candidates[i].training_schedule);
                if (!candidates[i].validate().empty())
                    return std::nullopt;
            }
        } catch (const nlohmann::json::exception&) {
            return std::nullopt;
        }
        return candidates;
    }

    bool ParameterManager::canRestoreStepScheduleState(
        const StepScheduleState& expected_current,
        const StepScheduleState& target) const {
        std::lock_guard lock(params_mutex_);
        return buildRestoredStepScheduleCandidatesLocked(expected_current, target).has_value();
    }

    bool ParameterManager::restoreStepScheduleStateIfMatching(
        const StepScheduleState& expected_current,
        const StepScheduleState& target) {
        std::lock_guard lock(params_mutex_);
        auto candidates = buildRestoredStepScheduleCandidatesLocked(expected_current, target);
        if (!candidates)
            return false;
        temporal_auto_ = target.temporal_auto;
        mcmc_current_ = std::move((*candidates)[0]);
        mrnf_current_ = std::move((*candidates)[1]);
        igs_current_ = std::move((*candidates)[2]);
        markDirty();
        return true;
    }

    void ParameterManager::bindTrainingDataset(core::param::DatasetConfig dataset, const bool temporal, const bool restoring_project,
                                               const bool default_mask, const bool default_mask_from_camera_masks) {
        auto temporal_path = temporal ? dataset.data_path : std::filesystem::path{};
        std::lock_guard lock(params_mutex_);
        // Project hydration binds its restored presets to the relocated dataset on first use.
        // Resetting the same trainer retains its manual choices.
        if ((!temporal || temporal_auto_dataset_ != dataset.data_path) &&
            !(restoring_project && temporal && temporal_auto_dataset_.empty())) {
            // Decode every prior schedule before changing any live preset.
            std::vector<std::pair<size_t, core::param::OptimizationParameters>> restored;
            for (size_t i = 0; i < temporal_auto_.size(); ++i) {
                if (const auto& source = temporal_auto_[i].source) {
                    auto& candidate = restored.emplace_back(i, getCurrentParams(io::project::temporal_auto_roles[i])).second;
                    restore_step_schedule(candidate, *source);
                }
            }
            for (auto& [i, candidate] : restored)
                getCurrentParams(io::project::temporal_auto_roles[i]) = std::move(candidate);
            if (!restoring_project && temporal_auto_ != io::project::TemporalAutoStates{})
                markDirty();
            if (!restored.empty())
                bumpScheduleRevision();
            temporal_auto_ = {};
        }
        if (default_mask) {
            getActiveParams().mask_mode = core::param::MaskMode::Ignore;
            mask_mode_auto_from_camera_masks_[temporalRoleIndex(active_strategy_)] = default_mask_from_camera_masks;
            markDirty();
        }
        temporal_auto_dataset_ = std::move(temporal_path);
        dataset_config_ = std::move(dataset);
    }

    bool ParameterManager::temporalAutoManual() const {
        std::lock_guard lock(params_mutex_);
        return temporal_auto_[temporalRoleIndex(active_strategy_)].manual;
    }

    std::array<lfs::core::param::MaskMode, lfs::io::project::temporal_auto_roles.size()>
    ParameterManager::maskModesLocked() const {
        std::array<lfs::core::param::MaskMode, lfs::io::project::temporal_auto_roles.size()> modes{};
        for (size_t role = 0; role < modes.size(); ++role)
            modes[role] = getCurrentParams(lfs::io::project::temporal_auto_roles[role]).mask_mode;
        return modes;
    }

    size_t ParameterManager::temporalRoleIndex(std::string_view strategy) {
        const auto role = core::param::canonical_strategy_name(strategy);
        const auto& roles = io::project::temporal_auto_roles;
        const auto it = std::ranges::find(roles, role);
        if (it == roles.end())
            throw std::invalid_argument("Unknown temporal strategy: " + std::string(strategy));
        return static_cast<size_t>(it - roles.begin());
    }

    ParameterManager::PreparedAutoScale ParameterManager::prepareAutoScaleSteps(
        const size_t image_count, const std::optional<size_t> temporal_distinct_times,
        const bool resume_manual) const {
        assert(temporal_distinct_times || image_count > 0);
        std::optional<size_t> temporal_target;
        if (temporal_distinct_times)
            temporal_target = temporalTargetIterations(*temporal_distinct_times);
        const float new_scaler = imageCountScaler(image_count);

        std::lock_guard lock(params_mutex_);
        PreparedAutoScale prepared;
        prepared.candidates_ = {mcmc_current_, mrnf_current_, igs_current_};
        prepared.temporal_auto_ = temporal_auto_;
        prepared.mrnf_steps_pinned_ = mrnf_steps_pinned_;
        prepared.source_serial_ = dirtySerial();
        for (size_t i = 0; i < prepared.candidates_.size(); ++i) {
            auto& params = prepared.candidates_[i];
            if (cli_step_locked_strategy_ &&
                lfs::core::param::canonical_strategy_name(params.strategy) == *cli_step_locked_strategy_) {
                LOG_INFO("Auto-scale skipped for {}: step values set on the command line", *cli_step_locked_strategy_);
                continue;
            }
            auto& state = prepared.temporal_auto_[i];
            if (temporal_target) {
                // Clips train on the classic schedule.
                if (params.fast_schedule) {
                    params = classicSchedule(params);
                    prepared.changed_ = true;
                }
                const bool resume = state.manual && resume_manual && io::project::temporal_auto_roles[i] == active_strategy_;
                if (state.manual && !resume)
                    continue;
                if (!resume && params.iterations == *temporal_target)
                    continue;
                if (!state.source)
                    state.source = capture_step_schedule(params);
                if (resume) {
                    restore_step_schedule(params, *state.source);
                    params = temporal_schedule(params, *temporal_target);
                    state.manual = false;
                } else {
                    params = scale_temporal_preset(params, *state.source, *temporal_target);
                }
            } else {
                const bool was_temporal = state.source.has_value() || state.manual;
                state.manual = false;
                if (state.source) {
                    restore_step_schedule(params, *state.source);
                    state.source.reset();
                }
                bool scaled = false;
                const bool wants_fast =
                    params.supports_automatic_schedule() &&
                    core::param::canonical_training_schedule_name(params.training_schedule) ==
                        core::param::kTrainingScheduleFast;
                if (wants_fast &&
                    (params.fast_schedule || (!prepared.mrnf_steps_pinned_ && has_default_iterations(params)))) {
                    scaled = apply_automatic_schedule_to_params(params, image_count);
                } else {
                    if (params.fast_schedule) {
                        params = classicSchedule(params);
                        scaled = true;
                    }
                    // Scaling turns a disabled factor into a normal one, which must not look like the default next time.
                    if (wants_fast && params.steps_scaler <= 0.0f)
                        prepared.mrnf_steps_pinned_ = true;
                    scaled = apply_scaler_to_params(params, new_scaler) || scaled;
                }
                if (!scaled && !was_temporal)
                    continue;
            }
            if (const auto error = params.validate(); !error.empty())
                throw std::invalid_argument(params.strategy + ": " + error);
            prepared.changed_ = true;
        }
        return prepared;
    }

    ParameterManager::AutoScaleCommitResult ParameterManager::commitAutoScaleSteps(
        PreparedAutoScale prepared) {
        std::lock_guard lock(params_mutex_);
        if (dirtySerial() != prepared.source_serial_)
            return AutoScaleCommitResult::Stale;
        if (!prepared.changed_)
            return AutoScaleCommitResult::Unchanged;
        temporal_auto_ = std::move(prepared.temporal_auto_);
        mrnf_steps_pinned_ = prepared.mrnf_steps_pinned_;
        mcmc_current_ = std::move(prepared.candidates_[0]);
        mrnf_current_ = std::move(prepared.candidates_[1]);
        igs_current_ = std::move(prepared.candidates_[2]);
        markDirty();
        return AutoScaleCommitResult::Applied;
    }

    void ParameterManager::autoScaleSteps(const size_t image_count, const core::Scene* temporal_scene,
                                          const bool resume_manual) {
        std::optional<size_t> temporal_distinct_times;
        if (temporal_scene) {
            auto times = temporal_scene->getProspectiveTrainingCaptureTimes();
            if (!times)
                throw std::invalid_argument(std::string(times.error().user_message()));
            if (times->empty())
                return;
            temporal_distinct_times = times->size();
        }
        constexpr int kMaxStaleAttempts = 3;
        AutoScaleCommitResult committed = AutoScaleCommitResult::Stale;
        for (int attempt = 0; attempt < kMaxStaleAttempts && committed == AutoScaleCommitResult::Stale; ++attempt) {
            auto prepared = prepareAutoScaleSteps(
                image_count, temporal_distinct_times, resume_manual);
            committed = commitAutoScaleSteps(std::move(prepared));
        }
        if (committed == AutoScaleCommitResult::Stale)
            throw std::runtime_error("Training schedule changed while scaling parameters");
        if (temporal_distinct_times && committed == AutoScaleCommitResult::Unchanged)
            return;
        if (temporal_distinct_times) {
            LOG_INFO("Auto-scaled temporal schedule to {} iterations",
                     temporalTargetIterations(*temporal_distinct_times));
        } else {
            LOG_INFO("Auto-scaled steps for {} images: scaler={:.2f}",
                     image_count, imageCountScaler(image_count));
        }
    }

    lfs::core::param::TrainingParameters ParameterManager::createForDataset(
        const std::filesystem::path& data_path,
        const std::filesystem::path& output_path) const {

        std::lock_guard lock(params_mutex_);
        lfs::core::param::TrainingParameters params;
        params.optimization = getActiveParams();
        params.dataset = dataset_config_;
        params.dataset.data_path = data_path;
        params.dataset.output_path = output_path;
        params.server = server_config_;
        params.export_formats = export_formats_;
        return params;
    }

    bool ParameterManager::applyDatasetMaskDefault(const bool dataset_has_masks, const bool preview,
                                                   const bool from_camera_masks) {
        if (const auto result = ensureLoaded(); !result) {
            LOG_ERROR("Failed to load params: {}", result.error());
            return false;
        }

        std::lock_guard lock(params_mutex_);
        auto& active = getActiveParams();
        if (!dataset_has_masks || mask_mode_explicit_[temporalRoleIndex(active_strategy_)] ||
            active.mask_mode != core::param::MaskMode::None) {
            return false;
        }

        auto proposed = active;
        proposed.mask_mode = core::param::MaskMode::Ignore;
        if (const auto error = proposed.validate(); !error.empty()) {
            LOG_DEBUG("Dataset mask default blocked by parameter validation: {}", error);
            return false;
        }

        if (preview)
            return true;
        active = std::move(proposed);
        mask_mode_auto_from_camera_masks_[temporalRoleIndex(active_strategy_)] = from_camera_masks;
        markDirty();
        LOG_INFO("Dataset masks detected; default mask mode changed to ignore");
        return true;
    }

    void ParameterManager::syncCameraMaskAutoMode(const bool has_camera_masks,
                                                  const bool any_dataset_file_mask,
                                                  const bool any_camera_has_alpha) {
        if (const auto result = ensureLoaded(); !result) {
            LOG_ERROR("Failed to load params: {}", result.error());
            return;
        }
        std::lock_guard lock(params_mutex_);
        bool changed = false;
        for (size_t role = 0; role < lfs::io::project::temporal_auto_roles.size(); ++role) {
            if (mask_mode_explicit_[role])
                continue;
            auto& role_params = getCurrentParams(lfs::io::project::temporal_auto_roles[role]);
            const bool role_has_dataset_mask =
                any_dataset_file_mask || (role_params.use_alpha_as_mask && any_camera_has_alpha);
            if (has_camera_masks) {
                if (role_params.mask_mode == core::param::MaskMode::None) {
                    auto proposed = role_params;
                    proposed.mask_mode = core::param::MaskMode::Ignore;
                    if (proposed.validate().empty()) {
                        role_params = std::move(proposed);
                        mask_mode_auto_from_camera_masks_[role] = !role_has_dataset_mask;
                        changed = true;
                    }
                } else if (role_has_dataset_mask) {
                    mask_mode_auto_from_camera_masks_[role] = false;
                }
            } else if (role_has_dataset_mask) {
                mask_mode_auto_from_camera_masks_[role] = false;
                if (role_params.mask_mode == core::param::MaskMode::None) {
                    auto proposed = role_params;
                    proposed.mask_mode = core::param::MaskMode::Ignore;
                    if (proposed.validate().empty()) {
                        role_params = std::move(proposed);
                        changed = true;
                    }
                }
            } else if (mask_mode_auto_from_camera_masks_[role] &&
                       role_params.mask_mode == core::param::MaskMode::Ignore) {
                role_params.mask_mode = core::param::MaskMode::None;
                mask_mode_auto_from_camera_masks_[role] = false;
                changed = true;
            }
        }
        if (changed)
            markDirty();
    }

    void ParameterManager::clearCameraMasksAndReconcile() {
        if (const auto result = ensureLoaded(); !result) {
            LOG_ERROR("Failed to load params: {}", result.error());
            return;
        }
        std::lock_guard lock(params_mutex_);
        bool changed = !dataset_config_.camera_masks.empty();
        dataset_config_.camera_masks.clear();
        for (size_t role = 0; role < lfs::io::project::temporal_auto_roles.size(); ++role) {
            auto& role_params = getCurrentParams(lfs::io::project::temporal_auto_roles[role]);
            if (mask_mode_auto_from_camera_masks_[role] &&
                !mask_mode_explicit_[role] &&
                role_params.mask_mode == core::param::MaskMode::Ignore) {
                role_params.mask_mode = core::param::MaskMode::None;
                changed = true;
            }
            mask_mode_auto_from_camera_masks_[role] = false;
        }
        if (changed)
            markDirty();
    }

} // namespace lfs::vis
