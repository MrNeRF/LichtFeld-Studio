/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/parameters.hpp"

namespace lfs::core::param {
    struct StepCountField {
        const char* name;
        size_t OptimizationParameters::*member;
        size_t minimum;
    };
    inline constexpr StepCountField step_counts[] = {
        {"iterations", &OptimizationParameters::iterations, 0},
        {"start_refine", &OptimizationParameters::start_refine, 0},
        {"stop_refine", &OptimizationParameters::stop_refine, 0},
        {"reset_every", &OptimizationParameters::reset_every, 1},
        {"refine_every", &OptimizationParameters::refine_every, 1},
        {"morton_reorder_interval", &OptimizationParameters::morton_reorder_interval, 0},
        {"sh_degree_interval", &OptimizationParameters::sh_degree_interval, 1},
        {"grow_until_iter", &OptimizationParameters::grow_until_iter, 0},
        {"color_variance_warmup_iters", &OptimizationParameters::color_variance_warmup_iters, 0},
    };

    struct StepListField {
        const char* name;
        std::vector<size_t> OptimizationParameters::*member;
    };
    inline constexpr StepListField step_lists[] = {
        {"eval_steps", &OptimizationParameters::eval_steps},
        {"save_steps", &OptimizationParameters::save_steps},
    };

    [[nodiscard]] LFS_CORE_API nlohmann::json capture_step_schedule(const OptimizationParameters& parameters);
    LFS_CORE_API void restore_step_schedule(OptimizationParameters& parameters, const nlohmann::json& fields);
    [[nodiscard]] LFS_CORE_API bool valid_temporal_step_source(std::string_view strategy, const nlohmann::json& fields);

    // The automatic schedule of MRNF, which trains a run whose steps the user left alone.
    // Up to 300 training views. Above, the run grows slower than the view count, with (views / 300)^kAutomaticMrnfScaleExponent.
    inline constexpr size_t kAutomaticMrnfBaseIterations = 16000;
    inline constexpr double kAutomaticMrnfScaleExponent = 0.60;
    inline constexpr size_t kAutomaticMrnfStepQuantum = 100; // Runs above 300 views end on a multiple of this
    inline constexpr float kAutomaticMrnfLrBoostCap = 1.5f;  // Limit of OptimizationParameters::fast_lr_compression()
    inline constexpr float kAutomaticMrnfGrowBoost = 1.5f;   // Growth per refinement relative to the classic schedule

    // Step factor of a dataset: 1 up to 300 training views, views / 300 above.
    [[nodiscard]] LFS_CORE_API float image_count_scaler_for_views(size_t num_train_views) noexcept;
    // The view count behind a step factor; 300 for every count up to 300.
    [[nodiscard]] LFS_CORE_API size_t views_for_image_count_scaler(float image_count_scaler) noexcept;
    [[nodiscard]] LFS_CORE_API size_t automatic_mrnf_target_iterations(size_t num_train_views) noexcept;
    // Refinement interval of the automatic schedule: 125 steps at 16,000 iterations, growing slower than the run.
    [[nodiscard]] LFS_CORE_API size_t fast_schedule_refine_every(size_t target_iterations) noexcept;
    // Whether the command line or a config file sets a step count, a step list or the step factor.
    [[nodiscard]] LFS_CORE_API bool has_explicit_steps(const ExplicitTrainingOverrides& overrides);
} // namespace lfs::core::param
