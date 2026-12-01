/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/parameters.hpp"

namespace lfs::core::param {
    struct StepCountField {
        const char* name;
        size_t OptimizationParameters::* member;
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
        std::vector<size_t> OptimizationParameters::* member;
    };
    inline constexpr StepListField step_lists[] = {
        {"eval_steps", &OptimizationParameters::eval_steps},
        {"save_steps", &OptimizationParameters::save_steps},
    };

    [[nodiscard]] LFS_CORE_API nlohmann::json capture_step_schedule(const OptimizationParameters& parameters);
    LFS_CORE_API void restore_step_schedule(OptimizationParameters& parameters, const nlohmann::json& fields);
    [[nodiscard]] LFS_CORE_API bool valid_temporal_step_source(std::string_view strategy, const nlohmann::json& fields);
} // namespace lfs::core::param
