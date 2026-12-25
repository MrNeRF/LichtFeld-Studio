/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "lfs/training/ops/mrnf.hpp"

namespace lfs::training::portable {
    // The MrnfGrowthOps functions after lowest_rows; see mrnf.hpp for what they do.
    void fold_step_stats_sparse(gpu_ops::In visible, gpu_ops::Out refine_weight, gpu_ops::Out info,
                                gpu_ops::Out coverage_views, gpu_ops::In frozen, gpu_ops::Out step_peak,
                                gpu_ops::Out peak, gpu_ops::Out renders, float inverse_peak_scale);
    void fold_step_stats_dense(gpu_ops::Out refine_weight, gpu_ops::Out info, gpu_ops::Out coverage_views,
                               gpu_ops::In frozen, gpu_ops::Out step_peak, gpu_ops::Out peak, gpu_ops::Out renders,
                               float inverse_peak_scale);
    void fold_need_buried(gpu_ops::Out error, float scale, float maximum, float power, const gpu_ops::BurialGrowth& burial);
    void fold_need_gpu_stats(gpu_ops::Out error, gpu_ops::In free, float maximum, float power,
                             const gpu_ops::BurialGrowth* burial);
    void update_opportunities(gpu_ops::Out error, gpu_ops::Out mass, gpu_ops::Out views, gpu_ops::Out window_error,
                              gpu_ops::In window_mass, gpu_ops::In window_views, float history);
    void peak_salience_rank(gpu_ops::Out ranked, gpu_ops::In peak, float coverage_power, float peak_power);
    void retire_candidates_and_key(gpu_ops::In peak, gpu_ops::In renders, gpu_ops::In raw_opacity, gpu_ops::In prune,
                                   gpu_ops::In free, gpu_ops::In frozen, gpu_ops::In covered_factor, float grace,
                                   float keep_reach, float dead_peak, gpu_ops::Out eligible, gpu_ops::Out key,
                                   const gpu_ops::BurialEvidence* evidence);
    void filter_victims_by_cell_coverage(gpu_ops::In means, gpu_ops::In log_scales, gpu_ops::In raw_opacity,
                                         gpu_ops::In raw_support, gpu_ops::In free, gpu_ops::In pruned,
                                         gpu_ops::In candidates, const gpu_ops::CellCoverage& limits,
                                         gpu_ops::Out accepted);
    // MrnfOps::normalize_accumulate_and_zero_edge_scores.
    void accumulate_edge_scores(gpu_ops::Out view_scores, gpu_ops::Out score_sum, gpu_ops::In frozen, float denominator);
    // McmcOps::max_error_and_zero_densification_sparse.
    void max_error_and_zero_densification_sparse(gpu_ops::In visible, gpu_ops::Out error_max, gpu_ops::Out densification,
                                                 gpu_ops::In frozen);
} // namespace lfs::training::portable
