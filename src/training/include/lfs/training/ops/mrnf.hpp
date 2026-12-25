/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "lfs/training/ops/types.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace lfs::training {
    struct GumbelTopKScratch;
} // namespace lfs::training

namespace lfs::training::mrnf_strategy {
    struct MRNFBounds {
        float center[3] = {};
        float extent[3] = {};
        float median_size = 0.f;
        float max_extent = 0.f;
    };

} // namespace lfs::training::mrnf_strategy

namespace lfs::gpu_ops {

    struct Bounds {
        float center[3] = {};
        float extent[3] = {};
        float median_size = 0.f;
        float max_extent = 0.f;
    };

    // The ranks of the low and high percentile bound among n >= 1 sorted values, as CUDA's
    // mrnf_strategy::percentile_bounds_ranks gives them. The product runs in double: past 2^24 a float
    // no longer holds n - 1 exactly, and rounding it up put the high rank at n, one past the last value.
    [[nodiscard]] inline std::pair<size_t, size_t> percentile_bound_ranks(const size_t n, const float percentile) {
        const size_t last = n - 1;
        const auto rank = [last](const double fraction) {
            return std::min(last, static_cast<size_t>(fraction * static_cast<double>(last)));
        };
        const double low = (1.0 - static_cast<double>(percentile)) * 0.5;
        return {rank(low), rank(1.0 - low)};
    }

    struct MrnfNoiseParams {
        uint64_t seed = 0;
        float lr_mean = 0.f;
        float noise_weight = 0.f;
        float median_scale = 0.f;
    };

    struct DecayParams {
        float opacity_decay = 0.f;
        float scale_decay = 0.f;
        float train_t = 0.f;
        Tensor rendered_count;
        Tensor reach;

        // Fields below need MrnfOps::shaped_decay.
        // Opacity decay rate of a fully opaque splat. The rate falls from opacity_decay to this with
        // (1 - opacity)^2. Negative: one rate for all.
        float opacity_decay_solid = -1.f;
        bool opaque_preserving = false;
        // Only rows with rendered_count > 0 lose scale.
        bool scale_decay_rendered_only = false;
        // Above 1: pulls a longest axis beyond this ratio softly towards the middle one.
        float max_elongation = 0.f;
        // Optional Bool [N]: planar LiDAR surfels, whose decay eases off with their opacity.
        Tensor planar_surfels;
    };

    // A row's growth weight is multiplied by 1 + weight * score / median. A median of 0 leaves it as it is, NaN
    // scores count as 0, and invalid scores switch the guidance off.
    struct EdgeGuidance {
        Tensor scores;
        float median = 0.f;
        float weight = 0.f;
    };

    // Local floor heights below which nothing should be, on a 2D grid along e1 and e2, seen along `normal`.
    struct SupportEnvelope {
        Tensor heights; // Float32 [nx, ny], NaN where unknown; invalid: off
        std::array<float, 3> normal{}, e1{}, e2{};
        float u0 = 0.f, v0 = 0.f;
        float inverse_cell = 0.f;
        float floor_height = 0.f;
        float floor_margin = 0.f;
    };

    // Rows of large splats buried under the envelope get no growth.
    struct BurialGrowth {
        SupportEnvelope envelope;
        Tensor means, log_scales, raw_opacity;
        Tensor ray_depth_state; // Float32 [N, 6]
        float giant_log_size_floor = 0.f;
        float ray_min_depth = 0.f;
        float ray_min_plunge_tan = 0.2f;
        float faint_opacity_cutoff = 0.05f;
    };

    // Buried rows lose their keep-covered shelter when retirees are chosen.
    struct BurialEvidence {
        SupportEnvelope envelope;
        Tensor means, log_scales;
        Tensor ray_depth_state;                      // Float32 [N, 6]
        Tensor rendered_count, window_error;         // Float32 [N], the current window
        Tensor opportunity_error, opportunity_views; // optional Float32 [N]
        float min_projected_views = 0.f;
        float max_reach = 0.03f;
        // Negative: no veto by the window's error. 0: only an error of exactly 0 passes.
        float max_window_error_per_view = 0.f;
        float giant_log_size_floor = 0.f;
        float min_depth = 0.f;
        float deep_local_min_depth = 0.f;
        float ray_min_depth = 0.f;
        float ray_min_plunge_tan = 0.f;
        bool local = false;
        bool ray_crossing = false;
        bool ray_ignores_window_error = false;
        bool rank_after_dead = false;
        bool kept_only = true;
        Tensor counts;   // optional UInt32 [5]: local, ray, no anchor, high reach, window error
        Tensor category; // optional UInt8 [N]: 0 ordinary, 1 buried locally, 2 buried by ray
    };

    struct CellCoverage {
        float cell_size = 0.f;
        int min_count = 0;
        float min_area = 0.f; // square world units
    };

    struct GumbelParams {
        uint64_t seed = 0;
        size_t known_nnz = 0;
        bool compact_sparse = true;
    };

    // Scratch stays the caller's GumbelTopKScratch.
    // A null Gumbel scratch keeps the launcher's temporary-allocation path.
    struct MrnfGrowthOps {
        void (*fold_view)(Out error, Out info, Out views);
        void (*mean_view)(Out error, In info);
        void (*fold_need)(Out error, float scale, float maximum, float power);
        void (*blend_peak)(Out step, Out peak, Out renders, float decay);
        void (*covered_factor)(In peak, In renders, In opacity, In scales, float grace, float keep, float floor, Out factor);
        void (*retire_key)(In peak, In opacity, float dead_peak, Out key);
        void (*lowest_rows)(In score, In eligible, Out rows);

        // The per-step fold of one view into the refine window, for the UInt32 rows `visible` or for all rows.
        // info is Float32 [4, N]: this view's coverage and error, the window's coverage, the views with error.
        // Adds error^0.2 to refine_weight, counts coverage_views, raises peak to step_peak * inverse_peak_scale,
        // counts renders, and clears the per-view inputs. Frozen rows collect nothing. coverage_views and frozen
        // are optional, refine_weight and the three peak tensors may each be invalid to skip their half.
        void (*fold_step_stats_sparse)(In visible, Out refine_weight, Out info, Out coverage_views, In frozen,
                                       Out step_peak, Out peak, Out renders, float inverse_peak_scale) = nullptr;
        void (*fold_step_stats_dense)(Out refine_weight, Out info, Out coverage_views, In frozen,
                                      Out step_peak, Out peak, Out renders, float inverse_peak_scale) = nullptr;

        // fold_need with burial damping.
        void (*fold_need_buried)(Out error, float scale, float maximum, float power, const BurialGrowth&) = nullptr;
        // fold_need that takes its scale, the mean error of the rows `free` does not mark, on the GPU. Without a
        // positive error nothing changes. `free` and `burial` are optional.
        void (*fold_need_gpu_stats)(Out error, In free, float maximum, float power, const BurialGrowth* burial) = nullptr;

        // For rows the window saw, adds it to the persistent sums after limiting their weight to `history` views.
        // window_error of every row becomes its mean error per view.
        void (*update_opportunities)(Out error, Out mass, Out views, Out window_error, In window_mass,
                                     In window_views, float history) = nullptr;

        // ranked = ranked^coverage_power * max(peak, 1e-6)^peak_power
        void (*peak_salience_rank)(Out ranked, In peak, float coverage_power, float peak_power) = nullptr;

        // Which rows may retire (Bool [N]) and their key, ascending: peak - 1 for dead rows (peak < dead_peak),
        // else the reach. prune, free, frozen, covered_factor and evidence are optional.
        void (*retire_candidates_and_key)(In peak, In renders, In raw_opacity, In prune, In free, In frozen,
                                          In covered_factor, float grace, float keep_reach, float dead_peak,
                                          Out eligible, Out key, const BurialEvidence* evidence) = nullptr;

        // Sets accepted[k] (Bool) unless retiring the Int64 row candidates[k] would leave its cell below the
        // minimum count or area of splats on LiDAR support. free and pruned are optional.
        void (*filter_victims_by_cell_coverage)(In means, In log_scales, In raw_opacity, In raw_support, In free,
                                                In pruned, In candidates, const CellCoverage&, Out accepted) = nullptr;
    };

    struct MrnfOps {
        void (*noise)(
            Out means, In raw_opacity, In visibility, In frozen,
            const MrnfNoiseParams&);

        void (*decay)(
            Out raw_opacity, Out log_scales, In frozen,
            const DecayParams&);

        Bounds (*percentile_bounds)(In means, float percentile);

        void (*gumbel)(
            lfs::training::GumbelTopKScratch* scratch, In weights, Out indices,
            const GumbelParams&);

        // Folds densification row 1 into the max and clears only that row.
        void (*fold_error)(Out weight_max, Out densification);

        size_t (*compact_bool_indices)(In mask, Out indices, size_t count);
        void (*prune_bounds)(In means, In scale_max, Out mask, std::array<float, 3> center, float maximum, float log_maximum);
        void (*replace_parent_weights)(In opacity, In visibility, In active, In trainable, In edge, Out weights);

        // The K-th largest value over the rows `include` keeps (all rows when
        // invalid). Needs 0 < K <= the included rows.
        float (*kth_largest)(In values, In include, size_t k);

        // The rows.numel() rows the growth exchange gives up first. A row's
        // rank is the later of its positions in ascending `primary` and
        // `secondary` importance (secondary may be invalid; ties by row);
        // rows come out by rank, ties by row, ineligible rows last.
        void (*rank_exchange_rows)(In primary, In secondary, In eligible, Out rows);
        const MrnfGrowthOps* growth = nullptr;

        // Whether decay takes the DecayParams fields after `reach`. Callers must not set them otherwise.
        bool shaped_decay = false;

        // percentile_bounds over the rows `include` (Bool [N]) keeps.
        Bounds (*included_percentile_bounds)(In means, In include, float percentile) = nullptr;

        // replace_parent_weights with the guidance taken from raw scores in the same pass.
        void (*replace_parent_weights_guided)(In opacity, In visibility, In active, In trainable,
                                              const EdgeGuidance&, Out weights) = nullptr;
        void (*apply_edge_guidance)(Out weights, const EdgeGuidance&) = nullptr;

        // Adds one view's edge scores, divided by `denominator` when it is positive, to score_sum and clears them.
        // Frozen rows and scores that are not finite add nothing.
        void (*normalize_accumulate_and_zero_edge_scores)(Out view_scores, Out score_sum, In frozen,
                                                          float denominator) = nullptr;
    };

} // namespace lfs::gpu_ops

namespace lfs::training {
    // kth_largest and rank_exchange_rows built from tensor ops, for backends
    // without dedicated kernels.
    float portable_mrnf_kth_largest(gpu_ops::In values, gpu_ops::In include, size_t k);
    void portable_mrnf_rank_exchange_rows(gpu_ops::In primary, gpu_ops::In secondary, gpu_ops::In eligible,
                                          gpu_ops::Out rows);
    // MrnfGrowthOps from one Slang program (mrnf_growth.slang), for backends that run GpuKernelModule programs.
    const gpu_ops::MrnfGrowthOps& portable_mrnf_growth_ops();
} // namespace lfs::training
