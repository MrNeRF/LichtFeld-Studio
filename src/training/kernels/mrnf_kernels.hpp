/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "lfs/training/camera_clearance.cuh"
#include "support_envelope.cuh"
#include <cstddef>
#include <cstdint>
#include <utility>

namespace lfs::training::mrnf_strategy {

    struct MRNFBounds {
        float center[3];
        float extent[3];
        float median_size;
        float max_extent;
    };

    // Edge guidance of row i is 1 + weight * score_i / median, where median is
    // the scores' positive median (0 when none is positive: factor 1) and NaN
    // scores count as 0. Null scores disable it.
    struct EdgeGuidance {
        const float* scores = nullptr;
        float median = 0.0f;
        float weight = 0.0f;
    };

    // sigmoid(raw_opacities) * (visibility > 0), masked and edge-guided.
    void launch_replace_parent_weights(
        const float* raw_opacities,
        const float* visibility,
        const bool* active_mask,
        const bool* trainable_mask,
        EdgeGuidance edge_guidance,
        float* output,
        size_t N,
        void* stream = nullptr);

    // weights *= edge guidance factor.
    void launch_apply_edge_guidance(float* weights, EdgeGuidance edge_guidance, size_t N,
                                    void* stream = nullptr);

    // The `count` eligible rows with the lowest value (exchange victims and retirees): ascending value,
    // NaN last, ties by row; ineligible rows come after every eligible one.
    void launch_lowest_eligible_rows(
        const float* values,
        const bool* eligible,
        size_t N,
        size_t count,
        int64_t* rows,
        void* stream = nullptr);

    void launch_fill_index_mask(
        const int64_t* indices,
        size_t count,
        bool* mask,
        void* stream = nullptr);

    /**
     * Per-iteration exploration noise for low-opacity splats.
     *
     * weight = (1 - sigmoid(raw_opac))^150 * visible * lr_mean * noise_weight
     * means += clamp(N(0,1) * weight, -median_scale, +median_scale)
     *
     * @param means [N, 3] — positions (modified in-place)
     * @param raw_opacities [N] — raw opacity values
     * @param vis_count [N] — visibility counts (> 0 means visible)
     * @param frozen_mask [N] — optional mask of rows that must not be modified
     * @param frozen_mask_size — number of entries in frozen_mask
     * @param lr_mean — current mean learning rate
     * @param noise_weight — exploration noise multiplier
     * @param median_scale — clamp range for noise
     * @param N — number of splats
     * @param seed — RNG seed
     * @param stream — CUDA stream
     */
    void launch_mrnf_noise_injection(
        float* means,
        const float* raw_opacities,
        const float* vis_count,
        const bool* frozen_mask,
        size_t frozen_mask_size,
        float lr_mean,
        float noise_weight,
        float median_scale,
        size_t N,
        uint64_t seed,
        void* stream = nullptr);

    /**
     * Time-dependent opacity and scale decay.
     *
     * opac = sigmoid(raw_opac) - opacity_decay * (1 - train_t)
     * scale = exp(log_scale) * (1 - scale_decay * (1 - train_t))
     *
     * @param raw_opacities [N] — raw opacities (modified in-place)
     * @param log_scales [N, 3] — log scales (modified in-place)
     * @param frozen_mask [N] — optional mask of rows that must not be modified
     * @param frozen_mask_size — number of entries in frozen_mask
     * @param opacity_decay — opacity decay rate
     * @param scale_decay — scale decay rate
     * @param train_t — current training progress [0, 1]
     * @param N — number of splats
     * @param stream — CUDA stream
     * @param reach [N] — optional per-row factor; a row with r < 1 takes opacity_decay x r and scale_decay x r
     *        (r <= 0 leaves it as it is), r >= 1 decays as without it
     * @param max_elongation_ratio — when > 1, softly pulls only the longest log-scale axis toward
     *        s_mid + log(1 + 0.5 * (R - 1)) by 12% * r of excess; leaves s_mid/s_min untouched
     *        and leaves hard clamping + outward Adam momentum clamping to launch_enforce_elongation_scales
     * @param planar_surfel_mask — optional [N] bool mask of verified solid planar LiDAR surfels;
     *        when true on row idx, applies pure (1 - op)^2 opacity-decay relief and 0.35 + 0.65*(1 - op^2)
     *        scale-decay relief while keeping non-planar/floater decay unchanged
     * @param planar_surfel_mask_size — number of entries in planar_surfel_mask
     * @param opacity_decay_solid — opacity decay rate of a fully opaque splat. The rate falls from opacity_decay at
     *        opacity 0 to this at opacity 1 with (1 - op)^2. Negative or equal to opacity_decay: one rate for all.
     *        Rows under opaque_preserving or planar_surfel_mask relief keep their own taper.
     */
    void launch_mrnf_decay(
        float* raw_opacities,
        float* log_scales,
        const bool* frozen_mask,
        size_t frozen_mask_size,
        float opacity_decay,
        float scale_decay,
        float train_t,
        size_t N,
        void* stream = nullptr,
        const float* rendered_count = nullptr,
        const float* reach = nullptr,
        bool opaque_preserving = false,
        bool scale_decay_rendered_only = false,
        float max_elongation_ratio = 0.0f,
        const bool* planar_surfel_mask = nullptr,
        size_t planar_surfel_mask_size = 0,
        float opacity_decay_solid = -1.0f,
        const float* means = nullptr,
        const CameraClearanceParams* camera_clearance = nullptr,
        const float* signed_evidence = nullptr,
        const float* rotations = nullptr);

    /**
     * Compute percentile-based bounding box on GPU.
     *
     * Finds the p-th and (1-p)-th percentiles along each axis using partial sort,
     * then computes center, extent, median_size, and max_extent.
     *
     * @param means [N, 3] — splat positions
     * @param N — number of splats
     * @param percentile — fraction for bounds (0.8 = central 80%, i.e. p10/p90)
     * @param bounds — output bounding box
     * @param stream — CUDA stream
     */
    void launch_percentile_bounds(
        const float* means,
        size_t N,
        float percentile,
        MRNFBounds* bounds,
        void* stream = nullptr,
        const bool* include_mask = nullptr,
        size_t active_n = 0);

    std::pair<size_t, size_t> percentile_bounds_ranks(size_t n, float percentile);

    // Median of geomean(exp(scaling_raw)); out_valid is false when no usable extent remains.
    void launch_median_geomean_extent(
        const float* scaling_raw,
        size_t N,
        float* out_median,
        bool* out_valid,
        void* stream = nullptr,
        const bool* include_mask = nullptr);

    /**
     * Gumbel-top-k sampling — weighted sampling without replacement.
     *
     * key[i] = -log(-log(U)) + log(weight[i])
     * selected = top_k(key, K)
     *
     * Rows with non-positive or NaN weight are picked only when K exceeds
     * the positive rows. Output is in descending key order.
     *
     * @param weights [N] — sampling weights (non-negative)
     * @param N — total number of elements
     * @param K — number of samples to draw
     * @param seed — RNG seed
     * @param output_indices [K] — output: selected indices
     * @param stream — CUDA stream
     */
    void launch_gumbel_topk(
        const float* weights,
        size_t N,
        size_t K,
        uint64_t seed,
        int64_t* output_indices,
        void* stream = nullptr);

    // The K-th largest of values[i] over the rows where include[i] is set
    // (all rows when include is null), without sorting. Needs K <= N and,
    // with include, K <= the included rows.
    [[nodiscard]] float launch_kth_largest(
        const float* values,
        const bool* include,
        size_t N,
        size_t K,
        void* stream = nullptr);

    void launch_far_field_mask(
        const float* means,
        float centroid_x,
        float centroid_y,
        float centroid_z,
        float far_radius,
        bool* far_out,
        size_t N,
        void* stream = nullptr);

    // Ray-depth rows (lfs/training/ray_depth_step.cuh) of split children: anchor and baseline spread from the
    // parent, fresh moments for both, as the parent's other optimizer state is reset too.
    void launch_ray_depth_inherit(
        float* state,
        const int64_t* parents,
        const int64_t* children,
        size_t K,
        void* stream = nullptr);

    // Growth at the cap (mrnf_growth_kernels.cu).
    // Folds one view of a [4, N] densification_info into the window for the rows in
    // visible_indices[0..n_visible). Rows 0 and 1 hold this view's coverage and error, row 2 the window
    // coverage and row 3 the count of views with error. Adds s^0.2 of this view's error s to
    // refine_weight, moves the coverage to row 2 and clears rows 0 and 1. With coverage_views ([N]),
    // also counts the views with coverage > 0. Frozen rows collect nothing. The same pass raises peak
    // to this step's blend peak, stored pre-divided by the host blend_peak_scale
    // (inv_peak_scale = 1 / blend_peak_scale), and clears step_peak.
    void launch_fold_step_stats_sparse(
        const uint32_t* visible_indices,
        size_t n_visible,
        float* refine_weight,
        float* densification_info,
        float* coverage_views,
        const bool* frozen_mask,
        size_t frozen_n,
        float* step_peak,
        float* peak,
        float* renders,
        float inv_peak_scale,
        size_t N,
        void* stream = nullptr);

    // The same fold over all N rows; rows without per-step input are not written.
    void launch_fold_step_stats_dense(
        float* refine_weight,
        float* densification_info,
        float* coverage_views,
        const bool* frozen_mask,
        size_t frozen_n,
        float* step_peak,
        float* peak,
        float* renders,
        float inv_peak_scale,
        size_t N,
        void* stream = nullptr);

    // Fused single-pass edge-score normalize + accumulate + zero, skipping zero entries.
    // Divides non-zero finite non-frozen values by `denom` when `denom > 0`, and clears
    // all non-zero/NaN entries in `edge_view_scores` back to 0.
    void launch_normalize_accumulate_and_zero_edge_scores(
        float* edge_view_scores,
        float* edge_score_sum,
        const bool* frozen_mask,
        size_t frozen_n,
        float denom,
        size_t N,
        void* stream = nullptr);

    // refine_weight = refine_weight / max(view count, 1), with the count in row 3.
    void launch_refine_error_view_mean(
        float* refine_weight,
        const float* densification_info,
        size_t N,
        void* stream = nullptr);

    size_t sort_int64_temp_bytes(size_t count, int end_bit = 64);

    void launch_sort_int64(
        const int64_t* in,
        int64_t* out,
        size_t count,
        void* temp_storage,
        size_t temp_bytes,
        void* stream = nullptr,
        int end_bit = 64);

    void launch_update_opportunities(float* error, float* mass, float* views,
                                     float* window_error, const float* window_mass,
                                     const float* window_views, float history, size_t n);

    // Need-guided growth: turns the refine window's error into NEED in place,
    //   need = min(error / error_scale, error_max)^power; non-positive and NaN errors give 0.
    // Optional existing-evidence inputs for damping growth ONLY on strictly observer-verified
    // buried oversized parents (0 extra persistent bytes/splat, 0 FastGS changes).
    struct SubsurfaceBurialGrowthArgs {
        SupportEnvelopeParams env{};
        CameraClearanceParams camera_clearance{};
        const float* rotations = nullptr;       // [N, 4] raw wxyz for extent-aware clearance
        const float* means = nullptr;           // [N, 3]
        const float* log_scales = nullptr;      // [N, 3]
        const float* raw_opacities = nullptr;   // [N]
        const float* ray_depth_state = nullptr; // [N, 6]
        const float* signed_evidence = nullptr; // [N, kStateStride] SERV-inspired signed multiview evidence
        float giant_log_size_floor = 0.0f;      // log(6 * median_scale)
        float ray_min_depth = 0.0f;             // 0.5 * floor_margin for DDA crossing
        float ray_min_plunge_tan = 0.20f;       // plunge guard sparing shallow horizons
        float faint_opacity_cutoff = 0.05f;     // faint buried giants get zero need
    };

    void launch_fold_need(
        float* error_inout,
        float error_scale,
        float error_max,
        float power,
        size_t N,
        void* stream = nullptr,
        const SubsurfaceBurialGrowthArgs* burial = nullptr);

    // Zero-sync GPU-side variant of fold_need: reduces active mean error & positive count
    // directly into a 16-byte device struct and transforms error_inout in place.
    void launch_fold_need_gpu_stats(
        float* error_inout,
        const bool* free_mask,
        float error_max,
        float power,
        size_t N,
        void* stream = nullptr,
        const SubsurfaceBurialGrowthArgs* burial = nullptr);

    // Peak-salience victim ranking: ranked[i] = cov[i]^cov_alpha * max(blend_peak[i], 1e-6)^peak_beta.
    // Protects small high-opacity detail splats (wires, foliage, text) while recycling large faint blobs.
    void launch_peak_salience_rank(
        float* ranked_inout,
        const float* blend_peak,
        float cov_alpha,
        float peak_beta,
        size_t N,
        void* stream = nullptr);

    // Retire quota and keep covered (mrnf_retire_kernels.cu).
    // Peak blend weight, one launch per training step after the backward: renders += 1 where step_peak > 0,
    // peak = max(peak x peak_decay, step_peak), and step_peak is cleared for the next step.
    void launch_blend_peak_update(
        float* step_peak,
        float* peak,
        float* renders,
        float peak_decay,
        size_t N,
        void* stream = nullptr);

    // Optional existing-evidence inputs for conservative retirement-time keep-covered override.
    // All pointers are borrowed from MRNF's existing per-splat buffers (0 persistent bytes/splat).
    struct SubsurfaceEvidenceArgs {
        SupportEnvelopeParams env{};
        CameraClearanceParams camera_clearance{};
        const float* rotations = nullptr;       // [N, 4] raw wxyz for extent-aware clearance
        const float* means = nullptr;           // [N, 3] world positions
        const float* log_scales = nullptr;      // [N, 3] log scales
        const float* ray_depth_state = nullptr; // [N, 6] borrowed observer anchor state
        const float* signed_evidence = nullptr; // [N, kStateStride] SERV-inspired signed multiview evidence
        const float* rendered_count = nullptr;  // [N] projected views in current window
        const float* window_error = nullptr;    // [N] current-window unaveraged error sum
        const float* opp_error = nullptr;       // [N] persistent-growth error sum (optional)
        const float* view_count = nullptr;      // [N] persistent-growth view count (optional)
        float min_proj = 0.0f;                  // min projected views in current window
        float max_reach = 0.03f;                // max recent peak / opacity
        float max_win_err_per_view = 0.0f;      // <0 disables win_err veto; 0 requires exact 0; >0 ratio * max(1, proj)
        float giant_log_size_floor = 0.0f;      // log(6 * median_scale)
        float min_depth = 0.0f;                 // local burial depth below h_cut (world units)
        float deep_local_min_depth = 0.0f;      // >0: local depth beyond which win_err veto lifts (impossible deep burial)
        float ray_min_depth = 0.0f;             // DDA crossing depth below h_cut (defaults to min_depth if <=0)
        float ray_min_plunge_tan = 0.0f;        // min downward slope (drop/horiz) for DDA crossing (spares horizons)
        bool enable_local = false;              // conservative local burial under finite h_cut
        bool enable_ray_crossing = false;       // grid-clipped 2D DDA observer-ray crossing
        bool ray_bypass_win_err = false;        // if true, verified deep DDA crossings also bypass win_err veto
        bool post_dead_priority = false;        // rank live buried giants in [-0.50, -0.01], strictly behind dead rows
        bool kept_only = true;                  // if false, also classify faint/non-kept buried giants
        uint32_t* diag_counts = nullptr;        // optional [5] counters: local, ray, no_anchor, high_reach, win_err
        uint8_t* category_out = nullptr;        // optional [N] tag: 0=ordinary, 1=local_buried, 2=ray_buried
    };

    // Keep covered. A row's reach: for a row rendered at least grace times, clamp(peak / max(sigmoid(raw
    // opacity), 1e-6), 0, 1), the share of its opacity that reached a photo in its best recent view; 1 for the
    // others. factor: the reach for a kept row (reach < keep_reach and largest log-scale >= log_size_floor), 1 for
    // every other row.
    void launch_mrnf_covered_factor(
        const float* peak,
        const float* renders,
        const float* raw_opacities,
        const float* log_scales,
        float grace,
        float keep_reach,
        float log_size_floor,
        size_t N,
        float* factor,
        void* stream = nullptr,
        const float* means = nullptr,
        const CameraClearanceParams* camera_clearance = nullptr,
        const float* signed_evidence = nullptr,
        const float* rotations = nullptr);

    // Retire rank key, ascending: peak - 1 for a dead row (peak < dead_peak), so dead rows come first, by peak;
    // the reach of every other row, as in launch_mrnf_covered_factor.
    void launch_mrnf_retire_key(const float* peak, const float* raw_opacities, float dead_peak, size_t N, float* key,
                                void* stream = nullptr);

    // Fused retirement eligibility and ascending rank key: computes eligible[i] and key[i] in one pass.
    // Preserves ordinary dead [-1, -1 + dead_peak) and live [0, 1] key ordering identically. When subsurf
    // is provided, oversized visually-inactive keep-covered rows that are quiet in the current window and
    // contradicted by a valid observer's support envelope lose keep-covered shelter in this selector only.
    void launch_mrnf_retire_candidates_and_key(
        const float* peak,
        const float* renders,
        const float* raw_opacities,
        const bool* prune_mask,
        const bool* free_mask,
        const bool* frozen_mask,
        size_t frozen_mask_size,
        const float* covered_factor,
        float grace,
        float keep_reach,
        float dead_peak,
        size_t N,
        bool* eligible_out,
        float* key_out,
        void* stream = nullptr,
        const SubsurfaceEvidenceArgs* subsurf = nullptr);

    // Spatial cell-coverage guard for LiDAR raw-support splats: filters candidate victim rows so no
    // occupied voxel cell of side `cell_size` drops below `min_cell_count` live raw-support splats or
    // below `min_cell_area_m2` effective opaque tangent area. Off-surface (!raw_support) and low-opacity
    // (<0.15) candidates are always accepted. Writes `accepted_mask[k]` for each `cand_rows[k]`.
    void launch_filter_victims_by_cell_coverage(
        const float* means,
        const float* log_scales,
        const float* raw_opacities,
        const bool* raw_support,
        const bool* free_mask,
        const bool* already_pruned,
        size_t N,
        const int64_t* cand_rows,
        size_t n_cand,
        float cell_size,
        int min_cell_count,
        float min_cell_area_m2,
        bool* accepted_mask,
        void* stream = nullptr);
} // namespace lfs::training::mrnf_strategy
