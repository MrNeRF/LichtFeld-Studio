/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "lfs/training/camera_clearance.cuh"
#include "support_envelope.cuh"
#include <cstddef>
#include <cstdint>
#include <limits>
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
        void* stream = nullptr,
        const SupportEnvelopeParams* support_envelope = nullptr);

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
    // Parameters for identifying actively occluded giant volumetric backing clouds while
    // strictly protecting distant/sub-pixel visible geometry, positive multi-view surfaces,
    // absent-window splats, and thin planar walls/terrain.
    struct OccludedCloudFilterParams {
        const float* blend_peak = nullptr;            // [N] true flushed peak blend weight
        const float* renders = nullptr;               // [N] historical render sightings since birth
        const float* window_vis = nullptr;            // [N_vis] current-window visibility accumulator (sum T*alpha)
        size_t window_vis_size = 0;                   // bounds guard (decay runs before _densification_info resize)
        const float* projected_count = nullptr;       // [N_proj] current-window frustum projections (incl. occluded)
        size_t projected_count_size = 0;              // bounds guard
        const float* window_contrib_views = nullptr;  // [N_cv] current-window contributing views (same window as projected_count)
        size_t window_contrib_views_size = 0;         // bounds guard
        const float* window_expected_alpha = nullptr; // [N_ea] current-window analytical unoccluded alpha sum on contributing in-frame views
        size_t window_expected_alpha_size = 0;        // bounds guard
        float cam_centroid_x = 0.0f;                  // training camera hull centroid
        float cam_centroid_y = 0.0f;
        float cam_centroid_z = 0.0f;
        float orbit_radius = 0.0f;                    // raw max_c ||c - centroid|| for exterior classification
        float cam_max_radius = 0.0f;                  // conservative upper bound on max_c ||c - centroid|| for d_max
        float min_focal_px = 0.0f;                    // min_c min_sensor sigma_min(J_pixel) at active res (<= 0 disables)
        float rs_omega_shear = 0.0f;                  // max rolling-shutter rotational scanline compression factor
        float rs_dt_shear = 0.0f;                     // max rolling-shutter translational scanline compression (m)
        float min_sigma_px = 0.75f;                   // lower bound on minor-axis screen sigma (px); reach_lb(0.75) = 0.582 >> 0.40
        bool mip_filter = true;                       // conservative default; runtime sets actual _params->mip_filter
        bool terminal_audit = false;                  // true at final post-polish step (0 recovery steps remaining)
    };

#ifdef __CUDACC__
    __device__ __forceinline__ bool eval_cloud_footprint_occlusion(
        const size_t idx,
        const OccludedCloudFilterParams& cloud,
        float& out_footprint_ratio,
        float& out_contrib_ratio,
        float& out_expected_alpha) {
        out_footprint_ratio = 1.0f;
        out_contrib_ratio = 1.0f;
        out_expected_alpha = 0.0f;
        if (cloud.window_contrib_views != nullptr && idx < cloud.window_contrib_views_size &&
            cloud.projected_count != nullptr && idx < cloud.projected_count_size &&
            cloud.projected_count[idx] > 0.0f) {
            out_contrib_ratio = cloud.window_contrib_views[idx] / cloud.projected_count[idx];
        }
        if (cloud.window_vis != nullptr && idx < cloud.window_vis_size &&
            cloud.window_expected_alpha != nullptr && idx < cloud.window_expected_alpha_size) {
            const float exp_a = cloud.window_expected_alpha[idx];
            if (isfinite(exp_a) && exp_a > 1.0f) {
                const float vis = cloud.window_vis[idx];
                if (isfinite(vis) && vis >= 0.0f) {
                    out_expected_alpha = exp_a;
                    out_footprint_ratio = vis / exp_a;
                    return true;
                }
            }
        }
        return false;
    }

    __device__ __forceinline__ bool is_oversized_occluded_cloud(
        const size_t idx,
        const OccludedCloudFilterParams& cloud,
        const float* __restrict__ means,
        const float* __restrict__ log_scales,
        const float* __restrict__ raw_opacities,
        const float covered_log_size_floor,
        const bool coherent_positive_support) {
        if (coherent_positive_support ||
            means == nullptr || log_scales == nullptr || raw_opacities == nullptr ||
            cloud.blend_peak == nullptr || cloud.renders == nullptr ||
            !(cloud.min_focal_px > 0.0f) || !isfinite(cloud.min_focal_px) ||
            !isfinite(cloud.cam_max_radius) || cloud.cam_max_radius < 0.0f ||
            !isfinite(cloud.rs_omega_shear) || cloud.rs_omega_shear < 0.0f ||
            !isfinite(cloud.rs_dt_shear) || cloud.rs_dt_shear < 0.0f ||
            !isfinite(covered_log_size_floor)) {
            return false;
        }
        const float op_row = 1.0f / (1.0f + expf(-raw_opacities[idx]));
        // Require op_row >= 0.05 so low opacity never mimics occlusion via denominator clamping.
        if (!(op_row >= 0.05f)) {
            return false;
        }
        const float true_reach = fminf(fmaxf(cloud.blend_peak[idx] / op_row, 0.0f), 1.0f);
        const bool has_window_vis =
            cloud.window_vis != nullptr && idx < cloud.window_vis_size && cloud.window_vis[idx] > 0.0f;
        const bool has_proj_history =
            cloud.projected_count != nullptr && idx < cloud.projected_count_size &&
            (cloud.projected_count[idx] >= 24.0f);
        float fp_ratio = 1.0f;
        float contrib_ratio = 1.0f;
        float exp_alpha = 0.0f;
        const bool have_fp = eval_cloud_footprint_occlusion(idx, cloud, fp_ratio, contrib_ratio, exp_alpha);
        const bool footprint_heavily_occluded =
            have_fp && has_proj_history && exp_alpha >= 64.0f &&
            fp_ratio < 0.020f && contrib_ratio < 0.20f;
        const bool partially_occluded =
            has_window_vis && ((cloud.renders[idx] >= 30.0f) || has_proj_history) &&
            ((true_reach < 0.40f) || footprint_heavily_occluded);
        const bool completely_occluded =
            !has_window_vis && has_proj_history && (cloud.blend_peak[idx] < 0.01f);
        if (!partially_occluded && !completely_occluded) {
            return false;
        }
        const float ls0 = log_scales[idx * 3u + 0u];
        const float ls1 = log_scales[idx * 3u + 1u];
        const float ls2 = log_scales[idx * 3u + 2u];
        if (!isfinite(ls0) || !isfinite(ls1) || !isfinite(ls2)) {
            return false;
        }
        const float ls_max = fmaxf(ls0, fmaxf(ls1, ls2));
        const float ls_min = fminf(ls0, fminf(ls1, ls2));
        const float ls_mid = ls0 + ls1 + ls2 - ls_max - ls_min;
        // covered_log_size_floor = log(6 * med_smax):
        // + log(2.0) = 12 * med_smax, - log(2.0) = 3 * med_smax.
        const float log_aspect = ls_min - ls_max;
        const bool volumetric =
            (log_aspect > -1.7147984f) ||
            (log_aspect > -2.5257286f && ls_min >= covered_log_size_floor - 0.6931472f);
        const bool giant_volumetric = volumetric && (ls_max >= covered_log_size_floor + 0.6931472f);
        const bool giant_sheet_candidate =
            !volumetric && (ls_max >= fmaxf(covered_log_size_floor + 0.6931472f, 0.0f)) &&
            (ls_mid >= covered_log_size_floor);
        // Oversized perimeter wisps inside the radial hull require >99% footprint occlusion,
        // rare contributing views (<12%), visually negligible peak (<0.08) and reach (<0.15),
        // AND resolved projected mid-axis (>= min_sigma_px) so interior walls and distant
        // landmarks are strictly preserved.
        const bool footprint_wisp_candidate =
            have_fp && has_proj_history && exp_alpha >= 128.0f &&
            fp_ratio < 0.010f && contrib_ratio < 0.12f &&
            cloud.blend_peak[idx] < 0.08f && true_reach < 0.15f &&
            (ls_max >= covered_log_size_floor) &&
            (ls_mid >= covered_log_size_floor - 0.6931472f);
        if (!giant_volumetric && !giant_sheet_candidate && !footprint_wisp_candidate) {
            return false;
        }
        // Triangle-inequality + exact lens-Jacobian + rolling-shutter lower bound on screen sigma
        // across EVERY camera and EVERY valid sensor ray in the dataset:
        //   sigma_px >= (min_focal_px * s) / (D_max * (1 + rs_omega_shear) + rs_dt_shear).
        // At sigma_px >= 0.75 px, even worst-case mip dilation (0.1 I) and pixel-center offset
        // guarantee reach_lb >= (0.5625 / 0.6625) * exp(-0.25 / 0.6625) = 0.5822 >> 0.40.
        const float mx = means[idx * 3u + 0u];
        const float my = means[idx * 3u + 1u];
        const float mz = means[idx * 3u + 2u];
        if (!isfinite(mx) || !isfinite(my) || !isfinite(mz)) {
            return false;
        }
        const float dx = mx - cloud.cam_centroid_x;
        const float dy = my - cloud.cam_centroid_y;
        const float dz = mz - cloud.cam_centroid_z;
        const float d_centroid = sqrtf(dx * dx + dy * dy + dz * dz);
        const float d_max = d_centroid + cloud.cam_max_radius;
        const float d_eff = d_max * (1.0f + cloud.rs_omega_shear) + cloud.rs_dt_shear;
        if (!(d_eff > 1e-6f) || !isfinite(d_eff)) {
            return false;
        }
        if (giant_volumetric) {
            const float s_min = expf(fminf(ls_min, 20.0f));
            const float sigma_min_px_lb = cloud.min_focal_px * s_min / d_eff;
            if (sigma_min_px_lb >= cloud.min_sigma_px) {
                return true;
            }
        }
        const float s_mid = expf(fminf(ls_mid, 20.0f));
        const float sigma_mid_px_lb = cloud.min_focal_px * s_mid / d_eff;
        if (!(sigma_mid_px_lb >= cloud.min_sigma_px)) {
            return false;
        }
        if (footprint_wisp_candidate) {
            return true;
        }
        if (!giant_sheet_candidate) {
            return false;
        }
        // Flat 2D backing sheets are ONLY classified strictly outside 1.10x the raw camera hull
        // radius (never interior facades/walls), require a resolved middle axis (>= min_sigma_px),
        // AND require either true_reach below the active rasterizer's minor-axis reach lower bound
        // (respecting mip_filter=false non-attenuated 0.3 I dilation vs mip_filter=true 0.1 I)
        // or direct footprint occlusion measured from actual projected conic_opacity.
        const float ext_r = cloud.orbit_radius > 0.0f ? cloud.orbit_radius : cloud.cam_max_radius;
        if (!(ext_r > 0.0f) || !(d_centroid > 1.10f * ext_r)) {
            return false;
        }
        if (footprint_heavily_occluded) {
            return true;
        }
        const float s_min_sheet = expf(fminf(ls_min, 20.0f));
        const float sigma_min_sheet = cloud.min_focal_px * s_min_sheet / d_eff;
        const float v_min_sheet = sigma_min_sheet * sigma_min_sheet;
        const float dilation = cloud.mip_filter ? 0.1f : 0.3f;
        const float amp_lb = cloud.mip_filter ? (v_min_sheet / (v_min_sheet + dilation)) : 1.0f;
        const float reach_lb_sheet = amp_lb * expf(-0.25f / (v_min_sheet + dilation));
        return true_reach < reach_lb_sheet;
    }
#endif

    // Capacity-independent mask marking demonstrably occluded underground blobs and demonstrably
    // occluded giant volumetric backing clouds for direct pruning (sparing all visible, positive-
    // support, active-error, freshly-split, planar, or sub-pixel distant geometry).
    void launch_compute_mrnf_unsupported_cloud_mask(
        const float* means,
        const float* log_scales,
        const float* raw_opacities,
        const float* blend_peak,
        const float* renders,
        const float* projected_count,
        const float* window_error,
        const float* signed_evidence,
        const bool* planar_surfel_mask,
        size_t planar_surfel_mask_size,
        const SupportEnvelopeParams* support_envelope,
        const OccludedCloudFilterParams* cloud_filter,
        float covered_log_size_floor,
        bool final_audit,
        size_t N,
        bool* out_mask,
        void* stream = nullptr);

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
        const float* rotations = nullptr,
        const SupportEnvelopeParams* support_envelope = nullptr,
        float covered_log_size_floor = std::numeric_limits<float>::infinity(),
        const OccludedCloudFilterParams* cloud_filter = nullptr,
        bool extent_clearance = true,
        float* persistent_screen_share = nullptr,
        float exterior_ewa_limit = 0.0f);

    // In-place exponentially decayed max of per-splat angular screen share across refine windows.
    void launch_update_persistent_screen_share(
        float* persistent,
        const float* window_max,
        float decay,
        size_t N,
        void* stream = nullptr);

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
        OccludedCloudFilterParams cloud_filter{};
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
        OccludedCloudFilterParams cloud_filter{};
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
        const float* rotations = nullptr,
        const SupportEnvelopeParams* support_envelope = nullptr,
        const OccludedCloudFilterParams* cloud_filter = nullptr);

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
