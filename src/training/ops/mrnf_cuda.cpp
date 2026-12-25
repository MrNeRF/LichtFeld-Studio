/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/ops/mrnf_cuda.hpp"

#include "core/tensor/backend/cuda/kernels/tensor_ops.hpp"
#include "core/tensor_cuda_interop.hpp"
#include "kernels/mrnf_kernels.hpp"

#include <array>

namespace lfs::training {
    namespace {

        using lfs::gpu_ops::Bounds;
        using lfs::gpu_ops::DecayParams;
        using lfs::gpu_ops::GumbelParams;
        using lfs::gpu_ops::MrnfNoiseParams;
        using lfs::gpu_ops::Tensor;

        template <typename T>
        [[nodiscard]] const T* optional_ptr(const Tensor& tensor, size_t& count) {
            if (!tensor.is_valid()) {
                count = 0;
                return nullptr;
            }
            count = tensor.numel();
            return tensor.ptr<T>();
        }

        template <typename T>
        [[nodiscard]] const T* optional(const Tensor& tensor) {
            return tensor.is_valid() ? tensor.ptr<T>() : nullptr;
        }

        template <typename T>
        [[nodiscard]] T* optional_out(Tensor& tensor) {
            return tensor.is_valid() ? tensor.ptr<T>() : nullptr;
        }

        [[nodiscard]] mrnf_strategy::EdgeGuidance native(const gpu_ops::EdgeGuidance& guidance) {
            return {.scores = optional<float>(guidance.scores), .median = guidance.median, .weight = guidance.weight};
        }

        [[nodiscard]] mrnf_strategy::SupportEnvelopeParams native(const gpu_ops::SupportEnvelope& envelope) {
            if (!envelope.heights.is_valid())
                return {};
            return {.grid = envelope.heights.ptr<float>(),
                    .nx = static_cast<int>(envelope.heights.shape()[0]),
                    .ny = static_cast<int>(envelope.heights.shape()[1]),
                    .n_x = envelope.normal[0],
                    .n_y = envelope.normal[1],
                    .n_z = envelope.normal[2],
                    .e1_x = envelope.e1[0],
                    .e1_y = envelope.e1[1],
                    .e1_z = envelope.e1[2],
                    .e2_x = envelope.e2[0],
                    .e2_y = envelope.e2[1],
                    .e2_z = envelope.e2[2],
                    .u0 = envelope.u0,
                    .v0 = envelope.v0,
                    .inv_cell = envelope.inverse_cell,
                    .floor_h = envelope.floor_height,
                    .floor_margin = envelope.floor_margin};
        }

        [[nodiscard]] mrnf_strategy::SubsurfaceBurialGrowthArgs native(const gpu_ops::BurialGrowth& burial) {
            return {.env = native(burial.envelope),
                    .means = burial.means.ptr<float>(),
                    .log_scales = burial.log_scales.ptr<float>(),
                    .raw_opacities = burial.raw_opacity.ptr<float>(),
                    .ray_depth_state = burial.ray_depth_state.ptr<float>(),
                    .giant_log_size_floor = burial.giant_log_size_floor,
                    .ray_min_depth = burial.ray_min_depth,
                    .ray_min_plunge_tan = burial.ray_min_plunge_tan,
                    .faint_opacity_cutoff = burial.faint_opacity_cutoff};
        }

        [[nodiscard]] mrnf_strategy::SubsurfaceEvidenceArgs native(const gpu_ops::BurialEvidence& evidence) {
            auto counts = evidence.counts;
            auto category = evidence.category;
            return {.env = native(evidence.envelope),
                    .means = evidence.means.ptr<float>(),
                    .log_scales = evidence.log_scales.ptr<float>(),
                    .ray_depth_state = evidence.ray_depth_state.ptr<float>(),
                    .rendered_count = evidence.rendered_count.ptr<float>(),
                    .window_error = evidence.window_error.ptr<float>(),
                    .opp_error = optional<float>(evidence.opportunity_error),
                    .view_count = optional<float>(evidence.opportunity_views),
                    .min_proj = evidence.min_projected_views,
                    .max_reach = evidence.max_reach,
                    .max_win_err_per_view = evidence.max_window_error_per_view,
                    .giant_log_size_floor = evidence.giant_log_size_floor,
                    .min_depth = evidence.min_depth,
                    .deep_local_min_depth = evidence.deep_local_min_depth,
                    .ray_min_depth = evidence.ray_min_depth,
                    .ray_min_plunge_tan = evidence.ray_min_plunge_tan,
                    .enable_local = evidence.local,
                    .enable_ray_crossing = evidence.ray_crossing,
                    .ray_bypass_win_err = evidence.ray_ignores_window_error,
                    .post_dead_priority = evidence.rank_after_dead,
                    .kept_only = evidence.kept_only,
                    .diag_counts = optional_out<uint32_t>(counts),
                    .category_out = optional_out<uint8_t>(category)};
        }

        void noise(
            Tensor& means, const Tensor& raw_opacity, const Tensor& visibility, const Tensor& frozen,
            const MrnfNoiseParams& params) {
            size_t frozen_n = 0;
            const bool* frozen_ptr = optional_ptr<bool>(frozen, frozen_n);
            mrnf_strategy::launch_mrnf_noise_injection(
                means.ptr<float>(),
                raw_opacity.ptr<float>(),
                visibility.ptr<float>(),
                frozen_ptr,
                frozen_n,
                params.lr_mean,
                params.noise_weight,
                params.median_scale,
                means.shape()[0],
                params.seed,
                lfs::core::getCurrentCUDAStream());
        }

        void decay(
            Tensor& raw_opacity, Tensor& log_scales, const Tensor& frozen,
            const DecayParams& params) {
            size_t frozen_n = 0;
            const bool* frozen_ptr = optional_ptr<bool>(frozen, frozen_n);
            mrnf_strategy::launch_mrnf_decay(
                raw_opacity.ptr<float>(),
                log_scales.ptr<float>(),
                frozen_ptr,
                frozen_n,
                params.opacity_decay,
                params.scale_decay,
                params.train_t,
                log_scales.shape()[0],
                lfs::core::getCurrentCUDAStream(),
                params.rendered_count.is_valid() ? params.rendered_count.ptr<float>() : nullptr,
                params.reach.is_valid() ? params.reach.ptr<float>() : nullptr,
                params.opaque_preserving,
                params.scale_decay_rendered_only,
                params.max_elongation,
                optional<bool>(params.planar_surfels),
                params.planar_surfels.is_valid() ? params.planar_surfels.numel() : 0,
                params.opacity_decay_solid);
        }

        Bounds included_percentile_bounds(const Tensor& means, const Tensor& include, const float percentile) {
            mrnf_strategy::MRNFBounds raw{};
            mrnf_strategy::launch_percentile_bounds(
                means.ptr<float>(),
                means.shape()[0],
                percentile,
                &raw,
                lfs::core::getCurrentCUDAStream(),
                optional<bool>(include));
            Bounds bounds{};
            for (int axis = 0; axis < 3; ++axis) {
                bounds.center[axis] = raw.center[axis];
                bounds.extent[axis] = raw.extent[axis];
            }
            bounds.median_size = raw.median_size;
            bounds.max_extent = raw.max_extent;
            return bounds;
        }

        Bounds percentile_bounds(const Tensor& means, const float percentile) {
            return included_percentile_bounds(means, Tensor{}, percentile);
        }

        void gumbel(
            GumbelTopKScratch*, const Tensor& weights, Tensor& indices,
            const GumbelParams& params) {
            mrnf_strategy::launch_gumbel_topk(
                weights.ptr<float>(),
                weights.numel(),
                indices.numel(),
                params.seed,
                indices.ptr<int64_t>(),
                lfs::core::getCurrentCUDAStream());
        }

        void fold_error(Tensor& weight_max, Tensor& densification) {
            mrnf_strategy::launch_fold_densification_error_and_zero(
                weight_max.ptr<float>(),
                densification.ptr<float>(),
                weight_max.numel(),
                lfs::core::getCurrentCUDAStream());
        }

        size_t compact_bool_indices(const Tensor& mask, Tensor& indices, size_t count) {
            return core::tensor_ops::launch_nonzero_bool(mask.ptr<unsigned char>(), indices.ptr<int64_t>(),
                                                         mask.numel(), count, mask.stream());
        }
        void prune_bounds(const Tensor& means, const Tensor& scale_max, Tensor& mask,
                          std::array<float, 3> center, float maximum, float log_maximum) {
            const auto origin = Tensor::from_vector(std::vector<float>{center[0], center[1], center[2]}, {1, 3}, means.device());
            const auto distance = (means - origin).abs().max(1);
            mask.copy_from(mask.logical_or((scale_max > log_maximum).logical_or(means.isfinite().all(1).logical_and(distance > maximum))));
        }
        void replace_parent_weights(const Tensor& opacity, const Tensor& visibility, const Tensor& active,
                                    const Tensor& trainable, const Tensor& edge, Tensor& weights) {
            mrnf_strategy::launch_replace_parent_weights(
                opacity.ptr<float>(), visibility.ptr<float>(), optional<bool>(active), optional<bool>(trainable),
                optional<float>(edge), {}, weights.ptr<float>(), opacity.numel(), core::getCurrentCUDAStream());
        }
        void replace_parent_weights_guided(const Tensor& opacity, const Tensor& visibility, const Tensor& active,
                                           const Tensor& trainable, const gpu_ops::EdgeGuidance& guidance,
                                           Tensor& weights) {
            mrnf_strategy::launch_replace_parent_weights(
                opacity.ptr<float>(), visibility.ptr<float>(), optional<bool>(active), optional<bool>(trainable),
                nullptr, native(guidance), weights.ptr<float>(), opacity.numel(), core::getCurrentCUDAStream());
        }
        void apply_edge_guidance(Tensor& weights, const gpu_ops::EdgeGuidance& guidance) {
            mrnf_strategy::launch_apply_edge_guidance(weights.ptr<float>(), native(guidance), weights.numel(),
                                                      core::getCurrentCUDAStream());
        }
        void normalize_accumulate_and_zero_edge_scores(Tensor& view_scores, Tensor& score_sum, const Tensor& frozen,
                                                       const float denominator) {
            mrnf_strategy::launch_normalize_accumulate_and_zero_edge_scores(
                view_scores.ptr<float>(), score_sum.ptr<float>(), optional<bool>(frozen),
                frozen.is_valid() ? frozen.numel() : 0, denominator, view_scores.numel(), core::getCurrentCUDAStream());
        }
        float kth_largest(const Tensor& values, const Tensor& include, const size_t k) {
            const auto mask = include.is_valid() && include.dtype() != core::DataType::Bool
                                  ? include.to(core::DataType::Bool)
                                  : include;
            return mrnf_strategy::launch_kth_largest(values.ptr<float>(), mask.is_valid() ? mask.ptr<bool>() : nullptr,
                                                     values.numel(), k, lfs::core::getCurrentCUDAStream());
        }
        void rank_exchange_rows(const Tensor& primary, const Tensor& secondary, const Tensor& eligible, Tensor& rows) {
            mrnf_strategy::launch_rank_exchange_rows(
                primary.ptr<float>(), secondary.is_valid() ? secondary.ptr<float>() : nullptr, eligible.ptr<bool>(),
                primary.numel(), rows.numel(), rows.ptr<int64_t>(), lfs::core::getCurrentCUDAStream());
        }
        using gpu_ops::In;
        using gpu_ops::Out;
        void fold_view(Out error, Out info, Out views) {
            mrnf_strategy::launch_fold_step_stats_dense(error.ptr<float>(), info.ptr<float>(), optional_out<float>(views),
                                                        nullptr, 0, nullptr, nullptr, nullptr, 1.f, error.numel(),
                                                        core::getCurrentCUDAStream());
        }
        void mean_view(Out error, In info) {
            mrnf_strategy::launch_refine_error_view_mean(error.ptr<float>(), info.ptr<float>(), error.numel(), core::getCurrentCUDAStream());
        }
        void fold_need(Out error, float scale, float maximum, float power) {
            mrnf_strategy::launch_fold_need(error.ptr<float>(), scale, maximum, power, error.numel(), core::getCurrentCUDAStream());
        }
        void fold_need_buried(Out error, float scale, float maximum, float power, const gpu_ops::BurialGrowth& burial) {
            const auto args = native(burial);
            mrnf_strategy::launch_fold_need(error.ptr<float>(), scale, maximum, power, error.numel(), core::getCurrentCUDAStream(), &args);
        }
        void fold_need_gpu_stats(Out error, In free, float maximum, float power, const gpu_ops::BurialGrowth* burial) {
            const auto args = burial ? native(*burial) : mrnf_strategy::SubsurfaceBurialGrowthArgs{};
            mrnf_strategy::launch_fold_need_gpu_stats(error.ptr<float>(), optional<bool>(free), maximum, power,
                                                      error.numel(), core::getCurrentCUDAStream(), burial ? &args : nullptr);
        }
        void fold_step_stats_sparse(In visible, Out refine_weight, Out info, Out coverage_views, In frozen,
                                    Out step_peak, Out peak, Out renders, float inverse_peak_scale) {
            const bool error = refine_weight.is_valid();
            mrnf_strategy::launch_fold_step_stats_sparse(
                visible.ptr<uint32_t>(), visible.numel(), optional_out<float>(refine_weight),
                error ? info.ptr<float>() : nullptr,
                optional_out<float>(coverage_views), optional<bool>(frozen), frozen.is_valid() ? frozen.numel() : 0,
                optional_out<float>(step_peak), optional_out<float>(peak), optional_out<float>(renders),
                inverse_peak_scale, error ? refine_weight.numel() : peak.numel(), core::getCurrentCUDAStream());
        }
        void fold_step_stats_dense(Out refine_weight, Out info, Out coverage_views, In frozen,
                                   Out step_peak, Out peak, Out renders, float inverse_peak_scale) {
            const bool error = refine_weight.is_valid();
            mrnf_strategy::launch_fold_step_stats_dense(
                optional_out<float>(refine_weight), error ? info.ptr<float>() : nullptr,
                optional_out<float>(coverage_views),
                optional<bool>(frozen), frozen.is_valid() ? frozen.numel() : 0, optional_out<float>(step_peak),
                optional_out<float>(peak), optional_out<float>(renders), inverse_peak_scale,
                error ? refine_weight.numel() : peak.numel(), core::getCurrentCUDAStream());
        }
        void update_opportunities(Out error, Out mass, Out views, Out window_error, In window_mass, In window_views,
                                  float history) {
            mrnf_strategy::launch_update_opportunities(error.ptr<float>(), mass.ptr<float>(), views.ptr<float>(),
                                                       window_error.ptr<float>(), window_mass.ptr<float>(),
                                                       window_views.ptr<float>(), history, error.numel());
        }
        void peak_salience_rank(Out ranked, In peak, float coverage_power, float peak_power) {
            mrnf_strategy::launch_peak_salience_rank(ranked.ptr<float>(), peak.ptr<float>(), coverage_power, peak_power,
                                                     ranked.numel(), core::getCurrentCUDAStream());
        }
        void retire_candidates_and_key(In peak, In renders, In raw_opacity, In prune, In free, In frozen,
                                       In covered_factor, float grace, float keep_reach, float dead_peak,
                                       Out eligible, Out key, const gpu_ops::BurialEvidence* evidence) {
            const auto args = evidence ? native(*evidence) : mrnf_strategy::SubsurfaceEvidenceArgs{};
            mrnf_strategy::launch_mrnf_retire_candidates_and_key(
                peak.ptr<float>(), renders.ptr<float>(), raw_opacity.ptr<float>(), optional<bool>(prune),
                optional<bool>(free), optional<bool>(frozen), frozen.is_valid() ? frozen.numel() : 0,
                optional<float>(covered_factor), grace, keep_reach, dead_peak, peak.numel(), eligible.ptr<bool>(),
                key.ptr<float>(), core::getCurrentCUDAStream(), evidence ? &args : nullptr);
        }
        void filter_victims_by_cell_coverage(In means, In log_scales, In raw_opacity, In raw_support, In free,
                                             In pruned, In candidates, const gpu_ops::CellCoverage& coverage,
                                             Out accepted) {
            mrnf_strategy::launch_filter_victims_by_cell_coverage(
                means.ptr<float>(), log_scales.ptr<float>(), raw_opacity.ptr<float>(), raw_support.ptr<bool>(),
                optional<bool>(free), optional<bool>(pruned), means.shape()[0], candidates.ptr<int64_t>(),
                candidates.numel(), coverage.cell_size, coverage.min_count, coverage.min_area, accepted.ptr<bool>(),
                core::getCurrentCUDAStream());
        }
        void blend_peak(Out step, Out peak, Out renders, float decay) {
            mrnf_strategy::launch_blend_peak_update(step.ptr<float>(), peak.ptr<float>(), renders.ptr<float>(), decay, peak.numel(), core::getCurrentCUDAStream());
        }
        void covered_factor(In peak, In renders, In opacity, In scales, float grace, float keep, float floor, Out factor) {
            mrnf_strategy::launch_mrnf_covered_factor(peak.ptr<float>(), renders.ptr<float>(), opacity.ptr<float>(), scales.ptr<float>(), grace, keep, floor, peak.numel(), factor.ptr<float>(), core::getCurrentCUDAStream());
        }
        void retire_key(In peak, In opacity, float dead_peak, Out key) {
            mrnf_strategy::launch_mrnf_retire_key(peak.ptr<float>(), opacity.ptr<float>(), dead_peak, peak.numel(), key.ptr<float>(), core::getCurrentCUDAStream());
        }
        void lowest_rows(In score, In eligible, Out rows) {
            mrnf_strategy::launch_lowest_eligible_rows(score.ptr<float>(), eligible.ptr<bool>(), score.numel(), rows.numel(), rows.ptr<int64_t>(), core::getCurrentCUDAStream());
        }
        const gpu_ops::MrnfGrowthOps growth_ops{
            .fold_view = fold_view,
            .mean_view = mean_view,
            .fold_need = fold_need,
            .blend_peak = blend_peak,
            .covered_factor = covered_factor,
            .retire_key = retire_key,
            .lowest_rows = lowest_rows,
            .fold_step_stats_sparse = fold_step_stats_sparse,
            .fold_step_stats_dense = fold_step_stats_dense,
            .fold_need_buried = fold_need_buried,
            .fold_need_gpu_stats = fold_need_gpu_stats,
            .update_opportunities = update_opportunities,
            .peak_salience_rank = peak_salience_rank,
            .retire_candidates_and_key = retire_candidates_and_key,
            .filter_victims_by_cell_coverage = filter_victims_by_cell_coverage,
        };
        const lfs::gpu_ops::MrnfOps kCudaMrnfOps{
            .noise = noise,
            .decay = decay,
            .percentile_bounds = percentile_bounds,
            .gumbel = gumbel,
            .fold_error = fold_error,
            .compact_bool_indices = compact_bool_indices,
            .prune_bounds = prune_bounds,
            .replace_parent_weights = replace_parent_weights,
            .kth_largest = kth_largest,
            .rank_exchange_rows = rank_exchange_rows,
            .growth = &growth_ops,
            .shaped_decay = true,
            .included_percentile_bounds = included_percentile_bounds,
            .replace_parent_weights_guided = replace_parent_weights_guided,
            .apply_edge_guidance = apply_edge_guidance,
            .normalize_accumulate_and_zero_edge_scores = normalize_accumulate_and_zero_edge_scores,
        };

    } // namespace

    const lfs::gpu_ops::MrnfOps& cuda_mrnf_ops() {
        return kCudaMrnfOps;
    }

} // namespace lfs::training
