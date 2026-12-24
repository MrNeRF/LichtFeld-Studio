/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "improved_gs_plus.hpp"
#include "components/temporal_motion_state.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"

#include "core/cuda/sh_layout.cuh"
#include "core/igs_failure_diagnostics.hpp"
#include "core/logger.hpp"
#include "core/tensor/internal/tensor_serialization.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "lfs/training/sh_value_storage.hpp"
#include "noise_infill.hpp"
#include "strategy_utils.hpp"

#include "core/tensor/internal/memory_pool.hpp"
#include "kernels/densification_kernels.hpp"
#include "kernels/mcmc_kernels.hpp"
#include "kernels/mrnf_kernels.hpp"
#include "optimizer/adam_optimizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

namespace lfs::training {

    namespace {
        constexpr uint32_t IGS_PLUS_MAGIC = 0x4C464947; // "LFIG"
        constexpr uint32_t IGS_PLUS_VERSION = 1;
        constexpr int64_t ERROR_CANDIDATE_FACTOR = 4;
        constexpr float EDGE_SCORE_WEIGHT = 0.25f;

        // Idle tensor-pool bytes a refine may leave cached. With ample free VRAM the next steps
        // reuse the blocks; a tight device gets them back at once.
        [[nodiscard]] size_t refine_trim_threshold_bytes() {
            constexpr size_t AMPLE_FREE_BYTES = size_t{4} << 30;
            size_t free_bytes = 0;
            size_t total_bytes = 0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                free_bytes = 0;
            }
            return free_bytes >= AMPLE_FREE_BYTES ? size_t{512} << 20 : size_t{32} << 20;
        }

        void normalize_by_positive_median_inplace(lfs::core::Tensor& tensor) {
            if (tensor.device() == lfs::core::Device::CUDA &&
                tensor.dtype() == lfs::core::DataType::Float32 &&
                tensor.is_valid() && tensor.numel() > 0) {
                kernels::launch_normalize_by_positive_median(
                    tensor.ptr<float>(), tensor.numel());
                return;
            }
            tensor.masked_fill_(tensor.isnan(), 0.0f);
            auto valid = tensor.masked_select(tensor > 0.0f);
            if (valid.numel() == 0) {
                tensor.zero_();
                return;
            }
            auto [sorted, _] = valid.sort();
            float median = sorted[valid.numel() / 2].item_as<float>();
            tensor.div_(std::max(median, 1e-9f));
        }

        [[nodiscard]] size_t deleted_mask_capacity(const lfs::core::SplatData& splat_data, const lfs::core::Tensor& free_mask) {
            return free_mask.is_valid() ? static_cast<size_t>(free_mask.numel())
                                        : static_cast<size_t>(splat_data.size());
        }

        void ensure_deleted_mask_size(lfs::core::SplatData& splat_data, const lfs::core::Tensor& free_mask) {
            const size_t current_size = static_cast<size_t>(splat_data.size());
            const size_t desired_capacity = deleted_mask_capacity(splat_data, free_mask);
            auto& deleted = splat_data.deleted();
            if (!deleted.is_valid() || deleted.ndim() != 1 || deleted.numel() != current_size) {
                deleted = lfs::core::Tensor::zeros_bool({current_size}, splat_data.means().device());
            }
            deleted.reserve(desired_capacity);
        }

        void sync_deleted_mask_from_free_mask(lfs::core::SplatData& splat_data, const lfs::core::Tensor& free_mask) {
            const size_t current_size = static_cast<size_t>(splat_data.size());
            const size_t desired_capacity = deleted_mask_capacity(splat_data, free_mask);

            if (!free_mask.is_valid()) {
                splat_data.deleted() = lfs::core::Tensor::zeros_bool({current_size}, splat_data.means().device());
                splat_data.deleted().reserve(desired_capacity);
                return;
            }

            splat_data.deleted() = free_mask.slice(0, 0, current_size).clone();
            splat_data.deleted().reserve(desired_capacity);
        }

        void set_deleted_mask_rows(
            lfs::core::SplatData& splat_data,
            const lfs::core::Tensor& free_mask,
            const lfs::core::Tensor& indices,
            bool deleted) {
            if (indices.numel() == 0) {
                return;
            }

            ensure_deleted_mask_size(splat_data, free_mask);
            auto values = deleted
                              ? lfs::core::Tensor::ones_bool({static_cast<size_t>(indices.numel())}, indices.device())
                              : lfs::core::Tensor::zeros_bool({static_cast<size_t>(indices.numel())}, indices.device());
            splat_data.deleted().index_put_(indices, values);
            splat_data.notify_deleted_mask_changed();
        }

        void append_live_deleted_rows(lfs::core::SplatData& splat_data, const lfs::core::Tensor& free_mask) {
            // safe before or after param growth — pad to size with live rows.
            const size_t target_size = static_cast<size_t>(splat_data.size());
            auto& deleted = splat_data.deleted();
            const size_t desired_capacity = std::max(
                deleted_mask_capacity(splat_data, free_mask),
                target_size);

            if (!deleted.is_valid()) {
                if (target_size == 0) {
                    return;
                }
                deleted = lfs::core::Tensor::zeros_bool({target_size}, splat_data.means().device());
                deleted.reserve(desired_capacity);
                splat_data.notify_deleted_mask_changed();
                return;
            }

            const size_t cur = static_cast<size_t>(deleted.numel());
            if (cur == target_size) {
                deleted.reserve(desired_capacity);
                return;
            }
            if (cur < target_size) {
                deleted.reserve(desired_capacity);
                deleted.append_zeros(target_size - cur);
                splat_data.notify_deleted_mask_changed();
                return;
            }
            splat_data.reconcile_deleted_mask();
        }

        struct SampledScaleSummary {
            float p95 = 0.0f;
            float max = 0.0f;
            float exp_max = 0.0f;
        };

        [[nodiscard]] SampledScaleSummary summarize_sampled_scales(
            const lfs::core::Tensor& scaling_raw,
            const lfs::core::Tensor& sampled_idxs) {
            if (sampled_idxs.numel() == 0) {
                return {};
            }

            const int sampled_scale_count = static_cast<int>(sampled_idxs.numel() * 3);
            auto sampled_scales = scaling_raw.index_select(0, sampled_idxs).reshape({sampled_scale_count});
            if (sampled_scales.numel() == 0) {
                return {};
            }

            // Same ranks as an ascending sort, without sorting.
            const size_t count = sampled_scales.numel();
            const auto quantile = [&](const float q) {
                const size_t rank = std::min(static_cast<size_t>(static_cast<float>(count) * q), count - 1);
                return lfs::training::mrnf_strategy::launch_kth_largest(
                    sampled_scales.ptr<float>(), nullptr, count, count - rank);
            };
            const float p95 = quantile(0.95f);
            const float max_raw = quantile(1.0f);
            return {
                .p95 = p95,
                .max = max_raw,
                .exp_max = std::exp(max_raw),
            };
        }

    } // namespace

    ImprovedGSPlus::ImprovedGSPlus(lfs::core::SplatData& splat_data)
        : _splat_data(&splat_data) {}

    std::vector<int64_t> ImprovedGSPlus::get_count_array() {

        const int64_t budget = _params->max_cap;
        this->_initial_points = _splat_data->size();

        // Sparsity clamps stop_refine to short runs, which can end the window before it starts.
        const size_t refine_window = _params->stop_refine > _params->start_refine
                                         ? _params->stop_refine - _params->start_refine
                                         : 0;
        this->_total_steps = static_cast<int>(refine_window / _params->refine_every) + 2;

        std::vector<int64_t> values;
        values.reserve(_total_steps);

        // Equation (2) Taming paper
        const float slope_lower_bound = (budget - _initial_points) / _total_steps;

        const float k = 2 * slope_lower_bound;
        const float a = (budget - _initial_points - k * _total_steps) / (_total_steps * _total_steps);
        const float b = k;
        const float c = static_cast<float>(_initial_points);

        // Set the total number of primitives up to add in each step
        for (int i = 1; i <= _total_steps; i++) {
            values.push_back(static_cast<int64_t>(1 * a * pow(i, 2) + (b * i) + c));
        }

        return values;
    }

    ImprovedGSPlus::~ImprovedGSPlus() = default;

    void ImprovedGSPlus::restore_temporal_motion(std::unique_ptr<TemporalMotionState> motion) {
        _temporal_motion = std::move(motion);
    }

    void ImprovedGSPlus::initialize_temporal_motion(std::span<const TemporalMotion> motion) {
        if (motion.empty() || motion.size() != _splat_data->size())
            throw std::invalid_argument("Temporal motion must have one row per Gaussian");
        _temporal_motion = std::make_unique<TemporalMotionState>(motion);
    }

    void ImprovedGSPlus::set_optimization_params(const lfs::core::param::OptimizationParameters& params) {
        _params = std::make_unique<const lfs::core::param::OptimizationParameters>(with_noise_outside_cap(params, _splat_data));
    }

    void ImprovedGSPlus::restart_mean_lr() {
        if (!_optimizer || !_params || !_splat_data)
            return;
        _optimizer->set_param_lr(ParamType::Means, _params->means_lr * _splat_data->get_scene_scale());
        // The scheduler then takes the means to their final rate over the steps left; step() keeps the scaling's decay.
        _scheduler = std::make_unique<ExponentialLR>(*_optimizer, restart_decay_gamma(*_params, *_optimizer, 0.1),
                                                     std::vector<ParamType>{ParamType::Means});
    }

    void ImprovedGSPlus::initialize(const lfs::core::param::OptimizationParameters& optimParams) {
        _params = std::make_unique<const lfs::core::param::OptimizationParameters>(with_noise_outside_cap(optimParams, _splat_data));

        // Initialize Gaussians
        initialize_gaussians(*(_splat_data), _params->max_cap);

        // Create optimizer and scheduler
        _optimizer = create_optimizer(*_splat_data, *_params);
        _optimizer->allocate_gradients(_params->max_cap > 0 ? static_cast<size_t>(_params->max_cap) : 0);

        const double gamma = std::pow(0.1, 1.0 / optimParams.iterations);
        _scheduler = std::make_unique<ExponentialLR>(*_optimizer, gamma, std::vector<ParamType>{ParamType::Means, ParamType::Scaling});

        // Per-view densification error: [N], the error row alone (IGS+ never reads the weight).
        _splat_data->_densification_info = lfs::core::Tensor::zeros(
            {static_cast<size_t>(_splat_data->size())},
            _splat_data->means().device());

        // Initialize free mask: all slots are active (not free)
        const size_t capacity = _params->max_cap > 0 ? static_cast<size_t>(_params->max_cap)
                                                     : static_cast<size_t>(_splat_data->size());
        _free_mask = lfs::core::Tensor::zeros_bool({capacity}, _splat_data->means().device());
        sync_deleted_mask_from_free_mask(*_splat_data, _free_mask);

        // Initialize I-GS+ specifics
        this->_current_step = 0;

        this->_budget_schedule = get_count_array();
        ensure_error_score_shape();
    }

    void ImprovedGSPlus::ensure_error_score_shape() {
        const size_t n = static_cast<size_t>(_splat_data->size());
        const size_t reserve =
            (_params && _params->max_cap > 0) ? static_cast<size_t>(_params->max_cap) : 0;
        ensure_score_buffer_inplace(
            _error_score_max, n, _splat_data->means().device(), reserve);
    }

    lfs::core::Tensor ImprovedGSPlus::damp_densification_scores(
        const lfs::core::Tensor& scores) const {
        return apply_crop_damping_to_scores(*_optimizer, scores);
    }

    void ImprovedGSPlus::densify_with_score(lfs::core::Tensor& edge_scores, lfs::core::Tensor& error_scores, const int64_t budget) {
        const int64_t current_size = static_cast<int64_t>(_splat_data->size());
        const int64_t curr_points = static_cast<int64_t>(active_count());
        const int64_t free_slots = static_cast<int64_t>(free_count());
        // Free slots are refilled in place; only rows appended past N need VRAM.
        const int64_t wanted = std::max<int64_t>(0, budget - curr_points);
        const int64_t appended = std::max<int64_t>(0, wanted - free_slots);
        const int64_t budget_for_alloc =
            wanted - appended +
            static_cast<int64_t>(clamp_growth_to_vram(static_cast<size_t>(appended), *_splat_data, _optimizer.get(), _temporal_motion ? sizeof(TemporalMotion) : 0,
                                                      _temporal_motion ? TemporalMotionState::bytes_per_gaussian : 0));
        if (budget_for_alloc <= 0) {
            return;
        }

        // Both score buffers are refilled after every refine, so they are
        // normalized and combined in place, and the masks are gone before
        // LAS_densify allocates the child rows: growth charges every Gaussian
        // the refine's peak.
        lfs::core::Tensor sampling_scores;
        int64_t candidate_budget = 0;
        int64_t selectable = 0;
        {
            // Active, trainable rows as a mask: an index list would cost 8 bytes
            // per Gaussian.
            const auto device = _splat_data->means().device();
            const auto n = static_cast<size_t>(current_size);
            auto active_mask = _free_mask.is_valid() ? _free_mask.slice(0, 0, n).logical_not()
                                                     : lfs::core::Tensor::ones_bool({n}, device);
            if (auto frozen_mask = make_frozen_mask(*_splat_data, n, device); frozen_mask.is_valid()) {
                active_mask = active_mask.logical_and(frozen_mask.logical_not());
            }
            const int64_t total_active = static_cast<int64_t>(active_mask.count_nonzero());
            if (total_active == 0) {
                return;
            }

            candidate_budget = std::min<int64_t>(
                total_active,
                std::max<int64_t>(budget_for_alloc, budget_for_alloc * ERROR_CANDIDATE_FACTOR));

            normalize_by_positive_median_inplace(error_scores);
            normalize_by_positive_median_inplace(edge_scores);

            lfs::core::Tensor candidate_mask = active_mask;
            if (candidate_budget < total_active) {
                const auto candidate_error = damp_densification_scores(error_scores);
                const float threshold = lfs::training::mrnf_strategy::launch_kth_largest(
                    candidate_error.ptr<float>(), active_mask.ptr<bool>(), n, static_cast<size_t>(candidate_budget));
                candidate_mask = active_mask.logical_and(candidate_error >= threshold);
            }

            // error * (1 + w * edge) over the candidates.
            error_scores.mul_((edge_scores * EDGE_SCORE_WEIGHT).add_(1.0f));
            error_scores.masked_fill_(candidate_mask.logical_not(), 0.0f);
            sampling_scores = error_scores;

            selectable = static_cast<int64_t>(
                damp_densification_scores(sampling_scores).count_nonzero());
            if (selectable < budget_for_alloc) {
                edge_scores.masked_fill_(~active_mask, 0.0f);
                selectable = static_cast<int64_t>(
                    damp_densification_scores(edge_scores).count_nonzero());
                if (selectable > 0) {
                    sampling_scores = edge_scores;
                } else {
                    sampling_scores = active_mask.to(lfs::core::DataType::Float32);
                    selectable = static_cast<int64_t>(
                        damp_densification_scores(sampling_scores).count_nonzero());
                }
            }
        }

        if (selectable <= 0) {
            return;
        }

        _pending_failure_snapshot.valid = true;
        _pending_failure_snapshot.size_before = current_size;
        _pending_failure_snapshot.active_before = curr_points;
        _pending_failure_snapshot.free_before = free_slots;
        _pending_failure_snapshot.budget = budget;
        _pending_failure_snapshot.budget_for_alloc = budget_for_alloc;
        _pending_failure_snapshot.candidate_budget = candidate_budget;
        _pending_failure_snapshot.selectable = selectable;
        _pending_failure_snapshot.selected = std::min<int64_t>(budget_for_alloc, selectable);
        _pending_failure_snapshot.num_filled = 0;
        _pending_failure_snapshot.num_appended = 0;
        _pending_failure_snapshot.sampled_scale_p95 = 0.0f;
        _pending_failure_snapshot.sampled_scale_max = 0.0f;
        _pending_failure_snapshot.sampled_scale_exp_max = 0.0f;

        sampling_scores.clamp_min_(1e-12f);
        LAS_densify(
            damp_densification_scores(sampling_scores),
            std::min<int64_t>(budget_for_alloc, selectable), static_cast<size_t>(free_slots));
    }

    void ImprovedGSPlus::LAS_densify(const lfs::core::Tensor& scores, const int64_t requested_budget, const size_t free_slots) {
        if (_optimizer) {
            _optimizer->flush_lazy_adam(lfs::core::getCurrentCUDAStream());
        }
        const bool shN_expanded =
            !_splat_data->shN_value_quantized() &&
            lfs::training::sh_value::ensure_shN_fp32_for_mutation(*_splat_data);
        lfs::training::sh_value::ShNCommitGuard shn_guard(
            *_splat_data, shN_expanded, "ImprovedGSPlus::LAS_densify");

        // Sample without replacement through the same Gumbel-top-k path as MCMC, split between
        // the crop box ROI and the rest by the growth share when a crop box is active.
        const size_t n_scores = scores.numel();
        const auto seed = static_cast<uint64_t>(
            std::chrono::high_resolution_clock::now().time_since_epoch().count());
        const auto sample = [&](const lfs::core::Tensor& weights, const int64_t count, const uint64_t salt) {
            auto picks = lfs::core::Tensor::empty(
                {static_cast<size_t>(count)}, scores.device(), lfs::core::DataType::Int64);
            lfs::training::mrnf_strategy::launch_gumbel_topk(
                weights.ptr<float>(), n_scores, static_cast<size_t>(count), seed ^ salt,
                picks.ptr<int64_t>());
            return picks;
        };
        lfs::core::Tensor sampled_idxs;
        if (const auto split = split_growth_by_roi(*_optimizer, scores, requested_budget)) {
            std::vector<lfs::core::Tensor> parts;
            if (split->roi_count > 0)
                parts.push_back(sample(split->roi_weights, split->roi_count, 0));
            if (split->rest_count > 0)
                parts.push_back(sample(split->rest_weights, split->rest_count, 0x9e3779b97f4a7c15ull));
            if (parts.empty())
                return;
            sampled_idxs = parts.size() == 1 ? parts[0] : lfs::core::Tensor::cat(parts, 0);
        } else {
            sampled_idxs = sample(scores, requested_budget, 0);
        }
        const int64_t budget_for_alloc = static_cast<int64_t>(sampled_idxs.numel());
        if (_pending_failure_snapshot.valid &&
            lfs::core::Logger::get().is_enabled(lfs::core::LogLevel::Debug)) {
            const auto sampled_scale_summary =
                summarize_sampled_scales(_splat_data->scaling_raw(), sampled_idxs);
            _pending_failure_snapshot.sampled_scale_p95 = sampled_scale_summary.p95;
            _pending_failure_snapshot.sampled_scale_max = sampled_scale_summary.max;
            _pending_failure_snapshot.sampled_scale_exp_max = sampled_scale_summary.exp_max;
        }

        const size_t layout_rest = _splat_data->max_sh_coeffs_rest();
        const auto layout_rest_u32 = static_cast<uint32_t>(layout_rest);
        const bool use_shN = layout_rest > 0 &&
                             _splat_data->shN().is_valid() &&
                             _splat_data->shN().numel() > 0;

        const lfs::core::Device device = _splat_data->means().device();
        const size_t K = static_cast<size_t>(budget_for_alloc);
        if (_temporal_motion) {
            const auto reusable = std::min(K, free_slots);
            _temporal_motion->reserve_for_append(K - reusable);
        }

        // Batched reset across all six joint Adam groups + single grad zero pass.
        {
            auto* probe = _optimizer->get_state_mutable(ParamType::Means);
            const bool joint_codec = probe && probe->is_joint();
            if (joint_codec) {
                _optimizer->reset_rows_all_groups(sampled_idxs);
            } else {
                float* adam_ptrs[12] = {};
                const int n_adam = collect_adam_scale_ptrs(*_optimizer, adam_ptrs);
                if (n_adam > 0) {
                    kernels::launch_zero_adam_scales_at_indices(
                        sampled_idxs.ptr<int64_t>(), K, adam_ptrs, n_adam,
                        static_cast<size_t>(_splat_data->size()));
                }
            }
            zero_adam_grads_at_indices(*_optimizer, sampled_idxs, layout_rest_u32);
        }

        // Hoist trainable free-slot compaction once outside the chunk loop.
        lfs::core::Tensor precomputed_free_indices;
        size_t free_cursor = 0;
        if (_free_mask.is_valid()) {
            const size_t current_size = static_cast<size_t>(_splat_data->size());
            if (current_size > 0) {
                auto active_region = _free_mask.slice(0, 0, current_size);
                precomputed_free_indices = active_region.nonzero().squeeze(-1);
                if (auto frozen_mask = make_frozen_mask(*_splat_data, current_size, precomputed_free_indices.device());
                    frozen_mask.is_valid() && precomputed_free_indices.numel() > 0) {
                    auto trainable = frozen_mask.index_select(0, precomputed_free_indices).logical_not();
                    precomputed_free_indices = precomputed_free_indices.masked_select(trainable);
                }
            }
        }

        // Children are staged in canonical fp32 (the SH rest dominates), in
        // chunks so the staging rows and the SH re-encode batch stay bounded
        // instead of scaling with every new child; they live only for this
        // refine. Parents (active rows) and child destinations (free slots or
        // appended rows) are disjoint, so each chunk splits its own parents
        // and places its own children. A q16 SH block touched by several
        // chunks is re-encoded once per chunk, so its values may differ from
        // a single pass by one quantization step.
        constexpr size_t CHILD_CHUNK_BYTES = 32ull << 20;
        const size_t child_row_bytes = (3 + 4 + 3 + 3 + 1 + (use_shN ? layout_rest * 3 : 0)) * sizeof(float);
        // Each temporal child also stages its inherited motion and one zero row for Adam.
        const size_t motion_row_bytes = _temporal_motion ? 2 * sizeof(TemporalMotion) : 0;
        const size_t max_chunk_rows = std::max<size_t>(1, CHILD_CHUNK_BYTES / (child_row_bytes + motion_row_bytes));
        // With several temporal chunks, balance their sizes so the largest scratch allocation
        // is only as large as necessary for the same number of splits.
        size_t chunk_rows = max_chunk_rows;
        if (_temporal_motion && K > max_chunk_rows) {
            const size_t chunks = (K + max_chunk_rows - 1) / max_chunk_rows;
            chunk_rows = (K + chunks - 1) / chunks;
        }
        DensifyChildWorkspace densify_ws;
        densify_ws.ensure(std::min(K, chunk_rows), layout_rest, use_shN, /*sh0_flat_layout=*/true, device);
        int64_t num_filled = 0;
        int64_t num_appended = 0;
        for (size_t first = 0; first < K; first += chunk_rows) {
            const size_t count = std::min(chunk_rows, K - first);
            const auto chunk_count = static_cast<int64_t>(count);
            const auto chunk_idxs = sampled_idxs.slice(0, first, first + count);
            auto second_positions = densify_ws.means_view(count);
            auto second_rotations = densify_ws.rotations_view(count);
            auto second_scales = densify_ws.scales_view(count);
            auto second_sh0 = densify_ws.sh0_view(count);
            lfs::core::Tensor second_shN = use_shN ? densify_ws.shN_view(count) : lfs::core::Tensor();
            auto second_opacities = densify_ws.opacities_view(count);

            lfs::core::Tensor inherited_motion;
            lfs::core::Tensor reset_motion;
            if (_temporal_motion) {
                inherited_motion = _temporal_motion->gather_motion(chunk_idxs);
                reset_motion = TemporalMotionState::zero_rows(count);
                _temporal_motion->reset_rows(chunk_idxs, reset_motion);
            }

            // SH is unchanged by LAS. Keep resident shN swizzled, run the split kernel without
            // SH, then gather selected child SH rows below.
            kernels::launch_long_axis_split_gaussians_inplace(
                _splat_data->means().ptr<float>(),
                _splat_data->rotation_raw().ptr<float>(),
                _splat_data->scaling_raw().ptr<float>(),
                _splat_data->sh0().ptr<float>(),
                nullptr,
                _splat_data->opacity_raw().ptr<float>(),
                second_positions.ptr<float>(),
                second_rotations.ptr<float>(),
                second_scales.ptr<float>(),
                second_sh0.ptr<float>(),
                nullptr,
                second_opacities.ptr<float>(),
                chunk_idxs.ptr<int64_t>(),
                static_cast<int>(count),
                0,
                nullptr);

            if (use_shN) {
                lfs::training::sh_value::gather_shN_to_canonical(
                    *_splat_data, chunk_idxs, second_shN);
            }

            // Fill free slots first, then append. One q16 batch so fill dests and the
            // append tail share a single decode/overlay/encode per touched 256-splat block.
            lfs::training::sh_value::ShNMutationBatch shn_batch(*_splat_data);
            lfs::core::Tensor filled_indices;
            int64_t remaining = chunk_count;
            if (precomputed_free_indices.is_valid() && free_cursor < precomputed_free_indices.numel()) {
                auto [f_idx, rem] = fill_free_slots_with_data(
                    second_positions, second_rotations, second_scales,
                    second_sh0, second_shN, second_opacities, chunk_count, &shn_batch,
                    &precomputed_free_indices, &free_cursor);
                filled_indices = std::move(f_idx);
                remaining = rem;
            }
            const int64_t chunk_filled = chunk_count - remaining;
            if (_temporal_motion && chunk_filled > 0) {
                _temporal_motion->replace_rows(filled_indices, inherited_motion.slice(0, 0, chunk_filled),
                                               reset_motion.slice(0, 0, chunk_filled));
            }
            num_filled += chunk_filled;
            num_appended += remaining;
            if (_pending_failure_snapshot.valid) {
                _pending_failure_snapshot.num_filled = num_filled;
                _pending_failure_snapshot.num_appended = num_appended;
            }

            if (remaining > 0) {
                const size_t old_size = static_cast<size_t>(_splat_data->size());
                const size_t n_remaining = static_cast<size_t>(remaining);
                const size_t new_size = old_size + n_remaining;

                // preflight before multi-param append so a
                // capacity-ensure failure cannot leave partial row growth.
                if (!_optimizer->preflight_grow_capacity(n_remaining)) {
                    LOG_ERROR(
                        "ImprovedGS+ densify stopped: capacity-ensure failed for {} -> {} rows "
                        "(this chunk's appends skipped)",
                        old_size, new_size);
                    return;
                }
                if (_temporal_motion)
                    _temporal_motion->reserve_for_append(n_remaining);

                // Get the remaining data and copy directly into contiguous tail slices.
                const auto append_positions = second_positions.slice(0, chunk_filled, chunk_count);
                const auto append_rotations = second_rotations.slice(0, chunk_filled, chunk_count);
                const auto append_scales = second_scales.slice(0, chunk_filled, chunk_count);
                const auto append_sh0_flat = second_sh0.slice(0, chunk_filled, chunk_count);
                const auto append_opacities = second_opacities.slice(0, chunk_filled, chunk_count);

                _splat_data->means().append_zeros(n_remaining);
                _splat_data->means().slice(0, old_size, new_size).copy_from(append_positions);

                _splat_data->rotation_raw().append_zeros(n_remaining);
                _splat_data->rotation_raw().slice(0, old_size, new_size).copy_from(append_rotations);

                _splat_data->scaling_raw().append_zeros(n_remaining);
                _splat_data->scaling_raw().slice(0, old_size, new_size).copy_from(append_scales);

                const auto append_sh0_reshaped = append_sh0_flat.reshape(
                    lfs::core::TensorShape({n_remaining, 1, 3}));
                _splat_data->sh0().append_zeros(n_remaining);
                _splat_data->sh0().slice(0, old_size, new_size).copy_from(append_sh0_reshaped);

                _splat_data->opacity_raw().append_zeros(n_remaining);
                auto append_opac = (_splat_data->opacity_raw().ndim() == 2 && append_opacities.ndim() == 1)
                                       ? append_opacities.unsqueeze(-1)
                                       : append_opacities;
                _splat_data->opacity_raw().slice(0, old_size, new_size).copy_from(append_opac);
                append_live_deleted_rows(*_splat_data, _free_mask);

                if (use_shN) {
                    auto append_shN = second_shN.slice(0, chunk_filled, chunk_count);
                    shn_batch.append(append_shN, old_size);
                }

                // Update optimizer states
                _optimizer->extend_state_for_new_params(ParamType::Means, n_remaining);
                _optimizer->extend_state_for_new_params(ParamType::Rotation, n_remaining);
                _optimizer->extend_state_for_new_params(ParamType::Scaling, n_remaining);
                _optimizer->extend_state_for_new_params(ParamType::Sh0, n_remaining);
                _optimizer->extend_state_for_new_params(ParamType::ShN, n_remaining);
                _optimizer->extend_state_for_new_params(ParamType::Opacity, n_remaining);
                if (_temporal_motion)
                    _temporal_motion->append_copies(inherited_motion.slice(0, chunk_filled, chunk_count));
            }
            shn_batch.flush();
        }
    }

    void ImprovedGSPlus::reset_opacity() {
        const float reset_value = 0.1;
        const float logit_reset_value = std::log(reset_value / (1.0f - reset_value));

        auto& raw_opacity = _splat_data->opacity_raw();
        if (auto frozen_mask = make_frozen_mask(*_splat_data, _splat_data->size(), raw_opacity.device());
            frozen_mask.is_valid()) {
            if (raw_opacity.ndim() == 2) {
                frozen_mask = frozen_mask.unsqueeze(-1);
            }
            auto reset_mask = (raw_opacity > logit_reset_value).logical_and(frozen_mask.logical_not());
            raw_opacity.masked_fill_(reset_mask, logit_reset_value);
        } else {
            raw_opacity.clamp_max_(logit_reset_value);
        }

        auto* state = _optimizer->get_state_mutable(ParamType::Opacity);
        if (state) {
            state->exp_avg.zero_();
        }
    }

    lfs::core::Tensor ImprovedGSPlus::edge_score_scratch(const int iter) {
        if (!_params || iter >= static_cast<int>(_params->stop_refine) ||
            !_splat_data || _splat_data->size() == 0) {
            return {};
        }

        const size_t n = static_cast<size_t>(_splat_data->size());
        if (!_edge_score_sum.is_valid() || _edge_score_sum.ndim() != 1 ||
            _edge_score_sum.numel() != n) {
            _edge_score_sum = lfs::core::Tensor::zeros({n}, _splat_data->means().device());
            _edge_sample_count = 0;
        }
        if (!_edge_view_scores.is_valid() || _edge_view_scores.ndim() != 1 ||
            _edge_view_scores.numel() != n) {
            _edge_view_scores = lfs::core::Tensor::zeros({n}, _splat_data->means().device());
        } else if (!_edge_view_scores_clean) {
            _edge_view_scores.zero_();
        }
        _edge_view_scores_clean = false;
        return _edge_view_scores;
    }

    void ImprovedGSPlus::on_edge_score_accumulated(const int iter) {
        if (!_params || iter >= static_cast<int>(_params->stop_refine) ||
            !_edge_view_scores.is_valid() || !_edge_score_sum.is_valid() ||
            _edge_view_scores.numel() != _edge_score_sum.numel()) {
            return;
        }

        if (_edge_view_scores.device() == lfs::core::Device::CUDA &&
            _edge_score_sum.device() == lfs::core::Device::CUDA &&
            _edge_view_scores.dtype() == lfs::core::DataType::Float32 &&
            _edge_score_sum.dtype() == lfs::core::DataType::Float32 &&
            _edge_view_scores.numel() > 0) {
            const cudaStream_t s = lfs::core::getCurrentCUDAStream();
            const size_t n = static_cast<size_t>(_edge_view_scores.numel());
            _edge_view_scores.sync_to_stream(s);
            _edge_score_sum.sync_to_stream(s);
            const float median = kernels::launch_select_positive_median(
                _edge_view_scores.ptr<float>(), n, s);
            const float denom =
                (median > 0.0f && std::isfinite(median)) ? std::max(median, 1e-9f) : 0.0f;
            const auto frozen_mask = make_frozen_mask(*_splat_data, n, _edge_view_scores.device());
            if (frozen_mask.is_valid()) {
                frozen_mask.sync_to_stream(s);
            }
            mrnf_strategy::launch_normalize_accumulate_and_zero_edge_scores(
                _edge_view_scores.ptr<float>(),
                _edge_score_sum.ptr<float>(),
                frozen_mask.is_valid() ? frozen_mask.ptr<bool>() : nullptr,
                frozen_mask.is_valid() ? frozen_mask.numel() : 0,
                denom,
                n,
                s);
            _edge_view_scores.set_stream(s);
            _edge_score_sum.set_stream(s);
            _edge_view_scores_clean = true;
        } else {
            normalize_by_positive_median_inplace(_edge_view_scores);
            zero_frozen_scores_inplace(*_splat_data, _edge_view_scores);
            _edge_score_sum.add_(_edge_view_scores);
            _edge_view_scores_clean = false;
        }
        ++_edge_sample_count;
    }

    void ImprovedGSPlus::on_edge_score_accumulated_sparse(
        const int iter,
        const uint32_t* visible_indices,
        const size_t n_visible,
        void* stream) {
        if (!_params || iter >= static_cast<int>(_params->stop_refine) ||
            !_edge_view_scores.is_valid() || !_edge_score_sum.is_valid() ||
            _edge_view_scores.numel() != _edge_score_sum.numel()) {
            return;
        }
        if (visible_indices == nullptr) {
            on_edge_score_accumulated(iter);
            return;
        }
        if (n_visible > 0) {
            const cudaStream_t s =
                stream != nullptr ? static_cast<cudaStream_t>(stream) : lfs::core::getCurrentCUDAStream();
            const size_t n = static_cast<size_t>(_splat_data->size());
            const auto frozen_mask = make_frozen_mask(*_splat_data, n, _splat_data->means().device());
            _edge_view_scores.sync_to_stream(s);
            _edge_score_sum.sync_to_stream(s);
            if (frozen_mask.is_valid()) {
                frozen_mask.sync_to_stream(s);
            }
            kernels::launch_normalize_and_accumulate_edge_scores_sparse(
                _edge_view_scores.ptr<float>(),
                _edge_score_sum.ptr<float>(),
                frozen_mask.is_valid() ? frozen_mask.ptr<bool>() : nullptr,
                frozen_mask.is_valid() ? frozen_mask.numel() : 0,
                visible_indices,
                n_visible,
                s);
            _edge_view_scores.set_stream(s);
            _edge_score_sum.set_stream(s);
        }
        _edge_view_scores_clean = true;
        ++_edge_sample_count;
    }

    bool ImprovedGSPlus::fold_step_stats_sparse(
        const int backward_iter,
        const uint32_t* visible_indices,
        const size_t n_visible,
        void* stream) {
        const int fold_iter = backward_iter + 1;
        if (!_params || !_splat_data || visible_indices == nullptr ||
            fold_iter > static_cast<int>(_params->stop_refine)) {
            return false;
        }
        const size_t n = static_cast<size_t>(_splat_data->size());
        if (n == 0 || !_error_score_max.is_valid() || _error_score_max.numel() != n) {
            return false;
        }
        auto& accum = _splat_data->_densification_info;
        const auto rows = _splat_data->densification_rows(n);
        if (rows.error == nullptr || !accum.is_valid() || accum.shape()[accum.ndim() - 1] != n) {
            return false;
        }
        if (n_visible > 0) {
            const cudaStream_t s =
                stream != nullptr ? static_cast<cudaStream_t>(stream) : lfs::core::getCurrentCUDAStream();
            const auto frozen_mask = make_frozen_mask(*_splat_data, n, _splat_data->means().device());
            _error_score_max.sync_to_stream(s);
            accum.sync_to_stream(s);
            if (frozen_mask.is_valid()) {
                frozen_mask.sync_to_stream(s);
            }
            lfs::training::mcmc::launch_max_error_and_zero_densification_sparse(
                visible_indices,
                n_visible,
                _error_score_max.ptr<float>(),
                rows.error,
                rows.weight,
                frozen_mask.is_valid() ? frozen_mask.ptr<bool>() : nullptr,
                frozen_mask.is_valid() ? frozen_mask.numel() : 0,
                n,
                s);
            _error_score_max.set_stream(s);
            accum.set_stream(s);
        }
        _step_stats_folded_sparse = true;
        return true;
    }

    void ImprovedGSPlus::pre_step(int iter, RenderOutput& render_output) {
        (void)render_output;
        _precomputed_scores = lfs::core::Tensor();
        _precompute_valid = false;

        if (!_params || iter > static_cast<int>(_params->stop_refine)) {
            _edge_score_sum = lfs::core::Tensor();
            _edge_view_scores = lfs::core::Tensor();
            _edge_sample_count = 0;
            _edge_view_scores_clean = false;
            return;
        }
        if (!is_refining(iter))
            return;
        if (_edge_sample_count <= 0 || !_edge_score_sum.is_valid() ||
            _edge_score_sum.ndim() != 1 ||
            _edge_score_sum.numel() != static_cast<size_t>(_splat_data->size())) {
            return;
        }

        const int completed_views = std::exchange(_edge_sample_count, 0);
        _precomputed_scores = std::move(_edge_score_sum);
        _edge_view_scores = lfs::core::Tensor();
        _edge_view_scores_clean = false;
        _precomputed_scores.div_(static_cast<float>(completed_views));
        zero_frozen_scores_inplace(*_splat_data, _precomputed_scores);
        _precompute_valid = true;
    }

    void ImprovedGSPlus::post_backward(int iter, RenderOutput& render_output) {
        const bool already_folded_sparse = std::exchange(_step_stats_folded_sparse, false);

        if (iter % _params->sh_degree_interval == 0) {
            this->_splat_data->increment_sh_degree();
        }

        if (iter > _params->stop_refine) {
            return;
        }

        {
            const size_t n = static_cast<size_t>(_splat_data->size());
            ensure_densification_info_shape_inplace(
                _splat_data->_densification_info, n, _splat_data->means().device(), 1);
            ensure_error_score_shape();

            if (!already_folded_sparse) {
                const auto& accum = _splat_data->_densification_info;
                const auto rows = _splat_data->densification_rows(_error_score_max.numel());
                if (rows.error != nullptr && accum.shape()[accum.ndim() - 1] == _error_score_max.numel()) {
                    lfs::training::mcmc::launch_max_error_and_zero_densification(
                        _error_score_max.ptr<float>(),
                        rows.error,
                        rows.weight,
                        _error_score_max.numel());
                    zero_frozen_scores_inplace(*_splat_data, _error_score_max);
                } else if (accum.is_valid() && accum.numel() > 0) {
                    _splat_data->_densification_info.zero_();
                }
            }
        }

        if (is_refining(iter)) {
            const RefineVramWindow vram_window(*_splat_data, _optimizer.get());
            if (_optimizer) {
                _optimizer->flush_lazy_adam(lfs::core::getCurrentCUDAStream());
            }
            _pending_failure_snapshot = {};
            // No edge scores reach the strategy while PPISP distillation freezes the Gaussians.
            if (_precompute_valid)
                densify_with_score(_precomputed_scores, _error_score_max,
                                   _params->max_cap > 0 ? std::min<int64_t>(get_current_budget(), _params->max_cap) : get_current_budget());

            opacity_prune(iter);

            if (_pending_failure_snapshot.valid) {
                _pending_failure_snapshot.iter = iter;
                _pending_failure_snapshot.active_after = static_cast<int64_t>(active_count());
                _pending_failure_snapshot.free_after = static_cast<int64_t>(free_count());

                lfs::core::update_igs_plus_failure_snapshot({
                    .valid = true,
                    .iter = _pending_failure_snapshot.iter,
                    .size_before = _pending_failure_snapshot.size_before,
                    .active_before = _pending_failure_snapshot.active_before,
                    .free_before = _pending_failure_snapshot.free_before,
                    .budget = _pending_failure_snapshot.budget,
                    .budget_for_alloc = _pending_failure_snapshot.budget_for_alloc,
                    .candidate_budget = _pending_failure_snapshot.candidate_budget,
                    .selectable = _pending_failure_snapshot.selectable,
                    .selected = _pending_failure_snapshot.selected,
                    .num_filled = _pending_failure_snapshot.num_filled,
                    .num_appended = _pending_failure_snapshot.num_appended,
                    .active_after = _pending_failure_snapshot.active_after,
                    .free_after = _pending_failure_snapshot.free_after,
                    .sampled_scale_p95 = _pending_failure_snapshot.sampled_scale_p95,
                    .sampled_scale_max = _pending_failure_snapshot.sampled_scale_max,
                    .sampled_scale_exp_max = _pending_failure_snapshot.sampled_scale_exp_max,
                });
            }

            lfs::core::Tensor::trim_memory_pool_if_reserved_unused_exceeds(refine_trim_threshold_bytes());

            ensure_densification_info_shape_inplace(
                _splat_data->_densification_info,
                static_cast<size_t>(_splat_data->size()),
                _splat_data->means().device(), 1);
            _splat_data->_densification_info.zero_();
            ensure_error_score_shape();
            _error_score_max.zero_();

            this->_current_step++;

            _precomputed_scores = lfs::core::Tensor();
            _precompute_valid = false;
        }

        // A final-step reset leaves no training iterations to recover opacity.
        if (((iter % _params->reset_every) == 0) && (iter < _params->stop_refine) &&
            (iter < _params->iterations) && (iter > 0)) {
            reset_opacity();
        }

        if (iter == _params->stop_refine) {
            _splat_data->_densification_info = lfs::core::Tensor::empty({0});
            _error_score_max = lfs::core::Tensor::empty({0});
            _edge_score_sum = lfs::core::Tensor();
            _edge_view_scores = lfs::core::Tensor();
            _edge_sample_count = 0;
            _edge_view_scores_clean = false;

            lfs::core::CudaMemoryPool::instance().trim_cached_memory();
        }
    }

    void ImprovedGSPlus::for_each_gaussian_row(const std::function<void(lfs::core::Tensor&)>& visit) {
        for (auto* rows : {&_precomputed_scores, &_edge_score_sum, &_error_score_max, &_free_mask}) {
            visit(*rows);
        }
        if (_temporal_motion)
            _temporal_motion->for_each_row_tensor(visit);
    }

    bool ImprovedGSPlus::is_refining(int iter) const {
        return (iter >= _params->start_refine &&
                iter % _params->refine_every == 0 &&
                iter <= _params->stop_refine &&
                _current_step >= 0 &&
                static_cast<size_t>(_current_step + 1) < _budget_schedule.size());
    }

    void ImprovedGSPlus::step(int iter) {
        if (iter < _params->iterations || (_temporal_motion && iter == _params->iterations)) {
            _optimizer->step(iter);
            if (_temporal_motion) {
                _temporal_motion->step(
                    {.step = static_cast<std::uint64_t>(iter),
                     .scene_extent = _splat_data->get_scene_scale()},
                    lfs::core::getCurrentCUDAStream());
            }
            _optimizer->zero_grad(iter);
            _scheduler->step();
            if (!_scheduler->updates(ParamType::Scaling))
                _optimizer->set_param_lr(ParamType::Scaling, _optimizer->get_param_lr(ParamType::Scaling) * std::pow(0.1, 1.0 / _params->iterations));
        }
    }

    void ImprovedGSPlus::remove_gaussians(const lfs::core::Tensor& mask) {
        const auto prune_mask = exclude_frozen_from_mask(*_splat_data, mask);
        int mask_sum = prune_mask.to(lfs::core::DataType::Int32).sum().template item<int>();

        if (mask_sum == 0) {
            LOG_DEBUG("No Gaussians to remove");
            return;
        }

        LOG_DEBUG("Removing {} Gaussians", mask_sum);
        remove(prune_mask);
    }

    void ImprovedGSPlus::reserve_optimizer_capacity(size_t capacity) {
        if (_optimizer) {
            _optimizer->reserve_capacity(capacity);
            LOG_INFO("Reserved optimizer capacity for {} Gaussians", capacity);
        }
    }

    size_t ImprovedGSPlus::active_count() const {
        if (!_free_mask.is_valid()) {
            return static_cast<size_t>(_splat_data->size());
        }

        const size_t current_size = static_cast<size_t>(_splat_data->size());
        if (current_size == 0) {
            return 0;
        }

        const auto active_region = _free_mask.slice(0, 0, current_size);
        return current_size - active_region.count_nonzero();
    }

    size_t ImprovedGSPlus::free_count() const {
        if (!_free_mask.is_valid()) {
            return 0;
        }

        const size_t current_size = static_cast<size_t>(_splat_data->size());
        if (current_size == 0) {
            return 0;
        }

        const auto active_region = _free_mask.slice(0, 0, current_size);
        return active_region.count_nonzero();
    }

    lfs::core::Tensor ImprovedGSPlus::get_active_indices() const {
        const size_t current_size = static_cast<size_t>(_splat_data->size());
        if (current_size == 0) {
            return lfs::core::Tensor();
        }

        if (!_free_mask.is_valid() || free_count() == 0) {
            auto all_active = lfs::core::Tensor::ones_bool({current_size}, _splat_data->means().device());
            return all_active.nonzero().squeeze(-1);
        }

        auto active_region = _free_mask.slice(0, 0, current_size);
        auto is_active = active_region.logical_not();
        return is_active.nonzero().squeeze(-1);
    }

    void ImprovedGSPlus::opacity_prune(const int iter) {
        if (iter >= _params->stop_refine) {
            return;
        }
        // sigmoid(x) < t exactly when x < logit(t): the fused test reads the
        // raw logits, with no activated copy.
        const float t = _params->prune_opacity;
        const float below_logit = std::nextafter(std::log(t / (1.0f - t)), -std::numeric_limits<float>::infinity());
        auto prune_mask = compute_dead_mask_from_opacity_and_rotation(
            _splat_data->opacity_raw(), _splat_data->rotation_raw(), below_logit);
        if (_free_mask.is_valid() && prune_mask.numel() > 0) {
            auto active_mask = _free_mask.slice(0, 0, prune_mask.numel()).logical_not();
            prune_mask = prune_mask.logical_and(active_mask);
        }
        prune_mask = exclude_frozen_from_mask(*_splat_data, prune_mask);
        remove(prune_mask);
    }

    void ImprovedGSPlus::mark_as_free(const lfs::core::Tensor& indices) {
        if (!_free_mask.is_valid() || indices.numel() == 0) {
            return;
        }
        auto target_indices = indices;
        if (auto frozen_mask = make_frozen_mask(*_splat_data, _splat_data->size(), indices.device());
            frozen_mask.is_valid()) {
            auto trainable = frozen_mask.index_select(0, indices).logical_not();
            target_indices = indices.masked_select(trainable);
            if (target_indices.numel() == 0) {
                return;
            }
        }
        // Mark the given indices as free
        auto true_vals = lfs::core::Tensor::ones_bool({static_cast<size_t>(target_indices.numel())}, target_indices.device());
        _free_mask.index_put_(target_indices, true_vals);
    }

    void ImprovedGSPlus::remove(const lfs::core::Tensor& is_prune) {
        // Soft deletion: mark slots as free instead of resizing tensors
        // This avoids expensive tensor reallocations during training
        const auto prune_mask = exclude_frozen_from_mask(*_splat_data, is_prune);
        const lfs::core::Tensor prune_indices = prune_mask.nonzero().squeeze(-1);
        const int64_t num_pruned = prune_indices.numel();

        if (num_pruned == 0) {
            return;
        }
        if (_optimizer) {
            _optimizer->flush_lazy_adam(lfs::core::getCurrentCUDAStream());
        }

        // Mark pruned slots as free
        if (_temporal_motion)
            _temporal_motion->reset_rows(prune_indices);
        mark_as_free(prune_indices);
        set_deleted_mask_rows(*_splat_data, _free_mask, prune_indices, true);

        // Zero out quaternion to trigger early exit in preprocessing kernel
        // Deleted rows are now also tracked explicitly via splat_data.deleted().
        // Zero quaternion remains a secondary inactive sentinel for preprocessing kernels.
        auto zero_rotation = lfs::core::Tensor::zeros(
            {static_cast<size_t>(num_pruned), 4},
            _splat_data->rotation_raw().device());
        _splat_data->rotation_raw().index_put_(prune_indices, zero_rotation);

        // Batched reset across all six joint Adam groups + single grad zero pass.
        _optimizer->reset_rows_all_groups(prune_indices);
        zero_adam_grads_at_indices(*_optimizer, prune_indices,
                                   static_cast<uint32_t>(_splat_data->max_sh_coeffs_rest()));

        if (_error_score_max.is_valid() && _error_score_max.ndim() == 1 && _error_score_max.numel() >= _splat_data->size()) {
            auto zeros = lfs::core::Tensor::zeros({static_cast<size_t>(num_pruned)}, _error_score_max.device());
            _error_score_max.index_put_(prune_indices, zeros);
        }

        LOG_DEBUG("remove(): soft-deleted {} Gaussians (marked as free, rotation & gradients zeroed)", num_pruned);
        LFS_COUNTER_ADD("strategy.igs_plus.pruned", num_pruned);
        LFS_GAUGE("model.gaussians.live", _splat_data->size());
    }

    std::pair<lfs::core::Tensor, int64_t> ImprovedGSPlus::fill_free_slots_with_data(
        const lfs::core::Tensor& positions,
        const lfs::core::Tensor& rotations,
        const lfs::core::Tensor& scales,
        const lfs::core::Tensor& sh0,
        const lfs::core::Tensor& shN,
        const lfs::core::Tensor& opacities,
        int64_t count,
        lfs::training::sh_value::ShNMutationBatch* shn_batch,
        const lfs::core::Tensor* precomputed_free_indices,
        size_t* precomputed_free_offset) {

        if (!_free_mask.is_valid() || count == 0) {
            return {lfs::core::Tensor(), count};
        }

        const size_t current_size = static_cast<size_t>(_splat_data->size());
        lfs::core::Tensor target_indices;
        int64_t slots_to_fill = 0;

        if (precomputed_free_indices != nullptr && precomputed_free_offset != nullptr) {
            const size_t total_free = precomputed_free_indices->is_valid()
                                          ? static_cast<size_t>(precomputed_free_indices->numel())
                                          : 0;
            const size_t avail = total_free > *precomputed_free_offset
                                     ? (total_free - *precomputed_free_offset)
                                     : 0;
            if (avail == 0) {
                return {lfs::core::Tensor(), count};
            }
            slots_to_fill = std::min(count, static_cast<int64_t>(avail));
            target_indices = precomputed_free_indices->slice(
                0, *precomputed_free_offset, *precomputed_free_offset + static_cast<size_t>(slots_to_fill));
            *precomputed_free_offset += static_cast<size_t>(slots_to_fill);
        } else {
            // Find free slot indices within current size
            auto active_region = _free_mask.slice(0, 0, current_size);
            auto free_indices = active_region.nonzero().squeeze(-1);
            if (auto frozen_mask = make_frozen_mask(*_splat_data, current_size, free_indices.device());
                frozen_mask.is_valid() && free_indices.numel() > 0) {
                auto trainable = frozen_mask.index_select(0, free_indices).logical_not();
                free_indices = free_indices.masked_select(trainable);
            }
            const int64_t num_free = free_indices.numel();
            if (num_free == 0) {
                return {lfs::core::Tensor(), count};
            }
            slots_to_fill = std::min(count, num_free);
            target_indices = free_indices.slice(0, 0, slots_to_fill);
        }

        float* adam_ptrs[12] = {};
        const int n_adam = collect_adam_scale_ptrs(*_optimizer, adam_ptrs);
        const int opacity_dim = (_splat_data->opacity_raw().ndim() == 2) ? 1 : 0;
        auto pos_slice = positions.slice(0, 0, slots_to_fill);
        auto rot_slice = rotations.slice(0, 0, slots_to_fill);
        auto scale_slice = scales.slice(0, 0, slots_to_fill);
        auto sh0_slice = sh0.slice(0, 0, slots_to_fill);
        auto opac_slice = opacities.slice(0, 0, slots_to_fill);

        kernels::launch_fill_free_slots_fused(
            target_indices.ptr<int64_t>(),
            static_cast<size_t>(slots_to_fill),
            pos_slice.ptr<float>(),
            rot_slice.ptr<float>(),
            scale_slice.ptr<float>(),
            sh0_slice.ptr<float>(),
            opac_slice.ptr<float>(),
            _splat_data->means().ptr<float>(),
            _splat_data->rotation_raw().ptr<float>(),
            _splat_data->scaling_raw().ptr<float>(),
            _splat_data->sh0().ptr<float>(),
            _splat_data->opacity_raw().ptr<float>(),
            opacity_dim,
            adam_ptrs,
            n_adam,
            _free_mask.ptr<bool>(),
            current_size);

        const auto layout_rest = static_cast<uint32_t>(_splat_data->max_sh_coeffs_rest());
        if (layout_rest > 0 && shN.is_valid() && shN.numel() > 0 &&
            _splat_data->shN().is_valid() && _splat_data->shN().numel() > 0) {
            auto shN_slice = shN.slice(0, 0, slots_to_fill);
            if (shn_batch) {
                shn_batch->scatter(target_indices, shN_slice);
            } else {
                lfs::training::sh_value::scatter_canonical_into_shN(
                    *_splat_data, target_indices, shN_slice);
            }
        }

        // Batched reset across all six joint Adam groups + single grad zero pass.
        {
            auto* probe = _optimizer->get_state_mutable(ParamType::Means);
            if (probe && probe->is_joint()) {
                _optimizer->reset_rows_all_groups(target_indices);
            }
        }
        zero_adam_grads_at_indices(*_optimizer, target_indices, layout_rest);

        set_deleted_mask_rows(*_splat_data, _free_mask, target_indices, false);

        if (_error_score_max.is_valid() && _error_score_max.ndim() == 1 && _error_score_max.numel() >= current_size) {
            auto zeros = lfs::core::Tensor::zeros({static_cast<size_t>(slots_to_fill)}, _error_score_max.device());
            _error_score_max.index_put_(target_indices, zeros);
        }

        return {target_indices, count - slots_to_fill};
    }

    // ===== Serialization =====
    void ImprovedGSPlus::serialize(std::ostream& os) const {
        os.write(reinterpret_cast<const char*>(&IGS_PLUS_MAGIC), sizeof(IGS_PLUS_MAGIC));
        os.write(reinterpret_cast<const char*>(&IGS_PLUS_VERSION), sizeof(IGS_PLUS_VERSION));

        if (_optimizer) {
            uint8_t has_optimizer = 1;
            os.write(reinterpret_cast<const char*>(&has_optimizer), sizeof(has_optimizer));
            _optimizer->serialize(os);
        } else {
            uint8_t has_optimizer = 0;
            os.write(reinterpret_cast<const char*>(&has_optimizer), sizeof(has_optimizer));
        }

        if (_scheduler) {
            uint8_t has_scheduler = 1;
            os.write(reinterpret_cast<const char*>(&has_scheduler), sizeof(has_scheduler));
            _scheduler->serialize(os);
        } else {
            uint8_t has_scheduler = 0;
            os.write(reinterpret_cast<const char*>(&has_scheduler), sizeof(has_scheduler));
        }

        os.write(reinterpret_cast<const char*>(&_initial_points), sizeof(_initial_points));
        os.write(reinterpret_cast<const char*>(&_current_step), sizeof(_current_step));
        os.write(reinterpret_cast<const char*>(&_total_steps), sizeof(_total_steps));

        const auto budget_size = static_cast<uint32_t>(_budget_schedule.size());
        os.write(reinterpret_cast<const char*>(&budget_size), sizeof(budget_size));
        if (budget_size > 0) {
            os.write(reinterpret_cast<const char*>(_budget_schedule.data()),
                     static_cast<std::streamsize>(budget_size * sizeof(_budget_schedule.front())));
        }

        const uint8_t has_free_mask = _free_mask.is_valid() ? 1 : 0;
        os.write(reinterpret_cast<const char*>(&has_free_mask), sizeof(has_free_mask));
        if (has_free_mask) {
            os << _free_mask;
        }

        LOG_DEBUG("Serialized ImprovedGSPlus");
    }

    void ImprovedGSPlus::deserialize(std::istream& is) {
        const auto start = is.tellg();

        uint32_t magic = 0;
        uint32_t version = 0;
        is.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        is.read(reinterpret_cast<char*>(&version), sizeof(version));

        if (!is.good() || magic != IGS_PLUS_MAGIC) {
            is.clear();
            is.seekg(start);

            LOG_WARN("Legacy igs+ checkpoint without strategy state; rebuilding optimizer state");

            _optimizer = create_optimizer(*_splat_data, *_params);
            _optimizer->allocate_gradients(_params->max_cap > 0 ? static_cast<size_t>(_params->max_cap) : 0);

            const double gamma = std::pow(0.1, 1.0 / _params->iterations);
            _scheduler = std::make_unique<ExponentialLR>(
                *_optimizer, gamma, std::vector<ParamType>{ParamType::Means, ParamType::Scaling});

            const size_t capacity = _params->max_cap > 0 ? static_cast<size_t>(_params->max_cap)
                                                         : static_cast<size_t>(_splat_data->size());
            _free_mask = lfs::core::Tensor::zeros_bool({capacity}, _splat_data->means().device());
            sync_deleted_mask_from_free_mask(*_splat_data, _free_mask);
            _precomputed_scores = lfs::core::Tensor();
            _edge_score_sum = lfs::core::Tensor();
            _edge_view_scores = lfs::core::Tensor();
            _edge_sample_count = 0;
            _edge_view_scores_clean = false;
            _step_stats_folded_sparse = false;
            _error_score_max = lfs::core::Tensor::zeros({static_cast<size_t>(_splat_data->size())}, _splat_data->means().device());
            _precompute_valid = false;
            _current_step = 0;
            _budget_schedule = get_count_array();
            return;
        }

        if (version > IGS_PLUS_VERSION) {
            throw std::runtime_error("Unsupported ImprovedGSPlus checkpoint version: " + std::to_string(version));
        }

        uint8_t has_optimizer = 0;
        lfs::core::serialization_detail::read_exact(
            is, &has_optimizer, sizeof(has_optimizer), "igs+ optimizer flag");
        if (has_optimizer > 1)
            throw std::runtime_error("Invalid ImprovedGSPlus checkpoint: optimizer flag must be boolean");
        if (has_optimizer && _optimizer) {
            _optimizer->deserialize(is);
        }

        uint8_t has_scheduler = 0;
        lfs::core::serialization_detail::read_exact(
            is, &has_scheduler, sizeof(has_scheduler), "igs+ scheduler flag");
        if (has_scheduler > 1)
            throw std::runtime_error("Invalid ImprovedGSPlus checkpoint: scheduler flag must be boolean");
        if (has_scheduler && _scheduler) {
            _scheduler->deserialize(is);
        }

        int64_t initial_points = 0;
        int current_step = 0;
        int total_steps = 0;
        lfs::core::serialization_detail::read_exact(
            is, &initial_points, sizeof(initial_points), "igs+ initial point count");
        lfs::core::serialization_detail::read_exact(
            is, &current_step, sizeof(current_step), "igs+ current step");
        lfs::core::serialization_detail::read_exact(
            is, &total_steps, sizeof(total_steps), "igs+ total steps");

        uint32_t budget_size = 0;
        lfs::core::serialization_detail::read_exact(
            is, &budget_size, sizeof(budget_size), "igs+ budget schedule length");
        constexpr uint32_t MAX_BUDGET_SCHEDULE_STEPS = 10'000'000;
        if (total_steps <= 0 || budget_size != static_cast<uint32_t>(total_steps) ||
            budget_size > MAX_BUDGET_SCHEDULE_STEPS || current_step < 0 ||
            current_step >= total_steps || initial_points < 0) {
            throw std::runtime_error(std::format(
                "Invalid ImprovedGSPlus checkpoint: inconsistent budget schedule "
                "(initial={}, current={}, total={}, entries={})",
                initial_points,
                current_step,
                total_steps,
                budget_size));
        }
        std::vector<int64_t> budget_schedule(budget_size);
        if (budget_size > 0) {
            lfs::core::serialization_detail::read_exact(
                is,
                budget_schedule.data(),
                static_cast<size_t>(budget_size) * sizeof(budget_schedule.front()),
                "igs+ budget schedule");
            const auto max_budget = _params && _params->max_cap > 0
                                        ? static_cast<int64_t>(_params->max_cap)
                                        : std::numeric_limits<int64_t>::max();
            if (std::ranges::any_of(budget_schedule, [max_budget](const int64_t value) {
                    return value < 0 || value > max_budget;
                })) {
                throw std::runtime_error("Invalid ImprovedGSPlus checkpoint: budget value is out of bounds");
            }
        }

        uint8_t has_free_mask = 0;
        lfs::core::serialization_detail::read_exact(
            is, &has_free_mask, sizeof(has_free_mask), "igs+ free-mask flag");
        if (has_free_mask > 1)
            throw std::runtime_error("Invalid ImprovedGSPlus checkpoint: free-mask flag must be boolean");
        lfs::core::Tensor free_mask;
        if (has_free_mask) {
            is >> free_mask;
            const auto model_size = static_cast<size_t>(_splat_data->size());
            const auto max_capacity = _params && _params->max_cap > 0
                                          ? static_cast<size_t>(_params->max_cap)
                                          : model_size;
            if (!free_mask.is_valid() || !lfs::core::is_bool_like(free_mask.dtype()) ||
                free_mask.ndim() != 1 || free_mask.numel() < model_size ||
                free_mask.numel() > max_capacity) {
                throw std::runtime_error("Invalid ImprovedGSPlus checkpoint: free mask has incompatible schema");
            }
            if (_splat_data->means().device() == lfs::core::Device::CUDA) {
                free_mask = free_mask.cuda();
            }
        } else {
            const size_t capacity = _params->max_cap > 0 ? static_cast<size_t>(_params->max_cap)
                                                         : static_cast<size_t>(_splat_data->size());
            free_mask = lfs::core::Tensor::zeros_bool({capacity}, _splat_data->means().device());
        }

        _initial_points = initial_points;
        _current_step = current_step;
        _total_steps = total_steps;
        _budget_schedule = std::move(budget_schedule);
        _free_mask = std::move(free_mask);
        sync_deleted_mask_from_free_mask(*_splat_data, _free_mask);

        _precomputed_scores = lfs::core::Tensor();
        _edge_score_sum = lfs::core::Tensor();
        _edge_view_scores = lfs::core::Tensor();
        _edge_sample_count = 0;
        _edge_view_scores_clean = false;
        _step_stats_folded_sparse = false;
        _error_score_max = lfs::core::Tensor::zeros({static_cast<size_t>(_splat_data->size())}, _splat_data->means().device());
        _precompute_valid = false;

        LOG_DEBUG("Deserialized ImprovedGSPlus (version {})", version);
    }

    bool ImprovedGSPlus::can_adopt_checkpoint_state(const IStrategy& loaded) const noexcept {
        const auto* source = dynamic_cast<const ImprovedGSPlus*>(&loaded);
        return source && static_cast<bool>(_optimizer) == static_cast<bool>(source->_optimizer) &&
               static_cast<bool>(_scheduler) == static_cast<bool>(source->_scheduler);
    }

    void ImprovedGSPlus::adopt_checkpoint_state(IStrategy& loaded) noexcept {
        auto& source = checked_checkpoint_source<ImprovedGSPlus>(loaded);
        _temporal_motion.swap(source._temporal_motion);
        if (_optimizer)
            _optimizer->adopt_checkpoint_state(*source._optimizer);
        if (_scheduler)
            _scheduler->adopt_checkpoint_state(*source._scheduler);
        _params.swap(source._params);
        std::swap(_initial_points, source._initial_points);
        std::swap(_current_step, source._current_step);
        std::swap(_total_steps, source._total_steps);
        _budget_schedule.swap(source._budget_schedule);
        std::swap(_precomputed_scores, source._precomputed_scores);
        std::swap(_edge_score_sum, source._edge_score_sum);
        std::swap(_edge_view_scores, source._edge_view_scores);
        std::swap(_edge_sample_count, source._edge_sample_count);
        _edge_view_scores_clean = false;
        _step_stats_folded_sparse = false;
        std::swap(_error_score_max, source._error_score_max);
        std::swap(_precompute_valid, source._precompute_valid);
        std::swap(_free_mask, source._free_mask);
        std::swap(_pending_failure_snapshot, source._pending_failure_snapshot);
    }

} // namespace lfs::training
