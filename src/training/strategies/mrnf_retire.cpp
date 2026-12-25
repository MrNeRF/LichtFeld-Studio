/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

// MRNF retire quota and keep covered, both read from the peak rows: the largest blend weight each splat
// reached in a recent view and its renders since birth. At the cap, each refine frees the splats that
// never reach a photo or show the least of their opacity, and large splats hidden behind others are
// spared the decay they cannot undo.

#include "core/logger.hpp"
#include "dataset.hpp"
#include "lfs/training/ops/mrnf.hpp"
#include "lfs/training/ray_depth_step.cuh"
#include "mrnf.hpp"
#include "strategy_utils.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace lfs::training {

    namespace {

        // Retirees per refine as a share of the live splats, from the first refine at the cap,
        // tapering linearly to 0 at grow_until_iter.
        constexpr float MRNF_RETIRE_SHARE = 0.015f;
        // Renders [steps] since birth before a splat can retire or count as covered.
        constexpr float MRNF_RETIRE_GRACE = 30.0f;
        // Reach [0, 1] below which a splat is covered: its best recent view saw less than this share
        // of its opacity.
        constexpr float MRNF_COVERED_REACH = 0.5f;
        // Keep covered applies to splats whose largest axis is at least this many times the live median.
        constexpr float MRNF_KEEP_COVERED_SIZE_FACTOR = 6.0f;
        // Peak blend weight below which a splat is dead: the retire quota takes dead splats first.
        constexpr float MRNF_RETIRE_DEAD_PEAK = 0.01f;
        // Burial retirement parameters (Arm W):
        //  - Occluded oversized buried splats (reach < 0.50, >= 6x live median) lose keep-covered shelter
        //    and rank in [-0.50, -0.01], strictly behind dead rows [-1.00, -0.99).
        //  - Shallow local burial (depth > 0) and deep DDA crossings (depth > 0.5 * floor_margin, plunge > 0.20)
        //    honor current-window error veto (<= 1.5 * proj); shallow local stops at 85% of grow_until_iter so
        //    foreground surfaces cleanly re-seal. Deep local burial (> 0.5 * floor_margin) runs to grow_until_iter.
        constexpr float MRNF_SUBSURF_RETIRE_MAX_REACH = 0.50f;
        constexpr float MRNF_SUBSURF_MAX_WIN_ERR_PER_VIEW = 1.5f;
        constexpr float MRNF_SUBSURF_RAY_MIN_PLUNGE_TAN = 0.20f;
        constexpr double MRNF_SUBSURF_ENV_MAX_SPREAD_MULT = 2.0;
        constexpr double MRNF_SUBSURF_SHALLOW_STOP_FRAC = 0.85;

    } // namespace

    bool MRNF::should_build_support_envelope() const noexcept {
        return !_support_envelope_attempted && _params && _params->stop_refine > 0 &&
               !_temporal_motion && !_params->use_lidar_priors && !surfel_mode() && !_params->flat_init &&
               !_params->random && !_params->gut && _splat_data && _views && _views->size() >= 4 &&
               _splat_data->size() >= 500 && _splat_data->means().device() == lfs::core::Device::GPU;
    }

    void MRNF::build_support_envelope(const std::vector<SupportEnvelopeCameraSample>& cameras) {
        if (!should_build_support_envelope()) {
            return;
        }
        _support_envelope_attempted = true;
        _support_envelope.build(
            cameras, _splat_data->means(), _splat_data->opacity_raw(), MRNF_SUBSURF_ENV_MAX_SPREAD_MULT);
    }

    bool MRNF::make_subsurface_evidence(
        const size_t n,
        const float max_reach,
        lfs::gpu_ops::BurialEvidence& out) const {
        using namespace lfs::core;
        if (!subsurface_guard_active() || !_splat_data || n == 0 ||
            !std::isfinite(_covered_log_size_floor) ||
            _splat_data->means().device() != Device::GPU ||
            _splat_data->means().shape()[0] != n ||
            _splat_data->scaling_raw().device() != Device::GPU ||
            _splat_data->scaling_raw().shape()[0] != n) {
            return false;
        }
        if (!_refine_weight_max.is_valid() || _refine_weight_max.device() != Device::GPU ||
            _refine_weight_max.numel() != n) {
            return false;
        }
        const bool has_proj = _rendered_count.is_valid() && _rendered_count.device() == Device::GPU &&
                              _rendered_count.numel() == n;
        const bool has_ray_depth = _ray_depth_state.is_valid() && _ray_depth_state.ndim() == 2 &&
                                   _ray_depth_state.device() == Device::GPU &&
                                   _ray_depth_state.shape()[0] == n &&
                                   _ray_depth_state.shape()[1] == static_cast<size_t>(ray_depth::kStateStride);
        const size_t every = std::max<size_t>(1u, _params->refine_every);
        out = {};
        out.envelope = _support_envelope.view();
        out.means = _splat_data->means();
        out.log_scales = _splat_data->scaling_raw();
        if (has_ray_depth)
            out.ray_depth_state = _ray_depth_state;
        if (has_proj)
            out.rendered_count = _rendered_count;
        out.window_error = _refine_weight_max;
        if (_opportunity_error.is_valid() && _opportunity_error.numel() == n &&
            _exchange_view_count.is_valid() && _exchange_view_count.numel() == n) {
            out.opportunity_error = _opportunity_error;
            out.opportunity_views = _exchange_view_count;
        }
        const auto target = TensorExecutionTarget::current();
        for (const auto* rows : {&out.envelope.heights, &out.window_error, &out.rendered_count, &out.ray_depth_state}) {
            if (rows->is_valid())
                rows->sync_to_stream(target);
        }
        out.min_projected_views = static_cast<float>(std::clamp<size_t>(every / 10u, 4u, 16u));
        out.max_reach = max_reach;
        out.max_window_error_per_view = MRNF_SUBSURF_MAX_WIN_ERR_PER_VIEW;
        out.giant_log_size_floor = _covered_log_size_floor;
        out.min_depth = 0.0f;
        out.deep_local_min_depth = 0.50f * out.envelope.floor_margin;
        out.ray_min_depth = 0.50f * out.envelope.floor_margin;
        out.ray_min_plunge_tan = MRNF_SUBSURF_RAY_MIN_PLUNGE_TAN;
        out.local = true;
        out.ray_crossing = true;
        out.ray_ignores_window_error = false;
        out.rank_after_dead = true;
        out.kept_only = false;
        return true;
    }

    // The peak rows need the FastGS backward, which writes each step's peak blend weight.
    bool MRNF::peak_rows_on() const {
        return _params && !_params->gut && !_topology_frozen;
    }

    double MRNF::peak_half_life_steps() const {
        constexpr double kBaseHalfLife = static_cast<double>(base_peak_half_life);
        // In LiDAR surfel mode on large multi-thousand-view captures (e.g. 3,000-5,000+ cubemap faces),
        // scale the peak half-life to ~2.0 epochs so rarely-viewed shaded arcades, recesses, and street ends
        // do not decay below MRNF_RETIRE_DEAD_PEAK between sightings and get falsely retired.
        if (surfel_mode() && _views && _views->size() > 0) {
            return std::max(kBaseHalfLife, 2.0 * static_cast<double>(_views->size()));
        }
        return persistent_growth() ? static_cast<double>(_views->size()) : kBaseHalfLife;
    }

    int MRNF::min_retire_iter() const {
        // In LiDAR surfel mode on large captures (>1,000 views), wait until enough views have been
        // sampled (~0.5 epoch, capped at 25% of grow_until_iter) before starting cap retirement so
        // real surfaces at far street ends receive close-up sightings before retirement can drop them.
        if (surfel_mode() && _params && _views && _views->size() > 1000) {
            const int half_epoch = static_cast<int>(_views->size() / 2);
            const int quarter_grow = static_cast<int>(_params->grow_until_iter) / 4;
            return std::max(0, std::min(half_epoch, quarter_grow));
        }
        return 0;
    }

    void MRNF::flush_blend_peak_scale() {
        if (_blend_peak_scale == 1.0) {
            return;
        }
        if (_blend_peak.is_valid() && _blend_peak.numel() > 0) {
            continue_on_current_queue(_blend_peak);
            _blend_peak.mul_(static_cast<float>(_blend_peak_scale));
        }
        _blend_peak_scale = 1.0;
    }

    void MRNF::ensure_peak_rows() {
        using namespace lfs::core;
        const size_t n = _splat_data ? static_cast<size_t>(_splat_data->size()) : 0;
        if (!peak_rows_on()) {
            _blend_peak_scale = 1.0;
            for (auto* row : {&_blend_peak, &_step_blend_peak, &_renders})
                *row = Tensor();
            return;
        }
        if (_blend_peak.is_valid() && _blend_peak.ndim() == 1 && _blend_peak.numel() == n &&
            _step_blend_peak.is_valid() && _step_blend_peak.ndim() == 1 && _step_blend_peak.numel() == n &&
            _renders.is_valid() && _renders.ndim() == 1 && _renders.numel() == n) {
            return;
        }
        flush_blend_peak_scale();
        const auto dev = _splat_data->means().device();
        const size_t cap = std::max(static_cast<size_t>(_splat_data->means().capacity()), n);
        for (auto* row : {&_blend_peak, &_step_blend_peak, &_renders}) {
            if (!row->is_valid() || row->ndim() != 1 || row->numel() > n) {
                *row = dev == Device::GPU ? Tensor::zeros_direct({n}, cap, dev) : zero_splat_vector(n, dev);
            } else {
                extend_splat_vector_with_zeros(*row, n, cap);
            }
        }
    }

    lfs::core::Tensor MRNF::blend_peak_scratch(const int /*iter*/) {
        if (!_params || !_splat_data || _splat_data->size() == 0) {
            return {};
        }
        ensure_peak_rows();
        return _step_blend_peak;
    }

    // After the backward: folds the step's peak into the running peak, which halves every
    // peak_half_life_steps(), and counts the step as a render where the splat was seen.
    void MRNF::fold_blend_peak() {
        flush_blend_peak_scale();
        const size_t n = static_cast<size_t>(_splat_data->size());
        if (n == 0 || _blend_peak.numel() != n || _step_blend_peak.numel() != n || _renders.numel() != n) {
            return;
        }
        const float decay = static_cast<float>(std::pow(0.5, 1.0 / peak_half_life_steps()));
        growth_ops().blend_peak(_step_blend_peak, _blend_peak, _renders, decay);
    }

    // Retire quota: at the cap, each refine also frees the dead splats (peak blend weight below
    // MRNF_RETIRE_DEAD_PEAK) and then those with the lowest reach. A faint splat that shows all of its
    // opacity stays; one that never reaches a photo, or only a small share of its opacity, goes. Their
    // slots go to growth where the error is. Adds them to prune_mask.
    void MRNF::retire_lowest_reach(const int iter, lfs::core::Tensor& prune_mask) {
        flush_blend_peak_scale();
        _last_retired = 0;
        if (!peak_rows_on()) {
            return;
        }
        update_covered_size_floor(prune_mask);
        _last_retired = mark_retirees(iter, prune_mask);
    }

    size_t MRNF::retire_count(const int iter, const int first_iter, const int stop, const size_t live, const double rate) {
        if (first_iter < 0 || iter < first_iter || iter >= stop)
            return 0;
        const float taper = static_cast<float>(stop - iter) / static_cast<float>(stop - first_iter);
        return static_cast<size_t>(MRNF_RETIRE_SHARE * static_cast<float>(rate) * taper * static_cast<float>(live));
    }

    size_t MRNF::mark_retirees(const int iter, lfs::core::Tensor& prune_mask) {
        using namespace lfs::core;
        const size_t n = static_cast<size_t>(_splat_data->size());
        const size_t active = active_count();
        if (_retire_first_iter < 0 && at_cap(active) && iter >= min_retire_iter()) {
            _retire_first_iter = iter;
        }
        const size_t natural = prune_mask.count_nonzero();
        const size_t count = retire_count(iter, _retire_first_iter, static_cast<int>(_params->grow_until_iter),
                                          active > natural ? active - natural : 0, _schedule.refine_rate);
        ensure_peak_rows();
        if (count == 0 || n == 0 || _blend_peak.numel() != n || _renders.numel() != n) {
            return 0;
        }
        const Tensor factor = covered_factor();
        const auto frozen_mask = make_frozen_mask(*_splat_data, n, Device::GPU);
        const Tensor pruned = prune_mask.is_valid() && prune_mask.numel() == n ? prune_mask : Tensor();
        const Tensor free = _free_mask.is_valid() && _free_mask.numel() >= n ? _free_mask.slice(0, 0, n) : Tensor();
        const Tensor covered = factor.is_valid() && factor.numel() == n ? factor : Tensor();

        const int every = static_cast<int>(std::max<size_t>(1u, _params->refine_every));
        const int first_buried_iter = static_cast<int>(_params->start_refine) + 2 * every;
        const int stop_shallow_iter =
            static_cast<int>(MRNF_SUBSURF_SHALLOW_STOP_FRAC * static_cast<double>(_params->grow_until_iter));
        const int stop_buried_iter = static_cast<int>(_params->grow_until_iter);
        lfs::gpu_ops::BurialEvidence subsurf;
        const bool use_subsurf =
            growth_ops().retire_candidates_and_key && iter >= first_buried_iter && iter < stop_buried_iter &&
            make_subsurface_evidence(n, MRNF_SUBSURF_RETIRE_MAX_REACH, subsurf);
        // After 85% of grow_until_iter, stop shallow local burial so foreground surfaces
        // cleanly re-seal while deep local burial and DDA crossings remain active to grow_until_iter.
        if (use_subsurf && iter >= stop_shallow_iter) {
            subsurf.min_depth = subsurf.deep_local_min_depth;
        }

        Tensor eligible = Tensor::empty({n}, Device::GPU, DataType::Bool);
        Tensor key = Tensor::empty({n}, Device::GPU, DataType::Float32);
        if (const auto candidates_and_key = growth_ops().retire_candidates_and_key) {
            candidates_and_key(_blend_peak, _renders, _splat_data->opacity_raw(), pruned, free, frozen_mask, covered,
                               MRNF_RETIRE_GRACE, MRNF_COVERED_REACH, MRNF_RETIRE_DEAD_PEAK, eligible, key,
                               use_subsurf ? &subsurf : nullptr);
        } else {
            eligible = _renders >= MRNF_RETIRE_GRACE;
            for (const auto* taken : {&pruned, &free, &frozen_mask}) {
                if (taken->is_valid() && taken->numel() == n)
                    eligible = eligible.logical_and(taken->logical_not());
            }
            // Kept rows leave the pool before the pick, so the quota falls on splats that hide nothing.
            if (covered.is_valid())
                eligible = eligible.logical_and((covered < MRNF_COVERED_REACH).logical_not());
            growth_ops().retire_key(_blend_peak, _splat_data->opacity_raw(), MRNF_RETIRE_DEAD_PEAK, key);
        }
        const bool has_raw_support =
            surfel_mode() && _raw_support_mask.is_valid() && _raw_support_mask.numel() == n &&
            growth_ops().filter_victims_by_cell_coverage;
        if (surfel_mode()) {
            // In LiDAR surfel mode, retirement is an upper bound on genuinely dead/deeply-occluded or
            // off-surface low-reach splats — never force-retire healthy visible walls/vaults to fill a quota.
            if (has_raw_support) {
                const Tensor raw_cand = _raw_support_mask.logical_and(key < 0.12f);
                const Tensor off_cand = _raw_support_mask.logical_not().logical_and(key < 0.35f);
                eligible = eligible.logical_and(raw_cand.logical_or(off_cand));
            } else {
                eligible = eligible.logical_and(key < 0.25f);
            }
        }
        eligible = eligible.contiguous();
        const size_t eligible_count = static_cast<size_t>(eligible.count_nonzero());
        if (eligible_count == 0) {
            return 0;
        }
        const size_t cand_count = has_raw_support ? std::min(eligible_count, count * 2u)
                                                  : std::min(eligible_count, count);
        Tensor rows = Tensor::empty({cand_count}, Device::GPU, DataType::Int64);
        growth_ops().lowest_rows(key, eligible, rows);
        if (has_raw_support) {
            const bool huge_walk = _bounds_valid && _bounds.max_extent > 120.0f;
            const float cell_size =
                huge_walk ? std::clamp(0.08f * (_bounds.max_extent / 100.0f), 0.08f, 0.14f) : 0.08f;
            const int min_cell_count = huge_walk ? 1 : 2;
            const float min_cell_area = 1.15f * cell_size * cell_size;
            Tensor accepted = Tensor::zeros_bool({cand_count}, Device::GPU);
            growth_ops().filter_victims_by_cell_coverage(
                _splat_data->means(), _splat_data->scaling_raw(), _splat_data->opacity_raw(), _raw_support_mask, free,
                pruned, rows, {.cell_size = cell_size, .min_count = min_cell_count, .min_area = min_cell_area}, accepted);
            auto acc_idx = accepted.nonzero().squeeze(-1);
            if (!acc_idx.is_valid() || acc_idx.numel() == 0) {
                return 0;
            }
            const size_t keep = std::min(count, static_cast<size_t>(acc_idx.numel()));
            rows = rows.index_select(0, acc_idx.slice(0, 0, keep)).contiguous();
        }
        const size_t marked = static_cast<size_t>(rows.numel());
        if (marked == 0) {
            return 0;
        }
        Tensor retired = Tensor::zeros_bool({n}, Device::GPU);
        retired.index_put_(rows, Tensor::ones_bool({marked}, rows.device()));
        prune_mask = prune_mask.logical_or(retired).contiguous();
        return marked;
    }

    // Keep covered, size floor of this refine: MRNF_KEEP_COVERED_SIZE_FACTOR times the median largest
    // axis of the splats that stay live.
    void MRNF::update_covered_size_floor(const lfs::core::Tensor& prune_mask) {
        using namespace lfs::core;
        _covered_log_size_floor = std::numeric_limits<float>::infinity();
        const size_t n = _splat_data ? static_cast<size_t>(_splat_data->size()) : 0;
        if (n == 0) {
            return;
        }
        Tensor live = prune_mask.is_valid() && prune_mask.numel() == n ? prune_mask.logical_not()
                                                                       : Tensor::ones_bool({n}, Device::GPU);
        if (_free_mask.is_valid()) {
            live = live.logical_and(_free_mask.slice(0, 0, n).logical_not());
        }
        live = live.contiguous();
        const size_t count = live.count_nonzero();
        if (count == 0) {
            return;
        }
        // The median of the largest log-scale is the log of the median largest axis (exp is monotone).
        const Tensor largest = _splat_data->scaling_raw().max(1).contiguous();
        const size_t k = (count + 1) / 2;
        const float median_log = mrnf_ops().kth_largest(largest, live, k);
        _covered_log_size_floor = median_log + std::log(MRNF_KEEP_COVERED_SIZE_FACTOR);
    }

    // Keep covered: a large splat whose reach (peak blend weight over opacity) is below
    // MRNF_COVERED_REACH sits behind others, so it cannot earn its opacity back. Its decays scale by
    // its reach unless persistent error exceeds one normalized pixel per
    // opportunity in the compressed domain. Only the latter can lose protection.
    lfs::core::Tensor MRNF::covered_factor() const {
        using namespace lfs::core;
        const size_t n = _splat_data ? static_cast<size_t>(_splat_data->size()) : 0;
        if (!peak_rows_on() || n == 0 || _blend_peak.numel() != n || _renders.numel() != n) {
            return {};
        }
        if (surfel_mode()) {
            // In LiDAR surfel mode, keep-covered protection applies ONLY to splats sitting directly
            // on a raw LiDAR sub-voxel; off-surface floating blobs are never shielded from decay or retirement.
            if (!_raw_support_mask.is_valid() || _raw_support_mask.numel() != n) {
                return {};
            }
        }
        const Tensor peak =
            _blend_peak_scale == 1.0 ? _blend_peak : _blend_peak.mul(static_cast<float>(_blend_peak_scale));
        Tensor factor = Tensor::empty({n}, Device::GPU, DataType::Float32);
        growth_ops().covered_factor(peak, _renders, _splat_data->opacity_raw(), _splat_data->scaling_raw(),
                                    MRNF_RETIRE_GRACE, MRNF_COVERED_REACH, _covered_log_size_floor, factor);
        if (_opportunity_error.is_valid() && _opportunity_error.numel() == n) {
            factor.masked_fill_(_opportunity_error > _exchange_view_count, 1.0f);
        }
        if (surfel_mode()) {
            factor.masked_fill_(_raw_support_mask.logical_not(), 1.0f);
        }
        return factor;
    }

} // namespace lfs::training
