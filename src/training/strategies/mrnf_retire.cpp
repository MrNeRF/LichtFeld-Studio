/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

// MRNF retire quota and keep covered, both read from the peak rows: the largest blend weight each splat
// reached in a recent view and its renders since birth. At the cap, each refine frees the splats that
// never reach a photo or show the least of their opacity, and large splats hidden behind others are
// spared the decay they cannot undo.

#include "core/tensor/internal/cuda_stream_context.hpp"
#include "dataset.hpp"
#include "kernels/mrnf_kernels.hpp"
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

    } // namespace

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
            const cudaStream_t cur_stream = lfs::core::getCurrentCUDAStream();
            _blend_peak.sync_to_stream(cur_stream);
            _blend_peak.mul_(static_cast<float>(_blend_peak_scale));
            _blend_peak.set_stream(cur_stream);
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
                *row = dev == Device::CUDA ? Tensor::zeros_direct({n}, cap, dev) : zero_splat_vector(n, dev);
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
        mrnf_strategy::launch_blend_peak_update(_step_blend_peak.ptr<float>(), _blend_peak.ptr<float>(),
                                                _renders.ptr<float>(), decay, n);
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

    size_t MRNF::retire_count(const int iter, const int first_iter, const int stop, const size_t live) {
        if (first_iter < 0 || iter < first_iter || iter >= stop)
            return 0;
        const float taper = static_cast<float>(stop - iter) / static_cast<float>(stop - first_iter);
        return static_cast<size_t>(MRNF_RETIRE_SHARE * taper * static_cast<float>(live));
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
                                          active > natural ? active - natural : 0);
        ensure_peak_rows();
        if (count == 0 || n == 0 || _blend_peak.numel() != n || _renders.numel() != n) {
            return 0;
        }
        // Rows that can retire: rendered past the grace, not pruned, free or frozen.
        Tensor eligible = (_renders >= MRNF_RETIRE_GRACE).logical_and(prune_mask.logical_not());
        if (_free_mask.is_valid()) {
            eligible = eligible.logical_and(_free_mask.slice(0, 0, n).logical_not());
        }
        if (auto trainable = make_trainable_mask(*_splat_data, n, _splat_data->means().device()); trainable.is_valid()) {
            eligible = eligible.logical_and(trainable);
        }
        if (const Tensor factor = covered_factor(); factor.is_valid()) {
            // Kept rows leave the pool before the pick; the quota is taken from the others.
            eligible = eligible.logical_and((factor < MRNF_COVERED_REACH).logical_not());
        }
        Tensor key = Tensor::empty({n}, Device::CUDA, DataType::Float32);
        mrnf_strategy::launch_mrnf_retire_key(_blend_peak.ptr<float>(), _splat_data->opacity_raw().ptr<float>(),
                                              MRNF_RETIRE_DEAD_PEAK, n, key.ptr<float>());
        const bool has_raw_support =
            surfel_mode() && _raw_support_mask.is_valid() && _raw_support_mask.numel() == n;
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
        Tensor rows = Tensor::empty({cand_count}, Device::CUDA, DataType::Int64);
        mrnf_strategy::launch_lowest_eligible_rows(key.ptr<float>(), eligible.ptr<bool>(), n, cand_count,
                                                   rows.ptr<int64_t>());
        if (has_raw_support) {
            const bool huge_walk = _bounds_valid && _bounds.max_extent > 120.0f;
            const float cell_size =
                huge_walk ? std::clamp(0.08f * (_bounds.max_extent / 100.0f), 0.08f, 0.14f) : 0.08f;
            const int min_cell_count = huge_walk ? 1 : 2;
            const float min_cell_area = 1.15f * cell_size * cell_size;
            Tensor accepted = Tensor::zeros_bool({cand_count}, Device::CUDA);
            mrnf_strategy::launch_filter_victims_by_cell_coverage(
                _splat_data->means().ptr<float>(),
                _splat_data->scaling_raw().ptr<float>(),
                _splat_data->opacity_raw().ptr<float>(),
                _raw_support_mask.ptr<bool>(),
                _free_mask.is_valid() && _free_mask.numel() >= n ? _free_mask.ptr<bool>() : nullptr,
                prune_mask.is_valid() && prune_mask.numel() == n ? prune_mask.ptr<bool>() : nullptr,
                n,
                rows.ptr<int64_t>(),
                cand_count,
                cell_size,
                min_cell_count,
                min_cell_area,
                accepted.ptr<bool>());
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
        Tensor retired = Tensor::zeros_bool({n}, Device::CUDA);
        mrnf_strategy::launch_fill_index_mask(rows.ptr<int64_t>(), marked, retired.ptr<bool>());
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
                                                                       : Tensor::ones_bool({n}, Device::CUDA);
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
        const float median_log = mrnf_strategy::launch_kth_largest(largest.ptr<float>(), live.ptr<bool>(), n, k);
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
        Tensor factor = Tensor::empty({n}, Device::CUDA, DataType::Float32);
        mrnf_strategy::launch_mrnf_covered_factor(
            peak.ptr<float>(), _renders.ptr<float>(), _splat_data->opacity_raw().ptr<float>(),
            _splat_data->scaling_raw().ptr<float>(), MRNF_RETIRE_GRACE, MRNF_COVERED_REACH,
            _covered_log_size_floor, n, factor.ptr<float>());
        if (_opportunity_error.is_valid() && _opportunity_error.numel() == n) {
            factor.masked_fill_(_opportunity_error > _exchange_view_count, 1.0f);
        }
        if (surfel_mode()) {
            factor.masked_fill_(_raw_support_mask.logical_not(), 1.0f);
        }
        return factor;
    }

} // namespace lfs::training
