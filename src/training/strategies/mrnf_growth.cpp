/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

// MRNF growth at the splat cap. Growth draws by NEED, the per-view refine error relative to its mean.
// Once the model is full, each refine also frees the splats that contribute least per view (growth exchange) so
// growth keeps working until grow_until_iter, and every split keeps the parent's opacity where its two halves
// overlap.

#include "core/assert.hpp"
#include "lfs/training/ops/mrnf.hpp"
#include "lfs/training/ray_depth_step.cuh"
#include "mrnf.hpp"
#include "strategy_utils.hpp"
#include "training/dataset.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <utility>

namespace lfs::training {

    namespace {

        // Share of max_cap [0, 1] the model must fill before the exchange starts; below it, growth first
        // refills the slots freed earlier.
        constexpr double MRNF_EXCHANGE_MIN_CAP_FILL = 0.98;
        // Exchange victims per refine as a share of the active splats; tapers on a cosine to 0 at grow_until_iter.
        constexpr double MRNF_EXCHANGE_SHARE = 0.05;
        // Exponent of NEED: growth and refill draw in proportion to (error / mean error)^3.
        constexpr float MRNF_REFINE_NEED_POWER = 3.0f;
        // Upper clamp of error / mean error before the power, so a few outliers cannot take all growth.
        constexpr float MRNF_NEED_ERROR_MAX = 20.0f;
        // Floor of a victim candidate's view count as a share of the training views (at least one view).
        constexpr double MRNF_EXCHANGE_VIEW_FLOOR_SHARE = 0.05;
        // Share of the rows a refine already freed (pruned and retired) that it takes off its exchange quota.
        constexpr double MRNF_EXCHANGE_FREED_CREDIT = 0.5;
        // Split at the cap: factor on the longest and the smallest axis of both halves (the middle axis is kept).
        constexpr float MRNF_CAP_SPLIT_AXIS_SCALE = 0.60f;

    } // namespace

    // Adds this step's per-view error to the window and folds the blend peak, for backward paths without
    // a visible list (--gut / tests). Each view's error sum is compressed before it is added, so a large
    // footprint cannot outweigh a high error per pixel; the views that saw each splat are counted for
    // the exchange ranking. Frozen rows collect nothing.
    void MRNF::fold_step_stats_dense(const int iter) {
        using namespace lfs::core;
        const size_t n = static_cast<size_t>(_splat_data->size());
        if (n == 0)
            return;
        auto& info = _splat_data->_densification_info;
        const bool do_err =
            info.is_valid() && info.ndim() == 2 &&
            info.shape()[0] >= densification_row_count() && info.shape()[1] == n &&
            _refine_weight_max.is_valid() && _refine_weight_max.numel() == n;
        const bool do_peak =
            peak_rows_on() &&
            _blend_peak.is_valid() && _blend_peak.numel() == n &&
            _step_blend_peak.is_valid() && _step_blend_peak.numel() == n &&
            _renders.is_valid() && _renders.numel() == n;
        if (!do_err && !do_peak)
            return;

        Tensor coverage_views;
        if (do_err && growth_exchange_active(iter)) {
            if (!_exchange_window_views.is_valid() || _exchange_window_views.numel() != n) {
                _exchange_window_views = Tensor::zeros({n}, _splat_data->means().device());
            }
            coverage_views = _exchange_window_views;
        }

        const auto fold = growth_ops().fold_step_stats_dense;
        if (!fold) {
            if (do_err) {
                growth_ops().fold_view(_refine_weight_max, info, coverage_views);
                zero_frozen_scores_inplace(*_splat_data, _refine_weight_max);
                auto visibility = visibility_accumulator();
                zero_frozen_scores_inplace(*_splat_data, visibility);
            }
            if (do_peak)
                fold_blend_peak();
            return;
        }

        float inv_peak_scale = 1.0f;
        if (do_peak) {
            const double half_life = peak_half_life_steps();
            _blend_peak_scale *= std::pow(0.5, 1.0 / half_life);
            if (_blend_peak_scale < 1e-3) {
                flush_blend_peak_scale();
            }
            inv_peak_scale = static_cast<float>(1.0 / _blend_peak_scale);
        }

        const auto frozen_mask = do_err ? make_frozen_mask(*_splat_data, n, _splat_data->means().device()) : Tensor();
        if (do_err)
            continue_on_current_queue(_refine_weight_max, info, coverage_views, frozen_mask);
        if (do_peak)
            continue_on_current_queue(_step_blend_peak, _blend_peak, _renders);

        Tensor off;
        fold(do_err ? _refine_weight_max : off, do_err ? info : off, coverage_views, frozen_mask,
             do_peak ? _step_blend_peak : off, do_peak ? _blend_peak : off, do_peak ? _renders : off, inv_peak_scale);
    }

    // Turns the window's error sum into the mean over the views that saw an error, so a splat seen
    // from many views does not outrank one seen from few for that alone.
    void MRNF::average_refine_error_over_views() {
        const size_t n = static_cast<size_t>(_splat_data->size());
        if (_refine_weight_max.numel() == n) {
            growth_ops().mean_view(_refine_weight_max, _splat_data->_densification_info);
        }
    }

    bool MRNF::growth_exchange_active(const int iter) const {
        // Without a finite cap growth always has budget, so there is nothing to exchange.
        return _params && _params->max_cap > 0 && !_topology_frozen &&
               iter < static_cast<int>(_params->grow_until_iter) &&
               iter < static_cast<int>(_params->stop_refine);
    }

    bool MRNF::persistent_growth() const {
        if (!_params || _params->max_cap <= 0 || surfel_mode() || !_views || !growth_ops().update_opportunities)
            return false;
        // Account for --steps-scaler N and UI autoScaleSteps (BASE_IMAGE_COUNT=300):
        // at default refine_every=163, base_peak_half_life=800 corresponds to ~5 refine windows per pass.
        // Only activate persistent-growth mode when views genuinely exceed both base_peak_half_life and 5 * refine_every.
        const size_t threshold = std::max<size_t>(
            base_peak_half_life,
            static_cast<size_t>(5) * std::max<size_t>(1, _params->refine_every));
        return _views->size() > threshold;
    }

    lfs::core::Tensor MRNF::growth_visibility() const {
        return _opportunity_error.is_valid() ? _exchange_importance_sum : visibility_accumulator();
    }

    // Refinement precedes the draw at iter. Release the last slot no
    // later than the final growth barrier, even for a partial pass.
    int MRNF::growth_capacity(const int iter) const {
        const int cap = _params->max_cap;
        if (cap <= 0)
            return cap;
        const auto apply_coarse_cap = [this, iter, cap](const int base_cap) -> int {
            if (_coarse_resolution_cap >= 1.0f || !growth_exchange_active(iter))
                return base_cap;
            const int min_floor = static_cast<int>(std::min<size_t>(_initial_active, static_cast<size_t>(cap)));
            const int coarse_cap = std::max(
                min_floor,
                static_cast<int>(std::floor(static_cast<double>(cap) * static_cast<double>(_coarse_resolution_cap))));
            return std::min(base_cap, coarse_cap);
        };
        if (!_views || surfel_mode() || _initial_active >= static_cast<size_t>(cap) ||
            !growth_exchange_active(iter))
            return apply_coarse_cap(cap);
        const size_t every = std::max<size_t>(1, _params->refine_every);
        const size_t stop = std::min({_params->iterations, _params->grow_until_iter, _params->stop_refine});
        const size_t last = stop > 0 ? ((stop - 1) / every) * every : 0;
        const size_t horizon = std::min(_views->size(), last > 0 ? last - 1 : 0);
        const size_t draws = static_cast<size_t>(std::max(0, iter - 1));
        if (draws >= horizon)
            return apply_coarse_cap(cap);
        return apply_coarse_cap(static_cast<int>(_initial_active + (cap - _initial_active) * draws / horizon));
    }

    bool MRNF::at_cap(const size_t active) const {
        return _params && _params->max_cap > 0 &&
               static_cast<double>(active) >= MRNF_EXCHANGE_MIN_CAP_FILL * static_cast<double>(_params->max_cap);
    }

    // NEED: the window error over its mean among the active splats, clamped and raised to
    // MRNF_REFINE_NEED_POWER. Growth and refill draw by it, so splats go where the image is most wrong.
    void MRNF::fold_need_into_refine_weights() {
        using namespace lfs::core;
        const size_t n = static_cast<size_t>(_splat_data->size());
        if (n == 0 || !_refine_weight_max.is_valid() || _refine_weight_max.numel() != n) {
            return;
        }
        lfs::gpu_ops::BurialGrowth burial;
        bool use_burial = false;
        if (subsurface_guard_active() && std::isfinite(_covered_log_size_floor) &&
            _splat_data->means().device() == Device::GPU &&
            _splat_data->means().shape()[0] == n &&
            _splat_data->scaling_raw().device() == Device::GPU &&
            _splat_data->scaling_raw().shape()[0] == n &&
            _splat_data->opacity_raw().device() == Device::GPU &&
            _splat_data->opacity_raw().numel() == n &&
            _ray_depth_state.is_valid() && _ray_depth_state.ndim() == 2 &&
            _ray_depth_state.device() == Device::GPU &&
            _ray_depth_state.shape()[0] == n &&
            _ray_depth_state.shape()[1] == static_cast<size_t>(ray_depth::kStateStride)) {
            burial.envelope = _support_envelope.view();
            burial.means = _splat_data->means();
            burial.log_scales = _splat_data->scaling_raw();
            burial.raw_opacity = _splat_data->opacity_raw();
            burial.ray_depth_state = _ray_depth_state;
            burial.giant_log_size_floor = _covered_log_size_floor;
            burial.ray_min_depth = 0.50f * burial.envelope.floor_margin;
            burial.ray_min_plunge_tan = 0.20f;
            burial.faint_opacity_cutoff = 0.05f;
            continue_on_current_queue(std::as_const(burial.envelope.heights), _ray_depth_state);
            use_burial = true;
        }
        if (growth_ops().fold_need_gpu_stats && _refine_weight_max.device() == Device::GPU &&
            (!_free_mask.is_valid() || _free_mask.device() == Device::GPU)) {
            const Tensor free = _free_mask.is_valid() && _free_mask.numel() >= n ? _free_mask.slice(0, 0, n) : Tensor();
            continue_on_current_queue(_refine_weight_max, free);
            growth_ops().fold_need_gpu_stats(_refine_weight_max, free, MRNF_NEED_ERROR_MAX, MRNF_REFINE_NEED_POWER,
                                             use_burial ? &burial : nullptr);
            return;
        }
        if ((_refine_weight_max > 0.0f).count_nonzero() == 0) {
            return;
        }
        const size_t active = active_count();
        const float error_scale = std::max(
            (_free_mask.is_valid() ? _refine_weight_max.masked_fill(_free_mask.slice(0, 0, n), 0.0f)
                                   : _refine_weight_max)
                    .sum_scalar() /
                static_cast<float>(std::max<size_t>(active, 1)),
            std::numeric_limits<float>::min());
        if (use_burial && growth_ops().fold_need_buried)
            growth_ops().fold_need_buried(_refine_weight_max, error_scale, MRNF_NEED_ERROR_MAX, MRNF_REFINE_NEED_POWER, burial);
        else
            growth_ops().fold_need(_refine_weight_max, error_scale, MRNF_NEED_ERROR_MAX, MRNF_REFINE_NEED_POWER);
    }

    int MRNF::exchange_warmup_windows() const {
        // With opportunity counts we can qualify each donor separately.
        constexpr int MIN_WINDOWS = 2;
        if (persistent_growth())
            return MIN_WINDOWS;
        const size_t views = _views ? _views->size() : 0;
        const size_t every = std::max<size_t>(1, _params->refine_every);
        return std::max(MIN_WINDOWS, static_cast<int>((views + every - 1) / every));
    }

    // Exchange victims per refine: MRNF_EXCHANGE_SHARE of the active splats, tapering on a cosine to 0 at
    // grow_until_iter so the last children can settle, less MRNF_EXCHANGE_FREED_CREDIT of the rows this
    // refine freed already (pruned and retired), never below 0. Derived from the iteration and this
    // refine alone, so a resume keeps the schedule.
    size_t MRNF::exchange_quota(const int iter, const size_t active, const size_t freed) const {
        constexpr double pi = 3.14159265358979323846;
        const double end = static_cast<double>(_params->grow_until_iter);
        const double u = end > 0.0 ? std::clamp(static_cast<double>(iter) / end, 0.0, 1.0) : 1.0;
        const double share = MRNF_EXCHANGE_SHARE * _schedule.refine_rate;
        const auto quota = static_cast<size_t>(std::floor(share * 0.5 * (1.0 + std::cos(pi * u)) *
                                                          static_cast<double>(active)));
        const auto credit = static_cast<size_t>(std::floor(MRNF_EXCHANGE_FREED_CREDIT * static_cast<double>(freed)));
        // During a long pass, exchange at most one population per pass.
        const size_t remaining = quota > credit ? quota - credit : 0;
        return persistent_growth() ? std::min(remaining, active * _params->refine_every / _views->size()) : remaining;
    }

    // A splat's contribution: its summed blend weight over about one pass over the training views,
    // with the views that saw it counted the same way. Each window adds its sums and older windows
    // fade by 1 - refine_every / views.
    void MRNF::update_exchange_importance() {
        using namespace lfs::core;
        const size_t n = static_cast<size_t>(_splat_data->size());
        const Tensor window_coverage = visibility_accumulator();
        LFS_ASSERT_MSG(window_coverage.is_valid() && window_coverage.numel() == n,
                       "MRNF growth exchange: coverage does not match the splat count");
        // This window's count of views that covered each splat; read before the window outputs reset.
        const Tensor window_views = _exchange_window_views.is_valid() && _exchange_window_views.numel() == n
                                        ? _exchange_window_views
                                        : Tensor::zeros({n}, Device::GPU);
        reset_exchange_window_outputs();
        const auto dev = _splat_data->means().device();
        const size_t cap = std::max(static_cast<size_t>(_splat_data->means().capacity()), n);
        const auto make_direct_copy = [&](const Tensor& src) {
            Tensor dst = dev == Device::GPU ? Tensor::zeros_direct({n}, cap, dev) : Tensor::zeros({n}, dev);
            if (n > 0) {
                dst.copy_from(src);
            }
            return dst;
        };
        if (persistent_growth()) {
            if (!_opportunity_error.is_valid()) {
                _opportunity_error = Tensor::zeros_direct({n}, cap, dev);
                _exchange_importance_sum = Tensor::zeros_direct({n}, cap, dev);
                _exchange_view_count = Tensor::zeros_direct({n}, cap, dev);
                _exchange_birth = Tensor::zeros_direct({n}, cap, dev);
            }
            growth_ops().update_opportunities(_opportunity_error, _exchange_importance_sum, _exchange_view_count,
                                              _refine_weight_max, window_coverage, window_views, exchange_view_floor());
            ++_exchange_windows;
            return;
        }
        if (!_exchange_importance_sum.is_valid()) {
            _exchange_importance_sum = make_direct_copy(window_coverage);
            _exchange_view_count = make_direct_copy(window_views);
            _exchange_birth = dev == Device::GPU ? Tensor::zeros_direct({n}, cap, dev) : Tensor::zeros({n}, dev);
            _exchange_windows = 1;
            return;
        }
        LFS_ASSERT_MSG(_exchange_importance_sum.numel() == n && _exchange_birth.numel() == n,
                       "MRNF growth exchange: importance does not match the splat count");
        const size_t views = _views ? _views->size() : 0;
        const float keep = views == 0 ? 0.0f
                                      : std::max(0.0f, 1.0f - static_cast<float>(_params->refine_every) /
                                                                  static_cast<float>(views));
        _exchange_importance_sum.mul_(keep).add_(window_coverage);
        if (_exchange_view_count.is_valid() && _exchange_view_count.numel() == n) {
            _exchange_view_count.mul_(keep).add_(window_views);
        } else {
            _exchange_view_count = make_direct_copy(window_views);
        }
        ++_exchange_windows;
    }

    float MRNF::exchange_view_floor() const {
        const size_t views = _views ? _views->size() : 0;
        // Cap the view floor at 12 so multi-thousand-view linear walks (e.g. 3,000+ split views)
        // never penalize once-visited walls and grass patches seen by 15-50 views, while keeping
        // standard 100-240 view SfM captures identical to 0.05 * views.
        return static_cast<float>(
            std::clamp(std::round(MRNF_EXCHANGE_VIEW_FLOOR_SHARE * static_cast<double>(views)), 1.0, 12.0));
    }

    // Exchange victims: the eligible splats with the least contribution per view that saw them. Structure seen
    // by few views is not drained for that alone, and the view floor keeps a splat seen once from
    // ranking on noise.
    lfs::core::Tensor MRNF::select_exchange_victims(
        size_t count,
        const lfs::core::Tensor& excluded) {
        using namespace lfs::core;
        const size_t n = static_cast<size_t>(_splat_data->size());
        LFS_ASSERT_MSG(_exchange_importance_sum.numel() == n && _exchange_birth.numel() == n,
                       "MRNF growth exchange: importance does not match the splat count");
        if (count == 0) {
            return {};
        }
        Tensor eligible = _free_mask.is_valid() ? _free_mask.slice(0, 0, n).logical_not()
                                                : Tensor::ones_bool({n}, Device::GPU);
        if (auto trainable = make_trainable_mask(*_splat_data, n, _splat_data->means().device());
            trainable.is_valid()) {
            eligible = eligible.logical_and(trainable);
        }
        if (excluded.is_valid()) {
            LFS_ASSERT_MSG(excluded.numel() == n && excluded.dtype() == DataType::Bool,
                           "MRNF growth exchange: exclusion mask does not match the splat count");
            eligible = eligible.logical_and(excluded.logical_not());
        }
        // Apply the birth delay before testing exposure.
        eligible = eligible.logical_and(
            _exchange_birth < static_cast<float>(_exchange_windows - exchange_warmup_windows()));
        const bool has_views = _exchange_view_count.is_valid() && _exchange_view_count.numel() == n;
        const Tensor views = has_views ? _exchange_view_count : Tensor::zeros({n}, Device::GPU);
        if (persistent_growth()) {
            eligible = eligible.logical_and(views >= exchange_view_floor());
            if (_blend_peak.is_valid() && _blend_peak.numel() == n) {
                flush_blend_peak_scale();
                eligible = eligible.logical_and(_blend_peak < MRNF_GHOST_PEAK_THRESHOLD);
            }
        }
        const bool use_surfel_guard = surfel_mode();
        if (use_surfel_guard && has_views) {
            // Never exchange unobserved or barely-observed surfels (e.g. rarely-viewed arcades, recesses,
            // and elevated roof corners in large multi-thousand-view LiDAR walks).
            eligible = eligible.logical_and(views >= 3.0f);
        }
        eligible = eligible.contiguous();
        const size_t eligible_count = static_cast<size_t>(eligible.count_nonzero());
        if (eligible_count == 0) {
            return {};
        }
        const float k = exchange_view_floor();
        Tensor ranked;
        if (use_surfel_guard && has_views) {
            // Empirical-Bayes shrinkage toward the well-observed population mean importance per view
            // instead of shrinking toward 0 (which pushed <12-view regions to the bottom of the ranking).
            const Tensor well_obs = (views >= k).to(DataType::Float32);
            const float sum_v = (views * well_obs).sum_scalar();
            const float sum_s = (_exchange_importance_sum * well_obs).sum_scalar();
            const float prior_m = (sum_v > 1e-6f && std::isfinite(sum_s / sum_v)) ? (sum_s / sum_v) : 0.0f;
            ranked = (_exchange_importance_sum + prior_m * k).div(views + k).contiguous();
        } else {
            ranked = _exchange_importance_sum.div(views.clamp_min(k)).contiguous();
            if (peak_rows_on() && _blend_peak.is_valid() && _blend_peak.numel() == n) {
                flush_blend_peak_scale();
                if (growth_ops().peak_salience_rank)
                    growth_ops().peak_salience_rank(ranked, _blend_peak, 0.75f, 0.75f);
                else
                    ranked = (ranked.pow(0.75f) * _blend_peak.clamp_min(1e-6f).pow(0.75f)).contiguous();
            }
        }

        const bool has_raw_support =
            use_surfel_guard && _raw_support_mask.is_valid() && _raw_support_mask.numel() == n &&
            growth_ops().filter_victims_by_cell_coverage;
        const size_t cand_count = has_raw_support ? std::min(eligible_count, count * 2u)
                                                  : std::min(eligible_count, count);
        Tensor victims = Tensor::empty({cand_count}, Device::GPU, DataType::Int64);
        growth_ops().lowest_rows(ranked, eligible, victims);
        if (has_raw_support) {
            const bool huge_walk = _bounds_valid && _bounds.max_extent > 120.0f;
            const float cell_size =
                huge_walk ? std::clamp(0.08f * (_bounds.max_extent / 100.0f), 0.08f, 0.14f) : 0.08f;
            const int min_cell_count = huge_walk ? 1 : 2;
            const float min_cell_area = 1.15f * cell_size * cell_size;
            Tensor accepted = Tensor::zeros_bool({cand_count}, Device::GPU);
            growth_ops().filter_victims_by_cell_coverage(
                _splat_data->means(), _splat_data->scaling_raw(), _splat_data->opacity_raw(), _raw_support_mask,
                _free_mask.is_valid() && _free_mask.numel() >= n ? _free_mask : Tensor{}, {}, victims,
                {.cell_size = cell_size, .min_count = min_cell_count, .min_area = min_cell_area}, accepted);
            auto acc_idx = accepted.nonzero().squeeze(-1);
            if (!acc_idx.is_valid() || acc_idx.numel() == 0) {
                return {};
            }
            const size_t keep = std::min(count, static_cast<size_t>(acc_idx.numel()));
            victims = victims.index_select(0, acc_idx.slice(0, 0, keep)).contiguous();
        }
        return victims;
    }

    // Split at the cap: both halves keep the middle axis, so the split does not narrow the surface it
    // refines, shrink the longest and the smallest axis by MRNF_CAP_SPLIT_AXIS_SCALE, and take opacity
    // 1 - sqrt(1 - o) each: where they overlap they composite back to the parent's opacity o, so a faint
    // parent leaves faint halves. Returns the split kernel's conserve_axis_scale: that factor at the cap,
    // 0 (the ordinary split) below it.
    float MRNF::cap_split_axis_scale(const bool at_cap) {
        return at_cap ? MRNF_CAP_SPLIT_AXIS_SCALE : 0.0f;
    }

    void MRNF::record_exchange_births(const lfs::core::Tensor& split_parents) {
        using namespace lfs::core;
        const size_t before = _exchange_free_before_growth.numel();
        const size_t n = static_cast<size_t>(_splat_data->size());
        LFS_ASSERT_MSG(_exchange_free_before_growth.is_valid() && n >= before &&
                           _exchange_importance_sum.numel() == before && _exchange_birth.numel() == before &&
                           (!_exchange_view_count.is_valid() || _exchange_view_count.numel() == before),
                       "MRNF growth exchange: importance does not match the splat count");
        // Children landed in previously free slots or in appended rows. They start without
        // importance and must earn their own coverage.
        Tensor born = _free_mask.is_valid()
                          ? _exchange_free_before_growth.logical_and(_free_mask.slice(0, 0, before).logical_not())
                          : Tensor::zeros_bool({before}, Device::GPU);
        const size_t cap = std::max(static_cast<size_t>(_splat_data->means().capacity()), n);
        if (n > before) {
            born = Tensor::cat(std::vector<Tensor>{born, Tensor::ones_bool({n - before}, Device::GPU)}, 0);
        }
        if (split_parents.is_valid() && split_parents.numel() > 0) {
            born.index_put_(split_parents, Tensor::ones_bool({split_parents.numel()}, born.device()));
        }
        if (_opportunity_error.is_valid()) {
            extend_splat_vector_with_zeros(_opportunity_error, n, cap);
            _opportunity_error.masked_fill_(born, 0.0f);
        }
        extend_splat_vector_with_zeros(_exchange_importance_sum, n, cap);
        extend_splat_vector_with_zeros(_exchange_view_count, n, cap);
        extend_splat_vector_with_zeros(_exchange_birth, n, cap);
        _exchange_importance_sum.masked_fill_(born, 0.0f);
        if (_exchange_view_count.is_valid()) {
            _exchange_view_count.masked_fill_(born, 0.0f);
        }
        _exchange_birth.masked_fill_(born, static_cast<float>(_exchange_windows));
        _exchange_free_before_growth = Tensor();
    }

    void MRNF::reset_exchange_window_outputs() {
        _exchange_window_views = lfs::core::Tensor();
    }

    void MRNF::reset_exchange_state() {
        _opportunity_error = lfs::core::Tensor();
        _exchange_importance_sum = lfs::core::Tensor();
        _exchange_view_count = lfs::core::Tensor();
        _exchange_birth = lfs::core::Tensor();
        reset_exchange_window_outputs();
        _exchange_free_before_growth = lfs::core::Tensor();
        _exchange_windows = 0;
    }

} // namespace lfs::training
