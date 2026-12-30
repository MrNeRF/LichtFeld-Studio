/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

// MRNF retire quota and keep covered, both read from the peak rows: the largest blend weight each splat
// reached in a recent view and its renders since birth. At the cap, each refine frees the splats that
// never reach a photo or show the least of their opacity, and large splats hidden behind others are
// spared the decay they cannot undo.

#include "core/logger.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "dataset.hpp"
#include "kernels/mrnf_kernels.hpp"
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
               _splat_data->size() >= 500 && _splat_data->means().device() == lfs::core::Device::CUDA;
    }

    void MRNF::build_support_envelope(const std::vector<SupportEnvelopeCameraSample>& cameras) {
        if (!should_build_support_envelope()) {
            return;
        }
        _support_envelope_attempted = true;
        _support_envelope.build(
            cameras, _splat_data->means(), _splat_data->opacity_raw(), MRNF_SUBSURF_ENV_MAX_SPREAD_MULT,
            &_last_support_envelope_log);
    }

    bool MRNF::should_build_camera_clearance() const noexcept {
        return serv_stage1_enabled() && !_camera_clearance_attempted && _params && _params->stop_refine > 0 &&
               !_temporal_motion && !_params->use_lidar_priors && !surfel_mode() && !_params->random &&
               !_params->gut && _splat_data && _views && _views->size() >= 4 &&
               _splat_data->size() >= 64 && _splat_data->means().device() == lfs::core::Device::CUDA;
    }

    void MRNF::build_camera_clearance(const std::vector<SupportEnvelopeCameraSample>& cameras) {
        if (!should_build_camera_clearance()) {
            return;
        }
        _camera_clearance_attempted = true;
        _camera_clearance.build(
            cameras, _splat_data->means(), _splat_data->opacity_raw(), &_last_camera_clearance_log);
    }

    bool MRNF::make_subsurface_evidence(
        const size_t n,
        const float max_reach,
        mrnf_strategy::SubsurfaceEvidenceArgs& out) const {
        using namespace lfs::core;
        if (!subsurface_guard_active() || !_splat_data || n == 0 ||
            !std::isfinite(_covered_log_size_floor) ||
            _splat_data->means().device() != Device::CUDA ||
            _splat_data->means().shape()[0] != n ||
            _splat_data->scaling_raw().device() != Device::CUDA ||
            _splat_data->scaling_raw().shape()[0] != n) {
            return false;
        }
        if (!_refine_weight_max.is_valid() || _refine_weight_max.device() != Device::CUDA ||
            _refine_weight_max.numel() != n) {
            return false;
        }
        const cudaStream_t s = getCurrentCUDAStream();
        _support_envelope.grid().sync_to_stream(s);
        _refine_weight_max.sync_to_stream(s);
        const bool has_proj = _rendered_count.is_valid() && _rendered_count.device() == Device::CUDA &&
                              _rendered_count.numel() == n;
        if (has_proj) {
            _rendered_count.sync_to_stream(s);
        }
        const float* ray_depth_ptr = nullptr;
        if (_ray_depth_state.is_valid() && _ray_depth_state.ndim() == 2 &&
            _ray_depth_state.device() == Device::CUDA &&
            _ray_depth_state.shape()[0] == n &&
            _ray_depth_state.shape()[1] == static_cast<size_t>(ray_depth::kStateStride)) {
            _ray_depth_state.sync_to_stream(s);
            ray_depth_ptr = _ray_depth_state.ptr<float>();
        }
        const size_t every = std::max<size_t>(1u, _params->refine_every);
        out = {};
        out.env = _support_envelope.kernel_params();
        out.means = _splat_data->means().ptr<float>();
        out.log_scales = _splat_data->scaling_raw().ptr<float>();
        out.ray_depth_state = ray_depth_ptr;
        out.rendered_count = has_proj ? _rendered_count.ptr<float>() : nullptr;
        out.window_error = _refine_weight_max.ptr<float>();
        if (_opportunity_error.is_valid() && _opportunity_error.numel() == n &&
            _exchange_view_count.is_valid() && _exchange_view_count.numel() == n) {
            out.opp_error = _opportunity_error.ptr<float>();
            out.view_count = _exchange_view_count.ptr<float>();
        }
        out.min_proj = static_cast<float>(std::clamp<size_t>(every / 10u, 4u, 16u));
        out.max_reach = max_reach;
        out.max_win_err_per_view = MRNF_SUBSURF_MAX_WIN_ERR_PER_VIEW;
        out.giant_log_size_floor = _covered_log_size_floor;
        out.min_depth = 0.0f;
        out.deep_local_min_depth = 0.50f * out.env.floor_margin;
        out.ray_min_depth = 0.50f * out.env.floor_margin;
        out.ray_min_plunge_tan = MRNF_SUBSURF_RAY_MIN_PLUNGE_TAN;
        out.enable_local = true;
        out.enable_ray_crossing = true;
        out.ray_bypass_win_err = false;
        out.post_dead_priority = true;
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
        if (_topology_frozen) {
            const size_t n = static_cast<size_t>(_splat_data->size());
            if (_polish_blend_peak.is_valid() && _polish_blend_peak.numel() == n)
                return _polish_blend_peak;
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
        const auto frozen_mask = make_frozen_mask(*_splat_data, n, Device::CUDA);
        const bool* frozen_ptr =
            (frozen_mask.is_valid() && frozen_mask.numel() > 0) ? frozen_mask.ptr<bool>() : nullptr;
        const size_t frozen_n = frozen_ptr ? static_cast<size_t>(frozen_mask.numel()) : 0u;
        const bool* pruned_ptr = (prune_mask.is_valid() && prune_mask.numel() == n) ? prune_mask.ptr<bool>() : nullptr;
        const bool* free_ptr = (_free_mask.is_valid() && _free_mask.numel() >= n) ? _free_mask.ptr<bool>() : nullptr;
        const float* factor_ptr = (factor.is_valid() && factor.numel() == n) ? factor.ptr<float>() : nullptr;

        const int every = static_cast<int>(std::max<size_t>(1u, _params->refine_every));
        const int first_buried_iter = static_cast<int>(_params->start_refine) + 2 * every;
        const int stop_shallow_iter =
            static_cast<int>(MRNF_SUBSURF_SHALLOW_STOP_FRAC * static_cast<double>(_params->grow_until_iter));
        const int stop_buried_iter = static_cast<int>(_params->grow_until_iter);
        mrnf_strategy::SubsurfaceEvidenceArgs subsurf{};
        bool use_subsurf =
            iter >= first_buried_iter && iter < stop_buried_iter &&
            make_subsurface_evidence(n, MRNF_SUBSURF_RETIRE_MAX_REACH, subsurf);
        // After 85% of grow_until_iter, stop shallow local burial so foreground surfaces
        // cleanly re-seal while deep local burial and DDA crossings remain active to grow_until_iter.
        if (use_subsurf && iter >= stop_shallow_iter) {
            subsurf.min_depth = subsurf.deep_local_min_depth;
        }
        const bool have_gpu_means =
            _splat_data->means().device() == Device::CUDA && _splat_data->means().shape()[0] == n;
        const float* se_ptr = have_gpu_means ? signed_evidence_ptr(n) : nullptr;
        const bool use_clearance = have_gpu_means && camera_clearance_guard_active();
        if (have_gpu_means && (use_clearance || se_ptr != nullptr)) {
            subsurf.means = _splat_data->means().ptr<float>();
            if (use_clearance) {
                subsurf.camera_clearance = _camera_clearance.kernel_params();
                if (_schedule.paced_growth) {
                    subsurf.log_scales = _splat_data->scaling_raw().ptr<float>();
                    subsurf.rotations = _splat_data->rotation_raw().ptr<float>();
                }
            }
            if (se_ptr != nullptr) {
                _signed_evidence.sync_to_stream(getCurrentCUDAStream());
                subsurf.signed_evidence = se_ptr;
            }
            use_subsurf = true;
        }
        if (have_gpu_means && make_cloud_filter_params(n, subsurf.cloud_filter)) {
            subsurf.means = _splat_data->means().ptr<float>();
            subsurf.log_scales = _splat_data->scaling_raw().ptr<float>();
            subsurf.giant_log_size_floor = _covered_log_size_floor;
            if (_refine_weight_max.is_valid() && _refine_weight_max.device() == Device::CUDA &&
                _refine_weight_max.numel() == n) {
                _refine_weight_max.sync_to_stream(getCurrentCUDAStream());
                subsurf.window_error = _refine_weight_max.ptr<float>();
            }
            if (se_ptr != nullptr && subsurf.signed_evidence == nullptr) {
                _signed_evidence.sync_to_stream(getCurrentCUDAStream());
                subsurf.signed_evidence = se_ptr;
            }
            use_subsurf = true;
        }

        Tensor eligible = Tensor::empty({n}, Device::CUDA, DataType::Bool);
        Tensor key = Tensor::empty({n}, Device::CUDA, DataType::Float32);
        mrnf_strategy::launch_mrnf_retire_candidates_and_key(
            _blend_peak.ptr<float>(),
            _renders.ptr<float>(),
            _splat_data->opacity_raw().ptr<float>(),
            pruned_ptr,
            free_ptr,
            frozen_ptr,
            frozen_n,
            factor_ptr,
            MRNF_RETIRE_GRACE,
            MRNF_COVERED_REACH,
            MRNF_RETIRE_DEAD_PEAK,
            n,
            eligible.ptr<bool>(),
            key.ptr<float>(),
            nullptr,
            use_subsurf ? &subsurf : nullptr);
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
        const bool have_gpu_means =
            _splat_data->means().device() == Device::CUDA && _splat_data->means().shape()[0] == n;
        const float* se_ptr = have_gpu_means ? signed_evidence_ptr(n) : nullptr;
        const bool use_clearance = have_gpu_means && camera_clearance_guard_active();
        const auto clearance_params = use_clearance ? _camera_clearance.kernel_params()
                                                    : mrnf_strategy::CameraClearanceParams{};
        const bool use_envelope = have_gpu_means && _support_envelope.valid();
        const auto envelope_params = use_envelope ? _support_envelope.kernel_params()
                                                  : mrnf_strategy::SupportEnvelopeParams{};
        mrnf_strategy::OccludedCloudFilterParams cloud_filter{};
        const bool use_cloud = have_gpu_means && make_cloud_filter_params(n, cloud_filter);
        if (se_ptr != nullptr)
            _signed_evidence.sync_to_stream(getCurrentCUDAStream());
        if (use_envelope)
            _support_envelope.grid().sync_to_stream(getCurrentCUDAStream());
        mrnf_strategy::launch_mrnf_covered_factor(
            peak.ptr<float>(), _renders.ptr<float>(),
            _splat_data->opacity_raw().ptr<float>(),
            _splat_data->scaling_raw().ptr<float>(), MRNF_RETIRE_GRACE,
            MRNF_COVERED_REACH, _covered_log_size_floor, n, factor.ptr<float>(), nullptr,
            have_gpu_means ? _splat_data->means().ptr<float>() : nullptr,
            use_clearance ? &clearance_params : nullptr,
            se_ptr, use_clearance && _schedule.paced_growth ? _splat_data->rotation_raw().ptr<float>() : nullptr,
            use_envelope ? &envelope_params : nullptr,
            use_cloud ? &cloud_filter : nullptr);
        if (_opportunity_error.is_valid() && _opportunity_error.numel() == n) {
            factor.masked_fill_(_opportunity_error > _exchange_view_count, 1.0f);
        }
        if (surfel_mode()) {
            factor.masked_fill_(_raw_support_mask.logical_not(), 1.0f);
        }
        return factor;
    }

} // namespace lfs::training
