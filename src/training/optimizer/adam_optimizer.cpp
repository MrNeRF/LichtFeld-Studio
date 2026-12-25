/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "adam_optimizer.hpp"
#include "components/temporal_motion_state.hpp"
#include "core/alloc_counter.hpp"
#include "core/assert.hpp"
#include "core/checkpoint_format.hpp"
#include "core/logger.hpp"
#include "core/sh_layout.hpp"
#include "core/sh_value_quant.hpp"
#include "core/splat_exportable_storage.hpp"
#include "core/tensor_completion.hpp"
#include "core/tensor_execution.hpp"
#include "core/tensor_serialization.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "lfs/training/joint_adam_codec.hpp"
#include "lfs/training/lazy_adam.hpp"
#include "lfs/training/ops/registry.hpp"
#include "lfs/training/ray_depth_step.cuh"
#include "lfs/training/sh_value_storage.hpp"
#include "ops/ray_depth.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace lfs::training {

    namespace {
        constexpr int SH_WARMUP_ITERATIONS = 1000;
        constexpr float DEFAULT_GROWTH_MULTIPLIER = 1.5f;
        constexpr std::uint8_t ALL_GROUPS_ZEROED = 0x3Fu;

        std::atomic<uint64_t> g_adam_slow_path_grow_count{0};

        [[nodiscard]] size_t tensor_row_size(const lfs::core::Tensor& tensor) {
            if (!tensor.is_valid() || tensor.ndim() == 0) {
                return 0;
            }
            size_t row_size = 1;
            for (size_t i = 1; i < tensor.shape().rank(); ++i) {
                row_size *= tensor.shape()[i];
            }
            return row_size;
        }

        // SH-rest moment capacity is counted in float-layout cells; the joint
        // codec stores each cell in bytes_per_cell(bits) bytes.
        size_t sh_moment_cells(const size_t packed_bytes, const int bits) {
            const auto bpc = static_cast<size_t>(joint_adam::bytes_per_cell(bits));
            LFS_DEBUG_ASSERT_MSG(bpc > 0 && packed_bytes % bpc == 0,
                                 "SH moment capacity must contain whole packed cells");
            return packed_bytes / bpc;
        }

        // Primitives that fit in `cells` float-layout cells. Only complete
        // swizzle blocks can hold additional primitives.
        size_t sh_cell_primitives(const size_t cells, const uint32_t rest) {
            const size_t block = lfs::core::sh_swizzled_float_count(lfs::core::kShReorderSize, rest);
            return block > 0 ? cells / block * lfs::core::kShReorderSize : 0;
        }

        // Grow a 1D/2D tensor to `cap_rows` along dim0 (or total elems for 1D packed),
        // preserving the live prefix. zeros_direct tensors reject Tensor::reserve, so
        // rebuild via zeros_direct + copy when capacity is insufficient.
        void reserve_tensor_rows(lfs::core::Tensor& t, const size_t cap_rows) {
            if (!t.is_valid() || cap_rows == 0)
                return;
            const auto shape = t.shape();
            const size_t target_rows = std::max(cap_rows, shape[0]);
            if (t.capacity() >= target_rows)
                return;
            auto grown = lfs::core::Tensor::zeros_direct(shape, target_rows, t.device(), t.dtype());
            if (t.numel() > 0 && t.data_ptr() && grown.data_ptr()) {
                grown.copy_(t);
                lfs::core::TensorCompletion completion;
                completion.include(grown);
                completion.wait();
            }
            if (!t.name().empty())
                grown.set_name(t.name());
            t = std::move(grown);
        }

        // A materialized gradient must cover state.size rows: zero_grad and the unfused
        // step index it up to state.size. shN grads are created lazily (3DGUT requests
        // them once SH bands activate), so every site that grows state.size grows them.
        void grow_grad_rows(lfs::core::Tensor& grad, const std::string& name,
                            const size_t old_rows, const size_t new_rows,
                            const size_t capacity_rows) {
            if (!grad.is_valid() || grad.numel() == 0) {
                return;
            }
            const size_t rows = grad.shape()[0];
            LFS_ASSERT_MSG(rows >= old_rows,
                           std::format("AdamOptimizer: {} grad has {} rows but optimizer state "
                                       "already had {} before growing to {}",
                                       name, rows, old_rows, new_rows));
            if (rows >= new_rows) {
                return;
            }
            if (grad.capacity() < new_rows) {
                reserve_tensor_rows(grad, std::max(capacity_rows, new_rows));
            }
            grad.append_zeros(new_rows - rows);
        }

        // The fused backward step takes a group's element count as an int; no backend reads the shN group's.
        int fused_group_elements(const ParamType type, const size_t numel, const std::string_view name) {
            constexpr size_t kMax = static_cast<size_t>(std::numeric_limits<int>::max());
            if (type == ParamType::ShN)
                return 0;
            LFS_ASSERT_MSG(numel <= kMax, std::format("AdamOptimizer: the {} group has {} elements, past the fused "
                                                      "step's 32-bit element count",
                                                      name, numel));
            return static_cast<int>(numel);
        }

        // Device UInt8 [count, 2]: the lazy Adam tag of `step` in every row.
        lfs::core::Tensor lazy_tag_rows(const size_t count, const std::uint32_t step) {
            const std::uint16_t tag = lazy_adam::encode_lazy_step(step);
            auto row = lfs::core::Tensor::empty({size_t{1}, size_t{2}}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
            auto* const bytes = row.ptr<uint8_t>();
            bytes[0] = static_cast<uint8_t>(tag & 0xffu);
            bytes[1] = static_cast<uint8_t>(tag >> 8u);
            return row.gpu().expand(lfs::core::TensorShape({count, size_t{2}})).contiguous();
        }

    } // namespace

    void ensure_joint_bounds_capacity(lfs::core::Tensor& joint_bounds,
                                      const size_t n_prims,
                                      const size_t capacity_prims,
                                      const lfs::core::Device device,
                                      const bool zero_all) {
        using namespace joint_adam;
        const size_t nb = n_bounds_for_prims(n_prims);
        const size_t nb_cap = n_bounds_for_prims(std::max(n_prims, capacity_prims));
        if (nb == 0) {
            joint_bounds = {};
            return;
        }
        lfs::core::alloc_counter::ScopedSite site("joint_bounds");
        if (joint_bounds.is_valid() && joint_bounds.ndim() == 2 &&
            joint_bounds.capacity() >= nb) {
            const size_t cur = joint_bounds.shape()[0];
            if (cur < nb) {
                joint_bounds.append_zeros(nb - cur);
            }
            if (zero_all) {
                joint_bounds.zero_();
            }
            return;
        }
        // Fresh allocation with headroom. Preserve prior block bounds when growing
        // (unless compact zero-init).
        lfs::core::Tensor new_bounds;
        const lfs::core::TensorShape shape({nb, size_t{4}});
        if (nb_cap > nb && nb_cap > 0) {
            new_bounds = lfs::core::Tensor::zeros_direct(shape, nb_cap, device);
        } else {
            new_bounds = lfs::core::Tensor::zeros(shape, device);
        }
        if (!zero_all && joint_bounds.is_valid() && joint_bounds.numel() > 0) {
            // Retain the prior bounds tensor until its copied prefix is complete.
            const size_t copy_n = std::min(joint_bounds.numel(), new_bounds.numel());
            auto old_bounds = std::move(joint_bounds);
            new_bounds.flatten().slice(0, 0, copy_n).copy_(old_bounds.flatten().slice(0, 0, copy_n));
            lfs::core::TensorCompletion completion;
            completion.include(new_bounds);
            completion.wait();
            joint_bounds = std::move(new_bounds);
            // old_bounds destroyed after sync
        } else {
            joint_bounds = std::move(new_bounds);
        }
    }

    uint64_t AdamOptimizer::slow_path_grow_count() noexcept {
        return g_adam_slow_path_grow_count.load(std::memory_order_relaxed);
    }

    void AdamOptimizer::reset_slow_path_grow_count() noexcept {
        g_adam_slow_path_grow_count.store(0, std::memory_order_relaxed);
    }

    void AdamOptimizer::note_slow_path_grow(const char* site, const std::string& name) {
        const uint64_t n = g_adam_slow_path_grow_count.fetch_add(1, std::memory_order_relaxed) + 1;
        LOG_WARN("AdamOptimizer slow-path grow #{} at {} for '{}' — capacity was insufficient; "
                 "will re-reserve after this grow to restore the capacity invariant",
                 n, site, name);
    }

    void AdamOptimizer::raise_vram_growth_reserve(const size_t bytes) {
        const size_t reserve = vram_growth_reserve_.fetch_add(bytes, std::memory_order_relaxed) + bytes;
        LOG_WARN("Training ran out of VRAM; densification now keeps {} MiB more free", reserve >> 20);
    }
    AdamOptimizer::AdamOptimizer(lfs::core::SplatData& splat_data, const AdamConfig& config)
        : config_(config),
          splat_data_(splat_data),
          ops_(training_ops(lfs::core::default_gpu_backend()).adam) {
        sync_param_lr_cache();
    }

    void AdamOptimizer::sync_param_lr_cache() noexcept {
        param_lr_values_.fill(0.0);
        param_lr_set_.fill(false);
        for (const auto type : all_param_types()) {
            const auto it = config_.param_lrs.find(param_name(type));
            if (it != config_.param_lrs.end()) {
                const size_t idx = param_index(type);
                param_lr_values_[idx] = it->second;
                param_lr_set_[idx] = true;
            }
        }
    }

    const lfs::gpu_ops::AdamOps& AdamOptimizer::adam_ops() const {
        if (ops_ == nullptr) [[unlikely]] {
            throw std::runtime_error(
                unavailable_training_family(lfs::core::default_gpu_backend(), Family::Adam)
                    .value_or("Adam training ops are unavailable"));
        }
        return *ops_;
    }

    lfs::gpu_ops::AdamHyper AdamOptimizer::adam_hyper() const {
        return {
            .beta1 = static_cast<float>(config_.beta1),
            .beta2 = static_cast<float>(config_.beta2),
            .eps = static_cast<float>(config_.eps),
        };
    }

    lfs::gpu_ops::AdamModifiers AdamOptimizer::adam_modifiers() const {
        return {
            .frozen_lr_scale = frozen_lr_scale_,
            .cropbox_lr_scale = cropbox_lr_scale_,

            .screen_share_limit = screen_share_limit_,
            .screen_share_penalty = screen_share_penalty_,
            .mean_step_median_extent = mean_step_median_extent_,
        };
    }

    void AdamOptimizer::set_frozen_mask(lfs::core::Tensor mask) {
        if (mask.is_valid()) {
            if (mask.dtype() != lfs::core::DataType::Bool || mask.ndim() != 1) {
                throw std::runtime_error("AdamOptimizer frozen mask must be a 1D bool tensor");
            }
            if (mask.device() != lfs::core::Device::GPU) {
                mask = mask.gpu();
            }
            if (!mask.is_contiguous()) {
                mask = mask.contiguous();
            }
            mask.set_name("adam.frozen_mask");
        }
        frozen_mask_ = std::move(mask);
    }

    void AdamOptimizer::set_frozen_lr_scale(const float scale) {
        if (!std::isfinite(scale) || scale < 0.0f || scale > 1.0f) {
            throw std::runtime_error("AdamOptimizer frozen LR scale must be within [0, 1]");
        }
        frozen_lr_scale_ = scale;
    }

    void AdamOptimizer::set_crop_damping_mask(lfs::core::Tensor mask) {
        if (mask.is_valid()) {
            LFS_ASSERT_MSG(
                mask.dtype() == lfs::core::DataType::Bool && mask.ndim() == 1,
                "AdamOptimizer crop damping mask must be a 1D bool tensor");
            LFS_ASSERT_MSG(
                mask.numel() == static_cast<size_t>(splat_data_.size()),
                "AdamOptimizer crop damping mask must match the model row count");
            if (mask.device() != lfs::core::Device::GPU) {
                mask = mask.gpu();
            }
            if (!mask.is_contiguous()) {
                mask = mask.contiguous();
            }
            mask.set_name("adam.crop_damping_mask");
        }
        crop_damping_mask_ = std::move(mask);
    }

    void AdamOptimizer::set_crop_roi_rows(lfs::core::Tensor rows, const float growth_inside) {
        LFS_ASSERT_MSG(
            std::isfinite(growth_inside) && growth_inside >= 0.0f && growth_inside <= 1.0f,
            "AdamOptimizer crop growth share must be finite and within [0, 1]");
        if (rows.is_valid()) {
            LFS_ASSERT_MSG(
                rows.dtype() == lfs::core::DataType::Bool && rows.ndim() == 1,
                "AdamOptimizer crop ROI rows must be a 1D bool tensor");
            if (rows.device() != lfs::core::Device::GPU)
                rows = rows.to(lfs::core::Device::GPU);
            if (!rows.is_contiguous())
                rows = rows.contiguous();
        }
        crop_roi_rows_ = std::move(rows);
        cropbox_growth_inside_ = growth_inside;
    }

    void AdamOptimizer::set_crop_score_mask(lfs::core::Tensor mask) {
        if (mask.is_valid()) {
            LFS_ASSERT_MSG(
                mask.dtype() == lfs::core::DataType::Bool && mask.ndim() == 1,
                "AdamOptimizer crop score mask must be a 1D bool tensor");
            LFS_ASSERT_MSG(
                mask.numel() == static_cast<size_t>(splat_data_.size()),
                "AdamOptimizer crop score mask must match the model row count");
            if (mask.device() != lfs::core::Device::GPU)
                mask = mask.to(lfs::core::Device::GPU);
            if (!mask.is_contiguous())
                mask = mask.contiguous();
        }
        crop_score_mask_ = std::move(mask);
    }

    void AdamOptimizer::set_cropbox_lr_scale(const float scale) {
        LFS_ASSERT_MSG(
            std::isfinite(scale) && scale >= 0.0f && scale <= 1.0f,
            "AdamOptimizer crop box LR scale must be finite and within [0, 1]");
        cropbox_lr_scale_ = scale;
    }

    void AdamOptimizer::set_per_splat_mean_step(const bool enabled, const float median_extent) {
        per_splat_mean_step_ = enabled;
        mean_step_median_extent_ = median_extent;
        if (!enabled) {
            set_mean_step_far_mask({});
        }
    }

    void AdamOptimizer::set_mean_step_far_mask(lfs::core::Tensor mask) {
        if (!mask.is_valid() || mask.numel() == 0) {
            mean_step_far_mask_ = nullptr;
            mean_step_far_mask_n_ = 0;
            mean_step_far_mask_storage_ = {};
            return;
        }
        if (mean_step_far_mask_ != nullptr &&
            mean_step_far_mask_storage_.is_valid() &&
            mask.device() == lfs::core::Device::GPU &&
            mask.dtype() == lfs::core::DataType::Bool &&
            mask.ndim() == 1 &&
            mask.is_contiguous() &&
            mask.ptr<bool>() == mean_step_far_mask_ &&
            mask.numel() == static_cast<size_t>(mean_step_far_mask_n_)) {
            return;
        }
        LFS_ASSERT_MSG(mask.dtype() == lfs::core::DataType::Bool && mask.ndim() == 1,
                       "AdamOptimizer mean-step far mask must be a 1D bool tensor");
        LFS_ASSERT_MSG(mask.numel() <= static_cast<size_t>(std::numeric_limits<int>::max()),
                       "AdamOptimizer mean-step far mask exceeds the supported row count");
        // Retain owned, contiguous device storage for the raw mask pointer.
        auto uploaded = mask.device() == lfs::core::Device::GPU ? mask : mask.gpu();
        auto storage = uploaded.is_contiguous() && uploaded.owns_memory()
                           ? uploaded
                           : uploaded.clone();
        const auto* pointer = storage.ptr<bool>();
        // A raw pointer alone cannot keep a replaced strategy tensor alive.
        mean_step_far_mask_storage_ = std::move(storage);
        mean_step_far_mask_ = pointer;
        mean_step_far_mask_n_ = static_cast<int>(mean_step_far_mask_storage_.numel());
    }

    void AdamOptimizer::validate_mean_step_far_mask() {
        const auto& means = splat_data_.means();
        const size_t n = means.is_valid() && means.ndim() > 0 ? means.shape()[0] : 0;
        if (mean_step_far_mask_ != nullptr &&
            (mean_step_far_mask_n_ < 0 || static_cast<size_t>(mean_step_far_mask_n_) != n)) {
            LOG_WARN("AdamOptimizer: mean_step_far_mask row-count mismatch (mask={}, means={}); "
                     "ignoring binding until the strategy republishes it",
                     mean_step_far_mask_n_, n);
            set_mean_step_far_mask({});
        }
    }

    void AdamOptimizer::set_ray_depth(lfs::core::Tensor state, const float lr) {
        if (!state.is_valid() || state.numel() == 0 || !(lr > 0.0f)) {
            ray_depth_state_ = {};
            ray_depth_lr_ = 0.0f;
            return;
        }
        if (ray_depth_state_.is_valid() &&
            state.device() == lfs::core::Device::GPU &&
            state.dtype() == lfs::core::DataType::Float32 &&
            state.ndim() == 2 &&
            state.is_contiguous() &&
            state.data_ptr() == ray_depth_state_.data_ptr() &&
            state.shape() == ray_depth_state_.shape()) {
            ray_depth_lr_ = lr;
            return;
        }
        LFS_ASSERT_MSG(state.device() == lfs::core::Device::GPU &&
                           state.dtype() == lfs::core::DataType::Float32 && state.ndim() == 2 &&
                           state.shape()[1] == static_cast<size_t>(ray_depth::kStateStride) &&
                           state.is_contiguous(),
                       "AdamOptimizer ray-depth state must be contiguous GPU float32 [N, 6]");
        ray_depth_state_ = std::move(state);
        ray_depth_lr_ = lr;
    }

    void AdamOptimizer::set_ray_depth_view(const lfs::core::Tensor& camera_position, const float far_limit) noexcept {
        ray_depth_camera_ = camera_position;
        ray_depth_far_limit_ = far_limit;
    }

    bool AdamOptimizer::ray_depth_bound() {
        if (!ray_depth_state_.is_valid())
            return false;
        const auto& means = splat_data_.means();
        const size_t n = means.is_valid() && means.ndim() > 0 ? means.shape()[0] : 0;
        if (ray_depth_state_.shape()[0] != n) {
            LOG_WARN("AdamOptimizer: ray-depth rows ({}) do not match the splats ({}); "
                     "skipping the coordinate until the strategy republishes them",
                     ray_depth_state_.shape()[0], n);
            set_ray_depth({}, 0.0f);
            return false;
        }
        return n > 0;
    }

    void AdamOptimizer::set_screen_share_cap(const float* max_share, const int n,
                                             const float limit, const float penalty) {
        screen_share_max_ = max_share;
        screen_share_n_ = max_share != nullptr ? n : 0;
        screen_share_limit_ = limit;
        screen_share_penalty_ = penalty;
        refresh_screen_share_buffer();
    }

    void AdamOptimizer::refresh_screen_share_buffer() {
        if (!(screen_share_limit_ > 0.0f && screen_share_limit_ < 1.0f) ||
            !splat_data_._max_screen_share.is_valid() ||
            splat_data_._max_screen_share.numel() == 0) {
            screen_share_max_ = nullptr;
            screen_share_n_ = 0;
            return;
        }
        screen_share_max_ = splat_data_._max_screen_share.ptr<float>();
        screen_share_n_ = static_cast<int>(splat_data_._max_screen_share.numel());
    }

    void AdamOptimizer::step(const int iteration, const bool apply_sh_warmup) {
        LFS_TRACE("kernel.adam.step");
        validate_mean_step_far_mask();
        refresh_screen_share_buffer();
        const auto ray_depth_camera = std::exchange(ray_depth_camera_, {});
        const bool ray_depth_skipped = std::exchange(ray_depth_skip_, false);
        armed_shN_iteration_ = -1;
        pending_shN_iteration_ = -1;
        if (fused_step_iteration_ == iteration) {
            zeroed_grad_mask_ = ALL_GROUPS_ZEROED;
            return;
        }
        zeroed_grad_mask_ = 0u;

        // Closed-form lazy 16-bit joint Adam for Sh0 + Rotation once second-moment
        // bias correction has flattened and iteration advances sequentially.
        constexpr int64_t kMinLazyGeomStep = 2000;
        const std::uint32_t cur_step = iteration > 0 ? static_cast<std::uint32_t>(iteration) : 0u;
        const auto* sh0_state_pre = get_state(ParamType::Sh0);
        const auto* rot_state_pre = get_state(ParamType::Rotation);
        const auto& sh0_param_pre = get_param(ParamType::Sh0);
        const auto& rot_param_pre = get_param(ParamType::Rotation);
        const bool can_lazy_geom =
            adam_ops().lazy &&
            iteration > 0 &&
            cur_step == last_geom_committed_step_ + 1u &&
            (!geom_last_step_.is_valid() || lazy_geom_standalone_) &&
            !is_fixed(ParamType::Rotation) &&
            sh0_param_pre.is_valid() && sh0_param_pre.numel() > 0 &&
            rot_param_pre.is_valid() && rot_param_pre.numel() > 0 &&
            sh0_param_pre.shape()[0] == rot_param_pre.shape()[0] &&
            sh0_state_pre != nullptr && rot_state_pre != nullptr &&
            sh0_state_pre->is_joint() && sh0_state_pre->joint_bits == 16 &&
            rot_state_pre->is_joint() && rot_state_pre->joint_bits == 16 &&
            sh0_state_pre->step_count >= kMinLazyGeomStep &&
            rot_state_pre->step_count >= kMinLazyGeomStep &&
            sh0_state_pre->grad.is_valid() && sh0_state_pre->grad.numel() > 0 &&
            rot_state_pre->grad.is_valid() && rot_state_pre->grad.numel() > 0 &&
            sh0_state_pre->exp_avg.is_valid() && sh0_state_pre->joint_bounds.is_valid() &&
            rot_state_pre->exp_avg.is_valid() && rot_state_pre->joint_bounds.is_valid();

        if (!can_lazy_geom && lazy_geom_standalone_ && geom_last_step_.is_valid()) {
            if (last_geom_committed_step_ > 0u) {
                flush_lazy_geom_internal(last_geom_committed_step_);
            }
            geom_last_step_ = {};
            lazy_geom_standalone_ = false;
        }

        const lfs::core::TensorExecutionTarget batch_stream = lfs::core::TensorExecutionTarget::current();
        std::uint8_t batch_mask = 0u;
        std::uint8_t lazy_mask = 0u;

        const lfs::gpu_ops::JointStep absent{
            .parameter = absent_,
            .packed = absent_,
            .bounds = absent_,
            .gradient = absent_,
        };
        auto contiguous_step = [&](const ParamType type, std::uint8_t& present) -> lfs::gpu_ops::JointStep {
            auto& param = get_param(type);
            if (!param.is_valid() || param.numel() == 0) {
                return absent;
            }
            const size_t idx = param_index(type);
            if (!states_[idx]) {
                init_state(type, false);
            }
            auto& state = *states_[idx];
            if (!state.grad.is_valid() || state.grad.numel() == 0 ||
                !state.exp_avg.is_valid() || state.exp_avg.numel() == 0 ||
                !state.is_joint() || !state.joint_bounds.is_valid()) {
                return absent;
            }
            auto& param_live = get_param(type);
            const size_t param_size = param_live.shape()[0];
            if (param_size != state.size) {
                throw std::runtime_error("Optimizer state desync: " + param_name(type));
            }
            state.step_count++;
            const double bias_correction1_rcp =
                1.0 / (1.0 - std::pow(config_.beta1, state.step_count));
            const double bias_correction2_sqrt_rcp =
                1.0 / std::sqrt(1.0 - std::pow(config_.beta2, state.step_count));
            const float param_lr = static_cast<float>(get_param_lr(type));
            param_live.sync_to_stream(batch_stream);
            state.exp_avg.sync_to_stream(batch_stream);
            state.joint_bounds.sync_to_stream(batch_stream);
            state.grad.sync_to_stream(batch_stream);
            const size_t feature_dim = param_live.numel() / param_size;
            param_live.set_stream(batch_stream);
            state.exp_avg.set_stream(batch_stream);
            state.joint_bounds.set_stream(batch_stream);
            state.grad.set_stream(batch_stream);
            present |= static_cast<std::uint8_t>(1u << idx);
            return {
                .parameter = param_live,
                .packed = state.exp_avg,
                .bounds = state.joint_bounds,
                .gradient = state.grad,
                .primitives = static_cast<int>(state.size),
                .attributes = static_cast<int>(feature_dim),
                .bits = state.joint_bits,
                .lr = param_lr,
                .bc1_rcp = static_cast<float>(bias_correction1_rcp),
                .bc2_sqrt_rcp = static_cast<float>(bias_correction2_sqrt_rcp),
                .apply_screen_share = type == ParamType::Scaling,
                .apply_mean_step = type == ParamType::Means && per_splat_mean_step_,
            };
        };

        const std::array<lfs::gpu_ops::JointStep, 5> steps{
            contiguous_step(ParamType::Means, batch_mask),
            can_lazy_geom ? absent : contiguous_step(ParamType::Sh0, batch_mask),
            contiguous_step(ParamType::Scaling, batch_mask),
            can_lazy_geom ? absent : contiguous_step(ParamType::Rotation, batch_mask),
            contiguous_step(ParamType::Opacity, batch_mask),
        };
        const std::array<lfs::gpu_ops::JointStep, 2> lazy_steps{
            can_lazy_geom ? contiguous_step(ParamType::Sh0, lazy_mask) : absent,
            can_lazy_geom ? contiguous_step(ParamType::Rotation, lazy_mask) : absent,
        };
        if (batch_mask != 0u || lazy_mask != 0u) {
            if (frozen_mask_.is_valid()) {
                frozen_mask_.sync_to_stream(batch_stream);
            }
            if (crop_damping_mask_.is_valid()) {
                crop_damping_mask_.sync_to_stream(batch_stream);
            }
            const lfs::gpu_ops::AdamMasks masks{
                .frozen = frozen_mask_,
                .crop_damping = crop_damping_mask_,

                .screen_share = screen_share_max_ != nullptr ? splat_data_._max_screen_share : absent_,
                .mean_step_scales = per_splat_mean_step_ ? splat_data_.scaling_raw() : absent_,
                .mean_step_far = mean_step_far_mask_storage_,
            };
            RayDepthStep ray;
            if (!ray_depth_skipped && ray_depth_camera.is_valid() && ray_depth_bound() && steps[0].gradient.is_valid()) {
                // The proposals live only between the halves of this step, so they take no memory in the backward.
                ray = {.state = ray_depth_state_, .means = splat_data_.means_raw(), .scales = splat_data_.scaling_raw(), .rotations = splat_data_.rotation_raw(), .gradient = steps[0].gradient, .camera = ray_depth_camera, .proposals = lfs::core::Tensor::empty({ray_depth_state_.size(0)}, lfs::core::Device::GPU), .frozen = frozen_mask_, .crop = crop_damping_mask_, .far_mask = per_splat_mean_step_ ? mean_step_far_mask_storage_ : absent_, .lr = ray_depth_lr_, .mean_lr = float(get_param_lr(ParamType::Means)), .far_limit = ray_depth_far_limit_, .frozen_scale = frozen_lr_scale_, .crop_scale = cropbox_lr_scale_, .median_extent = mean_step_median_extent_};
                ray_depth_propose(ray);
            }
            const std::uint8_t geom_mask = static_cast<std::uint8_t>(
                (1u << param_index(ParamType::Sh0)) | (1u << param_index(ParamType::Rotation)));
            if (batch_mask != 0u) {
                adam_ops().step_batch(steps, masks, adam_hyper(), adam_modifiers());
                if (adam_ops().clears_gradients) {
                    zeroed_grad_mask_ |= batch_mask;
                }
            }
            if (lazy_mask == geom_mask) {
                ensure_lazy_step_buffer(geom_last_step_, static_cast<size_t>(lazy_steps[0].primitives),
                                        last_geom_committed_step_, batch_stream);
                adam_ops().step_lazy(
                    lazy_steps[0], lazy_steps[1],
                    {.last_step = geom_last_step_, .current_step = cur_step},
                    masks, adam_hyper(), adam_modifiers());
                geom_last_step_.set_stream(batch_stream);
                zeroed_grad_mask_ |= geom_mask;
                last_geom_committed_step_ = cur_step;
                lazy_geom_standalone_ = true;
                rows_unsettled_ = true;
            } else if ((batch_mask & geom_mask) == geom_mask && iteration > 0) {
                last_geom_committed_step_ = cur_step;
            }
            if (ray.state.is_valid())
                ray_depth_commit(ray);
            last_execution_target_ = batch_stream;
        }
        // A gradient written after the backward already took this step still gets its own.
        if (fused_shN_iteration_ != iteration || shN_grad_dirty_) {
            step_shN(iteration, apply_sh_warmup);
        } else {
            zeroed_grad_mask_ |= static_cast<std::uint8_t>(1u << param_index(ParamType::ShN));
        }
    }

    size_t AdamOptimizer::compute_state_growth(ParamType type, size_t n_new) const {
        if (type != ParamType::ShN)
            return n_new;
        const auto layout_rest = static_cast<uint32_t>(splat_data_.max_sh_coeffs_rest());
        if (layout_rest == 0)
            return 0;
        const size_t n_old = static_cast<size_t>(splat_data_.size());
        // splat_data_.size() reflects the post-growth N at this point; the caller already
        // resized the SplatData. So n_old here is the new total, and the old N was n_old - n_new.
        if (n_old < n_new)
            return lfs::core::sh_swizzled_float_count(n_old, layout_rest);
        const size_t prev = n_old - n_new;
        return lfs::core::sh_swizzled_float_count(n_old, layout_rest) -
               lfs::core::sh_swizzled_float_count(prev, layout_rest);
    }

    void AdamOptimizer::allocate_gradients() {
        allocate_gradients(config_.initial_capacity);
    }

    void AdamOptimizer::allocate_gradients(const size_t capacity) {
        size_t allocated_groups = 0;
        for (const auto type : all_param_types()) {
            auto& param = get_param(type);
            const size_t idx = param_index(type);
            const auto name = param_name(type);
            if (is_fixed(type)) {
                states_[idx].reset();
                continue;
            }
            if (!states_[idx]) {
                states_[idx] = std::make_unique<AdamParamState>();
            }
            auto& state = *states_[idx];

            if (!param.is_valid()) {
                state = AdamParamState{};
                continue;
            }

            const size_t param_size = param.shape()[0];
            const auto layout_rest =
                static_cast<uint32_t>(splat_data_.max_sh_coeffs_rest());
            if (type == ParamType::ShN && layout_rest == 0) {
                state = AdamParamState{};
                state.size = 0;
                LOG_INFO("AdamOptimizer: no SH-rest optimizer state for max SH degree 0");
                continue;
            }

            // moments always track the float4-swizzle layout. Under q16, param.shape()[0]
            // is the pad-dropped u16 cell count (45/prim for SH3), not the float cell count
            // (48/prim). Never seed state.size / moment tensors from the u16 shape.
            const size_t logical_size =
                (type == ParamType::ShN)
                    ? lfs::core::sh_swizzled_float_count(
                          static_cast<size_t>(splat_data_.size()), layout_rest)
                    : param_size;
            const size_t effective_capacity =
                (type == ParamType::ShN)
                    ? lfs::core::sh_swizzled_float_count(capacity, layout_rest)
                    : capacity;
            const size_t alloc_cap = std::max(effective_capacity, logical_size);

            // Force the direct/reserved allocator for shN so capacity is recorded even when
            // N already fits in the current swizzled block. Without this, the fast path in
            // extend_state_for_new_params trips on capacity()==0.
            const size_t prim_capacity = (type == ParamType::ShN)
                                             ? std::max(capacity, static_cast<size_t>(splat_data_.size()))
                                             : alloc_cap;
            alloc_quantized_state(type, state, param, alloc_cap, prim_capacity);
            state.exp_avg.set_name("adam." + name + ".exp_avg");
            state.grad = {};
            state.capacity = alloc_cap;
            state.size = logical_size;
            state.step_count = 0;
            ++allocated_groups;
            LOG_DEBUG("allocate_gradients({}): cap={}", name, state.capacity);
        }
        zeroed_grad_mask_ = 0u;
        shN_grad_dirty_ = false;
        LOG_DEBUG("Allocated gradients for {} parameter groups", allocated_groups);
    }

    void AdamOptimizer::zero_grad(int /*iteration*/) {
        const std::uint8_t already_zeroed = std::exchange(zeroed_grad_mask_, static_cast<std::uint8_t>(0u));
        armed_shN_iteration_ = -1;
        pending_shN_iteration_ = -1;
        shN_grad_dirty_ = false;
        if (already_zeroed == ALL_GROUPS_ZEROED) {
            return;
        }
        for (const auto type : all_param_types()) {
            const size_t idx = param_index(type);
            if ((already_zeroed & static_cast<std::uint8_t>(1u << idx)) != 0u) {
                continue;
            }
            auto* state_ptr = states_[idx].get();
            if (state_ptr == nullptr) {
                continue;
            }
            auto& state = *state_ptr;
            if (state.grad.is_valid() && state.grad.numel() > 0) {
                LFS_ASSERT_MSG(state.size <= state.grad.shape()[0],
                               std::format("AdamOptimizer::zero_grad: {} optimizer state has {} rows "
                                           "but its grad buffer only {}",
                                           param_name(type), state.size, state.grad.shape()[0]));
                const size_t elements =
                    state.size * (state.grad.numel() / state.grad.shape()[0]);
                if (elements > 0) {
                    const auto stream = lfs::core::TensorExecutionTarget::current();
                    state.grad.sync_to_stream(stream);
                    state.grad.set_stream(stream);
                    state.grad.flatten().slice(0, 0, elements).fill_(0.0f, stream);
                }
            }
        }
    }

    lfs::core::Tensor& AdamOptimizer::get_param(ParamType type) {
        switch (type) {
        case ParamType::Means: return splat_data_.means();
        case ParamType::Sh0: return splat_data_.sh0();
        case ParamType::ShN: return splat_data_.shN();
        case ParamType::Scaling: return splat_data_.scaling_raw();
        case ParamType::Rotation: return splat_data_.rotation_raw();
        case ParamType::Opacity: return splat_data_.opacity_raw();
        }
        throw std::runtime_error("Invalid ParamType");
    }

    lfs::core::Tensor& AdamOptimizer::get_grad(ParamType type) {
        const size_t idx = param_index(type);
        if (!states_[idx]) {
            init_state(type, false);
        }
        ensure_grad(type);
        zeroed_grad_mask_ &= static_cast<std::uint8_t>(~(1u << idx));
        if (type == ParamType::ShN) {
            shN_grad_dirty_ = true;
        }
        return states_[idx]->grad;
    }

    bool AdamOptimizer::begin_fused_shN_step(const lfs::core::SplatData& model, const std::uint32_t sh_degree) {
        const int iteration = std::exchange(armed_shN_iteration_, -1);
        pending_shN_iteration_ = -1;
        if (!adam_ops().lazy) {
            return false;
        }
        // A dirty gradient belongs to an accumulation this backward has to join.
        if (iteration <= 0 || shN_grad_dirty_ || &model != &splat_data_ ||
            iteration == fused_shN_iteration_ || iteration == fused_step_iteration_) {
            return false;
        }
        const auto& param = get_param(ParamType::ShN);
        const auto active_rest = static_cast<std::uint32_t>(splat_data_.active_sh_coeffs_rest());
        if (!param.is_valid() || param.numel() == 0 || active_rest + 1u != (sh_degree + 1u) * (sh_degree + 1u)) {
            return false;
        }
        const size_t idx = param_index(ParamType::ShN);
        if (!states_[idx]) {
            init_state(ParamType::ShN, false);
        }
        const auto& state = *states_[idx];
        if (!state.is_joint() || !state.exp_avg.is_valid() || state.exp_avg.numel() == 0 ||
            state.exp_avg.device() != lfs::core::Device::GPU || !state.joint_bounds.is_valid()) {
            return false;
        }
        pending_shN_iteration_ = iteration;
        return true;
    }

    void AdamOptimizer::step_shN_from_color_grad(const lfs::gpu_ops::ShColorGradient& color) {
        LFS_TRACE("kernel.adam.step_shN_from_color");
        const int iteration = std::exchange(pending_shN_iteration_, -1);
        LFS_ASSERT_MSG(iteration > 0, "step_shN_from_color_grad without begin_fused_shN_step");
        step_shN(iteration, true, &color);
        fused_shN_iteration_ = iteration;
        // Clean here, so an earlier fallback's buffer holds only zeros and can go.
        if (auto* const state = states_[param_index(ParamType::ShN)].get()) {
            state->grad = {};
        }
    }

    std::string AdamOptimizer::param_name(ParamType type) const {
        switch (type) {
        case ParamType::Means: return "means";
        case ParamType::Sh0: return "sh0";
        case ParamType::ShN: return "shN";
        case ParamType::Scaling: return "scaling";
        case ParamType::Rotation: return "rotation";
        case ParamType::Opacity: return "opacity";
        }
        return "unknown";
    }

    // Every param's quantised scale tensor is per-primitive, length = gaussian count, for both
    // contiguous params (shape[0] == N) and swizzled shN (separate 1D moment buffer, scale = N).
    size_t AdamOptimizer::scale_row_count(ParamType /*type*/) const {
        return static_cast<size_t>(splat_data_.size());
    }

    void AdamOptimizer::alloc_quantized_state(ParamType type, AdamParamState& state,
                                              const lfs::core::Tensor& param,
                                              size_t moment_capacity, size_t prim_capacity) {
        using namespace joint_adam;
        const auto& shape = param.shape();
        const size_t prim_rows = scale_row_count(type);
        prim_capacity = std::max(prim_capacity, prim_rows);

        // shN moments are always float4-swizzle cells, never pad-dropped q16 cells.
        const auto layout_rest =
            static_cast<uint32_t>(splat_data_.max_sh_coeffs_rest());
        const size_t shN_float_rows =
            (type == ParamType::ShN)
                ? lfs::core::sh_swizzled_float_count(prim_rows, layout_rest)
                : 0;
        const size_t moment_rows =
            (type == ParamType::ShN) ? shN_float_rows : shape[0];
        moment_capacity = std::max(moment_capacity, moment_rows);

        // Joint (u, log_s) is the only Adam codec.
        // Non-SH: 16-bit (4 B/cell), shape [N, n_attr * 4] uint8.
        // SH: 8-bit (2 B/cell), shape [swizzled_floats * 2] uint8 (1D).
        const int bits = (type == ParamType::ShN) ? 8 : 16;
        const int bpc = bytes_per_cell(bits);
        state.joint_bits = bits;

        lfs::core::TensorShape packed_shape;
        size_t packed_cap_rows = 0;
        if (type == ParamType::ShN) {
            // 1D: one packed cell per swizzled float element (float layout, not q16).
            packed_shape = lfs::core::TensorShape(
                {joint_adam::packed_bytes(shN_float_rows, bits)});
            packed_cap_rows = joint_adam::packed_bytes(moment_capacity, bits);
        } else {
            // Contiguous [N, C] → [N, C * bpc]
            size_t row_elems = 1;
            for (size_t d = 1; d < shape.rank(); ++d)
                row_elems *= shape[d];
            packed_shape = lfs::core::TensorShape({shape[0], row_elems * static_cast<size_t>(bpc)});
            packed_cap_rows = moment_capacity;
        }

        const bool moment_direct = (packed_cap_rows > packed_shape[0]) || type == ParamType::ShN;
        if (moment_direct && packed_cap_rows > 0) {
            state.exp_avg = lfs::core::Tensor::zeros_direct(
                packed_shape, packed_cap_rows, param.device(), lfs::core::DataType::UInt8);
        } else {
            state.exp_avg = lfs::core::Tensor::zeros(
                packed_shape, param.device(), lfs::core::DataType::UInt8);
        }
        // All-zero packed + bounds → free zero moments (no 128 zero-point).

        ensure_joint_bounds_capacity(state.joint_bounds, prim_rows, prim_capacity,
                                     param.device(), /*zero_all=*/false);
    }

    void AdamOptimizer::init_state(ParamType type, bool allocate_grad) {
        auto& param = get_param(type);
        const size_t idx = param_index(type);
        const auto name = param_name(type);

        if (!param.is_valid()) {
            throw std::runtime_error("init_state: " + name + " not valid");
        }
        if (param.ndim() == 0) {
            throw std::runtime_error("init_state: " + name + " has rank 0");
        }

        if (!states_[idx]) {
            states_[idx] = std::make_unique<AdamParamState>();
        }
        auto& state = *states_[idx];
        const size_t param_size = param.shape()[0];
        const auto layout_rest =
            static_cast<uint32_t>(splat_data_.max_sh_coeffs_rest());
        // Moments track float layout even when param is q16 (u16 cells).
        const size_t logical_size =
            (type == ParamType::ShN)
                ? lfs::core::sh_swizzled_float_count(
                      static_cast<size_t>(splat_data_.size()), layout_rest)
                : param_size;
        const size_t initial_cap = type == ParamType::ShN
                                       ? std::max(
                                             logical_size,
                                             lfs::core::sh_swizzled_float_count(
                                                 config_.initial_capacity,
                                                 layout_rest))
                                       : compute_new_capacity(0, param_size);

        if (allocate_grad && (!state.grad.is_valid() || state.grad.numel() == 0)) {
            // Grad for shN is float-layout sized (fused path rarely needs it).
            if (type == ParamType::ShN) {
                const auto gshape = lfs::core::TensorShape({logical_size});
                state.grad = (initial_cap > logical_size)
                                 ? lfs::core::Tensor::zeros_direct(gshape, initial_cap)
                                 : lfs::core::Tensor::zeros(gshape, param.device());
            } else {
                state.grad = (initial_cap > param_size)
                                 ? lfs::core::Tensor::zeros_direct(param.shape(), initial_cap)
                                 : lfs::core::Tensor::zeros(param.shape(), param.device());
            }
        }

        if (is_fixed(type)) {
            state.capacity = std::max(initial_cap, logical_size);
            state.size = logical_size;
            return;
        }
        const size_t prim_capacity = (type == ParamType::ShN)
                                         ? std::max(static_cast<size_t>(splat_data_.size()), config_.initial_capacity)
                                         : std::max(initial_cap, param_size);
        alloc_quantized_state(type, state, param, initial_cap, prim_capacity);
        state.capacity = std::max(initial_cap, logical_size);
        state.size = logical_size;
        state.step_count = 0;
        if (type == ParamType::ShN) {
            const double mib = (2.0 * static_cast<double>(state.capacity) * sizeof(uint8_t) +
                                2.0 * static_cast<double>(prim_capacity) * sizeof(float)) /
                               (1024.0 * 1024.0);
            LOG_INFO("AdamOptimizer: allocated SH-rest optimizer state at max SH degree {} ({:.2f} MiB)",
                     splat_data_.get_max_sh_degree(), mib);
        }
        LOG_DEBUG("Initialized optimizer state for {}: size={}, capacity={}", name, param_size, state.capacity);
    }

    void AdamOptimizer::ensure_grad(ParamType type) {
        auto& param = get_param(type);
        const size_t idx = param_index(type);
        if (!states_[idx]) {
            init_state(type, false);
        }

        auto& state = *states_[idx];
        if (state.grad.is_valid() && state.grad.numel() > 0) {
            return;
        }
        const auto name = param_name(type);
        if (!param.is_valid() || param.ndim() == 0) {
            throw std::runtime_error("ensure_grad: " + name + " param invalid");
        }

        if (type == ParamType::ShN) {
            const auto layout_rest =
                static_cast<uint32_t>(splat_data_.max_sh_coeffs_rest());
            const size_t float_layout = lfs::core::sh_swizzled_float_count(
                static_cast<size_t>(splat_data_.size()), layout_rest);
            const size_t alloc_cap =
                state.capacity > float_layout ? state.capacity : float_layout;
            const auto gshape = lfs::core::TensorShape({float_layout});
            state.grad = (alloc_cap > float_layout)
                             ? lfs::core::Tensor::zeros_direct(gshape, alloc_cap)
                             : lfs::core::Tensor::zeros(gshape, param.device());
            state.grad.set_name("adam." + name + ".grad");
            if (state.size == 0) {
                state.size = float_layout;
            }
            state.capacity = std::max(state.capacity, alloc_cap);
            return;
        }

        const size_t param_size = param.shape()[0];
        const size_t alloc_cap = state.capacity > param_size ? state.capacity : param_size;
        state.grad = (alloc_cap > param_size)
                         ? lfs::core::Tensor::zeros_direct(param.shape(), alloc_cap)
                         : lfs::core::Tensor::zeros(param.shape(), param.device());
        state.grad.set_name("adam." + name + ".grad");
        state.size = param_size;
        state.capacity = std::max(state.capacity, alloc_cap);
    }

    bool AdamOptimizer::shN_value_bounds_bound() const {
        return splat_data_.shN_value_quantized() && splat_data_.shN_value_bounds().is_valid();
    }

    lfs::gpu_ops::ShStepParams AdamOptimizer::sh_step_params(const AdamParamState& state) const {
        const auto layout_rest = static_cast<uint32_t>(splat_data_.max_sh_coeffs_rest());
        const auto active_rest = static_cast<uint32_t>(splat_data_.active_sh_coeffs_rest());
        const double bias_correction1_rcp = 1.0 / (1.0 - std::pow(config_.beta1, state.step_count));
        const double bias_correction2_sqrt_rcp = 1.0 / std::sqrt(1.0 - std::pow(config_.beta2, state.step_count));
        const bool q16 = shN_value_bounds_bound();
        return {
            .primitives = static_cast<int>(splat_data_.size()),
            .layout_slots = static_cast<int>(lfs::core::sh_float4_slots_for_rest(layout_rest)),
            .active_bases = static_cast<int>(active_rest + 1u),
            .value_bits = q16 || splat_data_.shN_ieee_f16() ? 16 : 0,
            .value_cells = q16 ? static_cast<int>(
                                     lfs::core::sh_value_quant::n_value_cells_per_prim(layout_rest))
                               : 0,
            .step_size = static_cast<float>(get_param_lr(ParamType::ShN)) * static_cast<float>(bias_correction1_rcp),
            .bc2_sqrt_rcp = static_cast<float>(bias_correction2_sqrt_rcp),
        };
    }

    void AdamOptimizer::step_shN(const int iteration, const bool apply_sh_warmup,
                                 const lfs::gpu_ops::ShColorGradient* const color) {
        auto& param = get_param(ParamType::ShN);
        if (!param.is_valid() || param.numel() == 0) {
            return;
        }
        if ((apply_sh_warmup && config_.sh_warmup && iteration <= SH_WARMUP_ITERATIONS) || splat_data_.active_sh_coeffs_rest() == 0) {
            return;
        }

        const size_t idx = param_index(ParamType::ShN);
        if (!states_[idx]) {
            init_state(ParamType::ShN, false);
        }

        auto& state = *states_[idx];
        const bool has_grad = state.grad.is_valid() && state.grad.numel() > 0;
        if ((!has_grad && color == nullptr) ||
            !state.exp_avg.is_valid() || state.exp_avg.numel() == 0) {
            return;
        }

        state.step_count++;

        auto& param_live = get_param(ParamType::ShN);

        const lfs::core::TensorExecutionTarget execution_stream = lfs::core::TensorExecutionTarget::current();
        param_live.sync_to_stream(execution_stream);
        state.exp_avg.sync_to_stream(execution_stream);
        if (state.joint_bounds.is_valid())
            state.joint_bounds.sync_to_stream(execution_stream);
        if (has_grad)
            state.grad.sync_to_stream(execution_stream);
        if (color != nullptr) {
            color->color_gradient.sync_to_stream(execution_stream);
            color->means.sync_to_stream(execution_stream);
            color->view.sync_to_stream(execution_stream);
        }
        if (frozen_mask_.is_valid()) {
            frozen_mask_.sync_to_stream(execution_stream);
        }
        if (crop_damping_mask_.is_valid()) {
            crop_damping_mask_.sync_to_stream(execution_stream);
        }

        if (!state.is_joint()) {
            throw std::runtime_error(
                "AdamOptimizer::step_shN: non-joint state is unsupported "
                "(joint (u,log_s) is the only Adam codec)");
        }
        if (!state.joint_bounds.is_valid()) {
            throw std::runtime_error("AdamOptimizer::step_shN: joint state missing bounds");
        }
        const auto layout_rest =
            static_cast<uint32_t>(splat_data_.max_sh_coeffs_rest());
        const auto active_rest =
            static_cast<uint32_t>(splat_data_.active_sh_coeffs_rest());
        const size_t n_live = static_cast<size_t>(splat_data_.size());
        const size_t float_layout =
            lfs::core::sh_swizzled_float_count(n_live, layout_rest);
        if (state.size != float_layout) {
            throw std::runtime_error("Optimizer state desync: shN");
        }

        const auto& ops = adam_ops();
        constexpr int64_t kMinLazyShnStep = 64;
        const std::uint32_t cur_step =
            iteration > 0 ? static_cast<std::uint32_t>(iteration) : 0u;
        const bool can_lazy_shn =
            ops.lazy &&
            iteration > 0 &&
            state.step_count >= kMinLazyShnStep &&
            cur_step == last_shn_committed_step_ + 1u &&
            (!lazy_last_step_.is_valid() || lazy_shn_standalone_);

        if (!can_lazy_shn && lazy_shn_standalone_ && lazy_last_step_.is_valid()) {
            if (last_shn_committed_step_ > 0u) {
                flush_lazy_shn_internal(last_shn_committed_step_);
            }
            lazy_last_step_ = {};
            lazy_shn_standalone_ = false;
        }

        const lfs::gpu_ops::ShStepParams params = sh_step_params(state);
        lfs::gpu_ops::LazyRows rows;
        if (can_lazy_shn) {
            ensure_lazy_step_buffer(lazy_last_step_, n_live, last_shn_committed_step_, execution_stream);
            rows = {.last_step = lazy_last_step_, .current_step = cur_step};
            lazy_shn_standalone_ = true;
            rows_unsettled_ = true;
            if ((cur_step & 127u) == 0u) {
                ops.tighten_sh_bounds(state.exp_avg, state.joint_bounds, params.primitives, params.layout_slots);
            }
        }

        const bool q16 = shN_value_bounds_bound();
        auto& value_bounds = q16 ? splat_data_.shN_value_bounds() : absent_;
        if (q16) {
            value_bounds.sync_to_stream(execution_stream);
        }
        const lfs::gpu_ops::AdamMasks masks{
            .frozen = frozen_mask_,
            .crop_damping = crop_damping_mask_,

            .screen_share = absent_,
        };
        if (ops.lazy) {
            ops.step_sh_lazy(param_live, state.exp_avg, state.joint_bounds, value_bounds,
                             color == nullptr ? state.grad : absent_, color, rows,
                             masks, adam_hyper(), adam_modifiers(), params);
        } else {
            LFS_ASSERT_MSG(color == nullptr, "SH-rest step from color gradients needs AdamOps::step_sh_lazy");
            ops.step_sh(param_live, state.exp_avg, state.joint_bounds, value_bounds, state.grad,
                        masks, adam_hyper(), adam_modifiers(), params);
        }
        if (iteration > 0) {
            last_shn_committed_step_ = cur_step;
        }
        if (active_rest == layout_rest && (ops.lazy || ops.clears_gradients)) {
            zeroed_grad_mask_ |= static_cast<std::uint8_t>(1u << idx);
        }
        if (q16) {
            value_bounds.set_stream(execution_stream);
        }
        if (lazy_last_step_.is_valid()) {
            lazy_last_step_.set_stream(execution_stream);
        }
        param_live.set_stream(execution_stream);
        state.exp_avg.set_stream(execution_stream);
        state.joint_bounds.set_stream(execution_stream);
        if (has_grad)
            state.grad.set_stream(execution_stream);
        last_execution_target_ = execution_stream;
    }

    void AdamOptimizer::flush_lazy_geom_internal(const std::uint32_t target_step) {
        if (target_step == 0u || !geom_last_step_.is_valid() || geom_last_step_.numel() == 0)
            return;
        auto* sh0_state = get_state_mutable(ParamType::Sh0);
        auto* rot_state = get_state_mutable(ParamType::Rotation);
        if (!sh0_state || !rot_state ||
            !sh0_state->is_joint() || !rot_state->is_joint() ||
            sh0_state->joint_bits != 16 || rot_state->joint_bits != 16 ||
            !sh0_state->exp_avg.is_valid() || !sh0_state->joint_bounds.is_valid() ||
            !rot_state->exp_avg.is_valid() || !rot_state->joint_bounds.is_valid() ||
            sh0_state->step_count <= 0 || rot_state->step_count <= 0) {
            return;
        }
        auto& sh0_param = get_param(ParamType::Sh0);
        auto& rot_param = get_param(ParamType::Rotation);
        const size_t n_live = static_cast<size_t>(splat_data_.size());
        if (n_live == 0 || !sh0_param.is_valid() || !rot_param.is_valid() ||
            sh0_param.shape()[0] != n_live || rot_param.shape()[0] != n_live ||
            sh0_state->size != n_live || rot_state->size != n_live) {
            return;
        }
        const lfs::core::TensorExecutionTarget target = lfs::core::TensorExecutionTarget::current();
        for (const auto* tensor : {&frozen_mask_, &crop_damping_mask_}) {
            if (tensor->is_valid())
                tensor->sync_to_stream(target);
        }
        const auto settle_step = [&](const ParamType type, lfs::core::Tensor& param, AdamParamState& state) {
            for (auto* const tensor : {&param, &state.exp_avg, &state.joint_bounds}) {
                tensor->sync_to_stream(target);
                tensor->set_stream(target);
            }
            return lfs::gpu_ops::JointStep{
                .parameter = param,
                .packed = state.exp_avg,
                .bounds = state.joint_bounds,
                .gradient = absent_,
                .primitives = static_cast<int>(n_live),
                .attributes = static_cast<int>(param.numel() / n_live),
                .bits = state.joint_bits,
                .lr = static_cast<float>(get_param_lr(type)),
                .bc1_rcp = static_cast<float>(1.0 / (1.0 - std::pow(config_.beta1, state.step_count))),
                .bc2_sqrt_rcp = static_cast<float>(1.0 / std::sqrt(1.0 - std::pow(config_.beta2, state.step_count))),
            };
        };
        geom_last_step_.sync_to_stream(target);
        adam_ops().settle(
            settle_step(ParamType::Sh0, sh0_param, *sh0_state),
            settle_step(ParamType::Rotation, rot_param, *rot_state),
            {.last_step = geom_last_step_, .current_step = target_step},
            {.frozen = frozen_mask_, .crop_damping = crop_damping_mask_, .screen_share = absent_},
            adam_hyper(), adam_modifiers());
        geom_last_step_.set_stream(target);
        last_execution_target_ = target;
    }

    void AdamOptimizer::flush_lazy_shn_internal(const std::uint32_t target_step) {
        if (target_step == 0u || !lazy_last_step_.is_valid() || lazy_last_step_.numel() == 0)
            return;
        auto* shn_state = get_state_mutable(ParamType::ShN);
        auto& shn_param = get_param(ParamType::ShN);
        if (splat_data_.size() == 0 || splat_data_.max_sh_coeffs_rest() == 0 ||
            splat_data_.active_sh_coeffs_rest() == 0 || !shn_state ||
            !shn_state->is_joint() || shn_state->step_count <= 0 ||
            !shn_param.is_valid() || shn_param.numel() == 0 ||
            !shn_state->exp_avg.is_valid() || !shn_state->joint_bounds.is_valid()) {
            return;
        }
        const lfs::core::TensorExecutionTarget target = lfs::core::TensorExecutionTarget::current();
        for (const auto* tensor : {&frozen_mask_, &crop_damping_mask_}) {
            if (tensor->is_valid())
                tensor->sync_to_stream(target);
        }
        auto& value_bounds = shN_value_bounds_bound() ? splat_data_.shN_value_bounds() : absent_;
        std::array<lfs::core::Tensor*, 5> written{
            &shn_param, &shn_state->exp_avg, &shn_state->joint_bounds, &value_bounds, &lazy_last_step_};
        for (const auto* tensor : written) {
            if (tensor->is_valid())
                tensor->sync_to_stream(target);
        }
        adam_ops().settle_sh(
            shn_param, shn_state->exp_avg, shn_state->joint_bounds, value_bounds,
            {.last_step = lazy_last_step_, .current_step = target_step},
            {.frozen = frozen_mask_, .crop_damping = crop_damping_mask_, .screen_share = absent_},
            adam_hyper(), adam_modifiers(), sh_step_params(*shn_state));
        for (auto* tensor : written) {
            if (tensor->is_valid())
                tensor->set_stream(target);
        }
        last_execution_target_ = target;
    }

    void AdamOptimizer::flush_lazy_adam() {
        if (splat_data_.size() == 0)
            return;
        // Only flush lazy buffers owned by standalone Adam (leaving FastGS-owned
        // lazy state to fast_settle_lazy_adam).
        const bool has_shn = lazy_shn_standalone_ &&
                             lazy_last_step_.is_valid() && lazy_last_step_.numel() > 0 &&
                             last_shn_committed_step_ > 0u;
        const bool has_geom = lazy_geom_standalone_ &&
                              geom_last_step_.is_valid() && geom_last_step_.numel() > 0 &&
                              last_geom_committed_step_ > 0u;
        if (!has_shn && !has_geom)
            return;

        if (has_geom) {
            flush_lazy_geom_internal(last_geom_committed_step_);
        }
        if (has_shn) {
            flush_lazy_shn_internal(last_shn_committed_step_);
        }
        mark_rows_settled();
    }

    void AdamOptimizer::ensure_lazy_step_buffer(
        lfs::core::Tensor& buf,
        const size_t n_live,
        const std::uint32_t init_committed_step,
        const lfs::core::TensorExecutionTarget target) {
        if (n_live == 0)
            return;
        const bool usable = buf.is_valid() && buf.ndim() == 2 && buf.shape()[1] == 2 &&
                            buf.dtype() == lfs::core::DataType::UInt8 && buf.shape()[0] <= n_live;
        const size_t kept = usable ? buf.shape()[0] : 0;
        if (kept == n_live) {
            buf.sync_to_stream(target);
            return;
        }
        if (!usable || buf.capacity() < n_live) {
            const size_t cap = std::max({lazy_reserved_capacity_, n_live, splat_data_.means().capacity()});
            auto fresh = lfs::core::Tensor::zeros_direct(
                lfs::core::TensorShape({n_live, size_t{2}}), cap,
                lfs::core::Device::GPU, lfs::core::DataType::UInt8);
            if (kept > 0) {
                fresh.slice(0, 0, kept).copy_(buf);
                lfs::core::TensorCompletion completion;
                completion.include(fresh);
                completion.wait();
            }
            buf = std::move(fresh);
        } else {
            buf.append_zeros(n_live - kept);
        }
        // New rows start as brought up to the last committed step.
        buf.slice(0, kept, n_live).copy_(lazy_tag_rows(n_live - kept, init_committed_step));
        buf.sync_to_stream(target);
        buf.set_stream(target);
    }

    lfs::gpu_ops::BackwardAdam AdamOptimizer::prepare_fastgs_fused_adam(
        const int iteration,
        const lfs::core::TensorExecutionTarget execution_stream) {
        if (has_standalone_lazy_adam()) {
            const lfs::core::TensorExecutionTarget::Scope scope(execution_stream);
            flush_lazy_adam();
            lazy_shn_standalone_ = false;
            lazy_geom_standalone_ = false;
        }
        last_execution_target_ = execution_stream;
        validate_mean_step_far_mask();
        if (mean_step_far_mask_storage_.is_valid()) {
            mean_step_far_mask_storage_.sync_to_stream(execution_stream);
        }
        if (crop_damping_mask_.is_valid()) {
            crop_damping_mask_.sync_to_stream(execution_stream);
        }

        if (frozen_mask_.is_valid()) {
            frozen_mask_.sync_to_stream(execution_stream);
        }
        if (splat_data_._max_screen_share.is_valid()) {
            splat_data_._max_screen_share.sync_to_stream(execution_stream);
        }

        const float beta1 = static_cast<float>(config_.beta1);
        const float beta2 = static_cast<float>(config_.beta2);
        const float eps = static_cast<float>(config_.eps);

        // Scalars only. Tensor references are bound after every group has finished growing.
        struct GroupFields {
            int joint_bits = 0;
            int value_bits = 0;
            int value_cells = 0;
            int primitives = 0;
            int elements = 0;
            int attributes = 0;
            float step_size = 0.f;
            float bc2_sqrt_rcp = 1.f;
            float frozen_lr_scale = 0.f;
            float cropbox_lr_scale = 1.f;
            float screen_share_limit = 0.f;
            float screen_share_penalty = 0.f;
            bool enabled = false;
            bool bind_sh_bounds = false;
        };

        auto prepare_param = [&](ParamType type, const int n_attributes, const bool update_enabled) {
            GroupFields out;
            auto& param = get_param(type);
            if (!param.is_valid() || param.numel() == 0 || n_attributes <= 0) {
                return out;
            }
            if (!update_enabled) {
                return out;
            }

            const size_t idx = param_index(type);
            const auto name = param_name(type);
            if (!states_[idx]) {
                init_state(type, false);
            }
            auto& state = *states_[idx];
            const bool joint_ok = state.is_joint() && state.exp_avg.is_valid() &&
                                  state.joint_bounds.is_valid();
            if (!joint_ok) {
                init_state(type, false);
            }

            // Moments track float4-swizzled cell count even when SH value quant stores
            // pad-dropped u16 params (different numel). After densify grow/relocate/compact
            // or re-encode, heal undersized SH moment bookkeeping + joint_bounds.
            //
            //   HEAL  — moment capacity already covers float_layout(N): advance state.size;
            //           grow joint_bounds logical rows (capacity-first, else realloc bounds).
            //   REBUILD — capacity short: extend_state_for_new_params (growth_factor re-reserve).
            // Moments stay on the float4-swizzle layout; never resize to u16 cell count.
            if (type != ParamType::ShN) {
                if (param.shape()[0] != state.size) {
                    throw std::runtime_error("Optimizer state desync before fused Adam: " + name);
                }
            } else {
                const auto layout_rest =
                    static_cast<uint32_t>(splat_data_.max_sh_coeffs_rest());
                const size_t n_live = static_cast<size_t>(splat_data_.size());
                const size_t float_layout =
                    lfs::core::sh_swizzled_float_count(n_live, layout_rest);
                // q16 param numel ≠ float_layout; only compare state.size to float_layout.
                // state.capacity is float cells; joint exp_avg.capacity is packed bytes
                // (float_cells * bpc) — never compare those units directly.
                const size_t moment_cap_floats = sh_moment_cells(
                    std::max(state.exp_avg.capacity(), state.exp_avg.numel()), state.joint_bits);
                state.capacity = moment_cap_floats;
                if (state.size != float_layout) {
                    if (moment_cap_floats >= float_layout && state.size < float_layout) {
                        // Capacity reserved at max_cap: advance logical size (new slots
                        // already zero-initialized under joint bounds when pre-allocated).
                        state.exp_avg.commit_rows(
                            joint_adam::packed_bytes(float_layout, state.joint_bits));
                        grow_grad_rows(state.grad, name, state.size, float_layout, moment_cap_floats);
                        state.size = float_layout;
                    } else if (state.size < float_layout) {
                        // Pad-aware: derive n_new from prim count, not float/N (pad jumps).
                        const size_t floats_per_approx =
                            n_live > 0 ? (float_layout + n_live - 1) / n_live : 0;
                        const size_t n_prev =
                            floats_per_approx > 0 ? state.size / floats_per_approx : 0;
                        // Prefer exact pad inverse via binary search free: use means size
                        // delta if means grew; else extend by remaining prims.
                        size_t n_new = n_live > n_prev ? n_live - n_prev : 0;
                        if (n_new == 0 && float_layout > state.size) {
                            // Fallback: at least one prim of growth.
                            n_new = 1;
                        }
                        if (n_new > 0) {
                            extend_state_for_new_params(type, n_new);
                        }
                        if (state.size != float_layout) {
                            // Last resort: force size when capacity allows after extend.
                            const size_t cap2 = state.capacity;
                            if (cap2 >= float_layout && state.size < float_layout) {
                                state.exp_avg.commit_rows(
                                    joint_adam::packed_bytes(float_layout, state.joint_bits));
                                grow_grad_rows(state.grad, name, state.size, float_layout, cap2);
                                state.size = float_layout;
                            }
                        }
                        if (state.size != float_layout) {
                            throw std::runtime_error(
                                "Optimizer state desync before fused Adam: " + name +
                                " param_n=" + std::to_string(param.numel()) +
                                " state=" + std::to_string(state.size) +
                                " float_layout=" + std::to_string(float_layout));
                        }
                    } else if (state.size > float_layout) {
                        // Compact path should rebuild; tolerate oversize (use live N).
                        state.size = float_layout;
                    }
                }
                // joint_bounds must cover ceil(N/256) blocks; capacity tracks max_cap.
                if (state.is_joint() && n_live > 0) {
                    const size_t nb = joint_adam::n_bounds_for_prims(n_live);
                    const size_t prim_cap = std::max(
                        n_live,
                        sh_cell_primitives(state.capacity, layout_rest));
                    const size_t nb_cap = std::max(nb, joint_adam::n_bounds_for_prims(prim_cap));
                    const size_t cur_nb =
                        state.joint_bounds.is_valid() && state.joint_bounds.ndim() >= 1
                            ? state.joint_bounds.shape()[0]
                            : 0;
                    const size_t cur_cap =
                        state.joint_bounds.is_valid() ? state.joint_bounds.capacity() : 0;
                    if (!state.joint_bounds.is_valid() || cur_nb < nb || cur_cap < nb_cap) {
                        if (state.joint_bounds.is_valid() && cur_cap >= nb_cap && cur_nb < nb) {
                            state.joint_bounds.append_zeros(nb - cur_nb);
                        } else {
                            auto new_bounds = lfs::core::Tensor::zeros_direct(
                                lfs::core::TensorShape({nb, size_t{4}}), nb_cap, param.device());
                            if (state.joint_bounds.is_valid() && state.joint_bounds.numel() > 0) {
                                const size_t copy_n = std::min(state.joint_bounds.numel(),
                                                               new_bounds.numel());
                                auto old_jb = std::move(state.joint_bounds);
                                new_bounds.flatten().slice(0, 0, copy_n).copy_(old_jb.flatten().slice(0, 0, copy_n));
                                lfs::core::TensorCompletion completion;
                                completion.include(new_bounds);
                                completion.wait();
                                state.joint_bounds = std::move(new_bounds);
                            } else {
                                state.joint_bounds = std::move(new_bounds);
                            }
                        }
                    }
                }
            }

            param.set_stream(execution_stream);
            state.exp_avg.set_stream(execution_stream);
            state.joint_bounds.set_stream(execution_stream);

            const auto next_step = state.step_count + 1;
            const double bias_correction1_rcp = 1.0 / (1.0 - std::pow(config_.beta1, next_step));
            const double bias_correction2_sqrt_rcp = 1.0 / std::sqrt(1.0 - std::pow(config_.beta2, next_step));

            // Generation-checked when exportable-backed. Poisoned storage still
            // throws here, before later groups allocate. The fused step re-resolves.
            (void)lfs::core::resolve_exportable_device_ptr(param);
            out.primitives = static_cast<int>(splat_data_.size());
            out.joint_bits = state.joint_bits;
            out.frozen_lr_scale = frozen_lr_scale_;
            out.cropbox_lr_scale = cropbox_lr_scale_;
            out.elements = fused_group_elements(type, param.numel(), name);
            out.attributes = n_attributes;
            out.step_size = static_cast<float>(get_param_lr(type) * bias_correction1_rcp);
            out.bc2_sqrt_rcp = static_cast<float>(bias_correction2_sqrt_rcp);
            out.enabled = true;
            return out;
        };

        GroupFields means = prepare_param(ParamType::Means, 3, !is_fixed(ParamType::Means));
        GroupFields sh0 = prepare_param(ParamType::Sh0, 3, true);
        // shN is laid out in swizzled float4 order (vksplat shAt). The fused-backward kernel
        // indexes it via shAt(p, k) float4-slot reads/writes, not via
        // primitive_idx*n_attributes+offset, so n_attributes is informational only.
        const auto active_rest = static_cast<uint32_t>(splat_data_.active_sh_coeffs_rest());
        const auto layout_rest = static_cast<uint32_t>(splat_data_.max_sh_coeffs_rest());
        GroupFields shN = prepare_param(ParamType::ShN,
                                        static_cast<int>(lfs::core::sh_float4_slots_for_rest(layout_rest) * 4u),
                                        active_rest > 0 && !(config_.sh_warmup && iteration <= SH_WARMUP_ITERATIONS));
        // Generation-checked q16 fetch. The neutral group binds the live tensors;
        // fast_adam_group re-resolves their pointers for the kernel.
        if (shN.enabled && splat_data_.shN_value_quantized() &&
            splat_data_.shN_value_bounds().is_valid()) {
            splat_data_.shN_value_bounds().set_stream(execution_stream);
            const auto q16 = lfs::core::resolve_q16_bind_ptrs(splat_data_);
            shN.value_bits = 16;
            shN.value_cells = static_cast<int>(q16.n_cells_per_prim);
            shN.bind_sh_bounds = q16.bounds != nullptr;
        } else if (shN.enabled && splat_data_.shN_ieee_f16()) {
            // IEEE f16 float4-swizzle (exportable GUI): half load/store, no bounds.
            (void)lfs::core::resolve_exportable_device_ptr(splat_data_.shN());
            shN.value_bits = 16;
            shN.value_cells = 0;
            shN.bind_sh_bounds = false;
        }
        GroupFields scaling = prepare_param(ParamType::Scaling, 3, !is_fixed(ParamType::Scaling));
        refresh_screen_share_buffer();
        scaling.screen_share_limit = screen_share_limit_;
        scaling.screen_share_penalty = screen_share_penalty_;
        GroupFields rotation = prepare_param(ParamType::Rotation, 4, !is_fixed(ParamType::Rotation));
        GroupFields opacity = prepare_param(ParamType::Opacity, 1, !is_fixed(ParamType::Opacity));

        // Rows without a gradient wait and catch up in closed form when the splat contributes again or before any
        // full-model consumer. Rotation and sh0 start once the second-moment bias correction has flattened.
        const auto* const fast_ops = training_ops(lfs::core::default_gpu_backend()).fast;
        const bool lazy_rows = fast_ops != nullptr && fast_ops->lazy_adam && splat_data_.size() > 0 &&
                               (means.enabled || sh0.enabled || shN.enabled || scaling.enabled ||
                                rotation.enabled || opacity.enabled);
        const std::uint32_t step_seed = lazy_rows ? static_cast<std::uint32_t>(iteration) : 0u;
        lfs::gpu_ops::LazyRows lazy_geometry;
        lfs::gpu_ops::LazyRows lazy_sh_rest;
        if (lazy_rows) {
            const size_t n_live = static_cast<size_t>(splat_data_.size());
            ensure_lazy_step_buffer(lazy_last_step_, n_live, last_shn_committed_step_, execution_stream);
            lazy_sh_rest = {.last_step = lazy_last_step_, .current_step = step_seed};
            constexpr int64_t kMinLazyGeomStep = 2000;
            const auto* rot_st = get_state(ParamType::Rotation);
            const auto* sh0_st = get_state(ParamType::Sh0);
            const bool lazy_geom_ready =
                rotation.enabled && sh0.enabled &&
                rotation.joint_bits == 16 && sh0.joint_bits == 16 &&
                rot_st != nullptr && sh0_st != nullptr &&
                rot_st->step_count >= kMinLazyGeomStep &&
                sh0_st->step_count >= kMinLazyGeomStep &&
                static_cast<int64_t>(iteration) > fused_step_iteration_;
            if (lazy_geom_ready || geom_last_step_.is_valid()) {
                // A fresh buffer starts with every row current as of the previous step.
                if (!geom_last_step_.is_valid() && iteration > 0)
                    last_geom_committed_step_ = static_cast<std::uint32_t>(iteration - 1);
                ensure_lazy_step_buffer(geom_last_step_, n_live, last_geom_committed_step_, execution_stream);
                lazy_geometry = {.last_step = geom_last_step_, .current_step = step_seed};
            }
        }

        auto bind_group = [&](ParamType type, const GroupFields& src) {
            auto* state = get_state_mutable(type);
            return lfs::gpu_ops::BackwardAdamParam{
                .parameter = get_param(type),
                .packed_moments = state && state->exp_avg.is_valid() ? state->exp_avg : absent_,
                .joint_bounds = state && state->joint_bounds.is_valid() ? state->joint_bounds : absent_,
                .sh_value_bounds = src.bind_sh_bounds ? splat_data_.shN_value_bounds() : absent_,
                .frozen_mask = frozen_mask_,
                .crop_damping_mask = crop_damping_mask_,
                .screen_share = type == ParamType::Scaling ? splat_data_._max_screen_share : absent_,
                .joint_bits = src.joint_bits,
                .value_bits = src.value_bits,
                .value_cells = src.value_cells,
                .primitives = src.primitives,
                .elements = src.elements,
                .attributes = src.attributes,
                .step_size = src.step_size,
                .bc2_sqrt_rcp = src.bc2_sqrt_rcp,
                .frozen_lr_scale = src.frozen_lr_scale,
                .cropbox_lr_scale = src.cropbox_lr_scale,
                .screen_share_limit = src.screen_share_limit,
                .screen_share_penalty = src.screen_share_penalty,
                .enabled = src.enabled,
            };
        };

        return {
            .groups = {bind_group(ParamType::Means, means), bind_group(ParamType::Scaling, scaling),
                       bind_group(ParamType::Rotation, rotation), bind_group(ParamType::Opacity, opacity),
                       bind_group(ParamType::Sh0, sh0), bind_group(ParamType::ShN, shN)},
            .scale_reg_loss = absent_,
            .opacity_reg_loss = absent_,

            .beta1 = beta1,
            .beta2 = beta2,
            .eps = eps,
            .per_splat_mean_step = per_splat_mean_step_,
            .mean_step_median_extent = mean_step_median_extent_,
            .mean_step_far_mask = mean_step_far_mask_storage_,
            .ray_depth_state = means.enabled && !ray_depth_skip_ && ray_depth_bound() ? ray_depth_state_ : absent_,
            .ray_depth_lr = ray_depth_lr_,
            .ray_depth_mean_lr = float(get_param_lr(ParamType::Means)),
            .step_seed = step_seed,
            .lazy_geometry = lazy_geometry,
            .lazy_sh_rest = lazy_sh_rest,
        };
    }

    lfs::gpu_ops::BackwardAdam AdamOptimizer::prepare_fastgs_gradient_capture(
        const lfs::core::TensorExecutionTarget execution_stream,
        TemporalRasterTensors* const posed, TemporalRasterTensors* const posed_gradient) {
        LFS_ASSERT_MSG((posed == nullptr) == (posed_gradient == nullptr), "posed rows need posed gradients");
        const int primitives = static_cast<int>(splat_data_.size());
        const auto posed_row = [](TemporalRasterTensors* const rows, const ParamType type) -> lfs::core::Tensor* {
            if (rows == nullptr)
                return nullptr;
            return type == ParamType::Means      ? &rows->means
                   : type == ParamType::Rotation ? &rows->rotations
                   : type == ParamType::Opacity  ? &rows->logits
                                                 : nullptr;
        };
        const auto capture = [&](const ParamType type, const int attributes) {
            auto* const row = posed_row(posed, type);
            auto& gradient = row ? *posed_row(posed_gradient, type) : get_grad(type);
            gradient.sync_to_stream(execution_stream);
            return lfs::gpu_ops::BackwardAdamParam{
                .parameter = row ? *row : get_param(type),
                .packed_moments = absent_,
                .joint_bounds = absent_,
                .sh_value_bounds = absent_,
                .frozen_mask = absent_,
                .crop_damping_mask = absent_,
                .screen_share = absent_,
                .primitives = primitives,
                .elements = fused_group_elements(type, gradient.numel(), param_name(type)),
                .attributes = attributes,
                .gradient = gradient,
            };
        };
        const auto off = [&](const ParamType type) {
            return lfs::gpu_ops::BackwardAdamParam{
                .parameter = get_param(type),
                .packed_moments = absent_,
                .joint_bounds = absent_,
                .sh_value_bounds = absent_,
                .frozen_mask = absent_,
                .crop_damping_mask = absent_,
                .screen_share = absent_,
                .primitives = primitives,
            };
        };
        const auto layout_rest = static_cast<uint32_t>(splat_data_.max_sh_coeffs_rest());
        return {
            .groups = {capture(ParamType::Means, 3), capture(ParamType::Scaling, 3), capture(ParamType::Rotation, 4),
                       capture(ParamType::Opacity, 1), capture(ParamType::Sh0, 3),
                       splat_data_.active_sh_coeffs_rest() > 0
                           ? capture(ParamType::ShN, static_cast<int>(lfs::core::sh_float4_slots_for_rest(layout_rest) * 4u))
                           : off(ParamType::ShN)},
            .scale_reg_loss = absent_,
            .opacity_reg_loss = absent_,
            .beta1 = static_cast<float>(config_.beta1),
            .beta2 = static_cast<float>(config_.beta2),
            .eps = static_cast<float>(config_.eps),
        };
    }

    void AdamOptimizer::commit_fastgs_fused_adam(const int iteration) {
        // Only bump step_count for parameters that prepare_fastgs_fused_adam
        // actually enabled this iteration. During SH warmup prepare disables shN
        // but the old commit still advanced its counter → first real shN update
        // ran with t≈1001 bias correction instead of t=1.
        const auto active_rest = splat_data_.active_sh_coeffs_rest();
        for (const auto type : all_param_types()) {
            auto& param = get_param(type);
            if (!param.is_valid() || param.numel() == 0)
                continue;
            if (type == ParamType::ShN &&
                ((config_.sh_warmup && iteration <= SH_WARMUP_ITERATIONS) || active_rest == 0)) {
                continue;
            }
            const size_t idx = param_index(type);
            if (!states_[idx]) {
                continue;
            }
            auto& state = *states_[idx];
            if (state.exp_avg.is_valid() && state.is_joint()) {
                state.step_count++;
                if (type == ParamType::ShN && iteration > 0) {
                    last_shn_committed_step_ = static_cast<std::uint32_t>(iteration);
                } else if (type == ParamType::Means && iteration > 0) {
                    last_geom_committed_step_ = static_cast<std::uint32_t>(iteration);
                }
            }
        }
        fused_step_iteration_ = iteration;
        rows_unsettled_ = true;
        zeroed_grad_mask_ = ALL_GROUPS_ZEROED;
        lazy_shn_standalone_ = false;
        lazy_geom_standalone_ = false;
    }

    std::optional<lfs::gpu_ops::JointCodecParams> AdamOptimizer::joint_zero_params(const ParamType type) const {
        const auto* const state = states_[param_index(type)].get();
        if (!state || !state->is_joint() || !state->exp_avg.is_valid() || !state->joint_bounds.is_valid())
            return std::nullopt;

        lfs::gpu_ops::JointCodecParams params{
            .layout = type == ParamType::ShN ? lfs::gpu_ops::JointLayout::SwizzledSH : lfs::gpu_ops::JointLayout::Rows,
            .primitives = static_cast<int>(splat_data_.size()),
            .bits = state->joint_bits};
        if (type == ParamType::ShN) {
            params.attributes_or_slots = static_cast<int>(lfs::core::sh_float4_slots_for_rest(
                static_cast<uint32_t>(splat_data_.max_sh_coeffs_rest())));
        } else if (const int bytes_per_cell = joint_adam::bytes_per_cell(state->joint_bits); bytes_per_cell > 0) {
            params.attributes_or_slots = static_cast<int>(tensor_row_size(state->exp_avg)) / bytes_per_cell;
        }
        return params.attributes_or_slots > 0 ? std::optional(params) : std::nullopt;
    }

    lfs::core::Tensor AdamOptimizer::upload_rows(const std::span<const int64_t> rows) {
        const lfs::core::TensorExecutionTarget stream = lfs::core::TensorExecutionTarget::current();
        if (rows_upload_.pending() && !rows_upload_.poll())
            rows_upload_.wait();
        auto device = lfs::core::Tensor::empty(
            {rows.size()}, lfs::core::Device::GPU, lfs::core::DataType::Int64);
        device.set_stream(stream);
        rows_upload_.enqueue(device, std::as_bytes(rows), stream);
        return device;
    }

    lfs::core::Tensor AdamOptimizer::device_rows(const lfs::core::Tensor& indices, const char* const what) {
        if (indices.ndim() != 1)
            throw std::runtime_error(std::string(what) + ": indices must be one-dimensional");
        if (indices.dtype() != lfs::core::DataType::Int32 &&
            indices.dtype() != lfs::core::DataType::Int64) {
            throw std::runtime_error(std::string(what) + ": indices must be int32 or int64");
        }

        const auto rows = indices.is_contiguous() ? indices : indices.contiguous();
        if (rows.device() == lfs::core::Device::GPU)
            return rows.dtype() == lfs::core::DataType::Int64 ? rows : rows.to(lfs::core::DataType::Int64);

        if (rows.dtype() == lfs::core::DataType::Int64)
            return upload_rows({rows.ptr<int64_t>(), rows.numel()});
        const std::vector<int64_t> host_indices(rows.ptr<int32_t>(), rows.ptr<int32_t>() + rows.numel());
        return upload_rows(host_indices);
    }

    void AdamOptimizer::zero_moment_rows(const std::span<const ParamType> types, const lfs::core::Tensor& indices) {
        const auto n_prims = static_cast<size_t>(splat_data_.size());
        if (n_prims == 0 || !indices.is_valid() || indices.numel() == 0)
            return;

        const lfs::core::TensorExecutionTarget stream = lfs::core::TensorExecutionTarget::current();
        indices.sync_to_stream(stream);
        bool geom = false;
        bool shN = false;
        for (const ParamType type : types) {
            // Encodes the true (m, v) = (0, 0) under the current block bounds.
            const auto params = joint_zero_params(type);
            if (!params)
                continue;
            auto& state = *states_[param_index(type)];
            state.exp_avg.sync_to_stream(stream);
            state.joint_bounds.sync_to_stream(stream);
            adam_ops().encode_zero(state.exp_avg, state.joint_bounds, indices, *params);
            state.exp_avg.set_stream(stream);
            state.joint_bounds.set_stream(stream);
            geom |= type == ParamType::Means || type == ParamType::Sh0 || type == ParamType::Rotation;
            shN |= type == ParamType::ShN;
        }

        // Zero moments have nothing to catch up on.
        const auto mark_current = [&](lfs::core::Tensor& last_step, const uint32_t committed_step) {
            if (!last_step.is_valid() || last_step.shape()[0] != n_prims)
                return;
            last_step.index_copy_(0, indices, lazy_tag_rows(indices.numel(), committed_step));
        };
        if (shN)
            mark_current(lazy_last_step_, last_shn_committed_step_);
        if (geom)
            mark_current(geom_last_step_, last_geom_committed_step_);
    }

    void AdamOptimizer::zero_moment_range(const ParamType type, const size_t start, const size_t count) {
        const auto params = joint_zero_params(type);
        if (count == 0 || !params)
            return;
        std::vector<int64_t> rows(count);
        std::iota(rows.begin(), rows.end(), static_cast<int64_t>(start));
        const auto indices = upload_rows(rows);
        const lfs::core::TensorExecutionTarget stream = lfs::core::TensorExecutionTarget::current();
        auto& state = *states_[param_index(type)];
        state.exp_avg.sync_to_stream(stream);
        state.joint_bounds.sync_to_stream(stream);
        adam_ops().encode_zero(state.exp_avg, state.joint_bounds, indices, *params);
        state.exp_avg.set_stream(stream);
        state.joint_bounds.set_stream(stream);
    }

    void AdamOptimizer::reset_state_at_indices(ParamType type, const std::vector<int64_t>& indices) {
        if (indices.empty())
            return;
        relocate_params_at_indices_gpu(type, upload_rows(indices));
    }

    void AdamOptimizer::reset_state_at_indices(ParamType type, const lfs::core::Tensor& indices) {
        if (!indices.is_valid() || indices.numel() == 0)
            return;
        relocate_params_at_indices_gpu(type, device_rows(indices, "reset_state_at_indices"));
    }

    void AdamOptimizer::extend_state_for_new_params(ParamType type, const size_t n_new) {
        const size_t idx = param_index(type);
        const auto name = param_name(type);
        if (!states_[idx]) {
            LOG_DEBUG("extend_state_for_new_params({}): state not found, skipping", name);
            return;
        }

        // Skip zero-coefficient ShN (sh-degree 0): with swizzled storage the tensor is
        // 1D and may be empty when allocated for SH degree 0.
        if (type == ParamType::ShN) {
            const auto& shN_param = get_param(type);
            if (!shN_param.is_valid() || shN_param.numel() == 0 ||
                splat_data_.max_sh_coeffs_rest() == 0) {
                return;
            }
        }

        auto& param = get_param(type);
        auto& state = *states_[idx];
        if (type == ParamType::ShN &&
            (splat_data_.max_sh_coeffs_rest() == 0 || !state.exp_avg.is_valid())) {
            return;
        }

        // For swizzled shN, moment growth is measured in floats: (swizzled_floats(N+n_new) -
        // swizzled_floats(N)). For everything else it is n_new rows. First-moment bytes must
        // use the signed zero-point (128), not byte zero: inactive shN slots can share a
        // nonzero per-primitive scale once lower SH bands start training.
        const size_t growth = compute_state_growth(type, n_new);
        // Joint SH packed is 1D with bpc bytes per float — growth is in float cells * bpc
        // for append along the 1D dim when shape is [floats*bpc].
        size_t packed_growth = growth;
        if (state.is_joint() && type == ParamType::ShN) {
            packed_growth = joint_adam::packed_bytes(growth, state.joint_bits);
        }
        const size_t new_size = state.size + growth;

        if (!param.is_valid() || param.shape().rank() == 0) {
            throw std::runtime_error("extend_state: " + name + " invalid");
        }
        if (!state.exp_avg.is_valid() || state.exp_avg.ndim() == 0) {
            throw std::runtime_error("extend_state: " + name + " state invalid");
        }

        if (state.is_joint()) {
            const size_t packed_new_rows = type == ParamType::ShN
                                               ? state.exp_avg.shape()[0] + packed_growth
                                               : new_size;
            const bool fits = state.exp_avg.capacity() > 0 &&
                              packed_new_rows <= state.exp_avg.capacity() &&
                              (!state.grad.is_valid() || new_size <= state.grad.capacity());
            if (fits) {
                grow_grad_rows(state.grad, name, state.size, new_size, new_size);
                if (type == ParamType::ShN) {
                    state.exp_avg.append_zeros(packed_growth);
                } else {
                    state.exp_avg.append_zeros(growth);
                }
            } else {
                note_slow_path_grow("extend_state_for_new_params(joint)", name);
                // Re-alloc with growth_factor headroom and restore capacity invariant.
                // alloc_quantized_state zeros the new packed buffer — copy the live
                // prefix so existing moments survive (otherwise a 1.5× grow would
                // reset Adam state).
                auto old_packed = std::move(state.exp_avg);
                const size_t prim_cap = compute_new_capacity(
                    static_cast<size_t>(splat_data_.size()),
                    static_cast<size_t>(splat_data_.size()));
                const size_t moment_cap = type == ParamType::ShN
                                              ? lfs::core::sh_swizzled_float_count(
                                                    prim_cap,
                                                    static_cast<uint32_t>(splat_data_.max_sh_coeffs_rest()))
                                              : prim_cap;
                alloc_quantized_state(type, state, param, moment_cap, prim_cap);
                // Ensure tensor capacity is recorded (zeros_direct path).
                const size_t packed_cap = type == ParamType::ShN
                                              ? joint_adam::packed_bytes(moment_cap, state.joint_bits)
                                              : moment_cap;
                if (state.exp_avg.is_valid() && state.exp_avg.capacity() < packed_cap) {
                    state.exp_avg.reserve(packed_cap);
                }
                grow_grad_rows(state.grad, name, state.size, new_size, moment_cap);
                if (old_packed.is_valid() && old_packed.numel() > 0 &&
                    state.exp_avg.is_valid() && state.exp_avg.numel() > 0) {
                    const size_t copy_n = std::min(old_packed.numel(), state.exp_avg.numel());
                    state.exp_avg.flatten().slice(0, 0, copy_n).copy_(old_packed.flatten().slice(0, 0, copy_n));
                    lfs::core::TensorCompletion completion;
                    completion.include(state.exp_avg);
                    completion.wait();
                }
            }
            const size_t prim_n = static_cast<size_t>(splat_data_.size());
            const size_t packed_cap = std::max(state.exp_avg.capacity(), state.exp_avg.shape()[0]);
            state.capacity = type == ParamType::ShN ? sh_moment_cells(packed_cap, state.joint_bits) : packed_cap;
            const size_t prim_cap = std::max(
                prim_n, type == ParamType::ShN
                            ? sh_cell_primitives(state.capacity,
                                                 static_cast<uint32_t>(splat_data_.max_sh_coeffs_rest()))
                            : state.capacity);
            ensure_joint_bounds_capacity(state.joint_bounds, prim_n, prim_cap,
                                         param.device(), /*zero_all=*/false);
            state.size = new_size;
            LFS_DEBUG_ASSERT_MSG(state.capacity >= state.size,
                                 "extend_state_for_new_params(joint): capacity < size");

            // raw zero codes under a live mid-block's non-zero bounds do NOT
            // decode to (m,v)=(0,0). Zero-encode the newly appended prim rows.
            if (n_new > 0 && prim_n >= n_new && state.exp_avg.is_valid() &&
                state.joint_bounds.is_valid()) {
                zero_moment_range(type, prim_n - n_new, n_new);
            }
            return;
        }

        throw std::runtime_error(
            "extend_state_for_new_params: non-joint Adam state is unsupported "
            "(joint (u,log_s) is the only codec)");
    }

    size_t AdamOptimizer::compute_new_capacity(const size_t current_capacity, const size_t required_size) const {
        if (current_capacity == 0) {
            if (config_.initial_capacity > 0) {
                return std::max(config_.initial_capacity, required_size);
            }
            return static_cast<size_t>(required_size * DEFAULT_GROWTH_MULTIPLIER);
        }
        const size_t grown = static_cast<size_t>(current_capacity * config_.growth_factor);
        return std::max(grown, required_size);
    }

    const AdamParamState* AdamOptimizer::get_state(ParamType type) const {
        return states_[param_index(type)].get();
    }

    AdamParamState* AdamOptimizer::get_state_mutable(ParamType type) {
        return states_[param_index(type)].get();
    }

    int64_t AdamOptimizer::get_step_count(ParamType type) const {
        const auto* state = states_[param_index(type)].get();
        return state ? state->step_count : 0;
    }

    bool AdamOptimizer::preflight_grow_capacity(const size_t n_new) {
        if (n_new == 0) {
            return true;
        }
        auto& means = get_param(ParamType::Means);
        if (!means.is_valid()) {
            return false;
        }
        const size_t old_size = means.shape()[0];
        const size_t new_size = old_size + n_new;
        if (means.capacity() >= new_size) {
            return true;
        }
        if (!means.is_external_storage()) {
            // Non-exportable paths fall back to Tensor::cat in add_new_params;
            // no capacity-ensure gate to fail.
            return true;
        }
        // Grow/rebind the shared exportable block once before any densify
        // mutation. Failure must leave row counts untouched.
        bool layout_changed = false;
        const bool ok = splat_data_.ensure_param_capacity(new_size, &layout_changed);
#ifndef NDEBUG
        if (ok && layout_changed) {
            auto& means_after = get_param(ParamType::Means);
            LFS_ASSERT_MSG(means_after.is_valid() && means_after.capacity() >= new_size,
                           "preflight_grow_capacity: layout changed but means not ready");
        }
#else
        (void)layout_changed;
#endif
        return ok;
    }

    void AdamOptimizer::add_new_params(ParamType type, const lfs::core::Tensor& new_values, const bool validate) {
        auto& param = get_param(type);

        if (validate) {
            if (new_values.ndim() != param.ndim()) {
                throw std::runtime_error("add_new_params: rank mismatch");
            }
            for (size_t i = 1; i < param.ndim(); i++) {
                if (new_values.shape()[i] != param.shape()[i]) {
                    throw std::runtime_error("add_new_params: shape mismatch");
                }
            }
            if (new_values.device() != param.device()) {
                throw std::runtime_error("add_new_params: device mismatch");
            }
        }

        const size_t n_new = new_values.shape()[0];
        if (n_new == 0) {
            return;
        }

        const size_t old_size = param.shape()[0];
        const size_t new_size = old_size + n_new;
        bool layout_changed = false;
        if (param.capacity() < new_size && param.is_external_storage()) {
            // grow exportable block (and rebind) instead of cat, which
            // would orphan the Vulkan zero-copy mapping. Prefer preflight_grow_capacity
            // at densify entry so this path is a last-resort safety net that still
            // throws BEFORE mutating this param (no partial append on failure).
            if (!splat_data_.ensure_param_capacity(new_size, &layout_changed)) {
                throw std::runtime_error(std::format(
                    "add_new_params: external storage capacity {} < needed {} and "
                    "capacity-ensure failed (exportable grow/rebind)",
                    param.capacity(),
                    new_size));
            }
        }
        // Re-fetch after a possible rebind because the in-flight Tensor& `param` is
        // dangling if layout_changed; never use it past this point.
        auto& param_ref = get_param(type);
#ifndef NDEBUG
        if (layout_changed) {
            // Generation advanced: any pre-ensure Tensor& / data_ptr is stale.
            LFS_ASSERT_MSG(param_ref.is_valid() && param_ref.capacity() >= new_size,
                           "add_new_params: layout changed but re-fetched param is not ready");
        }
#else
        (void)layout_changed;
#endif
        if (param_ref.capacity() >= new_size) {
            param_ref.append_zeros(n_new);
            auto appended = param_ref.slice(0, old_size, new_size);
            appended.copy_from(new_values);
        } else {
            param_ref = lfs::core::Tensor::cat({param_ref, new_values}, 0);
        }
        extend_state_for_new_params(type, n_new);
    }

    void AdamOptimizer::add_new_params_gather(ParamType type, const lfs::core::Tensor& indices) {
        auto& param = get_param(type);

        // ShN: swizzled 1D buffer. append_gather doesn't apply; do swizzle-aware gather.
        if (type == ParamType::ShN) {
            if (!param.is_valid() || param.numel() == 0) {
                // SH degree 0 — no shN data to extend. The param length tracks via sh0.
                return;
            }
            const auto layout_rest = static_cast<uint32_t>(splat_data_.max_sh_coeffs_rest());
            if (layout_rest == 0)
                return;
            const size_t n_new = indices.numel();
            if (n_new == 0)
                return;
            const size_t old_N = static_cast<size_t>(splat_data_.size()) - n_new;
            const size_t new_N = old_N + n_new;
            const size_t old_floats = lfs::core::sh_swizzled_float_count(old_N, layout_rest);
            const size_t new_floats = lfs::core::sh_swizzled_float_count(new_N, layout_rest);
            const size_t growth = new_floats - old_floats;
            const bool q16_param = splat_data_.shN_value_quantized() &&
                                   param.dtype() == lfs::core::DataType::Float16;

            if (!q16_param) {
                // Extend the swizzled fp32 param buffer by `growth` zero floats.
                // q16 append is handled below (cell counts are not float4 slots).
                if (param.capacity() < new_floats) {
                    const size_t target = std::max(
                        compute_new_capacity(new_floats, new_floats), new_floats);
                    auto fresh = lfs::core::Tensor::zeros_direct(
                        lfs::core::TensorShape({old_floats}), target, param.device(),
                        param.dtype());
                    if (old_floats > 0 && param.is_valid() && param.numel() > 0) {
                        fresh.flatten().slice(0, 0, old_floats).copy_(param.flatten().slice(0, 0, old_floats));
                        lfs::core::TensorCompletion completion;
                        completion.include(fresh);
                        completion.wait();
                    }
                    param = std::move(fresh);
                }
                param.append_zeros(growth);
            }

            const bool indices_are_i64 = indices.dtype() == lfs::core::DataType::Int64;
            lfs::core::Tensor indices_i32;
            if (!indices_are_i64) {
                indices_i32 = indices.dtype() == lfs::core::DataType::Int32
                                  ? indices
                                  : indices.to(lfs::core::DataType::Int32);
            }

            auto gather_new_swizzled_rows = [&](lfs::core::Tensor& tensor) {
                const auto stream = lfs::core::TensorExecutionTarget::current();
                (indices_are_i64 ? indices : indices_i32).sync_to_stream(stream);
                tensor.set_stream(stream);
                training_sh_ops().gather_swizzled(
                    tensor,
                    indices_are_i64 ? indices : indices_i32,
                    tensor,
                    {.source_rows = old_N,
                     .count = n_new,
                     .destination_offset = old_N,
                     .source_rest = layout_rest,
                     .destination_rest = layout_rest});
            };

            // q16: gather-decode sources and encode only the appended 256-splat
            // blocks. fp32: in-swizzle gather into the grown tail.
            if (q16_param) {
                // The fp32 staging takes 180 B per new row at SH3, so it goes
                // a few whole 256-splat blocks at a time. Pieces end on block
                // starts so each block is encoded once, and append from the
                // last one back so every gather still reads the source blocks
                // as they were before this growth.
                constexpr size_t kStageBytes = size_t{64} << 20;
                constexpr size_t kBlock = static_cast<size_t>(lfs::core::sh_value_quant::kBlockSize);
                const size_t row_bytes = static_cast<size_t>(layout_rest) * 3 * sizeof(float);
                const size_t stage_rows = std::max(kBlock, kStageBytes / row_bytes / kBlock * kBlock);
                std::vector<size_t> starts{0};
                for (size_t next = (old_N + stage_rows) / kBlock * kBlock; next < new_N; next += stage_rows) {
                    starts.push_back(next - old_N);
                }
                for (size_t piece = starts.size(); piece-- > 0;) {
                    const size_t begin = starts[piece];
                    const size_t end = piece + 1 < starts.size() ? starts[piece + 1] : n_new;
                    lfs::core::Tensor canonical = lfs::core::Tensor::zeros(
                        {end - begin, static_cast<size_t>(layout_rest), size_t{3}},
                        param.device());
                    lfs::training::sh_value::gather_shN_to_canonical(
                        splat_data_, indices.slice(0, begin, end), canonical, old_N);
                    lfs::training::sh_value::append_canonical_to_shN(
                        splat_data_, canonical, old_N + begin);
                }
            } else if (param.dtype() == lfs::core::DataType::Float32) {
                gather_new_swizzled_rows(param);
            }

            // q16 grow may replace splat.shN(); re-fetch before using param.
            auto& param_now = get_param(type);

            // Extend the Adam state.
            if (auto* const state_ptr = get_state_mutable(type)) {
                const auto name = param_name(type);
                auto& state = *state_ptr;

                // Joint states grow packed exp_avg directly.
                if (state.is_joint() && state.exp_avg.is_valid()) {
                    const size_t packed_growth = joint_adam::packed_bytes(growth, state.joint_bits);
                    const size_t packed_new = state.exp_avg.shape()[0] + packed_growth;
                    const bool fits = state.exp_avg.capacity() > 0 &&
                                      packed_new <= state.exp_avg.capacity();
                    if (fits) {
                        state.exp_avg.append_zeros(packed_growth);
                    } else {
                        note_slow_path_grow("add_new_params_gather(shN,joint)", name);
                        const size_t prim_cap = compute_new_capacity(new_N, new_N);
                        const size_t moment_cap =
                            lfs::core::sh_swizzled_float_count(prim_cap, layout_rest);
                        // Preserve existing packed codes then grow.
                        auto old_packed = std::move(state.exp_avg);
                        alloc_quantized_state(type, state, param_now, moment_cap, prim_cap);
                        if (old_packed.is_valid() && old_packed.numel() > 0 &&
                            state.exp_avg.is_valid()) {
                            const size_t copy_n =
                                std::min(old_packed.numel(), state.exp_avg.numel());
                            if (copy_n > 0) {
                                state.exp_avg.flatten().slice(0, 0, copy_n).copy_(old_packed.flatten().slice(0, 0, copy_n));
                                lfs::core::TensorCompletion completion;
                                completion.include(state.exp_avg);
                                completion.wait();
                            }
                        }
                    }
                    state.capacity = sh_moment_cells(
                        std::max(state.exp_avg.capacity(), state.exp_avg.numel()), state.joint_bits);
                    grow_grad_rows(state.grad, name, state.size, new_floats, state.capacity);
                    ensure_joint_bounds_capacity(state.joint_bounds, new_N,
                                                 std::max(new_N, sh_cell_primitives(state.capacity, layout_rest)),
                                                 param_now.device(), /*zero_all=*/false);
                    state.size = new_floats;
                    // Zero-encode new prim rows under (possibly non-zero) block bounds.
                    zero_moment_range(ParamType::ShN, old_N, n_new);
                    LFS_DEBUG_ASSERT_MSG(state.capacity >= state.size,
                                         "add_new_params_gather(shN,joint): capacity < size");
                }
            }
            return;
        }

        if (!param.is_valid()) {
            LOG_ERROR("add_new_params_gather: {} not initialized", param_name(type));
            return;
        }

        // Regular case for tensors with data
        if (param.ndim() >= 2 && param.shape()[1] == 0) {
            // This shouldn't happen for non-ShN tensors, but handle gracefully
            return;
        }

        if (indices.device() != param.device()) {
            LOG_ERROR("add_new_params_gather: device mismatch");
            return;
        }

        const size_t n_new = indices.numel();
        param.append_gather(indices);
        extend_state_for_new_params(type, n_new);
    }

    void AdamOptimizer::relocate_params_at_indices_gpu(ParamType type, const lfs::core::Tensor& indices) {
        if (!indices.is_valid() || indices.numel() == 0 || !states_[param_index(type)])
            return;
        // SH-rest is empty at max SH degree 0.
        if (type == ParamType::ShN && splat_data_.max_sh_coeffs_rest() == 0)
            return;
        if (!joint_zero_params(type)) {
            LOG_WARN("relocate_params_at_indices_gpu: {} has no joint moments", param_name(type));
            return;
        }
        zero_moment_rows(std::span(&type, 1), indices);
    }

    void AdamOptimizer::relocate_rows_all_groups_gpu(const lfs::core::Tensor& indices) {
        static constexpr std::array kAllGroups{
            ParamType::Means, ParamType::Sh0, ParamType::Scaling,
            ParamType::Rotation, ParamType::Opacity, ParamType::ShN};
        zero_moment_rows(kAllGroups, indices);
    }

    void AdamOptimizer::reset_rows_all_groups(const lfs::core::Tensor& indices) {
        if (!indices.is_valid() || indices.numel() == 0)
            return;
        relocate_rows_all_groups_gpu(device_rows(indices, "reset_rows_all_groups"));
    }

    namespace {
        constexpr uint32_t ADAM_STATE_MAGIC = 0x4C464144; // "LFAD"
        // v1: fp32 moments (no scales).
        // v2: uint8 quantised moments + per-primitive fp32 scales (legacy codec only).
        // v3: per-state joint_bits marker; joint packs (exp_avg + joint_bounds), legacy keeps v2 tensors.
        constexpr uint32_t ADAM_STATE_VERSION = 3;
    } // namespace

    namespace {
        std::atomic<int64_t> moment_moves_fail_after{-1};
        std::atomic<lfs::core::Device> moment_moves_fail_to{lfs::core::Device::CPU};
    } // namespace

    void AdamOptimizer::fail_moment_moves_for_testing(const lfs::core::Device to,
                                                      const std::optional<size_t> after_moments) {
        moment_moves_fail_to.store(to);
        moment_moves_fail_after.store(after_moments ? static_cast<int64_t>(*after_moments) : -1);
    }

    bool AdamOptimizer::moments_on_host() const noexcept {
        for (const auto& state_ptr : states_) {
            if (!state_ptr)
                continue;
            for (const auto* moments : {&state_ptr->exp_avg, &state_ptr->joint_bounds})
                if (moments->is_valid() && moments->device() == lfs::core::Device::CPU)
                    return true;
        }
        return false;
    }

    size_t AdamOptimizer::move_moments_to(const lfs::core::Device device) {
        if (device == lfs::core::Device::CPU && !moments_on_host()) {
            flush_lazy_adam();
        }
        const int64_t fail_after = device == moment_moves_fail_to.load() ? moment_moves_fail_after.load() : -1;
        size_t bytes = 0;
        int64_t moved = 0;
        for (auto& state_ptr : states_) {
            if (!state_ptr)
                continue;
            state_ptr->grad = {};
            for (auto* moments : {&state_ptr->exp_avg, &state_ptr->joint_bounds}) {
                if (!moments->is_valid() || moments->device() == device)
                    continue;
                if (moved == fail_after)
                    throw std::bad_alloc();
                *moments = moments->to(device);
                bytes += moments->bytes();
                ++moved;
            }
        }
        return bytes;
    }

    void AdamOptimizer::serialize(std::ostream& os) const {
        os.write(reinterpret_cast<const char*>(&ADAM_STATE_MAGIC), sizeof(ADAM_STATE_MAGIC));
        os.write(reinterpret_cast<const char*>(&ADAM_STATE_VERSION), sizeof(ADAM_STATE_VERSION));

        os.write(reinterpret_cast<const char*>(&config_.lr), sizeof(config_.lr));
        os.write(reinterpret_cast<const char*>(&config_.beta1), sizeof(config_.beta1));
        os.write(reinterpret_cast<const char*>(&config_.beta2), sizeof(config_.beta2));
        os.write(reinterpret_cast<const char*>(&config_.eps), sizeof(config_.eps));
        os.write(reinterpret_cast<const char*>(&config_.growth_factor), sizeof(config_.growth_factor));
        os.write(reinterpret_cast<const char*>(&config_.initial_capacity), sizeof(config_.initial_capacity));

        const auto num_param_lrs = static_cast<uint32_t>(config_.param_lrs.size());
        os.write(reinterpret_cast<const char*>(&num_param_lrs), sizeof(num_param_lrs));
        for (const auto& [name, lr] : config_.param_lrs) {
            const auto name_len = static_cast<uint32_t>(name.size());
            os.write(reinterpret_cast<const char*>(&name_len), sizeof(name_len));
            os.write(name.data(), name_len);
            os.write(reinterpret_cast<const char*>(&lr), sizeof(lr));
        }

        const auto state_complete = [](const AdamParamState& s) {
            return s.is_joint() && s.exp_avg.is_valid() && s.joint_bounds.is_valid();
        };

        uint32_t num_states = 0;
        for (const auto& state_ptr : states_) {
            if (state_ptr && state_complete(*state_ptr))
                ++num_states;
        }
        os.write(reinterpret_cast<const char*>(&num_states), sizeof(num_states));

        for (const auto type : all_param_types()) {
            const auto* state_ptr = states_[param_index(type)].get();
            if (!state_ptr || !state_complete(*state_ptr))
                continue;
            const auto& state = *state_ptr;
            const std::string name = param_name(type);
            const auto name_len = static_cast<uint32_t>(name.size());
            os.write(reinterpret_cast<const char*>(&name_len), sizeof(name_len));
            os.write(name.data(), name_len);
            os.write(reinterpret_cast<const char*>(&state.step_count), sizeof(state.step_count));
            os.write(reinterpret_cast<const char*>(&state.capacity), sizeof(state.capacity));
            os.write(reinterpret_cast<const char*>(&state.size), sizeof(state.size));
            // v3: joint_bits discriminates packed joint moments from legacy u8+scales.
            const int32_t joint_bits = state.joint_bits;
            os.write(reinterpret_cast<const char*>(&joint_bits), sizeof(joint_bits));
            os << state.exp_avg << state.joint_bounds;
        }
        LOG_DEBUG("Serialized AdamOptimizer: {} states", num_states);
    }

    void AdamOptimizer::deserialize(std::istream& is) {
        const auto deserialize_started = std::chrono::steady_clock::now();
        uint32_t magic = 0, version = 0;
        lfs::core::serialization_detail::read_exact(is, &magic, sizeof(magic), "Adam magic");
        lfs::core::serialization_detail::read_exact(is, &version, sizeof(version), "Adam version");

        if (magic != ADAM_STATE_MAGIC) {
            throw std::runtime_error("Invalid AdamOptimizer checkpoint");
        }
        if (version < 1 || version > ADAM_STATE_VERSION) {
            throw std::runtime_error("Unsupported checkpoint version");
        }

        AdamConfig loaded_config;
        lfs::core::serialization_detail::read_exact(is, &loaded_config.lr, sizeof(loaded_config.lr), "Adam learning rate");
        lfs::core::serialization_detail::read_exact(is, &loaded_config.beta1, sizeof(loaded_config.beta1), "Adam beta1");
        lfs::core::serialization_detail::read_exact(is, &loaded_config.beta2, sizeof(loaded_config.beta2), "Adam beta2");
        lfs::core::serialization_detail::read_exact(is, &loaded_config.eps, sizeof(loaded_config.eps), "Adam epsilon");
        lfs::core::serialization_detail::read_exact(
            is, &loaded_config.growth_factor, sizeof(loaded_config.growth_factor), "Adam growth factor");
        lfs::core::serialization_detail::read_exact(
            is, &loaded_config.initial_capacity, sizeof(loaded_config.initial_capacity), "Adam initial capacity");
        if (!std::isfinite(loaded_config.lr) || loaded_config.lr < 0.0f ||
            !std::isfinite(loaded_config.beta1) || loaded_config.beta1 < 0.0 || loaded_config.beta1 >= 1.0 ||
            !std::isfinite(loaded_config.beta2) || loaded_config.beta2 < 0.0 || loaded_config.beta2 >= 1.0 ||
            !std::isfinite(loaded_config.eps) || loaded_config.eps <= 0.0 ||
            !std::isfinite(loaded_config.growth_factor) || loaded_config.growth_factor < 1.0f ||
            loaded_config.initial_capacity > lfs::core::MAX_CHECKPOINT_GAUSSIANS) {
            throw std::runtime_error("Invalid AdamOptimizer checkpoint configuration");
        }

        const auto type_from_name = [](const std::string_view name) -> std::optional<ParamType> {
            if (name == "means")
                return ParamType::Means;
            if (name == "sh0")
                return ParamType::Sh0;
            if (name == "shN")
                return ParamType::ShN;
            if (name == "scaling")
                return ParamType::Scaling;
            if (name == "rotation")
                return ParamType::Rotation;
            if (name == "opacity")
                return ParamType::Opacity;
            return std::nullopt;
        };

        uint32_t num_param_lrs = 0;
        lfs::core::serialization_detail::read_exact(
            is, &num_param_lrs, sizeof(num_param_lrs), "Adam parameter learning-rate count");
        if (num_param_lrs > all_param_types().size())
            throw std::runtime_error("Invalid AdamOptimizer checkpoint: too many parameter learning rates");
        for (uint32_t i = 0; i < num_param_lrs; ++i) {
            uint32_t name_len = 0;
            lfs::core::serialization_detail::read_exact(
                is, &name_len, sizeof(name_len), "Adam parameter name length");
            if (name_len == 0 || name_len > 16)
                throw std::runtime_error("Invalid AdamOptimizer checkpoint: parameter name length is out of bounds");
            std::string name(name_len, '\0');
            lfs::core::serialization_detail::read_exact(is, name.data(), name_len, "Adam parameter name");
            double lr = 0.0;
            lfs::core::serialization_detail::read_exact(is, &lr, sizeof(lr), "Adam parameter learning rate");
            if (!type_from_name(name) || !std::isfinite(lr) || lr < 0.0 ||
                !loaded_config.param_lrs.emplace(name, lr).second) {
                throw std::runtime_error("Invalid AdamOptimizer checkpoint: invalid parameter learning rate");
            }
        }

        uint32_t num_states = 0;
        lfs::core::serialization_detail::read_exact(is, &num_states, sizeof(num_states), "Adam state count");
        if (num_states > all_param_types().size())
            throw std::runtime_error("Invalid AdamOptimizer checkpoint: too many states");

        std::array<std::unique_ptr<AdamParamState>, kNumParamTypes> loaded_states{};
        for (uint32_t i = 0; i < num_states; ++i) {
            uint32_t name_len = 0;
            lfs::core::serialization_detail::read_exact(is, &name_len, sizeof(name_len), "Adam state name length");
            if (name_len == 0 || name_len > 16)
                throw std::runtime_error("Invalid AdamOptimizer checkpoint: state name length is out of bounds");
            std::string name(name_len, '\0');
            lfs::core::serialization_detail::read_exact(is, name.data(), name_len, "Adam state name");
            const auto maybe_type = type_from_name(name);
            if (!maybe_type || loaded_states[param_index(*maybe_type)] != nullptr)
                throw std::runtime_error("Invalid AdamOptimizer checkpoint: unknown or duplicate state name");

            auto state_ptr = std::make_unique<AdamParamState>();
            auto& state = *state_ptr;
            lfs::core::serialization_detail::read_exact(is, &state.step_count, sizeof(state.step_count), "Adam step count");
            lfs::core::serialization_detail::read_exact(is, &state.capacity, sizeof(state.capacity), "Adam state capacity");
            lfs::core::serialization_detail::read_exact(is, &state.size, sizeof(state.size), "Adam state size");
            if (state.step_count < 0 || state.size > state.capacity)
                throw std::runtime_error("Invalid AdamOptimizer checkpoint: inconsistent state bounds");

            // v3 introduces per-state joint_bits; v1/v2 are always legacy (joint_bits=0).
            int32_t joint_bits = 0;
            if (version >= 3) {
                lfs::core::serialization_detail::read_exact(
                    is, &joint_bits, sizeof(joint_bits), "Adam joint_bits");
                if (joint_bits != 0 && joint_bits != 8 && joint_bits != 16)
                    throw std::runtime_error("Invalid AdamOptimizer checkpoint: unsupported joint_bits");
            }
            state.joint_bits = joint_bits;

            const bool is_shN = (name == "shN");
            const ParamType ptype = *maybe_type;
            const auto& parameter = get_param(ptype);
            // shN state.size is always float4-swizzle cells, never q16 u16 cells.
            // After a fused step the heal sets state.size = float_layout; strategy re-quant
            // before deserialize leaves parameter.shape()[0] as u16 count — do not compare
            // those units.
            const auto layout_rest =
                static_cast<uint32_t>(splat_data_.max_sh_coeffs_rest());
            size_t expected_state_size = parameter.shape()[0];
            if (is_shN) {
                if (version == 1) {
                    expected_state_size = static_cast<size_t>(splat_data_.size());
                } else {
                    expected_state_size = lfs::core::sh_swizzled_float_count(
                        static_cast<size_t>(splat_data_.size()), layout_rest);
                }
            }
            if (!parameter.is_valid() || state.size != expected_state_size)
                throw std::runtime_error("Invalid AdamOptimizer checkpoint: state size does not match model");

            if (version == 1 || !state.is_joint()) {
                throw std::runtime_error(
                    "AdamOptimizer checkpoint uses removed legacy moment codec; "
                    "retrain or convert to joint (u,log_s) checkpoints");
            }
            if (state.is_joint()) {
                // v3 joint: packed (u,log_s) bytes + float4 bounds per 256-splat block.
                is >> state.exp_avg >> state.joint_bounds;
                const size_t primitive_rows = static_cast<size_t>(splat_data_.size());
                const int bpc = joint_adam::bytes_per_cell(state.joint_bits);
                if (bpc <= 0 ||
                    state.exp_avg.dtype() != lfs::core::DataType::UInt8 ||
                    !state.joint_bounds.is_valid() ||
                    state.joint_bounds.dtype() != lfs::core::DataType::Float32 ||
                    state.joint_bounds.ndim() != 2 || state.joint_bounds.shape()[1] != 4) {
                    throw std::runtime_error("Invalid AdamOptimizer checkpoint: joint moment schema mismatch");
                }
                // Accept grow-only bounds tables (shape >= live blocks). Compaction
                // can leave extra zero blocks; never require strict equality.
                const size_t expected_bounds = joint_adam::n_bounds_for_prims(primitive_rows);
                if (!state.joint_bounds.is_valid() ||
                    state.joint_bounds.shape()[0] < expected_bounds) {
                    throw std::runtime_error("Invalid AdamOptimizer checkpoint: joint bounds size mismatch");
                }
                if (is_shN) {
                    // Packed 1D: one cell per float4-swizzle float, bpc bytes each.
                    const size_t expected_bytes =
                        joint_adam::packed_bytes(
                            lfs::core::sh_swizzled_float_count(primitive_rows, layout_rest), state.joint_bits);
                    if (state.exp_avg.ndim() != 1 || state.exp_avg.numel() != expected_bytes ||
                        state.joint_bits != 8) {
                        throw std::runtime_error("Invalid AdamOptimizer checkpoint: joint shN packed shape mismatch");
                    }
                } else {
                    // Contiguous [N, C*bpc]; joint non-SH uses 16-bit cells.
                    size_t row_elems = 1;
                    for (size_t d = 1; d < parameter.shape().rank(); ++d)
                        row_elems *= parameter.shape()[d];
                    if (state.joint_bits != 16 ||
                        state.exp_avg.ndim() != 2 ||
                        state.exp_avg.shape()[0] != parameter.shape()[0] ||
                        state.exp_avg.shape()[1] != row_elems * static_cast<size_t>(bpc)) {
                        throw std::runtime_error("Invalid AdamOptimizer checkpoint: joint packed shape mismatch");
                    }
                }
            }

            // Serialized capacity is advisory and may be attacker-controlled.
            // The validated checkpoint max_cap is reserved by load_checkpoint
            // after all state has parsed successfully.
            // SH size/capacity are float cells; serialized packed tensor sizes are bytes.
            state.capacity = state.size;
            loaded_states[param_index(ptype)] = std::move(state_ptr);
        }

        const auto cpu_decode_finished = std::chrono::steady_clock::now();
        // Tensor::to(CUDA, stream) rehomes onto that handle; do not destroy it.
        const lfs::core::TensorExecutionTarget upload_stream = lfs::core::TensorExecutionTarget::current();
        for (auto& state_ptr : loaded_states) {
            if (!state_ptr)
                continue;
            auto& state = *state_ptr;
            auto upload = [&](lfs::core::Tensor& tensor) {
                if (!tensor.is_valid() ||
                    tensor.device() == lfs::core::Device::GPU) {
                    return;
                }
                tensor = tensor.to(lfs::core::Device::GPU, upload_stream);
            };
            upload(state.exp_avg);
            upload(state.joint_bounds);
        }
        if (!upload_stream.is_default_queue()) {
            lfs::core::TensorCompletion completion;
            for (const auto& state_ptr : loaded_states) {
                if (!state_ptr)
                    continue;
                if (state_ptr->exp_avg.is_valid())
                    completion.include(state_ptr->exp_avg);
                if (state_ptr->joint_bounds.is_valid())
                    completion.include(state_ptr->joint_bounds);
            }
            completion.wait();
        }
        const auto gpu_upload_finished = std::chrono::steady_clock::now();

        loaded_config.sh_warmup = config_.sh_warmup;
        loaded_config.fixed_geometry = config_.fixed_geometry;
        config_ = std::move(loaded_config);
        sync_param_lr_cache();
        states_ = std::move(loaded_states);
        lazy_last_step_ = {};
        geom_last_step_ = {};
        last_shn_committed_step_ = 0u;
        last_geom_committed_step_ = 0u;
        lazy_shn_standalone_ = false;
        lazy_geom_standalone_ = false;
        zeroed_grad_mask_ = 0u;

        // Gradient buffers are transient and allocated lazily by get_grad().
        const auto milliseconds = [](const auto begin, const auto end) {
            return std::chrono::duration<double, std::milli>(end - begin).count();
        };
        LOG_DEBUG(
            "Adam deserialize stages: states={} cpu_decode={:.3f} ms gpu_upload={:.3f} ms total={:.3f} ms",
            num_states,
            milliseconds(deserialize_started, cpu_decode_finished),
            milliseconds(cpu_decode_finished, gpu_upload_finished),
            milliseconds(deserialize_started, gpu_upload_finished));
        LOG_DEBUG("Deserialized AdamOptimizer: {} states", num_states);
    }

    void AdamOptimizer::adopt_checkpoint_state(AdamOptimizer& loaded) noexcept {
        static_assert(std::is_nothrow_move_assignable_v<AdamConfig>);
        static_assert(std::is_nothrow_move_assignable_v<decltype(states_)>);
        config_ = std::move(loaded.config_);
        param_lr_values_ = loaded.param_lr_values_;
        param_lr_set_ = loaded.param_lr_set_;
        states_ = std::move(loaded.states_);
        frozen_lr_scale_ = loaded.frozen_lr_scale_;
        lazy_last_step_ = {};
        geom_last_step_ = {};
        last_shn_committed_step_ = 0u;
        last_geom_committed_step_ = 0u;
        lazy_shn_standalone_ = false;
        lazy_geom_standalone_ = false;
        zeroed_grad_mask_ = 0u;
    }

    void AdamOptimizer::reserve_capacity(const size_t capacity) {
        using namespace joint_adam;
        lazy_reserved_capacity_ = std::max(lazy_reserved_capacity_, capacity);
        if (lazy_last_step_.is_valid() && capacity > lazy_last_step_.capacity()) {
            reserve_tensor_rows(lazy_last_step_, capacity);
        }
        if (geom_last_step_.is_valid() && capacity > geom_last_step_.capacity()) {
            reserve_tensor_rows(geom_last_step_, capacity);
        }

        for (const auto type : all_param_types()) {
            auto* state_ptr = states_[param_index(type)].get();
            if (!state_ptr)
                continue;
            auto& state = *state_ptr;
            const bool is_shN = (type == ParamType::ShN);
            // Moments use float-count capacity for swizzled shN, primitive rows otherwise.
            // Scales / joint_bounds are always per-primitive (bounds table is ceil(N/256)).
            const size_t target_capacity =
                is_shN ? lfs::core::sh_swizzled_float_count(
                             capacity,
                             static_cast<uint32_t>(splat_data_.max_sh_coeffs_rest()))
                       : capacity;

            if (target_capacity > 0) {
                if (state.is_joint()) {
                    const int bpc = bytes_per_cell(state.joint_bits);
                    if (state.exp_avg.is_valid() && bpc > 0) {
                        if (is_shN) {
                            // Packed 1D: capacity is in packed bytes (floats * bpc).
                            reserve_tensor_rows(state.exp_avg, joint_adam::packed_bytes(target_capacity, state.joint_bits));
                        } else {
                            // Contiguous [N, C*bpc]: capacity is in rows.
                            reserve_tensor_rows(state.exp_avg, target_capacity);
                        }
                    }
                } else {
                    if (state.exp_avg.is_valid())
                        reserve_tensor_rows(state.exp_avg, target_capacity);
                }
                if (state.grad.is_valid())
                    reserve_tensor_rows(state.grad, target_capacity);
                state.capacity = std::max(state.capacity, target_capacity);
            }

            if (state.is_joint() && state.joint_bounds.is_valid()) {
                const size_t bounds_cap = n_bounds_for_prims(capacity);
                if (bounds_cap > state.joint_bounds.capacity())
                    reserve_tensor_rows(state.joint_bounds, bounds_cap);
            }
        }
    }

    void AdamOptimizer::reset_state(const ParamType type) {
        auto* state = get_state_mutable(type);
        if (!state || !state->exp_avg.is_valid()) {
            return;
        }

        // All-zero packed + bounds → free zero moments (joint only).
        state->exp_avg.zero_();
        if (state->joint_bounds.is_valid())
            state->joint_bounds.zero_();
        state->step_count = 0;
        if (type == ParamType::ShN) {
            if (lazy_last_step_.is_valid())
                lazy_last_step_.zero_();
            last_shn_committed_step_ = 0u;
            lazy_shn_standalone_ = false;
        } else if (type == ParamType::Means || type == ParamType::Sh0 || type == ParamType::Rotation) {
            if (geom_last_step_.is_valid())
                geom_last_step_.zero_();
            last_geom_committed_step_ = 0u;
            lazy_geom_standalone_ = false;
        }
    }

    void AdamOptimizer::reset_all_states() {
        for (const auto type : all_param_types())
            reset_state(type);
    }

} // namespace lfs::training
