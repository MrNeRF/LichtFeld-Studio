/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <optional>

#include "core/parameters.hpp"
#include "core/schedule_policy.hpp"
#include "core/splat_data.hpp"
#include "core/tensor_execution.hpp"
#include "lfs/training/screen_share.cuh"
#include "optimizer/adam_optimizer.hpp"
#include "optimizer/scheduler.hpp"
#include <cstdint>
#include <functional>
#include <memory>
#include <type_traits>
#include <vector>

namespace lfs::training {

    // Row counts of every row-indexed training tensor before a refine. Growth
    // only appends rows, and each append is whole, so a refine that runs out of
    // VRAM part way can be undone by cutting each tensor back to its count.
    class RefineRowSnapshot {
    public:
        using StrategyRows = std::function<void(const std::function<void(lfs::core::Tensor&)>&)>;

        RefineRowSnapshot(lfs::core::SplatData& splat, AdamOptimizer& optimizer, const StrategyRows& strategy_rows);

        // False when a model or optimizer tensor lost rows, which growth never does.
        [[nodiscard]] bool restore() const;

    private:
        struct Rows {
            lfs::core::Tensor* tensor;
            std::size_t rows;
            bool valid;
            bool may_shrink;
        };
        std::vector<Rows> tensors_;
        std::vector<std::pair<AdamParamState*, std::size_t>> state_sizes_;
        lfs::core::SplatData* splat_;
    };

    // Initialize Gaussians (move to GPU, pre-allocate capacity, etc.)
    void initialize_gaussians(lfs::core::SplatData& splat_data, int max_cap = 0);

    // Learning-rate factor of a parameter group: SchedulePolicy::lr_boost for opacity, scale, SH-rest and rotation, 1 for
    // means and sh0.
    [[nodiscard]] double fast_group_lr_boost(
        const lfs::core::param::SchedulePolicy& schedule,
        ParamType type);

    // Create optimizer for splat data
    std::unique_ptr<AdamOptimizer> create_optimizer(
        lfs::core::SplatData& splat_data,
        const lfs::core::param::OptimizationParameters& params);

    // Create exponential LR scheduler
    std::unique_ptr<ExponentialLR> create_scheduler(
        const lfs::core::param::OptimizationParameters& params,
        AdamOptimizer& optimizer);

    // Decay per step that takes a rate restarted now to `final_fraction` of itself by the last iteration.
    [[nodiscard]] double restart_decay_gamma(
        const lfs::core::param::OptimizationParameters& params,
        const AdamOptimizer& optimizer,
        double final_fraction);

    // Rows to remove at random so the live rows fit `max_cap`, as a run whose model starts above its cap keeps a random
    // subset; never a frozen or deleted row. None when they fit.
    [[nodiscard]] std::optional<lfs::core::Tensor> rows_over_cap(const lfs::core::SplatData& splat_data, int max_cap);

    [[nodiscard]] double forecast_arena_bytes(const FastGSPhaseMemory& memory, size_t rows);
    [[nodiscard]] double forecast_arena_bytes(const FastGSPhaseEnvelope& envelope, size_t rows);
    [[nodiscard]] double marginal_gaussian_bytes(size_t rows, size_t ledger_bytes, size_t additional_per_row,
                                                 const FastGSPhaseMemory& memory, size_t growth = 1);
    [[nodiscard]] double marginal_gaussian_bytes(size_t rows, size_t ledger_bytes, size_t additional_per_row,
                                                 const FastGSPhaseEnvelope& envelope, size_t growth = 1);

    // Gaussians the device can still add without running the rasterizer out
    // of memory. Each new Gaussian costs its persistent state (parameters,
    // optimizer moments, gradients, strategy buffers) and its share of the
    // variable part of the rasterizer arena; a strategy step that briefly holds
    // a second copy of one per-Gaussian buffer (compaction) passes that buffer's
    // bytes as transient_bytes_per_gaussian; refines measured by
    // RefineVramWindow raise it to what they took. A pool reserve plus the
    // larger of the arena's growth headroom and the refine transient is never
    // planned for. SIZE_MAX when the device cannot be queried.
    [[nodiscard]] size_t vram_growth_limit(const lfs::core::SplatData& splat_data,
                                           const AdamOptimizer* optimizer,
                                           size_t transient_bytes_per_gaussian = 0,
                                           size_t additional_state_bytes_per_gaussian = 0);

    // Brackets one refine (prune, relocate, grow, split) so later growth plans
    // for what refines really take. The tensor pool's peak reservation during
    // the refine, beyond what it held when the refine began, is the refine's
    // transient VRAM; vram_growth_limit keeps that much, per Gaussian of the
    // grown model, free. A refine that fit only after pressure relief raises
    // the growth reserve, as a recovered forward OOM does. Not nestable; one
    // window per refine.
    class RefineVramWindow {
    public:
        explicit RefineVramWindow(const lfs::core::SplatData& splat_data, AdamOptimizer* optimizer = nullptr);
        ~RefineVramWindow();
        RefineVramWindow(const RefineVramWindow&) = delete;
        RefineVramWindow& operator=(const RefineVramWindow&) = delete;

    private:
        const lfs::core::SplatData& splat_data_;
        AdamOptimizer* optimizer_;
        std::uint64_t pressure_episodes_ = 0;
    };

    // Samples, every few iterations, what one training step takes from the
    // tensor pool outside refines, and hands the rasterizer arena that much
    // (plus a margin) as the free VRAM to keep when it grows.
    class FrameVramProbe {
    public:
        explicit FrameVramProbe(int iter);
        ~FrameVramProbe();
        FrameVramProbe(const FrameVramProbe&) = delete;
        FrameVramProbe& operator=(const FrameVramProbe&) = delete;

    private:
        size_t start_used_ = 0;
        size_t refines_ = 0;
        bool active_ = false;
    };

    // Transient refine VRAM per Gaussian that growth currently plans for.
    [[nodiscard]] size_t refine_transient_bytes_per_gaussian();

    // The tensor pool's peak reservation over the run. Refine windows restart
    // the pool's own high-water mark; this folds the earlier peaks back in.
    [[nodiscard]] size_t tensor_pool_reserved_high_bytes();
    // Same for the pool's peak use, which frame probes restart.
    [[nodiscard]] size_t tensor_pool_used_high_bytes();
    // Idle tensor-pool bytes a refine may leave cached. With ample free VRAM the next steps reuse the blocks; a tight
    // device gets them back at once.
    [[nodiscard]] size_t refine_trim_threshold_bytes();
    // Starts both peaks over from what the pool holds now, so the next run reports its own.
    void restart_tensor_pool_high_marks();

    // Logs (once per 1% of model growth) that VRAM granted fewer new
    // Gaussians than the strategy requested.
    void note_vram_growth_limit(const lfs::core::SplatData& splat_data, const AdamOptimizer* optimizer,
                                size_t granted, size_t requested);

    // Clamps a growth request to vram_growth_limit and logs when VRAM, not the
    // strategy, decided how far the model grows.
    [[nodiscard]] size_t clamp_growth_to_vram(size_t requested,
                                              const lfs::core::SplatData& splat_data,
                                              const AdamOptimizer* optimizer,
                                              size_t transient_bytes_per_gaussian = 0,
                                              size_t additional_state_bytes_per_gaussian = 0);

    // Build the row mask for splats loaded via --add-splat ... --freeze.
    // Invalid/empty means no frozen rows for the requested size.
    // GPU mask is cached and rebuilt only when frozen ranges or N change
    // (no host vector + H2D on the steady inject_noise path).
    lfs::core::Tensor make_frozen_mask(
        const lfs::core::SplatData& splat_data,
        size_t n,
        lfs::core::Device device);

    /// Test/telemetry: times make_frozen_mask rebuilt the GPU cache.
    [[nodiscard]] std::uint64_t frozen_mask_rebuild_count() noexcept;
    void reset_frozen_mask_rebuild_count() noexcept;

    lfs::core::Tensor make_trainable_mask(
        const lfs::core::SplatData& splat_data,
        size_t n,
        lfs::core::Device device);

    lfs::core::Tensor exclude_frozen_from_mask(
        const lfs::core::SplatData& splat_data,
        const lfs::core::Tensor& mask);

    lfs::core::Tensor zero_frozen_scores(
        const lfs::core::SplatData& splat_data,
        const lfs::core::Tensor& scores);

    void zero_frozen_scores_inplace(
        const lfs::core::SplatData& splat_data,
        lfs::core::Tensor& scores);

    // Scale crop-rejected row signals without mutating accumulated statistics.
    // Invalid crop mask and scale 1 return the original tensor without device work.
    lfs::core::Tensor apply_crop_damping_to_scores(
        const AdamOptimizer& optimizer,
        const lfs::core::Tensor& scores);

    // Weighted picks split by the crop box growth share: roi_count picks come from ROI rows and
    // rest_count from the others. A side with too few positive weights hands its leftover to
    // the other side unless its share is exactly 0 or 1.
    struct RoiGrowthSplit {
        lfs::core::Tensor roi_weights;
        lfs::core::Tensor rest_weights;
        int64_t roi_count = 0;
        int64_t rest_count = 0;
        int64_t roi_nnz = 0;
        int64_t rest_nnz = 0;
    };
    // nullopt when no crop box ROI is active.
    [[nodiscard]] std::optional<RoiGrowthSplit> split_growth_by_roi(
        const AdamOptimizer& optimizer,
        const lfs::core::Tensor& weights,
        int64_t k);

    // Whether zero_frozen_scores, apply_crop_damping_to_scores or
    // roi_share_sampling_weights can change a score.
    [[nodiscard]] bool reshapes_sampling_scores(const lfs::core::SplatData& splat_data,
                                                const AdamOptimizer& optimizer);

    // Sampling weights rescaled so ROI rows hold the growth share of the total weight, for
    // samplers that draw with replacement. Unchanged when no crop box ROI is active.
    [[nodiscard]] lfs::core::Tensor roi_share_sampling_weights(
        const AdamOptimizer& optimizer,
        const lfs::core::Tensor& weights);

    size_t frozen_row_count(const lfs::core::SplatData& splat_data, size_t n);

    // Refresh the topology-derived mask without changing the configured LR scale.
    void apply_frozen_ranges_to_optimizer(
        const lfs::core::SplatData& splat_data,
        AdamOptimizer& optimizer);

    // Configure the LR scale and refresh the topology-derived mask.
    void apply_frozen_ranges_to_optimizer(
        const lfs::core::SplatData& splat_data,
        AdamOptimizer& optimizer,
        float freeze_lr_scale);

    void remap_frozen_ranges_after_compaction(
        lfs::core::SplatData& splat_data,
        const lfs::core::Tensor& kept_old_indices,
        size_t old_size);

    // Returns the fused MCMC-style dead mask:
    // opacity <= min_opacity OR ||rotation||^2 < 1e-8.
    lfs::core::Tensor compute_dead_mask_from_opacity_and_rotation(
        const lfs::core::Tensor& opacities,
        const lfs::core::Tensor& rotations,
        float min_opacity);

    // Returns a mask for rows whose quaternion magnitude is near zero:
    // ||rotation||^2 < 1e-8.
    lfs::core::Tensor compute_near_zero_rotation_mask(
        const lfs::core::Tensor& rotations);

    /**
     * Grow-only N-row densify scratch for masks and weights.
     * Initially sized to the model's reserved capacity so refine does not
     * over-allocate against the configured max cap from iteration zero.
     */
    struct DensifyNScratch {
        lfs::core::Tensor f32_a;  // weights / scores
        lfs::core::Tensor bool_a; // masks
        size_t n_capacity = 0;
        size_t n_required = 0;

        void ensure_n(size_t n, lfs::core::Device device);

        /// Resident capacity bytes (f32×1 + bool×1 at high-water).
        [[nodiscard]] std::size_t resident_bytes() const noexcept {
            std::size_t bytes = 0;
            if (n_capacity > 0) {
                bytes += n_capacity * (sizeof(float) + sizeof(bool));
            }
            return bytes;
        }

        /// Peak logical rows requested from the grow-only backing buffers.
        [[nodiscard]] std::size_t required_bytes() const noexcept {
            return n_required * (sizeof(float) + sizeof(bool));
        }

        // Drop all storage. Not process-static (lives on the strategy), but
        // zeros_direct f32/bool + pool-backed i64 free paths are teardown-safe
        // Call when the owning strategy is reset early.
        void release() noexcept {
            f32_a = {};
            bool_a = {};
            n_capacity = 0;
            n_required = 0;
        }

        [[nodiscard]] lfs::core::Tensor f32_a_view(size_t n) const;
        [[nodiscard]] lfs::core::Tensor bool_a_view(size_t n) const;
    };

    /**
     * Reusable densification child-buffer workspace.
     * Grow-only high-water for LAS second-child attribute buffers (K rows).
     * Avoids per-refine empty() allocs for means/rot/scale/sh0/shN/opacity.
     */
    struct DensifyChildWorkspace {
        lfs::core::Tensor means;     // [cap, 3]
        lfs::core::Tensor rotations; // [cap, 4]
        lfs::core::Tensor scales;    // [cap, 3]
        lfs::core::Tensor sh0;       // [cap, 1, 3] (MRNF) or use sh0_flat
        lfs::core::Tensor sh0_flat;  // [cap, 3] (IGS+)
        lfs::core::Tensor shN;       // [cap, sh_rest, 3]
        lfs::core::Tensor opacities; // [cap]
        size_t capacity = 0;
        size_t required_bytes_high_water = 0;
        size_t sh_rest = 0;
        bool sh0_as_flat = false;

        /// Ensure workspace holds at least K rows (×1.2 growth). Returns views of size K.
        void ensure(size_t K, size_t sh_rest_in, bool use_shN, bool sh0_flat_layout,
                    lfs::core::Device device);

        [[nodiscard]] std::size_t required_bytes() const noexcept;
        [[nodiscard]] std::size_t resident_bytes() const noexcept;

        [[nodiscard]] lfs::core::Tensor means_view(size_t K) const;
        [[nodiscard]] lfs::core::Tensor rotations_view(size_t K) const;
        [[nodiscard]] lfs::core::Tensor scales_view(size_t K) const;
        [[nodiscard]] lfs::core::Tensor sh0_view(size_t K) const;
        [[nodiscard]] lfs::core::Tensor shN_view(size_t K) const;
        [[nodiscard]] lfs::core::Tensor opacities_view(size_t K) const;
    };

    /**
     * grow densification_info / 1D score buffers without full realloc
     * when reserved capacity allows. densification_info is [n_rows,N] with
     * n_rows >= 2 (weight row, then error row), or [N] for n_rows == 1 (the
     * error row alone): when n or n_rows changes we must reallocate (row
     * offsets depend on N); when shape already matches, reuse.
     * For 1D scores: append_zeros into reserved capacity when possible.
     */
    void ensure_densification_info_shape_inplace(
        lfs::core::Tensor& densification_info,
        size_t n,
        lfs::core::Device device,
        size_t n_rows = 2);

    // Rows for strategies that read only the accumulated error: 1 where the backend writes it alone, else 2.
    [[nodiscard]] size_t error_densification_rows();

    // Whether `densification_info` holds an error per Gaussian for n of them.
    [[nodiscard]] bool has_densification_error(const lfs::core::Tensor& densification_info, size_t n);

    void ensure_score_buffer_inplace(
        lfs::core::Tensor& scores,
        size_t n,
        lfs::core::Device device,
        size_t reserve_capacity = 0);

    // [n] Float32 zeros; on CUDA an exact allocation without spare capacity.
    [[nodiscard]] lfs::core::Tensor zero_splat_vector(size_t n, lfs::core::Device device);

    // Grow a 1D splat-tracking vector to `new_n` zero-filled rows, appending in place
    // when reserved capacity suffices and preserving the prefix via zeros_direct otherwise.
    void extend_splat_vector_with_zeros(lfs::core::Tensor& tensor, size_t new_n, size_t capacity);

    inline void ensure_max_screen_share_shape(
        lfs::core::SplatData& splat,
        const size_t n,
        const size_t reserve_capacity = 0) {
        ensure_score_buffer_inplace(
            splat._max_screen_share, n, splat.means().device(), reserve_capacity);
        splat._max_screen_share.set_name("splat.max_screen_share");
    }

    inline void publish_screen_share_cap(
        AdamOptimizer* optimizer,
        lfs::core::SplatData& splat,
        const lfs::core::param::OptimizationParameters& params,
        const float penalty_scale = 1.0f) {
        if (!optimizer) {
            return;
        }
        if (!screen_share_cap_active(params.max_screen_share) ||
            !splat._max_screen_share.is_valid()) {
            optimizer->set_screen_share_cap(nullptr, 0, 0.0f, 0.0f);
            return;
        }
        optimizer->set_screen_share_cap(
            splat._max_screen_share.ptr<float>(),
            static_cast<int>(splat._max_screen_share.numel()),
            params.max_screen_share,
            params.screen_share_penalty * penalty_scale);
    }

    // Runs the current queue after the writes still pending on these GPU tensors. The ones that are not const continue
    // there.
    template <typename... Tensors>
    void continue_on_current_queue(Tensors&... tensors) {
        const auto target = lfs::core::TensorExecutionTarget::current();
        const auto move_over = [&](auto& tensor) {
            if (!tensor.is_valid() || tensor.numel() == 0 || tensor.device() != lfs::core::Device::GPU)
                return;
            tensor.sync_to_stream(target);
            if constexpr (!std::is_const_v<std::remove_reference_t<decltype(tensor)>>)
                tensor.set_stream(target);
        };
        (move_over(tensors), ...);
    }

    // The last optimizer step may still use `rows` on its own queue: the current queue continues after it.
    inline void order_after_step(lfs::core::Tensor& rows, const AdamOptimizer* optimizer) {
        if (!rows.is_valid() || rows.numel() == 0)
            return;
        continue_on_current_queue(rows);
        if (optimizer && optimizer->last_execution_target()) {
            rows.set_stream(*optimizer->last_execution_target());
            continue_on_current_queue(rows);
        }
    }

    /// Zero fp32 Adam grad rows at indices (and ShN via swizzled zero when
    /// layout_rest > 0). Required because strategy::step runs Adam after densify.
    void zero_adam_grads_at_indices(
        AdamOptimizer& optimizer,
        const lfs::core::Tensor& indices,
        uint32_t shN_layout_rest = 0);

} // namespace lfs::training
