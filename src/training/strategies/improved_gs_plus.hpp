/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "istrategy.hpp"
#include "lfs/training/ops/mcmc.hpp"
#include "lfs/training/ops/mrnf.hpp"

#include "optimizer/adam_optimizer.hpp"
#include "optimizer/scheduler.hpp"
#include "strategy_utils.hpp"
#include "trainer.hpp"

#include <cassert>
#include <vector>

namespace lfs::training::sh_value {
    class ShNMutationBatch;
}

class CropDampingStrategyTest_IgsPlusRejectedRowsAreNeverSampledAtZeroScale_Test;
class MRNFStrategyTest_FreeSlotCountIsExactPastFloat32Precision_Test;

namespace lfs::training {

    class ImprovedGSPlus : public IStrategy, public ICheckpointStateAdopter, public ITemporalTrainingStrategy {
    public:
        ImprovedGSPlus() = delete;

        explicit ImprovedGSPlus(lfs::core::SplatData& splat_data);
        ~ImprovedGSPlus() override;
        void initialize_temporal_motion(std::span<const TemporalMotion> motion) override;
        [[nodiscard]] TemporalMotionState* temporal_motion() const override { return _temporal_motion.get(); }
        void restore_temporal_motion(std::unique_ptr<TemporalMotionState> motion) override;

        // Preventing Move & copy operators
        ImprovedGSPlus(const ImprovedGSPlus&) = delete;
        ImprovedGSPlus& operator=(const ImprovedGSPlus&) = delete;
        ImprovedGSPlus(ImprovedGSPlus&&) = delete;
        ImprovedGSPlus& operator=(ImprovedGSPlus&&) = delete;

        // IStrategy interface implementation

        void initialize(const lfs::core::param::OptimizationParameters& optimParams) override;

        void pre_step(int iter, RenderOutput& render_output) override;

        void post_backward(int iter, RenderOutput& render_output) override;

        void step(int iter) override;

        bool is_refining(int iter) const override;

        void for_each_gaussian_row(const std::function<void(lfs::core::Tensor&)>& visit) override;

        lfs::core::SplatData& get_model() override { return *_splat_data; }
        const lfs::core::SplatData& get_model() const override { return *_splat_data; }

        void remove_gaussians(const lfs::core::Tensor& mask) override;

        // IStrategy interface - optimizer access
        AdamOptimizer& get_optimizer() override {
            assert(_optimizer);
            return *_optimizer;
        }
        const AdamOptimizer& get_optimizer() const override {
            assert(_optimizer);
            return *_optimizer;
        }

        // Serialization for checkpoints
        void serialize(std::ostream& os) const override;
        void deserialize(std::istream& is) override;
        bool has_checkpoint_runtime_state() const noexcept override { return static_cast<bool>(_optimizer); }
        bool can_adopt_checkpoint_state(const IStrategy& loaded) const noexcept override;
        void adopt_checkpoint_state(IStrategy& loaded) noexcept override;
        const char* strategy_type() const override { return "igs+"; }

        // Reserve optimizer capacity for future growth (e.g., after checkpoint load)
        void reserve_optimizer_capacity(size_t capacity) override;
        void set_optimization_params(const lfs::core::param::OptimizationParameters& params) override;
        void restart_mean_lr() override;

        lfs::core::Tensor edge_score_scratch(int iter) override;
        void on_edge_score_accumulated(int iter) override;
        void on_edge_score_accumulated_sparse(int iter, const lfs::core::Tensor& visible_rows) override;
        bool fold_step_stats_sparse(int backward_iter, const lfs::core::Tensor& visible_rows) override;

        // Get count of active (non-free) Gaussians
        size_t active_count() const;

        // Get count of free slots available for reuse
        size_t free_count() const;

        // Test hook for densification with quantization.
        void densify_for_test(const lfs::core::Tensor& scores, const int64_t allocation_budget) {
            LAS_densify(scores, allocation_budget, free_count());
        }

    private:
        const lfs::gpu_ops::McmcOps& mcmc_ops() const;
        const lfs::gpu_ops::McmcOps* mcmc_ops_ = nullptr;
        const lfs::gpu_ops::MrnfOps& mrnf_ops() const;
        const lfs::gpu_ops::MrnfOps* mrnf_ops_ = nullptr;
        std::unique_ptr<TemporalMotionState> _temporal_motion;
        friend class ::CropDampingStrategyTest_IgsPlusRejectedRowsAreNeverSampledAtZeroScale_Test;
        friend class ::MRNFStrategyTest_FreeSlotCountIsExactPastFloat32Precision_Test;

        // Helper Functions
        inline const int64_t get_current_budget() const noexcept { return _budget_schedule[_current_step + 1]; }
        std::vector<int64_t> get_count_array();

        void ensure_error_score_shape();
        [[nodiscard]] lfs::core::Tensor damp_densification_scores(
            const lfs::core::Tensor& scores) const;
        // Consumes both score buffers: they are normalized and combined in place.
        void densify_with_score(lfs::core::Tensor& edge_scores, lfs::core::Tensor& error_scores, const int64_t budget);
        void LAS_densify(const lfs::core::Tensor& scores, const int64_t allocation_budget, size_t free_slots);

        void reset_opacity();
        void opacity_prune(const int iter);
        void remove(const lfs::core::Tensor& is_prune);
        void mark_as_free(const lfs::core::Tensor& indices);

        std::pair<lfs::core::Tensor, int64_t> fill_free_slots_with_data(
            const lfs::core::Tensor& positions,
            const lfs::core::Tensor& rotations,
            const lfs::core::Tensor& scales,
            const lfs::core::Tensor& sh0,
            const lfs::core::Tensor& shN,
            const lfs::core::Tensor& opacities,
            int64_t count,
            lfs::training::sh_value::ShNMutationBatch* shn_batch = nullptr,
            const lfs::core::Tensor* precomputed_free_indices = nullptr,
            size_t* precomputed_free_offset = nullptr);

        struct PendingFailureSnapshot {
            bool valid = false;
            int iter = -1;
            int64_t size_before = 0;
            int64_t active_before = 0;
            int64_t free_before = 0;
            int64_t budget = 0;
            int64_t budget_for_alloc = 0;
            int64_t candidate_budget = 0;
            int64_t selectable = 0;
            int64_t selected = 0;
            int64_t num_filled = 0;
            int64_t num_appended = 0;
            int64_t active_after = 0;
            int64_t free_after = 0;
            float sampled_scale_p95 = 0.0f;
            float sampled_scale_max = 0.0f;
            float sampled_scale_exp_max = 0.0f;
        };

        // Auxiliary variables
        int64_t _initial_points;
        int _current_step;
        int _total_steps;

        std::vector<int64_t> _budget_schedule;

        // Member variables
        std::unique_ptr<AdamOptimizer> _optimizer;
        std::unique_ptr<ExponentialLR> _scheduler;
        lfs::core::SplatData* _splat_data;
        std::unique_ptr<const lfs::core::param::OptimizationParameters> _params;

        // Pre-computed edge scores for non-blocking densification
        lfs::core::Tensor _precomputed_scores;
        lfs::core::Tensor _edge_score_sum;
        lfs::core::Tensor _edge_view_scores;
        int _edge_sample_count = 0;
        bool _edge_view_scores_clean = false;
        bool _step_stats_folded_sparse = false;
        lfs::core::Tensor _error_score_max;
        bool _precompute_valid = false;

        // Free slot tracking - bool tensor [capacity], true = slot is free for reuse
        lfs::core::Tensor _free_mask;
        PendingFailureSnapshot _pending_failure_snapshot;
    };
} // namespace lfs::training
