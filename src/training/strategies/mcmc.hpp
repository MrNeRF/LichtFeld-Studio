/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "istrategy.hpp"
#include "optimizer/adam_optimizer.hpp"
#include "optimizer/scheduler.hpp"
#include <cassert>
#include <limits>
#include <memory>
#include <span>

class CropDampingStrategyTest_McmcRejectedRowsAreNeverSampledAtZeroScale_Test;

namespace lfs::training {
    struct TemporalMotion;
    class TemporalMotionState;

    /// MCMC-based optimization strategy. SplatData owned by Scene.
    class MCMC : public IStrategy, public ICheckpointStateAdopter, public ITemporalTrainingStrategy {
    public:
        MCMC() = delete;
        /// SplatData must be owned by Scene
        explicit MCMC(lfs::core::SplatData& splat_data);
        ~MCMC() override;

        void initialize_temporal_motion(std::span<const TemporalMotion> motion) override;
        [[nodiscard]] TemporalMotionState* temporal_motion() const override { return _temporal_motion.get(); }
        void restore_temporal_motion(std::unique_ptr<TemporalMotionState> motion) override;

        // Reference member prevents copy/move
        MCMC(const MCMC&) = delete;
        MCMC& operator=(const MCMC&) = delete;
        MCMC(MCMC&&) = delete;
        MCMC& operator=(MCMC&&) = delete;

        // IStrategy interface implementation
        void initialize(const lfs::core::param::OptimizationParameters& optimParams) override;
        void post_backward(int iter, RenderOutput& render_output) override;
        bool is_refining(int iter) const override;
        void step(int iter) override;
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
        const char* strategy_type() const override { return "mcmc"; }

        // Reserve optimizer capacity for future growth (e.g., after checkpoint load)
        void reserve_optimizer_capacity(size_t capacity) override;
        void set_optimization_params(const lfs::core::param::OptimizationParameters& params) override;
        void restart_mean_lr() override;

        // Exposed for testing
        int add_new_gs_test() { return add_new_gs(); }
        int add_new_gs_with_indices_test(const lfs::core::Tensor& sampled_idxs);
        int relocate_gs_test() { return relocate_gs(); }

    private:
        friend class ::CropDampingStrategyTest_McmcRejectedRowsAreNeverSampledAtZeroScale_Test;

        // Helper functions
        lfs::core::Tensor multinomial_sample(const lfs::core::Tensor& weights, int n, bool replacement = true);
        int relocate_gs();
        int add_new_gs();
        // Appends a copy of each sampled row, then splits each source's
        // opacity and scale over it and its copies.
        void append_relocated_copies(const lfs::core::Tensor& sampled_idxs, const lfs::core::Tensor& ratios);
        void inject_noise();
        void update_optimizer_for_relocate(const lfs::core::Tensor& sampled_indices,
                                           const lfs::core::Tensor& dead_indices,
                                           ParamType param_type);
        lfs::core::Tensor get_sampling_weights() const;
        // What the sampler reads: the error scores, floored at 1e-12 as they
        // are read. Only frozen rows, crop damping or an ROI share make it
        // materialize get_sampling_weights().
        struct SamplingWeights {
            lfs::core::Tensor materialized;
            const float* data = nullptr;
            float min_weight = -std::numeric_limits<float>::infinity();
        };
        SamplingWeights sampling_weights() const;
        void ensure_densification_info_shape();

        // Member variables
        std::unique_ptr<AdamOptimizer> _optimizer;
        std::unique_ptr<TemporalMotionState> _temporal_motion;
        std::unique_ptr<ExponentialLR> _scheduler;
        lfs::core::SplatData* _splat_data = nullptr; // Scene-owned
        std::unique_ptr<const lfs::core::param::OptimizationParameters> _params;

        static constexpr float NOISE_LR = 5e5f;

        // State variables
        int _n_max = 0; // max relocation ratio
        lfs::core::Tensor _error_score_max;
        int _error_score_windows = 0;
        int _current_iteration = 0;
    };

} // namespace lfs::training
