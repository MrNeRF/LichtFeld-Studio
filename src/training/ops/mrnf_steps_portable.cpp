/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mrnf_steps_portable.hpp"

#include "core/assert.hpp"
#include "core/tensor_backend.hpp"
#include "mrnf_burial_program.hpp"
#include "mrnf_cells_program.hpp"
#include "mrnf_step_program.hpp"
#include "program_portable.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace lfs::training::portable {
    namespace {
        using core::DataType;
        using core::Device;
        using gpu_ops::Tensor;

        const Program step_program(mrnf_step_program_entries);
        const Program burial_program(mrnf_burial_program_entries);
        const Program cells_program(mrnf_cells_program_entries);

        // Parameters in mrnf_step.slang.
        struct StepParameters {
            uint64_t visible = 0, refine_weight = 0, info = 0, coverage_views = 0, frozen = 0, step_peak = 0, peak = 0;
            uint64_t renders = 0, error = 0, mass = 0, views = 0, window_error = 0, window_mass = 0, window_views = 0;
            uint32_t count = 0, rows = 0, frozen_rows = 0;
            float x = 0, y = 0;
            uint32_t padding = 0;
        };
        static_assert(sizeof(StepParameters) == 136 && offsetof(StepParameters, count) == 112);
        using StepCall = Call<StepParameters, 14>;

        // Settings and Parameters in mrnf_burial.slang.
        struct BurialSettings {
            float nx = 0, ny = 0;
            std::array<float, 3> normal{}, e1{}, e2{};
            float u0 = 0, v0 = 0, inverse_cell = 0;
            float giant_log_size_floor = 0, ray_min_depth = 0, ray_min_plunge_tan = 0;
            float faint_opacity_cutoff = 0;
            float min_projected_views = 0, max_reach = 0, max_window_error_per_view = 0;
            float min_depth = 0, deep_local_min_depth = 0;
            float local = 0, ray_crossing = 0, ray_ignores_window_error = 0, rank_after_dead = 0, kept_only = 0;
        };
        static_assert(sizeof(BurialSettings) == 28 * sizeof(float));
        struct BurialParameters {
            uint64_t error = 0, partials = 0, scale = 0, peak = 0, renders = 0, raw_opacity = 0, prune = 0, free_rows = 0;
            uint64_t frozen = 0, covered_factor = 0, eligible = 0, key = 0, settings = 0, grid = 0, means = 0, log_scales = 0;
            uint64_t ray_depth = 0, rendered_count = 0, window_error = 0, opportunity_error = 0, opportunity_views = 0;
            uint64_t counts = 0, category = 0;
            uint32_t rows = 0, frozen_rows = 0, groups = 0;
            float x = 0, y = 0, z = 0;
        };
        static_assert(sizeof(BurialParameters) == 208 && offsetof(BurialParameters, rows) == 184);
        using BurialCall = Call<BurialParameters, 23>;

        // Parameters in mrnf_cells.slang.
        struct CellParameters {
            uint64_t means = 0, log_scales = 0, raw_opacity = 0, support = 0, free_rows = 0, pruned = 0, candidates = 0;
            uint64_t table = 0, splats = 0, areas = 0, slots = 0, order = 0, accepted = 0;
            uint32_t rows = 0, count = 0, table_mask = 0, minimum_splats = 0;
            float inverse_cell = 0;
            uint32_t minimum_area_low = 0, minimum_area_high = 0, padding = 0;
        };
        static_assert(sizeof(CellParameters) == 136 && offsetof(CellParameters, rows) == 104);
        using CellCall = Call<CellParameters, 13>;

        uint32_t optional_rows(const Tensor& mask, const char* const name) {
            if (!mask.is_valid())
                return 0;
            require(mask, 0, DataType::Bool, name);
            return rows32(mask.numel(), name);
        }

        void fold_step_stats(const Tensor* visible, Tensor& refine_weight, Tensor& info, Tensor& coverage_views,
                             const Tensor& frozen, Tensor& step_peak, Tensor& peak, Tensor& renders,
                             const float inverse_peak_scale) {
            const bool folds_error = refine_weight.is_valid() && info.is_valid();
            const bool folds_peak = step_peak.is_valid() && peak.is_valid() && renders.is_valid();
            if (!folds_error && !folds_peak)
                return;
            const Tensor& anchor = folds_error ? refine_weight : peak;
            const size_t rows = anchor.numel();
            const size_t count = visible ? visible->numel() : rows;
            if (rows == 0 || count == 0)
                return;
            StepCall call;
            auto& p = call.values;
            p.rows = rows32(rows, "MRNF rows");
            p.count = rows32(count, "MRNF visible rows");
            p.x = inverse_peak_scale;
            if (visible) {
                require(*visible, count, DataType::UInt32, "MRNF visible rows");
                call.read(offsetof(StepParameters, visible), *visible);
            }
            p.frozen_rows = optional_rows(frozen, "MRNF frozen rows");
            call.read(offsetof(StepParameters, frozen), frozen);
            if (folds_error) {
                require(refine_weight, rows, DataType::Float32, "MRNF refine weights");
                require(info, 4 * rows, DataType::Float32, "MRNF densification rows");
                require_optional(coverage_views, rows, DataType::Float32, "MRNF coverage views");
                call.write(offsetof(StepParameters, refine_weight), refine_weight);
                call.write(offsetof(StepParameters, info), info);
                call.write(offsetof(StepParameters, coverage_views), coverage_views);
            }
            if (folds_peak) {
                require(step_peak, rows, DataType::Float32, "MRNF step peak");
                require(peak, rows, DataType::Float32, "MRNF blend peak");
                require(renders, rows, DataType::Float32, "MRNF renders");
                call.write(offsetof(StepParameters, step_peak), step_peak);
                call.write(offsetof(StepParameters, peak), peak);
                call.write(offsetof(StepParameters, renders), renders);
            }
            call.run_rows(step_program, "fold_step_stats", anchor, count);
        }

        BurialSettings envelope_settings(const gpu_ops::SupportEnvelope& envelope) {
            const auto& heights = envelope.heights;
            LFS_ASSERT_MSG(heights.shape().rank() == 2, "MRNF support envelope heights must be [nx, ny]");
            require(heights, 1, DataType::Float32, "MRNF support envelope heights");
            return {.nx = static_cast<float>(heights.shape()[0]),
                    .ny = static_cast<float>(heights.shape()[1]),
                    .normal = envelope.normal,
                    .e1 = envelope.e1,
                    .e2 = envelope.e2,
                    .u0 = envelope.u0,
                    .v0 = envelope.v0,
                    .inverse_cell = envelope.inverse_cell};
        }

        Tensor upload(const BurialSettings& settings) {
            const auto* const first = reinterpret_cast<const float*>(&settings);
            constexpr size_t count = sizeof(BurialSettings) / sizeof(float);
            return Tensor::from_vector(std::vector<float>(first, first + count), {count}, Device::GPU);
        }

        // Binds what burial needs and returns the uploaded settings, invalid when nothing can be buried.
        Tensor bind_growth(BurialCall& call, const gpu_ops::BurialGrowth& burial, const size_t rows) {
            if (!burial.envelope.heights.is_valid() || !burial.means.is_valid() || !burial.log_scales.is_valid() ||
                !burial.raw_opacity.is_valid() || !burial.ray_depth_state.is_valid())
                return {};
            require(burial.means, 3 * rows, DataType::Float32, "MRNF means");
            require(burial.log_scales, 3 * rows, DataType::Float32, "MRNF log scales");
            require(burial.raw_opacity, rows, DataType::Float32, "MRNF raw opacities");
            require(burial.ray_depth_state, 6 * rows, DataType::Float32, "MRNF ray-depth state");
            auto settings = envelope_settings(burial.envelope);
            settings.giant_log_size_floor = burial.giant_log_size_floor;
            settings.ray_min_depth = burial.ray_min_depth;
            settings.ray_min_plunge_tan = burial.ray_min_plunge_tan;
            settings.faint_opacity_cutoff = burial.faint_opacity_cutoff;
            call.read(offsetof(BurialParameters, grid), burial.envelope.heights);
            call.read(offsetof(BurialParameters, means), burial.means);
            call.read(offsetof(BurialParameters, log_scales), burial.log_scales);
            call.read(offsetof(BurialParameters, raw_opacity), burial.raw_opacity);
            call.read(offsetof(BurialParameters, ray_depth), burial.ray_depth_state);
            return upload(settings);
        }

        void fold_need(Tensor& error, const Tensor* scale, const float host_scale, const float maximum, const float power,
                       const gpu_ops::BurialGrowth* burial) {
            const core::GpuBackendScope scope(backend_of(error));
            BurialCall call;
            auto& p = call.values;
            p.rows = rows32(error.numel(), "MRNF need");
            p.x = host_scale;
            p.y = maximum;
            p.z = power;
            Tensor settings;
            if (burial)
                settings = bind_growth(call, *burial, error.numel());
            call.read(offsetof(BurialParameters, settings), settings);
            call.write(offsetof(BurialParameters, error), error);
            if (scale)
                call.write(offsetof(BurialParameters, scale), *scale);
            call.run_rows(burial_program, "fold_need", error, error.numel());
        }
    } // namespace

    void fold_step_stats_sparse(const Tensor& visible, Tensor& refine_weight, Tensor& info, Tensor& coverage_views,
                                const Tensor& frozen, Tensor& step_peak, Tensor& peak, Tensor& renders,
                                const float inverse_peak_scale) {
        if (visible.is_valid() && visible.numel() > 0)
            fold_step_stats(&visible, refine_weight, info, coverage_views, frozen, step_peak, peak, renders, inverse_peak_scale);
    }

    void fold_step_stats_dense(Tensor& refine_weight, Tensor& info, Tensor& coverage_views, const Tensor& frozen,
                               Tensor& step_peak, Tensor& peak, Tensor& renders, const float inverse_peak_scale) {
        fold_step_stats(nullptr, refine_weight, info, coverage_views, frozen, step_peak, peak, renders, inverse_peak_scale);
    }

    void fold_need_buried(Tensor& error, const float scale, const float maximum, const float power,
                          const gpu_ops::BurialGrowth& burial) {
        if (error.numel() == 0)
            return;
        LFS_ASSERT_MSG(scale > 0.0f, "need error scale must be positive");
        require(error, error.numel(), DataType::Float32, "MRNF refine weights");
        fold_need(error, nullptr, scale, maximum, power, &burial);
    }

    void fold_need_gpu_stats(Tensor& error, const Tensor& free, const float maximum, const float power,
                             const gpu_ops::BurialGrowth* const burial) {
        if (!error.is_valid() || error.numel() == 0)
            return;
        const size_t rows = error.numel();
        require(error, rows, DataType::Float32, "MRNF refine weights");
        require_optional(free, rows, DataType::Bool, "MRNF free rows");
        const core::GpuBackendScope scope(backend_of(error));
        const uint32_t groups = std::min<uint32_t>(core::GpuKernelModule::groups_for(rows, 256), 1024);
        auto partials = Tensor::empty({groups, 4}, Device::GPU, DataType::UInt32);
        auto scale = Tensor::empty({1}, Device::GPU, DataType::Float32);
        BurialCall stats;
        stats.values.rows = rows32(rows, "MRNF need");
        stats.values.groups = groups;
        stats.write(offsetof(BurialParameters, error), error);
        stats.read(offsetof(BurialParameters, free_rows), free);
        stats.write(offsetof(BurialParameters, partials), partials);
        stats.run(burial_program, "need_partials", error, {groups, 1, 1});
        stats.write(offsetof(BurialParameters, scale), scale);
        stats.run(burial_program, "need_scale", error, {1, 1, 1});
        fold_need(error, &scale, 0.0f, maximum, power, burial);
    }

    void update_opportunities(Tensor& error, Tensor& mass, Tensor& views, Tensor& window_error, const Tensor& window_mass,
                              const Tensor& window_views, const float history) {
        const size_t rows = error.numel();
        if (rows == 0)
            return;
        require(error, rows, DataType::Float32, "MRNF opportunity errors");
        require(mass, rows, DataType::Float32, "MRNF opportunity mass");
        require(views, rows, DataType::Float32, "MRNF opportunity views");
        require(window_error, rows, DataType::Float32, "MRNF window errors");
        require(window_mass, rows, DataType::Float32, "MRNF window mass");
        require(window_views, rows, DataType::Float32, "MRNF window views");
        StepCall call;
        call.values.count = call.values.rows = rows32(rows, "MRNF opportunities");
        call.values.x = history;
        call.write(offsetof(StepParameters, error), error);
        call.write(offsetof(StepParameters, mass), mass);
        call.write(offsetof(StepParameters, views), views);
        call.write(offsetof(StepParameters, window_error), window_error);
        call.read(offsetof(StepParameters, window_mass), window_mass);
        call.read(offsetof(StepParameters, window_views), window_views);
        call.run_rows(step_program, "update_opportunities", error, rows);
    }

    void peak_salience_rank(Tensor& ranked, const Tensor& peak, const float coverage_power, const float peak_power) {
        const size_t rows = ranked.numel();
        if (rows == 0)
            return;
        require(ranked, rows, DataType::Float32, "MRNF ranks");
        require_optional(peak, rows, DataType::Float32, "MRNF blend peak");
        StepCall call;
        call.values.count = call.values.rows = rows32(rows, "MRNF ranks");
        call.values.x = coverage_power;
        call.values.y = peak_power;
        call.write(offsetof(StepParameters, error), ranked);
        call.read(offsetof(StepParameters, peak), peak);
        call.run_rows(step_program, "peak_salience_rank", ranked, rows);
    }

    void retire_candidates_and_key(const Tensor& peak, const Tensor& renders, const Tensor& raw_opacity, const Tensor& prune,
                                   const Tensor& free, const Tensor& frozen, const Tensor& covered_factor, const float grace,
                                   const float keep_reach, const float dead_peak, Tensor& eligible, Tensor& key,
                                   const gpu_ops::BurialEvidence* const evidence) {
        const size_t rows = peak.numel();
        if (rows == 0)
            return;
        require(peak, rows, DataType::Float32, "MRNF blend peak");
        require(renders, rows, DataType::Float32, "MRNF renders");
        require(raw_opacity, rows, DataType::Float32, "MRNF raw opacities");
        require_optional(prune, rows, DataType::Bool, "MRNF prune mask");
        require_optional(free, rows, DataType::Bool, "MRNF free rows");
        require_optional(covered_factor, rows, DataType::Float32, "MRNF covered factor");
        require(eligible, rows, DataType::Bool, "MRNF retire candidates");
        require(key, rows, DataType::Float32, "MRNF retire key");
        const core::GpuBackendScope scope(backend_of(peak));
        BurialCall call;
        auto& p = call.values;
        p.rows = rows32(rows, "MRNF retirement");
        p.frozen_rows = optional_rows(frozen, "MRNF frozen rows");
        p.x = grace;
        p.y = keep_reach;
        p.z = dead_peak;
        call.read(offsetof(BurialParameters, peak), peak);
        call.read(offsetof(BurialParameters, renders), renders);
        call.read(offsetof(BurialParameters, raw_opacity), raw_opacity);
        call.read(offsetof(BurialParameters, prune), prune);
        call.read(offsetof(BurialParameters, free_rows), free);
        call.read(offsetof(BurialParameters, frozen), frozen);
        call.read(offsetof(BurialParameters, covered_factor), covered_factor);
        call.write(offsetof(BurialParameters, eligible), eligible);
        call.write(offsetof(BurialParameters, key), key);
        Tensor settings;
        if (evidence) {
            require_optional(evidence->category, rows, DataType::UInt8, "MRNF burial category");
            call.write(offsetof(BurialParameters, category), evidence->category);
            if (evidence->envelope.heights.is_valid() && evidence->means.is_valid() && evidence->log_scales.is_valid()) {
                require(evidence->means, 3 * rows, DataType::Float32, "MRNF means");
                require(evidence->log_scales, 3 * rows, DataType::Float32, "MRNF log scales");
                require_optional(evidence->ray_depth_state, 6 * rows, DataType::Float32, "MRNF ray-depth state");
                require_optional(evidence->rendered_count, rows, DataType::Float32, "MRNF rendered count");
                require_optional(evidence->window_error, rows, DataType::Float32, "MRNF window errors");
                require_optional(evidence->opportunity_error, rows, DataType::Float32, "MRNF opportunity errors");
                require_optional(evidence->opportunity_views, rows, DataType::Float32, "MRNF opportunity views");
                require_optional(evidence->counts, 5, DataType::UInt32, "MRNF burial counts");
                auto values = envelope_settings(evidence->envelope);
                values.giant_log_size_floor = evidence->giant_log_size_floor;
                values.ray_min_depth = evidence->ray_min_depth;
                values.ray_min_plunge_tan = evidence->ray_min_plunge_tan;
                values.min_projected_views = evidence->min_projected_views;
                values.max_reach = evidence->max_reach;
                values.max_window_error_per_view = evidence->max_window_error_per_view;
                values.min_depth = evidence->min_depth;
                values.deep_local_min_depth = evidence->deep_local_min_depth;
                values.local = evidence->local;
                values.ray_crossing = evidence->ray_crossing;
                values.ray_ignores_window_error = evidence->ray_ignores_window_error;
                values.rank_after_dead = evidence->rank_after_dead;
                values.kept_only = evidence->kept_only;
                settings = upload(values);
                call.read(offsetof(BurialParameters, grid), evidence->envelope.heights);
                call.read(offsetof(BurialParameters, means), evidence->means);
                call.read(offsetof(BurialParameters, log_scales), evidence->log_scales);
                call.read(offsetof(BurialParameters, ray_depth), evidence->ray_depth_state);
                call.read(offsetof(BurialParameters, rendered_count), evidence->rendered_count);
                call.read(offsetof(BurialParameters, window_error), evidence->window_error);
                call.read(offsetof(BurialParameters, opportunity_error), evidence->opportunity_error);
                call.read(offsetof(BurialParameters, opportunity_views), evidence->opportunity_views);
                call.write(offsetof(BurialParameters, counts), evidence->counts);
            }
        }
        call.read(offsetof(BurialParameters, settings), settings);
        call.run_rows(burial_program, "retire_candidates", peak, rows);
    }

    void filter_victims_by_cell_coverage(const Tensor& means, const Tensor& log_scales, const Tensor& raw_opacity,
                                         const Tensor& raw_support, const Tensor& free, const Tensor& pruned,
                                         const Tensor& candidates, const gpu_ops::CellCoverage& limits, Tensor& accepted) {
        const size_t rows = raw_opacity.numel(), count = candidates.numel();
        if (rows == 0 || count == 0 || !(limits.cell_size > 1e-4f))
            return;
        require(means, 3 * rows, DataType::Float32, "MRNF means");
        require(log_scales, 3 * rows, DataType::Float32, "MRNF log scales");
        require(raw_opacity, rows, DataType::Float32, "MRNF raw opacities");
        require(raw_support, rows, DataType::Bool, "MRNF surface support");
        require_optional(free, rows, DataType::Bool, "MRNF free rows");
        require_optional(pruned, rows, DataType::Bool, "MRNF pruned rows");
        require(candidates, count, DataType::Int64, "MRNF victims");
        require(accepted, count, DataType::Bool, "MRNF accepted victims");

        const core::GpuBackendScope scope(backend_of(means));
        // At most a quarter full. A slot, and the size as "none", stay exact in a float key.
        size_t size = 1024;
        while (size < std::min<size_t>(count * 4, size_t{1} << 24))
            size *= 2;
        const auto table = Tensor::zeros({size}, Device::GPU, DataType::UInt32);
        const auto splats = Tensor::zeros({size}, Device::GPU, DataType::UInt32);
        const auto areas = Tensor::zeros({size, 2}, Device::GPU, DataType::UInt32);
        const auto slots = Tensor::empty({count}, Device::GPU, DataType::Float32);
        const auto minimum_area = static_cast<uint64_t>(std::max(0.0f, limits.min_area * 1.0e6f));

        CellCall call;
        auto& p = call.values;
        p.rows = rows32(rows, "MRNF rows");
        p.count = rows32(count, "MRNF victims");
        p.table_mask = static_cast<uint32_t>(size - 1);
        p.minimum_splats = static_cast<uint32_t>(std::max(0, limits.min_count));
        p.inverse_cell = 1.0f / limits.cell_size;
        p.minimum_area_low = static_cast<uint32_t>(minimum_area);
        p.minimum_area_high = static_cast<uint32_t>(minimum_area >> 32);
        call.read(offsetof(CellParameters, means), means);
        call.read(offsetof(CellParameters, log_scales), log_scales);
        call.read(offsetof(CellParameters, raw_opacity), raw_opacity);
        call.read(offsetof(CellParameters, support), raw_support);
        call.read(offsetof(CellParameters, free_rows), free);
        call.read(offsetof(CellParameters, pruned), pruned);
        call.read(offsetof(CellParameters, candidates), candidates);
        call.write(offsetof(CellParameters, table), table);
        call.write(offsetof(CellParameters, splats), splats);
        call.write(offsetof(CellParameters, areas), areas);
        call.write(offsetof(CellParameters, slots), slots);
        call.write(offsetof(CellParameters, accepted), accepted);
        call.run_rows(cells_program, "insert_cells", means, count);
        call.run_rows(cells_program, "accumulate_cells", means, rows);
        call.run_rows(cells_program, "locate_candidates", means, count);
        const auto [sorted, order] = slots.sort(0, /*descending=*/false);
        call.write(offsetof(CellParameters, slots), sorted);
        call.read(offsetof(CellParameters, order), order);
        call.run(cells_program, "spend_cells", means, {core::GpuKernelModule::groups_for(count, 64), 1, 1}, {64, 1, 1});
    }

    void accumulate_edge_scores(Tensor& view_scores, Tensor& score_sum, const Tensor& frozen, const float denominator) {
        if (!view_scores.is_valid() || view_scores.numel() == 0)
            return;
        const size_t rows = view_scores.numel();
        require(view_scores, rows, DataType::Float32, "MRNF view edge scores");
        require(score_sum, rows, DataType::Float32, "MRNF edge score sums");
        StepCall call;
        call.values.count = call.values.rows = rows32(rows, "MRNF edge scores");
        call.values.frozen_rows = optional_rows(frozen, "MRNF frozen rows");
        call.values.x = denominator;
        call.write(offsetof(StepParameters, error), view_scores);
        call.write(offsetof(StepParameters, mass), score_sum);
        call.read(offsetof(StepParameters, frozen), frozen);
        call.run_rows(step_program, "accumulate_edge_scores", view_scores, rows);
    }

    void max_error_and_zero_densification_sparse(const Tensor& visible, Tensor& error_max, Tensor& densification,
                                                 const Tensor& frozen) {
        const size_t rows = error_max.numel();
        if (rows == 0 || !visible.is_valid() || visible.numel() == 0)
            return;
        require(visible, visible.numel(), DataType::UInt32, "MCMC visible rows");
        require(error_max, rows, DataType::Float32, "MCMC error maxima");
        require(densification, 2 * rows, DataType::Float32, "MCMC densification rows");
        StepCall call;
        call.values.count = rows32(visible.numel(), "MCMC visible rows");
        call.values.rows = rows32(rows, "MCMC rows");
        call.values.frozen_rows = optional_rows(frozen, "MCMC frozen rows");
        call.read(offsetof(StepParameters, visible), visible);
        call.write(offsetof(StepParameters, error), error_max);
        call.write(offsetof(StepParameters, info), densification);
        call.read(offsetof(StepParameters, frozen), frozen);
        call.run_rows(step_program, "max_error", error_max, visible.numel());
    }
} // namespace lfs::training::portable
