/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace lfs::core::param {

    struct OptimizationParameters;

    // Training resolution and growth cap of one step of the coarse-to-fine curriculum.
    struct CoarseStage {
        int factor = 1;            // 1 (full), 2 (half) or 4 (quarter)
        float cap_fraction = 1.0f; // Share of the splat cap that growth may fill at this resolution
        int width = 0;
        int height = 0;
    };

    // Multipliers of opacity_decay for a transparent and for a fully opaque splat.
    struct OpacityDecayScales {
        float haze = 1.0f;
        float solid = 1.0f;
        friend bool operator==(const OpacityDecayScales&, const OpacityDecayScales&) = default;
    };

    // The fast schedule's split: the full rate on haze, the classic run's per-step rate on solid splats.
    [[nodiscard]] LFS_CORE_API OpacityDecayScales fast_opacity_decay_scales(float rate, size_t refine_every) noexcept;

    // Three-segment capacity pacing for large Fast SfM captures: releases 98% of max_cap
    // through mid-training (55%), preserves 1% through the blur-decay boundary (80%), and
    // releases the final 1% for full-detail sharpening (84%) before growth ends (86%).
    struct DetailCapacityPlan {
        int64_t start = 1;
        int64_t main_end = 1;
        int64_t sharp_start = 1;
        int64_t release_end = 1;
        int64_t last = 0;

        int64_t entry = 0;
        int64_t main_cap = 0;
        int64_t sharp_cap = 0;
        int64_t cap = 0;
    };

    [[nodiscard]] LFS_CORE_API DetailCapacityPlan make_detail_capacity_plan(
        int64_t start,
        int64_t entry,
        int64_t cap,
        int64_t views,
        int64_t iterations,
        int64_t refine_every,
        int64_t start_refine,
        int64_t grow_until_iter,
        int64_t stop_refine) noexcept;

    [[nodiscard]] LFS_CORE_API int64_t detail_capacity(const DetailCapacityPlan& plan, int64_t iter) noexcept;

    // Every number that training derives from its step schedule. The classic schedule states them in steps of a
    // 30,000-step run and never rescales the ones below. The fast schedule (OptimizationParameters::fast_schedule)
    // trains MRNF in fewer steps, so its starts and windows follow the run length and its rates make up for the
    // missing steps. A default policy is the classic one.
    struct LFS_CORE_API SchedulePolicy {
        SchedulePolicy() = default;
        explicit SchedulePolicy(const OptimizationParameters& params, size_t training_views = 0);

        bool fast = false;
        // Requires the actual static training split. The GUI step scaler may be overridden.
        bool paced_growth = false;
        // Large Fast SfM detail pacing (3-segment capacity release).
        bool detail_growth = false;
        std::array<int, 3> sh_promotions{};

        // First steps and warm-up lengths.
        int gradient_loss_start = 2'000;
        int ghost_prune_start = 3'000;
        int calibration_correction_start = 1'000;
        int ppisp_warmup = 500;
        int ppisp_controller_start = 25'000;
        int bilateral_grid_warmup = 1'000;

        // Learning-rate factor of the opacity, scale, SH-rest and rotation groups: the steps of the classic run on the
        // same dataset over the steps of this one. Apply it to a rate in use, never to a parameter.
        float lr_boost = 1.0f;
        // Share of the decay, exchange and retirement of a classic refinement that each refinement applies, so that
        // more or fewer of them add up to the same total. The bounds win on very large captures.
        double refine_rate = 1.0;
        OpacityDecayScales opacity_decay;
        // Growth per refinement, and the least share of the candidates split until early_grow_end.
        float grow_boost = 1.0f;
        float early_grow_fraction = 0.0f;
        int early_grow_end = -1;
        // Length of the haze and depth-coherence ramps, which are given in steps of a 30,000-step run.
        float ramp_scale = 1.0f;

        // Runs with a skybox: first votes, first pruning at a refinement and between refinements, and the windows that
        // look for sealed surfaces without splats. A window keeps its length, since it counts views.
        int sky_vote_start = 1'500;
        int sky_prune_refine_start = 1'600;
        int sky_prune_start = 3'500;
        static constexpr int kVoidSeedWindow = 180;
        std::array<int, 4> void_seed_starts{2'400, 4'400, 6'900, 9'900};
        int void_seed_end = 10'080;
        [[nodiscard]] bool in_void_seed_window(int iter) const noexcept;

        // LiDAR phases use the same clock for projection, loss ramps, voxel classification and buffer release.
        int lidar_shell_start = 200;
        int lidar_solid_start = 1'500;
        int lidar_solid_full = 4'500;
        int lidar_sky_vote_start = 3'000;
        std::array<int, 2> lidar_transient_finalize{3'000, 5'500};
        int lidar_transient_end = 6'000;
        [[nodiscard]] float lidar_solid_ramp(int iter) const noexcept;

        // Coarse-to-fine curriculum: quarter resolution until coarse_quarter_end for images of 1,600 pixels and more,
        // half resolution until coarse_end. Zero on the classic schedule.
        int coarse_quarter_end = 0;
        int coarse_end = 0;
        [[nodiscard]] CoarseStage coarse_stage(int iter, int width, int height) const noexcept;
    };

} // namespace lfs::core::param
