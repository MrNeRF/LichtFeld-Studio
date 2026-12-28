/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/schedule_policy.hpp"
#include "core/parameters.hpp"

#include <algorithm>
#include <cmath>

namespace lfs::core::param {

    namespace {
        constexpr double kClassicIterations = 30'000.0;

        int share_of(const double fraction, const int steps) {
            return static_cast<int>(std::lround(fraction * steps));
        }
    } // namespace

    OpacityDecayScales fast_opacity_decay_scales(const float rate, const size_t refine_every) noexcept {
        // The classic run decays once per 163 steps. A shorter interval takes the same share per step.
        constexpr float kClassicRefineEvery = 163.0f;
        const float per_step = std::min(1.0f, static_cast<float>(refine_every) / kClassicRefineEvery);
        return {.haze = rate, .solid = std::min(rate, per_step)};
    }

    SchedulePolicy::SchedulePolicy(const OptimizationParameters& params, const size_t training_views)
        : fast(params.fast_schedule && is_mrnf_strategy(params.strategy)),
          ppisp_warmup(params.ppisp_warmup_steps) {
        const int total = params.resolved_total_iterations();
        const int stop_void_seeds = static_cast<int>((params.stop_refine * 6u) / 10u);
        int controller_tail = 0;

        if (fast) {
            const int iterations = static_cast<int>(params.iterations);
            // A share of the run, at most the classic step.
            const auto start = [total](const double fraction, const int minimum, const int classic) {
                return std::clamp(share_of(fraction, std::max(1, total)), minimum, classic);
            };
            gradient_loss_start = start(0.067, 500, gradient_loss_start);
            ghost_prune_start = start(0.10, 800, ghost_prune_start);
            ppisp_warmup = std::min(ppisp_warmup, start(0.030, 200, 500));
            bilateral_grid_warmup = start(0.033, 300, bilateral_grid_warmup);
            calibration_correction_start = std::clamp(share_of(0.033, iterations), 300, calibration_correction_start);
            controller_tail = std::clamp(share_of(0.15, total), 1'500, 5'000);

            const float classic_iterations =
                static_cast<float>(kClassicIterations) * std::max(params.image_count_scaler, 1.0f);
            lr_boost = std::clamp(classic_iterations / static_cast<float>(std::max<size_t>(params.iterations, 1)), 1.0f, 1.5f);

            constexpr double kClassicRefinements = 175.0;
            const size_t every = std::max<size_t>(1u, params.refine_every);
            const size_t window = params.stop_refine > params.start_refine ? params.stop_refine - params.start_refine : every;
            const double refinements = std::max(1.0, static_cast<double>(window) / static_cast<double>(every));
            refine_rate = std::clamp(kClassicRefinements / refinements, 0.15, 1.50);
            opacity_decay = fast_opacity_decay_scales(static_cast<float>(refine_rate), params.refine_every);

            ramp_scale = static_cast<float>(params.iterations) / static_cast<float>(kClassicIterations);

            const auto rescale = [ratio = iterations / kClassicIterations](int& step) {
                step = static_cast<int>(std::lround(step * ratio));
            };
            rescale(sky_vote_start);
            rescale(sky_prune_refine_start);
            rescale(sky_prune_start);
            std::ranges::for_each(void_seed_starts, rescale);

            if (params.use_lidar_priors) {
                // Dense measured surfels can already fill the cap. Keep their learning and split rates,
                // and bound decay, retirement and exchange by the classic rate per step even on thin surfaces.
                lr_boost = 1.0f;
                refine_rate = opacity_decay.solid;
                opacity_decay.haze = opacity_decay.solid;

                // Sparse exposure Adam uses a short warm-up. The Fast default can be below the usual 500.
                if (params.use_exposure_correction &&
                    params.ppisp_warmup_steps == std::clamp(share_of(0.030, iterations), 200, 500))
                    ppisp_warmup = 100;

                rescale(lidar_shell_start);
                rescale(lidar_solid_start);
                rescale(lidar_solid_full);
                rescale(lidar_sky_vote_start);
                std::ranges::for_each(lidar_transient_finalize, rescale);
                rescale(lidar_transient_end);
            } else {
                // Keep small captures on their original schedule even with a short refinement interval.
                paced_growth = params.max_cap > 0 && training_views >= 980 && training_views > 5 * every &&
                               canonical_training_profile_name(params.training_profile) == kTrainingProfileSfm;
                if (paced_growth) {
                    lr_boost = std::min(lr_boost, 1.25f);
                    // Preserve the spacing of 1/4, 3/4 and 3/2 epochs on short schedules.
                    const double epoch = std::min<double>(training_views, iterations / 7.5);
                    sh_promotions = {std::max(1, static_cast<int>(std::lround(0.25 * epoch))),
                                     std::max(2, static_cast<int>(std::lround(0.75 * epoch))),
                                     std::max(3, static_cast<int>(std::lround(1.50 * epoch)))};
                } else {
                    grow_boost = 1.5f;
                    early_grow_fraction = 0.15f;
                    early_grow_end = iterations / 2;
                }
                coarse_quarter_end = share_of(0.06, iterations);
                coarse_end = share_of(0.15, iterations);
            }
        } else {
            const float scaler = params.steps_scaler;
            // A scaler of zero or below means no step scaling; the correction never starts on the untrained scene.
            calibration_correction_start = std::max(
                1, static_cast<int>(std::lround(calibration_correction_start * (scaler > 0.f ? scaler : 1.f))));
            controller_tail = static_cast<int>(
                std::min(std::round(static_cast<double>(5000.0f * std::max(scaler, 1.0f))), static_cast<double>(total)));
            ramp_scale = std::isfinite(scaler) && scaler > 0.0f ? scaler : 1.0f;
        }

        ppisp_controller_start = params.ppisp_controller_activation_step >= 0 ? params.ppisp_controller_activation_step
                                                                              : std::max(0, total - controller_tail);
        void_seed_end = std::min(void_seed_starts.back() + kVoidSeedWindow,
                                 std::max(void_seed_starts.front() + kVoidSeedWindow + 20, stop_void_seeds));
    }

    float SchedulePolicy::lidar_solid_ramp(const int iter) const noexcept {
        return std::clamp(static_cast<float>(iter - lidar_solid_start) /
                              static_cast<float>(std::max(1, lidar_solid_full - lidar_solid_start)),
                          0.0f, 1.0f);
    }

    bool SchedulePolicy::in_void_seed_window(const int iter) const noexcept {
        return iter <= void_seed_end && std::ranges::any_of(void_seed_starts, [iter](const int start) {
                   return iter >= start && iter <= start + kVoidSeedWindow;
               });
    }

    CoarseStage SchedulePolicy::coarse_stage(const int iter, const int width, const int height) const noexcept {
        const int long_side = std::max(width, height);
        const int short_side = std::min(width, height);
        if (iter < coarse_quarter_end && long_side >= 1'600 && short_side >= 4)
            return {.factor = 4, .cap_fraction = 0.15f, .width = width / 4, .height = height / 4};
        if (iter < coarse_end && short_side >= 2)
            return {.factor = 2, .cap_fraction = 0.35f, .width = width / 2, .height = height / 2};
        return {.width = width, .height = height};
    }

} // namespace lfs::core::param
