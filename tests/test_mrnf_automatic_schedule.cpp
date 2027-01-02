/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/argument_parser.hpp"
#include "core/camera.hpp"
#include "core/optimization_step_schedule.hpp"
#include "core/parameters.hpp"
#include "core/schedule_policy.hpp"
#include "core/splat_data.hpp"
#include "training/dataset.hpp"
#include "training/kernels/coarse_downsample.cuh"
#include "training/kernels/mrnf_kernels.hpp"
#include "training/strategies/mrnf.hpp"
#include "visualizer/core/parameter_manager.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <gtest/gtest.h>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

    using namespace lfs::core;
    using namespace lfs::core::param;
    using namespace lfs::training;

    std::shared_ptr<Camera> make_dummy_camera(const int uid) {
        std::vector<float> r_data = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        std::vector<float> t_data = {0, 0, 0};
        auto r = Tensor::from_vector(r_data, TensorShape({3, 3}), Device::CPU).cuda();
        auto t = Tensor::from_vector(t_data, TensorShape({3}), Device::CPU).cuda();
        return std::make_shared<Camera>(
            r, t, 100.f, 100.f, 4.f, 4.f, Tensor(), Tensor(),
            CameraModelType::PINHOLE, "cam", "", std::filesystem::path{}, 8, 8, uid);
    }

    SplatData make_minimal_splat(const int n_gaussians = 16, const int sh_degree = 3) {
        const size_t n = static_cast<size_t>(n_gaussians);
        std::vector<float> means_data(n * 3u, 0.0f);
        for (size_t i = 0; i < n; ++i)
            means_data[i * 3u] = static_cast<float>(i);
        std::vector<float> sh0_data(n * 3u, 0.5f);
        std::vector<float> scaling_data(n * 3u, -2.0f);
        std::vector<float> rotation_data(n * 4u, 0.0f);
        for (size_t i = 0; i < n; ++i)
            rotation_data[i * 4u] = 1.0f;
        std::vector<float> opacity_data(n, 0.0f);
        const size_t sh_rest =
            sh_degree > 0 ? static_cast<size_t>((sh_degree + 1) * (sh_degree + 1) - 1) : size_t{0};

        auto means = Tensor::from_vector(means_data, TensorShape({n, 3}), Device::CUDA);
        auto sh0 = Tensor::from_vector(sh0_data, TensorShape({n, 1, 3}), Device::CUDA);
        auto shN = Tensor::zeros(TensorShape({n, sh_rest, 3}), Device::CUDA);
        auto scaling = Tensor::from_vector(scaling_data, TensorShape({n, 3}), Device::CUDA);
        auto rotation = Tensor::from_vector(rotation_data, TensorShape({n, 4}), Device::CUDA);
        auto opacity = Tensor::from_vector(opacity_data, TensorShape({n, 1}), Device::CUDA);
        return SplatData(sh_degree, means, sh0, shN, scaling, rotation, opacity, 1.0f);
    }

    using GroupRates = std::map<ParamType, double>;

    GroupRates group_rates(const AdamOptimizer& optimizer) {
        GroupRates rates;
        for (const auto type : AdamOptimizer::all_param_types())
            rates[type] = optimizer.get_param_lr(type);
        return rates;
    }

    // View counts behind some lengths of the automatic schedule.
    constexpr size_t kViewsFor16k = 162;
    constexpr size_t kViewsFor20k = 450;
    constexpr size_t kViewsFor24k = 600;

    OptimizationParameters automatic_params(const size_t views) {
        auto params = OptimizationParameters::mrnf_defaults();
        params.apply_automatic_schedule(views);
        return params;
    }

    // MRNF parameters for the small test splats.
    OptimizationParameters small_model_params() {
        auto params = OptimizationParameters::mrnf_defaults();
        params.opacity_decay_rendered_only = false;
        params.densify_structure_weight = 0.0f;
        return params;
    }

    // `fast` false: a classic run with the same steps, so that only the marker tells the two apart.
    OptimizationParameters rate_test_params(const size_t views, const bool fast) {
        auto params = small_model_params();
        params.max_cap = 32;
        params.resolve_mrnf_capacity_defaults();
        params.apply_automatic_schedule(views);
        params.fast_schedule = fast;
        return params;
    }

    struct ScheduleRates {
        GroupRates created;       // create_optimizer
        GroupRates initial;       // MRNF::initialize
        GroupRates anneal_start;  // the step that ends growth
        GroupRates anneal_middle; // halfway from there to the last step
    };

    ScheduleRates schedule_rates(const OptimizationParameters& params) {
        ScheduleRates rates;
        auto created_splat = make_minimal_splat(16, 0);
        rates.created = group_rates(*create_optimizer(created_splat, params));
        auto splat = make_minimal_splat(16, 0);
        MRNF strategy(splat);
        strategy.initialize(params);
        rates.initial = group_rates(strategy.get_optimizer());
        strategy.step(static_cast<int>(params.grow_until_iter));
        rates.anneal_start = group_rates(strategy.get_optimizer());
        strategy.step(static_cast<int>((params.grow_until_iter + params.iterations) / 2));
        rates.anneal_middle = group_rates(strategy.get_optimizer());
        return rates;
    }

    // Cosine anneal halfway: the middle of 1 and late_lr_anneal.
    double middle_factor(const OptimizationParameters& params) {
        return 0.5 * (1.0 + static_cast<double>(params.late_lr_anneal));
    }

    // Checks the group in optimizer setup and in the late anneal against boost times its stored rate.
    void expect_group_boost(const ScheduleRates& rates, const OptimizationParameters& params, const ParamType type,
                            const double stored_rate, const double boost) {
        const double expected = stored_rate * boost;
        EXPECT_DOUBLE_EQ(rates.created.at(type), expected);
        EXPECT_DOUBLE_EQ(rates.initial.at(type), expected);
        EXPECT_NEAR(rates.anneal_start.at(type), expected, 1e-9 * expected);
        EXPECT_NEAR(rates.anneal_middle.at(type), expected * middle_factor(params), 1e-9 * expected);
    }

    double cumulative_decay_integral(const OptimizationParameters& p, const double rate_scale) {
        const size_t every = std::max<size_t>(1u, p.refine_every);
        const size_t total = std::max<size_t>(1u, p.iterations);
        double integral = 0.0;
        for (size_t iter = every; iter < p.stop_refine; iter += every) {
            if (iter <= p.start_refine)
                continue;
            const double train_t = static_cast<double>(iter) / static_cast<double>(total);
            integral += rate_scale * (1.0 - train_t);
        }
        return integral;
    }

    std::unique_ptr<TrainingParameters> parse_cli(const std::vector<std::string>& flags) {
        std::vector<const char*> argv{"LichtFeld-Studio", "-d", "/tmp/dataset", "-o", "/tmp/out"};
        for (const auto& flag : flags)
            argv.push_back(flag.c_str());
        auto parsed = lfs::core::args::parse_args_and_params(static_cast<int>(argv.size()), argv.data());
        EXPECT_TRUE(parsed.has_value()) << (parsed ? "" : parsed.error());
        return parsed ? std::move(*parsed) : nullptr;
    }

    // Parses "--config <file holding json>" and the flags.
    std::unique_ptr<TrainingParameters> parse_cli_with_config(const nlohmann::json& json,
                                                              std::vector<std::string> flags = {}) {
        const auto path = std::filesystem::temp_directory_path() /
                          std::format("lfs_automatic_schedule_{}.json", std::random_device{}());
        std::ofstream(path) << json.dump();
        flags.insert(flags.begin(), {"--config", path.string()});
        auto parsed = parse_cli(flags);
        std::filesystem::remove(path);
        return parsed;
    }

    // What a headless run asks before it takes the automatic schedule.
    bool steps_are_pinned(const TrainingParameters& params) {
        return params.cli_step_values_set || has_explicit_steps(params.overrides);
    }

    // The MRNF parameters of the app started with `params`, once a dataset with this many images is open.
    OptimizationParameters opened_in_app(const TrainingParameters& params, const size_t images) {
        lfs::vis::ParameterManager manager;
        manager.setSessionDefaults(params);
        manager.autoScaleSteps(images);
        return manager.getCurrentParams(kStrategyMRNF);
    }

    std::vector<float> cpu_area_downsample_chw(
        const std::vector<float>& src,
        const int channels,
        const int src_h,
        const int src_w,
        const int dst_h,
        const int dst_w) {
        std::vector<float> dst(static_cast<size_t>(channels) * dst_h * dst_w, 0.0f);
        const double sy = static_cast<double>(src_h) / static_cast<double>(dst_h);
        const double sx = static_cast<double>(src_w) / static_cast<double>(dst_w);
        for (int c = 0; c < channels; ++c) {
            for (int oy = 0; oy < dst_h; ++oy) {
                const double fy0 = oy * sy;
                const double fy1 = (oy + 1) * sy;
                const int iy0 = std::max(0, static_cast<int>(std::floor(fy0)));
                const int iy1 = std::min(src_h, static_cast<int>(std::ceil(fy1)));
                for (int ox = 0; ox < dst_w; ++ox) {
                    const double fx0 = ox * sx;
                    const double fx1 = (ox + 1) * sx;
                    const int ix0 = std::max(0, static_cast<int>(std::floor(fx0)));
                    const int ix1 = std::min(src_w, static_cast<int>(std::ceil(fx1)));
                    double sum = 0.0;
                    double w_sum = 0.0;
                    for (int iy = iy0; iy < iy1; ++iy) {
                        const double wy = std::min(fy1, static_cast<double>(iy + 1)) -
                                          std::max(fy0, static_cast<double>(iy));
                        if (wy <= 0.0)
                            continue;
                        for (int ix = ix0; ix < ix1; ++ix) {
                            const double wx = std::min(fx1, static_cast<double>(ix + 1)) -
                                              std::max(fx0, static_cast<double>(ix));
                            if (wx <= 0.0)
                                continue;
                            const double w = wy * wx;
                            sum += w * static_cast<double>(src[(c * src_h + iy) * src_w + ix]);
                            w_sum += w;
                        }
                    }
                    dst[(c * dst_h + oy) * dst_w + ox] = w_sum > 0.0 ? static_cast<float>(sum / w_sum) : 0.0f;
                }
            }
        }
        return dst;
    }

} // namespace

TEST(MrnfAutomaticScheduleTest, IterationsGrowSlowerThanTheViewCountAbove300Views) {
    for (const auto [views, iterations] : std::initializer_list<std::pair<size_t, size_t>>{
             {0, 16'000},
             {1, 16'000},
             {162, 16'000},
             {300, 16'000},
             {301, 16'000},
             {302, 16'100},
             {450, 20'400},
             {600, 24'300},
             {900, 30'900},
             {1'000, 32'900},
             {1'194, 36'600},
             {1'667, 44'800},
             {3'000, 63'700},
             {5'603, 92'700},
             {13'946, 160'100}}) {
        SCOPED_TRACE(views);
        EXPECT_EQ(automatic_mrnf_target_iterations(views), iterations);
        const auto params = automatic_params(views);
        EXPECT_TRUE(params.fast_schedule);
        EXPECT_EQ(params.iterations, iterations);
        EXPECT_EQ(params.stop_refine, static_cast<size_t>(std::llround(0.90 * static_cast<double>(iterations))));
        EXPECT_EQ(params.grow_until_iter, static_cast<size_t>(std::llround(0.86 * static_cast<double>(iterations))));
        EXPECT_EQ(params.refine_every, fast_schedule_refine_every(iterations));
        EXPECT_FLOAT_EQ(params.image_count_scaler, views > 300 ? static_cast<float>(views) / 300.0f : 1.0f);
        EXPECT_FLOAT_EQ(params.steps_scaler, params.image_count_scaler);
        EXPECT_TRUE(params.validate().empty()) << params.validate();
    }

    // More views never shorten the run, and it always ends on a multiple of 100.
    size_t shorter = 0;
    for (size_t views = 1; views <= 20'000; ++views) {
        const size_t iterations = automatic_mrnf_target_iterations(views);
        ASSERT_GE(iterations, shorter) << views;
        ASSERT_EQ(iterations % 100, 0u) << views;
        shorter = iterations;
    }
    EXPECT_EQ(automatic_mrnf_target_iterations(std::numeric_limits<size_t>::max()),
              static_cast<size_t>(std::numeric_limits<int>::max()));

    // Longer runs refine less often, within limits.
    EXPECT_EQ(fast_schedule_refine_every(16'000), 125u);
    EXPECT_EQ(fast_schedule_refine_every(32'000), 159u);
    size_t previous = 0;
    for (const size_t iterations : {1'000u, 8'000u, 16'000u, 24'000u, 32'000u, 80'000u, 160'000u, 1'000'000u}) {
        const size_t every = fast_schedule_refine_every(iterations);
        EXPECT_GE(every, std::max<size_t>(previous, 100)) << iterations;
        EXPECT_LE(every, 240u) << iterations;
        previous = every;
    }
}

TEST(MrnfAutomaticScheduleTest, EveryStepValueFollowsTheRunLength) {
    const auto small = automatic_params(kViewsFor16k);
    EXPECT_EQ(small.start_refine, 0u);
    EXPECT_EQ(small.stop_refine, 14'400u);
    EXPECT_EQ(small.grow_until_iter, 13'760u);
    EXPECT_EQ(small.morton_reorder_interval, 2'667u);
    EXPECT_EQ(small.eval_steps, (std::vector<size_t>{7'000, 16'000}));
    EXPECT_EQ(small.save_steps, std::vector<size_t>{16'000});
    EXPECT_EQ(small.exposure_correction_grid_start_iter, 528);
    EXPECT_EQ(small.ppisp_warmup_steps, 480);
    const SchedulePolicy small_schedule(small);
    EXPECT_TRUE(small_schedule.fast);
    EXPECT_EQ(small_schedule.calibration_correction_start, 528);
    EXPECT_EQ(small_schedule.gradient_loss_start, 1'072);
    EXPECT_EQ(small_schedule.ppisp_warmup, 480);
    EXPECT_EQ(small_schedule.bilateral_grid_warmup, 528);
    EXPECT_EQ(small_schedule.ghost_prune_start, 1'600);
    EXPECT_EQ(small_schedule.ppisp_controller_start, 13'600);

    // Starts and warm-ups never get longer than on the classic schedule.
    const auto large = automatic_params(1'000);
    EXPECT_EQ(large.stop_refine, 29'610u);
    EXPECT_EQ(large.grow_until_iter, 28'294u);
    EXPECT_EQ(large.refine_every, 161u);
    EXPECT_EQ(large.morton_reorder_interval, 5'483u);
    EXPECT_EQ(large.eval_steps, (std::vector<size_t>{15'000, 32'900}));
    EXPECT_EQ(large.save_steps, std::vector<size_t>{32'900});
    const SchedulePolicy large_schedule(large);
    EXPECT_EQ(large_schedule.calibration_correction_start, 1'000);
    EXPECT_EQ(large_schedule.gradient_loss_start, 2'000);
    EXPECT_EQ(large_schedule.ppisp_warmup, 500);
    EXPECT_EQ(large_schedule.bilateral_grid_warmup, 1'000);
    EXPECT_EQ(large_schedule.ghost_prune_start, 3'000);
    EXPECT_EQ(large_schedule.ppisp_controller_start, 27'965);

    for (const auto& defaults : {OptimizationParameters::mrnf_defaults(), OptimizationParameters::mcmc_defaults(),
                                 OptimizationParameters::igs_plus_defaults()}) {
        SCOPED_TRACE(defaults.strategy);
        EXPECT_FALSE(defaults.fast_schedule);
        auto classic = defaults;
        for (const size_t iterations : {16'000u, 30'000u}) {
            classic.iterations = iterations;
            const SchedulePolicy schedule(classic);
            EXPECT_FALSE(schedule.fast);
            EXPECT_EQ(schedule.calibration_correction_start, 1'000);
            EXPECT_EQ(schedule.gradient_loss_start, 2'000);
            EXPECT_EQ(schedule.ppisp_warmup, 500);
            EXPECT_EQ(schedule.bilateral_grid_warmup, 1'000);
            EXPECT_EQ(schedule.ghost_prune_start, 3'000);
            EXPECT_EQ(schedule.ppisp_controller_start, static_cast<int>(iterations) - 5'000);
        }
    }
}

// With fixed steps a 16,000-step run opened the windows at twice their share of the run and never reached the last one.
TEST(MrnfAutomaticScheduleTest, SkyWindowsOpenAtTheSameShareOfEveryRun) {
    const auto first_steps = [](const SchedulePolicy& schedule, const size_t iterations) {
        std::vector<int> steps;
        for (int iter = 1; iter <= static_cast<int>(iterations); ++iter) {
            if (schedule.in_void_seed_window(iter) && !schedule.in_void_seed_window(iter - 1))
                steps.push_back(iter);
        }
        return steps;
    };
    const auto classic_params = OptimizationParameters::mrnf_defaults();
    const SchedulePolicy classic(classic_params);
    EXPECT_EQ(classic.sky_vote_start, 1'500);
    EXPECT_EQ(classic.sky_prune_refine_start, 1'600);
    EXPECT_EQ(classic.sky_prune_start, 3'500);
    const auto classic_steps = first_steps(classic, classic_params.iterations);
    EXPECT_EQ(classic_steps, (std::vector<int>{2'400, 4'400, 6'900, 9'900}));
    EXPECT_TRUE(classic.in_void_seed_window(10'080));
    EXPECT_FALSE(classic.in_void_seed_window(10'081));

    for (const size_t views : {kViewsFor16k, kViewsFor24k, size_t{3'000}}) {
        SCOPED_TRACE(views);
        const auto params = automatic_params(views);
        const SchedulePolicy fast(params);
        const double run = static_cast<double>(params.iterations) / 30'000.0;
        EXPECT_NEAR(fast.sky_vote_start, 1'500 * run, 1.0);
        EXPECT_NEAR(fast.sky_prune_refine_start, 1'600 * run, 1.0);
        EXPECT_NEAR(fast.sky_prune_start, 3'500 * run, 1.0);
        const auto steps = first_steps(fast, params.iterations);
        ASSERT_EQ(steps.size(), classic_steps.size());
        for (size_t i = 0; i < steps.size(); ++i) {
            EXPECT_NEAR(steps[i], classic_steps[i] * run, 1.0);
            EXPECT_TRUE(fast.in_void_seed_window(steps[i] + SchedulePolicy::kVoidSeedWindow)) << "a window counts views";
        }
    }

    // A run that stops refining early stops seeding at 60% of its refinements.
    auto short_refine = classic_params;
    short_refine.stop_refine = 10'000;
    EXPECT_EQ(first_steps(SchedulePolicy(short_refine), 30'000), (std::vector<int>{2'400, 4'400}));
}

TEST(MrnfAutomaticScheduleTest, ApplyingTheScheduleAgainChangesNothing) {
    const auto once = automatic_params(kViewsFor16k);
    auto params = once;
    for (int repeat = 0; repeat < 3; ++repeat)
        params.apply_automatic_schedule(kViewsFor16k);
    EXPECT_EQ(params.to_json(), once.to_json());

    // Another view count leaves nothing behind either, nor does the way back to the classic steps.
    params.apply_automatic_schedule(1'000);
    EXPECT_EQ(params.to_json(), automatic_params(1'000).to_json());
    params.apply_automatic_schedule(kViewsFor16k);
    EXPECT_EQ(params.to_json(), once.to_json());
    params.apply_classic_mrnf_schedule_defaults();
    EXPECT_EQ(params.to_json(), OptimizationParameters::mrnf_defaults().to_json());

    // Values set by the user stay, whatever the view count.
    ExplicitTrainingOverrides overrides;
    overrides.optimization_json = R"({"stop_refine": 10000, "refine_every": 150})";
    params.stop_refine = 10'000;
    params.refine_every = 150;
    for (const size_t views : {kViewsFor16k, size_t{1'000}, kViewsFor16k}) {
        params.apply_automatic_schedule(views, &overrides);
        EXPECT_EQ(params.iterations, automatic_mrnf_target_iterations(views));
        EXPECT_EQ(params.stop_refine, 10'000u);
        EXPECT_EQ(params.refine_every, 150u);
        EXPECT_EQ(params.grow_until_iter, 10'000u) << "growth cannot outlast refinement";
    }

    for (const auto& other : {OptimizationParameters::mcmc_defaults(), OptimizationParameters::igs_plus_defaults()}) {
        auto unchanged = other;
        unchanged.apply_automatic_schedule(1'000);
        EXPECT_EQ(unchanged.to_json(), other.to_json()) << other.strategy;
    }
}

TEST(MrnfAutomaticScheduleTest, TrainableMrnfGeometryQualifiesWithOrWithoutLidar) {
    EXPECT_TRUE(OptimizationParameters::mrnf_defaults().supports_automatic_schedule());
    EXPECT_FALSE(OptimizationParameters::mcmc_defaults().supports_automatic_schedule());
    EXPECT_FALSE(OptimizationParameters::igs_plus_defaults().supports_automatic_schedule());
    auto priors = OptimizationParameters::mrnf_defaults();
    priors.use_lidar_priors = true;
    EXPECT_TRUE(priors.supports_automatic_schedule());
    for (auto params : {OptimizationParameters::mrnf_defaults(), OptimizationParameters::lidar_defaults()}) {
        EXPECT_TRUE(params.supports_automatic_schedule());
        params.gut = true;
        EXPECT_FALSE(params.supports_automatic_schedule());
        params.gut = false;
        params.colors_only = true;
        EXPECT_FALSE(params.supports_automatic_schedule());
    }
    EXPECT_FALSE(OptimizationParameters::lidar_defaults("mcmc").supports_automatic_schedule());
    EXPECT_FALSE(OptimizationParameters::lidar_defaults("igs+").supports_automatic_schedule());
}

TEST(MrnfAutomaticScheduleTest, LidarUsesFastStepsAndRestoresEveryLinearSetting) {
    for (const auto [views, steps] : std::initializer_list<std::pair<size_t, size_t>>{
             {300, 16'000},
             {600, 24'300},
             {3'000, 63'700}}) {
        SCOPED_TRACE(views);
        auto params = OptimizationParameters::lidar_defaults();
        params.apply_automatic_schedule(views);
        EXPECT_TRUE(params.fast_schedule);
        EXPECT_EQ(params.training_schedule, "fast");
        EXPECT_EQ(params.iterations, steps);
        EXPECT_EQ(params.refine_every, fast_schedule_refine_every(steps));
        EXPECT_EQ(params.start_refine, 0u);
        EXPECT_EQ(params.sh_degree_interval, 1u);
        EXPECT_TRUE(params.use_lidar_priors);
        EXPECT_TRUE(params.lidar_solid_field);
        EXPECT_EQ(params.depth_loss_mode, "metric");
        EXPECT_FLOAT_EQ(params.lidar_depth_weight, 4e-4f);
        EXPECT_FLOAT_EQ(params.lidar_depth_late_floor, 0.15f);
        EXPECT_FALSE(params.normal_supervision_active(static_cast<int>(steps / 20) - 1));
        EXPECT_TRUE(params.normal_supervision_active(static_cast<int>(steps / 20)));
        EXPECT_FALSE(params.normal_supervision_active(static_cast<int>(steps * 45 / 100)));
        EXPECT_TRUE(params.validate().empty()) << params.validate();

        // Compare every serialized field with the original profile plus just the scheduled steps.
        auto expected = OptimizationParameters::lidar_defaults();
        restore_step_schedule(expected, capture_step_schedule(automatic_params(views)));
        EXPECT_EQ(params.to_json(), expected.to_json());
        const auto fast = params.to_json();
        params = OptimizationParameters::from_json(fast);
        EXPECT_EQ(params.to_json(), fast);
        params.apply_training_schedule("linear");
        auto classic = OptimizationParameters::lidar_defaults();
        classic.training_schedule = "linear";
        classic.steps_scaler = classic.image_count_scaler = image_count_scaler_for_views(views);
        classic.apply_step_scaling();
        EXPECT_EQ(params.to_json(), classic.to_json());
        EXPECT_TRUE(params.validate().empty()) << params.validate();
        params.apply_training_schedule("fast");
        EXPECT_EQ(params.to_json(), fast);
    }
}

TEST(MrnfAutomaticScheduleTest, FastLidarKeepsNativeRaysAndBoundsDenseSurfelUpdates) {
    auto lidar = OptimizationParameters::lidar_defaults();
    lidar.max_cap = 8'000'000;
    const SchedulePolicy classic(lidar);
    EXPECT_EQ(classic.lidar_shell_start, 200);
    EXPECT_EQ(classic.lidar_solid_start, 1'500);
    EXPECT_EQ(classic.lidar_solid_full, 4'500);
    EXPECT_EQ(classic.lidar_sky_vote_start, 3'000);
    EXPECT_EQ(classic.lidar_transient_finalize, (std::array<int, 2>{3'000, 5'500}));
    EXPECT_EQ(classic.lidar_transient_end, 6'000);
    EXPECT_EQ(classic.opacity_decay, (OpacityDecayScales{1.0f, 1.0f}));
    EXPECT_DOUBLE_EQ(classic.refine_rate, 1.0);

    for (const size_t views : {300u, 600u, 3'000u}) {
        SCOPED_TRACE(views);
        lidar.apply_automatic_schedule(views);
        const SchedulePolicy fast(lidar);
        const auto stage = fast.coarse_stage(1, 2594, 1681);
        EXPECT_EQ(stage.factor, 1);
        EXPECT_EQ(stage.width, 2594);
        EXPECT_EQ(stage.height, 1681);
        EXPECT_FLOAT_EQ(stage.cap_fraction, 1.0f);
        EXPECT_EQ(fast.lr_boost, 1.0f);
        EXPECT_EQ(fast.grow_boost, 1.0f);
        EXPECT_EQ(fast.early_grow_fraction, 0.0f);
        const float limit = std::min(1.0f, static_cast<float>(lidar.refine_every) / 163.0f);
        EXPECT_LE(fast.refine_rate, limit);
        EXPECT_LE(fast.opacity_decay.haze, limit);
        EXPECT_LE(fast.opacity_decay.solid, limit);
        EXPECT_EQ(fast.ppisp_warmup, 100);
        EXPECT_NEAR(fast.lidar_shell_start, 200 * fast.ramp_scale, 0.51f);
        EXPECT_NEAR(fast.lidar_solid_start, 1'500 * fast.ramp_scale, 0.51f);
        EXPECT_NEAR(fast.lidar_solid_full, 4'500 * fast.ramp_scale, 0.51f);
        EXPECT_FLOAT_EQ(fast.lidar_solid_ramp(fast.lidar_solid_start), 0.0f);
        EXPECT_FLOAT_EQ(fast.lidar_solid_ramp(fast.lidar_solid_full), 1.0f);
        EXPECT_LT(fast.lidar_sky_vote_start, fast.sky_prune_start);
        EXPECT_LT(fast.lidar_solid_start, fast.lidar_transient_finalize.front());
        EXPECT_LT(fast.lidar_transient_finalize.back(), fast.lidar_transient_end);
        EXPECT_NEAR(fast.lidar_transient_end, 6'000 * fast.ramp_scale, 0.51f);
        EXPECT_LT(fast.lidar_transient_end, static_cast<int>(lidar.iterations * 45 / 100));
    }
    lidar.ppisp_warmup_steps = 75;
    EXPECT_EQ(SchedulePolicy(lidar).ppisp_warmup, 75);
}

TEST(MrnfAutomaticScheduleTest, FastLidarStartsAtHalfAndFullCapacityWithoutBoostingGeometry) {
    for (const int cap : {32, 16}) {
        SCOPED_TRACE(cap);
        auto params = OptimizationParameters::lidar_defaults();
        params.max_cap = cap;
        params.apply_automatic_schedule(300);
        auto splat = make_minimal_splat(16);
        MRNF strategy(splat);
        strategy.initialize(params);
        EXPECT_EQ(strategy.debug_state(1, 16).growth_capacity, cap);
        EXPECT_FALSE(strategy.is_refining(0));
        EXPECT_FALSE(strategy.is_refining(124));
        EXPECT_TRUE(strategy.is_refining(125));
        const auto& optimizer = strategy.get_optimizer();
        EXPECT_DOUBLE_EQ(optimizer.get_param_lr(ParamType::Scaling), params.scaling_lr);
        EXPECT_DOUBLE_EQ(optimizer.get_param_lr(ParamType::Rotation), params.rotation_lr);
        EXPECT_DOUBLE_EQ(optimizer.get_param_lr(ParamType::Opacity), params.opacity_lr);
    }
}

TEST(MrnfAutomaticScheduleTest, LidarCliFollowsTheScheduleUnlessTheUserSetsSteps) {
    for (const auto& flags : std::vector<std::vector<std::string>>{
             {"--profile", "lidar"},
             {"--profile", "lidar", "--schedule", "fast"}}) {
        const auto parsed = parse_cli(flags);
        ASSERT_TRUE(parsed);
        EXPECT_FALSE(steps_are_pinned(*parsed));
        const auto opened = opened_in_app(*parsed, 600);
        EXPECT_TRUE(opened.fast_schedule);
        EXPECT_TRUE(opened.use_lidar_priors);
        EXPECT_EQ(opened.iterations, 24'300u);
        EXPECT_EQ(opened.refine_every, 145u);
        EXPECT_TRUE(opened.validate().empty()) << opened.validate();
    }
    const auto linear = parse_cli({"--profile", "lidar", "--schedule", "linear"});
    ASSERT_TRUE(linear);
    EXPECT_FALSE(steps_are_pinned(*linear));
    const auto scaled = opened_in_app(*linear, 600);
    EXPECT_EQ(scaled.iterations, 60'000u);
    EXPECT_EQ(scaled.refine_every, 326u);
    EXPECT_FALSE(scaled.fast_schedule);
    EXPECT_TRUE(scaled.validate().empty()) << scaled.validate();
    for (const auto& flags : std::vector<std::vector<std::string>>{
             {"--profile", "lidar", "--iter", "15000"},
             {"--profile", "lidar", "--steps-scaler", "0.5"}}) {
        const auto parsed = parse_cli(flags);
        ASSERT_TRUE(parsed);
        EXPECT_TRUE(steps_are_pinned(*parsed));
        const auto opened = opened_in_app(*parsed, 300);
        EXPECT_EQ(opened.training_schedule, "linear");
        EXPECT_FALSE(opened.fast_schedule);
        EXPECT_EQ(opened.iterations, 15'000u);
        EXPECT_EQ(opened.refine_every, flags[2] == "--iter" ? 163u : 82u);
        EXPECT_TRUE(opened.lidar_solid_field);
        EXPECT_TRUE(opened.validate().empty()) << opened.validate();
    }
}

TEST(MrnfAutomaticScheduleTest, TheMarkerIsStoredOnlyWhenSet) {
    const auto classic = OptimizationParameters::mrnf_defaults();
    EXPECT_FALSE(classic.to_json().contains("fast_schedule"));
    EXPECT_FALSE(OptimizationParameters::from_json(classic.to_json()).fast_schedule);

    const auto automatic = automatic_params(kViewsFor24k);
    const auto json = automatic.to_json();
    ASSERT_TRUE(json.contains("fast_schedule"));
    EXPECT_EQ(json.at("fast_schedule"), true);
    const auto restored = OptimizationParameters::from_json(json);
    EXPECT_TRUE(restored.fast_schedule);
    EXPECT_EQ(restored.to_json(), json);

    // Only MRNF has this schedule.
    auto other = OptimizationParameters::mcmc_defaults().to_json();
    other["fast_schedule"] = true;
    EXPECT_FALSE(OptimizationParameters::from_json(other).fast_schedule);

    // The steps the app keeps aside while a clip is open carry the marker too, both ways.
    auto params = classic;
    restore_step_schedule(params, capture_step_schedule(automatic));
    EXPECT_EQ(capture_step_schedule(params), capture_step_schedule(automatic));
    EXPECT_TRUE(params.fast_schedule);
    EXPECT_EQ(params.ppisp_warmup_steps, automatic.ppisp_warmup_steps);
    restore_step_schedule(params, capture_step_schedule(classic));
    EXPECT_EQ(capture_step_schedule(params), capture_step_schedule(classic));
    EXPECT_FALSE(params.fast_schedule);
    EXPECT_EQ(params.ppisp_warmup_steps, classic.ppisp_warmup_steps);
}

TEST(MrnfAutomaticScheduleTest, ARunWithoutStepValuesIsAutomatic) {
    for (const auto& flags : std::vector<std::vector<std::string>>{
             {},
             {"--strategy", "mrnf"},
             {"--sh-degree", "2", "--max-cap", "1000000"}}) {
        const auto params = parse_cli(flags);
        ASSERT_TRUE(params);
        EXPECT_FALSE(steps_are_pinned(*params));
        EXPECT_FALSE(params->optimization.fast_schedule) << "the view count is not known yet";
        const auto small = opened_in_app(*params, kViewsFor16k);
        EXPECT_TRUE(small.fast_schedule);
        EXPECT_EQ(small.iterations, 16'000u);
        EXPECT_EQ(small.stop_refine, 14'400u);
        const auto large = opened_in_app(*params, kViewsFor24k);
        EXPECT_TRUE(large.fast_schedule);
        EXPECT_EQ(large.iterations, 24'300u);
        EXPECT_EQ(large.stop_refine, 21'870u);
        EXPECT_EQ(large.refine_every, 145u);
    }
}

TEST(MrnfAutomaticScheduleTest, AnyStepValueFromTheUserGivesTheClassicSchedule) {
    const auto defaults = OptimizationParameters::mrnf_defaults();
    struct Pin {
        std::vector<std::string> flags;
        size_t iterations;
    };
    for (const auto& [flags, iterations] : std::initializer_list<Pin>{{{"-i", "30000"}, 30'000},
                                                                      {{"-i", "7000"}, 7'000},
                                                                      {{"--steps-scaler", "1"}, 30'000},
                                                                      {{"--steps-scaler", "0.5"}, 15'000},
                                                                      {{"--morton-reorder-interval", "4000"}, 30'000},
                                                                      {{"--sh-degree-interval", "500"}, 30'000}}) {
        SCOPED_TRACE(std::format("{} {}", flags[0], flags[1]));
        const auto params = parse_cli(flags);
        ASSERT_TRUE(params);
        EXPECT_TRUE(steps_are_pinned(*params));
        EXPECT_EQ(params->optimization.iterations, iterations);
        EXPECT_FALSE(params->optimization.fast_schedule);
        EXPECT_EQ(params->optimization.training_schedule, "linear");
        const auto opened = opened_in_app(*params, kViewsFor16k);
        EXPECT_FALSE(opened.fast_schedule);
        EXPECT_EQ(opened.training_schedule, "linear");
        EXPECT_EQ(opened.iterations, iterations);
        EXPECT_EQ(SchedulePolicy(opened).lr_boost, 1.0f);
    }
    {
        // --iter leaves the refinement of the classic schedule alone.
        const auto params = parse_cli({"-i", "30000"});
        ASSERT_TRUE(params);
        const auto opened = opened_in_app(*params, kViewsFor16k);
        EXPECT_EQ(opened.stop_refine, defaults.stop_refine);
        EXPECT_EQ(opened.grow_until_iter, defaults.grow_until_iter);
        EXPECT_EQ(opened.refine_every, defaults.refine_every);
    }

    for (const auto& [key, value] : std::initializer_list<std::pair<std::string, nlohmann::json>>{
             {"iterations", 20'000},
             {"iterations", 30'000}, // the default, but the user wrote it down
             {"stop_refine", 10'000},
             {"refine_every", 150},
             {"grow_until_iter", 12'000},
             {"save_steps", nlohmann::json::array({5'000, 30'000})},
             {"steps_scaler", 1.0}}) {
        SCOPED_TRACE(key);
        auto config = defaults.to_json(); // a config file has to hold every step value
        config[key] = value;
        const auto params = parse_cli_with_config(config);
        ASSERT_TRUE(params);
        EXPECT_TRUE(steps_are_pinned(*params));
        EXPECT_FALSE(params->optimization.fast_schedule);
        const auto opened = opened_in_app(*params, kViewsFor16k);
        EXPECT_FALSE(opened.fast_schedule);
        EXPECT_EQ(opened.iterations, key == "iterations" ? value.get<size_t>() : size_t{30'000});
        if (key == "stop_refine")
            EXPECT_EQ(opened.stop_refine, 10'000u);
    }

    // --iter also ends the automatic schedule of a config file that an automatic run saved.
    auto file = automatic_params(kViewsFor24k);
    file.remove_step_scaling(); // files hold unscaled steps
    const auto saved = file.to_json();
    const auto as_saved = parse_cli_with_config(saved);
    ASSERT_TRUE(as_saved);
    EXPECT_TRUE(as_saved->optimization.fast_schedule);
    EXPECT_EQ(as_saved->optimization.training_schedule, "fast");
    EXPECT_EQ(as_saved->optimization.iterations, 24'300u);
    EXPECT_EQ(as_saved->optimization.stop_refine, 21'870u);
    const auto pinned = parse_cli_with_config(saved, {"-i", "20000"});
    ASSERT_TRUE(pinned);
    EXPECT_FALSE(pinned->optimization.fast_schedule);
    EXPECT_EQ(pinned->optimization.training_schedule, "linear");
    EXPECT_EQ(pinned->optimization.iterations, 20'000u);
    EXPECT_EQ(pinned->optimization.stop_refine, defaults.stop_refine);
    EXPECT_EQ(pinned->optimization.refine_every, defaults.refine_every);

    // A count typed in the panel.
    lfs::vis::ParameterManager manager;
    ASSERT_TRUE(manager.ensureLoaded().has_value());
    manager.autoScaleSteps(kViewsFor16k);
    ASSERT_TRUE(manager.copyActiveParams().fast_schedule);
    manager.modifyActiveParams([](OptimizationParameters& active) { active.iterations = 20'000; });
    const auto typed = manager.copyActiveParams();
    EXPECT_FALSE(typed.fast_schedule);
    EXPECT_EQ(typed.training_schedule, "linear");
    EXPECT_EQ(typed.iterations, 20'000u);
    EXPECT_EQ(typed.stop_refine, defaults.stop_refine);
}

TEST(MrnfAutomaticScheduleTest, TheScheduleFlagSelectsTheSteps) {
    for (const auto& flags : std::vector<std::vector<std::string>>{{"--schedule", "fast"},
                                                                   {"--schedule", "auto"},
                                                                   {"--schedule", "default"},
                                                                   {"--training-schedule", "fast"}}) {
        SCOPED_TRACE(std::format("{} {}", flags[0], flags[1]));
        const auto params = parse_cli(flags);
        ASSERT_TRUE(params);
        EXPECT_FALSE(steps_are_pinned(*params));
        EXPECT_TRUE(params->overrides.has_optimization_key("training_schedule"));
        EXPECT_EQ(params->optimization.training_schedule, "fast");
        for (const auto [views, iterations] :
             std::initializer_list<std::pair<size_t, size_t>>{{kViewsFor16k, 16'000}, {kViewsFor24k, 24'300}}) {
            const auto opened = opened_in_app(*params, views);
            EXPECT_EQ(opened.training_schedule, "fast");
            EXPECT_TRUE(opened.fast_schedule);
            EXPECT_EQ(opened.iterations, iterations);
        }
    }

    for (const auto& flags : std::vector<std::vector<std::string>>{{"--schedule", "linear"},
                                                                   {"--schedule", "classic"},
                                                                   {"--training-schedule", "linear"}}) {
        SCOPED_TRACE(std::format("{} {}", flags[0], flags[1]));
        const auto params = parse_cli(flags);
        ASSERT_TRUE(params);
        EXPECT_FALSE(steps_are_pinned(*params)) << "the linear run still follows the view count";
        EXPECT_EQ(params->optimization.training_schedule, "linear");
        EXPECT_FALSE(params->optimization.fast_schedule);
        for (const auto [views, scaler] :
             std::initializer_list<std::pair<size_t, float>>{{kViewsFor16k, 1.0f}, {kViewsFor24k, 2.0f}}) {
            auto expected = OptimizationParameters::mrnf_defaults();
            expected.apply_classic_mrnf_schedule_defaults(scaler);
            const auto opened = opened_in_app(*params, views);
            EXPECT_EQ(opened.training_schedule, "linear");
            EXPECT_EQ(capture_step_schedule(opened), capture_step_schedule(expected));
            EXPECT_EQ(SchedulePolicy(opened).lr_boost, 1.0f);
        }
    }

    // Linear goes together with a run length.
    const auto typed = parse_cli({"--schedule", "linear", "-i", "20000"});
    ASSERT_TRUE(typed);
    EXPECT_EQ(typed->optimization.training_schedule, "linear");
    EXPECT_EQ(typed->optimization.iterations, 20'000u);
    EXPECT_EQ(opened_in_app(*typed, kViewsFor24k).iterations, 20'000u);

    // It also ends the automatic schedule of a config file that an automatic run saved.
    auto file = automatic_params(kViewsFor24k);
    file.remove_step_scaling();
    const auto linear = parse_cli_with_config(file.to_json(), {"--schedule", "linear"});
    ASSERT_TRUE(linear);
    EXPECT_EQ(linear->optimization.training_schedule, "linear");
    EXPECT_FALSE(linear->optimization.fast_schedule);
    EXPECT_EQ(capture_step_schedule(linear->optimization),
              capture_step_schedule(OptimizationParameters::mrnf_defaults()));
}

TEST(MrnfAutomaticScheduleTest, TheScheduleFlagRejectsUnknownNamesAndFixedRunLengths) {
    const auto error = [](const std::vector<std::string>& flags) {
        std::vector<const char*> argv{"LichtFeld-Studio", "-d", "/tmp/dataset", "-o", "/tmp/out"};
        for (const auto& flag : flags)
            argv.push_back(flag.c_str());
        const auto parsed = lfs::core::args::parse_args_and_params(static_cast<int>(argv.size()), argv.data());
        EXPECT_FALSE(parsed.has_value());
        return parsed ? std::string{} : parsed.error();
    };
    for (const char* const name : {"quick", "Fast", "30000", ""}) {
        SCOPED_TRACE(name);
        const auto message = error({"--schedule", name});
        EXPECT_NE(message.find("'fast'"), std::string::npos) << message;
        EXPECT_NE(message.find("'linear'"), std::string::npos) << message;
    }
    for (const auto& length : std::vector<std::vector<std::string>>{
             {"-i", "20000"},
             {"--iter", "30000"},
             {"--steps-scaler", "2"}}) {
        SCOPED_TRACE(length[0]);
        for (const char* const name : {"fast", "auto"}) {
            const auto message = error({"--schedule", name, length[0], length[1]});
            EXPECT_NE(message.find("--schedule fast cannot be combined with --iter or --steps-scaler"), std::string::npos)
                << message;
            EXPECT_NE(message.find("--schedule linear"), std::string::npos) << message;
        }
    }
}

TEST(MrnfAutomaticScheduleTest, AResumedRunChangesItsScheduleOnlyWhenAsked) {
    const auto resumed = [](const OptimizationParameters& saved, const std::vector<std::string>& flags) {
        const auto cli = parse_cli(flags);
        TrainingParameters run;
        run.optimization = OptimizationParameters::from_json(saved.to_json());
        if (cli)
            apply_explicit_training_overrides(run, cli->overrides);
        return run.optimization;
    };
    const auto fast = automatic_params(kViewsFor24k);
    auto linear = OptimizationParameters::mrnf_defaults();
    linear.apply_classic_mrnf_schedule_defaults(2.0f);
    linear.training_schedule = "linear";

    EXPECT_EQ(resumed(fast, {}).to_json(), fast.to_json());
    EXPECT_EQ(resumed(fast, {"--schedule", "fast"}).to_json(), fast.to_json());
    EXPECT_EQ(resumed(linear, {}).to_json(), linear.to_json());
    EXPECT_EQ(resumed(linear, {"--schedule", "linear"}).to_json(), linear.to_json());
    // Either way the steps belong to the views of the saved run.
    EXPECT_EQ(resumed(fast, {"--schedule", "linear"}).to_json(), linear.to_json());
    EXPECT_EQ(resumed(linear, {"--schedule", "fast"}).to_json(), fast.to_json());
}

TEST(MrnfAutomaticScheduleTest, LargeCapturesKeepPersistentGrowth) {
    auto splat = make_minimal_splat(16, 0);
    MRNF strategy(splat);
    strategy.initialize(small_model_params());
    const auto cam = make_dummy_camera(0);
    for (const size_t num_views : {1'500u, 3'000u}) {
        auto params = small_model_params();
        params.apply_automatic_schedule(num_views);
        strategy.set_optimization_params(params);
        std::vector<std::shared_ptr<Camera>> views(num_views, cam);
        strategy.set_training_dataset(
            std::make_shared<CameraDataset>(std::move(views), lfs::training::DatasetConfig{}));
        EXPECT_TRUE(strategy.debug_state().persistent_growth) << num_views;
    }
}

TEST(MrnfAutomaticScheduleTest, RefinementRatesKeepTheTotalDecay) {
    auto splat = make_minimal_splat(16, 0);
    MRNF strategy(splat);
    const auto classic = small_model_params();
    strategy.initialize(classic);
    EXPECT_DOUBLE_EQ(strategy.schedule().refine_rate, 1.0);
    const double classic_integral = cumulative_decay_integral(classic, strategy.schedule().refine_rate);

    // Fewer or more refinements than the classic run, each with a rate that makes up for it.
    for (const size_t views : {kViewsFor16k, size_t{375}, kViewsFor24k, size_t{900}, size_t{1'200},
                               size_t{5'603}, size_t{13'946}}) {
        auto params = classic;
        params.apply_automatic_schedule(views);
        strategy.set_optimization_params(params);
        const double scale = strategy.schedule().refine_rate;
        EXPECT_GE(scale, 0.15) << views;
        EXPECT_LE(scale, 1.50) << views;
        EXPECT_NEAR(cumulative_decay_integral(params, scale), classic_integral, 0.06 * classic_integral) << views;
    }

    // Retirement and exchange follow the same rate.
    auto params = classic;
    params.apply_automatic_schedule(kViewsFor16k);
    strategy.set_optimization_params(params);
    EXPECT_DOUBLE_EQ(strategy.schedule().refine_rate, 1.50);
    const int stop = static_cast<int>(params.grow_until_iter);
    const size_t fast_retire = MRNF::retire_count(5'000, 4'000, stop, 100'000, strategy.schedule().refine_rate);
    const size_t fast_exchange = strategy.debug_state(5'000, 100'000).exchange_quota;
    params.fast_schedule = false;
    strategy.set_optimization_params(params);
    EXPECT_GT(fast_retire, MRNF::retire_count(5'000, 4'000, stop, 100'000, strategy.schedule().refine_rate));
    EXPECT_GT(fast_exchange, strategy.debug_state(5'000, 100'000).exchange_quota);
}

TEST(MrnfAutomaticScheduleTest, PacedGrowthRequiresLargeStaticFastSplit) {
    OptimizationParameters p;
    p.strategy = "mrnf";
    p.fast_schedule = true;
    p.max_cap = 5'000'000;
    p.refine_every = 196;
    p.iterations = 57'900;
    p.image_count_scaler = 8.52f;
    const SchedulePolicy large(p, 2556);
    ASSERT_TRUE(large.paced_growth);
    EXPECT_EQ(large.sh_promotions, (std::array<int, 3>{639, 1917, 3834}));
    EXPECT_FLOAT_EQ(large.lr_boost, 1.25f);
    EXPECT_FLOAT_EQ(large.grow_boost, 1.f);
    EXPECT_EQ(large.early_grow_end, -1);
    EXPECT_FALSE(SchedulePolicy(p, 979).paced_growth);
    EXPECT_TRUE(SchedulePolicy(p, 980).paced_growth);
    EXPECT_TRUE(SchedulePolicy(p, 981).paced_growth);
    p.refine_every = 1304; // 8x classic cadence must not disable paced_growth on large captures (#4881)
    EXPECT_FALSE(SchedulePolicy(p, 979).paced_growth);
    EXPECT_TRUE(SchedulePolicy(p, 980).paced_growth);
    EXPECT_TRUE(SchedulePolicy(p, 6027).paced_growth);
    p.refine_every = 100;
    EXPECT_FALSE(SchedulePolicy(p, 979).paced_growth);
    p.iterations = 1000;
    EXPECT_EQ(SchedulePolicy(p, 2556).sh_promotions[2], 200);
    p.use_lidar_priors = true;
    EXPECT_FALSE(SchedulePolicy(p, 2556).paced_growth);
    p.use_lidar_priors = false;
    p.fast_schedule = false;
    EXPECT_FALSE(SchedulePolicy(p, 2556).paced_growth);
}

TEST(MrnfAutomaticScheduleTest, CoarseStageLimitsGrowthAndBlobSeeding) {
    auto splat = make_minimal_splat(16, 0);
    MRNF strategy(splat);
    auto params = small_model_params();
    params.max_cap = 1'000'000;
    params.apply_automatic_schedule(kViewsFor16k);
    strategy.initialize(params);
    EXPECT_FLOAT_EQ(strategy.debug_state().coarse_resolution_cap, 1.0f);
    const int full_capacity = strategy.debug_state(500).growth_capacity;

    strategy.set_coarse_resolution_cap(0.35f);
    EXPECT_LE(strategy.debug_state(500).growth_capacity, 350'000);
    strategy.set_coarse_resolution_cap(0.15f);
    EXPECT_LE(strategy.debug_state(500).growth_capacity, 150'000);

    const auto cam = make_dummy_camera(0);
    RenderOutput output{};
    output.camera = cam.get();
    output.target_image = Tensor::zeros(TensorShape({3, 8, 8}), Device::CUDA);
    strategy.post_render(100, output);
    EXPECT_EQ(strategy.debug_state().blob_views_seen, 0) << "a small image has no detail to seed from";

    strategy.set_coarse_resolution_cap(1.0f);
    EXPECT_EQ(strategy.debug_state(500).growth_capacity, full_capacity);
    EXPECT_GT(full_capacity, 350'000);
    strategy.post_render(2'400, output);
    EXPECT_EQ(strategy.debug_state().blob_views_seen, 1);
}

TEST(MrnfAutomaticScheduleTest, BlobSeedingWaitsForEveryViewAfterTheCoarseStage) {
    constexpr int kViews = 6;
    std::vector<std::shared_ptr<Camera>> cameras;
    for (int i = 0; i < kViews; ++i)
        cameras.push_back(make_dummy_camera(1000 * i + 7)); // uids are sparse
    const auto dataset = std::make_shared<CameraDataset>(cameras, lfs::training::DatasetConfig{});
    const auto image = Tensor::zeros(TensorShape({3, 8, 8}), Device::CUDA);

    const auto draw = [&](MRNF& strategy, const std::initializer_list<int> views) {
        for (const int view : views) {
            RenderOutput output{};
            output.camera = cameras[static_cast<size_t>(view)].get();
            output.target_image = image;
            strategy.post_render(2'400, output);
        }
    };
    const auto initialize = [&](MRNF& strategy, const bool automatic) {
        auto params = small_model_params();
        if (automatic)
            params.apply_automatic_schedule(kViews);
        strategy.initialize(params);
        strategy.set_training_dataset(dataset);
    };

    // Full resolution starts two draws before the end of an epoch; the next epoch ends with view 0.
    {
        auto splat = make_minimal_splat(16, 0);
        MRNF strategy(splat);
        initialize(strategy, true);
        strategy.set_coarse_resolution_cap(0.35f);
        draw(strategy, {0, 1, 2, 3});
        EXPECT_EQ(strategy.debug_state().blob_unique_views_seen, 0) << "coarse draws do not count";
        strategy.set_coarse_resolution_cap(1.0f);
        draw(strategy, {4, 5, 5, 4, 3, 2, 1});
        EXPECT_EQ(strategy.debug_state().blob_views_seen, kViews + 1);
        EXPECT_EQ(strategy.debug_state().blob_unique_views_seen, kViews - 1);
        EXPECT_FALSE(strategy.blob_views_complete()) << "N + 1 draws are not N views";
        draw(strategy, {0});
        EXPECT_EQ(strategy.debug_state().blob_unique_views_seen, kViews);
        EXPECT_TRUE(strategy.blob_views_complete());
    }

    // A view the sampler never draws must not hold the seeds back for good.
    {
        auto splat = make_minimal_splat(16, 0);
        MRNF strategy(splat);
        initialize(strategy, true);
        draw(strategy, {1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1});
        EXPECT_FALSE(strategy.blob_views_complete());
        draw(strategy, {2});
        EXPECT_TRUE(strategy.blob_views_complete());
    }

    // The classic schedule has no coarse stage: one draw more than there are views is enough.
    {
        auto splat = make_minimal_splat(16, 0);
        MRNF strategy(splat);
        initialize(strategy, false);
        draw(strategy, {0, 1, 2, 3, 4, 5});
        EXPECT_FALSE(strategy.blob_views_complete());
        draw(strategy, {0});
        EXPECT_TRUE(strategy.blob_views_complete());
    }
}

// MRNF names this test as a friend.
TEST(MrnfAutomaticScheduleTest, FastLrCompressionRaisesOnlyMrnfOpacityAndScaleRates) {
    auto params = OptimizationParameters::mrnf_defaults();
    EXPECT_EQ(SchedulePolicy(params).lr_boost, 1.0f);
    params.iterations = 7'000;
    EXPECT_EQ(SchedulePolicy(params).lr_boost, 1.0f) << "a short classic run keeps its rates";
    for (const auto [views, expected] : std::initializer_list<std::pair<size_t, float>>{
             {1, 1.5f},
             {kViewsFor16k, 1.5f},
             {375, 1.5f},
             {kViewsFor20k, 1.5f},
             {kViewsFor24k, 1.5f},
             {3'000, 1.5f},
             {13'946, 1.5f}})
        EXPECT_FLOAT_EQ(SchedulePolicy(automatic_params(views)).lr_boost, expected) << views;
    // It compares with the classic run on the same views: 30,000 steps up to 300 views, 60,000 on 600.
    for (const auto [views, iterations, expected] : std::initializer_list<std::tuple<size_t, size_t, float>>{
             {kViewsFor16k, 24'000, 1.25f},
             {kViewsFor16k, 30'000, 1.0f},
             {kViewsFor16k, 48'000, 1.0f},
             {kViewsFor24k, 30'000, 1.5f},
             {kViewsFor24k, 48'000, 1.25f},
             {kViewsFor24k, 60'000, 1.0f}}) {
        auto longer = automatic_params(views);
        longer.iterations = iterations;
        EXPECT_FLOAT_EQ(SchedulePolicy(longer).lr_boost, expected) << views << ' ' << iterations;
    }

    const auto automatic = automatic_params(kViewsFor16k);
    auto same_steps_classic = automatic;
    same_steps_classic.fast_schedule = false;
    auto mcmc = OptimizationParameters::mcmc_defaults();
    mcmc.iterations = 16'000;
    mcmc.fast_schedule = true;
    for (const auto type : AdamOptimizer::all_param_types()) {
        const bool raised = type != ParamType::Means && type != ParamType::Sh0;
        EXPECT_DOUBLE_EQ(fast_group_lr_boost(SchedulePolicy(automatic), type), raised ? 1.5 : 1.0);
        EXPECT_EQ(fast_group_lr_boost(SchedulePolicy(same_steps_classic), type), 1.0);
        EXPECT_EQ(fast_group_lr_boost(SchedulePolicy(mcmc), type), 1.0);
    }
    // The stored rates stay as they are, so they cannot be raised twice.
    const auto defaults = OptimizationParameters::mrnf_defaults();
    EXPECT_EQ(automatic.opacity_lr, defaults.opacity_lr);
    EXPECT_EQ(automatic.scaling_lr, defaults.scaling_lr);
    EXPECT_EQ(automatic.scaling_lr_end, defaults.scaling_lr_end);
    EXPECT_EQ(automatic.rotation_lr, defaults.rotation_lr);
    EXPECT_EQ(automatic.shs_lr, defaults.shs_lr);

    params = small_model_params();
    params.apply_automatic_schedule(kViewsFor16k);
    auto splat = make_minimal_splat(16, 0);
    MRNF strategy(splat);
    strategy.initialize(params);
    const auto& optimizer = strategy.get_optimizer();
    const double opacity = static_cast<double>(params.opacity_lr) * 1.5;
    const double scaling = static_cast<double>(params.scaling_lr) * 1.5;
    const double scaling_end = static_cast<double>(params.scaling_lr_end) * 1.5;
    EXPECT_DOUBLE_EQ(optimizer.get_param_lr(ParamType::Opacity), opacity);
    EXPECT_DOUBLE_EQ(optimizer.get_param_lr(ParamType::Scaling), scaling);
    EXPECT_DOUBLE_EQ(strategy._scale_lr_current, scaling);
    EXPECT_NEAR(strategy._scale_lr_current * std::pow(strategy._scale_lr_gamma, 16'000.0), scaling_end,
                1e-9 * scaling_end);

    // A live parameter update keeps the current rate and still heads for the raised end.
    strategy.set_optimization_params(params);
    EXPECT_DOUBLE_EQ(strategy._scale_lr_current, scaling);
    EXPECT_NEAR(strategy._scale_lr_current * std::pow(strategy._scale_lr_gamma, 16'000.0), scaling_end,
                1e-9 * scaling_end);

    // The late anneal starts from the raised opacity rate, so there is no jump where growth ends.
    strategy.apply_late_lr_anneal(static_cast<int>(params.grow_until_iter));
    EXPECT_DOUBLE_EQ(optimizer.get_param_lr(ParamType::Opacity), opacity);
    strategy.apply_late_lr_anneal(static_cast<int>(params.iterations));
    EXPECT_NEAR(optimizer.get_param_lr(ParamType::Opacity), opacity * params.late_lr_anneal, 1e-12);
}

TEST(MrnfAutomaticScheduleTest, RateBoostsHoldInSetupAndLateAnneal) {
    // The boost shrinks when a run is longer than the schedule asks for.
    for (const auto [views, iterations, boost] : std::initializer_list<std::tuple<size_t, size_t, double>>{
             {kViewsFor16k, 16'000, 1.5},
             {kViewsFor24k, 24'300, 1.5},
             {kViewsFor24k, 48'000, 1.25},
             {kViewsFor24k, 60'000, 1.0}}) {
        SCOPED_TRACE(iterations);
        auto params = rate_test_params(views, true);
        params.iterations = iterations;
        const auto rates = schedule_rates(params);
        auto classic_params = rate_test_params(views, false);
        classic_params.iterations = iterations;
        const auto classic = schedule_rates(classic_params);
        for (const auto& [type, stored_rate] : std::initializer_list<std::pair<ParamType, double>>{
                 {ParamType::ShN, params.shs_lr / 20.0f},
                 {ParamType::Rotation, params.rotation_lr},
                 {ParamType::Opacity, params.opacity_lr}}) {
            expect_group_boost(rates, params, type, stored_rate, boost);
            expect_group_boost(classic, classic_params, type, stored_rate, 1.0);
        }
        expect_group_boost(rates, params, ParamType::Sh0, params.shs_lr, 1.0);
        for (const auto stage : {&ScheduleRates::created, &ScheduleRates::initial, &ScheduleRates::anneal_start,
                                 &ScheduleRates::anneal_middle})
            EXPECT_EQ((rates.*stage).at(ParamType::Means), (classic.*stage).at(ParamType::Means));
    }
}

TEST(MrnfAutomaticScheduleTest, SolidSplatsKeepTheClassicDecayPerStep) {
    // 1.5 times per refinement on haze; on solid splats the classic decay per training step (125 of 163 steps).
    constexpr float kSolid = 125.0f / 163.0f;
    EXPECT_EQ(fast_opacity_decay_scales(1.5f, 125), (OpacityDecayScales{1.5f, kSolid}));
    // Never stronger than on haze: long runs refine so rarely that both are the same.
    EXPECT_EQ(fast_opacity_decay_scales(0.6f, 203), (OpacityDecayScales{0.6f, 0.6f}));

    auto splat = make_minimal_splat(16, 0);
    MRNF strategy(splat);
    auto params = small_model_params();
    strategy.initialize(params);
    EXPECT_EQ(strategy.schedule().opacity_decay, (OpacityDecayScales{1.0f, 1.0f}));
    params.apply_automatic_schedule(kViewsFor16k);
    strategy.set_optimization_params(params);
    EXPECT_EQ(strategy.schedule().opacity_decay, (OpacityDecayScales{1.5f, kSolid}));
    EXPECT_DOUBLE_EQ(strategy.schedule().refine_rate, 1.5) << "scale decay, exchange and retirement keep the full rate";
}

TEST(MrnfAutomaticScheduleTest, SolidPreservingDecayKernelTapersWithOpacity) {
    const std::vector<float> opacities{0.02f, 0.1f, 0.3f, 0.5f, 0.8f, 0.95f, 0.99f, 0.999f};
    const size_t n = opacities.size();
    std::vector<float> logits(n);
    for (size_t i = 0; i < n; ++i)
        logits[i] = std::log(opacities[i] / (1.0f - opacities[i]));
    constexpr float kHaze = 0.004f * 1.5f;
    constexpr float kSolid = 0.004f * 125.0f / 163.0f;
    constexpr float kScale = 0.002f * 1.5f;
    constexpr float kTrainT = 0.25f;
    const auto planar = Tensor::from_vector(std::vector<bool>(n, true), {n}, Device::CUDA);

    struct Result {
        std::vector<float> opacity;
        std::vector<float> scale;
        bool operator==(const Result&) const = default;
    };
    const auto decay = [&](const float solid, const bool opaque_preserving = false, const bool planar_wall = false) {
        auto opacity = Tensor::from_vector(logits, {n}, Device::CUDA);
        auto scale = Tensor::zeros({n, 3}, Device::CUDA);
        mrnf_strategy::launch_mrnf_decay(
            opacity.ptr<float>(), scale.ptr<float>(), nullptr, 0, kHaze, kScale, kTrainT, n, nullptr, nullptr, nullptr,
            opaque_preserving, false, 0.0f, planar_wall ? planar.ptr<bool>() : nullptr, planar_wall ? n : 0, solid);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return Result{opacity.cpu().to_vector(), scale.cpu().to_vector()};
    };

    // Off (negative) and equal rates are the plain decay bit for bit.
    const auto plain = decay(-1.0f);
    EXPECT_EQ(decay(kHaze), plain);
    // The older reliefs keep their own taper.
    EXPECT_EQ(decay(kSolid, true), decay(-1.0f, true));
    EXPECT_EQ(decay(kSolid, false, true), decay(-1.0f, false, true));

    const auto tapered = decay(kSolid);
    const auto none_on_solid = decay(0.0f);
    EXPECT_EQ(tapered.scale, plain.scale) << "scale decay does not change";
    const auto loss = [&](const Result& result, const size_t i) {
        return static_cast<double>(opacities[i]) - 1.0 / (1.0 + std::exp(-static_cast<double>(result.opacity[i])));
    };
    const double haze = kHaze * (1.0 - kTrainT);
    const double solid = kSolid * (1.0 - kTrainT);
    for (size_t i = 0; i < n; ++i) {
        const double h = 1.0 - opacities[i];
        EXPECT_NEAR(loss(plain, i), haze, 2e-6) << opacities[i];
        EXPECT_NEAR(loss(tapered, i), solid + (haze - solid) * h * h, 2e-6) << opacities[i];
        EXPECT_NEAR(loss(none_on_solid, i), haze * h * h, 2e-6) << opacities[i];
    }
}

TEST(MrnfAutomaticScheduleTest, CoarseCurriculumStageAndDownsampleExactness) {
    const SchedulePolicy fast(automatic_params(kViewsFor16k));
    // 1.3K image (<1600): d=2 up to 0.15T, then d=1.
    const auto s_13k_early = fast.coarse_stage(100, 1297, 840);
    EXPECT_EQ(s_13k_early.factor, 2);
    EXPECT_FLOAT_EQ(s_13k_early.cap_fraction, 0.35f);
    EXPECT_EQ(s_13k_early.width, 648);
    EXPECT_EQ(s_13k_early.height, 420);

    const auto s_13k_full = fast.coarse_stage(2400, 1297, 840);
    EXPECT_EQ(s_13k_full.factor, 1);
    EXPECT_FLOAT_EQ(s_13k_full.cap_fraction, 1.0f);
    EXPECT_EQ(s_13k_full.width, 1297);
    EXPECT_EQ(s_13k_full.height, 840);

    // 2K image (>=1600): d=4 on [0, 0.06T), d=2 on [0.06T, 0.15T), d=1 after.
    const auto s_2k_q = fast.coarse_stage(500, 2594, 1681);
    EXPECT_EQ(s_2k_q.factor, 4);
    EXPECT_FLOAT_EQ(s_2k_q.cap_fraction, 0.15f);
    EXPECT_EQ(s_2k_q.width, 648);
    EXPECT_EQ(s_2k_q.height, 420);

    const auto s_2k_h = fast.coarse_stage(1200, 2594, 1681);
    EXPECT_EQ(s_2k_h.factor, 2);
    EXPECT_FLOAT_EQ(s_2k_h.cap_fraction, 0.35f);

    const auto s_off = SchedulePolicy{}.coarse_stage(100, 2594, 1681);
    EXPECT_EQ(s_off.factor, 1);
    EXPECT_FLOAT_EQ(s_off.cap_fraction, 1.0f);

    // Exact 2x and 4x Float32 RGB + odd area-average (17x13 -> 8x6) match CPU double reference.
    for (const auto [sh, sw, dh, dw] : std::array<std::array<int, 4>, 3>{{
             {16, 24, 8, 12},
             {16, 24, 4, 6},
             {13, 17, 6, 8},
         }}) {
        std::vector<float> host(static_cast<size_t>(3) * sh * sw);
        for (size_t i = 0; i < host.size(); ++i)
            host[i] = static_cast<float>((i * 37u + 11u) % 251u) / 250.0f;
        const auto ref = cpu_area_downsample_chw(host, 3, sh, sw, dh, dw);
        const auto gpu_in = Tensor::from_vector(
            host, TensorShape({size_t{3}, static_cast<size_t>(sh), static_cast<size_t>(sw)}), Device::CUDA);
        const auto gpu_out = kernels::coarse_downsample_image(gpu_in, dh, dw).cpu();
        ASSERT_EQ(gpu_out.shape()[0], 3u);
        ASSERT_EQ(gpu_out.shape()[1], static_cast<size_t>(dh));
        ASSERT_EQ(gpu_out.shape()[2], static_cast<size_t>(dw));
        const float* out_ptr = gpu_out.ptr<float>();
        for (size_t i = 0; i < ref.size(); ++i) {
            EXPECT_NEAR(out_ptr[i], ref[i], 1e-5f) << "idx=" << i;
        }
    }

    // UInt8 RGB 2x exact rounding check.
    {
        std::vector<uint8_t> u8_in(3 * 4 * 4);
        for (size_t i = 0; i < u8_in.size(); ++i)
            u8_in[i] = static_cast<uint8_t>((i * 29u) % 256u);
        auto cpu_in = Tensor::empty(TensorShape({3, 4, 4}), Device::CPU, DataType::UInt8);
        std::memcpy(cpu_in.ptr<uint8_t>(), u8_in.data(), u8_in.size());
        const auto gpu_in = cpu_in.cuda();
        const auto gpu_out = kernels::coarse_downsample_image(gpu_in, 2, 2).cpu();
        ASSERT_EQ(gpu_out.dtype(), DataType::UInt8);
        const uint8_t* ptr = gpu_out.ptr<uint8_t>();
        for (int c = 0; c < 3; ++c) {
            for (int oy = 0; oy < 2; ++oy) {
                for (int ox = 0; ox < 2; ++ox) {
                    const float avg = 0.25f * (u8_in[(c * 4 + oy * 2) * 4 + ox * 2] +
                                               u8_in[(c * 4 + oy * 2) * 4 + ox * 2 + 1] +
                                               u8_in[(c * 4 + oy * 2 + 1) * 4 + ox * 2] +
                                               u8_in[(c * 4 + oy * 2 + 1) * 4 + ox * 2 + 1]);
                    EXPECT_EQ(ptr[(c * 2 + oy) * 2 + ox], static_cast<uint8_t>(std::lrint(avg)));
                }
            }
        }
    }

    // Depth downsampling ignores 0/invalid holes and averages valid positive depths.
    {
        std::vector<float> depth = {
            0.0f,
            2.0f,
            4.0f,
            4.0f,
            0.0f,
            6.0f,
            0.0f,
            0.0f,
            0.0f,
            0.0f,
            1.0f,
            3.0f,
            0.0f,
            0.0f,
            5.0f,
            7.0f,
        };
        const auto gpu_in = Tensor::from_vector(depth, TensorShape({4, 4}), Device::CUDA);
        const auto gpu_out = kernels::coarse_downsample_depth(gpu_in, 2, 2).cpu();
        const float* ptr = gpu_out.ptr<float>();
        EXPECT_NEAR(ptr[0], 4.0f, 1e-5f); // mean(2, 6)
        EXPECT_NEAR(ptr[1], 4.0f, 1e-5f); // mean(4, 4)
        EXPECT_NEAR(ptr[2], 0.0f, 1e-5f); // all holes -> 0
        EXPECT_NEAR(ptr[3], 4.0f, 1e-5f); // mean(1, 3, 5, 7)
    }

    // Normal downsampling renormalizes vectors to unit length.
    {
        std::vector<float> normals(3 * 4 * 4, 0.0f);
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) {
                normals[0 * 16 + y * 4 + x] = (x % 2 == 0) ? 1.0f : 0.0f;
                normals[1 * 16 + y * 4 + x] = (x % 2 == 0) ? 0.0f : 1.0f;
                normals[2 * 16 + y * 4 + x] = 0.0f;
            }
        }
        const auto gpu_in = Tensor::from_vector(normals, TensorShape({3, 4, 4}), Device::CUDA);
        const auto gpu_out = kernels::coarse_downsample_normals(gpu_in, 2, 2).cpu();
        const float* ptr = gpu_out.ptr<float>();
        const float inv_sqrt2 = 1.0f / std::sqrt(2.0f);
        for (int i = 0; i < 4; ++i) {
            EXPECT_NEAR(ptr[0 * 4 + i], inv_sqrt2, 1e-5f);
            EXPECT_NEAR(ptr[1 * 4 + i], inv_sqrt2, 1e-5f);
            EXPECT_NEAR(ptr[2 * 4 + i], 0.0f, 1e-5f);
        }
    }

    // Mask downsampling must be conservative (min-pool): any masked-out pixel in a
    // coarse footprint excludes that coarse pixel, and SegmentAndIgnore boundaries
    // between ignore (0) and keep (255) must stay ignore (0) instead of averaging to 128.
    {
        // 4x4 -> 2x2 exact 2x UInt8 binary {0,1}:
        // TL has 1 zero + 3 ones -> 0; TR all ones -> 1; BL all zeros -> 0; BR 1 zero -> 0.
        std::vector<uint8_t> bin_u8 = {
            0, 1, 1, 1,
            1, 1, 1, 1,
            0, 0, 1, 1,
            0, 0, 1, 0};
        const auto in_bin =
            Tensor::from_blob(bin_u8.data(), TensorShape({4, 4}), Device::CPU, DataType::UInt8).cuda();
        const auto out_bin = kernels::coarse_downsample_mask(in_bin, 2, 2).cpu();
        const uint8_t* p = out_bin.ptr<uint8_t>();
        EXPECT_EQ(p[0], 0u);
        EXPECT_EQ(p[1], 1u);
        EXPECT_EQ(p[2], 0u);
        EXPECT_EQ(p[3], 0u);

        // SegmentAndIgnore UInt8 {0, 128, 255}:
        // TL mixes 0 & 255 -> 0 (NOT 128!); TR mixes 128 & 255 -> 128; BL all 255 -> 255; BR mixes 0 & 128 -> 0.
        std::vector<uint8_t> seg_u8 = {
            0, 255, 128, 255,
            255, 255, 255, 255,
            255, 255, 0, 128,
            255, 255, 128, 128};
        const auto in_seg =
            Tensor::from_blob(seg_u8.data(), TensorShape({4, 4}), Device::CPU, DataType::UInt8).cuda();
        const auto out_seg = kernels::coarse_downsample_mask(in_seg, 2, 2).cpu();
        const uint8_t* sp = out_seg.ptr<uint8_t>();
        EXPECT_EQ(sp[0], 0u);
        EXPECT_EQ(sp[1], 128u);
        EXPECT_EQ(sp[2], 255u);
        EXPECT_EQ(sp[3], 0u);

        // 4x4 -> 1x1 exact 4x Float32 with a single 0.0f among 15 ones -> 0.0f.
        std::vector<float> f32(16, 1.0f);
        f32[7] = 0.0f;
        const auto in_f32 = Tensor::from_vector(f32, TensorShape({4, 4}), Device::CUDA);
        const auto out_f32 = kernels::coarse_downsample_mask(in_f32, 1, 1).cpu();
        EXPECT_FLOAT_EQ(out_f32.ptr<float>()[0], 0.0f);

        // Non-integer area ratio (5x5 -> 2x2) Bool mask: a single false pixel excludes its overlapping cells.
        std::vector<bool> b5(25, true);
        b5[0] = false;
        const auto in_b = Tensor::from_vector(b5, TensorShape({5, 5}), Device::CUDA);
        const auto out_b = kernels::coarse_downsample_mask(in_b, 2, 2).cpu();
        ASSERT_EQ(out_b.dtype(), DataType::Bool);
        const uint8_t* bp = out_b.ptr<uint8_t>();
        EXPECT_EQ(bp[0], 0u);
        EXPECT_EQ(bp[1], 1u);
        EXPECT_EQ(bp[2], 1u);
        EXPECT_EQ(bp[3], 1u);
    }
}

TEST(MrnfAutomaticScheduleTest, DetailCapacityPlanPacesThreeSegmentsAndIsolatesLidar) {
    using namespace lfs::core::param;

    // 34k / 1,022-view Osmo Fast capture: 98% at 55%, 99% at 80%, 100% at 84%.
    const auto plan34 = make_detail_capacity_plan(
        /*start=*/5100, /*entry=*/1'750'000, /*cap=*/5'000'000,
        /*views=*/1022, /*iterations=*/34'000, /*refine_every=*/163,
        /*start_refine=*/163, /*grow_until_iter=*/29'240, /*stop_refine=*/30'600);
    EXPECT_EQ(plan34.main_cap, 4'900'000);
    EXPECT_EQ(plan34.sharp_cap, 4'950'000);
    EXPECT_EQ(detail_capacity(plan34, 5100), 1'750'000);
    EXPECT_LT(detail_capacity(plan34, 8313), 2'600'000); // Still well below 5M where legacy saturated.
    EXPECT_EQ(detail_capacity(plan34, plan34.main_end), 4'900'000);
    EXPECT_EQ(detail_capacity(plan34, plan34.sharp_start), 4'950'000);
    EXPECT_EQ(detail_capacity(plan34, plan34.release_end), 5'000'000);
    EXPECT_EQ(detail_capacity(plan34, 34'000), 5'000'000);

    // Monotonicity across every step.
    int64_t prev = 0;
    for (int64_t i = 5100; i <= 34'000; i += 50) {
        const int64_t cur = detail_capacity(plan34, i);
        EXPECT_GE(cur, prev);
        EXPECT_LE(cur, 5'000'000);
        prev = cur;
    }

    // Entry already above 98% never shrinks capacity.
    const auto high_entry = make_detail_capacity_plan(
        5100, 4'960'000, 5'000'000, 1022, 34'000, 163, 163, 29'240, 30'600);
    EXPECT_GE(detail_capacity(high_entry, 5100), 4'960'000);
    EXPECT_EQ(detail_capacity(high_entry, high_entry.release_end), 5'000'000);

    // Compressed growth window collapses safely without division by zero.
    const auto compressed = make_detail_capacity_plan(
        5100, 1'000'000, 5'000'000, 1022, 34'000, 163, 163, 8'000, 8'000);
    EXPECT_EQ(detail_capacity(compressed, 5100), 1'000'000);
    EXPECT_EQ(detail_capacity(compressed, compressed.last), 5'000'000);

    // Policy activation gate: large Fast SfM enables detail_growth; small/LiDAR/GUT keep it off.
    OptimizationParameters p;
    p.strategy = "mrnf";
    p.fast_schedule = true;
    p.max_cap = 5'000'000;
    p.iterations = 34'000;
    p.refine_every = 163;
    p.training_profile = kTrainingProfileSfm;
    EXPECT_TRUE(SchedulePolicy(p, 1022).detail_growth);

    OptimizationParameters p_small_cap = p;
    p_small_cap.max_cap = 3010;
    p_small_cap.iterations = 10'000;
    EXPECT_FALSE(SchedulePolicy(p_small_cap, 1000).detail_growth);

    OptimizationParameters p_lidar = p;
    p_lidar.use_lidar_priors = true;
    EXPECT_FALSE(SchedulePolicy(p_lidar, 1022).detail_growth);

    OptimizationParameters p_lidar_profile = p;
    p_lidar_profile.training_profile = kTrainingProfileLidar;
    EXPECT_FALSE(SchedulePolicy(p_lidar_profile, 1022).detail_growth);

    OptimizationParameters p_gut = p;
    p_gut.gut = true;
    EXPECT_FALSE(SchedulePolicy(p_gut, 1022).detail_growth);
}

TEST(MrnfAutomaticScheduleTest, DetailGrowthTrailingStatePersistsAndLegacyDefaultsFalse) {
    auto splat_src = make_minimal_splat(16, 0);
    MRNF src(splat_src);
    auto params = small_model_params();
    params.max_cap = 200'000;
    params.apply_automatic_schedule(1022);
    src.initialize(params);
    const auto cam = make_dummy_camera(0);
    std::vector<std::shared_ptr<Camera>> views(1022, cam);
    const auto ds = std::make_shared<CameraDataset>(std::move(views), lfs::training::DatasetConfig{});
    src.set_training_dataset(ds);
    ASSERT_TRUE(src.schedule().paced_growth);
    ASSERT_TRUE(src.schedule().detail_growth);

    std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
    src.serialize_trailing_state(ss);
    const std::string with_detail_bytes = ss.str();

    // Round-trip + adopt + runtime parameter sync preserves detail_growth == true.
    {
        auto splat_loaded = make_minimal_splat(16, 0);
        MRNF loaded(splat_loaded);
        loaded.initialize(params);
        loaded.set_training_dataset(ds);
        std::istringstream in(with_detail_bytes, std::ios::binary);
        loaded.deserialize_trailing_state(in);
        EXPECT_TRUE(loaded.schedule().detail_growth);

        auto splat_live = make_minimal_splat(16, 0);
        MRNF live(splat_live);
        live.initialize(params);
        live.set_training_dataset(ds);
        live.adopt_checkpoint_state(loaded);
        live.set_optimization_params(params); // Mirrors Trainer::load_checkpoint -> sync_strategy_optimization_params.
        EXPECT_TRUE(live.schedule().detail_growth);

        // Restored MRDP=1 must still stay disabled under hard eligibility overrides (LiDAR, GUT, non-fast),
        // verified from independently deserialized candidates so each case receives the original MRDP=1 override.
        const auto check_hard_override = [&](const OptimizationParameters& overridden) {
            auto splat_cand = make_minimal_splat(16, 0);
            MRNF cand(splat_cand);
            cand.initialize(params);
            cand.set_training_dataset(ds);
            std::istringstream cand_in(with_detail_bytes, std::ios::binary);
            cand.deserialize_trailing_state(cand_in);
            ASSERT_TRUE(cand.schedule().detail_growth);

            auto splat_target = make_minimal_splat(16, 0);
            MRNF target(splat_target);
            target.initialize(params);
            target.set_training_dataset(ds);
            target.adopt_checkpoint_state(cand);
            target.set_optimization_params(overridden);
            EXPECT_FALSE(target.schedule().detail_growth);
        };

        auto lidar_params = params;
        lidar_params.use_lidar_priors = true;
        check_hard_override(lidar_params);

        auto gut_params = params;
        gut_params.gut = true;
        check_hard_override(gut_params);

        auto classic_params = params;
        classic_params.fast_schedule = false;
        classic_params.training_schedule = "classic";
        check_hard_override(classic_params);
    }

    // Truncating the trailing 5-byte MRDP tag simulates a pre-detail paced checkpoint:
    // deserialize + adopt + set_optimization_params must keep detail_growth == false.
    ASSERT_GT(with_detail_bytes.size(), 5u);
    const std::string legacy_bytes = with_detail_bytes.substr(0, with_detail_bytes.size() - 5u);
    {
        auto splat_loaded = make_minimal_splat(16, 0);
        MRNF loaded(splat_loaded);
        loaded.initialize(params);
        loaded.set_training_dataset(ds);
        ASSERT_TRUE(loaded.schedule().detail_growth);
        std::istringstream in(legacy_bytes, std::ios::binary);
        loaded.deserialize_trailing_state(in);
        EXPECT_FALSE(loaded.schedule().detail_growth);

        auto splat_live = make_minimal_splat(16, 0);
        MRNF live(splat_live);
        live.initialize(params);
        live.set_training_dataset(ds);
        live.adopt_checkpoint_state(loaded);
        live.set_optimization_params(params);
        EXPECT_FALSE(live.schedule().detail_growth);

        // An intentional schedule change clears the restored legacy override.
        auto linear_params = params;
        linear_params.fast_schedule = false;
        linear_params.training_schedule = "linear";
        live.set_optimization_params(linear_params);
        EXPECT_FALSE(live.schedule().detail_growth);
        live.set_optimization_params(params);
        EXPECT_TRUE(live.schedule().detail_growth);
    }
}

TEST(MrnfAutomaticScheduleTest, PacedGrowthIsInvariantToRefineEvery) {
    OptimizationParameters p;
    p.strategy = "mrnf";
    p.fast_schedule = true;
    p.max_cap = 5'000'000;
    p.iterations = 57'900;
    for (const size_t views : {size_t{50}, size_t{300}, size_t{800}, size_t{801}, size_t{979},
                               size_t{980}, size_t{1000}, size_t{1500}, size_t{6027}}) {
        const bool expected = views >= 980u;
        const std::array<size_t, 11> cadences{
            1u, 163u, 196u, 326u, 489u, 1000u, 1205u, 1206u, 1304u, views, 2u * views};
        for (const size_t every : cadences) {
            p.refine_every = every;
            const SchedulePolicy policy(p, views);
            EXPECT_EQ(policy.paced_growth, expected)
                << "views=" << views << " refine_every=" << every;
        }
    }
    p.refine_every = 1304;
    p.max_cap = 0;
    EXPECT_FALSE(SchedulePolicy(p, 6027).paced_growth);
    p.max_cap = 5'000'000;
    p.use_lidar_priors = true;
    EXPECT_FALSE(SchedulePolicy(p, 6027).paced_growth);
    p.use_lidar_priors = false;
    p.fast_schedule = false;
    EXPECT_FALSE(SchedulePolicy(p, 6027).paced_growth);
}
