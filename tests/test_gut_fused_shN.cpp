/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// The SH-rest step taken from the 3DGUT backward's color gradients against the gradient-buffer path it replaces,
// and the final iteration, which takes no step and needs no SH-rest gradient at all.

#include "core/camera.hpp"
#include "core/environment.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "gsplat_raster_test_helpers.hpp"
#include "lfs/training/sh_value_codec.hpp"
#include "lfs/training/sh_value_storage.hpp"
#include "optimizer/adam_optimizer.hpp"

#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <filesystem>
#include <functional>
#include <gtest/gtest.h>
#include <optional>
#include <random>
#include <string>
#include <vector>

using namespace lfs::core;
using namespace lfs::training;

namespace {

    constexpr int kSize = 128;
    constexpr size_t kCount = 3000; // not a multiple of the 256-splat optimizer block

    struct QuantGuard {
        explicit QuantGuard(const bool on) { sh_value::set_sh_value_quant_enabled_for_testing(on); }
        ~QuantGuard() { sh_value::set_sh_value_quant_enabled_for_testing(std::nullopt); }
    };

    // Splits every frame into tile batches, which the backward then replays one by one.
    struct BatchedFrames {
        BatchedFrames() { EXPECT_TRUE(environment::set_value(kName, "1")); }
        ~BatchedFrames() { EXPECT_TRUE(environment::set_value(kName, prior.value_or(""))); }
        static constexpr const char* kName = "LFS_GSPLAT_PAIR_BUDGET";
        std::optional<std::string> prior = environment::value(kName);
    };

    Camera make_camera() {
        const std::vector<float> R = {0.96f, 0.0f, 0.28f, 0.0f, 1.0f, 0.0f, -0.28f, 0.0f, 0.96f};
        const std::vector<float> T = {0.2f, -0.1f, 4.0f};
        return Camera(Tensor::from_vector(R, {3, 3}, Device::GPU), Tensor::from_vector(T, {3}, Device::GPU),
                      150.f, 150.f, kSize * 0.5f, kSize * 0.5f, Tensor(), Tensor(),
                      lfs::core::CameraModelType::PINHOLE, "fused_shN", "", std::filesystem::path{}, kSize, kSize, 0);
    }

    SplatData make_model(const int active_degree, const bool quantized) {
        std::mt19937 rng(7);
        std::normal_distribution<float> normal;
        std::vector<float> means, sh0, shN, scaling, rotation, opacity;
        for (size_t i = 0; i < kCount; ++i) {
            for (int c = 0; c < 3; ++c) {
                // The spread leaves many splats outside the view, so some optimizer blocks are mixed.
                means.push_back(1.3f * normal(rng));
                sh0.push_back(0.5f * normal(rng));
                scaling.push_back(-3.0f + 0.4f * normal(rng));
            }
            for (int c = 0; c < 45; ++c)
                shN.push_back(0.1f * normal(rng));
            for (int c = 0; c < 4; ++c)
                rotation.push_back(normal(rng) + (c == 0 ? 2.0f : 0.0f));
            opacity.push_back(normal(rng));
        }
        SplatData model(3, Tensor::from_vector(means, {kCount, 3}, Device::GPU),
                        Tensor::from_vector(sh0, {kCount, 1, 3}, Device::GPU),
                        Tensor::from_vector(shN, {kCount, 15, 3}, Device::GPU),
                        Tensor::from_vector(scaling, {kCount, 3}, Device::GPU),
                        Tensor::from_vector(rotation, {kCount, 4}, Device::GPU),
                        Tensor::from_vector(opacity, {kCount, 1}, Device::GPU), 1.0f);
        model.set_active_sh_degree(active_degree);
        if (quantized)
            EXPECT_TRUE(sh_value::apply_shN_value_quant(model));
        return model;
    }

    AdamConfig make_config() {
        AdamConfig config;
        config.lr = 1e-3f;
        config.initial_capacity = kCount;
        return config;
    }

    struct BackwardOptions {
        GsplatRenderMode mode = GsplatRenderMode::RGB;
        bool discard_shN_grad = false;
        bool take_step = true;               // false: the iteration fails between the backward and the optimizer
        std::function<void()> before_step{}; // runs between the backward and the step it left
    };
    struct BackwardRun {
        bool left_step = false; // the backward returned an SH-rest step instead of writing a gradient
        size_t batches = 0;
    };

    // Every test starts with an empty renderer: committed sort buffers would raise the pair budget of BatchedFrames.
    class FusedShNTest : public lfs::test::GsplatBackendTest {
    protected:
        BackwardRun render_and_backward(SplatData& model, AdamOptimizer& optimizer, int iteration, bool arm,
                                        const BackwardOptions& options = {});
    };

    BackwardRun FusedShNTest::render_and_backward(SplatData& model, AdamOptimizer& optimizer, const int iteration,
                                                  const bool arm, const BackwardOptions& options) {
        BackwardRun run;
        // Outlives the step below, which reads the camera's pose.
        auto camera = make_camera();
        auto background = Tensor::zeros({3}, Device::GPU);
        auto result = gsplat_rasterize_forward(camera, model, background, 0, 0, 0, 0, 1.0f, false, options.mode, true);
        if (!result.has_value()) {
            ADD_FAILURE() << result.error();
            return run;
        }
        run.batches = result->second.batches.size();
        std::mt19937 rng(static_cast<unsigned>(iteration));
        std::normal_distribution<float> normal;
        std::vector<float> grad(3 * kSize * kSize);
        for (float& g : grad)
            g = 1e-3f * normal(rng);
        const auto grad_image = Tensor::from_vector(grad, {3, size_t{kSize}, size_t{kSize}}, Device::GPU);
        const auto grad_depth = options.mode == GsplatRenderMode::RGB
                                    ? Tensor{}
                                    : Tensor::full({size_t{kSize}, size_t{kSize}}, 1e-3f, Device::GPU);
        if (arm)
            optimizer.arm_fused_shN_step(iteration);
        const auto pending = gsplat_rasterize_backward(
            result->second, grad_image, Tensor::zeros_like(result->first.alpha), model, optimizer, {}, {}, {},
            grad_depth, {}, 0.f, false, options.discard_shN_grad);
        run.left_step = pending.has_value();
        if (options.before_step)
            options.before_step();
        if (pending && options.take_step)
            optimizer.step_shN_from_color_grad(*pending);
        return run;
    }

    void finish_step(AdamOptimizer& optimizer, const int iteration) {
        optimizer.step(iteration);
        optimizer.zero_grad(iteration);
    }

    struct Difference {
        double rms = 0.0;
        double max = 0.0;
    };
    Difference difference(const Tensor& a, const Tensor& b) {
        const auto x = a.cpu().to_vector();
        const auto y = b.cpu().to_vector();
        EXPECT_EQ(x.size(), y.size());
        Difference d;
        for (size_t i = 0; i < x.size(); ++i) {
            const double e = std::abs(static_cast<double>(x[i]) - y[i]);
            d.rms += e * e;
            d.max = std::max(d.max, e);
        }
        d.rms = std::sqrt(d.rms / static_cast<double>(std::max<size_t>(x.size(), 1)));
        return d;
    }

    bool has_shN_grad_buffer(const AdamOptimizer& optimizer) {
        const auto* state = optimizer.get_state(lfs::training::ParamType::ShN);
        return state && state->grad.is_valid() && state->grad.numel() > 0;
    }

    double rms(const Tensor& a) { return difference(a, Tensor::zeros_like(a)).rms; }

    struct Case {
        int degree;
        bool quantized;
    };
    class GutFusedShN : public FusedShNTest, public testing::WithParamInterface<Case> {};
    using GutFusedShNRules = FusedShNTest;

} // namespace

// Covers the dense steps, the switch to lazy steps after 64 of them and the periodic bounds tightening.
TEST_P(GutFusedShN, FollowsTheGradientBufferPath) {
    const auto [degree, quantized] = GetParam();
    const QuantGuard guard(quantized);
    auto fused = make_model(degree, quantized);
    auto reference = fused.clone();
    const auto start = fused.shN_canonical_cpu();
    AdamOptimizer fused_optimizer(fused, make_config());
    AdamOptimizer reference_optimizer(reference, make_config());
    fused_optimizer.allocate_gradients(kCount);
    reference_optimizer.allocate_gradients(kCount);

    for (int iteration = 1001; iteration <= 1200; ++iteration) {
        ASSERT_TRUE(render_and_backward(fused, fused_optimizer, iteration, true).left_step) << iteration;
        ASSERT_FALSE(render_and_backward(reference, reference_optimizer, iteration, false).left_step) << iteration;
        ASSERT_FALSE(has_shN_grad_buffer(fused_optimizer)) << iteration;
        ASSERT_TRUE(has_shN_grad_buffer(reference_optimizer)) << iteration;
        finish_step(fused_optimizer, iteration);
        finish_step(reference_optimizer, iteration);
        if (iteration == 1001 || iteration == 1100 || iteration == 1200) {
            fused_optimizer.flush_lazy_adam();
            reference_optimizer.flush_lazy_adam();
            const auto motion = difference(reference.shN_canonical_cpu(), start);
            const auto error = difference(fused.shN_canonical_cpu(), reference.shN_canonical_cpu());
            printf("deg %d q16 %d iter %d: moved rms %.3e max %.3e | fused-reference rms %.3e max %.3e | sh0 diff max %.2e\n",
                   degree, quantized, iteration, motion.rms, motion.max, error.rms, error.max,
                   difference(fused.sh0(), reference.sh0()).max);
            EXPECT_GT(motion.rms, 0.0);
            EXPECT_LT(error.rms, 0.02 * motion.rms);
        }
    }
    EXPECT_EQ(fused_optimizer.get_step_count(lfs::training::ParamType::ShN), reference_optimizer.get_step_count(lfs::training::ParamType::ShN));
}

INSTANTIATE_TEST_SUITE_P(Codecs, GutFusedShN,
                         testing::Values(Case{3, true}, Case{3, false}, Case{2, true}, Case{2, false},
                                         Case{1, true}, Case{1, false}));

TEST_F(GutFusedShNRules, WarmupTakesNoStepAndNoBuffer) {
    const QuantGuard guard(true);
    auto model = make_model(3, true);
    AdamOptimizer optimizer(model, make_config());
    optimizer.allocate_gradients(kCount);
    const auto before = model.shN_canonical_cpu();
    EXPECT_TRUE(render_and_backward(model, optimizer, 1000, true).left_step);
    finish_step(optimizer, 1000);
    EXPECT_FALSE(has_shN_grad_buffer(optimizer));
    EXPECT_EQ(optimizer.get_step_count(lfs::training::ParamType::ShN), 0);
    EXPECT_EQ(difference(model.shN_canonical_cpu(), before).max, 0.0);
}

// An accumulation in progress, an unarmed step and a depth render all keep the gradient path, bit for bit.
TEST_F(GutFusedShNRules, FallsBackBitExactly) {
    const QuantGuard guard(true);
    auto armed = make_model(3, true);
    auto plain = armed.clone();
    AdamOptimizer armed_optimizer(armed, make_config());
    AdamOptimizer plain_optimizer(plain, make_config());
    armed_optimizer.allocate_gradients(kCount);
    plain_optimizer.allocate_gradients(kCount);
    // Two views into one step, armed only for the second.
    for (const bool arm : {false, true})
        EXPECT_FALSE(render_and_backward(armed, armed_optimizer, 1001, arm).left_step);
    for (int view = 0; view < 2; ++view)
        render_and_backward(plain, plain_optimizer, 1001, false);
    EXPECT_TRUE(has_shN_grad_buffer(armed_optimizer));
    finish_step(armed_optimizer, 1001);
    finish_step(plain_optimizer, 1001);
    EXPECT_EQ(difference(armed.shN_canonical_cpu(), plain.shN_canonical_cpu()).max, 0.0);

    EXPECT_FALSE(render_and_backward(armed, armed_optimizer, 1002, true, {.mode = GsplatRenderMode::D}).left_step);
    render_and_backward(plain, plain_optimizer, 1002, false, {.mode = GsplatRenderMode::D});
    finish_step(armed_optimizer, 1002);
    finish_step(plain_optimizer, 1002);
    EXPECT_EQ(difference(armed.shN_canonical_cpu(), plain.shN_canonical_cpu()).max, 0.0);
    EXPECT_EQ(armed_optimizer.get_step_count(lfs::training::ParamType::ShN), plain_optimizer.get_step_count(lfs::training::ParamType::ShN));

    // A fused step afterwards drops the fallback's buffer; the next unarmed one brings it back, zeroed.
    EXPECT_TRUE(render_and_backward(armed, armed_optimizer, 1003, true).left_step);
    EXPECT_FALSE(has_shN_grad_buffer(armed_optimizer));
    finish_step(armed_optimizer, 1003);
    EXPECT_FALSE(render_and_backward(armed, armed_optimizer, 1004, false).left_step);
    EXPECT_TRUE(has_shN_grad_buffer(armed_optimizer));
    finish_step(armed_optimizer, 1004);
    EXPECT_EQ(armed_optimizer.get_step_count(lfs::training::ParamType::ShN), 4);
}

// Arming without a backward must not leak into a later iteration.
TEST_F(GutFusedShNRules, ArmingEndsWithTheStep) {
    const QuantGuard guard(true);
    auto model = make_model(3, true);
    AdamOptimizer optimizer(model, make_config());
    optimizer.allocate_gradients(kCount);
    optimizer.arm_fused_shN_step(1001);
    finish_step(optimizer, 1001);
    EXPECT_FALSE(render_and_backward(model, optimizer, 1002, false).left_step);
    EXPECT_TRUE(has_shN_grad_buffer(optimizer));
}

// The backward runs outside the model's write lock, so only taking the step may write SH-rest or its moments.
TEST_F(GutFusedShNRules, BackwardLeavesTheModelToTheStep) {
    const QuantGuard guard(true);
    auto model = make_model(3, true);
    AdamOptimizer optimizer(model, make_config());
    optimizer.allocate_gradients(kCount);
    const auto before = model.shN_canonical_cpu();
    bool checked = false;
    const auto unchanged = [&] {
        EXPECT_EQ(difference(model.shN_canonical_cpu(), before).max, 0.0);
        EXPECT_EQ(optimizer.get_step_count(lfs::training::ParamType::ShN), 0);
        EXPECT_FALSE(has_shN_grad_buffer(optimizer));
        checked = true;
    };
    EXPECT_TRUE(render_and_backward(model, optimizer, 1001, true, {.before_step = unchanged}).left_step);
    EXPECT_TRUE(checked);
    finish_step(optimizer, 1001);
    optimizer.flush_lazy_adam();
    EXPECT_GT(difference(model.shN_canonical_cpu(), before).max, 0.0);
    EXPECT_EQ(optimizer.get_step_count(lfs::training::ParamType::ShN), 1);
}

// An iteration that fails before the optimizer and runs again steps SH-rest once, as if it had never failed.
TEST_F(GutFusedShNRules, RetriedIterationStepsOnce) {
    const QuantGuard guard(true);
    auto retried = make_model(3, true);
    auto plain = retried.clone();
    AdamOptimizer retried_optimizer(retried, make_config());
    AdamOptimizer plain_optimizer(plain, make_config());
    retried_optimizer.allocate_gradients(kCount);
    plain_optimizer.allocate_gradients(kCount);

    EXPECT_TRUE(render_and_backward(retried, retried_optimizer, 1001, true, {.take_step = false}).left_step);
    retried_optimizer.zero_grad(1001);
    EXPECT_TRUE(render_and_backward(retried, retried_optimizer, 1001, true).left_step);
    EXPECT_TRUE(render_and_backward(plain, plain_optimizer, 1001, true).left_step);
    finish_step(retried_optimizer, 1001);
    finish_step(plain_optimizer, 1001);
    retried_optimizer.flush_lazy_adam();
    plain_optimizer.flush_lazy_adam();
    EXPECT_EQ(difference(retried.shN_canonical_cpu(), plain.shN_canonical_cpu()).max, 0.0);
    EXPECT_EQ(retried_optimizer.get_step_count(lfs::training::ParamType::ShN), 1);
    EXPECT_EQ(plain_optimizer.get_step_count(lfs::training::ParamType::ShN), 1);
}

// The color gradients of a frame replayed in tile batches are complete when the backward returns.
TEST_F(GutFusedShNRules, BatchedFramesFollowTheGradientBufferPath) {
    const QuantGuard guard(true);
    const BatchedFrames batched;
    auto fused = make_model(3, true);
    auto reference = fused.clone();
    const auto start = fused.shN_canonical_cpu();
    AdamOptimizer fused_optimizer(fused, make_config());
    AdamOptimizer reference_optimizer(reference, make_config());
    fused_optimizer.allocate_gradients(kCount);
    reference_optimizer.allocate_gradients(kCount);
    for (int iteration = 1001; iteration <= 1005; ++iteration) {
        const auto fused_run = render_and_backward(fused, fused_optimizer, iteration, true);
        const auto reference_run = render_and_backward(reference, reference_optimizer, iteration, false);
        ASSERT_GT(fused_run.batches, 1u) << iteration;
        ASSERT_GT(reference_run.batches, 1u) << iteration;
        ASSERT_TRUE(fused_run.left_step) << iteration;
        ASSERT_FALSE(reference_run.left_step) << iteration;
        ASSERT_FALSE(has_shN_grad_buffer(fused_optimizer)) << iteration;
        finish_step(fused_optimizer, iteration);
        finish_step(reference_optimizer, iteration);
    }
    fused_optimizer.flush_lazy_adam();
    reference_optimizer.flush_lazy_adam();
    const auto motion = difference(reference.shN_canonical_cpu(), start);
    EXPECT_GT(motion.rms, 0.0);
    EXPECT_LT(difference(fused.shN_canonical_cpu(), reference.shN_canonical_cpu()).rms, 0.02 * motion.rms);
    EXPECT_EQ(fused_optimizer.get_step_count(lfs::training::ParamType::ShN),
              reference_optimizer.get_step_count(lfs::training::ParamType::ShN));
}

// The final iteration takes no optimizer step: no SH-rest gradient, armed or not, and every other gradient as usual.
TEST_F(GutFusedShNRules, FinalIterationDropsTheGradient) {
    const QuantGuard guard(true);
    for (const bool arm : {false, true}) {
        SCOPED_TRACE(arm ? "armed" : "unarmed");
        auto final_model = make_model(3, true);
        auto usual_model = final_model.clone();
        const auto before = final_model.shN_canonical_cpu();
        AdamOptimizer final_optimizer(final_model, make_config());
        AdamOptimizer usual_optimizer(usual_model, make_config());
        final_optimizer.allocate_gradients(kCount);
        usual_optimizer.allocate_gradients(kCount);
        EXPECT_FALSE(render_and_backward(final_model, final_optimizer, 1001, arm, {.discard_shN_grad = true}).left_step);
        EXPECT_FALSE(render_and_backward(usual_model, usual_optimizer, 1001, false).left_step);
        EXPECT_FALSE(has_shN_grad_buffer(final_optimizer));
        EXPECT_TRUE(has_shN_grad_buffer(usual_optimizer));
        EXPECT_EQ(difference(final_model.shN_canonical_cpu(), before).max, 0.0);
        EXPECT_EQ(final_optimizer.get_step_count(lfs::training::ParamType::ShN), 0);
        for (const auto type : AdamOptimizer::all_param_types()) {
            if (type == lfs::training::ParamType::ShN)
                continue;
            const auto& usual = usual_optimizer.get_grad(type);
            const double size = rms(usual);
            EXPECT_GT(size, 0.0) << static_cast<int>(type);
            EXPECT_LE(difference(final_optimizer.get_grad(type), usual).rms, 1e-4 * size) << static_cast<int>(type);
        }

        // Training that goes on afterwards is unaffected: the arming is gone and the gradient path is back.
        final_optimizer.zero_grad(1001);
        EXPECT_FALSE(render_and_backward(final_model, final_optimizer, 1002, false).left_step);
        EXPECT_TRUE(has_shN_grad_buffer(final_optimizer));
    }
}
