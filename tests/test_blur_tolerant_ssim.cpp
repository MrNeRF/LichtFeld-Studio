/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

// Blur-tolerant SSIM: the sigma rule, the plain-SSIM path below it, and the gradient of the blurred branch.

#include "core/alloc_counter.hpp"
#include "core/camera.hpp"
#include "core/parameters.hpp"
#include "core/scene.hpp"
#include "core/tensor.hpp"
#include "lfs/kernels/ssim.cuh"
#include "training/losses/photometric_loss.hpp"
#include "training/trainer.hpp"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <memory>
#include <random>
#include <vector>

using namespace lfs::core;
using namespace lfs::training::kernels;

namespace {
    Tensor random_image(const size_t height, const size_t width, const unsigned seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> uniform(0.05f, 0.95f);
        std::vector<float> values(3 * height * width);
        for (auto& v : values)
            v = uniform(rng);
        return Tensor::from_vector(values, {size_t{3}, height, width}, Device::CUDA);
    }

    // The photo the blurred branch should prefer: a 3x3 box blur of the render.
    Tensor box_blurred(const Tensor& image) {
        const auto cpu = image.cpu();
        const size_t C = cpu.shape()[0], H = cpu.shape()[1], W = cpu.shape()[2];
        std::vector<float> out(C * H * W);
        const float* in = cpu.ptr<float>();
        for (size_t c = 0; c < C; ++c)
            for (size_t y = 0; y < H; ++y)
                for (size_t x = 0; x < W; ++x) {
                    float sum = 0.0f;
                    int count = 0;
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dx = -1; dx <= 1; ++dx) {
                            const auto yy = static_cast<long>(y) + dy, xx = static_cast<long>(x) + dx;
                            if (yy < 0 || xx < 0 || yy >= static_cast<long>(H) || xx >= static_cast<long>(W))
                                continue;
                            sum += in[(c * H + yy) * W + xx];
                            ++count;
                        }
                    out[(c * H + y) * W + x] = sum / static_cast<float>(count);
                }
        return Tensor::from_vector(out, {C, H, W}, Device::CUDA);
    }

    void expect_identical(const Tensor& a, const Tensor& b) {
        ASSERT_EQ(a.numel(), b.numel());
        const auto x = a.contiguous().cpu(), y = b.contiguous().cpu();
        for (size_t i = 0; i < x.numel(); ++i)
            ASSERT_EQ(x.ptr<float>()[i], y.ptr<float>()[i]) << "element " << i;
    }

    float sum_of_products(const Tensor& a, const Tensor& b) { return a.mul(b).sum().item<float>(); }

    // Reproducible values in [lo, hi) over {channels, height, width} ({height, width} without channels); holes leaves
    // zero-weight blocks and rows.
    Tensor fixed_values(const size_t channels, const size_t height, const size_t width, const unsigned seed,
                        const float lo, const float hi, const bool holes = false) {
        std::mt19937 rng(seed);
        std::vector<float> values(std::max<size_t>(channels, 1) * height * width);
        for (size_t i = 0; i < values.size(); ++i) {
            const size_t y = i / width % height, x = i % width;
            const bool hole = holes && ((y % 37 >= 10 && y % 37 < 17 && x % 41 >= 5 && x % 41 < 30) || y % 53 == 3);
            values[i] = hole ? 0.0f : lo + (hi - lo) * static_cast<float>(rng() >> 8) * (1.0f / 16777216.0f);
        }
        return channels ? Tensor::from_vector(values, {channels, height, width}, Device::CUDA)
                        : Tensor::from_vector(values, {height, width}, Device::CUDA);
    }

    double l1_norm(const Tensor& t) {
        const auto cpu = t.contiguous().cpu();
        double sum = 0.0;
        for (size_t i = 0; i < cpu.numel(); ++i)
            sum += std::abs(cpu.ptr<float>()[i]);
        return sum;
    }
} // namespace

// Catches a change of the blur sigma rule: plain SSIM below a short side of 1,200 pixels, sigma growing with the
// short side above it and clamped at 1.5.
TEST(BlurTolerantSsim, AngularAnnealingKeepsFullResolutionDetailAndLinearGrowth) {
    const float base = blur_tolerant_ssim_sigma(3840, 3840);
    EXPECT_FLOAT_EQ(scheduled_blur_sigma(base, 3200.f, 500, 1000), base);
    const float wide = scheduled_blur_sigma(base, 1058.f, 500, 1000);
    EXPECT_FLOAT_EQ(wide, 1.058f);
    EXPECT_FLOAT_EQ(scheduled_blur_sigma(base, 1058.f, 650, 1000), wide * 0.5f);
    EXPECT_EQ(scheduled_blur_sigma(base, 1058.f, 800, 1000), 0.f);
    EXPECT_EQ(scheduled_blur_sigma(base, 1058.f, 999, 1000), 0.f);
    for (float sigma : {0.f, wide, base}) {
        const auto policy = mrnf_detail_policy(true, false, false, sigma);
        EXPECT_TRUE(policy.haar);
        EXPECT_TRUE(policy.contrast);
        EXPECT_TRUE(policy.normalize);
        EXPECT_FALSE(policy.square_error);
        EXPECT_FALSE(mrnf_detail_policy(true, true, false, sigma).haar);
    }
    const auto legacy = mrnf_detail_policy(false, false, false, base);
    EXPECT_FALSE(legacy.haar);
    EXPECT_FALSE(legacy.contrast);
    EXPECT_FALSE(legacy.normalize);
    EXPECT_TRUE(legacy.square_error);
}

TEST(BlurTolerantSsim, SigmaRule) {
    EXPECT_EQ(blur_tolerant_ssim_sigma(822, 1237), 0.0f);
    EXPECT_EQ(blur_tolerant_ssim_sigma(1199, 4000), 0.0f);
    EXPECT_EQ(blur_tolerant_ssim_sigma(4000, 1199), 0.0f);
    EXPECT_FLOAT_EQ(blur_tolerant_ssim_sigma(1200, 1800), 0.6f);
    EXPECT_FLOAT_EQ(blur_tolerant_ssim_sigma(1643, 2473), 0.8215f);
    EXPECT_FLOAT_EQ(blur_tolerant_ssim_sigma(2473, 1643), 0.8215f);
    EXPECT_EQ(blur_tolerant_ssim_sigma(3000, 4500), 1.5f);
    EXPECT_EQ(blur_tolerant_ssim_sigma(3648, 5472), 1.5f);
    EXPECT_EQ(blur_tolerant_ssim_sigma(10000, 20000), 1.5f);
}

namespace lfs::training {
    struct TrainerBlurTolerantSsimTestAccess {
        static float select(Trainer& trainer, const param::OptimizationParameters& params, const Tensor& target) {
            trainer.select_blur_tolerant_ssim(params, target, false);
            return trainer.blur_sigma_;
        }
        static auto loss(Trainer& trainer, const Tensor& image, const Tensor& target,
                         const param::OptimizationParameters& params, const Tensor& raw) {
            return trainer.compute_photometric_loss_with_gradient(image, target, params, raw);
        }
    };
} // namespace lfs::training

class BlurTolerantSsimTrainerTest : public ::testing::Test {
protected:
    Scene scene;
    std::unique_ptr<lfs::training::Trainer> trainer;
    param::OptimizationParameters params = param::OptimizationParameters::mrnf_defaults();

    void SetUp() override {
        const auto group = scene.addCameraGroup("Training", scene.addGroup("Cameras"), 1);
        scene.addCamera("camera.png", group,
                        std::make_shared<Camera>(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 32.0f,
                                                 32.0f, 16.0f, 16.0f, Tensor{}, Tensor{}, CameraModelType::PINHOLE,
                                                 "camera.png", std::filesystem::path{}, std::filesystem::path{}, 32,
                                                 32, 0));
        trainer = std::make_unique<lfs::training::Trainer>(scene);
        params.gradient_loss_weight = 0.0f;
    }
};

// Catches the MRNF loss leaving plain SSIM for photos below the sigma rule's 1,200 pixels, and the blur-tolerant
// loss not being used from there on.
TEST_F(BlurTolerantSsimTrainerTest, SigmaZeroIsPlainSsim) {
    using Access = lfs::training::TrainerBlurTolerantSsimTestAccess;
    for (const auto [height, width] : {std::pair<size_t, size_t>{64, 96}, std::pair<size_t, size_t>{1199, 1216}}) {
        SCOPED_TRACE(height);
        const auto image = random_image(height, width, 7), target = box_blurred(image);
        const auto raw = image.mul(0.9f).add(0.05f);
        ASSERT_EQ(Access::select(*trainer, params, target), 0.0f);

        // Plain loss: the fused L1 + SSIM kernels.
        lfs::training::losses::PhotometricLoss plain;
        const auto reference = plain.forward(image, target, {.lambda_dssim = params.lambda_dssim});
        ASSERT_TRUE(reference);
        const auto result = Access::loss(*trainer, image, target, params, {});
        ASSERT_TRUE(result);
        EXPECT_EQ(result->loss.item<float>(), reference->first.item<float>());
        expect_identical(result->grad_corrected, reference->second.grad_image);
        EXPECT_FALSE(result->raw_gradient);

        // Decoupled loss: the decoupled kernels, the raw-render part still read from their partials.
        DecoupledFusedL1SSIMWorkspace workspace;
        auto [loss, ctx] = decoupled_fused_l1_ssim_forward(image, raw, target, params.lambda_dssim, workspace);
        const auto expected_loss = loss.item<float>();
        auto expected = decoupled_fused_l1_ssim_backward(ctx, workspace).grad_corrected.squeeze(0).clone();
        accumulate_decoupled_raw_gradient(decoupled_raw_gradient(ctx), expected);
        const auto decoupled = Access::loss(*trainer, image, target, params, raw);
        ASSERT_TRUE(decoupled);
        ASSERT_TRUE(decoupled->raw_gradient);
        EXPECT_FALSE(decoupled->raw_gradient->precomputed.is_valid());
        EXPECT_EQ(decoupled->loss.item<float>(), expected_loss);
        auto combined = decoupled->grad_corrected.clone();
        accumulate_decoupled_raw_gradient(*decoupled->raw_gradient, combined);
        expect_identical(combined, expected);
    }

    // From a short side of 1,200 pixels on the loss is the blur-tolerant one.
    const auto image = random_image(1200, 1216, 7), target = box_blurred(image);
    const float sigma = Access::select(*trainer, params, target);
    ASSERT_FLOAT_EQ(sigma, 0.6f);
    LossWorkspaceArena arena;
    const auto expected = blur_tolerant_loss(image, {}, target, {}, params.lambda_dssim, sigma, arena);
    const auto result = Access::loss(*trainer, image, target, params, {});
    ASSERT_TRUE(result);
    EXPECT_EQ(result->loss.item<float>(), expected.loss.item<float>());
    expect_identical(result->grad_corrected, expected.grad_corrected);
    lfs::training::losses::PhotometricLoss plain;
    const auto plain_loss = plain.forward(image, target, {.lambda_dssim = params.lambda_dssim});
    ASSERT_TRUE(plain_loss);
    EXPECT_LT(result->loss.item<float>(), plain_loss->first.item<float>()); // the photo is the blurred render
}

// Catches a wrong gradient of the blur-tolerant SSIM: directional derivatives of the loss match <gradient, d> for
// the plain, decoupled and weighted forms, with the blurred branch in force (the photo is a blur of the render). The
// SSIM weight is 1, so no L1 kink sits inside the finite difference. d raises a random half of the pixels: random signs
// cancel the corrected image's derivative in the decoupled form to below the float rounding of the loss.
TEST(BlurTolerantSsim, GradientMatchesDirectionalDerivative) {
    constexpr size_t H = 40, W = 48;
    constexpr float sigma = 0.8f, eps = 1e-3f;
    const auto image = random_image(H, W, 3), target = box_blurred(image);
    const auto raw_base = random_image(H, W, 5).mul(0.2f).add(image.mul(0.8f)).contiguous();
    std::vector<float> picks(3 * H * W), weights(H * W);
    std::mt19937 rng(13);
    std::uniform_real_distribution<float> uniform(0.5f, 1.5f);
    for (auto& p : picks)
        p = rng() % 2 == 0 ? 1.0f : 0.0f;
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = (i / W) % 9 == 4 ? 0.0f : uniform(rng);
    const auto direction = Tensor::from_vector(picks, {size_t{3}, H, W}, Device::CUDA);
    const auto weight = Tensor::from_vector(weights, {H, W}, Device::CUDA);

    for (const bool decoupled : {false, true}) {
        for (const bool masked : {false, true}) {
            SCOPED_TRACE(std::string(decoupled ? "decoupled" : "plain") + (masked ? ", weighted" : ""));
            const Tensor w = masked ? weight : Tensor{};
            LossWorkspaceArena arena;
            const auto value = [&](const Tensor& corrected, const Tensor& raw) {
                return blur_tolerant_loss(corrected.contiguous(), decoupled ? raw.contiguous() : Tensor{}, target, w,
                                          1.0f, sigma, arena)
                    .loss.item<float>();
            };
            const auto result = blur_tolerant_loss(image, decoupled ? raw_base : Tensor{}, target, w, 1.0f, sigma, arena);
            const auto grad_corrected = result.grad_corrected.squeeze(0).clone();
            ASSERT_EQ(static_cast<bool>(result.raw), decoupled);
            auto grad_raw = Tensor::zeros_like(grad_corrected);
            if (result.raw)
                accumulate_decoupled_raw_gradient(*result.raw, grad_raw);

            const float numeric_c =
                (value(image.add(direction.mul(eps)), raw_base) - value(image.sub(direction.mul(eps)), raw_base)) /
                (2.0f * eps);
            const float analytic_c = sum_of_products(grad_corrected, direction);
            EXPECT_NEAR(numeric_c, analytic_c, 0.03f * std::abs(analytic_c) + 1e-5f);
            if (decoupled) {
                const float numeric_r =
                    (value(image, raw_base.add(direction.mul(eps))) - value(image, raw_base.sub(direction.mul(eps)))) /
                    (2.0f * eps);
                const float analytic_r = sum_of_products(grad_raw, direction);
                EXPECT_NEAR(numeric_r, analytic_r, 0.03f * std::abs(analytic_r) + 1e-5f);
            }
        }
    }
}

// Catches a change of the blur-tolerant SSIM's values: the loss and the L1 norms of both gradients on a fixed input
// (sigma 0.6 and 1.5; plain and decoupled; unweighted, weighted with holes, weighted with an 8-bit photo and a fixed
// denominator) match the four-pass implementation this one replaced. Measured against it: loss within 3.0e-8,
// gradient elements within 2.4e-7 (2.8e-3 of the largest; the fp16 partials round at other points), norms within 6e-6.
TEST(BlurTolerantSsim, MatchesReferenceValues) {
    constexpr size_t H = 301, W = 437;
    const auto image = fixed_values(3, H, W, 1, 0.02f, 0.98f);
    const auto target = box_blurred(image.mul(0.7f).add(fixed_values(3, H, W, 2, 0.0f, 0.3f)).contiguous());
    const auto raw = fixed_values(3, H, W, 5, 0.0f, 1.0f).mul(0.2f).add(image.mul(0.8f)).contiguous();
    const auto weight = fixed_values(0, H, W, 9, 0.5f, 1.5f, true);
    const auto target_u8 = [&] {
        const auto cpu = target.cpu();
        std::vector<float> values(cpu.numel());
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = std::round(std::clamp(cpu.ptr<float>()[i], 0.0f, 1.0f) * 255.0f);
        return Tensor::from_vector(values, {size_t{3}, H, W}, Device::CUDA).to(DataType::UInt8);
    }();
    struct Case {
        float sigma;
        bool decoupled;
        int weighting; // 0 none, 1 weights, 2 weights with the 8-bit photo and denominator 50,000
        float loss;
        double corrected_l1, raw_l1;
    };
    const Case cases[] = {
        {0.6f, false, 0, 0.304602087f, 1.040200202, 0},
        {0.6f, false, 1, 0.3034347f, 1.03684406, 0},
        {0.6f, false, 2, 2.07304907f, 7.083815804, 0},
        {0.6f, true, 0, 0.296424866f, 0.7809249387, 0.6007441256},
        {0.6f, true, 1, 0.295226306f, 0.7811272925, 0.589753502},
        {0.6f, true, 2, 2.01698184f, 5.336627963, 4.029545959},
        {1.5f, false, 0, 0.247425988f, 0.819398238, 0},
        {1.5f, false, 1, 0.24595879f, 0.8363325159, 0},
        {1.5f, false, 2, 1.6805985f, 5.712948791, 0},
        {1.5f, true, 0, 0.261338472f, 0.7804109969, 0.7261689108},
        {1.5f, true, 1, 0.25874871f, 0.7804907897, 0.6983592078},
        {1.5f, true, 2, 1.76796758f, 5.332270833, 4.77068885},
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(testing::Message() << "sigma " << c.sigma << ", decoupled " << c.decoupled << ", weighting " << c.weighting);
        LossWorkspaceArena arena;
        const auto result = blur_tolerant_loss(image, c.decoupled ? raw : Tensor{}, c.weighting == 2 ? target_u8 : target,
                                               c.weighting ? weight : Tensor{}, 0.22f, c.sigma, arena,
                                               c.weighting == 2 ? 50000.0f : 0.0f);
        const auto grad_corrected = result.grad_corrected.squeeze(0);
        auto grad_raw = Tensor::zeros_like(grad_corrected);
        if (result.raw)
            accumulate_decoupled_raw_gradient(*result.raw, grad_raw);
        EXPECT_NEAR(result.loss.item<float>(), c.loss, 1e-6f);
        EXPECT_NEAR(l1_norm(grad_corrected), c.corrected_l1, 1e-4 * c.corrected_l1);
        EXPECT_NEAR(l1_norm(grad_raw), c.raw_l1, 1e-4 * c.raw_l1);
    }
}

TEST(BlurTolerantSsim, SharedAngularScaleChangesContinuously) {
    const auto sigma = [](float side) { return parent_blur_sigma(side / (2.f * 1.110612515f)); };
    EXPECT_EQ(sigma(800), 0.f);
    EXPECT_NEAR(sigma(1199), sigma(1200), .003f);
    EXPECT_NEAR(sigma(1200), sigma(1201), .003f);
    EXPECT_NEAR(sigma(1500), .75f, 1.e-6f);
    EXPECT_FLOAT_EQ(sigma(4000), 1.5f);
}

TEST(BlurTolerantSsim, AutomaticBandThresholdMatchesFourAndEightMegapixels) {
    EXPECT_EQ(blur_tolerant_band_count(1999, 2000), 1);
    EXPECT_EQ(blur_tolerant_band_count(2000, 2000), 4);
    EXPECT_EQ(blur_tolerant_band_count(2000, 3999), 4);
    EXPECT_EQ(blur_tolerant_band_count(2000, 4000), 8);
    EXPECT_EQ(blur_tolerant_band_count(2912, 2912), 8);
    EXPECT_EQ(blur_tolerant_band_count(3840, 3840), 8);
    EXPECT_EQ(blur_tolerant_band_count(3840, 3840, 1), 1);
    EXPECT_EQ(blur_tolerant_band_count(128, 128, 8), 8);
}

TEST(BlurTolerantSsim, FourAndEightBandsPreserveGlobalLossAndBothGradients) {
    constexpr size_t H = 231, W = 117;
    const auto image = random_image(H, W, 11);
    const auto raw = random_image(H, W, 12);
    const auto target = box_blurred(raw);
    const auto mask = fixed_values(0, H, W, 42, 0.1f, 1.8f, true);
    for (int mode = 0; mode < 3; ++mode) {
        SCOPED_TRACE(mode);
        const auto weight = mode ? mask : Tensor{};
        const auto validity = mode == 2 ? mask.gt(0.f).to(DataType::Float32) : Tensor{};
        LossWorkspaceArena full, bands4, bands8;
        const auto run = [&](LossWorkspaceArena& arena, int count) {
            return blur_tolerant_loss(image, raw, target, weight, 0.22f, 1.5f, arena, 0.f, validity, count);
        };
        const auto a = run(full, 1);
        const auto b = run(bands4, 4);
        const auto c = run(bands8, 8);
        EXPECT_LT(bands4.allocated_bytes(), full.allocated_bytes());
        EXPECT_LT(bands8.allocated_bytes(), bands4.allocated_bytes());
        for (const auto& pair : {std::pair{&b, &bands4}, std::pair{&c, &bands8}}) {
            EXPECT_EQ(a.mask_sum_value, pair.first->mask_sum_value);
            expect_identical(a.loss, pair.first->loss);
            expect_identical(a.grad_corrected, pair.first->grad_corrected);
            ASSERT_TRUE(a.raw && pair.first->raw);
            expect_identical(a.raw->precomputed, pair.first->raw->precomputed);
            expect_identical(full.active_densify_map(false), pair.second->active_densify_map(false));
            expect_identical(full.active_densify_map(true), pair.second->active_densify_map(true));
        }
    }
}

TEST(BlurTolerantSsim, DensifyMapPolicyShrinksArenaAndPreservesExactOutputs) {
    constexpr size_t H = 128, W = 128;
    const auto image = random_image(H, W, 31);
    const auto raw = random_image(H, W, 32);
    const auto target = box_blurred(raw);
    const auto mask = fixed_values(0, H, W, 77, 0.1f, 1.5f, true);
    for (const bool masked : {false, true}) {
        SCOPED_TRACE(masked);
        const auto weight = masked ? mask : Tensor{};
        LossWorkspaceArena ref_arena;
        const auto ref = blur_tolerant_loss(image, raw, target, weight, 0.22f, 1.5f, ref_arena, 0.f, {}, 4,
                                            DensifyMap::Both);
        const auto ref_ssim = ref_arena.active_densify_map(false);
        const auto ref_cs = ref_arena.active_densify_map(true);
        ASSERT_TRUE(ref_ssim.is_valid() && ref_cs.is_valid());
        const size_t both_req = ref_arena.required_bytes();

        // Separate arena exercises live transitions without aliasing the reference outputs.
        LossWorkspaceArena arena;
        const auto run_policy = [&](DensifyMap policy) {
            return blur_tolerant_loss(image, raw, target, weight, 0.22f, 1.5f, arena, 0.f, {}, 4, policy);
        };

        const auto cs_res = run_policy(DensifyMap::ContrastStructure);
        const size_t cs_req = arena.required_bytes();
        EXPECT_LT(cs_req, both_req);
        EXPECT_EQ(arena.independent_cs_bytes(), 0u);
        EXPECT_EQ(ref.mask_sum_value, cs_res.mask_sum_value);
        expect_identical(ref.loss, cs_res.loss);
        expect_identical(ref.grad_corrected, cs_res.grad_corrected);
        ASSERT_TRUE(ref.raw && cs_res.raw);
        expect_identical(ref.raw->precomputed, cs_res.raw->precomputed);
        EXPECT_FALSE(arena.active_densify_map(false).is_valid());
        ASSERT_TRUE(arena.active_densify_map(true).is_valid());
        expect_identical(ref_cs, arena.active_densify_map(true));

        // Same physical capacity (ContrastStructure -> Ssim) must rebind in place with 0 allocs.
        const auto alloc_before_swap = lfs::core::alloc_counter::snapshot();
        const auto ssim_res = run_policy(DensifyMap::Ssim);
        EXPECT_EQ(lfs::core::alloc_counter::delta_since(alloc_before_swap), 0u);
        EXPECT_EQ(arena.required_bytes(), cs_req);
        EXPECT_EQ(ref.mask_sum_value, ssim_res.mask_sum_value);
        expect_identical(ref.loss, ssim_res.loss);
        expect_identical(ref.grad_corrected, ssim_res.grad_corrected);
        ASSERT_TRUE(ssim_res.raw);
        expect_identical(ref.raw->precomputed, ssim_res.raw->precomputed);
        ASSERT_TRUE(arena.active_densify_map(false).is_valid());
        EXPECT_FALSE(arena.active_densify_map(true).is_valid());
        expect_identical(ref_ssim, arena.active_densify_map(false));

        const auto none_res = run_policy(DensifyMap::None);
        EXPECT_LT(arena.required_bytes(), cs_req);
        EXPECT_EQ(ref.mask_sum_value, none_res.mask_sum_value);
        expect_identical(ref.loss, none_res.loss);
        expect_identical(ref.grad_corrected, none_res.grad_corrected);
        ASSERT_TRUE(none_res.raw);
        expect_identical(ref.raw->precomputed, none_res.raw->precomputed);
        EXPECT_FALSE(arena.active_densify_map(false).is_valid());
        EXPECT_FALSE(arena.active_densify_map(true).is_valid());

        // In-place error map conversion on the arena-backed CS map survives release_step_scratch().
        auto scratch = Tensor::empty({size_t{4} << 20}, Device::CUDA, DataType::UInt8);
        size_t cursor = 0;
        arena.bind_step_scratch([&](size_t bytes) -> char* {
            const size_t aligned = (bytes + 255u) & ~size_t{255u};
            char* ptr = static_cast<char*>(scratch.data_ptr()) + cursor;
            cursor += aligned;
            return cursor <= scratch.numel() ? ptr : nullptr;
        });
        (void)run_policy(DensifyMap::ContrastStructure);
        auto cs_view = arena.active_densify_map(true);
        ASSERT_TRUE(cs_view.is_valid());
        auto error_view = cs_view.reshape({static_cast<int>(H), static_cast<int>(W)});
        launch_ssim_to_error_map(cs_view, error_view, true);
        auto expected_err = Tensor::empty({H, W}, Device::CUDA);
        launch_ssim_to_error_map(ref_cs, expected_err, true);
        arena.release_step_scratch();
        expect_identical(expected_err, error_view);
    }
}
