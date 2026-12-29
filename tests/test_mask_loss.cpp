/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

/**
 * @file test_mask_loss.cpp
 * @brief Tests for masked photometric loss computation
 *
 * Tests the mask loss implementation including:
 * - Segment mode with opacity penalty
 * - Ignore mode (no penalty)
 * - AlphaConsistent mode
 * - Opacity penalty formula verification
 * - SSIM map masking (like legacy fused_ssim_map)
 */

#include "core/camera.hpp"
#include "core/logger.hpp"
#include "core/parameters.hpp"
#include "core/scene.hpp"
#include "core/tensor.hpp"
#include "lfs/kernels/ssim.cuh"
#include "mask_loss_reference.hpp"
#include "training/components/calibration_correction.hpp"
#include "training/kernels/background_sh.hpp"
#include "training/kernels/gradient_residual.hpp"
#include "training/losses/mask_loss.hpp"
#include "training/mask_policy.hpp"
#include "training/trainer.hpp"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <gtest/gtest.h>
#include <mutex>
#include <tuple>

using namespace lfs::core;

namespace lfs::training {
    struct TrainerMaskPolicyTestAccess {
        static void set_loader_state(Trainer& t, bool active, bool running) {
            std::lock_guard lock(t.params_mutex_);
            t.mask_preprocessing_active_ = active, t.is_running_.store(running, std::memory_order_release);
        }
        static void apply_pending(Trainer& t) { t.apply_pending_params_at_safe_point(); }
    };
} // namespace lfs::training

class MaskLossTest : public ::testing::Test {
protected:
    void SetUp() override {
        Tensor::manual_seed(42);
    }

    // Helper to create a simple binary mask
    Tensor create_binary_mask(size_t H, size_t W, float object_ratio = 0.5f) {
        auto mask = Tensor::zeros({H, W}, Device::CUDA);
        // Create a rectangular object region in the center
        size_t obj_h = static_cast<size_t>(H * std::sqrt(object_ratio));
        size_t obj_w = static_cast<size_t>(W * std::sqrt(object_ratio));
        size_t start_h = (H - obj_h) / 2;
        size_t start_w = (W - obj_w) / 2;

        // Fill center with 1.0 (object)
        auto ones = Tensor::ones({obj_h, obj_w}, Device::CUDA);
        // Use slice assignment
        auto mask_view = mask.slice(0, start_h, start_h + obj_h);
        // Note: We need to set values - for simplicity create full mask
        mask = Tensor::zeros({H, W}, Device::CUDA);
        for (size_t h = start_h; h < start_h + obj_h; ++h) {
            for (size_t w = start_w; w < start_w + obj_w; ++w) {
                // This is inefficient but works for tests
            }
        }
        // Alternative: create mask on CPU and transfer
        std::vector<float> mask_data(H * W, 0.0f);
        for (size_t h = start_h; h < start_h + obj_h; ++h) {
            for (size_t w = start_w; w < start_w + obj_w; ++w) {
                mask_data[h * W + w] = 1.0f;
            }
        }
        return Tensor::from_vector(mask_data, {H, W}, Device::CUDA);
    }

    // Helper to create soft mask with gradient values
    Tensor create_soft_mask(size_t H, size_t W) {
        std::vector<float> mask_data(H * W);
        for (size_t h = 0; h < H; ++h) {
            for (size_t w = 0; w < W; ++w) {
                // Radial gradient from center
                float dy = (h - H / 2.0f) / (H / 2.0f);
                float dx = (w - W / 2.0f) / (W / 2.0f);
                float dist = std::sqrt(dx * dx + dy * dy);
                mask_data[h * W + w] = std::max(0.0f, 1.0f - dist);
            }
        }
        return Tensor::from_vector(mask_data, {H, W}, Device::CUDA);
    }
};

// Test opacity penalty formula: mean(alpha * (1-mask)^power) * weight
TEST_F(MaskLossTest, OpacityPenaltyFormula) {
    constexpr size_t H = 64;
    constexpr size_t W = 64;
    constexpr float WEIGHT = 10.0f;
    constexpr float POWER = 2.0f;

    // Create uniform alpha and binary mask
    auto alpha = Tensor::full({H, W}, 0.5f, Device::CUDA); // 50% opacity everywhere
    auto mask = create_binary_mask(H, W, 0.25f);           // 25% is object

    // Compute inverted mask
    auto ones = Tensor::full({H, W}, 1.0f, Device::CUDA);
    auto inverted_mask = ones - mask;

    // Apply power: (1-mask)^power
    auto penalty_weight_map = inverted_mask.pow(POWER);

    // Compute penalty: mean(alpha * penalty_weight_map) * weight
    auto penalty = (alpha * penalty_weight_map).mean() * WEIGHT;
    float penalty_val = penalty.item<float>();

    // Verify penalty is positive
    EXPECT_GT(penalty_val, 0.0f);

    // Background coverage is ~75%, so penalty should be significant
    // Expected: 0.5 (alpha) * 0.75 (bg ratio) * 1.0 (power=2 on binary) * 10 = 3.75
    // With power=2 on binary mask: (1-0)^2 = 1, (1-1)^2 = 0
    EXPECT_GT(penalty_val, 1.0f);  // Should be significant
    EXPECT_LT(penalty_val, 10.0f); // But bounded
}

TEST_F(MaskLossTest, UserMaskAndRoiWeightsComposeMultiplicatively) {
    const auto user_mask = Tensor::from_vector(
                               std::vector<float>{255.0f, 0.0f, 255.0f, 255.0f},
                               {size_t{2}, size_t{2}},
                               Device::CUDA)
                               .to(DataType::UInt8);
    const auto roi_weight = Tensor::from_vector(
        std::vector<float>{1.0f, 0.5f, 0.25f, 0.0f},
        {size_t{2}, size_t{2}},
        Device::CUDA);

    const auto composed = lfs::training::losses::test_reference::compose_pixel_loss_weights_reference(
        user_mask, roi_weight);

    EXPECT_EQ(
        composed.to(Device::CPU).to_vector(),
        (std::vector<float>{1.0f, 0.0f, 0.25f, 0.0f}));
}

TEST_F(MaskLossTest, RoiWeightedOpacityPenaltyKeepsGlobalPixelMean) {
    const auto alpha = Tensor::from_vector(
        std::vector<float>{0.2f, 0.4f, 0.6f, 0.8f},
        {size_t{2}, size_t{2}},
        Device::CUDA);
    const auto penalty_weight = Tensor::from_vector(
        std::vector<float>{1.0f, 0.5f, 0.25f, 0.0f},
        {size_t{2}, size_t{2}},
        Device::CUDA);
    const auto roi_weight = Tensor::from_vector(
        std::vector<float>{1.0f, 0.1f, 0.0f, 1.0f},
        {size_t{2}, size_t{2}},
        Device::CUDA);
    constexpr float scale = 2.0f;

    const auto result = lfs::training::losses::test_reference::compute_mask_opacity_penalty_reference(
        alpha, penalty_weight, roi_weight, scale);

    const float expected_loss =
        (0.2f * 1.0f * 1.0f +
         0.4f * 0.5f * 0.1f +
         0.6f * 0.25f * 0.0f +
         0.8f * 0.0f * 1.0f) /
        4.0f * scale;
    EXPECT_NEAR(result.loss.item<float>(), expected_loss, 1.0e-7f);
    EXPECT_EQ(
        result.grad_alpha.to(Device::CPU).to_vector(),
        (std::vector<float>{0.5f, 0.025f, 0.0f, 0.0f}));
}

// Test that penalty is zero when mask covers everything
TEST_F(MaskLossTest, OpacityPenaltyZeroForFullMask) {
    constexpr size_t H = 32;
    constexpr size_t W = 32;
    constexpr float WEIGHT = 100.0f;

    auto alpha = Tensor::full({H, W}, 1.0f, Device::CUDA);
    auto mask = Tensor::ones({H, W}, Device::CUDA); // Full object coverage

    auto ones = Tensor::full({H, W}, 1.0f, Device::CUDA);
    auto inverted_mask = ones - mask;
    auto penalty_weight_map = inverted_mask.pow(2.0f);
    auto penalty = (alpha * penalty_weight_map).mean() * WEIGHT;

    float penalty_val = penalty.item<float>();
    EXPECT_NEAR(penalty_val, 0.0f, 1e-5f);
}

// Test that penalty increases with alpha in background
TEST_F(MaskLossTest, OpacityPenaltyIncreasesWithBackgroundAlpha) {
    constexpr size_t H = 32;
    constexpr size_t W = 32;
    constexpr float WEIGHT = 1.0f;
    constexpr float POWER = 2.0f;

    auto mask = create_binary_mask(H, W, 0.5f);
    auto ones = Tensor::full({H, W}, 1.0f, Device::CUDA);
    auto inverted_mask = ones - mask;
    auto penalty_weight_map = inverted_mask.pow(POWER);

    // Low alpha
    auto alpha_low = Tensor::full({H, W}, 0.1f, Device::CUDA);
    float penalty_low = (alpha_low * penalty_weight_map).mean().item<float>() * WEIGHT;

    // High alpha
    auto alpha_high = Tensor::full({H, W}, 0.9f, Device::CUDA);
    float penalty_high = (alpha_high * penalty_weight_map).mean().item<float>() * WEIGHT;

    EXPECT_GT(penalty_high, penalty_low);
    EXPECT_NEAR(penalty_high / penalty_low, 9.0f, 0.5f); // Should be ~9x
}

// Test power falloff behavior
TEST_F(MaskLossTest, PowerFalloffBehavior) {
    constexpr size_t H = 32;
    constexpr size_t W = 32;

    auto soft_mask = create_soft_mask(H, W);
    auto alpha = Tensor::full({H, W}, 1.0f, Device::CUDA);
    auto ones = Tensor::full({H, W}, 1.0f, Device::CUDA);
    auto inverted_mask = ones - soft_mask;

    // Power = 1 (linear)
    auto penalty_map_p1 = inverted_mask.pow(1.0f);
    float penalty_p1 = (alpha * penalty_map_p1).mean().item<float>();

    // Power = 2 (quadratic - gentler on uncertain regions)
    auto penalty_map_p2 = inverted_mask.pow(2.0f);
    float penalty_p2 = (alpha * penalty_map_p2).mean().item<float>();

    // Power = 4 (even gentler)
    auto penalty_map_p4 = inverted_mask.pow(4.0f);
    float penalty_p4 = (alpha * penalty_map_p4).mean().item<float>();

    // Higher power should give lower penalty (gentler on uncertain regions)
    EXPECT_GT(penalty_p1, penalty_p2);
    EXPECT_GT(penalty_p2, penalty_p4);
}

// Test masked L1 loss computation
TEST_F(MaskLossTest, MaskedL1Loss) {
    constexpr int C = 3;
    constexpr size_t H = 32;
    constexpr size_t W = 32;
    constexpr float EPSILON = 1e-8f;

    // Create rendered and GT images
    auto rendered = Tensor::rand({C, H, W}, Device::CUDA);
    auto gt = Tensor::rand({C, H, W}, Device::CUDA);
    auto mask_2d = create_binary_mask(H, W, 0.5f);

    // Expand mask to match image channels
    auto mask_expanded = mask_2d.unsqueeze(0).expand({C, H, W});
    auto mask_sum = mask_expanded.sum() + EPSILON;

    // Compute masked L1
    auto l1_diff = (rendered - gt).abs();
    auto masked_l1 = (l1_diff * mask_expanded).sum() / mask_sum;

    float loss_val = masked_l1.item<float>();
    EXPECT_GT(loss_val, 0.0f);
    EXPECT_LT(loss_val, 1.0f); // Should be reasonable for random images
}

// Test that masked L1 only considers object regions
TEST_F(MaskLossTest, MaskedL1IgnoresBackgroundDifference) {
    constexpr int C = 3;
    constexpr size_t H = 32;
    constexpr size_t W = 32;
    constexpr float EPSILON = 1e-8f;

    const auto gt = Tensor::zeros({C, H, W}, Device::CUDA);
    auto mask_2d = create_binary_mask(H, W, 0.25f);
    auto mask_expanded = mask_2d.unsqueeze(0).expand({C, H, W});
    auto mask_sum = mask_expanded.sum() + EPSILON;
    const auto background = Tensor::ones({C, H, W}, Device::CUDA) - mask_expanded;

    const auto background_only_loss =
        (((background * 10.0f) - gt).abs() * mask_expanded).sum() / mask_sum;
    EXPECT_NEAR(background_only_loss.item<float>(), 0.0f, 1e-5f);

    const auto foreground_loss =
        (((mask_expanded * 2.0f) - gt).abs() * mask_expanded).sum() / mask_sum;
    EXPECT_NEAR(foreground_loss.item<float>(), 2.0f, 1e-5f);
}

// Test gradient computation for masked L1
TEST_F(MaskLossTest, MaskedL1Gradient) {
    constexpr int C = 3;
    constexpr size_t H = 16;
    constexpr size_t W = 16;
    constexpr float EPSILON = 1e-8f;

    auto rendered = Tensor::rand({C, H, W}, Device::CUDA);
    auto gt = Tensor::rand({C, H, W}, Device::CUDA);
    auto mask_2d = create_binary_mask(H, W, 0.5f);

    auto mask_expanded = mask_2d.unsqueeze(0).expand({C, H, W});
    auto mask_sum = mask_expanded.sum() + EPSILON;

    // Gradient: sign(rendered - gt) * mask / mask_sum
    auto sign_diff = (rendered - gt).sign();
    auto grad = sign_diff * mask_expanded / mask_sum;

    // Gradient should be zero outside mask
    auto bg_mask = Tensor::full({H, W}, 1.0f, Device::CUDA) - mask_2d;
    auto bg_mask_expanded = bg_mask.unsqueeze(0).expand({C, H, W});
    auto grad_in_bg = (grad.abs() * bg_mask_expanded).sum();

    EXPECT_NEAR(grad_in_bg.item<float>(), 0.0f, 1e-5f);
}

// Test mask threshold application
TEST_F(MaskLossTest, MaskThresholdApplication) {
    constexpr size_t H = 32;
    constexpr size_t W = 32;
    constexpr float THRESHOLD = 0.5f;

    // Create soft mask with values from 0 to 1
    auto soft_mask = create_soft_mask(H, W);

    // Apply threshold: >= threshold -> 1.0, < threshold -> keep original
    auto ones = Tensor::ones({H, W}, Device::CUDA);
    auto threshold_mask = soft_mask.ge(THRESHOLD);
    auto thresholded = ones.where(threshold_mask, soft_mask);

    // All values >= threshold should be 1.0
    auto above_threshold = soft_mask.ge(THRESHOLD);
    auto thresholded_values = thresholded.where(above_threshold, Tensor::zeros({H, W}, Device::CUDA));
    auto sum_above = thresholded_values.sum().item<float>();
    // Convert bool sum to float
    auto count_above = static_cast<float>(above_threshold.to(DataType::Int32).sum().item<int>());

    // Sum should equal count (all 1.0s)
    EXPECT_NEAR(sum_above, count_above, 1e-3f);
}

// Test different mask modes
TEST_F(MaskLossTest, MaskModeEnum) {
    using MaskMode = param::MaskMode;

    EXPECT_EQ(static_cast<int>(MaskMode::None), 0);
    EXPECT_EQ(static_cast<int>(MaskMode::Segment), 1);
    EXPECT_EQ(static_cast<int>(MaskMode::Ignore), 2);
    EXPECT_EQ(static_cast<int>(MaskMode::SegmentAndIgnore), 3);
    EXPECT_EQ(static_cast<int>(MaskMode::AlphaConsistent), 4);
}

// Test optimization parameters for masks
TEST_F(MaskLossTest, MaskOptimizationParameters) {
    param::OptimizationParameters params;

    // Check defaults
    EXPECT_EQ(params.mask_mode, param::MaskMode::None);
    EXPECT_FALSE(params.invert_masks);
    EXPECT_FLOAT_EQ(params.mask_threshold, 0.5f);
    EXPECT_FLOAT_EQ(params.mask_opacity_penalty_weight, 1.0f);
    EXPECT_FLOAT_EQ(params.mask_opacity_penalty_power, 2.0f);
}

TEST(MaskPolicyTest, PolicyFunctionsAndLoaderFreezeContract) {
    namespace tr = lfs::training;
    using M = lfs::core::param::MaskMode;
    using Access = tr::TrainerMaskPolicyTestAccess;
    EXPECT_FALSE(tr::training_inverts_masks(M::SegmentAndIgnore, true) || tr::training_inverts_masks(M::SegmentAndIgnore, false));
    EXPECT_TRUE(tr::training_inverts_masks(M::Ignore, true) && tr::training_inverts_masks(M::AlphaConsistent, true));
    EXPECT_TRUE(!tr::fills_masked_rgb(M::AlphaConsistent) && !tr::fills_masked_rgb(M::None) && tr::fills_masked_rgb(M::Ignore) && tr::fills_masked_rgb(M::Segment) && tr::fills_masked_rgb(M::SegmentAndIgnore));
    EXPECT_TRUE(!tr::binarizes_mask(M::Ignore, 0.0f) && !tr::binarizes_mask(M::Segment, 0.0f) && tr::binarizes_mask(M::Ignore, 0.5f) && tr::binarizes_mask(M::Segment, 0.25f) && !tr::binarizes_mask(M::SegmentAndIgnore, 0.5f) && !tr::binarizes_mask(M::AlphaConsistent, 0.5f));
    EXPECT_FLOAT_EQ(tr::ignored_below(M::Ignore, 0.3f), 0.3f);
    EXPECT_FLOAT_EQ(tr::ignored_below(M::Ignore, 0.0f), 0.5f);
    EXPECT_FLOAT_EQ(tr::ignored_below(M::SegmentAndIgnore, 0.3f), lfs::core::kMaskIgnoreSegmentThreshold);
    EXPECT_TRUE(tr::ignored_below(M::Segment, 0.5f) == 0.0f && tr::ignored_below(M::AlphaConsistent, 0.5f) == 0.0f && tr::ignored_below(M::None, 0.5f) == 0.0f);

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
        GTEST_SKIP() << "Requires CUDA";
    Scene scene;
    scene.addCamera("camera.png", scene.addCameraGroup("Training", scene.addGroup("Cameras"), 1),
                    std::make_shared<Camera>(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 32, 32, 16, 16, Tensor{}, Tensor{}, CameraModelType::PINHOLE, "camera.png", "", "", 32, 32, 0));
    tr::Trainer trainer(scene);
    const auto mask_of = [](const auto& o) { return std::tuple{o.mask_mode, o.invert_masks, o.mask_threshold, o.use_alpha_as_mask}; };
    const auto set_mask = [](auto& o, M m, bool inv, float thr, bool alpha) { std::tie(o.mask_mode, o.invert_masks, o.mask_threshold, o.use_alpha_as_mask) = std::tuple{m, inv, thr, alpha}; };
    param::TrainingParameters p{.optimization = param::OptimizationParameters::mrnf_defaults()};
    set_mask(p.optimization, M::Ignore, false, 0.35f, true);
    trainer.setParams(p);
    const auto frozen = mask_of(p.optimization);

    Access::set_loader_state(trainer, true, false);
    set_mask(p.optimization, M::AlphaConsistent, true, 0.75f, false);
    p.optimization.iterations += 17;
    trainer.setParams(p);
    EXPECT_TRUE(mask_of(trainer.getParams().optimization) == frozen && trainer.getParams().optimization.iterations == p.optimization.iterations);

    Access::set_loader_state(trainer, true, true);
    p = trainer.getParams();
    set_mask(p.optimization, M::SegmentAndIgnore, true, 0.2f, false);
    p.optimization.lambda_dssim = 0.31f;
    trainer.setParams(p);
    Access::apply_pending(trainer);
    EXPECT_TRUE(mask_of(trainer.getParams().optimization) == frozen && trainer.getParams().optimization.lambda_dssim == 0.31f);

    p = trainer.getParams();
    p.optimization.mask_mode = M::None, p.optimization.color_variance_weight = 1.0f, p.optimization.color_variance_warmup_iters = 0;
    p.optimization.gut = p.optimization.mip_filter = p.optimization.enable_sparsity = false, p.optimization.lambda_dssim = 0.11f;
    ASSERT_TRUE(p.validate().empty()) << p.validate();
    trainer.setParams(p);
    Access::apply_pending(trainer);
    EXPECT_TRUE(trainer.getParams().optimization.color_variance_weight == 0.0f && trainer.getParams().optimization.lambda_dssim == 0.31f);

    Access::set_loader_state(trainer, false, false);
    p = trainer.getParams();
    set_mask(p.optimization, M::SegmentAndIgnore, true, 0.2f, false);
    trainer.setParams(p);
    EXPECT_EQ(mask_of(trainer.getParams().optimization), std::tuple(M::SegmentAndIgnore, true, 0.2f, false));
}

// Integration test: Full segment mode loss
TEST_F(MaskLossTest, SegmentModeLossIntegration) {
    constexpr int C = 3;
    constexpr size_t H = 64;
    constexpr size_t W = 64;
    constexpr float EPSILON = 1e-8f;
    constexpr float WEIGHT = 1.0f;
    constexpr float POWER = 2.0f;
    constexpr float LAMBDA_DSSIM = 0.2f;

    // Create test data
    auto rendered = Tensor::rand({C, H, W}, Device::CUDA);
    auto gt = Tensor::rand({C, H, W}, Device::CUDA);
    auto alpha = Tensor::rand({H, W}, Device::CUDA);
    auto mask_2d = create_binary_mask(H, W, 0.4f);

    // Expand mask
    auto mask_expanded = mask_2d.unsqueeze(0).expand({C, H, W});
    auto mask_sum = mask_expanded.sum() + EPSILON;

    // Compute masked L1
    auto l1_diff = (rendered - gt).abs();
    auto masked_l1 = (l1_diff * mask_expanded).sum() / mask_sum;

    // Compute opacity penalty
    auto ones = Tensor::full({H, W}, 1.0f, Device::CUDA);
    auto inverted_mask = ones - mask_2d;
    auto penalty_weight_map = inverted_mask.pow(POWER);
    auto penalty = (alpha * penalty_weight_map).mean() * WEIGHT;

    // Combine (without SSIM for simplicity)
    auto total_loss = masked_l1 * (1.0f - LAMBDA_DSSIM) + penalty;

    float loss_val = total_loss.item<float>();
    EXPECT_GT(loss_val, 0.0f);

    // Loss should be composed of photo loss + penalty
    float photo_val = masked_l1.item<float>() * (1.0f - LAMBDA_DSSIM);
    float penalty_val = penalty.item<float>();
    EXPECT_NEAR(loss_val, photo_val + penalty_val, 1e-4f);
}

// Test AlphaConsistent mode alpha loss
TEST_F(MaskLossTest, AlphaConsistentLoss) {
    constexpr size_t H = 32;
    constexpr size_t W = 32;
    constexpr float ALPHA_WEIGHT = 10.0f;

    auto alpha = Tensor::rand({H, W}, Device::CUDA);
    auto mask = create_soft_mask(H, W);

    // L1 loss between alpha and mask
    auto alpha_loss = (alpha - mask).abs().mean() * ALPHA_WEIGHT;

    float loss_val = alpha_loss.item<float>();
    EXPECT_GT(loss_val, 0.0f);
    EXPECT_LT(loss_val, ALPHA_WEIGHT); // Max L1 diff is 1.0
}

// Test SSIM map forward function returns per-pixel SSIM
TEST_F(MaskLossTest, SSIMMapForward) {
    constexpr int C = 3;
    constexpr size_t H = 64;
    constexpr size_t W = 64;

    auto img1 = Tensor::rand({1, C, H, W}, Device::CUDA);
    auto img2 = Tensor::rand({1, C, H, W}, Device::CUDA);

    // Get SSIM map with "same" padding (no cropping)
    auto result = lfs::training::kernels::ssim_forward_map(img1, img2, false);

    // Verify ssim_map has correct shape [1, C, H, W]
    EXPECT_EQ(result.ssim_map.ndim(), 4);
    EXPECT_EQ(result.ssim_map.shape()[0], 1);
    EXPECT_EQ(result.ssim_map.shape()[1], static_cast<size_t>(C));
    EXPECT_EQ(result.ssim_map.shape()[2], static_cast<size_t>(H));
    EXPECT_EQ(result.ssim_map.shape()[3], static_cast<size_t>(W));

    // Verify ssim_value is scalar
    EXPECT_EQ(result.ssim_value.numel(), 1);

    // SSIM values should be between 0 and 1
    float ssim_val = result.ssim_value.item<float>();
    EXPECT_GE(ssim_val, 0.0f);
    EXPECT_LE(ssim_val, 1.0f);
}

// Test SSIM map with identical images gives SSIM = 1
TEST_F(MaskLossTest, SSIMMapIdenticalImages) {
    constexpr int C = 3;
    constexpr size_t H = 32;
    constexpr size_t W = 32;

    auto img = Tensor::rand({1, C, H, W}, Device::CUDA);

    auto result = lfs::training::kernels::ssim_forward_map(img, img, false);

    // SSIM of identical images should be ~1.0
    float ssim_val = result.ssim_value.item<float>();
    EXPECT_NEAR(ssim_val, 1.0f, 0.01f);
}

// Test masked SSIM computation (like legacy fused_ssim_map + masking)
TEST_F(MaskLossTest, MaskedSSIMComputation) {
    constexpr int C = 3;
    constexpr size_t H = 64;
    constexpr size_t W = 64;
    constexpr float EPSILON = 1e-8f;

    auto rendered = Tensor::rand({1, C, H, W}, Device::CUDA);
    auto gt = Tensor::rand({1, C, H, W}, Device::CUDA);
    auto mask_2d = create_binary_mask(H, W, 0.5f);

    // Get SSIM map
    auto result = lfs::training::kernels::ssim_forward_map(rendered, gt, false);
    auto ssim_map_3d = result.ssim_map.squeeze(0); // [C, H, W]

    // Expand mask to [C, H, W]
    auto mask_expanded = mask_2d.unsqueeze(0).expand({C, H, W});
    auto mask_sum = mask_expanded.sum() + EPSILON;

    // Compute masked SSIM (like legacy)
    auto masked_ssim_map = ssim_map_3d * mask_expanded;
    auto masked_ssim = masked_ssim_map.sum() / mask_sum;
    auto ssim_loss = Tensor::full({}, 1.0f, Device::CUDA) - masked_ssim;

    float loss_val = ssim_loss.item<float>();
    EXPECT_GE(loss_val, 0.0f);
    EXPECT_LE(loss_val, 1.0f);

    // Masked SSIM should be different from full SSIM
    float full_ssim = result.ssim_value.item<float>();
    float masked_ssim_val = masked_ssim.item<float>();
    // They can be similar but not necessarily equal
    EXPECT_GE(masked_ssim_val, 0.0f);
    EXPECT_LE(masked_ssim_val, 1.0f);
}

// Test that masked SSIM focuses only on object regions
TEST_F(MaskLossTest, MaskedSSIMWeightsForegroundMoreThanFullImage) {
    constexpr int C = 3;
    constexpr size_t H = 32;
    constexpr size_t W = 32;
    constexpr float EPSILON = 1e-8f;

    const auto base = Tensor::zeros({1, C, H, W}, Device::CUDA);
    auto mask_2d = create_binary_mask(H, W, 0.25f); // 25% is object
    auto mask_expanded = mask_2d.unsqueeze(0).expand({C, H, W});
    auto mask_sum = mask_expanded.sum() + EPSILON;
    const auto background = Tensor::ones({1, C, H, W}, Device::CUDA) - mask_expanded.unsqueeze(0);

    const auto result = lfs::training::kernels::ssim_forward_map(base, background, false);
    auto ssim_map_3d = result.ssim_map.squeeze(0);
    auto masked_ssim_map = ssim_map_3d * mask_expanded;
    auto masked_ssim = masked_ssim_map.sum() / mask_sum;

    const float masked_value = masked_ssim.item<float>();
    const float full_value = result.ssim_value.item<float>();
    EXPECT_GE(masked_value, 0.0f);
    EXPECT_LE(masked_value, 1.0f);
    EXPECT_GT(masked_value, full_value);
}

// Test full masked loss computation (L1 + SSIM)
TEST_F(MaskLossTest, FullMaskedLossComputation) {
    constexpr int C = 3;
    constexpr size_t H = 64;
    constexpr size_t W = 64;
    constexpr float EPSILON = 1e-8f;
    constexpr float LAMBDA_DSSIM = 0.2f;

    auto rendered = Tensor::rand({C, H, W}, Device::CUDA);
    auto gt = Tensor::rand({C, H, W}, Device::CUDA);
    auto mask_2d = create_binary_mask(H, W, 0.5f);

    auto mask_expanded = mask_2d.unsqueeze(0).expand({C, H, W});
    auto mask_sum = mask_expanded.sum() + EPSILON;

    // Masked L1
    auto l1_diff = (rendered - gt).abs();
    auto masked_l1 = (l1_diff * mask_expanded).sum() / mask_sum;

    // Masked SSIM
    auto rendered_4d = rendered.unsqueeze(0);
    auto gt_4d = gt.unsqueeze(0);
    auto ssim_result = lfs::training::kernels::ssim_forward_map(rendered_4d, gt_4d, false);
    auto ssim_map_3d = ssim_result.ssim_map.squeeze(0);
    auto masked_ssim_map = ssim_map_3d * mask_expanded;
    auto masked_ssim = masked_ssim_map.sum() / mask_sum;
    auto ssim_loss = Tensor::full({}, 1.0f, Device::CUDA) - masked_ssim;

    // Combined loss
    auto combined_loss = masked_l1 * (1.0f - LAMBDA_DSSIM) + ssim_loss * LAMBDA_DSSIM;

    float loss_val = combined_loss.item<float>();
    EXPECT_GT(loss_val, 0.0f);
    EXPECT_LT(loss_val, 2.0f); // Reasonable bound

    // Verify components add up correctly
    float l1_val = masked_l1.item<float>() * (1.0f - LAMBDA_DSSIM);
    float ssim_val = ssim_loss.item<float>() * LAMBDA_DSSIM;
    EXPECT_NEAR(loss_val, l1_val + ssim_val, 1e-4f);
}

// Verify analytical gradient matches finite differences
TEST_F(MaskLossTest, MaskedSSIMGradientNumerical) {
    constexpr int C = 3, H = 16, W = 16;
    constexpr float EPSILON = 1e-8f, DELTA = 1e-3f, GRAD_TOL = 5e-2f;

    const auto rendered_cpu = Tensor::rand({1, C, H, W}, Device::CPU) * 0.5f + 0.25f;
    const auto gt_cpu = Tensor::rand({1, C, H, W}, Device::CPU) * 0.5f + 0.25f;
    const auto rendered = rendered_cpu.to(Device::CUDA);
    const auto gt = gt_cpu.to(Device::CUDA);
    const auto mask_4d = create_soft_mask(H, W).unsqueeze(0).unsqueeze(0).expand({1, C, H, W});
    const auto mask_sum = mask_4d.sum() + EPSILON;
    const float mask_sum_val = mask_sum.item<float>();

    auto compute_loss = [&](const Tensor& img) {
        const auto result = lfs::training::kernels::ssim_forward_map(img, gt, false);
        const auto masked_ssim = (result.ssim_map * mask_4d).sum() / mask_sum;
        return (Tensor::full({}, 1.0f, Device::CUDA) - masked_ssim).item<float>();
    };

    const auto result = lfs::training::kernels::ssim_forward_map(rendered, gt, false);
    const auto dL_dmap = mask_4d * (-1.0f / mask_sum_val);
    const auto analytical_cpu = lfs::training::kernels::ssim_backward_with_grad_map(result.ctx, dL_dmap).to(Device::CPU);

    float max_rel_error = 0.0f;
    int num_checked = 0;
    const float* const rendered_data = rendered_cpu.ptr<float>();
    const float* const analytical_data = analytical_cpu.ptr<float>();

    for (int c = 0; c < C; ++c) {
        for (int h = 6; h < H - 6; h += 3) {
            for (int w = 6; w < W - 6; w += 3) {
                const size_t idx = static_cast<size_t>(c * H * W + h * W + w);
                auto plus_cpu = rendered_cpu.clone();
                auto minus_cpu = rendered_cpu.clone();
                plus_cpu.ptr<float>()[idx] = rendered_data[idx] + DELTA;
                minus_cpu.ptr<float>()[idx] = rendered_data[idx] - DELTA;

                const float numerical = (compute_loss(plus_cpu.to(Device::CUDA)) -
                                         compute_loss(minus_cpu.to(Device::CUDA))) /
                                        (2.0f * DELTA);
                const float analytical = analytical_data[idx];
                const float denom = std::max(std::abs(numerical), std::abs(analytical));
                if (denom > 1e-5f) {
                    max_rel_error = std::max(max_rel_error, std::abs(numerical - analytical) / denom);
                }
                ++num_checked;
            }
        }
    }

    EXPECT_GT(num_checked, 0);
    EXPECT_LT(max_rel_error, GRAD_TOL) << "Max relative error: " << max_rel_error;
}

// Verify per-pixel grad_map produces different results than scalar gradient
TEST_F(MaskLossTest, PerPixelGradMapVsScalarGradient) {
    constexpr int C = 3, H = 32, W = 32;
    constexpr float EPSILON = 1e-8f;

    const auto rendered = Tensor::rand({1, C, H, W}, Device::CUDA);
    const auto gt = Tensor::rand({1, C, H, W}, Device::CUDA);

    auto mask_cpu = Tensor::zeros({H, W}, Device::CPU);
    for (int h = 0; h < H / 2; ++h)
        for (int w = 0; w < W; ++w)
            mask_cpu.ptr<float>()[h * W + w] = 1.0f;

    const auto mask_4d = mask_cpu.to(Device::CUDA).unsqueeze(0).unsqueeze(0).expand({1, C, H, W});
    const float mask_sum_val = (mask_4d.sum() + EPSILON).item<float>();
    const auto result = lfs::training::kernels::ssim_forward_map(rendered, gt, false);

    // Scalar gradient (wrong for masked case)
    const auto grad_scalar = lfs::training::kernels::ssim_backward(result.ctx, -1.0f / mask_sum_val) * mask_4d;
    // Per-pixel gradient (correct)
    const auto dL_dmap = mask_4d * (-1.0f / mask_sum_val);
    const auto grad_perpixel = lfs::training::kernels::ssim_backward_with_grad_map(result.ctx, dL_dmap);

    const float scalar_sum = grad_scalar.abs().sum().item<float>();
    const float perpixel_sum = grad_perpixel.abs().sum().item<float>();
    const float ratio = perpixel_sum / (scalar_sum + EPSILON);

    // Per-pixel should be ~numel times larger (scalar divides by numel internally)
    const float numel = static_cast<float>(rendered.numel());
    EXPECT_GT(ratio, numel * 0.5f);
    EXPECT_LT(ratio, numel * 2.0f);
}

namespace lfs::training {
    struct TrainerMaskSupervisionTestAccess {
        static auto loss(Trainer& trainer, const Tensor& image, const Tensor& target,
                         const Tensor& mask, const param::OptimizationParameters& params,
                         const Tensor& raw = {}, const Tensor& structure = {},
                         const Tensor& alpha = {}, const Tensor& roi = {},
                         CalibrationCorrection* fit = nullptr,
                         const FaceWeights& face = {}, const int iteration = 0) {
            return trainer.compute_photometric_loss_with_mask(
                image, target, mask, roi, alpha, params, raw, structure, iteration, fit, face);
        }

        static auto report(Trainer& trainer, const Tensor& image, const Tensor& target,
                           const Tensor& mask, const Tensor& region,
                           const param::OptimizationParameters& params, const Tensor& raw,
                           const Tensor& mask_regularization_loss = {}) {
            return trainer.report_region_image_loss(
                image, raw, target, mask, region, {}, params, 0, mask_regularization_loss);
        }

        static void flush_empty_ignore_mask_warning(Trainer& trainer) {
            trainer.flush_empty_ignore_mask_warning();
        }
    };
} // namespace lfs::training

class TrainerMaskSupervisionTest : public ::testing::TestWithParam<int> {
protected:
    Scene scene;
    std::unique_ptr<lfs::training::Trainer> trainer;
    param::OptimizationParameters params;
    Tensor image, target, raw;
    std::vector<std::string> warnings;
    LogHandlerToken handler{};

    void SetUp() override {
        const auto group = scene.addCameraGroup("Training", scene.addGroup("Cameras"), 1);
        scene.addCamera("camera.png", group, std::make_shared<Camera>(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 32.0f, 32.0f, 16.0f, 16.0f, Tensor{}, Tensor{}, CameraModelType::PINHOLE, "camera.png", std::filesystem::path{}, std::filesystem::path{}, 32, 32, 0));
        trainer = std::make_unique<lfs::training::Trainer>(scene);
        params.mask_mode = param::MaskMode::Ignore;
        params.lambda_dssim = GetParam() == 0 ? 0.0f : 0.2f;
        image = Tensor::full({3, 32, 32}, 0.4f, Device::CUDA);
        target = Tensor::full({3, 32, 32}, 0.7f, Device::CUDA);
        if (GetParam() == 2)
            raw = image.clone();
        handler = Logger::get().add_log_handler([this](LogLevel level, const auto&, std::string_view message) {
            if (level == LogLevel::Warn && message.find("no photometric supervision") != std::string_view::npos)
                warnings.emplace_back(message);
        });
    }
    void TearDown() override {
        Logger::get().remove_log_handler(handler);
    }
    auto loss(const Tensor& mask, const Tensor& structure = {}) {
        return lfs::training::TrainerMaskSupervisionTestAccess::loss(
            *trainer, image, target, mask, params, raw, structure);
    }
};

TEST_P(TrainerMaskSupervisionTest, EmptyIgnoreMaskWarnsOnceAndKeepsZeroGradient) {
    const auto mask = Tensor::zeros({32, 32}, Device::CUDA);
    for (int i = 0; i < 3; ++i) {
        const auto result = loss(mask);
        ASSERT_TRUE(result);
        EXPECT_EQ(result->loss.item<float>(), 0.0f);
        EXPECT_EQ(result->grad_corrected.abs().max().item<float>(), 0.0f);
    }
    ASSERT_EQ(warnings.size(), 1u);
    EXPECT_NE(warnings.front().find("threshold"), std::string::npos);
    EXPECT_NE(warnings.front().find("inversion"), std::string::npos);
}

TEST_P(TrainerMaskSupervisionTest, EmptyIgnoreMaskWithStructureWeightWarns) {
    params.thin_structure_weight = 2.0f;
    ASSERT_TRUE(loss(Tensor::zeros({32, 32}, Device::CUDA), Tensor::ones({32, 32}, Device::CUDA)));
    EXPECT_EQ(warnings.size(), 1u);
}

TEST_P(TrainerMaskSupervisionTest, IsolatedLaterEmptyIgnoreMaskWarnsOnTerminalFlush) {
    // Enable thin_structure_weight with a valid structure tensor so denominator reduction stays on device
    // (sticky flag path) rather than falling back to the immediate host-side warning check.
    params.thin_structure_weight = 2.0f;
    const auto structure = Tensor::ones({32, 32}, Device::CUDA);
    ASSERT_TRUE(lfs::training::TrainerMaskSupervisionTestAccess::loss(
        *trainer, image, target, Tensor::ones({32, 32}, Device::CUDA), params, raw, structure, {}, {}, nullptr, {}, 0));
    EXPECT_TRUE(warnings.empty());
    ASSERT_TRUE(lfs::training::TrainerMaskSupervisionTestAccess::loss(
        *trainer, image, target, Tensor::zeros({32, 32}, Device::CUDA), params, raw, structure, {}, {}, nullptr, {}, 10));
    // Warning must stay deferred on GPU until terminal flush runs (no per-step host sync).
    EXPECT_TRUE(warnings.empty());
    lfs::training::TrainerMaskSupervisionTestAccess::flush_empty_ignore_mask_warning(*trainer);
    ASSERT_EQ(warnings.size(), 1u);
    // Repeated terminal flush stays idempotent (warns once).
    lfs::training::TrainerMaskSupervisionTestAccess::flush_empty_ignore_mask_warning(*trainer);
    EXPECT_EQ(warnings.size(), 1u);
}

TEST_P(TrainerMaskSupervisionTest, UsableMasksKeepReferenceLossAndGradientWithoutWarning) {
    for (const float coverage : {1.0f, 0.5f}) {
        auto mask = Tensor::ones({32, 32}, Device::CUDA);
        if (coverage < 1.0f)
            mask.slice(0, 0, 16).fill_(0.0f);
        Tensor reference_loss, reference_gradient;
        // The unchanged kernel path is the reference for the trainer diagnostic.
        lfs::training::kernels::MaskedFusedL1SSIMWorkspace fused;
        lfs::training::kernels::MaskedDecoupledFusedL1SSIMWorkspace decoupled;
        if (raw.is_valid()) {
            auto [value, context] = lfs::training::kernels::masked_decoupled_fused_l1_ssim_forward(
                image, raw, target, mask, params.lambda_dssim, decoupled);
            reference_loss = value;
            reference_gradient = lfs::training::kernels::masked_decoupled_fused_l1_ssim_backward(context, decoupled).grad_corrected;
        } else {
            auto [value, context] = lfs::training::kernels::masked_fused_l1_ssim_forward(
                image, target, mask, params.lambda_dssim, fused);
            reference_loss = value;
            reference_gradient = lfs::training::kernels::masked_fused_l1_ssim_backward(context, fused);
        }
        const auto result = loss(mask);
        ASSERT_TRUE(result);
        EXPECT_EQ(result->loss.item<float>(), reference_loss.item<float>());
        EXPECT_EQ(result->grad_corrected.cpu().to_vector(), reference_gradient.cpu().to_vector());
    }
    EXPECT_TRUE(warnings.empty());
}

TEST_P(TrainerMaskSupervisionTest, OtherModesAndMissingMasksDoNotWarn) {
    const auto mask = Tensor::zeros({32, 32}, Device::CUDA);
    ASSERT_TRUE(loss({}));
    for (const auto mode : {param::MaskMode::None, param::MaskMode::Segment,
                            param::MaskMode::SegmentAndIgnore, param::MaskMode::AlphaConsistent}) {
        params.mask_mode = mode;
        ASSERT_TRUE(loss(mask));
    }
    EXPECT_TRUE(warnings.empty());
}

TEST_P(TrainerMaskSupervisionTest, MixedEmptyAndUsableViewsRemainAccepted) {
    ASSERT_TRUE(loss(Tensor::zeros({32, 32}, Device::CUDA)));
    const auto result = loss(Tensor::ones({32, 32}, Device::CUDA));
    ASSERT_TRUE(result);
    EXPECT_GT(result->loss.item<float>(), 0.0f);
    EXPECT_EQ(warnings.size(), 1u);
}

TEST_P(TrainerMaskSupervisionTest, MeasureWarmLossUpdates) {
    if (!std::getenv("LFS_MASK_TIMING"))
        GTEST_SKIP() << "Set LFS_MASK_TIMING for a locked before/after timing run";
    const auto mask = Tensor::ones({32, 32}, Device::CUDA);
    for (int i = 0; i < 100; ++i)
        ASSERT_TRUE(loss(mask));
    for (int repeat = 0; repeat < 5; ++repeat) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 1000; ++i)
            ASSERT_TRUE(loss(mask));
        static_cast<void>(image.sum().item<float>());
        const auto us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        std::cout << "mask_loss_update_us=" << us / 1000 << '\n';
    }
}

INSTANTIATE_TEST_SUITE_P(LossBranches, TrainerMaskSupervisionTest, ::testing::Values(0, 1, 2));

TEST_P(TrainerMaskSupervisionTest, FullRegionRetainsMaskPenaltiesWithoutChangingGradients) {
    target = image.clone();
    params.mask_opacity_penalty_weight = 10.0f;
    params.mask_opacity_penalty_power = 2.0f;
    const auto alpha = Tensor::full({32, 32}, 0.5f, Device::CUDA);
    const auto region = Tensor::ones({32, 32}, Device::CUDA);
    for (const auto mode : {param::MaskMode::Segment, param::MaskMode::SegmentAndIgnore,
                            param::MaskMode::AlphaConsistent}) {
        SCOPED_TRACE(static_cast<int>(mode));
        params.mask_mode = mode;
        auto mask = Tensor::ones({32, 32}, Device::CUDA);
        if (mode != param::MaskMode::AlphaConsistent)
            mask.slice(0, 16, 32).fill_(mode == param::MaskMode::Segment ? 0.0f : 0.75f);
        const auto result = lfs::training::TrainerMaskSupervisionTestAccess::loss(
            *trainer, image, target, mask, params, raw, {}, alpha, region);
        ASSERT_TRUE(result);
        ASSERT_TRUE(result->mask_regularization_loss.is_valid());
        const float expected_penalty = mode == param::MaskMode::AlphaConsistent ? 5.0f : 2.5f;
        EXPECT_NEAR(result->mask_regularization_loss.item<float>(), expected_penalty, 1e-6f);
        const auto rgb_gradient = result->grad_corrected.clone();
        const auto alpha_gradient = result->grad_alpha.clone();
        EXPECT_GT(alpha_gradient.abs().max().item<float>(), 0.0f);
        const auto report = lfs::training::TrainerMaskSupervisionTestAccess::report(
            *trainer, image, target, mask, region, params, raw, result->mask_regularization_loss);
        EXPECT_NEAR(report.item<float>(), result->loss.item<float>(), 1e-5f);
        EXPECT_NEAR(report.item<float>(), expected_penalty, 1e-5f);
        EXPECT_EQ(result->grad_corrected.cpu().to_vector(), rgb_gradient.cpu().to_vector());
        EXPECT_EQ(result->grad_alpha.cpu().to_vector(), alpha_gradient.cpu().to_vector());
    }
}

TEST_P(TrainerMaskSupervisionTest, PartialRegionRetainsTrainingWeightedMaskPenalty) {
    params.mask_mode = param::MaskMode::Segment;
    params.mask_opacity_penalty_weight = 10.0f;
    params.mask_opacity_penalty_power = 2.0f;
    const auto alpha = Tensor::full({32, 32}, 0.5f, Device::CUDA);
    auto mask = Tensor::ones({32, 32}, Device::CUDA);
    mask.slice(0, 16, 32).fill_(0.0f);
    auto region = Tensor::ones({32, 32}, Device::CUDA);
    region.slice(0, 16, 32).fill_(0.0f);
    auto training_weight = Tensor::ones({32, 32}, Device::CUDA);
    training_weight.slice(0, 16, 32).fill_(0.25f);
    const auto result = lfs::training::TrainerMaskSupervisionTestAccess::loss(
        *trainer, image, target, mask, params, raw, {}, alpha, training_weight);
    ASSERT_TRUE(result);
    EXPECT_NEAR(result->mask_regularization_loss.item<float>(), 0.625f, 1e-6f);
    const auto image_only = lfs::training::TrainerMaskSupervisionTestAccess::report(
        *trainer, image, target, mask, region, params, raw);
    const float image_value = image_only.item<float>();
    const auto report = lfs::training::TrainerMaskSupervisionTestAccess::report(
        *trainer, image, target, mask, region, params, raw, result->mask_regularization_loss);
    EXPECT_NEAR(report.item<float>(), image_value + 0.625f, 1e-5f);
}

TEST_P(TrainerMaskSupervisionTest, RegionReportWithoutMaskPenaltyKeepsImageLoss) {
    const auto mask = Tensor::ones({32, 32}, Device::CUDA);
    const auto region = Tensor::ones({32, 32}, Device::CUDA);
    const auto result = loss(mask);
    ASSERT_TRUE(result);
    EXPECT_FALSE(result->mask_regularization_loss.is_valid());
    const auto report = lfs::training::TrainerMaskSupervisionTestAccess::report(
        *trainer, image, target, mask, region, params, raw, result->mask_regularization_loss);
    EXPECT_NEAR(report.item<float>(), result->loss.item<float>(), 1e-5f);
}

TEST_P(TrainerMaskSupervisionTest, AlphaConsistencyWithoutTrainingRoiStillKeepsPenalty) {
    params.mask_mode = param::MaskMode::AlphaConsistent;
    target = image.clone();
    const auto mask = Tensor::ones({32, 32}, Device::CUDA);
    const auto alpha = Tensor::full({32, 32}, 0.5f, Device::CUDA);
    const auto region = Tensor::ones({32, 32}, Device::CUDA);
    // --cropbox-loss-weight 1 disables ROI weighting for training, but not ROI reporting.
    const auto result = lfs::training::TrainerMaskSupervisionTestAccess::loss(
        *trainer, image, target, mask, params, raw, {}, alpha);
    ASSERT_TRUE(result);
    ASSERT_TRUE(result->mask_regularization_loss.is_valid());
    const auto report = lfs::training::TrainerMaskSupervisionTestAccess::report(
        *trainer, image, target, mask, region, params, raw, result->mask_regularization_loss);
    EXPECT_NEAR(report.item<float>(), 5.0f, 1e-5f);
    EXPECT_NEAR(report.item<float>(), result->loss.item<float>(), 1e-5f);
}

TEST_P(TrainerMaskSupervisionTest, CalibrationValidityIsolatesOffEdgeSupervisionAndNeighbors) {
    constexpr int H = 32, W = 32;
    constexpr int kValidCols = 28; // +4 px shift leaves columns [28, 32) outside the photograph.
    lfs::training::CalibrationCorrection corr(1);
    std::vector<float> field(162, 0.0f);
    for (int i = 0; i < 81; ++i)
        field[2 * i] = 4.0f;
    corr.field() = Tensor::from_vector(field, corr.field().shape(), Device::CUDA);

    // Nonconstant corrected vs raw images across the warp boundary.
    std::vector<float> corr_vec(3 * H * W), raw_vec(3 * H * W), photo_vec(3 * H * W);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const size_t idx = static_cast<size_t>((c * H + y) * W + x);
                corr_vec[idx] = 0.25f + 0.35f * (static_cast<float>(x) / W) + 0.15f * (static_cast<float>(y) / H) + 0.05f * c;
                raw_vec[idx] = 0.15f + 0.45f * (static_cast<float>(y) / H) + 0.10f * (static_cast<float>(x) / W) + 0.04f * c;
                photo_vec[idx] = 0.50f + 0.20f * std::sin(0.3f * x + 0.2f * y + c);
            }
    const auto corr_a = Tensor::from_vector(corr_vec, {3, H, W}, Device::CUDA);
    const auto raw_a = Tensor::from_vector(raw_vec, {3, H, W}, Device::CUDA);
    const auto photo = Tensor::from_vector(photo_vec, {3, H, W}, Device::CUDA);

    // Wildly perturb only off-edge columns [kValidCols, W) in corrected and raw images.
    auto corr_b = corr_a.clone();
    auto raw_b = raw_a.clone();
    corr_b.slice(2, kValidCols, W).fill_(0.98f);
    raw_b.slice(2, kValidCols, W).fill_(0.02f);

    params.mask_opacity_penalty_weight = 10.0f;
    params.mask_opacity_penalty_power = 2.0f;
    params.gradient_loss_weight = 0.2f;
    const auto alpha = Tensor::full({H, W}, 0.6f, Device::CUDA);

    for (const auto mode : {param::MaskMode::None, param::MaskMode::Ignore, param::MaskMode::Segment,
                            param::MaskMode::SegmentAndIgnore, param::MaskMode::AlphaConsistent}) {
        for (const bool split_view : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "mode=" << static_cast<int>(mode) << " split=" << split_view);
            params.mask_mode = mode;

            const bool use_mask = (mode != param::MaskMode::None);
            Tensor src_mask;
            if (use_mask) {
                src_mask = Tensor::ones({H, W}, Device::CUDA);
                src_mask.slice(0, H / 2, H).fill_(mode == param::MaskMode::SegmentAndIgnore ? 0.75f : 0.0f);
            }

            lfs::training::FaceWeights face;
            if (split_view) {
                face.measure = Tensor::full({H, W}, 0.5f, Device::CUDA);
                face.validity = Tensor::ones({H, W}, Device::CUDA);
            }

            struct EvalSnapshot {
                float loss = 0.0f;
                float mask_reg_loss = 0.0f;
                bool has_mask_reg = false;
                std::vector<float> grad_corrected;
                std::vector<float> grad_alpha;
                std::vector<float> grad_raw;
                float raw_res_loss = 0.0f;
                std::vector<float> raw_res_grad;
                float haar_loss = 0.0f;
                std::vector<float> haar_grad;
                std::vector<float> contrast_err;
                Tensor roi;
            };

            auto evaluate = [&](const Tensor& c_img, const Tensor& r_img) -> EvalSnapshot {
                // Deep-snapshot every workspace-backed output immediately so the second call cannot
                // alias or overwrite the first call's tensors.
                Tensor warped_mask = src_mask;
                Tensor structure, edge;
                const auto warped_target = corr.warp(0, 1000.0f, 1000.0f, 0, 0, photo, c_img, warped_mask, structure, edge);
                Tensor roi = (use_mask || split_view) ? corr.validity().to(DataType::Float32) : corr.validity();
                const Tensor raw_in = raw.is_valid() ? r_img : Tensor{};
                auto res = lfs::training::TrainerMaskSupervisionTestAccess::loss(
                    *trainer, c_img, warped_target, warped_mask, params, raw_in, {}, alpha, roi,
                    nullptr, face, lfs::training::kernels::GRADIENT_LOSS_START_STEP);
                EXPECT_TRUE(res) << (res ? "" : res.error());

                EvalSnapshot snap;
                snap.loss = res->loss.item<float>();
                snap.has_mask_reg = res->mask_regularization_loss.is_valid();
                if (snap.has_mask_reg)
                    snap.mask_reg_loss = res->mask_regularization_loss.item<float>();
                snap.grad_corrected = res->grad_corrected.cpu().to_vector();
                if (res->grad_alpha.is_valid())
                    snap.grad_alpha = res->grad_alpha.cpu().to_vector();
                if (res->raw_gradient) {
                    auto raw_g = Tensor::zeros({3, H, W}, Device::CUDA);
                    lfs::training::kernels::accumulate_decoupled_raw_gradient(*res->raw_gradient, raw_g);
                    snap.grad_raw = raw_g.cpu().to_vector();
                }
                if (res->raw_residual) {
                    lfs::training::kernels::GradientResidualWorkspace res_ws;
                    auto rg = Tensor::zeros({3, H, W}, Device::CUDA);
                    const auto rl = lfs::training::kernels::gradient_residual_loss_gradient(
                        res->raw_residual->raw, res->raw_residual->target,
                        res->raw_residual->pixel_weight, rg, params.gradient_loss_weight,
                        res_ws, res->raw_residual->measure);
                    snap.raw_res_loss = rl.item<float>();
                    snap.raw_res_grad = rg.cpu().to_vector();
                }

                // Exercise neighborhood kernels (Haar + contrast deficit) with the production
                // photometric_pixel_weight returned by compute_photometric_loss_with_mask.
                const Tensor hood_mask = res->photometric_pixel_weight;
                EXPECT_TRUE(hood_mask.is_valid());
                lfs::training::kernels::GradientResidualWorkspace gr_ws;
                auto hgrad = Tensor::zeros({3, H, W}, Device::CUDA);
                const auto hloss = lfs::training::kernels::haar_detail_loss_gradient(
                    r_img, warped_target, hood_mask, hgrad, 1.5f, gr_ws,
                    split_view ? face.measure : Tensor{});
                snap.haar_loss = hloss.item<float>();
                snap.haar_grad = hgrad.cpu().to_vector();

                auto cerr = Tensor::zeros({H, W}, Device::CUDA);
                lfs::training::kernels::add_contrast_deficit_error_map(c_img, warped_target, &hood_mask, cerr, 0.5f);
                snap.contrast_err = cerr.cpu().to_vector();
                snap.roi = roi.clone();
                return snap;
            };

            const EvalSnapshot snap_a = evaluate(corr_a, raw_a);
            const EvalSnapshot snap_b = evaluate(corr_b, raw_b);

            // Perturbing off-edge samples must not change loss or any valid interior pixel gradient.
            EXPECT_NEAR(snap_a.loss, snap_b.loss, 1e-6f);
            for (int c = 0; c < 3; ++c) {
                for (int y = 0; y < H; ++y) {
                    for (int x = 0; x < W; ++x) {
                        const size_t idx = static_cast<size_t>((c * H + y) * W + x);
                        if (x >= kValidCols) {
                            EXPECT_EQ(snap_a.grad_corrected[idx], 0.0f);
                            EXPECT_EQ(snap_b.grad_corrected[idx], 0.0f);
                            EXPECT_EQ(snap_a.haar_grad[idx], 0.0f);
                            EXPECT_EQ(snap_b.haar_grad[idx], 0.0f);
                            if (!snap_a.grad_raw.empty()) {
                                EXPECT_EQ(snap_a.grad_raw[idx], 0.0f);
                                EXPECT_EQ(snap_b.grad_raw[idx], 0.0f);
                            }
                            if (!snap_a.raw_res_grad.empty()) {
                                EXPECT_EQ(snap_a.raw_res_grad[idx], 0.0f);
                                EXPECT_EQ(snap_b.raw_res_grad[idx], 0.0f);
                            }
                        } else {
                            EXPECT_NEAR(snap_a.grad_corrected[idx], snap_b.grad_corrected[idx], 1e-6f)
                                << "neighbor seam leak at (" << x << "," << y << ") c=" << c;
                            EXPECT_NEAR(snap_a.haar_grad[idx], snap_b.haar_grad[idx], 1e-6f)
                                << "haar seam leak at (" << x << "," << y << ") c=" << c;
                            if (!snap_a.grad_raw.empty()) {
                                EXPECT_NEAR(snap_a.grad_raw[idx], snap_b.grad_raw[idx], 1e-6f)
                                    << "raw ssim seam leak at (" << x << "," << y << ") c=" << c;
                            }
                            if (!snap_a.raw_res_grad.empty()) {
                                EXPECT_NEAR(snap_a.raw_res_grad[idx], snap_b.raw_res_grad[idx], 1e-6f)
                                    << "gradient residual seam leak at (" << x << "," << y << ") c=" << c;
                            }
                        }
                    }
                }
            }
            EXPECT_NEAR(snap_a.haar_loss, snap_b.haar_loss, 1e-6f);
            if (!snap_a.raw_res_grad.empty())
                EXPECT_NEAR(snap_a.raw_res_loss, snap_b.raw_res_loss, 1e-6f);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const size_t idx = static_cast<size_t>(y * W + x);
                    if (x >= kValidCols) {
                        EXPECT_EQ(snap_a.contrast_err[idx], 0.0f);
                        EXPECT_EQ(snap_b.contrast_err[idx], 0.0f);
                    } else {
                        EXPECT_NEAR(snap_a.contrast_err[idx], snap_b.contrast_err[idx], 1e-6f);
                    }
                }
            }

            if (use_mask && mode != param::MaskMode::Ignore) {
                ASSERT_EQ(snap_a.grad_alpha.size(), static_cast<size_t>(H * W));
                ASSERT_TRUE(snap_a.has_mask_reg);
                const float roi_scale = split_view ? 0.5f : 1.0f;
                const float inv_n = 1.0f / static_cast<float>(H * W);
                double expected_loss_sum = 0.0;
                for (int y = 0; y < H; ++y) {
                    for (int x = 0; x < W; ++x) {
                        const size_t idx = static_cast<size_t>(y * W + x);
                        EXPECT_EQ(snap_a.grad_alpha[idx], snap_b.grad_alpha[idx]);
                        if (x >= kValidCols) {
                            EXPECT_EQ(snap_a.grad_alpha[idx], 0.0f) << "off-edge alpha leak at (" << x << "," << y << ")";
                            continue;
                        }
                        const bool bottom_half = (y >= H / 2);
                        if (mode == param::MaskMode::AlphaConsistent) {
                            const float expected_g = (bottom_half ? 1.0f : -1.0f) * roi_scale * 10.0f * inv_n;
                            EXPECT_NEAR(snap_a.grad_alpha[idx], expected_g, 1e-6f);
                            expected_loss_sum += (bottom_half ? 0.6 : 0.4) * roi_scale * 10.0;
                        } else {
                            const float expected_g = bottom_half ? (roi_scale * 10.0f * inv_n) : 0.0f;
                            EXPECT_NEAR(snap_a.grad_alpha[idx], expected_g, 1e-6f);
                            if (bottom_half)
                                expected_loss_sum += 0.6 * roi_scale * 10.0;
                        }
                    }
                }
                EXPECT_NEAR(snap_a.mask_reg_loss, static_cast<float>(expected_loss_sum * inv_n), 1e-5f);
            }

            // SfM ray routing with warp-valid support must isolate both open-sky carving (-2.0)
            // and additive foreground sealing (-1.0) off the warped photo edge.
            if (!split_view && mode == param::MaskMode::None) {
                for (const float label_val : {-2.0f, -1.0f}) {
                    const auto labels = Tensor::full({H, W}, label_val, Device::CUDA);
                    auto rgb_g = Tensor::ones({3, H, W}, Device::CUDA);
                    auto alpha_g = Tensor::zeros({H, W}, Device::CUDA);
                    auto ray_err = Tensor::zeros({H, W}, Device::CUDA);
                    const auto support_f32 = snap_a.roi.to(DataType::Float32);
                    lfs::training::kernels::launch_sfm_ray_gradients(
                        labels.ptr<float>(), alpha.ptr<float>(), rgb_g.ptr<float>(),
                        alpha_g.ptr<float>(), ray_err.ptr<float>(), H * W, 1.0f,
                        nullptr, support_f32.ptr<float>(), 1.0f);
                    const auto ag_cpu = alpha_g.cpu().to_vector();
                    const auto re_cpu = ray_err.cpu().to_vector();
                    for (int y = 0; y < H; ++y)
                        for (int x = 0; x < W; ++x) {
                            const size_t idx = static_cast<size_t>(y * W + x);
                            if (x >= kValidCols) {
                                EXPECT_EQ(ag_cpu[idx], 0.0f);
                                EXPECT_EQ(re_cpu[idx], 0.0f);
                            } else if (label_val < -1.5f) {
                                EXPECT_GT(ag_cpu[idx], 0.0f);
                            } else {
                                EXPECT_LT(ag_cpu[idx], 0.0f);
                                EXPECT_GT(re_cpu[idx], 0.0f);
                            }
                        }
                }
            }
        }
    }
}

// The crop box loss report evaluates the masked L1/D-SSIM forward-only. It must equal the
// training forwards over the same pixels, plain and decoupled, with and without a fixed
// denominator, and report a normalization below one pixel when no pixel counts, which is how
// the trainer skips views that miss the box.
TEST_F(MaskLossTest, ForwardOnlyMaskedValueMatchesTheTrainingForward) {
    constexpr size_t C = 3, H = 48, W = 64;
    const auto rendered = Tensor::rand({C, H, W}, Device::CUDA);
    const auto raw = Tensor::rand({C, H, W}, Device::CUDA);
    const auto target = Tensor::rand({C, H, W}, Device::CUDA);
    const auto target_u8 = (target * 255.0f).to(DataType::UInt8);
    const auto region = create_binary_mask(H, W, 0.3f);

    for (const auto* gt : {&target, &target_u8}) {
        for (const float denominator : {0.0f, 1234.5f}) {
            SCOPED_TRACE(::testing::Message() << "u8=" << (gt == &target_u8) << " denominator=" << denominator);
            lfs::training::kernels::MaskedFusedL1SSIMWorkspace training;
            auto [training_loss, context] = lfs::training::kernels::masked_fused_l1_ssim_forward(
                rendered, *gt, region, 0.2f, training, denominator);
            lfs::training::kernels::MaskedL1SSIMValueWorkspace value;
            lfs::training::kernels::masked_fused_l1_ssim_value(rendered, {}, *gt, region, 0.2f, value, denominator);
            EXPECT_EQ(value.loss.cpu().item<float>(), training_loss.cpu().item<float>());
            EXPECT_EQ(value.mask_sum.cpu().item<float>(), context.mask_sum_value);

            lfs::training::kernels::MaskedDecoupledFusedL1SSIMWorkspace decoupled;
            auto [decoupled_loss, decoupled_context] = lfs::training::kernels::masked_decoupled_fused_l1_ssim_forward(
                rendered, raw, *gt, region, 0.2f, decoupled, denominator);
            lfs::training::kernels::masked_fused_l1_ssim_value(rendered, raw, *gt, region, 0.2f, value, denominator);
            EXPECT_EQ(value.loss.cpu().item<float>(), decoupled_loss.cpu().item<float>());
        }
    }

    lfs::training::kernels::MaskedL1SSIMValueWorkspace empty;
    lfs::training::kernels::masked_fused_l1_ssim_value(rendered, {}, target, Tensor::zeros({H, W}, Device::CUDA),
                                                       0.2f, empty);
    EXPECT_LT(empty.mask_sum.cpu().item<float>(), 1.0f);
}

TEST_P(TrainerMaskSupervisionTest, NormalPixelWeightPropagatesRoiMasksAlphaConsistentAndErodesIgnoreHalo) {
    // Enable normal/depth terms cleanly through opt_params.
    params.use_depth_loss = true;
    params.depth_loss_weight = 0.1f;

    // 1) MaskMode::None with a UInt8 ROI (e.g., native fisheye lens validity) must propagate
    //    into normal_pixel_weight as Float32 rather than dropping to empty/nullptr.
    {
        params.mask_mode = param::MaskMode::None;
        std::vector<uint8_t> roi_bytes(32 * 32, 1u);
        for (int y = 0; y < 32; ++y)
            for (int x = 0; x < 6; ++x)
                roi_bytes[y * 32 + x] = 0u;
        const auto roi_u8 =
            Tensor::from_blob(roi_bytes.data(), TensorShape({32, 32}), Device::CPU, DataType::UInt8).cuda();
        const auto res = lfs::training::TrainerMaskSupervisionTestAccess::loss(
            *trainer, image, target, Tensor{}, params, raw, {}, {}, roi_u8);
        ASSERT_TRUE(res) << res.error();
        ASSERT_TRUE(res->normal_pixel_weight.is_valid());
        EXPECT_EQ(res->normal_pixel_weight.dtype(), DataType::Float32);
        const auto nw = res->normal_pixel_weight.cpu().to_vector();
        EXPECT_FLOAT_EQ(nw[16 * 32 + 2], 0.0f);
        EXPECT_FLOAT_EQ(nw[16 * 32 + 16], 1.0f);
    }

    // 2) MaskMode::AlphaConsistent must still mask normal_pixel_weight where alpha target is 0.
    {
        params.mask_mode = param::MaskMode::AlphaConsistent;
        std::vector<uint8_t> mask_bytes(32 * 32, 1u);
        for (int y = 0; y < 16; ++y)
            for (int x = 0; x < 32; ++x)
                mask_bytes[y * 32 + x] = 0u;
        const auto mask_u8 =
            Tensor::from_blob(mask_bytes.data(), TensorShape({32, 32}), Device::CPU, DataType::UInt8).cuda();
        const auto alpha = Tensor::full({32, 32}, 0.5f, Device::CUDA);
        const auto res = lfs::training::TrainerMaskSupervisionTestAccess::loss(
            *trainer, image, target, mask_u8, params, raw, {}, alpha);
        ASSERT_TRUE(res) << res.error();
        ASSERT_TRUE(res->normal_pixel_weight.is_valid());
        EXPECT_EQ(res->normal_pixel_weight.dtype(), DataType::Float32);
        const auto nw = res->normal_pixel_weight.cpu().to_vector();
        EXPECT_FLOAT_EQ(nw[4 * 32 + 16], 0.0f);
        EXPECT_FLOAT_EQ(nw[24 * 32 + 16], 1.0f);
    }

    // 3) MaskMode::Ignore on >= 128px frames erodes the ignore boundary in normal_pixel_weight
    //    (guarding against patch-based normal prior bleed) without eroding image borders or
    //    photometric_pixel_weight.
    {
        constexpr int H = 160, W = 160;
        params.mask_mode = param::MaskMode::Ignore;
        const auto big_img = Tensor::full({3, H, W}, 0.4f, Device::CUDA);
        const auto big_tgt = Tensor::full({3, H, W}, 0.7f, Device::CUDA);
        const auto big_raw = raw.is_valid() ? big_img.clone() : Tensor{};
        std::vector<uint8_t> mask_bytes(H * W, 1u);
        for (int y = 70; y < 90; ++y)
            for (int x = 70; x < 90; ++x)
                mask_bytes[y * W + x] = 0u;
        const auto mask_u8 =
            Tensor::from_blob(mask_bytes.data(), TensorShape({H, W}), Device::CPU, DataType::UInt8).cuda();
        const auto res = lfs::training::TrainerMaskSupervisionTestAccess::loss(
            *trainer, big_img, big_tgt, mask_u8, params, big_raw);
        ASSERT_TRUE(res) << res.error();
        ASSERT_TRUE(res->normal_pixel_weight.is_valid());
        ASSERT_TRUE(res->photometric_pixel_weight.is_valid());
        const auto nw = res->normal_pixel_weight.cpu().to_vector();
        const auto pw = res->photometric_pixel_weight.to(DataType::Float32).cpu().to_vector();
        // Inside masked square -> both 0.
        EXPECT_FLOAT_EQ(nw[80 * W + 80], 0.0f);
        EXPECT_FLOAT_EQ(pw[80 * W + 80], 0.0f);
        // 2 px outside masked square -> normal weight eroded to 0, photometric weight still 1.
        EXPECT_FLOAT_EQ(nw[80 * W + 68], 0.0f);
        EXPECT_FLOAT_EQ(pw[80 * W + 68], 1.0f);
        // Image borders and interior well away from the masked square remain 1.
        EXPECT_FLOAT_EQ(nw[0], 1.0f);
        EXPECT_FLOAT_EQ(nw[(H - 1) * W + (W - 1)], 1.0f);
        EXPECT_FLOAT_EQ(nw[20 * W + 20], 1.0f);
    }
}
