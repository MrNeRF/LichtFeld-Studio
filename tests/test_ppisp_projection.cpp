/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "components/ppisp.hpp"
#include "core/camera.hpp"
#include "core/tensor.hpp"
#include "lfs/kernels/ppisp.cuh"
#include "mask_policy.hpp"
#include "tensor_hardening_test_utils.hpp"

#include <cmath>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <sstream>
#include <vector>

namespace {

    using lfs::core::Device;
    using lfs::core::Tensor;
    using lfs::training::PPISP;

    class PPISPProjectionTest : public tensor_hardening::CudaTest {};

    std::vector<float> cpu_copy(const Tensor& tensor) {
        return tensor.cpu().contiguous().to_vector();
    }

    TEST_F(PPISPProjectionTest, SparseFrameClockAndRigPenaltyLeaveInactiveSlotsUntouched) {
        constexpr int n = 500;
        PPISP model(10000);
        for (int i = 0; i < n; ++i)
            model.register_frame(1000 + i, i % 2 ? 17 : 42);
        model.finalize();
        ASSERT_TRUE(model.sparse_frame_adam());
        EXPECT_DOUBLE_EQ(model.exposure_lr_scale(), 1.0);
        model.set_rig_pairs({{1000, 1001}, {1002, 1004}});
        std::vector<float> exposure(n, 0.f), color(n * 8, 0.f);
        exposure[0] = 0.4f;
        exposure[1] = -0.4f;
        exposure[2] = 0.2f;
        color[6] = 0.3f;
        color[7] = -0.3f;
        color[0] = 0.5f;
        model.exposure_params().copy_from(Tensor::from_vector(exposure, {n}, Device::CUDA));
        model.color_params().copy_from(Tensor::from_vector(color, {8 * n}, Device::CUDA));
        model.set_train_vignetting(false);
        const auto vig = cpu_copy(model.vignetting_params());
        const auto visit = [&](int uid) {
            model.reg_forward_and_backward(false, uid);
            model.optimizer_step(true);
            model.project_mean();
            model.scheduler_step();
        };
        visit(1000);
        const auto first = cpu_copy(model.exposure_params());
        const auto first_color = cpu_copy(model.color_params());
        EXPECT_NEAR(first[0], exposure[0] - 0.001f, 1.e-6f);
        EXPECT_LT(first_color[6], color[6]);
        EXPECT_GT(first_color[7], color[7]);
        EXPECT_EQ(first_color[0], color[0]);
        EXPECT_EQ(first[1], exposure[1]);
        // A late first visit still receives the first warmup LR. The previous lens has
        // nonzero Adam momentum, but neither its state nor its parameters should move.
        for (int i = 0; i < 9000; ++i)
            model.scheduler_step();
        visit(1001);
        visit(1002); // Same physical camera as 1004, hence no pair.
        const auto second = cpu_copy(model.exposure_params());
        EXPECT_EQ(second[0], first[0]);
        EXPECT_NEAR(second[1], exposure[1] + 0.001f, 1.e-6f);
        EXPECT_EQ(second[2], exposure[2]);
        EXPECT_EQ(cpu_copy(model.color_params())[6], first_color[6]);
        const auto steps = model.exposure_steps().cpu().to_vector_int();
        EXPECT_EQ(steps[0], 1);
        EXPECT_EQ(steps[1], 1);
        EXPECT_EQ(steps[2], 0);
        EXPECT_EQ(cpu_copy(model.vignetting_params()), vig);
        EXPECT_EQ(model.camera_for_frame(1000), 42);
        EXPECT_EQ(model.camera_for_frame(1001), 17);
    }

    TEST_F(PPISPProjectionTest, RestoreLargeCapturePolicyResetsLegacyBoostedSfMCheckpoint) {
        constexpr int n = PPISP::kLargeCaptureFrames;
        PPISP::Config legacy{};
        legacy.sparse_frame_adam = true;
        legacy.exposure_lr_scale = 40.0;
        legacy.color_lr_scale = 6.0;
        legacy.exposure_mean = 0.0f;
        legacy.color_mean = 0.0f;
        PPISP saved(10000, legacy);
        for (int i = 0; i < n; ++i)
            saved.register_frame(i, 1);
        saved.finalize();
        ASSERT_DOUBLE_EQ(saved.exposure_lr_scale(), 40.0);

        std::stringstream stream;
        saved.serialize(stream);
        PPISP resumed(10000);
        resumed.deserialize(stream);
        // Raw deserialize preserves LiDAR's explicit boosted scales.
        EXPECT_DOUBLE_EQ(resumed.exposure_lr_scale(), 40.0);
        EXPECT_DOUBLE_EQ(resumed.color_lr_scale(), 6.0);

        // Non-LiDAR trainer resume restores visit-clocked large-capture policy and soft mean reg.
        resumed.restore_large_capture_policy();
        EXPECT_TRUE(resumed.sparse_frame_adam());
        EXPECT_DOUBLE_EQ(resumed.exposure_lr_scale(), 1.0);
        EXPECT_DOUBLE_EQ(resumed.color_lr_scale(), 1.0);
        EXPECT_GE(resumed.get_config().exposure_mean, 0.1f);
        EXPECT_GE(resumed.get_config().color_mean, 0.1f);

        std::vector<float> exposure(n, 0.0f);
        exposure[0] = 0.4f;
        exposure[1] = -0.2f;
        resumed.exposure_params().copy_from(Tensor::from_vector(exposure, {n}, Device::CUDA));
        resumed.project_mean();
        const auto after_proj = cpu_copy(resumed.exposure_params());
        EXPECT_FLOAT_EQ(after_proj[0], 0.4f);
        EXPECT_FLOAT_EQ(after_proj[1], -0.2f);
        EXPECT_FLOAT_EQ(after_proj[2], 0.0f);

        const auto rgb = Tensor::full({3, 8, 8}, 0.5f, Device::CUDA);
        const auto grad_out = Tensor::full({3, 8, 8}, 1.0f, Device::CUDA);
        (void)resumed.backward(rgb, grad_out, 1, 0);
        resumed.reg_forward_and_backward(false, 0);
        resumed.optimizer_step(true);
        const auto after_step = cpu_copy(resumed.exposure_params());
        // Visit-clocked 1.0x warmup LR moves frame 0 by 0.001 EV, never by 40x (~0.04 EV).
        EXPECT_NEAR(after_step[0], 0.4f - 0.001f, 1e-5f);
        EXPECT_FLOAT_EQ(after_step[1], -0.2f);
        const auto steps = resumed.exposure_steps().cpu().to_vector_int();
        EXPECT_EQ(steps[0], 1);
        EXPECT_EQ(steps[1], 0);
    }

    TEST_F(PPISPProjectionTest, NeutralViewportDoesNotBorrowAnExposureOrLens) {
        PPISP model(100);
        model.register_frame(10, 3);
        model.register_frame(20, 7);
        model.finalize();
        model.seed_exposure({{10, 2.f}, {20, -2.f}});
        EXPECT_FALSE(model.has_viewport_frame(-1));
        EXPECT_FALSE(model.has_viewport_frame(11));
        EXPECT_TRUE(model.has_viewport_frame(20));
        const auto input = Tensor::full({3, 8, 8}, 0.25f, Device::CUDA);
        const auto adjusted = model.apply_neutral_overrides(input, {.exposure_offset = 1.f});
        for (const auto value : cpu_copy(adjusted))
            EXPECT_NEAR(value, 0.5f, 1.e-4f);

        std::stringstream legacy;
        model.serialize_inference(legacy);
        PPISP unpaired(1);
        unpaired.deserialize_inference(legacy);
        EXPECT_FALSE(unpaired.has_viewport_frame(0));
    }

    TEST_F(PPISPProjectionTest, ProjectMeanZerosExposureAndColorAndPreservesGaps) {
        PPISP ppisp(100);
        ppisp.register_frame(0, 1);
        ppisp.register_frame(1, 1);
        ppisp.register_frame(2, 2);
        ppisp.finalize();

        const auto vig_before = cpu_copy(ppisp.vignetting_params());
        const auto crf_before = cpu_copy(ppisp.crf_params());

        std::vector<float> exposure = {0.5f, -0.25f, 1.0f};
        std::vector<float> color(3 * 8);
        for (int f = 0; f < 3; ++f) {
            for (int c = 0; c < 8; ++c) {
                color[static_cast<size_t>(f * 8 + c)] = 0.1f * static_cast<float>(f + 1) +
                                                        0.01f * static_cast<float>(c);
            }
        }
        ppisp.exposure_params().copy_from(
            Tensor::from_vector(exposure, lfs::core::TensorShape({3}), Device::CUDA));
        ppisp.color_params().copy_from(
            Tensor::from_vector(color, lfs::core::TensorShape({24}), Device::CUDA));

        std::vector<float> exp_diffs = {exposure[1] - exposure[0], exposure[2] - exposure[1]};
        std::vector<float> color_diffs(2 * 8);
        for (int c = 0; c < 8; ++c) {
            color_diffs[static_cast<size_t>(c)] = color[static_cast<size_t>(8 + c)] - color[static_cast<size_t>(c)];
            color_diffs[static_cast<size_t>(8 + c)] =
                color[static_cast<size_t>(16 + c)] - color[static_cast<size_t>(8 + c)];
        }

        ppisp.project_mean();

        const auto exp_after = cpu_copy(ppisp.exposure_params());
        const auto color_after = cpu_copy(ppisp.color_params());
        float exp_mean = 0.0f;
        for (float v : exp_after)
            exp_mean += v;
        EXPECT_NEAR(exp_mean / 3.0f, 0.0f, 1e-6f);
        EXPECT_NEAR(exp_after[1] - exp_after[0], exp_diffs[0], 1e-6f);
        EXPECT_NEAR(exp_after[2] - exp_after[1], exp_diffs[1], 1e-6f);

        ASSERT_EQ(color_after.size(), 24u);
        for (int c = 0; c < 8; ++c) {
            float mean = 0.0f;
            for (int f = 0; f < 3; ++f)
                mean += color_after[static_cast<size_t>(f * 8 + c)];
            EXPECT_NEAR(mean / 3.0f, 0.0f, 1e-6f) << "color channel " << c;
            EXPECT_NEAR(color_after[static_cast<size_t>(8 + c)] - color_after[static_cast<size_t>(c)],
                        color_diffs[static_cast<size_t>(c)], 1e-6f);
            EXPECT_NEAR(color_after[static_cast<size_t>(16 + c)] - color_after[static_cast<size_t>(8 + c)],
                        color_diffs[static_cast<size_t>(8 + c)], 1e-6f);
        }

        const auto vig_after = cpu_copy(ppisp.vignetting_params());
        const auto crf_after = cpu_copy(ppisp.crf_params());
        ASSERT_EQ(vig_before.size(), vig_after.size());
        ASSERT_EQ(crf_before.size(), crf_after.size());
        for (size_t i = 0; i < vig_before.size(); ++i)
            EXPECT_EQ(vig_before[i], vig_after[i]);
        for (size_t i = 0; i < crf_before.size(); ++i)
            EXPECT_EQ(crf_before[i], crf_after[i]);
    }

    TEST_F(PPISPProjectionTest, MajorityCameraIdPicksMostRegisteredFrames) {
        PPISP ppisp(100);
        ppisp.register_frame(10, 7);
        ppisp.register_frame(11, 3);
        ppisp.register_frame(12, 3);
        ppisp.register_frame(13, 3);
        ppisp.register_frame(14, 7);
        ppisp.finalize();
        EXPECT_EQ(ppisp.majority_camera_id(), 3);
    }

    TEST_F(PPISPProjectionTest, MajorityCameraIdTieBreaksToSmallestId) {
        PPISP ppisp(100);
        ppisp.register_frame(1, 9);
        ppisp.register_frame(2, 4);
        ppisp.finalize();
        EXPECT_EQ(ppisp.majority_camera_id(), 4);
    }

    TEST_F(PPISPProjectionTest, FusedVignettingRegMatchesClosedForm) {
        constexpr int kCameras = 3;
        constexpr float kCenter = 0.02f;
        constexpr float kChannel = 0.1f;
        constexpr float kNonPos = 0.01f;
        constexpr float kMagnitude = 0.05f;
        std::vector<float> vig(static_cast<size_t>(kCameras) * 15);
        for (size_t i = 0; i < vig.size(); ++i) {
            vig[i] = 0.15f * std::sin(0.37f * static_cast<float>(i + 1)) - 0.04f;
        }
        auto vig_gpu = Tensor::from_vector(
            vig, lfs::core::TensorShape({vig.size()}), Device::CUDA);
        auto grad_gpu = Tensor::zeros({vig.size()}, Device::CUDA);
        auto loss_gpu = Tensor::zeros({1}, Device::CUDA);

        lfs::training::kernels::launch_ppisp_vignetting_reg(
            vig_gpu.ptr<float>(), grad_gpu.ptr<float>(), loss_gpu.ptr<float>(),
            kCameras, kCenter, kChannel, kNonPos, kMagnitude, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        float expected_loss = 0.0f;
        std::vector<float> expected_grad(vig.size(), 0.0f);
        const float inv_center = 1.0f / static_cast<float>(kCameras * 3);
        const float inv_non_pos = 1.0f / static_cast<float>(kCameras * 9);
        const float inv_channel = 1.0f / static_cast<float>(kCameras * 15);
        for (int cam = 0; cam < kCameras; ++cam) {
            for (int ch = 0; ch < 3; ++ch) {
                const size_t base = static_cast<size_t>(cam) * 15 + static_cast<size_t>(ch) * 5;
                const float cx = vig[base + 0];
                const float cy = vig[base + 1];
                expected_loss += kCenter * (cx * cx + cy * cy) * inv_center;
                expected_grad[base + 0] += kCenter * 2.0f * inv_center * cx;
                expected_grad[base + 1] += kCenter * 2.0f * inv_center * cy;
                for (int a = 0; a < 3; ++a) {
                    const float alpha = vig[base + 2 + static_cast<size_t>(a)];
                    if (alpha > 0.0f) {
                        expected_loss += kNonPos * alpha * inv_non_pos;
                        expected_grad[base + 2 + static_cast<size_t>(a)] += kNonPos * inv_non_pos;
                    }
                    expected_loss += kMagnitude * alpha * alpha * inv_non_pos;
                    expected_grad[base + 2 + static_cast<size_t>(a)] += kMagnitude * 2.0f * inv_non_pos * alpha;
                }
            }
            for (int p = 0; p < 5; ++p) {
                float vals[3];
                size_t idxs[3];
                float mean = 0.0f;
                for (int ch = 0; ch < 3; ++ch) {
                    idxs[ch] = static_cast<size_t>(cam) * 15 + static_cast<size_t>(ch) * 5 +
                               static_cast<size_t>(p);
                    vals[ch] = vig[idxs[ch]];
                    mean += vals[ch];
                }
                mean /= 3.0f;
                for (int ch = 0; ch < 3; ++ch) {
                    const float diff = vals[ch] - mean;
                    expected_loss += kChannel * diff * diff * inv_channel;
                    expected_grad[idxs[ch]] += kChannel * 2.0f * inv_channel * diff;
                }
            }
        }

        EXPECT_NEAR(cpu_copy(loss_gpu)[0], expected_loss, 1e-5f);
        const auto got_grad = cpu_copy(grad_gpu);
        ASSERT_EQ(got_grad.size(), expected_grad.size());
        for (size_t i = 0; i < expected_grad.size(); ++i) {
            EXPECT_NEAR(got_grad[i], expected_grad[i], 1e-5f) << "grad index " << i;
        }
    }

    float corner_falloff(const float* alpha) {
        const float r2 = PPISP::kVignettingBoundR2;
        return 1.0f + alpha[0] * r2 + alpha[1] * r2 * r2 + alpha[2] * r2 * r2 * r2;
    }

    // Catches a regulariser that only charges positive alphas: a negative runaway must cost more
    // than a mild falloff, per unit of alpha, and be pulled back toward zero.
    TEST_F(PPISPProjectionTest, VignettingMagnitudeRegResistsNegativeRunawayAndSparesMildFalloff) {
        const std::vector<float> vig = {
            0.0f, 0.0f, -0.60f, -0.57f, -0.17f,
            0.0f, 0.0f, -0.60f, -0.57f, -0.17f,
            0.0f, 0.0f, -0.60f, -0.57f, -0.17f,
            0.0f, 0.0f, -0.05f, -0.02f, 0.0f,
            0.0f, 0.0f, -0.05f, -0.02f, 0.0f,
            0.0f, 0.0f, -0.05f, -0.02f, 0.0f};
        const auto vig_gpu = Tensor::from_vector(vig, lfs::core::TensorShape({vig.size()}), Device::CUDA);
        for (const float magnitude : {0.0f, 0.05f}) {
            auto grad_gpu = Tensor::zeros({vig.size()}, Device::CUDA);
            auto loss_gpu = Tensor::zeros({1}, Device::CUDA);
            lfs::training::kernels::launch_ppisp_vignetting_reg(
                vig_gpu.ptr<float>(), grad_gpu.ptr<float>(), loss_gpu.ptr<float>(), 2, 0.0f, 0.0f, 0.01f, magnitude,
                nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto grad = cpu_copy(grad_gpu);
            if (magnitude == 0.0f) {
                for (const float g : grad)
                    EXPECT_EQ(g, 0.0f);
                EXPECT_EQ(cpu_copy(loss_gpu)[0], 0.0f);
                continue;
            }
            const float scale = magnitude * 2.0f / 18.0f;
            EXPECT_NEAR(grad[2], scale * -0.60f, 1e-7f);
            EXPECT_NEAR(grad[3], scale * -0.57f, 1e-7f);
            EXPECT_NEAR(grad[4], scale * -0.17f, 1e-7f);
            EXPECT_NEAR(grad[15 + 2], scale * -0.05f, 1e-7f);
            EXPECT_EQ(grad[15 + 4], 0.0f);
            EXPECT_GT(grad[2] / grad[15 + 2], 11.9f);
            const float expected = magnitude * 3.0f * (0.36f + 0.3249f + 0.0289f + 0.0025f + 0.0004f) / 18.0f;
            EXPECT_NEAR(cpu_copy(loss_gpu)[0], expected, 1e-6f);
        }
    }

    // Catches a missing or one-sided bound: a runaway darkening must land exactly on the corner
    // floor with its shape kept, a brightening alpha must go to zero, a mild lens must not move.
    TEST_F(PPISPProjectionTest, VignettingStepProjectsOntoMonotoneBoundedFalloff) {
        std::vector<float> vig = {
            0.01f, -0.02f, -0.72f, -0.49f, 0.0f,
            0.01f, -0.02f, -0.60f, -0.57f, -0.17f,
            0.01f, -0.02f, -0.10f, -0.05f, 0.0f,
            0.01f, -0.02f, 0.30f, -0.40f, 0.20f,
            0.01f, -0.02f, 0.25f, 0.10f, 0.05f,
            0.01f, -0.02f, -3.0f, -3.0f, -3.0f};
        auto vig_gpu = Tensor::from_vector(vig, lfs::core::TensorShape({vig.size()}), Device::CUDA);
        auto zeros = [&] { return Tensor::zeros({vig.size()}, Device::CUDA); };
        auto exp_avg = zeros(), exp_avg_sq = zeros(), grad = zeros();
        lfs::training::kernels::launch_ppisp_vignetting_step(
            vig_gpu.ptr<float>(), exp_avg.ptr<float>(), exp_avg_sq.ptr<float>(), grad.ptr<float>(), 2, 2e-3f, 0.9f,
            0.999f, 10.0f, 31.6f, 1e-15f, PPISP::kVignettingBoundR2, PPISP::kVignettingMinFalloff, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = cpu_copy(vig_gpu);
        for (int ch = 0; ch < 6; ++ch) {
            const float* before = vig.data() + ch * 5;
            const float* after = got.data() + ch * 5;
            EXPECT_EQ(after[0], before[0]) << ch;
            EXPECT_EQ(after[1], before[1]) << ch;
            for (int k = 0; k < 3; ++k)
                EXPECT_LE(after[2 + k], 0.0f) << ch << " " << k;
            EXPECT_GE(corner_falloff(after + 2), PPISP::kVignettingMinFalloff - 1e-6f) << ch;
        }
        for (const int ch : {0, 1, 5}) {
            const float* before = vig.data() + ch * 5;
            const float* after = got.data() + ch * 5;
            EXPECT_NEAR(corner_falloff(after + 2), PPISP::kVignettingMinFalloff, 1e-6f) << ch;
            EXPECT_NEAR(after[3] * before[2], after[2] * before[3], 1e-6f) << ch;
            EXPECT_NEAR(after[4] * before[2], after[2] * before[4], 1e-6f) << ch;
        }
        for (int k = 0; k < 3; ++k)
            EXPECT_EQ(got[2 * 5 + 2 + k], vig[2 * 5 + 2 + k]) << k;
        EXPECT_EQ(got[3 * 5 + 2], 0.0f);
        EXPECT_EQ(got[3 * 5 + 3], -0.40f);
        EXPECT_EQ(got[3 * 5 + 4], 0.0f);
        for (int k = 0; k < 3; ++k)
            EXPECT_EQ(got[4 * 5 + 2 + k], 0.0f) << k;
    }

    // Catches vignetting that trains before the geometry has formed, a first step inflated by the
    // optimizer's global bias correction, and a darkening push that escapes the corner bound.
    TEST_F(PPISPProjectionTest, VignettingHoldsAtIdentityUntilItsStartStepThenTrainsWithinTheBound) {
        EXPECT_EQ(PPISP(30000).vignetting_start_step(), 2000);
        EXPECT_EQ(PPISP(7000).vignetting_start_step(), 700);
        EXPECT_EQ(PPISP(1000).vignetting_start_step(), 100);

        PPISP::Config config{};
        config.lr = 1e-2;
        config.warmup_steps = 0;
        config.train_crf = false;
        config.exposure_mean = 0.0f;
        config.color_mean = 0.0f;
        config.crf_channel = 0.0f;
        PPISP ppisp(1000, config);
        ppisp.register_frame(0, 1);
        ppisp.finalize();
        const auto rgb = Tensor::full({3, 32, 32}, 0.5f, Device::CUDA);
        const auto darken = Tensor::full({3, 32, 32}, 0.1f, Device::CUDA);
        const auto step = [&] {
            ppisp.zero_grad();
            (void)ppisp.apply(rgb, 1, 0);
            (void)ppisp.backward(rgb, darken, 1, 0);
            (void)ppisp.reg_forward_and_backward();
            ppisp.optimizer_step();
            ppisp.scheduler_step();
        };
        const auto start = ppisp.vignetting_start_step();
        for (int64_t i = 0; i < start; ++i)
            step();
        ASSERT_EQ(ppisp.get_step(), start);
        for (const float v : cpu_copy(ppisp.vignetting_params()))
            ASSERT_EQ(v, 0.0f);
        EXPECT_GT(std::abs(cpu_copy(ppisp.exposure_params())[0]), 1e-3f);

        const double first_lr = ppisp.get_lr();
        step();
        const auto first = cpu_copy(ppisp.vignetting_params());
        for (int ch = 0; ch < 3; ++ch) {
            EXPECT_LT(first[ch * 5 + 2], 0.0f) << ch;
            EXPECT_NEAR(first[ch * 5 + 2], -first_lr, 0.02 * first_lr) << ch;
        }

        for (int i = 0; i < 400; ++i)
            step();
        const auto trained = cpu_copy(ppisp.vignetting_params());
        for (int ch = 0; ch < 3; ++ch) {
            for (int k = 0; k < 3; ++k)
                EXPECT_LE(trained[ch * 5 + 2 + k], 0.0f) << ch << " " << k;
            EXPECT_NEAR(corner_falloff(trained.data() + ch * 5 + 2), PPISP::kVignettingMinFalloff, 1e-5f) << ch;
        }

        // At a late start the optimizer's own bias correction would triple the first step.
        PPISP late(30000, config);
        late.register_frame(0, 1);
        late.finalize();
        for (int64_t i = 0; i < late.vignetting_start_step(); ++i)
            late.scheduler_step();
        const double late_lr = late.get_lr();
        late.zero_grad();
        (void)late.apply(rgb, 1, 0);
        (void)late.backward(rgb, darken, 1, 0);
        late.optimizer_step();
        const auto late_first = cpu_copy(late.vignetting_params());
        for (int ch = 0; ch < 3; ++ch)
            EXPECT_NEAR(late_first[ch * 5 + 2], -late_lr, 0.02 * late_lr) << ch;
    }

    // Catches the CPU regulariser path drifting from the fused one: both must charge the alpha
    // magnitude once vignetting trains, and nothing while it is still held.
    TEST_F(PPISPProjectionTest, VignettingRegularisersAgreeAcrossPathsAndStayOffWhileHeld) {
        const std::vector<float> vig = {
            0.01f, 0.02f, -0.60f, -0.57f, -0.17f,
            0.01f, 0.02f, -0.60f, -0.57f, -0.17f,
            0.01f, 0.02f, -0.60f, -0.57f, -0.17f};
        float losses[2][2] = {};
        for (const bool fused : {false, true}) {
            PPISP::Config config{};
            config.train_crf = false;
            config.exposure_mean = fused ? 0.0f : 1.0f;
            config.color_mean = 0.0f;
            config.crf_channel = 0.0f;
            config.vig_center = 0.0f;
            config.vig_channel = 0.0f;
            PPISP ppisp(1000, config);
            ppisp.register_frame(0, 1);
            ppisp.finalize();
            Tensor params = ppisp.vignetting_params();
            params.copy_from(Tensor::from_vector(vig, lfs::core::TensorShape({vig.size()}), Device::CUDA));
            losses[fused][0] = cpu_copy(ppisp.reg_forward_and_backward())[0];
            for (int64_t i = 0; i < ppisp.vignetting_start_step(); ++i)
                ppisp.scheduler_step();
            losses[fused][1] = cpu_copy(ppisp.reg_forward_and_backward())[0];
        }
        const float expected = PPISP::kVignettingMagnitudeRatio * 0.01f * 3.0f * (0.36f + 0.3249f + 0.0289f) / 9.0f;
        for (const bool fused : {false, true}) {
            EXPECT_EQ(losses[fused][0], 0.0f) << fused;
            EXPECT_NEAR(losses[fused][1], expected, 1e-6f) << fused;
        }
    }

    TEST_F(PPISPProjectionTest, RadiusWeightedFisheyeVignettingRegulariserAndBounds) {
        const std::vector<float> vig = {
            0.0f, 0.0f, -0.20f, -0.80f, -1.60f,
            0.0f, 0.0f, -0.20f, -0.80f, -1.60f,
            0.0f, 0.0f, -0.20f, -0.80f, -1.60f};
        constexpr float kBoundR2 = 0.25f;
        constexpr float kMinFalloff = 0.50f;

        float losses[2] = {};
        std::vector<float> stepped[2];
        for (const bool fused : {false, true}) {
            PPISP::Config config{};
            config.train_crf = false;
            config.exposure_mean = fused ? 0.0f : 1.0f;
            config.color_mean = 0.0f;
            config.crf_channel = 0.0f;
            config.vig_center = 0.0f;
            config.vig_channel = 0.0f;
            PPISP ppisp(1000, config);
            ppisp.register_frame(0, 1);
            ppisp.set_vignetting_bounds(kBoundR2, kMinFalloff, /*radius_weighted_reg=*/true,
                                        /*include_center_offset=*/true);
            ppisp.finalize();
            Tensor params = ppisp.vignetting_params();
            params.copy_from(Tensor::from_vector(vig, lfs::core::TensorShape({vig.size()}), Device::CUDA));
            for (int64_t i = 0; i < ppisp.vignetting_start_step(); ++i)
                ppisp.scheduler_step();
            ppisp.zero_grad();
            losses[fused] = cpu_copy(ppisp.reg_forward_and_backward())[0];
            ppisp.optimizer_step();
            stepped[fused] = cpu_copy(ppisp.vignetting_params());
        }

        const float r2 = kBoundR2;
        const float r4 = r2 * r2;
        const float r6 = r4 * r2;
        const float w = PPISP::kVignettingMagnitudeRatio * 0.01f;
        const float s0 = -0.20f * r2;
        const float s1 = -0.80f * r4;
        const float s2 = -1.60f * r6;
        const float expected_loss = w * 3.0f * (s0 * s0 + s1 * s1 + s2 * s2) / 9.0f;

        for (const bool fused : {false, true}) {
            EXPECT_NEAR(losses[fused], expected_loss, 1e-7f) << fused;
        }
        ASSERT_EQ(stepped[0].size(), vig.size());
        ASSERT_EQ(stepped[1].size(), vig.size());
        for (size_t i = 0; i < vig.size(); ++i) {
            EXPECT_NEAR(stepped[0][i], stepped[1][i], 1e-6f) << i;
        }

        // Verify direct CUDA kernel gradient matches analytic radius-weighted derivative.
        Tensor vig_dev = Tensor::from_vector(vig, lfs::core::TensorShape({vig.size()}), Device::CUDA);
        Tensor grad_dev = Tensor::zeros({vig.size()}, Device::CUDA);
        lfs::training::kernels::launch_ppisp_vignetting_reg(
            vig_dev.ptr<float>(), grad_dev.ptr<float>(), nullptr, 1, 0.0f, 0.0f, 0.01f, w, nullptr, kBoundR2);
        const auto grad_host = cpu_copy(grad_dev);
        const float expected_g0 = (2.0f * w / 9.0f) * (-0.20f) * r2 * r2;
        const float expected_g1 = (2.0f * w / 9.0f) * (-0.80f) * r4 * r4;
        const float expected_g2 = (2.0f * w / 9.0f) * (-1.60f) * r6 * r6;
        for (int ch = 0; ch < 3; ++ch) {
            EXPECT_NEAR(grad_host[ch * 5 + 2], expected_g0, 1e-7f) << ch;
            EXPECT_NEAR(grad_host[ch * 5 + 3], expected_g1, 1e-7f) << ch;
            EXPECT_NEAR(grad_host[ch * 5 + 4], expected_g2, 1e-7f) << ch;
        }

        // Verify circular fisheye projection allows deeper falloff down to 0.50 at r^2 = 0.25.
        PPISP::Config config{};
        config.train_crf = false;
        config.warmup_steps = 0;
        config.final_lr_factor = 1.0;
        config.exposure_lr_scale = 0.0;
        config.color_lr_scale = 0.0;
        config.vig_center = 0.0f;
        config.vig_channel = 0.0f;
        config.vig_non_pos = 0.0f;
        config.lr = 0.05;
        PPISP ppisp(1000, config);
        ppisp.register_frame(0, 1);
        ppisp.set_vignetting_bounds(kBoundR2, kMinFalloff, /*radius_weighted_reg=*/true,
                                    /*include_center_offset=*/true);
        ppisp.finalize();
        for (int64_t i = 0; i < ppisp.vignetting_start_step(); ++i)
            ppisp.scheduler_step();

        const Tensor rgb = Tensor::full({3, 16, 16}, 0.5f, Device::CUDA);
        const Tensor darken = Tensor::full({3, 16, 16}, 1.0f, Device::CUDA);
        for (int i = 0; i < 400; ++i) {
            ppisp.zero_grad();
            (void)ppisp.apply(rgb, 1, 0);
            (void)ppisp.backward(rgb, darken, 1, 0);
            ppisp.optimizer_step();
            ppisp.scheduler_step();
        }
        const auto trained = cpu_copy(ppisp.vignetting_params());
        for (int ch = 0; ch < 3; ++ch) {
            const float cx = trained[ch * 5 + 0];
            const float cy = trained[ch * 5 + 1];
            const float* a = trained.data() + ch * 5 + 2;
            for (int k = 0; k < 3; ++k)
                EXPECT_LE(a[k], 0.0f) << ch << " " << k;
            const float eff_r = std::sqrt(r2) + std::hypot(cx, cy);
            const float eff_r2 = eff_r * eff_r;
            const float eff_r4 = eff_r2 * eff_r2;
            const float eff_r6 = eff_r4 * eff_r2;
            const float falloff = 1.0f + a[0] * eff_r2 + a[1] * eff_r4 + a[2] * eff_r6;
            EXPECT_NEAR(falloff, kMinFalloff, 1e-5f) << ch;
        }
        const auto rendered = cpu_copy(ppisp.apply(rgb, 1, 0));
        for (int y = 0; y < 16; ++y) {
            for (int x = 0; x < 16; ++x) {
                const float ux = (static_cast<float>(x) + 0.5f - 8.0f) / 16.0f;
                const float uy = (static_cast<float>(y) + 0.5f - 8.0f) / 16.0f;
                if (ux * ux + uy * uy > kBoundR2)
                    continue;
                for (int c = 0; c < 3; ++c)
                    EXPECT_GE(rendered[static_cast<size_t>((c * 16 + y) * 16 + x)], 0.5f * kMinFalloff - 1e-4f);
            }
        }
    }

    TEST_F(PPISPProjectionTest, LateEnabledVignettingStartsAdamAtStepOneAndRoundTripsCheckpoint) {
        PPISP::Config config{};
        config.train_crf = false;
        config.warmup_steps = 0;
        config.final_lr_factor = 1.0;
        config.exposure_lr_scale = 0.0;
        config.color_lr_scale = 0.0;
        config.lr = 0.01;

        const Tensor rgb = Tensor::full({3, 16, 16}, 0.5f, Device::CUDA);
        const Tensor darken = Tensor::full({3, 16, 16}, 1.0f, Device::CUDA);

        auto make_ppisp = [&]() {
            PPISP ppisp(1000, config);
            ppisp.register_frame(0, 1);
            ppisp.finalize();
            return ppisp;
        };

        // Reference: vignetting enabled right at vignetting_start_step().
        PPISP ref = make_ppisp();
        for (int64_t i = 0; i < ref.vignetting_start_step(); ++i)
            ref.scheduler_step();
        ref.zero_grad();
        (void)ref.apply(rgb, 1, 0);
        (void)ref.backward(rgb, darken, 1, 0);
        ref.optimizer_step();
        const auto ref_after_one = cpu_copy(ref.vignetting_params());

        // Late-enabled: disabled well past vignetting_start_step(), then checkpointed and enabled.
        PPISP late = make_ppisp();
        late.set_train_vignetting(false);
        for (int64_t i = 0; i < late.vignetting_start_step() + 200; ++i)
            late.scheduler_step();

        std::stringstream ss;
        late.serialize(ss);
        PPISP loaded(1000, config);
        loaded.deserialize(ss);
        PPISP resumed = make_ppisp();
        resumed.adopt_checkpoint_state(loaded);
        resumed.set_train_vignetting(true);

        resumed.zero_grad();
        (void)resumed.apply(rgb, 1, 0);
        (void)resumed.backward(rgb, darken, 1, 0);
        resumed.optimizer_step();
        const auto resumed_after_one = cpu_copy(resumed.vignetting_params());

        ASSERT_EQ(resumed_after_one.size(), ref_after_one.size());
        for (size_t i = 0; i < ref_after_one.size(); ++i) {
            EXPECT_NEAR(resumed_after_one[i], ref_after_one[i], 1e-6f) << i;
        }

        // Active vignetting round-trip: non-zero moments preserve update count across adopt_checkpoint_state.
        ref.scheduler_step();
        for (int i = 0; i < 4; ++i) {
            ref.zero_grad();
            (void)ref.apply(rgb, 1, 0);
            (void)ref.backward(rgb, darken, 1, 0);
            ref.optimizer_step();
            ref.scheduler_step();
        }
        std::stringstream ss_active;
        ref.serialize(ss_active);
        PPISP loaded_active(1000, config);
        loaded_active.deserialize(ss_active);
        PPISP resumed_active = make_ppisp();
        resumed_active.adopt_checkpoint_state(loaded_active);

        ref.zero_grad();
        (void)ref.apply(rgb, 1, 0);
        (void)ref.backward(rgb, darken, 1, 0);
        ref.optimizer_step();
        resumed_active.zero_grad();
        (void)resumed_active.apply(rgb, 1, 0);
        (void)resumed_active.backward(rgb, darken, 1, 0);
        resumed_active.optimizer_step();

        const auto ref_after_six = cpu_copy(ref.vignetting_params());
        const auto resumed_after_six = cpu_copy(resumed_active.vignetting_params());
        ASSERT_EQ(resumed_after_six.size(), ref_after_six.size());
        for (size_t i = 0; i < ref_after_six.size(); ++i) {
            EXPECT_NEAR(resumed_after_six[i], ref_after_six[i], 1e-6f) << i;
        }
    }

    TEST_F(PPISPProjectionTest, RectangularFisheyeCornerBoundPreventsCornerBlackout) {
        // A 3:2 full-frame fisheye (e.g. 24x16) has corners at r^2 = 0.25 * (1 + (2/3)^2) = 0.3611.
        // Bounding at the corner r^2 guarantees rendered corners never clamp below min_falloff.
        constexpr float kAspect = 16.0f / 24.0f;
        constexpr float kCornerR2 = 0.25f * (1.0f + kAspect * kAspect);
        constexpr float kMinFalloff = 0.50f;

        PPISP::Config config{};
        config.train_crf = false;
        config.warmup_steps = 0;
        config.final_lr_factor = 1.0;
        config.exposure_lr_scale = 0.0;
        config.color_lr_scale = 0.0;
        config.vig_center = 0.05f;
        config.vig_channel = 0.0f;
        config.vig_non_pos = 0.0f;
        config.lr = 0.05;
        PPISP ppisp(1000, config);
        ppisp.register_frame(0, 1);
        ppisp.set_vignetting_bounds(kCornerR2, kMinFalloff, /*radius_weighted_reg=*/true,
                                    /*include_center_offset=*/true);
        ppisp.finalize();
        for (int64_t i = 0; i < ppisp.vignetting_start_step(); ++i)
            ppisp.scheduler_step();

        const Tensor rgb = Tensor::full({3, 16, 24}, 0.5f, Device::CUDA);
        // Synthetic target with severe radial corner darkening (below min_falloff = 0.50)
        // and unchanged bright center, so MSE drives the alphas right onto the corner bound
        // while keeping the optical center anchored near (0, 0).
        std::vector<float> target_host(3 * 16 * 24, 0.0f);
        for (int y = 0; y < 16; ++y) {
            for (int x = 0; x < 24; ++x) {
                const float dx = (static_cast<float>(x) + 0.5f - 12.0f) / 24.0f;
                const float dy = (static_cast<float>(y) + 0.5f - 8.0f) / 24.0f;
                const float r2_px = dx * dx + dy * dy;
                const float target_falloff = std::max(0.15f, 1.0f - 2.4f * r2_px);
                for (int c = 0; c < 3; ++c)
                    target_host[static_cast<size_t>((c * 16 + y) * 24 + x)] = 0.5f * target_falloff;
            }
        }
        const Tensor target = Tensor::from_vector(target_host, {3, 16, 24}, Device::CUDA);
        const float inv_n = 1.0f / static_cast<float>(3 * 16 * 24);
        for (int i = 0; i < 400; ++i) {
            ppisp.zero_grad();
            const Tensor pred = ppisp.apply(rgb, 1, 0);
            const Tensor grad = (pred - target) * inv_n;
            (void)ppisp.backward(rgb, grad, 1, 0);
            (void)ppisp.reg_forward_and_backward(/*need_loss=*/false);
            ppisp.optimizer_step();
            ppisp.scheduler_step();
        }
        const auto trained = cpu_copy(ppisp.vignetting_params());
        const float r2 = kCornerR2;
        const float r4 = r2 * r2;
        const float r6 = r4 * r2;
        for (int ch = 0; ch < 3; ++ch) {
            EXPECT_NEAR(trained[ch * 5 + 0], 0.0f, 0.03f) << ch;
            EXPECT_NEAR(trained[ch * 5 + 1], 0.0f, 0.03f) << ch;
            const float* a = trained.data() + ch * 5 + 2;
            const float corner_falloff = 1.0f + a[0] * r2 + a[1] * r4 + a[2] * r6;
            EXPECT_NEAR(corner_falloff, kMinFalloff, 0.02f) << ch;
        }
        const auto out = cpu_copy(ppisp.apply(rgb, 1, 0));
        // Corner pixels (0, 0) and (15, 23) must stay >= min_falloff (no corner blackout).
        EXPECT_GE(out[0], 0.5f * kMinFalloff - 0.02f);
        EXPECT_GE(out[16 * 24 - 1], 0.5f * kMinFalloff - 0.02f);
    }

    TEST_F(PPISPProjectionTest, MeasuredMaskApertureDistinguishesCircularFromWhiteAndExclusionMasks) {
        using lfs::training::measure_mask_aperture_bound_r2;
        constexpr int kSize = 128;

        // 1. All-white square mask must yield full corner r^2 = 0.50 (NOT circular 0.25).
        const Tensor all_white = Tensor::full({kSize, kSize}, 255.0f, Device::CPU, lfs::core::DataType::UInt8);
        EXPECT_NEAR(measure_mask_aperture_bound_r2(all_white, kSize, kSize, false), 0.50f, 1e-4f);

        // 2. Exclusion mask blocking only bottom-center tripod still has active corners -> 0.50.
        Tensor exclusion = all_white.clone();
        auto* ex = exclusion.ptr<uint8_t>();
        for (int y = kSize - 24; y < kSize; ++y)
            for (int x = kSize / 2 - 16; x < kSize / 2 + 16; ++x)
                ex[y * kSize + x] = 0u;
        EXPECT_NEAR(measure_mask_aperture_bound_r2(exclusion, kSize, kSize, false), 0.50f, 1e-4f);

        // 3. Genuine circular fisheye mask (inscribed circle r = 0.48) yields ~0.48^2 = 0.23..0.25.
        Tensor circular = Tensor::zeros({kSize, kSize}, Device::CPU, lfs::core::DataType::UInt8);
        auto* circ = circular.ptr<uint8_t>();
        for (int y = 0; y < kSize; ++y) {
            for (int x = 0; x < kSize; ++x) {
                const float dx = (static_cast<float>(x) + 0.5f - 0.5f * kSize) / static_cast<float>(kSize);
                const float dy = (static_cast<float>(y) + 0.5f - 0.5f * kSize) / static_cast<float>(kSize);
                if (dx * dx + dy * dy <= 0.48f * 0.48f)
                    circ[y * kSize + x] = 255u;
            }
        }
        const float circ_r2 = measure_mask_aperture_bound_r2(circular, kSize, kSize, false);
        EXPECT_GT(circ_r2, 0.22f);
        EXPECT_LT(circ_r2, 0.255f);

        // 4. Inverted circular mask (0 inside circle, 255 outside) matches uninverted circular bound.
        Tensor inv_circular = Tensor::full({kSize, kSize}, 255.0f, Device::CPU, lfs::core::DataType::UInt8);
        auto* ic = inv_circular.ptr<uint8_t>();
        for (size_t i = 0; i < size_t(kSize) * size_t(kSize); ++i)
            ic[i] = circ[i] ? 0u : 255u;
        EXPECT_NEAR(measure_mask_aperture_bound_r2(inv_circular, kSize, kSize, true), circ_r2, 1e-6f);

        // 5. All-black (empty) mask falls back conservatively to rectangular corner r^2 = 0.50.
        const Tensor empty_mask = Tensor::zeros({kSize, kSize}, Device::CPU, lfs::core::DataType::UInt8);
        EXPECT_NEAR(measure_mask_aperture_bound_r2(empty_mask, kSize, kSize, false), 0.50f, 1e-4f);

        // 6. Mask policy agreement: AlphaConsistent and Segment do NOT shrink optical aperture,
        // while SegmentAndIgnore never inverts masks and uses kMaskIgnoreSegmentThreshold (127.5/255 = 0.5).
        using lfs::core::param::MaskMode;
        using lfs::training::fisheye_mask_aperture_policy;
        EXPECT_FALSE(fisheye_mask_aperture_policy(MaskMode::None, false, 0.5f).shrinks_aperture);
        EXPECT_FALSE(fisheye_mask_aperture_policy(MaskMode::AlphaConsistent, false, 0.5f).shrinks_aperture);
        EXPECT_FALSE(fisheye_mask_aperture_policy(MaskMode::Segment, false, 0.5f).shrinks_aperture);
        const auto seg_ign = fisheye_mask_aperture_policy(MaskMode::SegmentAndIgnore, /*invert_masks=*/true, 0.5f);
        EXPECT_TRUE(seg_ign.shrinks_aperture);
        EXPECT_FALSE(seg_ign.invert);
        EXPECT_NEAR(seg_ign.active_threshold, lfs::core::kMaskIgnoreSegmentThreshold, 1e-6f);
        // Three-class mask: center circle is 128 (>= 127.5/255, opacity-supervised segment band) and
        // corners are 0 (ignored) -> strictly circular (~0.24, proving active pixels at 128 do not hit
        // empty-mask fallback); conversely corners at 128 with center at 255 stay rectangular (0.50).
        Tensor three_class_circ = Tensor::zeros({kSize, kSize}, Device::CPU, lfs::core::DataType::UInt8);
        auto* tc = three_class_circ.ptr<uint8_t>();
        for (size_t i = 0; i < size_t(kSize) * size_t(kSize); ++i)
            tc[i] = circ[i] ? 128u : 0u;
        const float tc_circ_r2 =
            measure_mask_aperture_bound_r2(three_class_circ, kSize, kSize, seg_ign.invert, seg_ign.active_threshold);
        EXPECT_NEAR(tc_circ_r2, circ_r2, 1e-6f);
        Tensor three_class_full = Tensor::full({kSize, kSize}, 128.0f, Device::CPU, lfs::core::DataType::UInt8);
        auto* tf = three_class_full.ptr<uint8_t>();
        for (size_t i = 0; i < size_t(kSize) * size_t(kSize); ++i)
            if (circ[i])
                tf[i] = 255u;
        EXPECT_NEAR(
            measure_mask_aperture_bound_r2(three_class_full, kSize, kSize, seg_ign.invert, seg_ign.active_threshold),
            0.50f, 1e-4f);
        // Ignore mode honors invert_masks and continuous vs binarized thresholds.
        const auto ign_cont = fisheye_mask_aperture_policy(MaskMode::Ignore, true, 0.0f);
        EXPECT_TRUE(ign_cont.shrinks_aperture);
        EXPECT_TRUE(ign_cont.invert);
        EXPECT_FLOAT_EQ(ign_cont.active_threshold, 0.0f);
        // Continuous Float32 Ignore mask with small positive corner weights (1/255 = 0.00392 < 0.005)
        // must still keep rectangular corner bound 0.50 since training retains every positive weight.
        Tensor f32_cont = Tensor::full({kSize, kSize}, 1.0f / 255.0f, Device::CPU, lfs::core::DataType::Float32);
        auto* fc = f32_cont.ptr<float>();
        for (size_t i = 0; i < size_t(kSize) * size_t(kSize); ++i)
            if (circ[i])
                fc[i] = 1.0f;
        EXPECT_NEAR(measure_mask_aperture_bound_r2(f32_cont, kSize, kSize, false, 0.0f), 0.50f, 1e-4f);
        // Lanczos resize safety: a 512^2 mask with a central disk and 3x3 corner patch at 125/255
        // (< 0.5) downsampled to 256^2 can overshoot > 0.5 under Lanczos-2 -> must stay rectangular!
        Tensor lanczos_mask = Tensor::zeros({512, 512}, Device::CPU, lfs::core::DataType::UInt8);
        auto* lm = lanczos_mask.ptr<uint8_t>();
        for (int y = 0; y < 512; ++y) {
            for (int x = 0; x < 512; ++x) {
                const float dx = (static_cast<float>(x) + 0.5f - 256.0f) / 512.0f;
                const float dy = (static_cast<float>(y) + 0.5f - 256.0f) / 512.0f;
                if (dx * dx + dy * dy <= 0.48f * 0.48f)
                    lm[y * 512 + x] = 255u;
            }
        }
        for (int y = 0; y < 3; ++y)
            for (int x = 0; x < 3; ++x)
                lm[y * 512 + x] = 125u;
        EXPECT_GT(measure_mask_aperture_bound_r2(lanczos_mask, 256, 256, false, 0.5f), 0.49f);
        const auto ign_bin = fisheye_mask_aperture_policy(MaskMode::Ignore, false, 0.6f);
        EXPECT_TRUE(ign_bin.shrinks_aperture);
        EXPECT_FALSE(ign_bin.invert);
        EXPECT_FLOAT_EQ(ign_bin.active_threshold, 0.6f);
    }

    TEST_F(PPISPProjectionTest, CenterOffsetProjectionPreventsCornerBlackoutEvenUnderAsymmetricShift) {
        // Explicit counterexample (0, -8, 0) at square corner r^2 = 0.50 plus shifted center
        // (cx, cy) = (0.08, -0.06): center-aware projection must keep every active pixel >= min_falloff.
        constexpr float kBoundR2 = 0.50f;
        constexpr float kMinFalloff = 0.50f;
        const std::vector<float> vig = {
            0.08f, -0.06f, 0.0f, -8.0f, 0.0f,
            -0.07f, 0.05f, -0.5f, -4.0f, -2.0f,
            0.00f, 0.00f, 0.0f, -8.0f, 0.0f};
        auto vig_gpu = Tensor::from_vector(vig, lfs::core::TensorShape({vig.size()}), Device::CUDA);
        auto zeros = [&] { return Tensor::zeros({vig.size()}, Device::CUDA); };
        auto exp_avg = zeros(), exp_avg_sq = zeros(), grad = zeros();
        lfs::training::kernels::launch_ppisp_vignetting_step(
            vig_gpu.ptr<float>(), exp_avg.ptr<float>(), exp_avg_sq.ptr<float>(), grad.ptr<float>(),
            1, 2e-3f, 0.9f, 0.999f, 10.0f, 31.6f, 1e-15f, kBoundR2, kMinFalloff, nullptr,
            /*include_center_offset=*/true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = cpu_copy(vig_gpu);
        // Check all 4 corners of a square image (uv = (+-0.5, +-0.5)) for every channel.
        for (int ch = 0; ch < 3; ++ch) {
            const float cx = got[ch * 5 + 0];
            const float cy = got[ch * 5 + 1];
            const float* a = got.data() + ch * 5 + 2;
            for (const float ux : {-0.5f, 0.5f}) {
                for (const float uy : {-0.5f, 0.5f}) {
                    const float dx = ux - cx;
                    const float dy = uy - cy;
                    const float r2 = dx * dx + dy * dy;
                    const float falloff = 1.0f + a[0] * r2 + a[1] * r2 * r2 + a[2] * r2 * r2 * r2;
                    EXPECT_GE(falloff, kMinFalloff - 1e-5f)
                        << "ch=" << ch << " corner=(" << ux << "," << uy << ")";
                }
            }
        }

        // Also test full PPISP training with asymmetric gradient that pushes (cx, cy) off-center
        // on a circular aperture (r <= 0.5): every pixel inside the circle must remain >= min_falloff.
        PPISP::Config config{};
        config.train_crf = false;
        config.warmup_steps = 0;
        config.final_lr_factor = 1.0;
        config.exposure_lr_scale = 0.0;
        config.color_lr_scale = 0.0;
        config.vig_center = 0.0f;
        config.vig_channel = 0.0f;
        config.vig_non_pos = 0.0f;
        config.lr = 0.05;
        PPISP ppisp(1000, config);
        ppisp.register_frame(0, 1);
        ppisp.set_vignetting_bounds(0.25f, kMinFalloff, /*radius_weighted_reg=*/true,
                                    /*include_center_offset=*/true);
        ppisp.finalize();
        for (int64_t i = 0; i < ppisp.vignetting_start_step(); ++i)
            ppisp.scheduler_step();

        constexpr int kDim = 24;
        const Tensor rgb = Tensor::full({3, kDim, kDim}, 0.5f, Device::CUDA);
        std::vector<float> asym_grad(3 * kDim * kDim, 0.0f);
        for (int y = 0; y < kDim; ++y) {
            for (int x = 0; x < kDim; ++x) {
                // Darken right half heavily while keeping left half bright -> shifts cx left.
                const float g = (x >= kDim / 2) ? 1.5f : -0.2f;
                for (int c = 0; c < 3; ++c)
                    asym_grad[static_cast<size_t>((c * kDim + y) * kDim + x)] = g;
            }
        }
        const Tensor grad_gpu = Tensor::from_vector(asym_grad, {3, kDim, kDim}, Device::CUDA);
        for (int i = 0; i < 200; ++i) {
            ppisp.zero_grad();
            (void)ppisp.apply(rgb, 1, 0);
            (void)ppisp.backward(rgb, grad_gpu, 1, 0);
            ppisp.optimizer_step();
            ppisp.scheduler_step();
        }
        const auto rendered = cpu_copy(ppisp.apply(rgb, 1, 0));
        for (int y = 0; y < kDim; ++y) {
            for (int x = 0; x < kDim; ++x) {
                const float ux = (static_cast<float>(x) + 0.5f - 0.5f * kDim) / static_cast<float>(kDim);
                const float uy = (static_cast<float>(y) + 0.5f - 0.5f * kDim) / static_cast<float>(kDim);
                if (ux * ux + uy * uy > 0.25f)
                    continue;
                for (int c = 0; c < 3; ++c) {
                    const float val = rendered[static_cast<size_t>((c * kDim + y) * kDim + x)];
                    EXPECT_GE(val, 0.5f * kMinFalloff - 1e-4f)
                        << "c=" << c << " x=" << x << " y=" << y;
                }
            }
        }
    }

    TEST_F(PPISPProjectionTest, FreshUnresizedCameraResolvesTrainingDimensionsAndFallsBackWhenUncertain) {
        using lfs::core::Camera;
        using lfs::core::CameraModelType;
        using lfs::core::param::MaskMode;
        using lfs::training::compute_fisheye_aperture_bound_r2;
        using lfs::training::fisheye_mask_aperture_policy;
        using lfs::training::resolve_fisheye_training_dimensions;

        const Tensor eye = Tensor::eye(3, Device::CPU);
        const Tensor zero_t = Tensor::zeros({3}, Device::CPU);
        const Tensor empty_dist = Tensor::empty({0}, Device::CPU, lfs::core::DataType::Float32);

        // Fresh 512x512 fisheye camera (image_size_loaded() == false, image_width == 512) with a
        // matching 512x512 mask whose 3x3 corner patch is 125/255 (< 0.5, overshoots > 0.5 under Lanczos-2).
        Tensor lanczos_mask = Tensor::zeros({512, 512}, Device::CPU, lfs::core::DataType::UInt8);
        auto* lm = lanczos_mask.ptr<uint8_t>();
        for (int y = 0; y < 512; ++y) {
            for (int x = 0; x < 512; ++x) {
                const float dx = (static_cast<float>(x) + 0.5f - 256.0f) / 512.0f;
                const float dy = (static_cast<float>(y) + 0.5f - 256.0f) / 512.0f;
                if (dx * dx + dy * dy <= 0.48f * 0.48f)
                    lm[y * 512 + x] = 255u;
            }
        }
        for (int y = 0; y < 3; ++y)
            for (int x = 0; x < 3; ++x)
                lm[y * 512 + x] = 125u;

        Camera fresh_cam(eye, zero_t, 200.0f, 200.0f, 256.0f, 256.0f,
                         empty_dist, empty_dist, CameraModelType::FISHEYE,
                         "fisheye_0", {}, {}, 512, 512, 0, 1);
        fresh_cam.set_has_image(false);
        fresh_cam.set_mask_tensor(lanczos_mask);
        ASSERT_FALSE(fresh_cam.image_size_loaded());
        ASSERT_EQ(fresh_cam.image_width(), 512);
        ASSERT_EQ(fresh_cam.image_height(), 512);

        const auto policy = fisheye_mask_aperture_policy(MaskMode::Ignore, /*invert_masks=*/false, 0.5f);
        const std::vector<const Camera*> cams{&fresh_cam};

        // 1. Deferred resize_factor=2 must resolve 256x256 and detect Lanczos corner overshoot (> 0.49).
        const auto dims_rf2 = resolve_fisheye_training_dimensions(fresh_cam, /*resize_factor=*/2, /*max_width=*/0);
        EXPECT_TRUE(dims_rf2.certain);
        EXPECT_EQ(dims_rf2.width, 256);
        EXPECT_EQ(dims_rf2.height, 256);
        EXPECT_GT(compute_fisheye_aperture_bound_r2(cams, policy, /*resize_factor=*/2, /*max_width=*/0), 0.49f);

        // 2. Deferred max_width=256 must likewise resolve 256x256 and retain rectangular protection.
        const auto dims_mw = resolve_fisheye_training_dimensions(fresh_cam, /*resize_factor=*/1, /*max_width=*/256);
        EXPECT_TRUE(dims_mw.certain);
        EXPECT_EQ(dims_mw.width, 256);
        EXPECT_EQ(dims_mw.height, 256);
        EXPECT_GT(compute_fisheye_aperture_bound_r2(cams, policy, /*resize_factor=*/1, /*max_width=*/256), 0.49f);

        // 3. Clean circular mask at native 1x resolution stays circular (~0.24).
        Tensor clean_circ = Tensor::zeros({512, 512}, Device::CPU, lfs::core::DataType::UInt8);
        auto* cc = clean_circ.ptr<uint8_t>();
        for (int y = 0; y < 512; ++y) {
            for (int x = 0; x < 512; ++x) {
                const float dx = (static_cast<float>(x) + 0.5f - 256.0f) / 512.0f;
                const float dy = (static_cast<float>(y) + 0.5f - 256.0f) / 512.0f;
                if (dx * dx + dy * dy <= 0.48f * 0.48f)
                    cc[y * 512 + x] = 255u;
            }
        }
        fresh_cam.set_mask_tensor(clean_circ);
        EXPECT_LT(compute_fisheye_aperture_bound_r2(cams, policy, /*resize_factor=*/1, /*max_width=*/0), 0.27f);

        // 4. Uncertain dimensions (missing image file or unsupported resize_factor) fall back to 0.50.
        Camera missing_img_cam(eye, zero_t, 200.0f, 200.0f, 256.0f, 256.0f,
                               empty_dist, empty_dist, CameraModelType::FISHEYE,
                               "missing_0", "/nonexistent/fisheye_missing_0.png", {}, 512, 512, 1, 1);
        missing_img_cam.set_mask_tensor(clean_circ);
        const auto missing_dims = resolve_fisheye_training_dimensions(missing_img_cam, 1, 0);
        EXPECT_FALSE(missing_dims.certain);
        EXPECT_FLOAT_EQ(
            compute_fisheye_aperture_bound_r2(std::vector<const Camera*>{&missing_img_cam}, policy, 1, 0),
            0.50f);
        EXPECT_FLOAT_EQ(
            compute_fisheye_aperture_bound_r2(cams, policy, /*resize_factor=*/3, /*max_width=*/0),
            0.50f);
    }

} // namespace
