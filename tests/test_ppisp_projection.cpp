/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "components/calibration_correction.hpp"
#include "components/ppisp.hpp"
#include "core/camera.hpp"
#include "core/image_io.hpp"
#include "core/tensor.hpp"
#include "lfs/kernels/ppisp.cuh"
#include "mask_policy.hpp"
#include "tensor_hardening_test_utils.hpp"

#include <cmath>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <limits>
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

    TEST_F(PPISPProjectionTest, VisitedExposureProjectionCentersOnlySteppedCoordinatesAndPreservesUntouched) {
        PPISP::Config cfg;
        cfg.visited_exposure_centering = true;
        cfg.visited_center_period = 4u;
        PPISP ppisp(2000, cfg);
        for (int i = 0; i < 500; ++i) {
            ppisp.register_frame(i, i % 2);
        }
        ppisp.finalize();
        ASSERT_TRUE(ppisp.sparse_frame_adam());
        ASSERT_TRUE(ppisp.visited_exposure_centering());

        // Seed all 500 frames from EXIF; zero-step frames must remain untouched by visited projection.
        std::vector<std::pair<int, float>> seeds;
        seeds.reserve(500);
        for (int i = 0; i < 500; ++i)
            seeds.emplace_back(i, 0.25f * static_cast<float>((i % 7) - 3));
        ppisp.seed_exposure(seeds);
        const auto seeded_exp = cpu_copy(ppisp.exposure_params());

        // Empty visited population is a bitwise no-op.
        ppisp.project_visited_exposure();
        EXPECT_EQ(cpu_copy(ppisp.exposure_params()), seeded_exp);

        // Step only frames 0, 1, 2 with distinct gradients, then set exact test exposures.
        const auto rgb = Tensor::full({3, 8, 8}, 0.5f, Device::CUDA);
        const auto grad_pos = Tensor::full({3, 8, 8}, 0.1f, Device::CUDA);
        for (int f = 0; f < 3; ++f) {
            ppisp.zero_grad();
            (void)ppisp.backward(rgb, grad_pos, f % 2, f);
            ppisp.optimizer_step(/*zero_grad_after=*/true);
            ppisp.scheduler_step();
        }
        auto exp_vec = cpu_copy(ppisp.exposure_params());
        exp_vec[0] = 0.50f;
        exp_vec[1] = -0.25f;
        exp_vec[2] = 0.125f;
        ppisp.exposure_params().copy_from(Tensor::from_vector(exp_vec, {500}, Device::CUDA));

        const auto color_before = cpu_copy(ppisp.color_params());
        const auto vig_before = cpu_copy(ppisp.vignetting_params());
        const auto crf_before = cpu_copy(ppisp.crf_params());

        // At step_ == 3, completed == 4 == visited_center_period -> triggers exact centering of {0, 1, 2}.
        ppisp.project_visited_exposure_if_due();
        EXPECT_FALSE(ppisp.has_projection_error());

        const auto after = cpu_copy(ppisp.exposure_params());
        // Mean of {0.5, -0.25, 0.125} is 0.125 -> expected {0.375, -0.375, 0.0}.
        EXPECT_NEAR(after[0], 0.375f, 1e-6f);
        EXPECT_NEAR(after[1], -0.375f, 1e-6f);
        EXPECT_NEAR(after[2], 0.0f, 1e-6f);
        for (size_t i = 3; i < 500; ++i) {
            EXPECT_EQ(after[i], seeded_exp[i]) << "untouched frame " << i << " shifted";
        }
        EXPECT_EQ(cpu_copy(ppisp.color_params()), color_before);
        EXPECT_EQ(cpu_copy(ppisp.vignetting_params()), vig_before);
        EXPECT_EQ(cpu_copy(ppisp.crf_params()), crf_before);

        // Nonfinite eligible exposure sets projection error flag and leaves all exposures untouched.
        auto bad_vec = after;
        bad_vec[1] = std::numeric_limits<float>::quiet_NaN();
        ppisp.exposure_params().copy_from(Tensor::from_vector(bad_vec, {500}, Device::CUDA));
        ppisp.project_visited_exposure();
        EXPECT_TRUE(ppisp.has_projection_error());
        const auto after_bad = cpu_copy(ppisp.exposure_params());
        EXPECT_EQ(after_bad[0], after[0]);
        EXPECT_EQ(after_bad[2], after[2]);
        EXPECT_EQ(after_bad[3], after[3]);
    }

    TEST_F(PPISPProjectionTest, VisitedExposureCenteringSerializesV4AndIsolatesBoostedLidarPolicy) {
        PPISP::Config cfg;
        cfg.visited_exposure_centering = true;
        cfg.visited_center_period = 128u;
        PPISP src(1000, cfg);
        for (int i = 0; i < 500; ++i)
            src.register_frame(i, 0);
        src.finalize();

        std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
        src.serialize(stream);
        stream.seekg(0);
        PPISP dst(1000);
        dst.deserialize(stream);
        EXPECT_TRUE(dst.visited_exposure_centering());
        EXPECT_EQ(dst.visited_center_period(), 128u);
        EXPECT_FALSE(dst.exact_sparse_steps_restored());

        std::stringstream sparse_stream(std::ios::in | std::ios::out | std::ios::binary);
        src.serialize_sparse_steps(sparse_stream);
        sparse_stream.seekg(0);
        dst.deserialize_sparse_steps(sparse_stream);
        EXPECT_TRUE(dst.exact_sparse_steps_restored());

        // Boosted sparse Adam (LiDAR policy: exposure_lr_scale > 1.0) bypasses visit-schedule centering.
        PPISP::Config lidar_cfg;
        lidar_cfg.sparse_frame_adam = true;
        lidar_cfg.exposure_lr_scale = 20.0;
        lidar_cfg.visited_exposure_centering = true;
        lidar_cfg.visited_center_period = 1u;
        PPISP lidar(1000, lidar_cfg);
        for (int i = 0; i < 500; ++i)
            lidar.register_frame(i, 0);
        lidar.finalize();
        const auto rgb = Tensor::full({3, 8, 8}, 0.5f, Device::CUDA);
        const auto grad = Tensor::full({3, 8, 8}, 0.1f, Device::CUDA);
        (void)lidar.backward(rgb, grad, 0, 0);
        lidar.optimizer_step(/*zero_grad_after=*/true);
        const auto before = cpu_copy(lidar.exposure_params());
        lidar.project_visited_exposure_if_due();
        EXPECT_EQ(cpu_copy(lidar.exposure_params()), before);
    }

    TEST_F(PPISPProjectionTest, ApertureGuardsTightenBoundWhenPerFrameMasksExceedProbeCap) {
        using lfs::core::Camera;
        using lfs::core::CameraModelType;
        using lfs::core::param::MaskMode;
        using lfs::training::CalibrationCorrection;
        using lfs::training::compute_fisheye_aperture_bound_r2;
        using lfs::training::fisheye_mask_aperture_policy;
        using lfs::training::FisheyeCalibrationMargin;

        const Tensor eye = Tensor::eye(3, Device::CPU);
        const Tensor zero_t = Tensor::zeros({3}, Device::CPU);
        const Tensor empty_dist = Tensor::empty({0}, Device::CPU, lfs::core::DataType::Float32);

        // 70 unique valid PNG mask paths exceed the 64-file disk probe cap (mirroring per-frame Osmo masks).
        const auto temp_dir =
            std::filesystem::temp_directory_path() / "lfs_ppisp_aperture_guard_test";
        std::error_code ec;
        std::filesystem::remove_all(temp_dir, ec);
        std::filesystem::create_directories(temp_dir, ec);
        ASSERT_FALSE(ec);
        struct TempDirCleanup {
            std::filesystem::path dir;
            ~TempDirCleanup() {
                std::error_code rm_ec;
                std::filesystem::remove_all(dir, rm_ec);
            }
        } cleanup{temp_dir};

        // Write a valid 512x512 grayscale PNG with a centered r=0.48 circular aperture matching the camera
        // dimensions so subsets <= 64 files decode cleanly and tighten to 0.25, proving the 70-file fallback
        // is genuinely caused by the probe cap rather than image-decode failure.
        std::vector<unsigned char> tight_mask(512 * 512, 0u);
        for (int y = 0; y < 512; ++y) {
            for (int x = 0; x < 512; ++x) {
                const float dx = static_cast<float>(x) + 0.5f - 256.0f;
                const float dy = static_cast<float>(y) + 0.5f - 256.0f;
                if (dx * dx + dy * dy <= (0.48f * 512.0f) * (0.48f * 512.0f))
                    tight_mask[static_cast<size_t>(y) * 512u + static_cast<size_t>(x)] = 255u;
            }
        }
        const auto first_mask_path = temp_dir / "mask_0.png";
        ASSERT_TRUE(lfs::core::save_img_data(first_mask_path, {tight_mask.data(), 512, 512, 1}));

        std::vector<std::unique_ptr<Camera>> owned_cams;
        std::vector<const Camera*> cams;
        owned_cams.reserve(70);
        cams.reserve(70);
        for (int i = 0; i < 70; ++i) {
            const auto mask_path = temp_dir / ("mask_" + std::to_string(i) + ".png");
            if (i > 0) {
                std::filesystem::copy_file(first_mask_path, mask_path,
                                           std::filesystem::copy_options::overwrite_existing, ec);
                ASSERT_FALSE(ec);
            }
            auto cam = std::make_unique<Camera>(
                eye, zero_t, 150.0f, 150.0f, 256.0f, 256.0f, empty_dist, empty_dist,
                CameraModelType::FISHEYE,
                "frame_" + std::to_string(i) + ".jpg",
                std::filesystem::path{},
                mask_path,
                512, 512, i, /*camera_id=*/1);
            cam->set_has_image(false);
            ASSERT_TRUE(cam->has_mask());
            cams.push_back(cam.get());
            owned_cams.push_back(std::move(cam));
        }

        const auto policy = fisheye_mask_aperture_policy(MaskMode::Ignore, /*invert_masks=*/false, 0.5f);
        // A 10-camera subset decodes the real PNGs and tightens to 0.25 without guards.
        const std::vector<const Camera*> small_subset(cams.begin(), cams.begin() + 10);
        EXPECT_NEAR(compute_fisheye_aperture_bound_r2(small_subset, policy, /*resize_factor=*/1, /*max_width=*/0),
                    0.25f, 1e-5f);

        // Without aperture guards, exceeding 64 unique mask files falls back to rectangular 0.50.
        EXPECT_NEAR(compute_fisheye_aperture_bound_r2(cams, policy, /*resize_factor=*/1, /*max_width=*/0),
                    0.50f, 1e-5f);

        // Centered guard (r=0.48) without calibration warp tightens to the inscribed-circle 0.25 floor.
        const std::unordered_map<int, std::array<float, 3>> centered_guard{{1, {0.5f, 0.5f, 0.48f}}};
        EXPECT_NEAR(compute_fisheye_aperture_bound_r2(cams, policy, /*resize_factor=*/1, /*max_width=*/0,
                                                      &centered_guard),
                    0.25f, 1e-5f);

        // Off-center guard uses triangle inequality + 0.5px margin and stays conservatively >= max pixel r^2.
        const std::unordered_map<int, std::array<float, 3>> shifted_guard{{1, {0.55f, 0.52f, 0.48f}}};
        const float expected_r = std::hypot(0.05f, 0.02f) + 0.48f + 0.5f / 512.0f;
        const float shifted_r2 = compute_fisheye_aperture_bound_r2(
            cams, policy, /*resize_factor=*/1, /*max_width=*/0, &shifted_guard);
        EXPECT_NEAR(shifted_r2, expected_r * expected_r, 1e-5f);
        EXPECT_LT(shifted_r2, 0.35f);

        // Per-frame calibration warp expands the effective support so a destination pixel at (441, 441)
        // (r^2 = 0.262529) sampling an active mask pixel inside r_norm = 0.48 remains protected above 0.50.
        const FisheyeCalibrationMargin per_frame_margin{
            .solver_reach_frac = CalibrationCorrection::kPerFrameReach,
            .loaded_max_mrad = 0.0f};
        const float expected_warped_r =
            (0.48f + 0.5f / 512.0f) + (CalibrationCorrection::kPerFrameReach * 512.0f + 1.5f) / 512.0f;
        const float warped_r2 = compute_fisheye_aperture_bound_r2(
            cams, policy, /*resize_factor=*/1, /*max_width=*/0, &centered_guard, per_frame_margin);
        EXPECT_NEAR(warped_r2, expected_warped_r * expected_warped_r, 1e-5f);
        constexpr float kWarpedDestPixelR2 =
            ((441.5f - 256.0f) / 512.0f) * ((441.5f - 256.0f) / 512.0f) * 2.0f;
        EXPECT_GT(warped_r2, kWarpedDestPixelR2);
        EXPECT_LT(warped_r2, 0.35f);
        // Verify projection with warped_r2 keeps falloff >= 0.50 at destination pixel (441, 441).
        {
            std::vector<float> vig = {
                0.0f, 0.0f, -2.0f, 0.0f, 0.0f,
                0.0f, 0.0f, -2.0f, 0.0f, 0.0f,
                0.0f, 0.0f, -2.0f, 0.0f, 0.0f};
            auto vig_gpu = Tensor::from_vector(vig, lfs::core::TensorShape({vig.size()}), Device::CUDA);
            auto zeros = [&] { return Tensor::zeros({vig.size()}, Device::CUDA); };
            auto exp_avg = zeros(), exp_avg_sq = zeros(), grad = zeros();
            lfs::training::kernels::launch_ppisp_vignetting_step(
                vig_gpu.ptr<float>(), exp_avg.ptr<float>(), exp_avg_sq.ptr<float>(), grad.ptr<float>(), 1, 2e-3f,
                0.9f, 0.999f, 10.0f, 31.6f, 1e-15f, warped_r2, 0.50f, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto proj = cpu_copy(vig_gpu);
            const float falloff_at_dest = 1.0f + proj[2] * kWarpedDestPixelR2;
            EXPECT_GE(falloff_at_dest, 0.50f);
        }

        // Shared per-lens calibration (kSharedReach = 0.0030) stays tight at 0.25 on centered 512x512,
        // and expands tightly on an off-center guard.
        const FisheyeCalibrationMargin shared_margin{
            .solver_reach_frac = CalibrationCorrection::kSharedReach,
            .loaded_max_mrad = 0.0f};
        EXPECT_NEAR(compute_fisheye_aperture_bound_r2(cams, policy, /*resize_factor=*/1, /*max_width=*/0,
                                                      &centered_guard, shared_margin),
                    0.25f, 1e-5f);
        const float expected_shared_shifted_r =
            expected_r + (CalibrationCorrection::kSharedReach * 512.0f + 1.5f) / 512.0f;
        EXPECT_NEAR(compute_fisheye_aperture_bound_r2(cams, policy, /*resize_factor=*/1, /*max_width=*/0,
                                                      &shifted_guard, shared_margin),
                    expected_shared_shifted_r * expected_shared_shifted_r, 1e-5f);

        // Loaded checkpoint field norm in mrad uses fx * 0.001f (100 mrad * 0.001 * 150 = 15 px, not 15000 px).
        const FisheyeCalibrationMargin loaded_margin{
            .solver_reach_frac = CalibrationCorrection::kSharedReach,
            .loaded_max_mrad = 100.0f};
        const float expected_loaded_r = (0.48f + 0.5f / 512.0f) + (15.0f + 1.5f) / 512.0f;
        const float loaded_r2 = compute_fisheye_aperture_bound_r2(
            cams, policy, /*resize_factor=*/1, /*max_width=*/0, &centered_guard, loaded_margin);
        EXPECT_NEAR(loaded_r2, expected_loaded_r * expected_loaded_r, 1e-5f);
        EXPECT_LT(loaded_r2, 0.30f);

        // Non-finite or negative calibration margin falls back conservatively to rectangular 0.50.
        const FisheyeCalibrationMargin nonfinite_margin{
            .solver_reach_frac = CalibrationCorrection::kSharedReach,
            .loaded_max_mrad = std::numeric_limits<float>::infinity()};
        EXPECT_NEAR(compute_fisheye_aperture_bound_r2(cams, policy, /*resize_factor=*/1, /*max_width=*/0,
                                                      &centered_guard, nonfinite_margin),
                    0.50f, 1e-5f);

        // Per-slot anisotropic loaded field displacement preserves exact pre-save bounds on
        // multi-lens and unequal-focal datasets AND expands accurately when loaded > solver reach:
        // - Lens A (fx=125, fy=250, slot 0 = (200, 0) mrad -> exact 25.0 px <= 25.6 px, NOT 50 px)
        // - Lens B (fx=250, fy=250, slot 1 = (0, 0) mrad -> 0 px)
        // - Lens A loaded-dominant (slot 0 = (400, 0) mrad -> exact 50.0 px > 25.6 px, NOT 100 px)
        {
            Camera lens_a(
                eye, zero_t, 125.0f, 250.0f, 256.0f, 256.0f, empty_dist, empty_dist,
                CameraModelType::FISHEYE, "lens_a.jpg", std::filesystem::path{}, first_mask_path,
                512, 512, /*uid=*/0, /*camera_id=*/1);
            Camera lens_b(
                eye, zero_t, 250.0f, 250.0f, 256.0f, 256.0f, empty_dist, empty_dist,
                CameraModelType::FISHEYE, "lens_b.jpg", std::filesystem::path{}, first_mask_path,
                512, 512, /*uid=*/1, /*camera_id=*/2);
            lens_a.set_has_image(false);
            lens_b.set_has_image(false);
            const std::vector<const Camera*> two_lenses{&lens_a, &lens_b};
            const std::unordered_map<int, std::array<float, 3>> two_guards{
                {1, {0.5f, 0.5f, 0.48f}},
                {2, {0.5f, 0.5f, 0.48f}}};
            const auto make_slot_field = [](const float dx0, const float dy0, const float dx1, const float dy1) {
                Tensor f = Tensor::zeros({2, CalibrationCorrection::grid, CalibrationCorrection::grid, 2}, Device::CPU);
                float* p = f.ptr<float>();
                p[0] = dx0;
                p[1] = dy0;
                const size_t stride = static_cast<size_t>(CalibrationCorrection::grid * CalibrationCorrection::grid * 2);
                p[stride + 0] = dx1;
                p[stride + 1] = dy1;
                return f;
            };

            CalibrationCorrection cc(2);
            cc.set_loaded_field_cpu(make_slot_field(200.0f, 0.0f, 0.0f, 0.0f));
            EXPECT_NEAR(cc.loaded_max_displacement_px_for_photo(0, 125.0f, 250.0f), 25.0f, 1e-5f);
            EXPECT_NEAR(cc.loaded_max_displacement_px_for_photo(1, 250.0f, 250.0f), 0.0f, 1e-5f);
            const FisheyeCalibrationMargin per_slot_margin{
                .solver_reach_frac = CalibrationCorrection::kPerFrameReach,
                .loaded_max_mrad = 0.0f,
                .tap_allowance_px = 1.5f,
                .per_camera_loaded_px = [&cc](const Camera& c, const int w, const int h) {
                    const float fx_w = c.focal_x() * (static_cast<float>(w) / static_cast<float>(c.camera_width()));
                    const float fy_h = c.focal_y() * (static_cast<float>(h) / static_cast<float>(c.camera_height()));
                    return cc.loaded_max_displacement_px_for_photo(c.photograph_uid(), fx_w, fy_h);
                }};
            const float restored_r2 = compute_fisheye_aperture_bound_r2(
                two_lenses, policy, /*resize_factor=*/1, /*max_width=*/0, &two_guards, per_slot_margin);
            const float fresh_r2 = compute_fisheye_aperture_bound_r2(
                two_lenses, policy, /*resize_factor=*/1, /*max_width=*/0, &two_guards, per_frame_margin);
            EXPECT_FLOAT_EQ(restored_r2, fresh_r2);
            EXPECT_LT(restored_r2, 0.29f);

            // Loaded-dominant anisotropic field (400 mrad along fx=125 -> 50 px > 25.6 px solver reach,
            // strictly < 100 px that max(fx, fy) would overestimate) must expand above fresh_r2.
            cc.set_loaded_field_cpu(make_slot_field(400.0f, 0.0f, 0.0f, 0.0f));
            EXPECT_NEAR(cc.loaded_max_displacement_px_for_photo(0, 125.0f, 250.0f), 50.0f, 1e-5f);
            const float loaded_dom_r2 = compute_fisheye_aperture_bound_r2(
                two_lenses, policy, /*resize_factor=*/1, /*max_width=*/0, &two_guards, per_slot_margin);
            const float expected_50px_r = (0.48f + 0.5f / 512.0f) + (50.0f + 1.5f) / 512.0f;
            EXPECT_NEAR(loaded_dom_r2, expected_50px_r * expected_50px_r, 1e-5f);
            EXPECT_GT(loaded_dom_r2, fresh_r2);
            EXPECT_LT(loaded_dom_r2, 0.35f);
        }

        // Aligned validation cameras use per-frame reach + kAlignedEvalPyramidAllowancePx (40.0 px)
        // when camera masks exclusively cover evaluation, and fall back to full rectangular 0.50 when
        // evaluation scores outside the camera mask (unmasked/inverted/override eval_mask).
        {
            const FisheyeCalibrationMargin val_aligned_margin{
                .solver_reach_frac = CalibrationCorrection::kPerFrameReach,
                .loaded_max_mrad = 0.0f,
                .tap_allowance_px = FisheyeCalibrationMargin::kAlignedEvalPyramidAllowancePx};
            const float val_r2 = compute_fisheye_aperture_bound_r2(
                small_subset, policy, /*resize_factor=*/1, /*max_width=*/0, /*aperture_guards=*/nullptr,
                val_aligned_margin);
            constexpr float kPyramidStencilR =
                0.48f + (CalibrationCorrection::kPerFrameReach * 512.0f + 38.89f) / 512.0f;
            EXPECT_GT(val_r2, kPyramidStencilR * kPyramidStencilR);
            EXPECT_LT(val_r2, 0.38f);

            // Real 1648x1648 mask (radius 750 px, aperture_guards = nullptr matching production val path):
            // worst-case eighth-resolution stencil + bicubic + pool tap reaches 750 + 82.4 + 38.89 = 871.29 px,
            // which FAILS with the old 28 px allowance and PASSES with kAlignedEvalPyramidAllowancePx (40 px).
            constexpr int kBigDim = 1648;
            constexpr float kBigMaskR = 750.0f;
            std::vector<unsigned char> big_mask(static_cast<size_t>(kBigDim) * kBigDim, 0u);
            for (int y = 0; y < kBigDim; ++y) {
                for (int x = 0; x < kBigDim; ++x) {
                    const float dx = static_cast<float>(x) + 0.5f - 824.0f;
                    const float dy = static_cast<float>(y) + 0.5f - 824.0f;
                    if (dx * dx + dy * dy <= kBigMaskR * kBigMaskR)
                        big_mask[static_cast<size_t>(y) * kBigDim + static_cast<size_t>(x)] = 255u;
                }
            }
            const auto big_mask_path = temp_dir / "big_val_mask_1648.png";
            ASSERT_TRUE(lfs::core::save_img_data(big_mask_path, {big_mask.data(), kBigDim, kBigDim, 1}));
            Camera big_val_cam(
                eye, zero_t, 500.0f, 500.0f, 824.0f, 824.0f, empty_dist, empty_dist,
                CameraModelType::FISHEYE, "big_val.jpg", std::filesystem::path{}, big_mask_path,
                kBigDim, kBigDim, /*uid=*/77, /*camera_id=*/7);
            big_val_cam.set_has_image(false);
            const std::vector<const Camera*> big_val_list{&big_val_cam};
            constexpr float kOuterTapR =
                kBigMaskR + CalibrationCorrection::kPerFrameReach * static_cast<float>(kBigDim) + 38.89f;
            constexpr float kOuterTapR2 = (kOuterTapR / static_cast<float>(kBigDim)) *
                                          (kOuterTapR / static_cast<float>(kBigDim));
            const FisheyeCalibrationMargin old_28px_margin{
                .solver_reach_frac = CalibrationCorrection::kPerFrameReach,
                .loaded_max_mrad = 0.0f,
                .tap_allowance_px = 28.0f};
            const float big_val_r2_old = compute_fisheye_aperture_bound_r2(
                big_val_list, policy, /*resize_factor=*/1, /*max_width=*/0, /*aperture_guards=*/nullptr,
                old_28px_margin);
            const float big_val_r2_new = compute_fisheye_aperture_bound_r2(
                big_val_list, policy, /*resize_factor=*/1, /*max_width=*/0, /*aperture_guards=*/nullptr,
                val_aligned_margin);
            EXPECT_LT(big_val_r2_old, kOuterTapR2);
            EXPECT_GT(big_val_r2_new, kOuterTapR2);

            const float unmasked_val_r2 = compute_fisheye_aperture_bound_r2(
                small_subset, lfs::training::FisheyeMaskAperturePolicy{}, /*resize_factor=*/1, /*max_width=*/0,
                /*aperture_guards=*/nullptr, val_aligned_margin);
            EXPECT_NEAR(unmasked_val_r2, 0.50f, 1e-5f);
        }

        // Unmasked camera must ignore aperture guards and retain full rectangular protection.
        Camera unmasked_cam(
            eye, zero_t, 150.0f, 150.0f, 256.0f, 256.0f, empty_dist, empty_dist,
            CameraModelType::FISHEYE, "unmasked.jpg", std::filesystem::path{}, std::filesystem::path{},
            512, 512, 999, /*camera_id=*/1);
        const std::vector<const Camera*> unmasked_list{&unmasked_cam};
        EXPECT_NEAR(compute_fisheye_aperture_bound_r2(unmasked_list, policy, /*resize_factor=*/1, /*max_width=*/0,
                                                      &centered_guard, per_frame_margin),
                    0.50f, 1e-5f);
    }

    // Catches widened aperture bounds leaving restored weights unprojected during controller distillation
    // (where the PPISP optimizer never steps) or advancing Adam step counts / moments during projection.
    TEST_F(PPISPProjectionTest, WidenedBoundProjectsRestoredWeightsImmediatelyForControllerForward) {
        PPISP::Config cfg{};
        cfg.train_crf = false;
        PPISP saved(1000, cfg);
        saved.register_frame(0, 1);
        saved.finalize();

        // Seed weights legal at r^2 = 0.25 (alpha0 = -2.0 -> falloff(0.25) = 0.50) but violating 0.50
        // at destination pixel (441, 441) (r^2 = 0.262529 -> falloff = 0.47494).
        const std::vector<float> old_vig = {
            0.0f, 0.0f, -2.0f, 0.0f, 0.0f,
            0.0f, 0.0f, -2.0f, 0.0f, 0.0f,
            0.0f, 0.0f, -2.0f, 0.0f, 0.0f};
        const_cast<Tensor&>(saved.vignetting_params())
            .copy_from(Tensor::from_vector(old_vig, saved.vignetting_params().shape(), Device::CUDA));

        std::stringstream ckpt;
        saved.serialize(ckpt);

        PPISP resumed(1000, cfg);
        resumed.register_frame(0, 1);
        resumed.finalize();
        resumed.deserialize(ckpt);
        const int64_t step_before = resumed.get_step();

        const auto white = Tensor::full({3, 512, 512}, 1.0f, Device::CUDA);
        const auto ctrl_identity = Tensor::zeros({1, 9}, Device::CUDA);
        const size_t dest_idx = static_cast<size_t>(441) * 512u + 441u;

        // Before projection, controller forward at (441, 441) violates the 0.50 falloff floor.
        const auto unprojected = resumed.apply_with_controller_params(white, ctrl_identity, /*camera_idx=*/0);
        const auto unproj_px = cpu_copy(unprojected);
        EXPECT_LT(unproj_px[dest_idx], 0.48f);

        // Widening the bound and projecting immediately enforces falloff >= 0.50 before any optimizer step.
        constexpr float kWarpedBoundR2 = 0.285056f;
        resumed.set_vignetting_bounds(kWarpedBoundR2, 0.50f, /*radius_weighted_reg=*/true,
                                      /*include_center_offset=*/true);
        resumed.project_vignetting_bounds();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        EXPECT_EQ(resumed.get_step(), step_before);
        const auto projected_vig = cpu_copy(resumed.vignetting_params());
        for (int ch = 0; ch < 3; ++ch) {
            EXPECT_NEAR(1.0f + projected_vig[ch * 5 + 2] * kWarpedBoundR2, 0.50f, 1e-6f);
        }

        const auto projected = resumed.apply_with_controller_params(white, ctrl_identity, /*camera_idx=*/0);
        const auto proj_px = cpu_copy(projected);
        for (int c = 0; c < 3; ++c) {
            EXPECT_GE(proj_px[static_cast<size_t>(c) * 512u * 512u + dest_idx], 0.50f);
        }

        // Re-projecting already-legal weights is a bit-exact no-op.
        resumed.project_vignetting_bounds();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(cpu_copy(resumed.vignetting_params()), projected_vig);
    }

} // namespace
