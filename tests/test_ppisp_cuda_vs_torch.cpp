/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <algorithm>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <torch/torch.h>

#include "cuda_backend_test.hpp"
#include "training/kernels/ppisp.cuh"

namespace {

    constexpr float FORWARD_ATOL = 5e-6f;
    constexpr float BACKWARD_ATOL = 1e-4f;
    constexpr int DEFAULT_SEED = 42;

    const auto GPU_F32 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32);

    // clang-format off
const torch::Tensor COLOR_PINV_BLOCK_DIAG = torch::tensor({
    0.0480542f, -0.0043631f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    -0.0043631f, 0.0481283f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 0.0580570f, -0.0179872f, 0.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 0.0f, -0.0179872f, 0.0431061f, 0.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0433336f, -0.0180537f, 0.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 0.0f, -0.0180537f, 0.0580500f, 0.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0128369f, -0.0034654f,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, -0.0034654f, 0.0128158f,
}, torch::kFloat32).reshape({8, 8});
    // clang-format on

    torch::Tensor computeHomography(const torch::Tensor& color_params, const int frame_idx) {
        const auto cp = color_params[frame_idx];
        const auto block_diag = COLOR_PINV_BLOCK_DIAG.to(cp.device());
        const auto offsets = torch::matmul(cp, block_diag);

        const auto bd = offsets.slice(0, 0, 2);
        const auto rd = offsets.slice(0, 2, 4);
        const auto gd = offsets.slice(0, 4, 6);
        const auto nd = offsets.slice(0, 6, 8);

        const auto opts = torch::TensorOptions().device(cp.device()).dtype(torch::kFloat32);
        const auto s_b = torch::tensor({0.0f, 0.0f, 1.0f}, opts);
        const auto s_r = torch::tensor({1.0f, 0.0f, 1.0f}, opts);
        const auto s_g = torch::tensor({0.0f, 1.0f, 1.0f}, opts);
        const auto s_gray = torch::tensor({1.0f / 3.0f, 1.0f / 3.0f, 1.0f}, opts);

        const auto one = torch::ones({1}, opts).squeeze();
        const auto t_b = torch::stack({s_b[0] + bd[0], s_b[1] + bd[1], one});
        const auto t_r = torch::stack({s_r[0] + rd[0], s_r[1] + rd[1], one});
        const auto t_g = torch::stack({s_g[0] + gd[0], s_g[1] + gd[1], one});
        const auto t_gray = torch::stack({s_gray[0] + nd[0], s_gray[1] + nd[1], one});

        const auto T = torch::stack({t_b, t_r, t_g}, 1);

        const auto zero = torch::zeros({1}, opts).squeeze();
        const auto skew = torch::stack({torch::stack({zero, -t_gray[2], t_gray[1]}),
                                        torch::stack({t_gray[2], zero, -t_gray[0]}),
                                        torch::stack({-t_gray[1], t_gray[0], zero})});

        const auto M = torch::matmul(skew, T);
        const auto r0 = M[0], r1 = M[1], r2 = M[2];
        const auto lam01 = torch::cross(r0, r1);
        const auto lam02 = torch::cross(r0, r2);
        const auto lam12 = torch::cross(r1, r2);

        const auto n01 = (lam01 * lam01).sum();
        const auto n02 = (lam02 * lam02).sum();
        const auto n12 = (lam12 * lam12).sum();

        const auto lam =
            torch::where(n01 >= n02, torch::where(n01 >= n12, lam01, lam12), torch::where(n02 >= n12, lam02, lam12));

        const auto S_inv = torch::tensor({{-1.0f, -1.0f, 1.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}}, opts);
        auto H = torch::matmul(torch::matmul(T, torch::diag(lam)), S_inv);
        return H / (H[2][2] + 1e-10f);
    }

    torch::Tensor computeVignettingFalloff(const torch::Tensor& vig_params, const int height, const int width,
                                           const torch::Device& device) {
        const auto opts = torch::TensorOptions().device(device).dtype(torch::kFloat32);
        const auto y_coords = torch::arange(height, opts).unsqueeze(1).expand({height, width});
        const auto x_coords = torch::arange(width, opts).unsqueeze(0).expand({height, width});

        const float res_max = static_cast<float>(std::max(width, height));
        const auto u = (x_coords + 0.5f - width * 0.5f) / res_max;
        const auto v = (y_coords + 0.5f - height * 0.5f) / res_max;

        const auto optical_center = vig_params.slice(0, 0, 2);
        const auto alphas = vig_params.slice(0, 2, 5);

        const auto delta_u = u - optical_center[0];
        const auto delta_v = v - optical_center[1];
        const auto r2 = delta_u * delta_u + delta_v * delta_v;

        auto falloff = torch::ones_like(r2);
        auto r2_pow = r2.clone();
        for (int i = 0; i < 3; ++i) {
            falloff = falloff + alphas[i] * r2_pow;
            r2_pow = r2_pow * r2;
        }
        return falloff.clamp(0.0f, 1.0f);
    }

    torch::Tensor ppispApplyTorch(const torch::Tensor& exposure_params, const torch::Tensor& vignetting_params,
                                  const torch::Tensor& color_params, const torch::Tensor& crf_params,
                                  const torch::Tensor& rgb_in, const int camera_idx, const int frame_idx) {
        const int height = rgb_in.size(1);
        const int width = rgb_in.size(2);
        const auto opts = torch::TensorOptions().device(rgb_in.device()).dtype(torch::kFloat32);
        auto rgb = rgb_in;

        if (frame_idx >= 0) {
            rgb = rgb * torch::pow(torch::tensor(2.0f, opts), exposure_params[frame_idx]);
        }

        if (camera_idx >= 0) {
            std::vector<torch::Tensor> channels;
            channels.reserve(3);
            for (int ch = 0; ch < 3; ++ch) {
                const auto falloff = computeVignettingFalloff(vignetting_params[camera_idx][ch], height, width, rgb.device());
                channels.push_back(rgb[ch] * falloff);
            }
            rgb = torch::stack(channels, 0);
        }

        if (frame_idx >= 0) {
            const auto H = computeHomography(color_params, frame_idx);
            rgb = rgb.clamp_min(0.0f);
            const auto r = rgb[0], g = rgb[1], b = rgb[2];
            const auto intensity = r + g + b;

            auto rgi = torch::stack({r, g, intensity}, 0).reshape({3, -1});
            rgi = torch::matmul(H, rgi).reshape({3, height, width});

            const auto scale = intensity / (rgi[2].clamp_min(0.0f) + 1e-5f);
            rgi = rgi * scale.unsqueeze(0);

            const auto r_out = rgi[0], g_out = rgi[1];
            rgb = torch::stack({r_out, g_out, rgi[2] - r_out - g_out}, 0);
        }

        if (camera_idx >= 0) {
            rgb = rgb.clamp(0.0f, 1.0f);
            // Keep exact black and the native zero derivative at zero, without
            // evaluating pow/log at zero in the unused autograd branch.
            const auto positive_power = [](const torch::Tensor& base, const torch::Tensor& exponent) {
                const auto positive = base.gt(0.0f);
                const auto safe_base = torch::where(positive, base, torch::ones_like(base));
                return torch::where(positive, torch::pow(safe_base, exponent), torch::zeros_like(base));
            };

            std::vector<torch::Tensor> channels;
            channels.reserve(3);
            for (int ch = 0; ch < 3; ++ch) {
                const auto crf = crf_params[camera_idx][ch];
                const auto toe = 0.3f + torch::nn::functional::softplus(crf[0]);
                const auto shoulder = 0.3f + torch::nn::functional::softplus(crf[1]);
                const auto gamma = 0.1f + torch::nn::functional::softplus(crf[2]);
                const auto center = torch::sigmoid(crf[3]);

                const auto lerp_val = toe + center * (shoulder - toe);
                const auto a = (shoulder * center) / lerp_val;
                const auto b_coef = 1.0f - a;

                const auto x = rgb[ch];
                const auto y_low = a * positive_power(x / center, toe);
                const auto y_high = 1.0f - b_coef * positive_power((1.0f - x) / (1.0f - center), shoulder);
                const auto y = torch::where(x <= center, y_low, y_high);
                channels.push_back(positive_power(y, gamma));
            }
            rgb = torch::stack(channels, 0);
        }

        return rgb;
    }

    struct TestParams {
        torch::Tensor exposure;
        torch::Tensor vignetting;
        torch::Tensor color;
        torch::Tensor crf;
    };

    TestParams createParams(const int num_cameras, const int num_frames, const int seed) {
        torch::manual_seed(seed);
        return {
            torch::empty({num_frames}, GPU_F32).uniform_(-0.5f, 0.5f),
            torch::empty({num_cameras, 3, 5}, GPU_F32).uniform_(-0.1f, 0.1f),
            torch::empty({num_frames, 8}, GPU_F32).uniform_(-0.1f, 0.1f),
            torch::empty({num_cameras, 3, 4}, GPU_F32).uniform_(-0.5f, 0.5f),
        };
    }

    torch::Tensor createImage(const int height, const int width, const int seed) {
        torch::manual_seed(seed);
        return torch::empty({3, height, width}, GPU_F32).uniform_(0.1f, 0.9f);
    }

    torch::Tensor runCudaForward(const TestParams& p, const torch::Tensor& rgb_in, const int height, const int width,
                                 const int camera_idx, const int frame_idx) {
        auto rgb_out = torch::empty_like(rgb_in);
        lfs::training::kernels::launch_ppisp_forward_chw_region(
            p.exposure.data_ptr<float>(), p.vignetting.data_ptr<float>(), p.color.data_ptr<float>(),
            p.crf.data_ptr<float>(), rgb_in.data_ptr<float>(), rgb_out.data_ptr<float>(), height, width, 0, 0, width, height,
            static_cast<int>(p.vignetting.size(0)), static_cast<int>(p.exposure.size(0)), camera_idx, frame_idx, nullptr);
        cudaDeviceSynchronize();
        return rgb_out;
    }

    struct BackwardGrads {
        torch::Tensor rgb_in;
        torch::Tensor exposure;
        torch::Tensor vignetting;
        torch::Tensor color;
        torch::Tensor crf;
    };

    BackwardGrads runCudaBackward(const TestParams& p, const torch::Tensor& rgb_in, const torch::Tensor& grad_out,
                                  const int height, const int width, const int camera_idx, const int frame_idx) {
        BackwardGrads g{
            torch::zeros_like(rgb_in),
            torch::zeros_like(p.exposure),
            torch::zeros_like(p.vignetting),
            torch::zeros_like(p.color),
            torch::zeros_like(p.crf),
        };

        lfs::training::kernels::launch_ppisp_backward_chw(
            p.exposure.data_ptr<float>(), p.vignetting.data_ptr<float>(), p.color.data_ptr<float>(),
            p.crf.data_ptr<float>(), rgb_in.data_ptr<float>(), grad_out.data_ptr<float>(), g.exposure.data_ptr<float>(),
            g.vignetting.data_ptr<float>(), g.color.data_ptr<float>(), g.crf.data_ptr<float>(), g.rgb_in.data_ptr<float>(),
            height, width, static_cast<int>(p.vignetting.size(0)), static_cast<int>(p.exposure.size(0)), camera_idx,
            frame_idx, nullptr);
        cudaDeviceSynchronize();
        return g;
    }

    class PPISPCudaVsTorchTest : public lfs::test::CudaBackendTest {};

    TEST_F(PPISPCudaVsTorchTest, NegativeRadianceDoesNotBecomeBrightRedOrYellow) {
        auto params = createParams(1, 1, DEFAULT_SEED);
        lfs::training::kernels::launch_ppisp_init_identity(
            params.exposure.data_ptr<float>(), params.vignetting.data_ptr<float>(),
            params.color.data_ptr<float>(), params.crf.data_ptr<float>(), 1, 1);
        // Issue #2127: the first two pixels used to become red and yellow.
        // Also exercise zero/positive sums with negative channels, black, and HDR.
        const auto rgb = torch::tensor({{-0.20f, -0.10f, -0.10f, -0.10f, -0.2f, 0.0f, 0.2f, 2.0f},
                                        {0.05f, -0.10f, 0.05f, 0.30f, -0.1f, 0.0f, 0.3f, 0.3f},
                                        {0.05f, 0.05f, 0.05f, 0.40f, -0.3f, 0.0f, 0.4f, 0.4f}},
                                       GPU_F32)
                             .reshape({3, 1, 8});
        for (const int camera : {-1, 0}) {
            const auto actual = runCudaForward(params, rgb, 1, 8, camera, 0);
            const auto expected = runCudaForward(params, rgb.clamp_min(0.0f), 1, 8, camera, 0);
            EXPECT_TRUE(torch::isfinite(actual).all().item<bool>());
            EXPECT_LT((actual - expected).abs().max().item<float>(), FORWARD_ATOL);
            EXPECT_LT(actual[0][0][0].item<float>(), 1e-5f);
            EXPECT_LT(actual[0][0][1].item<float>(), 1e-5f);
            EXPECT_LT(actual[1][0][1].item<float>(), 1e-5f);
            if (camera == -1)
                EXPECT_GT(actual[0][0][7].item<float>(), 1.9f);
        }
    }

    TEST_F(PPISPCudaVsTorchTest, NegativeRadianceGradientsMatchAutograd) {
        for (const int camera : {-1, 0}) {
            SCOPED_TRACE(camera);
            auto params = createParams(1, 1, DEFAULT_SEED);
            params.exposure.set_requires_grad(true);
            params.vignetting.set_requires_grad(true);
            params.color.set_requires_grad(true);
            params.crf.set_requires_grad(true);
            auto rgb = torch::tensor({{-0.20f, -0.10f, 0.20f, -0.3f, 1e-9f},
                                      {0.05f, -0.10f, -0.10f, -0.2f, 2e-9f},
                                      {0.05f, 0.05f, 0.40f, -0.1f, 3e-9f}},
                                     GPU_F32)
                           .reshape({3, 1, 5})
                           .set_requires_grad(true);
            const auto weights = torch::linspace(0.2f, 1.4f, 15, GPU_F32).reshape_as(rgb);
            const auto expected = ppispApplyTorch(params.exposure, params.vignetting, params.color,
                                                  params.crf, rgb, camera, 0);
            (expected * weights).sum().backward();
            const auto actual = runCudaBackward(params, rgb, weights, 1, 5, camera, 0);
            EXPECT_LT((actual.rgb_in - rgb.grad()).abs().max().item<float>(), BACKWARD_ATOL);
            EXPECT_LT((actual.exposure - params.exposure.grad()).abs().max().item<float>(), BACKWARD_ATOL);
            EXPECT_LT((actual.color - params.color.grad()).abs().max().item<float>(), BACKWARD_ATOL);
            if (camera >= 0) {
                EXPECT_LT((actual.vignetting - params.vignetting.grad()).abs().max().item<float>(), BACKWARD_ATOL);
                EXPECT_LT((actual.crf - params.crf.grad()).abs().max().item<float>(), BACKWARD_ATOL);
            }
            EXPECT_EQ(actual.rgb_in.masked_select(rgb.lt(0)).abs().max().item<float>(), 0.0f);
        }
    }

    TEST_F(PPISPCudaVsTorchTest, ForwardBasic) {
        const auto params = createParams(2, 5, DEFAULT_SEED);
        const auto rgb_in = createImage(64, 64, DEFAULT_SEED);

        const auto rgb_cuda = runCudaForward(params, rgb_in, 64, 64, 0, 0);
        const auto rgb_torch = ppispApplyTorch(params.exposure, params.vignetting, params.color, params.crf, rgb_in, 0, 0);

        const auto max_diff = torch::abs(rgb_cuda - rgb_torch).max().item<float>();
        EXPECT_LT(max_diff, FORWARD_ATOL);
    }

    TEST_F(PPISPCudaVsTorchTest, ForwardMultipleIterations) {
        for (int i = 0; i < 10; ++i) {
            const auto params = createParams(2, 5, DEFAULT_SEED + i);
            const auto rgb_in = createImage(64, 64, 100 + i);

            std::mt19937 gen(i);
            const int camera_idx = std::uniform_int_distribution<>(0, 1)(gen);
            const int frame_idx = std::uniform_int_distribution<>(0, 4)(gen);

            const auto rgb_cuda = runCudaForward(params, rgb_in, 64, 64, camera_idx, frame_idx);
            const auto rgb_torch =
                ppispApplyTorch(params.exposure, params.vignetting, params.color, params.crf, rgb_in, camera_idx, frame_idx);

            EXPECT_LT(torch::abs(rgb_cuda - rgb_torch).max().item<float>(), FORWARD_ATOL);
        }
    }

    TEST_F(PPISPCudaVsTorchTest, ForwardDifferentImageSizes) {
        const std::vector<std::pair<int, int>> sizes = {{32, 32}, {64, 64}, {128, 128}, {64, 128}, {256, 256}};
        const auto params = createParams(2, 5, DEFAULT_SEED);

        for (const auto& [h, w] : sizes) {
            const auto rgb_in = createImage(h, w, DEFAULT_SEED);
            const auto rgb_cuda = runCudaForward(params, rgb_in, h, w, 0, 0);
            const auto rgb_torch = ppispApplyTorch(params.exposure, params.vignetting, params.color, params.crf, rgb_in, 0, 0);
            EXPECT_LT(torch::abs(rgb_cuda - rgb_torch).max().item<float>(), FORWARD_ATOL);
        }
    }

    TEST_F(PPISPCudaVsTorchTest, ForwardIdentityParams) {
        auto params = createParams(2, 5, DEFAULT_SEED);
        params.exposure.zero_();
        params.vignetting.zero_();
        params.color.zero_();
        params.crf.zero_();

        const auto rgb_in = createImage(64, 64, DEFAULT_SEED);
        const auto rgb_cuda = runCudaForward(params, rgb_in, 64, 64, 0, 0);
        const auto rgb_torch = ppispApplyTorch(params.exposure, params.vignetting, params.color, params.crf, rgb_in, 0, 0);

        EXPECT_LT(torch::abs(rgb_cuda - rgb_torch).max().item<float>(), FORWARD_ATOL);
    }

    TEST_F(PPISPCudaVsTorchTest, ForwardNoCameraEffects) {
        const auto params = createParams(2, 5, DEFAULT_SEED);
        const auto rgb_in = createImage(64, 64, DEFAULT_SEED);

        const auto rgb_cuda = runCudaForward(params, rgb_in, 64, 64, -1, 0);
        const auto rgb_torch = ppispApplyTorch(params.exposure, params.vignetting, params.color, params.crf, rgb_in, -1, 0);

        EXPECT_LT(torch::abs(rgb_cuda - rgb_torch).max().item<float>(), FORWARD_ATOL);
    }

    TEST_F(PPISPCudaVsTorchTest, ForwardNoFrameEffects) {
        const auto params = createParams(2, 5, DEFAULT_SEED);
        const auto rgb_in = createImage(64, 64, DEFAULT_SEED);

        const auto rgb_cuda = runCudaForward(params, rgb_in, 64, 64, 0, -1);
        const auto rgb_torch = ppispApplyTorch(params.exposure, params.vignetting, params.color, params.crf, rgb_in, 0, -1);

        EXPECT_LT(torch::abs(rgb_cuda - rgb_torch).max().item<float>(), FORWARD_ATOL);
    }

    TEST_F(PPISPCudaVsTorchTest, BackwardBasic) {
        const auto params_cuda = createParams(2, 5, DEFAULT_SEED);
        auto params_torch = createParams(2, 5, DEFAULT_SEED);
        params_torch.exposure.set_requires_grad(true);
        params_torch.vignetting.set_requires_grad(true);
        params_torch.color.set_requires_grad(true);
        params_torch.crf.set_requires_grad(true);

        const auto rgb_cuda_in = createImage(64, 64, DEFAULT_SEED);
        auto rgb_torch_in = rgb_cuda_in.clone().set_requires_grad(true);

        const auto output =
            ppispApplyTorch(params_torch.exposure, params_torch.vignetting, params_torch.color, params_torch.crf, rgb_torch_in, 0, 0);

        torch::manual_seed(123);
        const auto grad_out = torch::randn_like(output);
        output.backward(grad_out);

        const auto g = runCudaBackward(params_cuda, rgb_cuda_in, grad_out, 64, 64, 0, 0);

        EXPECT_LE(torch::abs(g.rgb_in - rgb_torch_in.grad()).max().item<float>(), BACKWARD_ATOL);
        EXPECT_LE(torch::abs(g.exposure - params_torch.exposure.grad()).max().item<float>(), BACKWARD_ATOL);
        EXPECT_LE(torch::abs(g.vignetting - params_torch.vignetting.grad()).max().item<float>(), BACKWARD_ATOL);
        EXPECT_LE(torch::abs(g.color - params_torch.color.grad()).max().item<float>(), BACKWARD_ATOL);
        EXPECT_LE(torch::abs(g.crf - params_torch.crf.grad()).max().item<float>(), BACKWARD_ATOL);
    }

    TEST_F(PPISPCudaVsTorchTest, BackwardNoCameraEffects) {
        const auto params_cuda = createParams(2, 5, DEFAULT_SEED);
        auto params_torch = createParams(2, 5, DEFAULT_SEED);
        params_torch.exposure.set_requires_grad(true);
        params_torch.color.set_requires_grad(true);

        const auto rgb_cuda_in = createImage(64, 64, DEFAULT_SEED);
        auto rgb_torch_in = rgb_cuda_in.clone().set_requires_grad(true);

        const auto output =
            ppispApplyTorch(params_torch.exposure, params_torch.vignetting, params_torch.color, params_torch.crf, rgb_torch_in, -1, 0);

        torch::manual_seed(123);
        const auto grad_out = torch::randn_like(output);
        output.backward(grad_out);

        const auto g = runCudaBackward(params_cuda, rgb_cuda_in, grad_out, 64, 64, -1, 0);

        EXPECT_LE(torch::abs(g.rgb_in - rgb_torch_in.grad()).max().item<float>(), BACKWARD_ATOL);
        EXPECT_LE(torch::abs(g.exposure - params_torch.exposure.grad()).max().item<float>(), BACKWARD_ATOL);
        EXPECT_LE(torch::abs(g.color - params_torch.color.grad()).max().item<float>(), BACKWARD_ATOL);
    }

    TEST_F(PPISPCudaVsTorchTest, BackwardNoFrameEffects) {
        const auto params_cuda = createParams(2, 5, DEFAULT_SEED);
        auto params_torch = createParams(2, 5, DEFAULT_SEED);
        params_torch.vignetting.set_requires_grad(true);
        params_torch.crf.set_requires_grad(true);

        const auto rgb_cuda_in = createImage(64, 64, DEFAULT_SEED);
        auto rgb_torch_in = rgb_cuda_in.clone().set_requires_grad(true);

        const auto output =
            ppispApplyTorch(params_torch.exposure, params_torch.vignetting, params_torch.color, params_torch.crf, rgb_torch_in, 0, -1);

        torch::manual_seed(123);
        const auto grad_out = torch::randn_like(output);
        output.backward(grad_out);

        const auto g = runCudaBackward(params_cuda, rgb_cuda_in, grad_out, 64, 64, 0, -1);

        EXPECT_LE(torch::abs(g.rgb_in - rgb_torch_in.grad()).max().item<float>(), BACKWARD_ATOL);
        EXPECT_LE(torch::abs(g.vignetting - params_torch.vignetting.grad()).max().item<float>(), BACKWARD_ATOL);
        EXPECT_LE(torch::abs(g.crf - params_torch.crf.grad()).max().item<float>(), BACKWARD_ATOL);
    }

    TEST_F(PPISPCudaVsTorchTest, LargeImage) {
        const auto params = createParams(2, 5, DEFAULT_SEED);
        const auto rgb_in = createImage(256, 256, DEFAULT_SEED);

        const auto rgb_cuda = runCudaForward(params, rgb_in, 256, 256, 0, 0);
        const auto rgb_torch = ppispApplyTorch(params.exposure, params.vignetting, params.color, params.crf, rgb_in, 0, 0);

        EXPECT_LT(torch::abs(rgb_cuda - rgb_torch).max().item<float>(), FORWARD_ATOL);
    }

    TEST_F(PPISPCudaVsTorchTest, ManyCamerasFrames) {
        constexpr int NUM_CAMERAS = 10;
        constexpr int NUM_FRAMES = 50;

        const auto params = createParams(NUM_CAMERAS, NUM_FRAMES, DEFAULT_SEED);
        const auto rgb_in = createImage(64, 64, DEFAULT_SEED);

        std::mt19937 gen(DEFAULT_SEED);
        const int camera_idx = std::uniform_int_distribution<>(0, NUM_CAMERAS - 1)(gen);
        const int frame_idx = std::uniform_int_distribution<>(0, NUM_FRAMES - 1)(gen);

        const auto rgb_cuda = runCudaForward(params, rgb_in, 64, 64, camera_idx, frame_idx);
        const auto rgb_torch =
            ppispApplyTorch(params.exposure, params.vignetting, params.color, params.crf, rgb_in, camera_idx, frame_idx);

        EXPECT_LT(torch::abs(rgb_cuda - rgb_torch).max().item<float>(), FORWARD_ATOL);
    }

    TEST_F(PPISPCudaVsTorchTest, ExtremeAndNonFiniteParametersStayFinite) {
        auto params = createParams(1, 1, DEFAULT_SEED);
        params.exposure.fill_(1000.0f);
        params.vignetting.fill_(std::numeric_limits<float>::infinity());
        params.color.fill_(std::numeric_limits<float>::quiet_NaN());
        params.crf.select(2, 0).fill_(1000.0f);
        params.crf.select(2, 1).fill_(-1000.0f);
        params.crf.select(2, 2).fill_(1000.0f);
        params.crf.select(2, 3).fill_(1000.0f);
        params.crf.select(1, 1).select(1, 3).fill_(-1000.0f);
        params.crf.select(1, 2).select(1, 3).fill_(std::numeric_limits<float>::quiet_NaN());

        const auto rgb_in = createImage(8, 8, DEFAULT_SEED);
        const auto output = runCudaForward(params, rgb_in, 8, 8, 0, 0);
        EXPECT_TRUE(torch::isfinite(output).all().item<bool>());

        const auto grads = runCudaBackward(params, rgb_in, torch::ones_like(output), 8, 8, 0, 0);
        EXPECT_TRUE(torch::isfinite(grads.rgb_in).all().item<bool>());
        EXPECT_TRUE(torch::isfinite(grads.exposure).all().item<bool>());
        EXPECT_TRUE(torch::isfinite(grads.vignetting).all().item<bool>());
        EXPECT_TRUE(torch::isfinite(grads.color).all().item<bool>());
        EXPECT_TRUE(torch::isfinite(grads.crf).all().item<bool>());
        EXPECT_EQ(grads.exposure.item<float>(), 0.0f);
    }

    TEST_F(PPISPCudaVsTorchTest, AdamSanitizesNonFiniteParametersGradientsAndState) {
        auto params = torch::tensor(
            {std::numeric_limits<float>::quiet_NaN(), 1.0f}, GPU_F32);
        auto exp_avg = torch::tensor(
            {std::numeric_limits<float>::infinity(), 0.0f}, GPU_F32);
        auto exp_avg_sq = torch::tensor({-1.0f, 0.0f}, GPU_F32);
        auto grad = torch::tensor(
            {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}, GPU_F32);

        const lfs::training::kernels::PPISPAdamGroup group{
            .params = params.data_ptr<float>(),
            .exp_avg = exp_avg.data_ptr<float>(),
            .exp_avg_sq = exp_avg_sq.data_ptr<float>(),
            .grad = grad.data_ptr<float>(),
            .n = 2};
        lfs::training::kernels::launch_ppisp_adam_update_batched(
            group, {}, {}, {}, 1.0e-3f, 0.9f, 0.999f, 10.0f, 10.0f, 1.0e-8f, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        EXPECT_TRUE(torch::isfinite(params).all().item<bool>());
        EXPECT_TRUE(torch::isfinite(exp_avg).all().item<bool>());
        EXPECT_TRUE(torch::isfinite(exp_avg_sq).all().item<bool>());
        EXPECT_EQ(params[0].item<float>(), 0.0f);
        EXPECT_EQ(params[1].item<float>(), 1.0f);
        EXPECT_EQ(exp_avg.abs().max().item<float>(), 0.0f);
        EXPECT_EQ(exp_avg_sq.abs().max().item<float>(), 0.0f);
    }

    TEST_F(PPISPCudaVsTorchTest, NegativeHomographyZStaysFiniteAndMatchesFD) {
        // Saturated pixel + large negative neutral latent drives rgi_out.z < 0.
        // The colour-homography guard must keep the output finite and uninverted
        // (no sign flip from a negative denominator) and the VJP must match FD.
        auto params = createParams(1, 1, DEFAULT_SEED);
        params.exposure.zero_();
        params.vignetting.zero_();
        params.crf.zero_();
        params.color.zero_();
        params.color[0][6] = -8.0f;
        params.color[0][7] = -8.0f;

        auto rgb_in = torch::ones({3, 4, 4}, GPU_F32);
        const auto output = runCudaForward(params, rgb_in, 4, 4, 0, 0);
        EXPECT_TRUE(torch::isfinite(output).all().item<bool>());
        EXPECT_GE(output.min().item<float>(), 0.0f);
        EXPECT_LE(output.max().item<float>(), 1.0f + 1.0e-5f);

        auto grad_out = (2.0f * output).contiguous();
        const auto grads = runCudaBackward(params, rgb_in, grad_out, 4, 4, 0, 0);
        EXPECT_TRUE(torch::isfinite(grads.rgb_in).all().item<bool>());
        EXPECT_TRUE(torch::isfinite(grads.color).all().item<bool>());

        // CRF clamps the exploded colour-homography output, so colour-parameter
        // FDs are noise at the clip. Check rgb VJP instead; the unclipped
        // colour VJP is covered by BilateralGridExposureChromaTest.NegativeZ.
        constexpr float kEps = 1e-3f;
        auto rgb_host = rgb_in.clone();
        const auto rgb_grad = grads.rgb_in.contiguous();
        for (int i = 0; i < 3; ++i) {
            auto plus = rgb_host.clone();
            auto minus = rgb_host.clone();
            plus[i].add_(kEps);
            minus[i].add_(-kEps);
            const auto lp = runCudaForward(params, plus, 4, 4, 0, 0).square().sum().item<float>();
            const auto lm = runCudaForward(params, minus, 4, 4, 0, 0).square().sum().item<float>();
            const float numerical = (lp - lm) / (2.0f * kEps);
            const float analytical = rgb_grad[i].sum().item<float>();
            const float abs_diff = std::abs(analytical - numerical);
            if (std::max(std::abs(analytical), std::abs(numerical)) < 5e-3f && abs_diff < 5e-3f) {
                continue;
            }
            EXPECT_TRUE(abs_diff < 2.5e-2f ||
                        abs_diff <= 5e-2f * std::max({std::abs(analytical), std::abs(numerical), 1e-6f}))
                << "rgb[" << i << "] analytical=" << analytical << " numerical=" << numerical;
        }
    }

    TEST(PPISPCudaVsTorch, RestoringHighlightClampBreaksDeadZoneWithoutBreakingSaturation) {
        auto params = createParams(1, 1, DEFAULT_SEED);
        params.exposure.zero_();
        params.vignetting.zero_();
        params.color.zero_();
        // Identity CRF: softplus(0.766) + 0.3 ~= 1.0? Use exact values that yield identity CRF or neutral params.
        // Regardless of smooth CRF shape, at rgb_in = 1.20 > 1.0, forward clamps output to 1.0.
        params.crf.zero_();

        const auto rgb_over = torch::full({3, 4, 4}, 1.20f, GPU_F32);
        const auto grad_pos = torch::full({3, 4, 4}, +0.5f, GPU_F32); // loss wants pixel darker (GT < 1.0)
        const auto grad_neg = torch::full({3, 4, 4}, -0.5f, GPU_F32); // loss wants pixel brighter (GT == 1.0)

        auto run_bwd = [&](const torch::Tensor& rgb, const torch::Tensor& go, const bool restoring) {
            auto ge = torch::zeros_like(params.exposure);
            auto gv = torch::zeros_like(params.vignetting);
            auto gc = torch::zeros_like(params.color);
            auto gcrf = torch::zeros_like(params.crf);
            auto grgb = torch::zeros_like(rgb);
            lfs::training::kernels::launch_ppisp_backward_chw(
                params.exposure.data_ptr<float>(), params.vignetting.data_ptr<float>(),
                params.color.data_ptr<float>(), params.crf.data_ptr<float>(),
                rgb.data_ptr<float>(), go.data_ptr<float>(),
                ge.data_ptr<float>(), gv.data_ptr<float>(), gc.data_ptr<float>(), gcrf.data_ptr<float>(),
                grgb.data_ptr<float>(), 4, 4, 1, 1, 0, 0, nullptr, restoring);
            cudaDeviceSynchronize();
            return grgb;
        };

        // 1) Exact mode (restoring=false): dead zone above 1.0 gives exact zero regardless of sign.
        EXPECT_FLOAT_EQ(run_bwd(rgb_over, grad_pos, false).abs().max().item<float>(), 0.0f);
        EXPECT_FLOAT_EQ(run_bwd(rgb_over, grad_neg, false).abs().max().item<float>(), 0.0f);

        // 2) Restoring mode (restoring=true): grad_out > 0 passes through to pull rgb_in down;
        //    grad_out <= 0 remains exact zero so truly saturated highlights (HDR sun) stay untouched.
        const auto g_pull_down = run_bwd(rgb_over, grad_pos, true);
        EXPECT_NEAR(g_pull_down.min().item<float>(), 0.5f, 1e-4f);
        EXPECT_NEAR(g_pull_down.max().item<float>(), 0.5f, 1e-4f);
        EXPECT_FLOAT_EQ(run_bwd(rgb_over, grad_neg, true).abs().max().item<float>(), 0.0f);

        // 3) Convergence test: starting at 1.20 with target 0.87 converges back below 1.0 under restoring clamp
        //    while staying permanently trapped at 1.20 under exact clamp.
        auto x_exact = torch::full({3, 4, 4}, 1.20f, GPU_F32);
        auto x_restore = torch::full({3, 4, 4}, 1.20f, GPU_F32);
        constexpr float kTarget = 0.87f;
        for (int s = 0; s < 40; ++s) {
            const auto y_e = runCudaForward(params, x_exact, 4, 4, 0, 0);
            const auto y_r = runCudaForward(params, x_restore, 4, 4, 0, 0);
            x_exact = x_exact - 0.1f * run_bwd(x_exact, 2.0f * (y_e - kTarget), false);
            x_restore = x_restore - 0.1f * run_bwd(x_restore, 2.0f * (y_r - kTarget), true);
        }
        EXPECT_NEAR(x_exact.mean().item<float>(), 1.20f, 1e-5f);
        const auto y_final = runCudaForward(params, x_restore, 4, 4, 0, 0);
        EXPECT_NEAR(y_final.mean().item<float>(), kTarget, 2e-2f);
    }

} // namespace
