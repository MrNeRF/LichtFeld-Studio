/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "components/bilateral_grid.hpp"
#include "components/ppisp.hpp"
#include "core/image_io.hpp"
#include "core/tensor.hpp"
#include "cuda_backend_test.hpp"
#include "lfs/kernels/ssim.cuh"
#include "lfs/training/ops/appearance.hpp"
#include "training/kernels/ppisp.cuh"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::Tensor;
    using lfs::gpu_ops::AppearanceGate;
    using lfs::training::BilateralGrid;
    using lfs::training::BilateralGridParameterization;
    using lfs::training::PPISP;
    using namespace lfs::training::kernels;

    Tensor load_chw(const std::filesystem::path& path) {
        auto [pixels, width, height, channels] = lfs::core::load_image(path);
        if (!pixels)
            return {};
        const size_t hw = static_cast<size_t>(width) * height;
        std::vector<float> chw(3 * hw);
        for (size_t i = 0; i < hw; ++i) {
            for (size_t c = 0; c < 3; ++c)
                chw[c * hw + i] = static_cast<float>(pixels[i * channels + c]) / 255.0f;
        }
        lfs::core::free_image(pixels);
        return Tensor::from_vector(chw, {size_t{3}, static_cast<size_t>(height), static_cast<size_t>(width)},
                                   Device::CUDA);
    }

    Tensor wave(const lfs::core::TensorShape& shape, const float seed) {
        std::vector<float> values(shape.elements());
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = 0.2f * std::sin(seed * 0.31f * static_cast<float>(i + 3));
        return Tensor::from_vector(values, shape, Device::CUDA);
    }

    AppearanceGradientGate raw_gate(const AppearanceGate& gate) {
        return {gate.seal.is_valid() ? gate.seal.ptr<uint8_t>() : nullptr,
                gate.alpha.is_valid() ? gate.alpha.ptr<float>() : nullptr,
                gate.full_width, gate.full_height, gate.tile_x_offset, gate.tile_y_offset};
    }

    std::vector<float> host(const Tensor& tensor) { return tensor.cpu().contiguous().to_vector(); }

    void perturb(BilateralGrid& grid) {
        auto params = host(grid.grids());
        for (size_t i = 0; i < params.size(); ++i)
            params[i] += 0.08f * std::sin(0.17f * static_cast<float>(i + 1));
        grid.grids().copy_from(Tensor::from_vector(params, grid.grids().shape(), Device::CUDA));
    }

    float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
        if (a.size() != b.size())
            return std::numeric_limits<float>::infinity();
        float diff = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            const float d = std::abs(a[i] - b[i]);
            if (!std::isfinite(d))
                return std::numeric_limits<float>::infinity();
            diff = std::max(diff, d);
        }
        return diff;
    }

    // Two neighbouring frames of the first scene under the test data directory with quarter-resolution images.
    std::vector<std::filesystem::path> real_frames() {
        std::error_code error;
        std::vector<std::filesystem::path> scenes;
        for (const auto& entry : std::filesystem::directory_iterator(TEST_DATA_DIR, error)) {
            if (std::filesystem::is_directory(entry.path() / "images_4", error))
                scenes.push_back(entry.path() / "images_4");
        }
        std::sort(scenes.begin(), scenes.end());
        for (const auto& scene : scenes) {
            std::vector<std::filesystem::path> frames;
            for (const auto& entry : std::filesystem::directory_iterator(scene, error)) {
                const auto extension = entry.path().extension();
                if (extension == ".JPG" || extension == ".jpg")
                    frames.push_back(entry.path());
            }
            if (frames.size() >= 2) {
                std::sort(frames.begin(), frames.end());
                return {frames[0], frames[1]};
            }
        }
        return {};
    }
} // namespace

using AppearanceInPlace = lfs::test::CudaBackendTest;

// Fails if writing the output or the image gradient over its input changes the result, or if the grid gradient is
// taken after the image gradient overwrote the incoming one.
TEST_F(AppearanceInPlace, BilateralGridMatchesAllocatingPathsOnRealImage) {
    const auto frames = real_frames();
    if (frames.empty())
        GTEST_SKIP() << "no quarter-resolution images in " << TEST_DATA_DIR;
    const auto chw = load_chw(frames[0]);
    ASSERT_TRUE(chw.is_valid()) << frames[0];
    const auto hwc = chw.permute({1, 2, 0}).contiguous();
    for (const auto parameterization :
         {BilateralGridParameterization::Affine, BilateralGridParameterization::ExposureChroma}) {
        for (const auto& image : {chw, hwc}) {
            BilateralGrid grid(1, 16, 16, 8, 20, {}, parameterization);
            perturb(grid);

            const auto grad_output = wave(image.shape(), 13.0f);
            const auto grad = host(grid.backward(image, grad_output, 0));
            const auto grid_grad = host(grid.grad_slice());
            auto grad_in_place = grad_output.clone();
            grid.backward_in_place(image, grad_in_place, 0);
            EXPECT_EQ(host(grad_in_place), grad);
            EXPECT_LT(max_abs_diff(host(grid.grad_slice()), grid_grad), 5e-5f);
        }
    }
}

// Fails if the PPISP backward reads the incoming gradient after overwriting it, for the image or the parameter
// gradients.
TEST_F(AppearanceInPlace, PpispBackwardOverIncomingGradientMatchesOnRealImage) {
    const auto frames = real_frames();
    if (frames.empty())
        GTEST_SKIP() << "no quarter-resolution images in " << TEST_DATA_DIR;
    const auto image = load_chw(frames[0]);
    ASSERT_TRUE(image.is_valid()) << frames[0];
    PPISP ppisp(100);
    ppisp.register_frame(0, 0);
    ppisp.finalize();
    const auto exposure = wave(ppisp.exposure_params().shape(), 3.0f);
    const auto vignetting = wave(ppisp.vignetting_params().shape(), 5.0f);
    const auto color = wave(ppisp.color_params().shape(), 7.0f);
    const auto crf = wave(ppisp.crf_params().shape(), 9.0f);
    const auto grad_output = wave(image.shape(), 13.0f);

    const auto backward = [&](const Tensor& grad_rgb_out, Tensor& grad_rgb_in) {
        std::vector<Tensor> grads;
        for (const auto* param : {&exposure, &vignetting, &color, &crf})
            grads.push_back(Tensor::zeros(param->shape(), Device::CUDA));
        launch_ppisp_backward_chw(exposure.ptr<float>(), vignetting.ptr<float>(), color.ptr<float>(),
                                  crf.ptr<float>(), image.ptr<float>(), grad_rgb_out.ptr<float>(),
                                  grads[0].ptr<float>(), grads[1].ptr<float>(), grads[2].ptr<float>(),
                                  grads[3].ptr<float>(), grad_rgb_in.ptr<float>(), static_cast<int>(image.shape()[1]),
                                  static_cast<int>(image.shape()[2]), 1, 1, 0, 0);
        return grads;
    };
    auto grad_rgb = Tensor::empty(image.shape(), Device::CUDA);
    const auto param_grads = backward(grad_output, grad_rgb);
    auto grad_in_place = grad_output.clone();
    const auto param_grads_in_place = backward(grad_in_place, grad_in_place);

    EXPECT_EQ(host(grad_in_place), host(grad_rgb));
    for (size_t i = 0; i < param_grads.size(); ++i) {
        const auto expected = host(param_grads[i]);
        float scale = 1.0f;
        for (const float value : expected)
            scale = std::max(scale, std::abs(value));
        EXPECT_LT(max_abs_diff(host(param_grads_in_place[i]), expected), 1e-5f * scale) << "parameter " << i;
    }
}

// Fails if the trainer's exposure correction chain departs from the allocating one: grid applied over the PPISP
// output, the loss gradient overwritten in the loss arena, the PPISP output recomputed for the grid backward, and
// the raw-render gradient added last.
TEST_F(AppearanceInPlace, ExposureCorrectionChainMatchesAllocatingChainOnRealImages) {
    const auto frames = real_frames();
    if (frames.empty())
        GTEST_SKIP() << "no quarter-resolution images in " << TEST_DATA_DIR;
    const auto raw = load_chw(frames[0]);
    const auto gt = load_chw(frames[1]);
    ASSERT_TRUE(raw.is_valid() && gt.is_valid());
    ASSERT_EQ(raw.shape(), gt.shape());
    constexpr float ssim_weight = 0.2f;

    PPISP ppisp(100);
    ppisp.register_frame(0, 0);
    ppisp.finalize();
    ppisp.exposure_params().add_(wave(ppisp.exposure_params().shape(), 3.0f));
    ppisp.color_params().add_(wave(ppisp.color_params().shape(), 5.0f));
    BilateralGrid grid(1, 16, 16, 8, 20, {}, BilateralGridParameterization::ExposureChroma);
    perturb(grid);

    const auto ppisp_output = ppisp.apply(raw, 0, 0);
    auto corrected = grid.apply(ppisp_output, 0);
    corrected.clamp_(0.0f, 1.0f);
    DecoupledFusedL1SSIMWorkspace workspace;
    const auto [loss, ctx] = decoupled_fused_l1_ssim_forward(corrected, raw, gt, ssim_weight, workspace, true);
    const auto grad_corrected = decoupled_fused_l1_ssim_backward(ctx, workspace).grad_corrected.squeeze(0);
    auto raw_grad = Tensor::zeros(raw.shape(), Device::CUDA);
    accumulate_decoupled_raw_gradient(decoupled_raw_gradient(ctx), raw_grad);
    const auto grid_grad_rgb = grid.backward(ppisp_output, grad_corrected, 0);
    const auto grid_grad = host(grid.grad_slice());
    const auto expected = host(ppisp.backward(raw, grid_grad_rgb, 0, 0).add_(raw_grad));

    LossWorkspaceArena arena;
    auto& arena_workspace = arena.decoupled();
    const auto [arena_loss, arena_ctx] =
        decoupled_fused_l1_ssim_forward(corrected, raw, gt, ssim_weight, arena_workspace, true);
    auto render_grad = decoupled_fused_l1_ssim_backward(arena_ctx, arena_workspace).grad_corrected.squeeze(0);
    grid.backward_in_place(ppisp.apply(raw, 0, 0), render_grad, 0);
    EXPECT_LT(max_abs_diff(host(grid.grad_slice()), grid_grad), 5e-5f);
    ppisp.backward_in_place(raw, render_grad, 0, 0);
    accumulate_decoupled_raw_gradient(decoupled_raw_gradient(arena_ctx), render_grad);
    EXPECT_EQ(host(render_grad), expected);
}

// Fails if the raw gradient formed in the step scratch differs from the one added straight to the image gradient.
TEST_F(AppearanceInPlace, PrecomputedRawGradientMatchesTheAccumulatedOne) {
    const auto corrected = wave({3, 48, 64}, 1.0f).mul(0.2f).add(0.5f);
    const auto raw_image = wave({3, 48, 64}, 5.0f).mul(0.2f).add(0.5f);
    const auto target = wave({3, 48, 64}, 11.0f).mul(0.2f).add(0.5f);
    DecoupledFusedL1SSIMWorkspace workspace;
    const auto [loss, ctx] = decoupled_fused_l1_ssim_forward(corrected, raw_image, target, 0.2f, workspace, true);
    const auto base = decoupled_fused_l1_ssim_backward(ctx, workspace).grad_corrected.squeeze(0).clone();
    const auto raw = decoupled_raw_gradient(ctx);

    auto precomputed = raw;
    auto scratch = Tensor::full(base.shape(), 1234.0f, Device::CUDA);
    compute_decoupled_raw_gradient(raw, scratch);
    precomputed.precomputed = scratch;

    auto accumulated = base.clone(), from_scratch = base.clone();
    accumulate_decoupled_raw_gradient(raw, accumulated);
    accumulate_decoupled_raw_gradient(precomputed, from_scratch);
    EXPECT_LT(max_abs_diff(host(from_scratch), host(accumulated)), 1e-6f);
    EXPECT_GT(max_abs_diff(host(accumulated), host(base)), 0.0f);
}

// Fails if the seal lookup ignores tile offsets, excludes alpha-saturated/unsealed pixels, alters the RGB gradient,
// or if raw launchers/wrappers accept a seal without alpha or a tile overrunning seal bounds.
TEST_F(AppearanceInPlace, PpispSealGateMatchesZeroedUpstreamAndRejectsInvalidGates) {
    constexpr int tile_h = 4, tile_w = 5, full_h = 8, full_w = 9, off_x = 3, off_y = 2;
    const auto image = wave({3, tile_h, tile_w}, 1.0f).add_(0.5f);
    const auto grad_output = wave(image.shape(), 17.0f);
    std::vector<float> seal_values(static_cast<size_t>(full_h * full_w), 0.0f);
    for (const auto [x, y] : {std::pair{0, 0}, {4, 1}, {2, 2}, {1, 3}})
        seal_values[static_cast<size_t>((y + off_y) * full_w + x + off_x)] = 1.0f;
    const auto seal = Tensor::from_vector(seal_values, {size_t{full_h}, size_t{full_w}}, Device::CUDA).to(DataType::UInt8);
    std::vector<float> alpha_values(static_cast<size_t>(tile_h * tile_w), 0.2f);
    for (const auto [idx, val] : {std::pair{0, 0.4f}, {tile_w + 4, kSealSolidAlpha - 0.001f}, {2 * tile_w + 2, kSealSolidAlpha}, {3 * tile_w + 1, 0.0f}})
        alpha_values[static_cast<size_t>(idx)] = val;
    const auto alpha = Tensor::from_vector(alpha_values, {size_t{tile_h}, size_t{tile_w}}, Device::CUDA);
    const AppearanceGate gate{seal, alpha, full_w, full_h, off_x, off_y};

    PPISP ppisp(100);
    ppisp.register_frame(0, 0);
    ppisp.finalize();
    ppisp.exposure_params().add_(wave(ppisp.exposure_params().shape(), 3.0f));
    ppisp.color_params().add_(wave(ppisp.color_params().shape(), 7.0f));
    auto rgb_ungated = grad_output.clone(), rgb_gated = grad_output.clone();
    ppisp.backward_in_place(image, rgb_ungated, 0, 0);
    ppisp.backward_in_place(image, rgb_gated, 0, 0, gate);
    EXPECT_EQ(host(rgb_gated), host(rgb_ungated));

    const auto backward = [&](const Tensor& incoming, const AppearanceGate& g = {}) {
        Tensor rgb = Tensor::empty(image.shape(), Device::CUDA);
        std::vector<Tensor> p{Tensor::zeros(ppisp.exposure_params().shape(), Device::CUDA), Tensor::zeros(ppisp.vignetting_params().shape(), Device::CUDA),
                              Tensor::zeros(ppisp.color_params().shape(), Device::CUDA), Tensor::zeros(ppisp.crf_params().shape(), Device::CUDA)};
        launch_ppisp_backward_chw(ppisp.exposure_params().ptr<float>(), ppisp.vignetting_params().ptr<float>(), ppisp.color_params().ptr<float>(),
                                  ppisp.crf_params().ptr<float>(), image.ptr<float>(), incoming.ptr<float>(), p[0].ptr<float>(), p[1].ptr<float>(),
                                  p[2].ptr<float>(), p[3].ptr<float>(), rgb.ptr<float>(), tile_h, tile_w, 1, 1, 0, 0, nullptr, true, raw_gate(g));
        return std::pair{std::move(rgb), std::move(p)};
    };
    auto expected_values = host(grad_output);
    for (const int pixel : {0, tile_w + 4, 3 * tile_w + 1})
        for (int c = 0; c < 3; ++c)
            expected_values[static_cast<size_t>(c * tile_h * tile_w + pixel)] = 0.0f;
    const auto [ungated_rgb, ungated_params] = backward(grad_output);
    const auto [gated_rgb, gated_params] = backward(grad_output, gate);
    const auto [_, expected_params] = backward(Tensor::from_vector(expected_values, image.shape(), Device::CUDA));
    EXPECT_EQ(host(gated_rgb), host(ungated_rgb));

    bool excluded_nonzero = false;
    for (size_t i = 0; i < gated_params.size(); ++i) {
        const auto actual = host(gated_params[i]), expected = host(expected_params[i]);
        float scale = 1.0f;
        for (const float v : expected)
            scale = std::max(scale, std::abs(v));
        EXPECT_LT(max_abs_diff(actual, expected), 1e-6f * scale) << "parameter " << i;
        excluded_nonzero |= max_abs_diff(actual, host(ungated_params[i])) > 1e-6f;
    }
    EXPECT_TRUE(excluded_nonzero);

    auto exposure = Tensor::zeros(ppisp.exposure_params().shape(), Device::CUDA);
    auto warm_started = Tensor::zeros(ppisp.exposure_params().shape(), Device::CUDA, DataType::Int32);
    for (const AppearanceGate& bad : {
             AppearanceGate{.seal = seal, .full_width = full_w, .full_height = full_h},
             AppearanceGate{.seal = seal, .alpha = alpha, .full_width = full_w, .full_height = full_h, .tile_x_offset = 5},
             AppearanceGate{.seal = seal, .alpha = alpha, .full_width = full_w, .full_height = full_h, .tile_y_offset = 5}}) {
        EXPECT_THROW((void)backward(rgb_ungated, bad), std::runtime_error);
        EXPECT_THROW(launch_ppisp_warm_start_exposure_f32(image.ptr<float>(), image.ptr<float>(), alpha.ptr<float>(), nullptr, nullptr, nullptr, false,
                                                          exposure.ptr<float>(), warm_started.ptr<int32_t>(), nullptr, 0, tile_h * tile_w, tile_w, 1, 0.80f, 3.5f, nullptr, raw_gate(bad)),
                     std::runtime_error);
        EXPECT_THROW(ppisp.backward_in_place(image, rgb_ungated, 0, 0, bad), std::runtime_error);
        EXPECT_THROW(ppisp.warm_start_exposure_from_render(0, image, image, alpha, {}, {}, false, bad), std::runtime_error);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}
