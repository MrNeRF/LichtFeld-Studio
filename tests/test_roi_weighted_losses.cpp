/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/tensor.hpp"
#include "training/kernels/depth_loss.hpp"
#include "training/kernels/normal_consistency_loss.hpp"
#include "training/kernels/normal_loss.hpp"
#include "training/losses/mask_loss.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace {

    using lfs::core::Device;
    using lfs::core::Tensor;

    struct DepthResult {
        Tensor loss;
        Tensor grad_depth;
        Tensor grad_alpha;
    };

    DepthResult run_depth_loss(
        const Tensor& depth,
        const Tensor& alpha,
        const Tensor& target,
        const lfs::training::kernels::DepthAnchor& anchor,
        const Tensor& pixel_weight = {}) {
        const int height = static_cast<int>(depth.shape()[0]);
        const int width = static_cast<int>(depth.shape()[1]);
        const cudaStream_t stream = depth.stream();
        DepthResult result{
            .loss = Tensor::empty({size_t{1}}, Device::CUDA),
            .grad_depth = Tensor::empty(depth.shape(), Device::CUDA),
            .grad_alpha = Tensor::empty(alpha.shape(), Device::CUDA)};
        auto partials = Tensor::empty(
            {lfs::training::kernels::depth_loss_partial_count(depth.numel())},
            Device::CUDA);
        result.loss.set_stream(stream);
        result.grad_depth.set_stream(stream);
        result.grad_alpha.set_stream(stream);
        partials.set_stream(stream);
        if (pixel_weight.is_valid()) {
            pixel_weight.sync_to_stream(stream);
        }

        lfs::training::kernels::launch_depth_loss(
            depth.ptr<float>(),
            alpha.ptr<float>(),
            target.ptr<float>(),
            result.grad_depth.ptr<float>(),
            result.grad_alpha.ptr<float>(),
            result.loss.ptr<float>(),
            partials.ptr<float>(),
            width,
            height,
            0.7f,
            0.2f,
            0.0f,
            &anchor,
            stream,
            pixel_weight.is_valid() ? pixel_weight.ptr<float>() : nullptr);
        return result;
    }

    struct NormalResult {
        Tensor loss;
        Tensor grad_normal;
    };

    NormalResult run_normal_loss(
        const Tensor& rendered,
        const Tensor& alpha,
        const Tensor& target,
        const Tensor& pixel_weight = {}) {
        const int height = static_cast<int>(alpha.shape()[0]);
        const int width = static_cast<int>(alpha.shape()[1]);
        const cudaStream_t stream = rendered.stream();
        NormalResult result{
            .loss = Tensor::empty({size_t{1}}, Device::CUDA),
            .grad_normal = Tensor::empty(rendered.shape(), Device::CUDA)};
        auto partials = Tensor::empty(
            {lfs::training::kernels::normal_loss_partial_count(alpha.numel())},
            Device::CUDA);
        result.loss.set_stream(stream);
        result.grad_normal.set_stream(stream);
        partials.set_stream(stream);
        if (pixel_weight.is_valid()) {
            pixel_weight.sync_to_stream(stream);
        }

        lfs::training::kernels::launch_normal_loss(
            rendered.ptr<float>(),
            alpha.ptr<float>(),
            target.ptr<float>(),
            result.grad_normal.ptr<float>(),
            result.loss.ptr<float>(),
            partials.ptr<float>(),
            width,
            height,
            0.4f,
            stream,
            pixel_weight.is_valid() ? pixel_weight.ptr<float>() : nullptr);
        return result;
    }

    struct ConsistencyResult {
        Tensor loss;
        Tensor grad_normal;
        Tensor grad_depth;
        Tensor grad_alpha;
        Tensor diagnostics;
    };

    ConsistencyResult run_consistency_loss(
        const Tensor& rendered_normal,
        const Tensor& depth,
        const Tensor& alpha,
        const Tensor& pixel_weight = {}) {
        const int height = static_cast<int>(depth.shape()[0]);
        const int width = static_cast<int>(depth.shape()[1]);
        const cudaStream_t stream = depth.stream();
        ConsistencyResult result{
            .loss = Tensor::empty({size_t{1}}, Device::CUDA),
            .grad_normal = Tensor::zeros(rendered_normal.shape(), Device::CUDA),
            .grad_depth = Tensor::zeros(depth.shape(), Device::CUDA),
            .grad_alpha = Tensor::zeros(alpha.shape(), Device::CUDA)};
        auto partials = Tensor::empty(
            {lfs::training::kernels::normal_consistency_partial_count(depth.numel())},
            Device::CUDA);
        result.loss.set_stream(stream);
        result.grad_normal.set_stream(stream);
        result.grad_depth.set_stream(stream);
        result.grad_alpha.set_stream(stream);
        partials.set_stream(stream);
        if (pixel_weight.is_valid()) {
            pixel_weight.sync_to_stream(stream);
        }

        lfs::training::kernels::launch_normal_consistency_loss(
            rendered_normal.ptr<float>(),
            depth.ptr<float>(),
            alpha.ptr<float>(),
            result.grad_normal.ptr<float>(),
            result.grad_depth.ptr<float>(),
            result.grad_alpha.ptr<float>(),
            result.loss.ptr<float>(),
            partials.ptr<float>(),
            width,
            height,
            20.0f,
            20.0f,
            static_cast<float>(width) * 0.5f,
            static_cast<float>(height) * 0.5f,
            0.3f,
            stream,
            pixel_weight.is_valid() ? pixel_weight.ptr<float>() : nullptr);
        return result;
    }

    ConsistencyResult run_prior_depth_loss(
        const Tensor& prior_normal,
        const Tensor& depth,
        const Tensor& alpha,
        const Tensor& pixel_weight = {}) {
        const int height = static_cast<int>(depth.shape()[0]);
        const int width = static_cast<int>(depth.shape()[1]);
        const cudaStream_t stream = depth.stream();
        ConsistencyResult result{
            .loss = Tensor::empty({size_t{1}}, Device::CUDA),
            .grad_normal = {},
            .grad_depth = Tensor::zeros(depth.shape(), Device::CUDA),
            .grad_alpha = Tensor::zeros(alpha.shape(), Device::CUDA)};
        auto partials = Tensor::empty(
            {lfs::training::kernels::normal_consistency_partial_count(depth.numel())},
            Device::CUDA);
        result.loss.set_stream(stream);
        result.grad_depth.set_stream(stream);
        result.grad_alpha.set_stream(stream);
        partials.set_stream(stream);
        if (pixel_weight.is_valid()) {
            pixel_weight.sync_to_stream(stream);
        }

        lfs::training::kernels::launch_normal_prior_depth_loss(
            prior_normal.ptr<float>(),
            depth.ptr<float>(),
            alpha.ptr<float>(),
            result.grad_depth.ptr<float>(),
            result.grad_alpha.ptr<float>(),
            result.loss.ptr<float>(),
            partials.ptr<float>(),
            width,
            height,
            20.0f,
            20.0f,
            static_cast<float>(width) * 0.5f,
            static_cast<float>(height) * 0.5f,
            0.3f,
            stream,
            pixel_weight.is_valid() ? pixel_weight.ptr<float>() : nullptr);
        result.diagnostics = partials;
        return result;
    }

    Tensor make_half_weight(const int height, const int width) {
        std::vector<float> values(static_cast<size_t>(height) * width, 1.0f);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width / 2; ++x) {
                values[static_cast<size_t>(y) * width + x] = 0.0f;
            }
        }
        return Tensor::from_vector(
            values,
            {static_cast<size_t>(height), static_cast<size_t>(width)},
            Device::CUDA);
    }

    void expect_tensors_near(
        const Tensor& actual,
        const Tensor& expected,
        const float tolerance) {
        ASSERT_EQ(actual.shape(), expected.shape());
        EXPECT_LE((actual - expected).abs().max().item<float>(), tolerance);
    }

    class RoiWeightedLossTest : public ::testing::Test {
    protected:
        void SetUp() override {
            int device_count = 0;
            ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
            if (device_count == 0) {
                GTEST_SKIP() << "No CUDA device available";
            }
        }
    };

} // namespace

TEST_F(RoiWeightedLossTest, DepthZeroWeightSuppressesOutsideGradientAndOnesMatchBaseline) {
    constexpr int height = 16;
    constexpr int width = 16;
    std::vector<float> depth_values(height * width);
    std::vector<float> target_values(height * width);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t idx = static_cast<size_t>(y) * width + x;
            depth_values[idx] = 1.5f + 0.02f * x + 0.01f * y;
            target_values[idx] = 0.35f + 0.004f * x - 0.002f * y;
        }
    }
    const auto depth = Tensor::from_vector(
        depth_values, {size_t{height}, size_t{width}}, Device::CUDA);
    const auto alpha = Tensor::ones({size_t{height}, size_t{width}}, Device::CUDA);
    const auto target = Tensor::from_vector(
        target_values, {size_t{height}, size_t{width}}, Device::CUDA);
    const auto ones = Tensor::ones({size_t{height}, size_t{width}}, Device::CUDA);
    const auto half_weight = make_half_weight(height, width);
    lfs::training::kernels::DepthAnchor anchor{
        .valid = true,
        .model = 0,
        .scale = 1.0f,
        .shift = 0.0f,
        .floor = 0.05f};

    const auto baseline = run_depth_loss(depth, alpha, target, anchor);
    const auto all_ones = run_depth_loss(depth, alpha, target, anchor, ones);
    const auto weighted = run_depth_loss(depth, alpha, target, anchor, half_weight);

    EXPECT_GT(baseline.loss.item<float>(), 0.0f);
    expect_tensors_near(all_ones.loss, baseline.loss, 1.0e-6f);
    expect_tensors_near(all_ones.grad_depth, baseline.grad_depth, 1.0e-6f);
    expect_tensors_near(all_ones.grad_alpha, baseline.grad_alpha, 1.0e-6f);
    EXPECT_EQ(
        weighted.grad_depth.slice(1, 0, width / 2).abs().max().item<float>(),
        0.0f);
    EXPECT_EQ(
        weighted.grad_alpha.slice(1, 0, width / 2).abs().max().item<float>(),
        0.0f);
}

TEST_F(RoiWeightedLossTest, NormalZeroWeightSuppressesOutsideGradientAndOnesMatchBaseline) {
    constexpr int height = 16;
    constexpr int width = 16;
    const size_t pixels = static_cast<size_t>(height) * width;
    std::vector<float> rendered_values(3 * pixels, 0.0f);
    std::vector<float> target_values(3 * pixels, 0.0f);
    std::fill(rendered_values.begin(), rendered_values.begin() + pixels, 1.0f);
    std::fill(target_values.begin() + 2 * pixels, target_values.end(), 1.0f);

    const auto rendered = Tensor::from_vector(
        rendered_values, {size_t{3}, size_t{height}, size_t{width}}, Device::CUDA);
    const auto target = Tensor::from_vector(
        target_values, {size_t{3}, size_t{height}, size_t{width}}, Device::CUDA);
    const auto alpha = Tensor::ones({size_t{height}, size_t{width}}, Device::CUDA);
    const auto ones = Tensor::ones({size_t{height}, size_t{width}}, Device::CUDA);
    const auto half_weight = make_half_weight(height, width);

    const auto baseline = run_normal_loss(rendered, alpha, target);
    const auto all_ones = run_normal_loss(rendered, alpha, target, ones);
    const auto weighted = run_normal_loss(rendered, alpha, target, half_weight);

    EXPECT_GT(baseline.loss.item<float>(), 0.0f);
    expect_tensors_near(all_ones.loss, baseline.loss, 1.0e-6f);
    expect_tensors_near(all_ones.grad_normal, baseline.grad_normal, 1.0e-6f);
    EXPECT_EQ(
        weighted.grad_normal.slice(2, 0, width / 2).abs().max().item<float>(),
        0.0f);
    EXPECT_GT(
        weighted.grad_normal.slice(2, width / 2, width).abs().max().item<float>(),
        0.0f);
}

TEST_F(RoiWeightedLossTest, NormalConsistencyUsesWeightedCentersAndOnesMatchBaseline) {
    constexpr int height = 16;
    constexpr int width = 16;
    const size_t pixels = static_cast<size_t>(height) * width;
    std::vector<float> depth_values(pixels);
    std::vector<float> normal_values(3 * pixels, 0.0f);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            depth_values[static_cast<size_t>(y) * width + x] =
                2.0f + 0.005f * x + 0.003f * y;
        }
    }
    std::fill(normal_values.begin(), normal_values.begin() + pixels, 0.2f);
    std::fill(normal_values.begin() + 2 * pixels, normal_values.end(), -0.98f);

    const auto rendered_normal = Tensor::from_vector(
        normal_values, {size_t{3}, size_t{height}, size_t{width}}, Device::CUDA);
    const auto depth = Tensor::from_vector(
        depth_values, {size_t{height}, size_t{width}}, Device::CUDA);
    const auto alpha = Tensor::ones({size_t{height}, size_t{width}}, Device::CUDA);
    const auto ones = Tensor::ones({size_t{height}, size_t{width}}, Device::CUDA);
    const auto half_weight = make_half_weight(height, width);

    const auto baseline = run_consistency_loss(rendered_normal, depth, alpha);
    const auto all_ones = run_consistency_loss(rendered_normal, depth, alpha, ones);
    const auto weighted =
        run_consistency_loss(rendered_normal, depth, alpha, half_weight);

    EXPECT_GT(baseline.loss.item<float>(), 0.0f);
    expect_tensors_near(all_ones.loss, baseline.loss, 1.0e-6f);
    expect_tensors_near(all_ones.grad_normal, baseline.grad_normal, 1.0e-6f);
    expect_tensors_near(all_ones.grad_depth, baseline.grad_depth, 1.0e-6f);
    expect_tensors_near(all_ones.grad_alpha, baseline.grad_alpha, 1.0e-6f);
    EXPECT_EQ(
        weighted.grad_normal.slice(2, 0, width / 2).abs().max().item<float>(),
        0.0f);
    EXPECT_GT(
        weighted.grad_normal.slice(2, width / 2, width).abs().max().item<float>(),
        0.0f);

    std::vector<float> prior_values(3 * pixels, 0.0f);
    std::fill(prior_values.begin(), prior_values.begin() + pixels, 0.3f);
    std::fill(prior_values.begin() + 2 * pixels, prior_values.end(), -0.95f);
    const auto prior_normal = Tensor::from_vector(
        prior_values, {size_t{3}, size_t{height}, size_t{width}}, Device::CUDA);
    const auto prior_baseline = run_prior_depth_loss(prior_normal, depth, alpha);
    const auto prior_all_ones =
        run_prior_depth_loss(prior_normal, depth, alpha, ones);
    EXPECT_GT(prior_baseline.loss.item<float>(), 0.0f);
    expect_tensors_near(prior_all_ones.loss, prior_baseline.loss, 1.0e-6f);
    expect_tensors_near(
        prior_all_ones.grad_depth, prior_baseline.grad_depth, 1.0e-6f);
    expect_tensors_near(
        prior_all_ones.grad_alpha, prior_baseline.grad_alpha, 1.0e-6f);
}

TEST_F(RoiWeightedLossTest, PriorDepthRequiresMinimumCountAndWeight) {
    using namespace lfs::training::kernels;
    namespace slots = normal_consistency_slots;
    constexpr int height = 16;
    constexpr int width = 16;
    constexpr size_t pixels = height * width;
    const auto depth = Tensor::full({size_t{height}, size_t{width}}, 2.0f, Device::CUDA);
    const auto alpha = Tensor::ones({size_t{height}, size_t{width}}, Device::CUDA);

    // Only prior validity limits the count; every selected centre has a valid
    // four-neighbour depth stencil. Include both unweighted and weighted gates.
    for (const int count : {1, 63, 64}) {
        for (const float pixel_weight : {1.0f, 0.25f, 0.24f}) {
            SCOPED_TRACE(::testing::Message() << "count=" << count << " weight=" << pixel_weight);
            std::vector<float> prior_values(3 * pixels, 0.0f);
            int remaining = count;
            for (int y = 1; y < height - 1 && remaining > 0; ++y) {
                for (int x = 1; x < width - 1 && remaining > 0; ++x, --remaining) {
                    const size_t idx = static_cast<size_t>(y) * width + x;
                    prior_values[idx] = 0.6f;
                    prior_values[2 * pixels + idx] = -0.8f;
                }
            }
            const auto prior = Tensor::from_vector(
                prior_values, {size_t{3}, size_t{height}, size_t{width}}, Device::CUDA);
            const auto weight = pixel_weight == 1.0f
                                    ? Tensor{}
                                    : Tensor::full({size_t{height}, size_t{width}}, pixel_weight, Device::CUDA);
            const auto result = run_prior_depth_loss(prior, depth, alpha, weight);
            const bool valid = count >= kNormalConsistencyMinValidCount &&
                               count * pixel_weight >= kNormalConsistencyMinValidWeight;
            const auto slot = [&](int index) {
                return result.diagnostics.slice(0, index, index + 1).item<float>();
            };
            EXPECT_FLOAT_EQ(slot(slots::kCount), static_cast<float>(count));
            EXPECT_FLOAT_EQ(slot(slots::kSumAlpha), count * pixel_weight);
            EXPECT_FLOAT_EQ(slot(slots::kValid), valid ? 1.0f : 0.0f);
            if (valid) {
                EXPECT_GT(slot(slots::kInvNorm), 0.0f);
                EXPECT_GT(result.loss.item<float>(), 0.0f);
                EXPECT_GT(result.grad_depth.abs().max().item<float>(), 0.0f);
                EXPECT_GT(result.grad_alpha.abs().max().item<float>(), 0.0f);
            } else {
                EXPECT_EQ(slot(slots::kInvNorm), 0.0f);
                EXPECT_EQ(result.loss.item<float>(), 0.0f);
                EXPECT_EQ(result.grad_depth.abs().max().item<float>(), 0.0f);
                EXPECT_EQ(result.grad_alpha.abs().max().item<float>(), 0.0f);
            }
        }
    }
}

TEST_F(RoiWeightedLossTest, ComposedUserMaskSuppressesAllNormalLossCenters) {
    constexpr int height = 16;
    constexpr int width = 16;
    constexpr size_t pixels = height * width;
    std::vector<float> rendered_values(3 * pixels, 0.0f);
    std::vector<float> prior_values(3 * pixels, 0.0f);
    std::fill(rendered_values.begin(), rendered_values.begin() + pixels, 0.6f);
    std::fill(rendered_values.begin() + 2 * pixels, rendered_values.end(), -0.8f);
    std::fill(prior_values.begin(), prior_values.begin() + pixels, -0.6f);
    std::fill(prior_values.begin() + 2 * pixels, prior_values.end(), -0.8f);
    const auto rendered = Tensor::from_vector(
        rendered_values, {size_t{3}, size_t{height}, size_t{width}}, Device::CUDA);
    const auto prior = Tensor::from_vector(
        prior_values, {size_t{3}, size_t{height}, size_t{width}}, Device::CUDA);
    const auto depth = Tensor::full({size_t{height}, size_t{width}}, 2.0f, Device::CUDA);
    const auto alpha = Tensor::ones({size_t{height}, size_t{width}}, Device::CUDA);
    // Independent oracle: invalidate normal loss centres instead of masking them.
    const auto half_weight = make_half_weight(height, width);
    const auto active_rendered = rendered * half_weight;
    const auto active_prior = prior * half_weight;

    for (const bool segment_and_ignore : {false, true}) {
        for (const bool with_roi : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "segment_and_ignore=" << segment_and_ignore
                                              << " roi=" << with_roi);
            std::vector<uint8_t> mask_values(pixels, 255);
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width / 2; ++x) {
                    // Segment/Ignore use binary inclusion; SegmentAndIgnore's
                    // nonzero ignore band must become exactly zero.
                    mask_values[static_cast<size_t>(y) * width + x] = segment_and_ignore ? 127 : 0;
                }
            }
            const auto mask = Tensor::from_blob(
                                  mask_values.data(), {size_t{height}, size_t{width}},
                                  Device::CPU, lfs::core::DataType::UInt8)
                                  .to(Device::CUDA);
            ASSERT_EQ(mask.dtype(), lfs::core::DataType::UInt8);
            ASSERT_EQ(mask.device(), Device::CUDA);
            const auto roi = with_roi
                                 ? Tensor::full({size_t{height}, size_t{width}}, 0.5f, Device::CUDA)
                                 : Tensor{};
            lfs::training::losses::MaskPreprocessWorkspace workspace;
            const auto weight = lfs::training::losses::fuse_photometric_mask_weight(
                workspace, mask, roi, segment_and_ignore, true);
            ASSERT_EQ(weight.dtype(), lfs::core::DataType::Float32);
            expect_tensors_near(weight, half_weight * (with_roi ? 0.5f : 1.0f), 0.0f);

            const auto normal = run_normal_loss(rendered, alpha, prior, weight);
            const auto normal_reference = run_normal_loss(rendered, alpha, active_prior, roi);
            const float normal_loss = normal.loss.item<float>();
            const float normal_grad_max = normal.grad_normal.abs().max().item<float>();
            const float ignored_normal_grad_max =
                normal.grad_normal.slice(2, 0, width / 2).abs().max().item<float>();
            EXPECT_GT(normal_loss, 0.0f);
            EXPECT_GT(normal_grad_max, 0.0f);
            EXPECT_EQ(ignored_normal_grad_max, 0.0f);
            expect_tensors_near(normal.loss, normal_reference.loss, 1.0e-6f);
            expect_tensors_near(normal.grad_normal, normal_reference.grad_normal, 1.0e-6f);

            const auto consistency = run_consistency_loss(rendered, depth, alpha, weight);
            // Independent oracle: zero alpha in the masked half so the unweighted
            // path rejects the exact same 4-neighbor stencils across the mask edge.
            const auto active_alpha = alpha * half_weight;
            const auto consistency_reference = run_consistency_loss(active_rendered, depth, active_alpha, roi);
            EXPECT_EQ(consistency.grad_normal.slice(2, 0, width / 2).abs().max().item<float>(), 0.0f);
            expect_tensors_near(consistency.grad_normal, consistency_reference.grad_normal, 1.0e-6f);
            const auto prior_depth = run_prior_depth_loss(prior, depth, alpha, weight);
            const auto prior_depth_reference = run_prior_depth_loss(active_prior, depth, active_alpha, roi);
            for (const auto& pair : {std::pair{consistency, consistency_reference},
                                     std::pair{prior_depth, prior_depth_reference}}) {
                const auto& actual = pair.first;
                const auto& reference = pair.second;
                EXPECT_GT(actual.loss.item<float>(), 0.0f);
                EXPECT_GT(actual.grad_depth.abs().max().item<float>(), 0.0f);
                EXPECT_GT(actual.grad_alpha.abs().max().item<float>(), 0.0f);
                expect_tensors_near(actual.loss, reference.loss, 1.0e-6f);
                expect_tensors_near(actual.grad_depth, reference.grad_depth, 1.0e-6f);
                expect_tensors_near(actual.grad_alpha, reference.grad_alpha, 1.0e-6f);
                // All 4 stencil neighbors are gated on pixel_weight > 0, so zero
                // gradients leak into the masked half [0, width / 2).
                EXPECT_EQ(actual.grad_depth.slice(1, 0, width / 2).abs().max().item<float>(), 0.0f);
                EXPECT_EQ(actual.grad_alpha.slice(1, 0, width / 2).abs().max().item<float>(), 0.0f);
            }
        }
    }
}

TEST_F(RoiWeightedLossTest, DepthLossFlatRenderMetricFloorFitGateAndConfidence) {
    using namespace lfs::training::kernels;
    constexpr int height = 16;
    constexpr int width = 16;
    const size_t pixels = static_cast<size_t>(height) * width;

    // 1. Flat render at 2.0m vs flat metric target at 2.2m must keep strong gradient via sigma_p floor.
    const auto flat_depth = Tensor::full({size_t{height}, size_t{width}}, 2.0f, Device::CUDA);
    const auto alpha = Tensor::ones({size_t{height}, size_t{width}}, Device::CUDA);
    const auto flat_target = Tensor::full({size_t{height}, size_t{width}}, 2.2f, Device::CUDA);
    DepthAnchor metric_anchor{
        .valid = true,
        .model = 1,
        .scale = 1.0f,
        .shift = 0.0f,
        .floor = 0.05f,
        .metric = true};
    const auto metric_res = run_depth_loss(flat_depth, alpha, flat_target, metric_anchor);
    EXPECT_GT(metric_res.loss.item<float>(), 1.0e-3f);
    // Rendered depth (2.0m) < target (2.2m), so dL/ddepth must be negative (push depth upward).
    EXPECT_LT(metric_res.grad_depth.mean().item<float>(), -1.0e-5f);

    // 2. Pixels with fit <= 0 must be excluded from kSumAlpha (denominator matches active valid set).
    std::vector<float> target_half_bad(pixels, 1.5f);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width / 2; ++x) {
            target_half_bad[static_cast<size_t>(y) * width + x] = 0.1f; // fit = 0.1 - 0.5 = -0.4 <= 0
        }
    }
    const auto target_bad = Tensor::from_vector(
        target_half_bad, {size_t{height}, size_t{width}}, Device::CUDA);
    DepthAnchor shift_anchor{
        .valid = true,
        .model = 0,
        .scale = 1.0f,
        .shift = -0.5f,
        .floor = 0.05f};
    auto partials_bad = Tensor::empty({depth_loss_partial_count(pixels)}, Device::CUDA);
    auto loss_bad = Tensor::empty({size_t{1}}, Device::CUDA);
    auto gd_bad = Tensor::empty({size_t{height}, size_t{width}}, Device::CUDA);
    auto ga_bad = Tensor::empty({size_t{height}, size_t{width}}, Device::CUDA);
    launch_depth_loss(
        flat_depth.ptr<float>(), alpha.ptr<float>(), target_bad.ptr<float>(),
        gd_bad.ptr<float>(), ga_bad.ptr<float>(), loss_bad.ptr<float>(),
        partials_bad.ptr<float>(), width, height, 0.7f, 0.0f, 0.0f, &shift_anchor,
        flat_depth.stream());
    EXPECT_FLOAT_EQ(
        partials_bad.slice(0, depth_loss_slots::kSumAlpha, depth_loss_slots::kSumAlpha + 1).item<float>(),
        static_cast<float>(pixels / 2));
    EXPECT_EQ(gd_bad.slice(1, 0, width / 2).abs().max().item<float>(), 0.0f);

    // 3. Uniform sub-unit confidence c = 0.20 must scale loss and grad_depth by exact 0.20.
    const auto conf_full = Tensor::ones({size_t{height}, size_t{width}}, Device::CUDA);
    const auto conf_mono = Tensor::full({size_t{height}, size_t{width}}, 0.20f, Device::CUDA);
    auto run_with_conf = [&](const Tensor& conf) {
        DepthResult out{
            .loss = Tensor::empty({size_t{1}}, Device::CUDA),
            .grad_depth = Tensor::empty(flat_depth.shape(), Device::CUDA),
            .grad_alpha = Tensor::empty(alpha.shape(), Device::CUDA)};
        auto p = Tensor::empty({depth_loss_partial_count(pixels)}, Device::CUDA);
        launch_depth_loss(
            flat_depth.ptr<float>(), alpha.ptr<float>(), flat_target.ptr<float>(),
            out.grad_depth.ptr<float>(), out.grad_alpha.ptr<float>(), out.loss.ptr<float>(),
            p.ptr<float>(), width, height, 0.7f, 0.0f, 0.0f, &metric_anchor,
            flat_depth.stream(), nullptr, nullptr, conf.ptr<float>());
        return out;
    };
    const auto res_full = run_with_conf(conf_full);
    const auto res_mono = run_with_conf(conf_mono);
    EXPECT_NEAR(res_mono.loss.item<float>(), 0.20f * res_full.loss.item<float>(), 1.0e-6f);
    expect_tensors_near(res_mono.grad_depth, res_full.grad_depth * 0.20f, 1.0e-6f);
}

TEST_F(RoiWeightedLossTest, DepthLossEquirectangularWrapsHorizontalSeam) {
    using namespace lfs::training::kernels;
    constexpr int height = 8;
    constexpr int width = 16;
    const size_t pixels = static_cast<size_t>(height) * width;
    std::vector<float> depth_vals(pixels, 2.0f);
    for (int y = 0; y < height; ++y) {
        for (int x = width / 2; x < width; ++x) {
            depth_vals[static_cast<size_t>(y) * width + x] = 2.6f;
        }
    }
    const auto depth = Tensor::from_vector(depth_vals, {size_t{height}, size_t{width}}, Device::CUDA);
    const auto alpha = Tensor::ones({size_t{height}, size_t{width}}, Device::CUDA);
    const auto target = Tensor::full({size_t{height}, size_t{width}}, 2.0f, Device::CUDA);
    DepthAnchor anchor{.valid = true, .model = 1, .scale = 1.0f, .shift = 0.0f, .floor = 0.05f, .metric = true};

    auto run_wrap = [&](const bool wrap_h) {
        DepthResult out{
            .loss = Tensor::empty({size_t{1}}, Device::CUDA),
            .grad_depth = Tensor::empty(depth.shape(), Device::CUDA),
            .grad_alpha = Tensor::empty(alpha.shape(), Device::CUDA)};
        auto p = Tensor::empty({depth_loss_partial_count(pixels)}, Device::CUDA);
        launch_depth_loss(
            depth.ptr<float>(), alpha.ptr<float>(), target.ptr<float>(),
            out.grad_depth.ptr<float>(), out.grad_alpha.ptr<float>(), out.loss.ptr<float>(),
            p.ptr<float>(), width, height, 1.0f, 1.0f, 0.0f, &anchor,
            depth.stream(), nullptr, nullptr, nullptr, wrap_h);
        return out;
    };
    const auto nowrap = run_wrap(false);
    const auto wrapped = run_wrap(true);
    // Wrapping couples the depth step across x = width - 1 <-> x = 0, increasing loss
    // and creating distinct gradients on both seam columns.
    EXPECT_GT(wrapped.loss.item<float>(), nowrap.loss.item<float>());
    EXPECT_GT((wrapped.grad_depth.slice(1, 0, 1) - nowrap.grad_depth.slice(1, 0, 1)).abs().max().item<float>(), 1.0e-5f);
    EXPECT_GT((wrapped.grad_depth.slice(1, width - 1, width) - nowrap.grad_depth.slice(1, width - 1, width)).abs().max().item<float>(), 1.0e-5f);
}

TEST_F(RoiWeightedLossTest, NormalLossAndPriorDepthRespectContinuousConfidence) {
    using namespace lfs::training::kernels;
    constexpr int height = 16;
    constexpr int width = 16;
    const size_t pixels = static_cast<size_t>(height) * width;
    std::vector<float> rendered_vals(3 * pixels, 0.0f);
    std::vector<float> prior_vals(3 * pixels, 0.0f);
    std::fill(rendered_vals.begin(), rendered_vals.begin() + pixels, 0.6f);
    std::fill(rendered_vals.begin() + 2 * pixels, rendered_vals.end(), -0.8f);
    std::fill(prior_vals.begin(), prior_vals.begin() + pixels, -0.6f);
    std::fill(prior_vals.begin() + 2 * pixels, prior_vals.end(), -0.8f);
    const auto rendered = Tensor::from_vector(rendered_vals, {size_t{3}, size_t{height}, size_t{width}}, Device::CUDA);
    const auto prior = Tensor::from_vector(prior_vals, {size_t{3}, size_t{height}, size_t{width}}, Device::CUDA);
    const auto depth = Tensor::full({size_t{height}, size_t{width}}, 2.0f, Device::CUDA);
    const auto alpha = Tensor::ones({size_t{height}, size_t{width}}, Device::CUDA);
    const auto conf_one = Tensor::ones({size_t{height}, size_t{width}}, Device::CUDA);
    const auto conf_quarter = Tensor::full({size_t{height}, size_t{width}}, 0.25f, Device::CUDA);

    auto run_n = [&](const Tensor& conf) {
        NormalResult out{
            .loss = Tensor::empty({size_t{1}}, Device::CUDA),
            .grad_normal = Tensor::empty(rendered.shape(), Device::CUDA)};
        auto p = Tensor::empty({normal_loss_partial_count(pixels)}, Device::CUDA);
        launch_normal_loss(
            rendered.ptr<float>(), alpha.ptr<float>(), prior.ptr<float>(),
            out.grad_normal.ptr<float>(), out.loss.ptr<float>(), p.ptr<float>(),
            width, height, 0.4f, rendered.stream(), nullptr, conf.ptr<float>());
        return out;
    };
    const auto n_full = run_n(conf_one);
    const auto n_quarter = run_n(conf_quarter);
    EXPECT_NEAR(n_quarter.loss.item<float>(), 0.25f * n_full.loss.item<float>(), 1.0e-6f);
    expect_tensors_near(n_quarter.grad_normal, n_full.grad_normal * 0.25f, 1.0e-6f);

    auto run_pd = [&](const Tensor& conf) {
        ConsistencyResult out{
            .loss = Tensor::empty({size_t{1}}, Device::CUDA),
            .grad_normal = {},
            .grad_depth = Tensor::zeros(depth.shape(), Device::CUDA),
            .grad_alpha = Tensor::zeros(alpha.shape(), Device::CUDA)};
        auto p = Tensor::empty({normal_consistency_partial_count(pixels)}, Device::CUDA);
        launch_normal_prior_depth_loss(
            prior.ptr<float>(), depth.ptr<float>(), alpha.ptr<float>(),
            out.grad_depth.ptr<float>(), out.grad_alpha.ptr<float>(),
            out.loss.ptr<float>(), p.ptr<float>(), width, height,
            20.0f, 20.0f, width * 0.5f, height * 0.5f, 0.3f,
            depth.stream(), nullptr, nullptr, false, conf.ptr<float>());
        return out;
    };
    const auto pd_full = run_pd(conf_one);
    const auto pd_quarter = run_pd(conf_quarter);
    EXPECT_NEAR(pd_quarter.loss.item<float>(), 0.25f * pd_full.loss.item<float>(), 1.0e-6f);
    expect_tensors_near(pd_quarter.grad_depth, pd_full.grad_depth * 0.25f, 1.0e-6f);

    // Mixed confidence (half LiDAR c=1.0, half mono fill c=0.25): effective support n_eff < N,
    // so high-confidence c=1.0 pixels keep strictly higher gradient than naive 1/N dilution
    // while maintaining exact 4:1 relative weighting against c=0.25 pixels.
    std::vector<float> mixed_vals(pixels, 0.25f);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width / 2; ++x) {
            mixed_vals[static_cast<size_t>(y) * width + x] = 1.0f;
        }
    }
    const auto conf_mixed = Tensor::from_vector(mixed_vals, {size_t{height}, size_t{width}}, Device::CUDA);
    const auto n_mixed = run_n(conf_mixed);
    const float g_hi = n_mixed.grad_normal.slice(2, 0, width / 2).abs().mean().item<float>();
    const float g_lo = n_mixed.grad_normal.slice(2, width / 2, width).abs().mean().item<float>();
    const float g_full = n_full.grad_normal.abs().mean().item<float>();
    EXPECT_NEAR(g_hi / g_lo, 4.0f, 1.0e-4f);
    EXPECT_GT(g_hi, 1.25f * g_full);
}

TEST_F(RoiWeightedLossTest, MetricHuberDepthLossFlatWallDeadbandOutlierMonoAndPairwise) {
    using namespace lfs::training::kernels;
    constexpr int height = 16;
    constexpr int width = 16;
    const size_t pixels = static_cast<size_t>(height) * width;
    const auto alpha = Tensor::full({size_t{height}, size_t{width}}, 0.8f, Device::CUDA);
    const auto target = Tensor::full({size_t{height}, size_t{width}}, 3.0f, Device::CUDA);

    auto run_metric = [&](const Tensor& depth_accum, const float weight, const MetricDepthLossOptions& opts,
                          const Tensor& conf = Tensor{}, const DepthRayGrid* ray = nullptr) {
        DepthResult out{
            .loss = Tensor::empty({size_t{1}}, Device::CUDA),
            .grad_depth = Tensor::empty(depth_accum.shape(), Device::CUDA),
            .grad_alpha = Tensor::empty(alpha.shape(), Device::CUDA)};
        auto p = Tensor::empty({depth_loss_partial_count(pixels)}, Device::CUDA);
        launch_metric_depth_loss(
            depth_accum.ptr<float>(), alpha.ptr<float>(), target.ptr<float>(),
            out.grad_depth.ptr<float>(), out.grad_alpha.ptr<float>(), out.loss.ptr<float>(),
            p.ptr<float>(), width, height, weight, opts, depth_accum.stream(), nullptr, ray,
            conf.is_valid() ? conf.ptr<float>() : nullptr);
        return out;
    };

    MetricDepthLossOptions opts{};
    // 1. Flat wall at Z = 3.0m rendered at 3.10m (+10cm):
    // sigma(3.0) = 0.02 + 0.015*3.0 = 0.065m; r_db = 0.08m; x = 0.08/0.065 = 1.23077 <= 1.345.
    const auto depth_10cm = Tensor::full({size_t{height}, size_t{width}}, 3.10f * 0.8f, Device::CUDA);
    const auto res_10cm = run_metric(depth_10cm, 1.0f, opts);
    const float sigma_lidar = 0.02f + 0.015f * 3.0f;
    const float x_10cm = 0.08f / sigma_lidar;
    const float expected_loss_10cm = 0.5f * x_10cm * x_10cm;
    const float expected_gd_10cm = (x_10cm / sigma_lidar) / (static_cast<float>(pixels) * 0.8f);
    EXPECT_NEAR(res_10cm.loss.item<float>(), expected_loss_10cm, 1e-5f);
    EXPECT_NEAR(res_10cm.grad_depth.mean().item<float>(), expected_gd_10cm, 1e-6f);
    EXPECT_NEAR(res_10cm.grad_alpha.mean().item<float>(), -expected_gd_10cm * 3.10f, 1e-5f);

    // 2. Inside +/-2cm deadband (3.015m): exact zero loss and zero gradients.
    const auto depth_dead = Tensor::full({size_t{height}, size_t{width}}, 3.015f * 0.8f, Device::CUDA);
    const auto res_dead = run_metric(depth_dead, 1.0f, opts);
    EXPECT_EQ(res_dead.loss.item<float>(), 0.0f);
    EXPECT_EQ(res_dead.grad_depth.abs().max().item<float>(), 0.0f);
    EXPECT_EQ(res_dead.grad_alpha.abs().max().item<float>(), 0.0f);

    // 3. Outlier at 3.50m (x > huber_k = 1.345): Huber clamps gradient to k / (sigma * N * alpha).
    const auto depth_out = Tensor::full({size_t{height}, size_t{width}}, 3.50f * 0.8f, Device::CUDA);
    const auto res_out = run_metric(depth_out, 1.0f, opts);
    const float x_out = 0.48f / sigma_lidar;
    const float expected_loss_out = opts.huber_k * (x_out - 0.5f * opts.huber_k);
    const float expected_gd_out = (opts.huber_k / sigma_lidar) / (static_cast<float>(pixels) * 0.8f);
    EXPECT_NEAR(res_out.loss.item<float>(), expected_loss_out, 1e-4f);
    EXPECT_NEAR(res_out.grad_depth.mean().item<float>(), expected_gd_out, 1e-6f);

    // 4. Mono-only confidence c = 0.25 (< 0.99): uses sigma_mono(3.0) = 0.20m AND preserves 0.25 weight!
    const auto conf_mono = Tensor::full({size_t{height}, size_t{width}}, 0.25f, Device::CUDA);
    const auto res_mono = run_metric(depth_10cm, 1.0f, opts, conf_mono);
    const float sigma_mono = 0.05f + 0.05f * 3.0f;
    const float x_mono = 0.08f / sigma_mono;
    const float expected_loss_mono = 0.25f * 0.5f * x_mono * x_mono;
    const float expected_gd_mono = 0.25f * (x_mono / sigma_mono) / (static_cast<float>(pixels) * 0.8f);
    EXPECT_NEAR(res_mono.loss.item<float>(), expected_loss_mono, 1e-5f);
    EXPECT_NEAR(res_mono.grad_depth.mean().item<float>(), expected_gd_mono, 1e-6f);

    // 5. Pairwise gradient term + equirectangular horizontal wrap finite-difference check.
    std::vector<float> step_vals(pixels);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            step_vals[static_cast<size_t>(y) * width + x] = (3.0f + 0.03f * (x >= width / 2 ? 1.0f : -1.0f)) * 0.8f;
    auto depth_step = Tensor::from_vector(step_vals, {size_t{height}, size_t{width}}, Device::CUDA);
    MetricDepthLossOptions pair_opts = opts;
    pair_opts.gradient_term_weight = 0.5f;
    pair_opts.wrap_horizontal = false;
    const auto pair_nowrap = run_metric(depth_step, 1.0f, pair_opts);
    pair_opts.wrap_horizontal = true;
    const auto pair_wrap = run_metric(depth_step, 1.0f, pair_opts);
    EXPECT_GT(pair_wrap.loss.item<float>(), pair_nowrap.loss.item<float>());
    EXPECT_GT((pair_wrap.grad_depth.slice(1, 0, 1) - pair_nowrap.grad_depth.slice(1, 0, 1)).abs().max().item<float>(), 1e-5f);

    // 6. Optional C1 redescending outlier taper: midpoint (x = 12 sigma -> u = 0.5) matches 0.5*k and finite differences,
    // and large porous/occlusion mismatch (x >= 16 sigma, e.g. 0.6m bush vs 2.0m wall) gets exact zero gradient.
    MetricDepthLossOptions taper_opts = opts;
    taper_opts.outlier_taper_start = 8.0f;
    taper_opts.outlier_taper_end = 16.0f;
    const float z_mid = 3.0f + taper_opts.deadband_m + 12.0f * sigma_lidar;
    const auto res_mid = run_metric(Tensor::full({size_t{height}, size_t{width}}, z_mid * 0.8f, Device::CUDA), 1.0f, taper_opts);
    const float expected_gd_mid = (0.5f * taper_opts.huber_k / sigma_lidar) / (static_cast<float>(pixels) * 0.8f);
    EXPECT_NEAR(res_mid.grad_depth.mean().item<float>(), expected_gd_mid, 1e-6f);
    const float eps = 1e-3f;
    const auto res_mid_p = run_metric(Tensor::full({size_t{height}, size_t{width}}, (z_mid + eps) * 0.8f, Device::CUDA), 1.0f, taper_opts);
    const auto res_mid_m = run_metric(Tensor::full({size_t{height}, size_t{width}}, (z_mid - eps) * 0.8f, Device::CUDA), 1.0f, taper_opts);
    const float fd_mid = (res_mid_p.loss.item<float>() - res_mid_m.loss.item<float>()) / (2.0f * eps * 0.8f * static_cast<float>(pixels));
    EXPECT_NEAR(res_mid.grad_depth.mean().item<float>(), fd_mid, 2e-5f);

    const auto res_porous = run_metric(Tensor::full({size_t{height}, size_t{width}}, 0.6f * 0.8f, Device::CUDA), 1.0f, taper_opts);
    EXPECT_FLOAT_EQ(res_porous.grad_depth.abs().max().item<float>(), 0.0f);
    EXPECT_FLOAT_EQ(res_porous.grad_alpha.abs().max().item<float>(), 0.0f);
    EXPECT_GT(res_porous.loss.item<float>(), 0.0f);

    // 7. Mixed confidence (half LiDAR c=1.0, half mono fill c=0.25): normalizing by
    // total active pixel support prevents sparse LiDAR coverage from over-boosting
    // per-pixel metric depth gradients while keeping LiDAR pixels >10x stronger than mono.
    std::vector<float> mixed_conf_vals(pixels, 0.25f);
    for (size_t i = 0; i < pixels / 2; ++i)
        mixed_conf_vals[i] = 1.0f;
    const auto conf_mixed = Tensor::from_vector(mixed_conf_vals, {size_t{height}, size_t{width}}, Device::CUDA);
    const auto res_mixed = run_metric(depth_10cm, 1.0f, opts, conf_mixed);
    const float g_lidar_mixed = res_mixed.grad_depth.slice(0, 0, height / 2).mean().item<float>();
    const float g_mono_mixed = res_mixed.grad_depth.slice(0, height / 2, height).mean().item<float>();
    EXPECT_NEAR(g_lidar_mixed, expected_gd_10cm, 1e-6f);
    EXPECT_GT(g_lidar_mixed, 10.0f * g_mono_mixed);
}
