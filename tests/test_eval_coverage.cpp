/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "core/tensor_backend.hpp"
#include "training/metrics/metrics.hpp"

#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <vector>

namespace {
    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::SplatData;
    using lfs::core::Tensor;
    using lfs::training::render_coverage;
    using lfs::training::RenderCoverage;
    using lfs::training::splat_opacity_stats;
    using lfs::training::SplatOpacityStats;

    class EvalCoverage : public ::testing::Test {
    protected:
        void SetUp() override {
            if (!lfs::core::gpu_backend_available(lfs::core::default_gpu_backend()))
                GTEST_SKIP() << "Selected GPU backend unavailable";
        }

        // 2x3 image with values on both sides of the 0.90 and 0.99 limits, and one exactly at 0.90.
        static Tensor alpha() {
            return Tensor::from_vector(std::vector<float>{1.0f, 0.995f, 0.95f, 0.90f, 0.5f, 0.0f}, {2, 3}, Device::GPU);
        }

        static void expect(const std::optional<RenderCoverage>& got, const float mean, const float lt_99, const float lt_90) {
            ASSERT_TRUE(got);
            EXPECT_NEAR(got->mean_alpha, mean, 1e-6f);
            EXPECT_NEAR(got->mean_transmittance, 1.0f - mean, 1e-6f);
            EXPECT_NEAR(got->frac_alpha_lt_99, lt_99, 1e-6f);
            EXPECT_NEAR(got->frac_alpha_lt_90, lt_90, 1e-6f);
        }

        static void expect(const std::optional<SplatOpacityStats>& got, const float mean, const float gt_90,
                           const float gt_99, const float lt_30) {
            ASSERT_TRUE(got);
            EXPECT_NEAR(got->mean_opacity, mean, 1e-5f);
            EXPECT_NEAR(got->frac_gt_90, gt_90, 1e-6f);
            EXPECT_NEAR(got->frac_gt_99, gt_99, 1e-6f);
            EXPECT_NEAR(got->frac_lt_30, lt_30, 1e-6f);
        }

        static SplatData model(const std::vector<float>& opacities) {
            const size_t rows = opacities.size();
            std::vector<float> logits(rows);
            for (size_t i = 0; i < rows; ++i)
                logits[i] = std::log(opacities[i] / (1.0f - opacities[i]));
            return SplatData(0,
                             Tensor::zeros({rows, 3}, Device::GPU),
                             Tensor::zeros({rows, 1, 3}, Device::GPU),
                             Tensor::zeros({rows, 0, 3}, Device::GPU),
                             Tensor::zeros({rows, 3}, Device::GPU),
                             Tensor::zeros({rows, 4}, Device::GPU),
                             Tensor::from_vector(logits, {rows, 1}, Device::GPU), 1.0f);
        }

        static void remove(SplatData& splats, const std::vector<size_t>& rows) {
            std::vector<bool> mask(static_cast<size_t>(splats.size()), false);
            for (const size_t row : rows)
                mask[row] = true;
            splats.soft_delete(Tensor::from_vector(mask, {mask.size()}, Device::GPU));
        }
    };
} // namespace

TEST_F(EvalCoverage, WholeImage) {
    expect(render_coverage(alpha(), {}, 2, 3), 4.345f / 6.0f, 4.0f / 6.0f, 2.0f / 6.0f);
    expect(render_coverage(alpha().unsqueeze(0), {}, 2, 3), 4.345f / 6.0f, 4.0f / 6.0f, 2.0f / 6.0f);
}

TEST_F(EvalCoverage, CountsOnlyTheMaskedPixels) {
    const auto keep = Tensor::from_vector(std::vector<float>{1, 0, 1, 0, 1, 1}, {2, 3}, Device::GPU);
    for (const auto type : {DataType::Float32, DataType::UInt8, DataType::Bool}) {
        SCOPED_TRACE(static_cast<int>(type));
        expect(render_coverage(alpha(), keep.to(type), 2, 3), 2.45f / 4.0f, 3.0f / 4.0f, 2.0f / 4.0f);
    }

    const auto soft = Tensor::from_vector(std::vector<float>{1, 0, 0, 0, 0.5f, 0}, {2, 3}, Device::GPU);
    expect(render_coverage(alpha(), soft, 2, 3), 1.25f / 1.5f, 0.5f / 1.5f, 0.5f / 1.5f);
}

TEST_F(EvalCoverage, OverfullAlphaLetsNoLightThrough) {
    const auto got = render_coverage(Tensor::full({2, 3}, 1.25f, Device::GPU), {}, 2, 3);
    ASSERT_TRUE(got);
    EXPECT_FLOAT_EQ(got->mean_alpha, 1.25f);
    EXPECT_EQ(got->mean_transmittance, 0.0f);
}

TEST_F(EvalCoverage, NothingToMeasureGivesNoCoverage) {
    EXPECT_FALSE(render_coverage({}, {}, 2, 3));
    EXPECT_FALSE(render_coverage(alpha(), {}, 3, 2));
    EXPECT_FALSE(render_coverage(alpha().to(DataType::UInt8), {}, 2, 3));
    EXPECT_FALSE(render_coverage(alpha(), Tensor::zeros({2, 3}, Device::GPU), 2, 3));
}

TEST_F(EvalCoverage, OpacitySkipsDeletedAndLeadingRows) {
    auto splats = model({0.95f, 0.995f, 0.5f, 0.2f, 0.1f});
    expect(splat_opacity_stats(splats, 0), 2.745f / 5.0f, 2.0f / 5.0f, 1.0f / 5.0f, 2.0f / 5.0f);
    expect(splat_opacity_stats(splats, 3), 0.15f, 0.0f, 0.0f, 1.0f);
    EXPECT_FALSE(splat_opacity_stats(splats, 5));

    remove(splats, {1, 3});
    expect(splat_opacity_stats(splats, 0), 1.55f / 3.0f, 1.0f / 3.0f, 0.0f, 1.0f / 3.0f);
    expect(splat_opacity_stats(splats, 2), 0.3f, 0.0f, 0.0f, 0.5f);

    remove(splats, {0, 2, 4});
    EXPECT_FALSE(splat_opacity_stats(splats, 0));
}

// The rows are read in chunks of 2^20, so the last ones sit in a chunk of their own.
TEST_F(EvalCoverage, OpacityCountsEveryChunk) {
    constexpr size_t chunk = size_t{1} << 20;
    std::vector<float> opacities(chunk + 3, 0.5f);
    for (size_t i = chunk; i < opacities.size(); ++i)
        opacities[i] = 0.95f;
    auto splats = model(opacities);
    remove(splats, {chunk + 1});

    const auto got = splat_opacity_stats(splats, 0);
    ASSERT_TRUE(got);
    const float live = static_cast<float>(chunk + 2);
    EXPECT_NEAR(got->mean_opacity, 0.5f, 1e-5f);
    EXPECT_NEAR(got->frac_gt_90, 2.0f / live, 1e-9f);
    EXPECT_EQ(got->frac_gt_99, 0.0f);
    EXPECT_EQ(got->frac_lt_30, 0.0f);

    expect(splat_opacity_stats(splats, chunk), 0.95f, 1.0f, 0.0f, 0.0f);
}
