/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// A photograph that is drawn as several views has one pose row. The pose step hands out a pose and a camera centre for
// each view, and leaves what lies behind them alone.

#include "core/tensor.hpp"
#include "core/tensor_backend.hpp"
#include "joint_moments.hpp"
#include "lfs/training/ops/registry.hpp"

#include <gtest/gtest.h>

#include <array>
#include <vector>

namespace {
    using namespace parity_ext;
    using lfs::core::GpuBackend;

    TEST(ParityExtPose, EveryDrawGetsTheCentreOfItsPose) {
        if (!lfs::core::gpu_backend_available(GpuBackend::Vulkan))
            GTEST_SKIP() << "Vulkan device unavailable";
        const lfs::core::GpuBackendScope scope(GpuBackend::Vulkan);
        const auto* ops = lfs::training::training_ops(GpuBackend::Vulkan).pose;
        ASSERT_NE(ops, nullptr);
        constexpr size_t kDraws = 4;
        // Quarter turns about the vertical axis, as the faces of a panorama have.
        const std::vector<float> turns{1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, -1, 0, 1, 0, 1, 0, 0,
                                       -1, 0, 0, 0, 1, 0, 0, 0, -1, 0, 0, 1, 0, 1, 0, -1, 0, 0};
        const std::vector<float> start{1, 0, 0, .3f, 0, 1, 0, -.2f, 0, 0, 1, 1.5f, 0, 0, 0, 1};
        for (const size_t rows : {size_t(1), kDraws, kDraws + 2}) {
            SCOPED_TRACE(std::to_string(rows) + " centres");
            lfs::gpu_ops::PoseTensors t{
                gpu(start, {1, 16}), gpu(turns, {kDraws, 9}), gpu({.02f, -.01f, .03f, .1f, .05f, -.04f}, {1, 6}),
                Tensor::zeros({1, 6}, Device::GPU), Tensor::zeros({1, 6}, Device::GPU), Tensor::zeros({1}, Device::GPU),
                Tensor::empty({kDraws, 4, 4}, Device::GPU), Tensor::full({rows, 3}, -99.f, Device::GPU)};
            ops->step(t, gpu(uniform(16, -1.f, 1.f, 5), {16}), gpu({.1f, .2f, -.3f}, {3}), {0, 1, 0, int(kDraws), 1e-3f, 1e-3f});
            const auto poses = host(t.poses), centres = host(t.centre);
            for (size_t row = 0; row < rows; ++row)
                for (size_t c = 0; c < 3; ++c) {
                    const float value = centres[row * 3 + c];
                    if (row >= kDraws) {
                        EXPECT_EQ(value, -99.f);
                        continue;
                    }
                    const float* m = &poses[row * 16];
                    EXPECT_NEAR(value, -(m[c] * m[3] + m[4 + c] * m[7] + m[8 + c] * m[11]), 2e-6f) << "draw " << row;
                }
        }
    }
} // namespace
