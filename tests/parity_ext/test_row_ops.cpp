/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// Passes that Vulkan splits into groups or spreads over many workgroups, on sizes that take more than one: they have to
// find what CUDA finds.

#include "core/sh_value_quant.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "core/tensor_backend.hpp"
#include "joint_moments.hpp"
#include "lfs/training/idle_arena_scratch.hpp"
#include "lfs/training/ops/registry.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <vector>

namespace {
    using namespace parity_ext;
    namespace ops = lfs::gpu_ops;
    using lfs::core::GpuBackend;
    using lfs::core::GpuBackendScope;
    using lfs::training::training_ops;

    class ParityExtRowOps : public ::testing::Test {
    protected:
        void SetUp() override {
            if (!lfs::core::gpu_backend_available(GpuBackend::CUDA) || !lfs::core::gpu_backend_available(GpuBackend::Vulkan))
                GTEST_SKIP() << "Needs both backends";
        }
    };
    template <typename T>
    std::vector<T> values(const Tensor& t) {
        const auto raw = bytes(t);
        std::vector<T> result(raw.size() / sizeof(T));
        std::memcpy(result.data(), raw.data(), result.size() * sizeof(T));
        return result;
    }

    struct Reordered {
        std::vector<uint16_t> codes;
        std::vector<float> bounds;
    };
    // `lent` bytes of scratch; none lets the pass take its own.
    Reordered reorder(const GpuBackend backend, const size_t rows, const int degree, const size_t lent) {
        const GpuBackendScope scope(backend);
        const size_t rest = static_cast<size_t>(degree * (degree + 2));
        lfs::core::SplatData splat(degree, gpu(uniform(rows * 3, -1.f, 1.f, 1), {rows, 3}), gpu(uniform(rows * 3, -1.f, 1.f, 2), {rows, 1, 3}),
                                   gpu(uniform(rows * rest * 3, -0.4f, 0.3f, 3), {rows, rest, 3}), gpu(uniform(rows * 3, -5.f, -3.f, 4), {rows, 3}),
                                   gpu(uniform(rows * 4, 0.1f, 1.f, 5), {rows, 4}), gpu(uniform(rows, -1.f, 1.f, 6), {rows, 1}), 1.f);
        lfs::core::sh_value_quant::set_enabled_for_testing(true);
        const bool quantized = splat.apply_shN_value_quant();
        lfs::core::sh_value_quant::set_enabled_for_testing(std::nullopt);
        if (!quantized) {
            ADD_FAILURE() << "The SH values did not turn into codes";
            return {};
        }
        std::vector<int> order(rows);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), std::mt19937(7));
        const Tensor permutation = Tensor::from_vector(order, {rows}, Device::GPU).to(DataType::Int64);
        const auto target = lfs::core::TensorExecutionTarget::current();
        lfs::training::IdleArenaScratch scratch(0, 0, target);
        if (lent != 0 && !scratch.cover(lent))
            ADD_FAILURE() << "No memory for the scratch";
        training_ops(backend).morton->permute_sh_q16(splat, permutation, target, scratch);
        return {values<uint16_t>(splat.shN()), host(splat.shN_value_bounds())};
    }

    TEST_F(ParityExtRowOps, CodesMoveInGroupsLikeCuda) {
        for (const auto& [rows, degree] : {std::pair{size_t{70001}, 3}, std::pair{size_t{255}, 2}, std::pair{size_t{1}, 1}}) {
            const auto cuda = reorder(GpuBackend::CUDA, rows, degree, 0);
            const size_t cell = lfs::core::sh_swizzled_padded_n(rows) * 2;
            for (const size_t lent : {size_t{0}, cell - 1, cell, cell * 7 + 5}) {
                SCOPED_TRACE(std::to_string(rows) + " rows, " + std::to_string(lent) + " bytes of scratch");
                const auto vulkan = reorder(GpuBackend::Vulkan, rows, degree, lent);
                EXPECT_FALSE(cuda.codes.empty());
                EXPECT_TRUE(cuda.codes == vulkan.codes);
                EXPECT_TRUE(cuda.bounds == vulkan.bounds);
            }
        }
    }

    TEST_F(ParityExtRowOps, RunsOfBlocksLikeCuda) {
        std::mt19937 rng(9);
        for (const size_t rows : {size_t{1}, size_t{255}, size_t{256}, size_t{257}, size_t{70001}})
            for (const int longest : {1, 3, 700}) {
                SCOPED_TRACE(std::to_string(rows) + " rows in runs of up to " + std::to_string(longest));
                std::vector<float> ids(rows);
                float id = -1.f;
                for (size_t i = 0; i < rows; id += 1.f + float(rng() % 3))
                    for (size_t left = 1 + rng() % size_t(longest); left != 0 && i < rows; --left)
                        ids[i++] = id;
                std::array<std::vector<int>, 2> found;
                for (const auto backend : {GpuBackend::CUDA, GpuBackend::Vulkan}) {
                    const GpuBackendScope scope(backend);
                    const auto& sh = *training_ops(backend).sh;
                    auto blocks = Tensor::empty({rows}, Device::GPU, DataType::Int32), starts = blocks.clone();
                    auto runs = Tensor::zeros({1}, Device::GPU, DataType::Int32);
                    const auto state = sh.create_run_scratch();
                    sh.block_runs(*state, gpu(ids, {rows}), blocks, starts, runs);
                    auto& result = found[backend == GpuBackend::Vulkan];
                    result = values<int>(runs);
                    const auto count = static_cast<size_t>(result[0]);
                    ASSERT_GE(count, 1u);
                    ASSERT_LE(count, rows);
                    for (const auto& list : {values<int>(blocks), values<int>(starts)})
                        result.insert(result.end(), list.begin(), list.begin() + static_cast<std::ptrdiff_t>(count));
                }
                EXPECT_TRUE(found[0] == found[1]);
            }
    }

    TEST_F(ParityExtRowOps, CountsRowsLikeCuda) {
        for (const size_t rows : {size_t{200}, size_t{70001}, size_t{300000}}) {
            SCOPED_TRACE(rows);
            std::array<std::vector<int64_t>, 2> found;
            for (const auto backend : {GpuBackend::CUDA, GpuBackend::Vulkan}) {
                const GpuBackendScope scope(backend);
                const auto noise = [&](const uint32_t seed) { return gpu(uniform(rows, -1.f, 0.5f, seed), {rows}); };
                auto counts = Tensor::full({4}, 77.f, Device::GPU, DataType::Int64);
                training_ops(backend).refine->counts(noise(1) > 0.f, noise(2).slice(0, 0, rows / 2) > 0.2f, noise(3), noise(4), counts);
                found[backend == GpuBackend::Vulkan] = values<int64_t>(counts);
            }
            EXPECT_GT(found[0][0], 0);
            EXPECT_EQ(found[0], found[1]);
        }
    }

    // Splats over many tiles, whole boxes of them and slanted ones, among small ones.
    TEST_F(ParityExtRowOps, SplatsOverManyTilesLikeCuda) {
        constexpr int width = 640, height = 480;
        constexpr size_t rows = 600, cells = (rows + 31) / 32 * 32 * 48; // SH degree 3
        auto means = uniform(rows * 3, -1.f, 1.f, 1), scales = uniform(rows * 3, -5.f, -3.f, 2), rotations = uniform(rows * 4, -1.f, 1.f, 3);
        for (size_t i = 0; i < rows; ++i)
            means[i * 3 + 2] = 2.f + means[i * 3 + 2] * 0.5f;
        constexpr float s = 0.38268343f, c = 0.92387953f;                                       // 45 degrees
        const std::array<std::array<float, 7>, 6> wide{{{1.5f, 1.5f, 1.5f, 1.f, 0.f, 0.f, 0.f}, // the whole image
                                                        {0.f, -3.5f, -3.5f, c, 0.f, 0.f, s},
                                                        {0.f, -3.f, -3.f, c, 0.f, 0.f, -s},
                                                        {0.5f, -4.f, -4.f, 1.f, 0.f, 0.f, 0.f}, // a row of tiles
                                                        {-4.f, 0.5f, -4.f, 1.f, 0.f, 0.f, 0.f}, // a column
                                                        {-1.5f, -1.f, -2.f, 0.9f, 0.1f, 0.2f, 0.3f}}};
        for (size_t i = 0; i < 40; ++i) { // spread over the subgroups, some with several
            const size_t row = i < 8 ? i : i * 13;
            std::ranges::copy_n(wide[i % wide.size()].begin(), 3, scales.begin() + static_cast<std::ptrdiff_t>(row * 3));
            std::ranges::copy_n(wide[i % wide.size()].begin() + 3, 4, rotations.begin() + static_cast<std::ptrdiff_t>(row * 4));
        }
        for (const bool radial : {false, true}) {
            SCOPED_TRACE(radial);
            std::array<std::vector<float>, 2> images, alphas;
            for (const auto backend : {GpuBackend::CUDA, GpuBackend::Vulkan}) {
                const GpuBackendScope scope(backend);
                const ops::SplatInputs inputs{gpu(means, {rows, 3}), gpu(scales, {rows, 3}), gpu(rotations, {rows, 4}),
                                              gpu(uniform(rows, -4.f, 0.f, 4), {rows, 1}), gpu(uniform(rows * 3, -1.5f, 1.5f, 5), {rows, 3}),
                                              gpu(uniform(cells, -0.1f, 0.1f, 6), {cells}), Tensor{}};
                const ops::FastParams params{.full_image = {height, width}, .intrinsics = {400.f, 400.f, width * 0.5f, height * 0.5f}, .sh = {ops::ShStorage::Float32, 16, 16}, .radial_sort = radial};
                Tensor image, alpha, depth, normal, none;
                const auto& fast = *training_ops(backend).fast;
                ops::FastSaved saved{.backend = fast.create()};
                ASSERT_EQ(fast.forward(saved, inputs, Tensor::eye(4, Device::GPU), Tensor::zeros({3}, Device::GPU),
                                       gpu({0.1f, 0.2f, 0.3f}, {3}), none, params, {image, alpha, depth, normal}, none)
                              .code,
                          ops::RasterResult::Code::Success);
                images[backend == GpuBackend::Vulkan] = host(image);
                alphas[backend == GpuBackend::Vulkan] = host(alpha);
            }
            EXPECT_GT(*std::ranges::min_element(alphas[0]), 0.01f); // the first splats reach every pixel
            for (const auto* pair : {&images, &alphas}) {
                ASSERT_EQ((*pair)[0].size(), (*pair)[1].size());
                float apart = 0;
                for (size_t i = 0; i < (*pair)[0].size(); ++i)
                    apart = std::max(apart, std::abs((*pair)[0][i] - (*pair)[1][i]));
                EXPECT_LT(apart, 2e-3f);
            }
        }
    }
} // namespace
