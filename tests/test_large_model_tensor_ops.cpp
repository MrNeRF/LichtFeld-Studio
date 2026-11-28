/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// Generic tensor operations past the 32-bit wraps of their CUDA kernels, on every backend that has them. Each test
// runs one operation on a tensor just past its wrap, of a small type where that is enough to fit a 32 GB card, and
// checks its results at the start, around the wrap and at the end. A kernel that indexes in 32 bits there leaves the
// elements past the wrap unwritten, writes them over the first ones, or reads its inputs from wrong offsets.
//
// Tiers by device memory: see large_model_test_support.hpp. Each test's memory is in its skip message.

#include "large_model_test_support.hpp"

#include "core/tensor_backend.hpp"

#include "cuda_backend_test.hpp"
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace {
    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::GpuBackend;
    using lfs::core::Tensor;
    namespace lm = lfs::test::large_model;

    constexpr size_t kTwoTo31 = size_t{1} << 31;
    constexpr size_t kWindow = 4096; // elements checked at each place

    // The three places a test checks: the start, around `wrap` and the end of `count` elements.
    std::array<size_t, 3> windows(const size_t wrap, const size_t count) {
        return {0, wrap - kWindow / 2, count - kWindow};
    }

    // A host tensor of `values`, shaped `shape`.
    template <class T>
    Tensor host_tensor(const std::vector<T>& values, const lfs::core::TensorShape& shape, const DataType dtype) {
        Tensor host = Tensor::empty(shape, Device::CPU, dtype);
        std::memcpy(host.data_ptr(), values.data(), values.size() * sizeof(T));
        return host;
    }

    class LargeModelTensorOps : public ::testing::TestWithParam<GpuBackend> {
    protected:
        void SetUp() override {
            if (!lfs::core::gpu_backend_available(GetParam()))
                GTEST_SKIP() << lfs::core::gpu_backend_name(GetParam()) << " device unavailable";
            session_.emplace(GetParam());
            ASSERT_TRUE(session_->switched());
        }

        void TearDown() override { session_.reset(); }

        std::optional<lfs::test::DefaultGpuBackendForTesting> session_;
    };

#define LFS_LARGE_MODEL_NEEDS(bytes)                    \
    do {                                                \
        if (const auto reason = lm::skip_reason(bytes)) \
            GTEST_SKIP() << *reason;                    \
    } while (false)

    // A sum over the last dimension of a contiguous [N, 45] float tensor of more than 2^31 elements: CUDA reduces
    // it as segments of 45 with CUB's segmented reduction, whose segment offsets i * 45 passed 2^31 in int. Every
    // row is zero except a few probe rows, each with its own values; their sums and their neighbours' zeros must
    // come back.
    TEST_P(LargeModelTensorOps, SumsTheLastDimensionPastInt32Elements) {
        constexpr size_t kWidth = 45;
        constexpr size_t kFirstPast = (kTwoTo31 + kWidth - 1) / kWidth; // 47,721,859: its row starts past 2^31
        constexpr size_t kRows = kFirstPast + 128;
        LFS_LARGE_MODEL_NEEDS(kRows * (kWidth + 1) * sizeof(float));
        Tensor x = Tensor::zeros({kRows, kWidth}, Device::GPU);
        const std::array<size_t, 8> probes{0, 1, kFirstPast - 2, kFirstPast - 1, kFirstPast, kFirstPast + 1,
                                           kRows - 2, kRows - 1};
        std::vector<float> expected_sum(probes.size());
        for (size_t k = 0; k < probes.size(); ++k) {
            std::vector<float> row(kWidth);
            for (size_t c = 0; c < kWidth; ++c)
                row[c] = static_cast<float>((k + 1) * (c + 1)) / 8.0f; // exact, and so is the sum
            expected_sum[k] = static_cast<float>((k + 1) * kWidth * (kWidth + 1) / 2) / 8.0f;
            x.slice(0, probes[k], probes[k] + 1).copy_(host_tensor(row, {1, kWidth}, DataType::Float32).gpu());
        }
        const Tensor sums = x.sum(1);
        ASSERT_EQ(static_cast<size_t>(sums.numel()), kRows);
        for (const size_t first : {size_t{0}, kFirstPast - 8, kRows - 8}) {
            const auto got = lm::host_copy<float>(sums.slice(0, first, first + 8));
            for (size_t i = 0; i < got.size(); ++i) {
                const size_t row = first + i;
                float want = 0.0f;
                for (size_t k = 0; k < probes.size(); ++k)
                    if (probes[k] == row)
                        want = expected_sum[k];
                EXPECT_EQ(got[i], want) << "the sum of row " << row << " of " << kRows;
            }
        }
    }

    // index_put_ row assignment into an [N, 6] float tensor whose elements pass 2^31 at row 357,913,942: a backend
    // that addresses the destination row in 64 bits takes it (Metal, and CUDA with ff775e03d); the others stop with
    // an error. The written rows must hold their values, their neighbours must stay zero. Vulkan bounds row
    // assignment by elements by design (on NVIDIA its element helpers index from the buffer's start), so it is not
    // asked here.
    TEST_P(LargeModelTensorOps, IndexPutRowsPastInt32ElementsReachTheLastRows) {
        if (GetParam() == GpuBackend::Vulkan)
            GTEST_SKIP() << "Vulkan bounds index_put_ row assignment by elements, by design";
        constexpr size_t n = 357'913'942 + 1024, width = 6;
        LFS_LARGE_MODEL_NEEDS(n * width * sizeof(float));
        Tensor state = Tensor::zeros({n, width}, Device::GPU);
        const std::vector<int> rows{0, 357'913'940, 357'913'941, 357'913'942, static_cast<int>(n - 1)};
        std::vector<float> values(rows.size() * width);
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = static_cast<float>(i + 1);
        state.index_put_(host_tensor(rows, {rows.size()}, DataType::Int32).gpu(),
                         host_tensor(values, {rows.size(), width}, DataType::Float32).gpu());
        for (size_t r = 0; r < rows.size(); ++r) {
            const auto row = static_cast<size_t>(rows[r]);
            const auto written = lm::host_copy<float>(state.slice(0, row, row + 1));
            for (size_t c = 0; c < width; ++c)
                EXPECT_EQ(written[c], values[r * width + c]) << "row " << row << ", column " << c;
        }
        for (const size_t row : {size_t{1}, size_t{357'913'939}, size_t{357'913'943}, n - 2}) {
            const auto untouched = lm::host_copy<float>(state.slice(0, row, row + 1));
            for (size_t c = 0; c < width; ++c)
                EXPECT_EQ(untouched[c], 0.0f) << "row " << row << ", column " << c << " was written";
        }
    }

    // The uniform, Bernoulli and integer random fills of 2^31 + 4,096 elements: CUDA's kernels took their element
    // from an int thread index, which goes negative past 2^31, and the elements there were never filled. Every
    // element of the three windows must hold a value of its fill: uniform in [2, 3] (written over zeros),
    // Bernoulli with p = 1 a one (a draw of exactly 1.0 may give a zero: at least 99% of each window), integers
    // in [5, 9).
    TEST_P(LargeModelTensorOps, RandomFillsReachPastInt32Elements) {
        constexpr size_t n = kTwoTo31 + kWindow;
        LFS_LARGE_MODEL_NEEDS(n * sizeof(float));
        {
            Tensor t = Tensor::zeros({n}, Device::GPU);
            t.uniform_(2.0f, 3.0f);
            for (const size_t first : windows(kTwoTo31, n)) {
                const auto got = lm::host_copy<float>(t.slice(0, first, first + kWindow));
                size_t outside = 0, at = 0;
                for (size_t i = 0; i < got.size(); ++i)
                    if (!(got[i] >= 2.0f && got[i] <= 3.0f) && outside++ == 0)
                        at = first + i;
                EXPECT_EQ(outside, 0u) << "uniform_: " << outside << " of " << kWindow << " elements from "
                                       << first << " outside [2, 3]; first at " << at;
            }
        }
        {
            const Tensor t = Tensor::bernoulli({n}, 1.0f, Device::GPU, DataType::Float32);
            for (const size_t first : windows(kTwoTo31, n)) {
                const auto got = lm::host_copy<float>(t.slice(0, first, first + kWindow));
                size_t ones = 0;
                for (const float v : got)
                    ones += v == 1.0f;
                EXPECT_GE(ones, kWindow * 99 / 100)
                    << "bernoulli(p = 1): " << ones << " ones of " << kWindow << " elements from " << first;
            }
        }
        {
            const Tensor t = Tensor::randint({n}, 5, 9, Device::GPU, DataType::Int32);
            for (const size_t first : windows(kTwoTo31, n)) {
                const auto got = lm::host_copy<int32_t>(t.slice(0, first, first + kWindow));
                size_t outside = 0, at = 0;
                for (size_t i = 0; i < got.size(); ++i)
                    if ((got[i] < 5 || got[i] >= 9) && outside++ == 0)
                        at = first + i;
                EXPECT_EQ(outside, 0u) << "randint: " << outside << " of " << kWindow << " elements from " << first
                                       << " outside [5, 9); first at " << at;
            }
        }
    }

    INSTANTIATE_TEST_SUITE_P(Backends, LargeModelTensorOps,
                             testing::Values(GpuBackend::CUDA, GpuBackend::Metal, GpuBackend::Vulkan),
                             [](const auto& info) { return std::string(lfs::core::gpu_backend_name(info.param)); });

#undef LFS_LARGE_MODEL_NEEDS

} // namespace
