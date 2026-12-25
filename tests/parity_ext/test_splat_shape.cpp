/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// The limits on the axes of splats, as the pass of its own that the 3DGUT step takes, on Vulkan against CUDA.

#include "core/tensor.hpp"
#include "core/tensor_backend.hpp"
#include "joint_moments.hpp"
#include "lfs/training/ops/extensions.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {
    using namespace parity_ext;
    namespace ops = lfs::gpu_ops;
    using lfs::core::GpuBackend;
    using lfs::core::GpuBackendScope;

    constexpr size_t kRows = 1500, kBlocks = 6; // the last block is not full

    std::vector<float> log_scales() {
        auto values = uniform(kRows * 3, -7.f, 0.f, 11);
        values[3 * 7 + 1] = std::numeric_limits<float>::quiet_NaN();
        values[3 * 300] = std::numeric_limits<float>::infinity();
        for (const size_t row : {size_t{20}, size_t{21}, size_t{1499}}) // ties
            values[3 * row] = values[3 * row + 1];
        for (size_t axis = 0; axis < 3; ++axis)
            values[3 * 22 + axis] = -2.f;
        return values;
    }
    // Zero between the bounds, above them, below them, unused, broken, and between them off the centre.
    std::vector<float> moment_bounds() {
        return {-0.5f, 0.49f, 0.f, 3.f, 0.1f, 0.6f, 0.f, 3.f, -0.7f, -0.1f, 0.f, 2.f,
                0.f, 0.f, 0.f, 0.f, -INFINITY, 1.f, 0.f, 1.f, -0.3f, 0.9f, 0.f, 2.f};
    }
    Tensor mask(const size_t rows, const size_t every, const size_t at) {
        auto t = Tensor::empty({rows}, Device::CPU, DataType::Bool);
        for (size_t i = 0; i < rows; ++i)
            static_cast<uint8_t*>(t.data_ptr())[i] = i % every == at;
        return t.gpu();
    }

    struct Result {
        std::vector<float> scales, bounds, moments;
        std::vector<uint16_t> codes;
    };
    Result run(const GpuBackend backend, const int bits, const float max_elongation, const float min_thickness) {
        const GpuBackendScope scope(backend);
        auto scales = gpu(log_scales(), {kRows, 3});
        ops::ShapeClamp clamp;
        clamp.enabled = true;
        clamp.max_elongation = max_elongation;
        clamp.min_thickness = min_thickness;
        clamp.deleted = mask(kRows, 13, 2);
        clamp.skip = mask(kRows, 17, 3);
        clamp.flat_skip = mask(kRows, 5, 1);
        const auto frozen = mask(kRows - 200, 11, 4); // shorter than the model
        ops::LidarMoments moments;
        moments.bits = bits;
        if (bits == 32) {
            moments.packed = gpu(uniform(kRows * 3, -1.f, 1.f, 12), {kRows, 3});
        } else if (bits == 16) {
            auto packed = Tensor::empty({kRows, 12}, Device::CPU, DataType::UInt8);
            std::mt19937 rng(13);
            for (size_t i = 0; i < kRows * 3; ++i) {
                uint32_t word = rng();
                if (i % 9 == 0)
                    word &= 0xffffu; // no variance: the first moment is not momentum
                std::memcpy(static_cast<uint8_t*>(packed.data_ptr()) + i * 4, &word, 4);
            }
            moments.packed = packed.gpu();
            moments.bounds = gpu(moment_bounds(), {kBlocks, 4});
        }
        const auto* const table = lfs::training::training_op_extensions(backend).splat_shape;
        if (table == nullptr || table->clamp == nullptr) {
            ADD_FAILURE() << "The backend has no shape limits of its own";
            return {};
        }
        table->clamp(scales, frozen, clamp, moments);
        Result result{.scales = host(scales)};
        if (bits == 32)
            result.moments = host(moments.packed);
        if (bits == 16) {
            const auto packed = moments.packed.cpu();
            result.codes.resize(kRows * 6);
            std::memcpy(result.codes.data(), packed.data_ptr(), result.codes.size() * 2);
            result.bounds = host(moments.bounds);
        }
        return result;
    }
    size_t different_bits(const std::vector<float>& a, const std::vector<float>& b) {
        size_t count = a.size() == b.size() ? 0 : 1;
        for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
            count += std::memcmp(&a[i], &b[i], 4) != 0;
        return count;
    }

    TEST(ParityExtSplatShape, LimitsAxesAndMomentsLikeCuda) {
        if (!lfs::core::gpu_backend_available(GpuBackend::CUDA) || !lfs::core::gpu_backend_available(GpuBackend::Vulkan))
            GTEST_SKIP() << "Needs both backends";
        for (const int bits : {0, 16, 32})
            for (const auto [elongation, thickness] : {std::pair{8.f, 0.f}, std::pair{0.f, 0.1f}, std::pair{4.f, 0.05f}}) {
                SCOPED_TRACE(std::to_string(bits) + " bits, " + std::to_string(elongation) + ", " + std::to_string(thickness));
                const auto cuda = run(GpuBackend::CUDA, bits, elongation, thickness);
                const auto vulkan = run(GpuBackend::Vulkan, bits, elongation, thickness);
                EXPECT_GT(different_bits(cuda.scales, log_scales()), kRows / 8);
                EXPECT_EQ(different_bits(cuda.scales, vulkan.scales), 0u);
                EXPECT_EQ(different_bits(cuda.moments, vulkan.moments), 0u);
                EXPECT_EQ(different_bits(cuda.bounds, vulkan.bounds), 0u);
                ASSERT_EQ(cuda.codes.size(), vulkan.codes.size());
                size_t apart = 0, off_by_one = 0;
                for (size_t i = 0; i < cuda.codes.size(); ++i) {
                    const int difference = std::abs(int(cuda.codes[i]) - int(vulkan.codes[i]));
                    apart += difference > 1;
                    off_by_one += difference == 1;
                }
                EXPECT_EQ(apart, 0u);
                EXPECT_LE(off_by_one, cuda.codes.size() / 1000);
            }
    }
} // namespace
