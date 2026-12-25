/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/splat_data.hpp"
#include "core/splat_data_mirror.hpp"
#include "core/temporal_motion.hpp"
#include "core/tensor.hpp"
#include "core/tensor_cuda_interop.hpp"
#include "cuda_backend_test.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <vector>

using namespace lfs::core;

namespace {
    SplatData mirror_model(const std::vector<float>& xyz) {
        const size_t n = xyz.size() / 3;
        std::vector<float> rotations(n * 4, 0.0f);
        for (size_t i = 0; i < n; ++i)
            rotations[i * 4] = 1.0f;
        return SplatData(0,
                         Tensor::from_vector(xyz, {n, size_t{3}}, Device::GPU),
                         Tensor::zeros({n, size_t{1}, size_t{3}}, Device::GPU),
                         Tensor::zeros({n, size_t{0}, size_t{3}}, Device::GPU),
                         Tensor::zeros({n, size_t{3}}, Device::GPU),
                         Tensor::from_vector(rotations, {n, size_t{4}}, Device::GPU),
                         Tensor::zeros({n, size_t{1}}, Device::GPU), 1.0f);
    }
} // namespace

TEST(MirrorPrecisionTest, RepeatedPairsStayWithinTwoCoordinateScaleUlps) {
    std::mt19937 random(314159);
    std::uniform_real_distribution<float> value(-3.0f, 3.0f);
    for (const size_t count : {size_t{1009}, size_t{100003}}) {
        std::vector<float> original(count * 3);
        for (size_t i = 0; i < original.size(); ++i)
            original[i] = value(random) + 0.731f * static_cast<float>(i % 3 + 1);
        const float extent = std::abs(*std::max_element(original.begin(), original.end(),
                                                        [](float a, float b) { return std::abs(a) < std::abs(b); }));
        const float ulp = std::nextafter(extent, std::numeric_limits<float>::infinity()) - extent;
        for (const bool partial : {false, true}) {
            std::vector<bool> selected(count);
            for (size_t i = 0; i < count; ++i)
                selected[i] = !partial || i % 3 != 0;
            const auto mask = Tensor::from_vector(selected, {count}, Device::GPU);
            for (int axis = 0; axis < 3; ++axis) {
                SCOPED_TRACE(::testing::Message() << count << " partial=" << partial << " axis=" << axis);
                auto model = mirror_model(original);
                double maximum = 0.0;
                for (int pair = 0; pair < 128; ++pair) {
                    for (int step = 0; step < 2; ++step)
                        mirror_gaussians(model, mask, static_cast<MirrorAxis>(axis), compute_selection_center(model, mask));
                    const auto cpu = model.means().cpu().contiguous();
                    const auto* actual = cpu.ptr<float>();
                    for (size_t i = 0; i < original.size(); ++i) {
                        maximum = std::max(maximum, std::abs(static_cast<double>(actual[i]) - original[i]));
                        if (!selected[i / 3] || i % 3 != static_cast<size_t>(axis))
                            ASSERT_EQ(std::memcmp(&actual[i], &original[i], sizeof(float)), 0);
                    }
                    if ((pair & (pair + 1)) == 0)
                        std::cout << "mirror precision n=" << count << " partial=" << partial << " axis=" << axis
                                  << " pairs=" << pair + 1 << " error=" << maximum << " ulps=" << maximum / ulp << '\n';
                }
                EXPECT_LE(maximum, 2.0 * ulp);
            }
        }
    }
}

TEST(MirrorPrecisionTest, FixedPivotRoundingCannotRecoverLostBits) {
    const std::vector<float> original{-0x1p-25f, 0.0f, 0.0f};
    auto model = mirror_model(original);
    const auto mask = Tensor::from_vector(std::vector<bool>{true}, {size_t{1}}, Device::GPU);
    mirror_gaussians(model, mask, MirrorAxis::X, {1, 0, 0});
    EXPECT_EQ(model.means().cpu().ptr<float>()[0], 2.0f);
    mirror_gaussians(model, mask, MirrorAxis::X, {1, 0, 0});
    EXPECT_EQ(model.means().cpu().ptr<float>()[0], 0.0f);
    EXPECT_NE(model.means().cpu().ptr<float>()[0], original[0]);
}

TEST(MirrorPrecisionTest, SelectedCentroidMatchesDoubleReference) {
    constexpr size_t count = 100003;
    std::mt19937 random(12345);
    std::uniform_real_distribution<float> value(-3.0f, 3.0f);
    std::vector<float> xyz(count * 3);
    std::vector<bool> selected(count);
    double sum[3]{};
    size_t selected_count = 0;
    for (size_t i = 0; i < count; ++i) {
        selected[i] = i % 3 != 0;
        selected_count += selected[i];
        for (int axis = 0; axis < 3; ++axis) {
            xyz[i * 3 + axis] = value(random) + 0.731f * (axis + 1);
            if (selected[i])
                sum[axis] += xyz[i * 3 + axis];
        }
    }
    auto model = mirror_model(xyz);
    for (const auto device : {Device::CPU, Device::GPU}) {
        model.means() = model.means().to(device);
        const auto mask = Tensor::from_vector(selected, {count}, device);
        const auto center = compute_selection_center(model, mask);
        for (int axis = 0; axis < 3; ++axis)
            EXPECT_EQ(center[axis], static_cast<float>(sum[axis] / selected_count));
    }
}

TEST(MirrorPrecisionTest, StableCentroidDoesNotRegressReferenceCost) {
    constexpr size_t count = 100003;
    std::vector<float> xyz(count * 3);
    for (size_t i = 0; i < xyz.size(); ++i)
        xyz[i] = static_cast<float>(i % 137) * 0.013f + 0.731f;
    const auto model = mirror_model(xyz);
    const auto mask = Tensor::ones({count}, Device::GPU, DataType::UInt8);
    const auto reference = [&] {
        const auto selected = mask.ne(0);
        const int n = selected.sum_scalar();
        const auto masked = model.means() * selected.to(DataType::Float32).unsqueeze(1);
        const auto sum = masked.sum({0}, false).cpu().contiguous();
        const auto* p = sum.ptr<float>();
        return glm::vec3(p[0], p[1], p[2]) * (1.0f / static_cast<float>(n));
    };
    std::vector<double> old_times, new_times;
    for (int sample = 0; sample < 40; ++sample) {
        const auto measure = [&](bool old) {
            const auto start = std::chrono::steady_clock::now();
            const auto result = old ? reference() : compute_selection_center(model, mask);
            const auto elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            EXPECT_TRUE(std::isfinite(result.x));
            if (sample >= 8)
                (old ? old_times : new_times).push_back(elapsed);
        };
        measure(sample % 2 == 0);
        measure(sample % 2 != 0);
    }
    std::sort(old_times.begin(), old_times.end());
    std::sort(new_times.begin(), new_times.end());
    const double old_median = old_times[old_times.size() / 2];
    const double new_median = new_times[new_times.size() / 2];
    std::cout << "centroid median old_us=" << old_median << " new_us=" << new_median << '\n';
    EXPECT_LT(new_median, old_median * 1.5);
}

TEST(MirrorPrecisionTest, EmptyAndExactlyRepresentableCentersKeepTheirBehavior) {
    const std::vector<float> xyz{-1, 2, 4, 1, 4, 8, 3, 6, 12};
    for (const auto device : {Device::CPU, Device::GPU}) {
        auto model = mirror_model(xyz);
        model.means() = model.means().to(device);
        const auto mask = Tensor::from_vector(std::vector<bool>{true, true, true}, {size_t{3}}, device);
        EXPECT_EQ(compute_selection_center(model, mask), glm::vec3(1, 4, 8));
        const auto empty = Tensor::zeros({size_t{3}}, device, DataType::UInt8);
        EXPECT_EQ(compute_selection_center(model, empty), glm::vec3(0));
    }
    for (int axis = 0; axis < 3; ++axis) {
        auto model = mirror_model(xyz);
        const auto mask = Tensor::from_vector(std::vector<bool>{true, true, true}, {size_t{3}}, Device::GPU);
        const auto original_rotation = model.rotation_raw().cpu();
        for (int pair = 0; pair < 16; ++pair) {
            for (int step = 0; step < 2; ++step)
                mirror_gaussians(model, mask, static_cast<MirrorAxis>(axis), compute_selection_center(model, mask));
            const auto actual = model.means().cpu();
            EXPECT_EQ(std::memcmp(actual.ptr<float>(), xyz.data(), xyz.size() * sizeof(float)), 0);
            const auto rotation = model.rotation_raw().cpu();
            EXPECT_EQ(std::memcmp(rotation.data_ptr(), original_rotation.data_ptr(), rotation.bytes()), 0);
        }
    }
}

class MirrorCudaStreamTest : public lfs::test::CudaBackendTest {
    void SetUp() override { LFS_CUDA_BACKEND_OR_RETURN(); }
};

TEST_F(MirrorCudaStreamTest, CentroidOrdersIndependentInputStreams) {
    cudaStream_t positions_stream{}, mask_stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&positions_stream, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&mask_stream, cudaStreamNonBlocking), cudaSuccess);
    {
        const CUDAStreamGuard positions_guard(positions_stream);
        auto model = mirror_model({1, 2, 3, 3, 4, 5});
        auto mask = [&] {
            const CUDAStreamGuard mask_guard(mask_stream);
            return Tensor::ones({size_t{2}}, Device::GPU, DataType::UInt8);
        }();
        EXPECT_EQ(compute_selection_center(model, mask), glm::vec3(2, 3, 4));
    }
    release_cuda_stream(mask_stream);
    release_cuda_stream(positions_stream);
    EXPECT_EQ(cudaStreamDestroy(mask_stream), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(positions_stream), cudaSuccess);
}

TEST(MirrorPrecisionTest, CentroidRejectsMismatchedSelectionSize) {
    const auto model = mirror_model({1, 2, 3, 3, 4, 5});
    const auto mask = Tensor::ones({size_t{3}}, Device::GPU, DataType::UInt8);
    EXPECT_THROW((void)compute_selection_center(model, mask), std::exception);
}

TEST(MirrorPrecisionTest, MismatchedTemporalMaskLeavesGeometryAndMotionUnchanged) {
    auto model = mirror_model({1, 2, 3, 3, 4, 5});
    model.temporal_time_range = TemporalSplatTimeRange{0.0, 1.0};
    model.temporal_rows = std::make_shared<std::vector<TemporalSplatRow>>(2);
    const auto motion = model.temporal_rows;
    const auto before = model.means().cpu().to_vector();
    const auto mask = Tensor::from_vector({0.0f, 0.0f, 1.0f}, {3}, Device::CUDA);
    EXPECT_THROW(mirror_gaussians(model, mask, MirrorAxis::X, glm::vec3(0.0f)), std::invalid_argument);
    EXPECT_EQ(model.means().cpu().to_vector(), before);
    EXPECT_EQ(model.temporal_rows, motion);
}

TEST(MirrorPrecisionTest, ReflectsSelectedTemporalPosesOnEveryAxis) {
    for (const bool quartic : {false, true}) {
        for (int axis = 0; axis < 3; ++axis) {
            SCOPED_TRACE(axis);
            SCOPED_TRACE(quartic);
            const glm::dvec3 mean(1, 2, 3);
            const glm::vec3 center(2, 3, 4);
            auto model = mirror_model({1, 2, 3, 4, 5, 6});
            auto rows = std::make_shared<std::vector<TemporalSplatRow>>(2);
            auto& row = rows->front();
            row[0] = 0.6;
            row[2] = quartic ? axial_quartic_motion_tag : 0.0;
            for (size_t i = 3; i < row.size(); ++i)
                row[i] = 0.071 * static_cast<double>(i);
            model.temporal_rows = rows;
            model.temporal_time_range = TemporalSplatTimeRange{0.0, 2.0};
            const auto mask = Tensor::from_vector({1.0f, 0.0f}, {2, 1}, Device::CUDA).to(DataType::UInt8);
            mirror_gaussians(model, mask, static_cast<MirrorAxis>(axis), center);

            auto reflected_mean = mean;
            reflected_mean[axis] = 2.0 * center[axis] - mean[axis];
            const glm::dquat identity(1, 0, 0, 0);
            for (const double seconds : {0.0, 0.6, 1.0, 1.8}) {
                const auto before = evaluate_temporal_motion(mean, identity, decode_temporal_motion_row(row), seconds);
                const auto after = evaluate_temporal_motion(reflected_mean, identity,
                                                            decode_temporal_motion_row(model.temporal_rows->front()), seconds);
                auto expected = before.mean;
                expected[axis] = 2.0 * center[axis] - expected[axis];
                EXPECT_NEAR(glm::length(after.mean - expected), 0.0, 1e-10);
                auto expected_rotation = before.rotation;
                for (int component = 0; component < 3; ++component)
                    if (component != axis)
                        expected_rotation[component] *= -1.0;
                EXPECT_NEAR(std::abs(glm::dot(after.rotation, expected_rotation)), 1.0, 1e-10);
                EXPECT_DOUBLE_EQ(after.visibility, before.visibility);
            }
            EXPECT_EQ(model.temporal_rows->back(), rows->back());
            mirror_gaussians(model, mask, static_cast<MirrorAxis>(axis), center);
            for (size_t i = 0; i < row.size(); ++i)
                EXPECT_NEAR(model.temporal_rows->front()[i], row[i], 1e-12);
        }
    }
}

TEST(MirrorPrecisionTest, RejectsUnmaterializedTemporalSplatWithoutMutatingMeans) {
    auto model = mirror_model({1, 2, 3, 4, 5, 6});
    model.temporal_time_range = TemporalSplatTimeRange{0.0, 2.0};
    const auto before = model.means().cpu().to_vector();
    const auto mask = Tensor::ones({size_t{2}}, Device::CUDA, DataType::UInt8);
    EXPECT_THROW(mirror_gaussians(model, mask, MirrorAxis::X, {0, 0, 0}), std::invalid_argument);
    EXPECT_EQ(model.means().cpu().to_vector(), before);
}
