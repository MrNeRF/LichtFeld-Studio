/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// The camera constructor computes its pose tensors on the host. These tests hold them, bit for bit,
// to the same pose computed step by step with tensor operations.

#include "core/camera.hpp"
#include "core/tensor.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

    using namespace lfs::core;

    struct PoseTensors {
        Tensor world_view;
        Tensor position;
    };

    PoseTensors reference_pose(const Tensor& R, const Tensor& T) {
        auto w2c = Tensor::eye(4, R.device()).cpu();
        auto R_cpu = R.cpu();
        auto T_cpu = T.cpu();
        auto w2c_acc = w2c.accessor<float, 2>();
        auto R_acc = R_cpu.accessor<float, 2>();
        auto T_acc = T_cpu.accessor<float, 1>();
        for (size_t i = 0; i < 3; ++i) {
            for (size_t j = 0; j < 3; ++j)
                w2c_acc(i, j) = R_acc(i, j);
            w2c_acc(i, 3) = T_acc(i);
        }
        PoseTensors pose;
        pose.world_view = w2c.to(Device::CUDA).unsqueeze(0).contiguous();

        auto rotation = R_cpu.contiguous();
        auto translation = T_cpu.contiguous();
        pose.position = rotation.transpose(0, 1)
                            .matmul(translation.unsqueeze(1))
                            .squeeze(1)
                            .neg()
                            .to(Device::CUDA)
                            .contiguous();
        return pose;
    }

    Camera make_camera(const Tensor& R, const Tensor& T) {
        return Camera(R, T, 500.0f, 510.0f, 32.0f, 24.0f, Tensor{}, Tensor{},
                      CameraModelType::PINHOLE, "camera.jpg", {}, {}, 64, 48, 7, 3);
    }

    Tensor rotation_tensor(const std::vector<float>& values, const Device device = Device::CPU) {
        return Tensor::from_vector(values, {3, 3}, device);
    }

    Tensor translation_tensor(const std::vector<float>& values, const Device device = Device::CPU) {
        return Tensor::from_vector(values, {3}, device);
    }

    std::vector<float> random_rotation(std::mt19937& rng) {
        std::normal_distribution<float> normal;
        float w = normal(rng), x = normal(rng), y = normal(rng), z = normal(rng);
        const float length = std::sqrt(w * w + x * x + y * y + z * z);
        w /= length, x /= length, y /= length, z /= length;
        return {1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)};
    }

    // Compares bits, so a changed zero sign or rounding also fails.
    void expect_same_tensor(const Tensor& actual, const Tensor& expected) {
        ASSERT_TRUE(actual.is_valid());
        EXPECT_EQ(actual.device(), expected.device());
        EXPECT_EQ(actual.dtype(), expected.dtype());
        EXPECT_TRUE(actual.is_contiguous());
        ASSERT_EQ(actual.shape().dims(), expected.shape().dims());
        const auto a = actual.cpu().to_vector();
        const auto e = expected.cpu().to_vector();
        ASSERT_EQ(a.size(), e.size());
        for (size_t i = 0; i < a.size(); ++i) {
            std::uint32_t a_bits = 0;
            std::uint32_t e_bits = 0;
            std::memcpy(&a_bits, &a[i], sizeof(a_bits));
            std::memcpy(&e_bits, &e[i], sizeof(e_bits));
            EXPECT_EQ(a_bits, e_bits) << "element " << i << ": " << a[i] << " vs " << e[i];
        }
    }

    void expect_reference_pose(const Camera& camera, const Tensor& R, const Tensor& T) {
        const auto expected = reference_pose(R, T);
        EXPECT_EQ(camera.world_view_transform().shape().dims(), (std::vector<size_t>{1, 4, 4}));
        EXPECT_EQ(camera.cam_position().shape().dims(), (std::vector<size_t>{3}));
        EXPECT_EQ(camera.world_view_transform().device(), Device::CUDA);
        EXPECT_EQ(camera.cam_position().device(), Device::CUDA);
        expect_same_tensor(camera.world_view_transform(), expected.world_view);
        expect_same_tensor(camera.cam_position(), expected.position);
    }

    std::string construction_error(const Tensor& R, const Tensor& T) {
        try {
            (void)make_camera(R, T);
        } catch (const std::runtime_error& error) {
            return error.what();
        }
        return {};
    }

} // namespace

TEST(CameraConstructionTest, RandomPosesMatchTensorOperations) {
    std::mt19937 rng(20261228);
    for (const float scale : {1e-3f, 1.0f, 1e4f}) {
        std::uniform_real_distribution<float> offset(-scale, scale);
        for (int i = 0; i < 100; ++i) {
            const auto R = rotation_tensor(random_rotation(rng));
            const auto T = translation_tensor({offset(rng), offset(rng), offset(rng)});
            expect_reference_pose(make_camera(R, T), R, T);
            if (HasFatalFailure() || HasNonfatalFailure())
                return;
        }
    }
}

TEST(CameraConstructionTest, ZeroTranslationKeepsZeroSigns) {
    const auto R = Tensor::eye(3, Device::CPU);
    for (const float zero : {0.0f, -0.0f}) {
        const auto T = translation_tensor({zero, zero, zero});
        expect_reference_pose(make_camera(R, T), R, T);
    }
}

TEST(CameraConstructionTest, CudaInputsMatchAndKeepTheirDevice) {
    std::mt19937 rng(5);
    const auto R = rotation_tensor(random_rotation(rng), Device::CUDA);
    const auto T = translation_tensor({1.5f, -2.25f, 3.125f}, Device::CUDA);
    const auto camera = make_camera(R, T);
    expect_reference_pose(camera, R, T);
    EXPECT_EQ(camera.R().device(), Device::CUDA);
    EXPECT_EQ(camera.T().device(), Device::CUDA);
}

TEST(CameraConstructionTest, StridedInputsMatch) {
    std::mt19937 rng(6);
    const auto T = translation_tensor({0.5f, 4.0f, -7.0f});
    for (const auto device : {Device::CPU, Device::CUDA}) {
        const auto R = rotation_tensor(random_rotation(rng), device).transpose(0, 1);
        ASSERT_FALSE(R.is_contiguous());
        expect_reference_pose(make_camera(R, T), R, T);
    }
}

TEST(CameraConstructionTest, InvalidInputsKeepTheirErrors) {
    const auto R = Tensor::eye(3, Device::CPU);
    const auto T = Tensor::zeros({3}, Device::CPU);
    const std::string r_error = "Camera constructor: R tensor is invalid or empty";
    const std::string t_error = "Camera constructor: T tensor is invalid or empty";
    EXPECT_EQ(construction_error(Tensor{}, T), r_error);
    EXPECT_EQ(construction_error(Tensor::empty({0}, Device::CPU), T), r_error);
    EXPECT_EQ(construction_error(R, Tensor{}), t_error);
    EXPECT_EQ(construction_error(R, Tensor::empty({0}, Device::CPU)), t_error);
    EXPECT_EQ(construction_error(Tensor{}, Tensor{}), r_error);
    // Wrong rank, size or element type.
    EXPECT_ANY_THROW((void)make_camera(Tensor::zeros({9}, Device::CPU), T));
    EXPECT_ANY_THROW((void)make_camera(Tensor::eye(2, Device::CPU), T));
    EXPECT_ANY_THROW((void)make_camera(R, Tensor::zeros({3, 1}, Device::CPU)));
    EXPECT_ANY_THROW((void)make_camera(R, Tensor::zeros({2}, Device::CPU)));
    EXPECT_ANY_THROW((void)make_camera(R.to(DataType::Int32), T));
}

TEST(CameraConstructionTest, PoseTensorsAreIndependentOfInputsAndEachOther) {
    std::mt19937 rng(8);
    const auto R = rotation_tensor(random_rotation(rng));
    const auto T = translation_tensor({1.0f, 2.0f, 3.0f});
    const auto expected = reference_pose(R, T);
    auto first = make_camera(R, T);
    const auto second = make_camera(R, T);
    const auto moved_R = rotation_tensor(random_rotation(rng));
    const auto moved_T = translation_tensor({-4.0f, 5.0f, 6.0f});
    first.set_pose(moved_R, moved_T, nullptr);
    expect_same_tensor(first.world_view_transform(), reference_pose(moved_R, moved_T).world_view);
    expect_same_tensor(second.world_view_transform(), expected.world_view);
    expect_same_tensor(second.cam_position(), expected.position);
}

TEST(CameraConstructionTest, RollingShutterMoveAndTransformCopyMatch) {
    std::mt19937 rng(9);
    const auto R = rotation_tensor(random_rotation(rng));
    const auto T = translation_tensor({0.25f, -0.5f, 2.0f});
    const auto expected = reference_pose(R, T);

    // A mid-frame pose equal to the start and end poses leaves both unchanged.
    auto camera = make_camera(R, T);
    camera.set_rolling_shutter(ShutterType::ROLLING_TOP_TO_BOTTOM, {0, 0, 0}, {0, 0, 0});
    ASSERT_TRUE(camera.has_rolling_shutter());
    const auto start = camera.world_view_transform_start().clone();
    const auto end = camera.world_view_transform_end().clone();
    EXPECT_EQ(start.cpu().to_vector(), expected.world_view.cpu().to_vector());
    EXPECT_EQ(end.cpu().to_vector(), expected.world_view.cpu().to_vector());

    const auto transform = camera.world_view_transform().clone();
    const Camera copy(camera, transform);
    expect_same_tensor(copy.world_view_transform(), expected.world_view);
    expect_same_tensor(copy.cam_position(), expected.position);
    expect_same_tensor(copy.world_view_transform_start(), start);
    EXPECT_NE(copy.cam_position_ptr(), camera.cam_position_ptr());

    const auto* const world_view_ptr = camera.world_view_transform_ptr();
    const Camera moved(std::move(camera));
    EXPECT_EQ(moved.world_view_transform_ptr(), world_view_ptr);
    expect_same_tensor(moved.world_view_transform(), expected.world_view);
    expect_same_tensor(moved.cam_position(), expected.position);
    expect_same_tensor(moved.world_view_transform_end(), end);
}

TEST(CameraConstructionTest, TranslateMatchesAFreshCamera) {
    // The identity rotation keeps the moved translation exact.
    const auto R = Tensor::eye(3, Device::CPU);
    auto camera = make_camera(R, translation_tensor({1.0f, 2.0f, 3.0f}));
    camera.translate(translation_tensor({0.5f, -1.0f, 2.0f}));
    const auto expected = reference_pose(R, translation_tensor({0.5f, 3.0f, 1.0f}));
    expect_same_tensor(camera.world_view_transform(), expected.world_view);
    expect_same_tensor(camera.cam_position(), expected.position);
}
