/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// The FastGS camera gradient (grad_w2c, grad_cam_position) chained to a pose offset against finite differences of
// renders from the offset camera.

#include "backward.h"
#include "core/camera.hpp"
#include "core/image_io.hpp"
#include "core/image_loader.hpp"
#include "core/scene.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "io/cache_image_loader.hpp"
#include "io/formats/colmap.hpp"
#include "licht_test_support.hpp"
#include "training/components/camera_pose_refinement.hpp"
#include "training/kernels/camera_pose.hpp"
#include "training/kernels/camera_pose_math.hpp"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/rasterization/fast_rasterizer.hpp"
#include "training/training_setup.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <gtest/gtest.h>
#include <iostream>
#include <numbers>
#include <random>
#include <vector>

namespace {

    using namespace lfs::core;
    using namespace lfs::training;
    namespace cp = lfs::training::camera_pose;
    using Pose = std::array<float, 16>;

    constexpr int kWidth = 64;
    constexpr int kHeight = 48;

    bool cuda_available() {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }

    // Splats of about one scene unit: no pixel of the image crosses the alpha cutoff when the camera moves.
    constexpr float kWideSplats = 2.2f;

    // Eight splats of different size, orientation and view-dependent colour, about three units in front, their
    // log-scales raised by log_scale_offset.
    SplatData make_scene(const float log_scale_offset = 0.0f) {
        constexpr size_t n = 8;
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        std::vector<float> means, sh0, shN, scales, rotations, opacities;
        for (size_t i = 0; i < n; ++i) {
            means.insert(means.end(), {0.6f * u(rng), 0.45f * u(rng), 0.5f * u(rng)});
            sh0.insert(sh0.end(), {u(rng), u(rng), u(rng)});
            for (int k = 0; k < 9; ++k)
                shN.push_back(0.4f * u(rng));
            scales.insert(scales.end(), {-2.2f + log_scale_offset + 0.4f * u(rng), -2.0f + log_scale_offset + 0.4f * u(rng),
                                         -2.6f + log_scale_offset + 0.3f * u(rng)});
            rotations.insert(rotations.end(), {1.0f, 0.4f * u(rng), 0.4f * u(rng), 0.4f * u(rng)});
            opacities.push_back(0.5f + u(rng));
        }
        return SplatData(1,
                         Tensor::from_vector(means, {n, size_t{3}}, Device::CUDA),
                         Tensor::from_vector(sh0, {n, size_t{1}, size_t{3}}, Device::CUDA),
                         Tensor::from_vector(shN, {n, size_t{3}, size_t{3}}, Device::CUDA),
                         Tensor::from_vector(scales, {n, size_t{3}}, Device::CUDA),
                         Tensor::from_vector(rotations, {n, size_t{4}}, Device::CUDA),
                         Tensor::from_vector(opacities, {n, size_t{1}}, Device::CUDA),
                         1.0f);
    }

    Pose start_pose() {
        const float phi[3] = {0.05f, -0.08f, 0.03f};
        float E[9];
        cp::exp_so3(phi, E);
        return {E[0], E[1], E[2], 0.1f, E[3], E[4], E[5], -0.05f, E[6], E[7], E[8], 3.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    }

    Pose offset_pose(const std::array<float, 6>& off) {
        const Pose start = start_pose();
        Pose w2c;
        float centre[3];
        cp::compose(start.data(), off.data(), w2c.data(), centre);
        return w2c;
    }

    Camera make_camera(const Pose& w2c, CameraModelType type = CameraModelType::PINHOLE, bool native = false) {
        auto R = Tensor::from_vector({w2c[0], w2c[1], w2c[2], w2c[4], w2c[5], w2c[6], w2c[8], w2c[9], w2c[10]},
                                     {3, 3}, Device::CPU);
        auto T = Tensor::from_vector({w2c[3], w2c[7], w2c[11]}, {3}, Device::CPU);
        return Camera(R, T, 70.0f, 70.0f, kWidth / 2.0f, kHeight / 2.0f, native ? Tensor::from_vector({.02f, -.004f}, {2}, Device::CPU) : Tensor{},
                      type == CameraModelType::THIN_PRISM_FISHEYE ? Tensor::from_vector({.002f, -.003f, .004f, .001f, -.005f, .003f}, {6}, Device::CPU) : Tensor{}, type,
                      "pose_gradient", "", std::filesystem::path{}, kWidth, kHeight, 0);
    }

    // Low-frequency loss weights [3, H, W]. With per-pixel random weights the finite difference is dominated by
    // pixels crossing the 1/255 alpha cutoff, which the rasterizer's gradient leaves out by design.
    std::vector<float> weights() {
        std::vector<float> w(3 * kWidth * kHeight);
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < kHeight; ++y)
                for (int x = 0; x < kWidth; ++x)
                    w[(c * kHeight + y) * kWidth + x] =
                        static_cast<float>(std::sin(2.0 * std::numbers::pi * (x + 0.5) / kWidth + 1.3 * c) *
                                           std::cos(2.0 * std::numbers::pi * (y + 0.5) / kHeight - 0.7 * c));
        return w;
    }

    double dot(const Tensor& image, const std::vector<float>& w) {
        const auto values = image.cpu().contiguous().to_vector();
        double sum = 0.0;
        for (size_t i = 0; i < values.size(); ++i)
            sum += double(values[i]) * w[i];
        return sum;
    }

    // L(offset) = <image, image_w> + <normal, normal_w> rendered from compose(start, offset).
    double render_loss(const std::array<float, 6>& off, const std::vector<float>& image_w,
                       const std::vector<float>& normal_w, const float log_scale_offset) {
        auto model = make_scene(log_scale_offset);
        auto camera = make_camera(offset_pose(off));
        auto bg = Tensor::full({3}, 0.3f, Device::CUDA);
        const bool normals = !normal_w.empty();
        auto forward = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, false, {}, normals, true, 1.0f, false);
        EXPECT_TRUE(forward.has_value());
        if (!forward)
            return 0.0;
        double loss = image_w.empty() ? 0.0 : dot(forward->first.image, image_w);
        if (normals)
            loss += dot(forward->first.normal, normal_w);
        forward->second.release_forward_context();
        return loss;
    }

    void expect_matches_finite_differences(const std::array<float, 6>& analytic, const std::vector<float>& image_w,
                                           const std::vector<float>& normal_w, const float log_scale_offset = 0.0f) {
        constexpr float h = 1e-3f;
        std::array<double, 6> numeric{};
        double scale = 0.0;
        for (int k = 0; k < 6; ++k) {
            std::array<float, 6> plus{}, minus{};
            plus[k] = h;
            minus[k] = -h;
            numeric[k] = (render_loss(plus, image_w, normal_w, log_scale_offset) -
                          render_loss(minus, image_w, normal_w, log_scale_offset)) /
                         (2.0 * h);
            scale = std::max(scale, std::abs(numeric[k]));
        }
        ASSERT_GT(scale, 1e-3) << "the test scene must respond to the camera pose";
        for (int k = 0; k < 6; ++k)
            EXPECT_NEAR(analytic[k], numeric[k], 0.03 * scale + 0.03 * std::abs(numeric[k])) << "component " << k;
    }

    std::array<float, 6> offset_gradient(const Tensor& grad_w2c, const Tensor& grad_cam_position) {
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto g_w2c = grad_w2c.cpu().to_vector();
        const auto g_c = grad_cam_position.cpu().to_vector();
        const Pose start = start_pose();
        const std::array<float, 6> zero{};
        std::array<float, 6> out{};
        cp::offset_grad(start.data(), zero.data(), g_w2c.data(), g_c.data(), out.data());
        return out;
    }

    // The offset gradient of <image, image_w> from fast_rasterize_camera_backward.
    std::array<float, 6> frozen_image_gradient(SplatData& model, const std::vector<float>& image_w) {
        auto camera = make_camera(start_pose());
        auto bg = Tensor::full({3}, 0.3f, Device::CUDA);
        auto forward = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, false, {}, false, true, 1.0f, false);
        EXPECT_TRUE(forward.has_value()) << lfs::format_for_developer(forward.error());
        if (!forward)
            return {};
        auto grad_image = Tensor::from_vector(image_w, {size_t{3}, size_t{kHeight}, size_t{kWidth}}, Device::CUDA);
        auto grad_w2c = Tensor::zeros({16}, Device::CUDA);
        auto grad_cam_position = Tensor::zeros({3}, Device::CUDA);
        fast_rasterize_camera_backward(forward->second, grad_image, model, grad_w2c.ptr<float>(),
                                       grad_cam_position.ptr<float>());
        return offset_gradient(grad_w2c, grad_cam_position);
    }

    struct PreprocessMode {
        bool previous = fast_lfs::rasterization::force_generic_preprocess_for_testing();
        explicit PreprocessMode(bool dense) {
            fast_lfs::rasterization::set_force_generic_preprocess_for_testing(dense);
        }
        ~PreprocessMode() { fast_lfs::rasterization::set_force_generic_preprocess_for_testing(previous); }
    };

    struct PoseBackward {
        Tensor matrix = Tensor::full({16}, 123.f, Device::CUDA);
        Tensor center = Tensor::full({3}, 123.f, Device::CUDA);
        int sparse = -1;

        FastGSFusedExtraGradients bind() {
            FastGSFusedExtraGradients extra{};
            extra.reg_rendered_only = true;
            extra.grad_w2c = matrix.ptr<float>();
            extra.grad_cam_position = center.ptr<float>();
            extra.post_backward_hook = {
                .fn = [](void* user, const unsigned int*, size_t, bool used_sparse, cudaStream_t) {
                    *static_cast<int*>(user) = used_sparse ? 1 : 0;
                },
                .user = &sparse};
            return extra;
        }

        std::array<float, 15> read(bool dense) const {
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_EQ(sparse, dense ? 0 : 1);
            const auto w = matrix.cpu().to_vector(), c = center.cpu().to_vector();
            std::array<float, 15> result{};
            std::copy_n(w.begin(), 12, result.begin());
            std::copy_n(c.begin(), 3, result.begin() + 12);
            for (int i = 12; i < 16; ++i)
                EXPECT_FLOAT_EQ(w[i], 0.f);
            return result;
        }
    };
} // namespace

TEST(CameraPoseGradientTest, SparseMatrixAndCenterMatchDenseAndIndependentFiniteDifferences) {
    if (!cuda_available())
        GTEST_SKIP();
    const auto w = weights();
    auto rgb = Tensor::from_vector(w, {3, kHeight, kWidth}, Device::CUDA);
    auto bg = Tensor::full({3}, .3f, Device::CUDA);
    for (const auto type : {CameraModelType::PINHOLE, CameraModelType::THIN_PRISM_FISHEYE}) {
        SCOPED_TRACE(static_cast<int>(type));
        const bool native = type != CameraModelType::PINHOLE;
        const auto backward = [&](bool dense, bool geometry, bool isolated) {
            const PreprocessMode guard(dense);
            auto model = make_scene(kWideSplats);
            auto camera = make_camera(start_pose(), type, native);
            AdamOptimizer opt(model, {.lr = .001f, .sh_warmup = false});
            opt.allocate_gradients();
            PoseBackward pose;
            auto extra = pose.bind();
            extra.value_only_geometry_grad = isolated;
            auto f = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, false, {}, geometry, geometry,
                                            1.f, false, nullptr, geometry)
                         .value();
            fast_rasterize_backward(f.second, rgb, model, opt, {}, {}, DensificationType::None, 1, extra,
                                    geometry ? Tensor::ones({kHeight, kWidth}, Device::CUDA) : Tensor{},
                                    geometry ? rgb : Tensor{});
            return pose.read(dense);
        };
        const auto sparse = backward(false, false, false);
        const auto dense = backward(true, false, false);
        const auto isolated = backward(false, true, true);
        const auto surface = backward(false, true, false);
        const auto dense_surface = backward(true, true, false);
        for (int i = 0; i < 15; ++i) {
            EXPECT_NEAR(sparse[i], dense[i], 2e-4f * (1.f + std::abs(dense[i]))) << i;
            EXPECT_NEAR(isolated[i], sparse[i], 2e-4f * (1.f + std::abs(sparse[i]))) << i;
            EXPECT_NEAR(surface[i], dense_surface[i], 2e-4f * (1.f + std::abs(dense_surface[i]))) << i;
        }

        // Perturb the two independent device inputs, bypassing the rigid-pose chain rule.
        auto model = make_scene(kWideSplats);
        auto camera = make_camera(start_pose(), type, native);
        const auto initial_center = camera.cam_position().cpu().to_vector();
        auto loss = [&](int i, float delta) {
            auto matrix = start_pose();
            auto center = initial_center;
            if (i < 12)
                matrix[i] += delta;
            else
                center[i - 12] += delta;
            auto m = Tensor::from_vector(std::vector<float>(matrix.begin(), matrix.end()), {16}, Device::CUDA);
            auto c = Tensor::from_vector(center, {3}, Device::CUDA);
            camera.set_device_pose(m.ptr<float>(), c.ptr<float>(), m.stream());
            auto f = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, false, {}, false, false, 1.f, false).value();
            return dot(f.first.image, w);
        };
        for (const auto& [begin, end] : {std::pair{0, 12}, std::pair{12, 15}}) {
            const float h = begin == 0 ? .001f : .01f;
            std::array<double, 15> numeric{};
            double scale = 0;
            for (int i = begin; i < end; ++i) {
                numeric[i] = (loss(i, h) - loss(i, -h)) / (2. * h);
                scale = std::max(scale, std::abs(numeric[i]));
            }
            ASSERT_GT(scale, .001);
            for (int i = begin; i < end; ++i)
                EXPECT_NEAR(sparse[i], numeric[i], .03 * (scale + std::abs(numeric[i]))) << i;
        }
    }
}

TEST(CameraPoseGradientTest, DepthCoherenceMovesOnlyGaussians) {
    if (!cuda_available())
        GTEST_SKIP();
    for (bool dense : {false, true}) {
        const PreprocessMode guard(dense);
        for (auto type : {CameraModelType::PINHOLE, CameraModelType::THIN_PRISM_FISHEYE}) {
            auto model = make_scene(kWideSplats);
            const auto before = model.means().cpu().to_vector();
            auto camera = make_camera(start_pose(), type, type != CameraModelType::PINHOLE);
            auto bg = Tensor::zeros({3}, Device::CUDA);
            AdamOptimizer opt(model, {.lr = .001f, .sh_warmup = false});
            opt.allocate_gradients();
            PoseBackward pose;
            auto extra = pose.bind();
            extra.depth_coherence_reg_weight = 1.f;
            auto f = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, false, {}, false, true).value();
            fast_rasterize_backward(f.second, Tensor::zeros_like(f.first.image), model, opt, {}, {},
                                    DensificationType::None, 1, extra);
            for (float g : pose.read(dense))
                EXPECT_FLOAT_EQ(g, 0.f);
            EXPECT_NE(before, model.means().cpu().to_vector());
        }
    }
}

TEST(CameraPoseGradientTest, RenderedShLossMatchesAndDenseRetainsRegularizerMomentum) {
    if (!cuda_available())
        GTEST_SKIP();
    const auto run = [](bool dense) {
        const PreprocessMode guard(dense);
        auto model = make_scene(kWideSplats);
        auto camera = make_camera(start_pose());
        auto bg = Tensor::zeros({3}, Device::CUDA);
        AdamOptimizer opt(model, {.lr = .001f, .sh_warmup = false});
        opt.allocate_gradients();
        const float hidden_z = -10.f;
        EXPECT_EQ(cudaMemcpy(model.means().ptr<float>() + 2, &hidden_z, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        auto loss = Tensor::zeros({1}, Device::CUDA);
        const auto step = [&](int iteration, float weight) {
            PoseBackward pose;
            auto extra = pose.bind();
            extra.sh_rest_reg_weight = weight;
            extra.sh_rest_reg_loss_out = loss.ptr<float>();
            auto f = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, false).value();
            fast_rasterize_backward(f.second, Tensor::zeros_like(f.first.image), model, opt, {}, {},
                                    DensificationType::None, iteration, extra);
            pose.read(dense);
        };
        step(1, .5f);
        const auto reported = loss.cpu().to_vector().front();
        EXPECT_GT(reported, 0.f);
        if (dense) {
            // No second-step image or regularizer gradient. Movement requires a stored first moment.
            EXPECT_FALSE(model.shN_value_quantized());
            const auto first = model.shN_canonical_cpu().to_vector();
            step(2, 0.f);
            const auto second = model.shN_canonical_cpu().to_vector();
            double shrinkage = 0.;
            for (size_t i = 0; i < first.size(); ++i)
                shrinkage += std::abs(first[i]) - std::abs(second[i]);
            EXPECT_GT(shrinkage, 1e-4);
        }
        return reported;
    };
    const float dense = run(true);
    EXPECT_NEAR(run(false), dense, 1e-6f);
}

TEST(CameraPoseGradientTest, HeldMeanAndLazyGeometrySurviveSparseDenseFlush) {
    if (!cuda_available())
        GTEST_SKIP();
    const auto run = [](bool explicit_flush, bool hold) {
        auto model = make_scene();
        auto camera = make_camera(start_pose());
        auto bg = Tensor::full({3}, .3f, Device::CUDA);
        auto rgb = Tensor::from_vector(weights(), {3, kHeight, kWidth}, Device::CUDA);
        AdamOptimizer opt(model, {.lr = .001f, .sh_warmup = false});
        opt.allocate_gradients();
        // Start at the lazy geometry threshold without running 2000 warm-up renders.
        for (auto type : AdamOptimizer::all_param_types())
            opt.get_state_mutable(type)->step_count = 2000;
        const auto step = [&](int iteration, bool dense) {
            const PreprocessMode guard(dense);
            PoseBackward pose;
            auto extra = pose.bind();
            extra.mrnf_fold.hold_invisible_means = hold;
            auto f = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, false).value();
            fast_rasterize_backward(f.second, rgb, model, opt, {}, {}, DensificationType::None, iteration, extra);
            pose.read(dense);
        };
        const auto stamps = [&] {
            auto& buffer = opt.geom_last_step_mutable();
            std::vector<std::uint16_t> values(model.size());
            EXPECT_EQ(cudaMemcpy(values.data(), buffer.ptr<uint8_t>(), values.size() * sizeof(std::uint16_t),
                                 cudaMemcpyDeviceToHost),
                      cudaSuccess);
            return values;
        };
        const auto snapshot = [&] {
            std::vector<float> values;
            for (const auto* tensor : {&model.means(), &model.rotation_raw(), &model.sh0()}) {
                const auto v = tensor->cpu().to_vector();
                values.insert(values.end(), v.begin(), v.end());
            }
            for (auto type : {ParamType::Means, ParamType::Rotation, ParamType::Sh0}) {
                const auto& state = *opt.get_state(type);
                const auto bytes = state.exp_avg.cpu();
                const auto* data = bytes.ptr<uint8_t>();
                values.insert(values.end(), data, data + bytes.numel());
                const auto bounds = state.joint_bounds.cpu().to_vector();
                values.insert(values.end(), bounds.begin(), bounds.end());
            }
            return values;
        };
        step(2001, false);
        // Give row zero real image momentum, then move it behind the camera.
        const float hidden_z = -10.f;
        EXPECT_EQ(cudaMemcpy(model.means().ptr<float>() + 2, &hidden_z, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        const auto first_mean = [&] {
            const auto m = model.means().cpu().to_vector();
            return std::array{m[0], m[1], m[2]};
        };
        const auto hidden = first_mean();
        step(2002, false);
        EXPECT_EQ(stamps().front(), 2001u);
        EXPECT_EQ(first_mean() == hidden, hold);
        if (explicit_flush)
            fast_rasterize_flush_lazy_adam(model, opt);
        step(2003, true);
        EXPECT_EQ(first_mean() == hidden, hold);
        for (auto stamp : stamps())
            EXPECT_EQ(stamp, 2003u);
        const auto eager = snapshot();
        fast_rasterize_flush_lazy_adam(model, opt);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(snapshot(), eager);
        return model.sh0().cpu().to_vector();
    };
    const auto implicit = run(false, true);
    const auto settled = run(true, true);
    ASSERT_EQ(implicit.size(), settled.size());
    for (size_t i = 0; i < 3; ++i)
        EXPECT_NEAR(implicit[i], settled[i], 2e-6f);
    run(false, false);
}

TEST(CameraPoseGradientTest, FrozenImageGradientMatchesFiniteDifferences) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    const auto image_w = weights();
    auto model = make_scene();
    const auto means_before = model.means().cpu().to_vector();
    const auto opacity_before = model.opacity_raw().cpu().to_vector();
    const auto analytic = frozen_image_gradient(model, image_w);

    EXPECT_EQ(model.means().cpu().to_vector(), means_before) << "the camera backward must not move the model";
    EXPECT_EQ(model.opacity_raw().cpu().to_vector(), opacity_before);
    expect_matches_finite_differences(analytic, image_w, {});
}

// The camera position enters only through the colours' view direction (grad_cam_position), and only the translation
// moves it. With the small splats that term stays inside the tolerance; with wide splats no pixel crosses the alpha
// cutoff, the finite differences agree to 1% of the largest component and leaving the term out fails.
TEST(CameraPoseGradientTest, FrozenImageGradientOfWideSplatsMatchesFiniteDifferences) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    const auto image_w = weights();
    auto model = make_scene(kWideSplats);
    expect_matches_finite_differences(frozen_image_gradient(model, image_w), image_w, {}, kWideSplats);
}

// Wide splats here too: with the small ones the finite differences of the normals drift with the step size.
TEST(CameraPoseGradientTest, TrainingBackwardNormalGradientMatchesFiniteDifferences) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    const auto normal_w = weights();
    auto model = make_scene(kWideSplats);
    auto camera = make_camera(start_pose());
    auto bg = Tensor::full({3}, 0.3f, Device::CUDA);
    auto forward = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, false, {}, true, true, 1.0f, false);
    ASSERT_TRUE(forward.has_value()) << lfs::format_for_developer(forward.error());

    AdamConfig cfg{.lr = 0.001f, .beta1 = 0.9, .beta2 = 0.999, .eps = 1e-15};
    AdamOptimizer optimizer(model, cfg);
    optimizer.allocate_gradients();
    optimizer.zero_grad(0);
    auto grad_w2c = Tensor::zeros({16}, Device::CUDA);
    auto grad_cam_position = Tensor::zeros({3}, Device::CUDA);
    FastGSFusedExtraGradients extra;
    extra.grad_w2c = grad_w2c.ptr<float>();
    extra.grad_cam_position = grad_cam_position.ptr<float>();
    auto grad_normal = Tensor::from_vector(normal_w, {size_t{3}, size_t{kHeight}, size_t{kWidth}}, Device::CUDA);
    fast_rasterize_backward(forward->second, Tensor::zeros_like(forward->first.image), model, optimizer, {}, {},
                            DensificationType::None, 1, extra, {}, grad_normal);
    const auto analytic = offset_gradient(grad_w2c, grad_cam_position);

    expect_matches_finite_differences(analytic, {}, normal_w, kWideSplats);
}

TEST(CameraPoseGradientTest, NativeColourNormalAndSurfacePose) {
    if (!cuda_available())
        GTEST_SKIP();
    const auto w = weights();
    const std::vector<float> depth(w.begin(), w.begin() + kWidth * kHeight);
    auto bg = Tensor::full({3}, .3f, Device::CUDA);
    auto rgb = Tensor::from_vector(w, {3, kHeight, kWidth}, Device::CUDA);
    auto dz = Tensor::from_vector(depth, {kHeight, kWidth}, Device::CUDA);
    for (auto type : {CameraModelType::PINHOLE, CameraModelType::FISHEYE, CameraModelType::THIN_PRISM_FISHEYE}) {
        for (bool mip : {false, true}) {
            SCOPED_TRACE(::testing::Message() << int(type) << " mip " << mip);
            auto model = make_scene(kWideSplats);
            auto render = [&](Camera& camera) {
                return fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, mip, {}, true, true, 1.f, false, nullptr, true);
            };
            auto gradient = [&](bool isolated, bool geometry) {
                auto camera = make_camera(start_pose(), type, true);
                auto f = render(camera).value();
                AdamOptimizer opt(model, {.lr = 0.f});
                opt.allocate_gradients();
                opt.zero_grad(1);
                auto gw = Tensor::zeros({16}, Device::CUDA), gc = Tensor::zeros({3}, Device::CUDA);
                FastGSFusedExtraGradients extra;
                extra.grad_w2c = gw.ptr<float>();
                extra.grad_cam_position = gc.ptr<float>();
                extra.value_only_geometry_grad = isolated;
                fast_rasterize_backward(f.second, rgb, model, opt, {}, {}, DensificationType::None, 1, extra,
                                        geometry ? dz : Tensor{}, geometry ? rgb : Tensor{}, true);
                return std::pair{offset_gradient(gw, gc), opt.get_grad(ParamType::Opacity).cpu().to_vector()};
            };
            const auto [isolated, opacity] = gradient(true, true);
            const auto [colour, rgb_opacity] = gradient(false, false);
            ASSERT_EQ(opacity.size(), rgb_opacity.size());
            for (size_t i = 0; i < opacity.size(); ++i)
                EXPECT_NEAR(opacity[i], rgb_opacity[i], 1e-4f * (1 + std::abs(rgb_opacity[i])));
            for (int k = 0; k < 6; ++k)
                EXPECT_NEAR(isolated[k], colour[k], 1e-4f * (1 + std::abs(colour[k])));
            const auto analytic = gradient(false, true).first;
            for (float g : analytic)
                EXPECT_TRUE(std::isfinite(g));
            // MIP's determinant ratio is detached. Only compare full finite differences without MIP.
            if (mip)
                continue;
            auto loss = [&](int k, float delta) {
                std::array<float, 6> off{};
                off[k] = delta;
                auto camera = make_camera(offset_pose(off), type, true);
                auto f = render(camera).value();
                return dot(f.first.image, w) + dot(f.first.normal, w) + dot(f.first.depth, depth);
            };
            std::array<double, 6> numeric{};
            double scale = 0;
            for (int k = 0; k < 6; ++k) {
                numeric[k] = (loss(k, .001f) - loss(k, -.001f)) / .002;
                scale = std::max(scale, std::abs(numeric[k]));
            }
            ASSERT_GT(scale, .001);
            for (int k = 0; k < 6; ++k)
                EXPECT_NEAR(analytic[k], numeric[k], .03 * (scale + std::abs(numeric[k]))) << k;
        }
    }
}

TEST(CameraPoseGradientTest, TrainingBackwardSurfaceDepthGradientMatchesFiniteDifferences) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";

    // Moderate flat tilted splats well inside rho < 0.5 (no limiter clamp).
    auto make_flat_scene = []() {
        constexpr size_t n = 3;
        auto means = Tensor::from_vector({0.0f, 0.0f, 0.2f, 0.25f, -0.15f, 0.4f, -0.22f, 0.16f, -0.1f},
                                         {n, 3}, Device::CUDA);
        auto sh0 = Tensor::full({n, 1, 3}, 0.5f, Device::CUDA);
        auto shN = Tensor::zeros({n, 0, 3}, Device::CUDA);
        auto scales = Tensor::from_vector({-1.15f, -1.25f, -3.0f, -1.2f, -1.35f, -3.2f, -1.1f, -1.3f, -2.9f},
                                          {n, 3}, Device::CUDA);
        auto rotations = Tensor::from_vector({0.90f, 0.14f, 0.38f, -0.12f,
                                              0.88f, -0.22f, 0.34f, 0.18f,
                                              0.92f, 0.18f, -0.32f, 0.08f},
                                             {n, 4}, Device::CUDA);
        auto opacities = Tensor::full({n, 1}, 1.5f, Device::CUDA);
        return SplatData(0, means, sh0, shN, scales, rotations, opacities, 1.0f);
    };

    auto model = make_flat_scene();
    auto camera = make_camera(start_pose());
    auto bg = Tensor::full({3}, 0.3f, Device::CUDA);
    auto forward0 = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, false, {}, false, true, 1.0f, false, nullptr, true);
    ASSERT_TRUE(forward0.has_value()) << lfs::format_for_developer(forward0.error());
    const auto alpha_cpu = forward0->first.alpha.cpu().to_vector();
    forward0->second.release_forward_context();

    std::vector<float> depth_w(kWidth * kHeight, 0.0f);
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const size_t i = static_cast<size_t>(y) * kWidth + x;
            if (alpha_cpu[i] > 0.25f) {
                depth_w[i] = static_cast<float>(std::sin(2.0 * std::numbers::pi * (x + 0.5) / kWidth) *
                                                    std::cos(2.0 * std::numbers::pi * (y + 0.5) / kHeight) +
                                                0.3);
            }
        }
    }
    auto grad_depth = Tensor::from_vector(depth_w, {size_t{kHeight}, size_t{kWidth}}, Device::CUDA);

    // 1. value_only_geometry_grad=false: full surface-depth camera pose gradient matches FD.
    {
        auto forward = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, false, {}, false, true, 1.0f, false, nullptr, true);
        ASSERT_TRUE(forward.has_value()) << lfs::format_for_developer(forward.error());
        AdamConfig cfg{.lr = 0.001f, .beta1 = 0.9, .beta2 = 0.999, .eps = 1e-15};
        AdamOptimizer optimizer(model, cfg);
        optimizer.allocate_gradients();
        optimizer.zero_grad(0);
        auto grad_w2c = Tensor::zeros({16}, Device::CUDA);
        auto grad_cam_position = Tensor::zeros({3}, Device::CUDA);
        FastGSFusedExtraGradients extra;
        extra.grad_w2c = grad_w2c.ptr<float>();
        extra.grad_cam_position = grad_cam_position.ptr<float>();
        extra.value_only_geometry_grad = false;
        fast_rasterize_backward(forward->second, Tensor::zeros_like(forward->first.image), model, optimizer, {}, {},
                                DensificationType::None, 1, extra, grad_depth);
        const auto analytic = offset_gradient(grad_w2c, grad_cam_position);

        auto depth_loss_at = [&](const std::array<float, 6>& off) {
            auto m = make_flat_scene();
            auto c = make_camera(offset_pose(off));
            auto f = fast_rasterize_forward(c, m, bg, 0, 0, 0, 0, false, {}, false, true, 1.0f, false, nullptr, true);
            EXPECT_TRUE(f.has_value());
            if (!f)
                return 0.0;
            const double val = dot(f->first.depth, depth_w);
            f->second.release_forward_context();
            return val;
        };
        constexpr float h = 1e-3f;
        std::array<double, 6> numeric{};
        double scale = 0.0;
        for (int k = 0; k < 6; ++k) {
            std::array<float, 6> plus{}, minus{};
            plus[k] = h;
            minus[k] = -h;
            numeric[k] = (depth_loss_at(plus) - depth_loss_at(minus)) / (2.0 * h);
            scale = std::max(scale, std::abs(numeric[k]));
        }
        ASSERT_GT(scale, 1e-3);
        for (int k = 0; k < 6; ++k)
            EXPECT_NEAR(analytic[k], numeric[k], 0.03 * scale + 0.03 * std::abs(numeric[k])) << "component " << k;
    }

    // 2. value_only_geometry_grad=true: depth-plane gradients must NOT leak into camera pose!
    {
        auto forward = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, false, {}, false, true, 1.0f, false, nullptr, true);
        ASSERT_TRUE(forward.has_value()) << lfs::format_for_developer(forward.error());
        AdamConfig cfg{.lr = 0.001f, .beta1 = 0.9, .beta2 = 0.999, .eps = 1e-15};
        AdamOptimizer optimizer(model, cfg);
        optimizer.allocate_gradients();
        optimizer.zero_grad(0);
        auto grad_w2c = Tensor::zeros({16}, Device::CUDA);
        auto grad_cam_position = Tensor::zeros({3}, Device::CUDA);
        FastGSFusedExtraGradients extra;
        extra.grad_w2c = grad_w2c.ptr<float>();
        extra.grad_cam_position = grad_cam_position.ptr<float>();
        extra.value_only_geometry_grad = true;
        fast_rasterize_backward(forward->second, Tensor::zeros_like(forward->first.image), model, optimizer, {}, {},
                                DensificationType::None, 1, extra, grad_depth);
        const auto analytic = offset_gradient(grad_w2c, grad_cam_position);
        for (int k = 0; k < 6; ++k)
            EXPECT_NEAR(analytic[k], 0.0f, 1e-6f) << "value_only_geometry_grad leaked depth plane into pose[" << k << "]";
    }
}

namespace {
    void upload_pose_gradient(CameraPoseOffsets& poses, const Pose& gradient, const std::array<float, 3>& centre_gradient) {
        ASSERT_EQ(cudaMemcpy(poses.grad_w2c(), gradient.data(), sizeof(gradient), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(poses.grad_cam_position(), centre_gradient.data(), sizeof(centre_gradient), cudaMemcpyHostToDevice), cudaSuccess);
    }

    void expect_drawn_poses(const std::vector<std::shared_ptr<Camera>>& views, const float* owner_pose,
                            const float* centre, bool committed) {
        const auto shared_centre = views.front()->cam_position().cpu().to_vector();
        for (const auto& camera : views) {
            const auto& rotation = camera->undistort_params().view_rotation;
            const auto device = camera->world_view_transform().cpu().to_vector();
            const auto r = camera->R().to_vector(), t = camera->T().to_vector();
            EXPECT_EQ(camera->cam_position().cpu().to_vector(), shared_centre);
            for (int i = 0; i < 3; ++i) {
                EXPECT_NEAR(shared_centre[i], centre[i], 2e-6f);
                for (int j = 0; j < 4; ++j) {
                    double expected = 0;
                    for (int k = 0; k < 3; ++k)
                        expected += double(rotation[3 * k + i]) * owner_pose[4 * k + j];
                    EXPECT_NEAR(device[4 * i + j], expected, 2e-6f);
                    if (committed)
                        EXPECT_NEAR(j == 3 ? t[i] : r[3 * i + j], expected, 2e-6f);
                }
            }
        }
    }
} // namespace

TEST(CameraPoseOffsetsTest, DrawnViewsShareOneMovingPhotograph) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    const auto ordinary = std::make_shared<Camera>(make_camera(start_pose()));
    for (auto model : {CameraModelType::EQUIRECTANGULAR, CameraModelType::FISHEYE}) {
        const auto photograph = std::make_shared<Camera>(
            ordinary->R(), ordinary->T(), 14, 14, 32, 24, Tensor{}, Tensor{}, model,
            "photo.png", "photo.png", std::filesystem::path{}, 64, 48, 4);
        const auto plan = plan_camera_views(*photograph, std::numbers::pi_v<float>);
        const auto views = make_camera_views(*photograph, plan, 31);
        ASSERT_EQ(views.size(), 6u);
        std::vector<std::shared_ptr<Camera>> draws{ordinary};
        draws.insert(draws.end(), views.begin(), views.end());
        auto groups = group_camera_views(draws, std::array{ordinary, photograph});
        ASSERT_TRUE(groups);
        CameraPoseOffsets poses(std::move(*groups));
        const auto start = photograph->world_view_transform().cpu().to_vector();
        const auto start_centre = photograph->cam_position().cpu().to_vector();
        upload_pose_gradient(poses, Pose{1, 2, -3, 4, 1, -1, 4, 2, -2, 4, 0, 1}, {1, -2, 3});
        cudaStream_t stream;
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        for (int draw : {3, 1}) {
            poses.step(*views[draw], 0.015f, 0.031f, stream);
            const auto state = poses.download();
            ASSERT_EQ(state.steps.size(), 2u);
            EXPECT_EQ(state.steps[0], 0);
            EXPECT_EQ(state.steps[1], draw == 3 ? 1 : 2);
            Pose refined;
            std::array<float, 3> centre;
            cp::compose(start.data(), state.offsets.data() + 6, refined.data(), centre.data());
            expect_drawn_poses(views, refined.data(), centre.data(), false);
        }
        poses.commit();
        const auto pose = photograph->world_view_transform().cpu().to_vector();
        const auto centre = photograph->cam_position().cpu().to_vector();
        const auto r = photograph->R().to_vector(), t = photograph->T().to_vector();
        EXPECT_NE(pose, start);
        for (int i = 0; i < 3; ++i) {
            EXPECT_EQ(t[i], pose[4 * i + 3]);
            for (int j = 0; j < 3; ++j)
                EXPECT_EQ(r[3 * i + j], pose[4 * i + j]);
        }
        EXPECT_EQ(views.front()->cam_position().cpu().to_vector(), centre);
        expect_drawn_poses(views, pose.data(), centre.data(), true);
        poses.restore_start_poses();
        EXPECT_EQ(photograph->world_view_transform().cpu().to_vector(), start);
        expect_drawn_poses(views, start.data(), start_centre.data(), true);
        ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }
}

namespace {
    constexpr int kPanoramaWidth = 1024;
    constexpr int kPanoramaHeight = 512;

    // Splats two to three units away on every side of the origin, so each panorama view sees some.
    SplatData make_surrounding_scene(int per_side = 14) {
        std::mt19937 rng(11);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        std::vector<float> means, sh0, shN, scales, rotations, opacities;
        for (int axis = 0; axis < 3; ++axis) {
            for (const float side : {-1.0f, 1.0f}) {
                for (int k = 0; k < per_side; ++k) {
                    std::array<float, 3> mean{1.3f * u(rng), 1.3f * u(rng), 1.3f * u(rng)};
                    mean[axis] = side * (2.5f + 0.4f * u(rng));
                    means.insert(means.end(), mean.begin(), mean.end());
                    sh0.insert(sh0.end(), {1.5f * u(rng), 1.5f * u(rng), 1.5f * u(rng)});
                    shN.insert(shN.end(), 9, 0.0f);
                    scales.insert(scales.end(), {-2.0f + 0.3f * u(rng), -2.0f + 0.3f * u(rng), -2.0f + 0.3f * u(rng)});
                    rotations.insert(rotations.end(), {1.0f, 0.4f * u(rng), 0.4f * u(rng), 0.4f * u(rng)});
                    opacities.push_back(1.5f + 0.5f * u(rng));
                }
            }
        }
        const size_t n = opacities.size();
        return SplatData(1,
                         Tensor::from_vector(means, {n, size_t{3}}, Device::CUDA),
                         Tensor::from_vector(sh0, {n, size_t{1}, size_t{3}}, Device::CUDA),
                         Tensor::from_vector(shN, {n, size_t{3}, size_t{3}}, Device::CUDA),
                         Tensor::from_vector(scales, {n, size_t{3}}, Device::CUDA),
                         Tensor::from_vector(rotations, {n, size_t{4}}, Device::CUDA),
                         Tensor::from_vector(opacities, {n, size_t{1}}, Device::CUDA),
                         1.0f);
    }

    Pose identity_pose() {
        return {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    }

    Pose moved_pose(const std::array<float, 6>& offset) {
        const Pose start = identity_pose();
        Pose w2c;
        float centre[3];
        cp::compose(start.data(), offset.data(), w2c.data(), centre);
        return w2c;
    }

    std::shared_ptr<Camera> make_photograph(const Pose& w2c, const std::filesystem::path& image,
                                            const std::filesystem::path& mask) {
        const auto base = make_camera(w2c);
        return std::make_shared<Camera>(base.R(), base.T(), 1, 1, kPanoramaWidth / 2, kPanoramaHeight / 2, Tensor{},
                                        Tensor{}, CameraModelType::EQUIRECTANGULAR, "photo.png", image, mask,
                                        kPanoramaWidth, kPanoramaHeight, 1);
    }

    // Float [C, H, W] at a continuous pixel position (pixel k spans [k, k + 1]), clamped at the border.
    float sample(const std::vector<float>& image, const int width, const int height, const int channel, float x,
                 float y) {
        x = std::clamp(x - 0.5f, 0.0f, width - 1.0f);
        y = std::clamp(y - 0.5f, 0.0f, height - 1.0f);
        const int x0 = std::min(static_cast<int>(x), width - 2), y0 = std::min(static_cast<int>(y), height - 2);
        const float fx = x - x0, fy = y - y0;
        const auto at = [&](const int px, const int py) { return image[(channel * height + py) * width + px]; };
        return (1 - fy) * ((1 - fx) * at(x0, y0) + fx * at(x0 + 1, y0)) + fy * ((1 - fx) * at(x0, y0 + 1) + fx * at(x0 + 1, y0 + 1));
    }

    // The 8-bit equirectangular photograph of `scene` taken at `w2c`: every panorama pixel shows its ray in the
    // render of the panorama view facing most along it, the inverse of the lookup the views load the photograph
    // through (core/cuda/undistort/distortion_model.cuh).
    std::vector<uint8_t> photograph_scene(const Pose& w2c, SplatData& scene, Tensor& background) {
        const auto photo = make_photograph(w2c, {}, {});
        const auto views = make_camera_views(*photo, plan_camera_views(*photo, 0), 100);
        std::vector<std::vector<float>> renders;
        for (const auto& view : views)
            renders.push_back(fast_rasterize(*view, scene, background).image.cpu().contiguous().to_vector());
        constexpr float pi = std::numbers::pi_v<float>;
        std::vector<uint8_t> pixels(size_t{kPanoramaWidth} * kPanoramaHeight * 3);
        for (int j = 0; j < kPanoramaHeight; ++j) {
            for (int i = 0; i < kPanoramaWidth; ++i) {
                const float lon = (i + 0.5f - kPanoramaWidth / 2.0f) * (2 * pi / kPanoramaWidth);
                const float lat = (j + 0.5f - kPanoramaHeight / 2.0f) * (pi / kPanoramaHeight);
                const float ray[3] = {std::cos(lat) * std::sin(lon), std::sin(lat), std::cos(lat) * std::cos(lon)};
                size_t best = 0;
                float facing = -2.0f;
                for (size_t v = 0; v < views.size(); ++v) {
                    const float* r = views[v]->undistort_params().view_rotation;
                    const float along = r[2] * ray[0] + r[5] * ray[1] + r[8] * ray[2];
                    if (along > facing) {
                        facing = along;
                        best = v;
                    }
                }
                const auto& p = views[best]->undistort_params();
                const float* r = p.view_rotation;
                const float x = (r[0] * ray[0] + r[3] * ray[1] + r[6] * ray[2]) / facing * p.dst_fx + p.dst_cx;
                const float y = (r[1] * ray[0] + r[4] * ray[1] + r[7] * ray[2]) / facing * p.dst_fy + p.dst_cy;
                for (int c = 0; c < 3; ++c) {
                    const float value = sample(renders[best], p.dst_width, p.dst_height, c, x, y);
                    pixels[(static_cast<size_t>(j) * kPanoramaWidth + i) * 3 + c] =
                        static_cast<uint8_t>(std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f));
                }
            }
        }
        return pixels;
    }

    // Rotation (degrees) and centre distance between a fitted world-to-camera pose and the true one.
    std::pair<double, double> pose_error(const std::vector<float>& fitted, const Pose& truth) {
        double trace = 0.0;
        std::array<double, 3> a{}, b{};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                trace += double(fitted[4 * i + j]) * truth[4 * i + j];
                a[j] -= double(fitted[4 * i + j]) * fitted[4 * i + 3];
                b[j] -= double(truth[4 * i + j]) * truth[4 * i + 3];
            }
        }
        const double turn = std::acos(std::clamp((trace - 1.0) / 2.0, -1.0, 1.0)) * 180.0 / std::numbers::pi;
        return {turn, std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])};
    }

    void ensure_image_loader() {
        if (has_image_loader())
            return;
        set_image_loader([](const ImageLoadParams& p) {
            return lfs::io::CacheLoader::getInstance().load_cached_image(
                p.path, {.resize_factor = p.resize_factor,
                         .max_width = p.max_width,
                         .cuda_stream = p.stream,
                         .output_uint8 = p.output_uint8,
                         .skip_blob_cache = p.skip_blob_cache,
                         .mask_grayscale = p.mask_grayscale});
        });
    }
} // namespace

// The held-out photograph is photographed at the true pose and starts from a moved one. The refit draws it through its
// six panorama views, brings it back toward the true pose, leaves the scene's cameras alone until apply(), and keeps
// the photograph out of the image cache. A region the dataset's mask leaves out shows the scene from elsewhere and
// must not pull the pose.
TEST(CameraPoseGradientTest, SparsePanoramaViewsMatchDenseDuringShWarmup) {
    if (!cuda_available())
        GTEST_SKIP();
    const auto photo = make_photograph(identity_pose(), {}, {});
    const auto views = make_camera_views(*photo, plan_camera_views(*photo, 0), 100);
    ASSERT_EQ(views.size(), 6u);
    auto bg = Tensor::full({3}, .3f, Device::CUDA);
    for (const auto& view : views) {
        const auto gradient = [&](bool dense) {
            const PreprocessMode guard(dense);
            auto model = make_surrounding_scene(50); // 300 rows, including a partial second block.
            AdamOptimizer opt(model, {.lr = .001f, .sh_warmup = true});
            opt.allocate_gradients();
            PoseBackward pose;
            auto extra = pose.bind();
            auto f = fast_rasterize_forward(*view, model, bg, 0, 0, 0, 0, true).value();
            auto rgb = Tensor::ones_like(f.first.image);
            fast_rasterize_backward(f.second, rgb, model, opt, {}, {}, DensificationType::None, 1, extra);
            return pose.read(dense);
        };
        const auto sparse = gradient(false);
        const auto dense = gradient(true);
        EXPECT_TRUE(std::ranges::any_of(dense, [](float v) { return std::abs(v) > 1e-3f; }));
        for (int i = 0; i < 15; ++i)
            EXPECT_NEAR(sparse[i], dense[i], .001f * (1.f + std::abs(dense[i]))) << i;
    }
}

TEST(CameraPoseOffsetsTest, HeldOutPhotographIsFittedAndRestoredThroughItsViews) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    ensure_image_loader();
    lfs::test::licht::TemporaryDirectory temp;
    auto scene = make_surrounding_scene();
    auto background = Tensor::zeros({3}, Device::CUDA);
    const Pose truth = identity_pose();
    const auto true_pixels = photograph_scene(truth, scene, background);
    const auto elsewhere = photograph_scene(moved_pose({0.0f, 0.03f, 0.0f, 0.2f, 0.0f, 0.1f}), scene, background);
    constexpr std::array<float, 6> moved{0.005f, -0.004f, 0.003f, 0.025f, -0.02f, 0.015f};

    // A third of the panorama around the forward direction shows the scene from elsewhere; the mask leaves it out.
    const auto contradicted = [](const int i) { return std::abs(i + 0.5f - kPanoramaWidth / 2.0f) < kPanoramaWidth / 6.0f; };
    auto contradicting_pixels = true_pixels;
    std::vector<uint8_t> mask(size_t{kPanoramaWidth} * kPanoramaHeight, 255);
    for (int j = 0; j < kPanoramaHeight; ++j) {
        for (int i = 0; i < kPanoramaWidth; ++i) {
            if (!contradicted(i))
                continue;
            const size_t pixel = static_cast<size_t>(j) * kPanoramaWidth + i;
            mask[pixel] = 0;
            for (int c = 0; c < 3; ++c)
                contradicting_pixels[pixel * 3 + c] = elsewhere[pixel * 3 + c];
        }
    }
    const auto mask_path = temp.path / "masks" / "photo.png";
    std::filesystem::create_directories(mask_path.parent_path());
    ASSERT_TRUE(save_png(mask_path, mask.data(), kPanoramaWidth, kPanoramaHeight, 1, 8, 0));

    auto& cache = lfs::io::CacheLoader::getInstance(true);
    cache.reset_cache();
    cache.update_cache_params(true, kPanoramaViewCount, lfs::io::DEFAULT_MIN_FREE_GB,
                              lfs::io::DEFAULT_MIN_FREE_MEMORY_RATIO, false, 1);
    const auto fit = [&](const std::vector<uint8_t>& pixels, const lfs::core::param::MaskMode mode) {
        const auto path = temp.path / "photo.png";
        EXPECT_TRUE(save_png(path, pixels.data(), kPanoramaWidth, kPanoramaHeight, 3, 8, 0));
        const auto photo = make_photograph(moved_pose(moved), path, mask_path);
        const auto views = make_camera_views(*photo, plan_camera_views(*photo, 0), 10);
        auto groups = group_camera_views(views, std::array{photo});
        EXPECT_TRUE(groups);
        const auto initial = photo->world_view_transform().cpu().to_vector();
        std::vector<std::vector<float>> initial_views;
        for (const auto& view : views)
            initial_views.push_back(view->world_view_transform().cpu().to_vector());
        cache.reset_cache();
        cache.update_cache_params(true, static_cast<int>(views.size()), lfs::io::DEFAULT_MIN_FREE_GB,
                                  lfs::io::DEFAULT_MIN_FREE_MEMORY_RATIO, false, 1);

        RefittedCameraPoses refit(*groups, scene, background, {.mask_mode = mode});
        EXPECT_EQ(photo->world_view_transform().cpu().to_vector(), initial) << "the refit moved the scene's camera";
        for (size_t v = 0; v < views.size(); ++v)
            EXPECT_EQ(views[v]->world_view_transform().cpu().to_vector(), initial_views[v])
                << "the refit moved view " << v << " before apply()";

        // A cached photograph would come back unchanged after the file changes.
        const std::vector<uint8_t> black(pixels.size(), 0);
        EXPECT_TRUE(save_png(path, black.data(), kPanoramaWidth, kPanoramaHeight, 3, 8, 0));
        const auto reloaded = cache.load_cached_image(path, {.cuda_stream = getCurrentCUDAStream(),
                                                             .undistort = &views.front()->undistort_params()});
        EXPECT_EQ(reloaded.to(Device::CUDA).max().item<float>(), 0.0f) << "the held-out photograph entered the image cache";
        cache.reset_cache();

        refit.apply();
        const auto fitted = photo->world_view_transform().cpu().to_vector();
        expect_drawn_poses(views, fitted.data(), photo->cam_position().cpu().to_vector().data(), true);
        refit.restore();
        EXPECT_EQ(photo->world_view_transform().cpu().to_vector(), initial);
        expect_drawn_poses(views, initial.data(), photo->cam_position().cpu().to_vector().data(), true);
        return std::pair{pose_error(initial, truth), pose_error(fitted, truth)};
    };

    // The photograph is drawn on the panorama grid the views load it through.
    {
        const auto path = temp.path / "photo.png";
        ASSERT_TRUE(save_png(path, true_pixels.data(), kPanoramaWidth, kPanoramaHeight, 3, 8, 0));
        const auto photo = make_photograph(truth, path, {});
        for (const auto& view : make_camera_views(*photo, plan_camera_views(*photo, 0), 10)) {
            const auto loaded = cache.load_cached_image(path, {.cuda_stream = getCurrentCUDAStream(),
                                                               .undistort = &view->undistort_params(),
                                                               .skip_blob_cache = true})
                                    .to(Device::CUDA);
            const auto rendered = fast_rasterize(*view, scene, background).image;
            EXPECT_LT((loaded - rendered).abs().mean().item<float>(), 0.01f) << view->image_name();
        }
    }

    using lfs::core::param::MaskMode;
    const auto [start, clean] = fit(true_pixels, MaskMode::None);
    std::cout << std::format("start {:.4f} deg {:.5f} units; clean fit {:.4f} deg {:.5f} units\n", start.first,
                             start.second, clean.first, clean.second);
    EXPECT_LT(clean.first, 0.5 * start.first) << "the fit does not turn the photograph back";
    EXPECT_LT(clean.second, 0.5 * start.second) << "the fit does not move the photograph back";

    const auto masked = fit(contradicting_pixels, MaskMode::Ignore).second;
    const auto unmasked = fit(contradicting_pixels, MaskMode::None).second;
    std::cout << std::format("masked fit {:.4f} deg {:.5f} units; unmasked fit {:.4f} deg {:.5f} units\n", masked.first,
                             masked.second, unmasked.first, unmasked.second);
    EXPECT_LT(masked.first, 0.5 * start.first) << "the masked region pulls the rotation";
    EXPECT_LT(masked.second, 0.5 * start.second) << "the masked region pulls the position";
    EXPECT_GT(unmasked.second, 2.0 * masked.second) << "the contradicting region must pull an unmasked fit";
}

TEST(CameraPoseOffsetsTest, TableAndExportUseTheScenePhotograph) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    lfs::test::licht::TemporaryDirectory temp;
    const auto base = make_camera(start_pose());
    const auto photo = std::make_shared<Camera>(base.R(), base.T(), 1, 1, 48, 24, Tensor{}, Tensor{},
                                                CameraModelType::EQUIRECTANGULAR, "photo.png", temp.path / "photo.png",
                                                std::filesystem::path{}, 96, 48, 0, 1);
    lfs::core::Scene scene;
    scene.addCamera(photo->image_name(), NULL_NODE, photo);
    const auto views = make_camera_views(*photo, plan_camera_views(*photo, 0), 10);
    auto groups = group_camera_views(views, scene.getAllCameras());
    ASSERT_TRUE(groups);
    auto fit = CameraPoseRefinement::create(std::move(*groups), 10);
    ASSERT_TRUE(fit);
    FastGSFusedExtraGradients extra{};
    (*fit)->bind_gradients(extra, 2);
    const Pose gradient{1, -2, 1, 3, 3, 2, -1, 1, 1, 0, 1, -2};
    ASSERT_EQ(cudaMemcpy(extra.grad_w2c, gradient.data(), sizeof(gradient), cudaMemcpyHostToDevice), cudaSuccess);
    (*fit)->step(*views[2], 2, nullptr);
    (*fit)->step(*views[3], 3, nullptr);
    (*fit)->commit();
    EXPECT_NE((*fit)->summary(3).find("1 of 1 cameras updated"), std::string::npos);
    ASSERT_TRUE((*fit)->write_table(temp.path / "pose_refinement.tsv"));
    const auto nested_table = temp.path / "missing_dir" / "pose_refinement.tsv";
    ASSERT_TRUE((*fit)->write_table(nested_table));
    EXPECT_TRUE(std::filesystem::is_regular_file(nested_table));
    std::ifstream table(temp.path / "pose_refinement.tsv");
    std::string line;
    ASSERT_TRUE(std::getline(table, line));
    ASSERT_TRUE(std::getline(table, line));
    EXPECT_TRUE(line.starts_with("photo.png\t2\t"));
    EXPECT_FALSE(std::getline(table, line));

    std::ofstream(temp.path / "cameras.txt") << "1 EQUIRECTANGULAR 96 48 48 24\n";
    std::ofstream(temp.path / "images.txt") << "1 1 0 0 0 0 0 0 1 photo.png\n\n";
    std::ofstream(temp.path / "points3D.txt") << "1 0 0 1 0 0 0 0\n";
    const auto output = temp.path / "cameras_refined";
    const auto written_scene = write_scene_cameras_colmap(scene, temp.path, output);
    ASSERT_TRUE(written_scene) << lfs::format_for_developer(written_scene.error());
    const auto slam_staging = temp.path / "slam_handoff";
    std::filesystem::create_directory(slam_staging);
    const auto slam_output = temp.path / "slam_output" / "cameras_refined";
    EXPECT_FALSE(write_scene_cameras_colmap(scene, slam_staging, slam_output));
    EXPECT_FALSE(std::filesystem::exists(slam_output));
    const auto overlapping_output = slam_staging / "cameras_refined";
    EXPECT_FALSE(write_scene_cameras_colmap(scene, slam_staging, overlapping_output, true));
    EXPECT_FALSE(std::filesystem::exists(overlapping_output));
    ASSERT_TRUE(std::filesystem::create_directory(slam_output.parent_path()));
    const auto written_slam = write_scene_cameras_colmap(scene, slam_staging, slam_output, true);
    ASSERT_TRUE(written_slam) << lfs::format_for_developer(written_slam.error());
    EXPECT_TRUE(std::filesystem::is_regular_file(slam_output / "cameras.bin"));
    EXPECT_FALSE(std::filesystem::exists(slam_staging / "cameras.bin"));

    for (const auto& sparse : {output, slam_output}) {
        const auto exported = lfs::io::read_colmap_cameras_only(sparse);
        ASSERT_TRUE(exported) << exported.error().format();
        const auto& cameras = std::get<0>(*exported);
        ASSERT_EQ(cameras.size(), 1u);
        EXPECT_EQ(cameras.front()->image_name(), photo->image_name());
        const auto written = cameras.front()->world_view_transform().cpu().to_vector();
        const auto committed = photo->world_view_transform().cpu().to_vector();
        for (size_t i = 0; i < committed.size(); ++i)
            EXPECT_NEAR(written[i], committed[i], 2e-6f);
    }
}

TEST(CameraPoseOffsetsTest, RotatedDrawMatchesHandMappedGradient) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    auto owner = std::make_shared<Camera>(make_camera(start_pose()));
    auto ordinary = std::make_shared<Camera>(make_camera(start_pose()));
    UndistortParams p{};
    p.src_width = p.dst_width = kWidth;
    p.src_height = p.dst_height = kHeight;
    p.src_fx = p.src_fy = p.dst_fx = p.dst_fy = 70;
    p.src_cx = p.dst_cx = kWidth / 2;
    p.src_cy = p.dst_cy = kHeight / 2;
    p.model_type = CameraModelType::FISHEYE;
    p.view = true;
    std::mt19937 rng(49);
    std::uniform_real_distribution<float> uniform(-1, 1);
    const float axis_angle[3]{uniform(rng), uniform(rng), uniform(rng)};
    cp::exp_so3(axis_angle, p.view_rotation);
    auto view = owner->make_pinhole_view(p, 7, "draw");
    CameraPoseOffsets grouped({{owner, {view}}}), reference({{ordinary, {ordinary}}});
    Pose gradient{}, mapped{};
    std::array<float, 3> centre_gradient{};
    // At this scale the first Adam update depends on gradient magnitude as well as sign.
    for (float& v : gradient)
        v = 1e-8f * uniform(rng);
    for (float& v : centre_gradient)
        v = 1e-8f * uniform(rng);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 3; ++k)
                mapped[4 * i + j] += p.view_rotation[3 * i + k] * gradient[4 * k + j];
    upload_pose_gradient(grouped, gradient, centre_gradient);
    upload_pose_gradient(reference, mapped, centre_gradient);
    grouped.step(*view, 0.015f, 0.031f, nullptr);
    reference.step(*ordinary, 0.015f, 0.031f, nullptr);
    const auto actual = grouped.download().offsets, expected = reference.download().offsets;
    ASSERT_EQ(actual.size(), 6u);
    for (int i = 0; i < 6; ++i)
        EXPECT_NEAR(actual[i], expected[i], 1e-8);
}

TEST(CameraPoseOffsetsTest, OrdinaryCameraMatchesOriginalAdamAndCommit) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    const auto cam = std::make_shared<Camera>(make_camera(
        Pose{0, -1, 0, 0.25f, 1, 0, 0, -0.5f, 0, 0, 1, 2, 0, 0, 0, 1}));
    CameraPoseOffsets poses({{cam, {cam}}});
    const std::array<float, 16> grad{0.5f, 0.25f, -0.5f, 0.75f, -0.25f, 1, 0.25f, -1, 0.75f, 0, -0.25f, 0.5f};
    const std::array<float, 3> centre_grad{0.25f, -0.5f, 0.125f};
    upload_pose_gradient(poses, grad, centre_grad);
    poses.step(*cam, 0.015625f, 0.03125f, nullptr);
    // Float bit patterns captured from the original single-camera step and host commit.
    const auto bits = [](const std::vector<float>& values) {
        std::vector<uint32_t> out;
        for (float value : values)
            out.push_back(std::bit_cast<uint32_t>(value));
        return out;
    };
    const std::vector<uint32_t> offsets{
        0x3c7ffe0du, 0x3c7ffe0bu, 0xbc7ffe0bu, 0x3cfffe0bu, 0xbcfffe09u, 0x3cfffe0au};
    const std::vector<uint32_t> device_pose{
        0xbc7df60fu, 0xbf7ff001u, 0xbc80faf2u, 0x3e47a533u,
        0x3f7ff001u, 0xbc80faf2u, 0x3c7df611u, 0xbede8dcdu,
        0xbc80faf3u, 0xbc7df60fu, 0x3f7ff001u, 0x3ffd513bu,
        0u, 0u, 0u, 0x3f800000u};
    EXPECT_EQ(bits(poses.download().offsets), offsets);
    EXPECT_EQ(bits(cam->world_view_transform().cpu().to_vector()), device_pose);
    poses.commit();
    const std::vector<uint32_t> rotation{
        0xbc7df621u, 0xbf7ff001u, 0xbc80fafbu,
        0x3f7ff001u, 0xbc80fafbu, 0x3c7df623u,
        0xbc80fafcu, 0xbc7df621u, 0x3f7ff001u};
    const std::vector<uint32_t> translation{0x3e47a532u, 0xbede8dccu, 0x3ffd513cu};
    EXPECT_EQ(bits(cam->R().to_vector()), rotation);
    EXPECT_EQ(bits(cam->T().to_vector()), translation);
}

TEST(CameraPoseOffsetsTest, RigidDualLensPullbackMatchesFiniteDifferences) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";

    std::mt19937 rng(707);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);

    const Pose w2c0 = start_pose();
    const std::array<float, 6> off0{0.07f, -0.05f, 0.04f, 0.12f, -0.08f, 0.06f};
    const std::array<float, 3> rho0{0.004f, -0.003f, 0.005f};
    const std::array<float, 3> strans0{0.002f, -0.0015f, 0.001f};
    const float r_lens_aa[3] = {0.35f, -0.82f, 0.41f};
    const float f_draw_aa[3] = {-0.25f, 0.55f, -0.30f};
    float R_lens[9], F_draw[9];
    cp::exp_so3(r_lens_aa, R_lens);
    cp::exp_so3(f_draw_aa, F_draw);
    const std::array<float, 3> o_draw{0.043f, 0.006f, -0.080f};

    std::array<float, 16> g_w2c{};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c)
            g_w2c[r * 4 + c] = 1e-5f * uniform(rng);
    const std::array<float, 3> g_c{1e-5f * uniform(rng), 1e-5f * uniform(rng), 1e-5f * uniform(rng)};

    std::array<double, 16> w2c0_d{};
    for (int i = 0; i < 16; ++i)
        w2c0_d[i] = static_cast<double>(w2c0[i]);
    double F_draw_d[9], R_lens_d[9], o_draw_d[3];
    for (int i = 0; i < 9; ++i) {
        F_draw_d[i] = static_cast<double>(F_draw[i]);
        R_lens_d[i] = static_cast<double>(R_lens[i]);
    }
    for (int i = 0; i < 3; ++i)
        o_draw_d[i] = static_cast<double>(o_draw[i]);

    auto eval_loss = [&](const std::array<double, 6>& off, const std::array<double, 3>& rho,
                         const std::array<double, 3>& strans) -> double {
        double owner_pose[16], owner_center[3];
        cp::compose(w2c0_d.data(), off.data(), owner_pose, owner_center);
        double o_eff[3] = {o_draw_d[0] + strans[0], o_draw_d[1] + strans[1], o_draw_d[2] + strans[2]};
        double draw_pose[16], draw_center[3];
        cp::compose_rigid_draw(owner_pose, owner_center, F_draw_d, R_lens_d, o_eff,
                               rho.data(), /*use_shared_rho=*/true, draw_pose, draw_center);
        double L = 0.0;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c)
                L += static_cast<double>(g_w2c[r * 4 + c]) * draw_pose[r * 4 + c];
        for (int j = 0; j < 3; ++j)
            L += static_cast<double>(g_c[j]) * draw_center[j];
        return L;
    };

    // Recover exact analytical gradients from a single Adam step with eps=1 and tiny grad (~1e-5).
    Tensor d_w2c0 = Tensor::from_vector(std::vector<float>(w2c0.begin(), w2c0.end()), {1, 16}, Device::CUDA);
    Tensor d_off = Tensor::from_vector(std::vector<float>(off0.begin(), off0.end()), {1, 6}, Device::CUDA);
    Tensor d_m = Tensor::zeros({1, 6}, Device::CUDA);
    Tensor d_v = Tensor::zeros({1, 6}, Device::CUDA);
    Tensor d_steps = Tensor::zeros({1}, Device::CUDA);
    Tensor d_F = Tensor::from_vector(std::vector<float>(F_draw, F_draw + 9), {1, 9}, Device::CUDA);
    Tensor d_R = Tensor::from_vector(std::vector<float>(R_lens, R_lens + 9), {1, 9}, Device::CUDA);
    Tensor d_o = Tensor::from_vector(std::vector<float>(o_draw.begin(), o_draw.end()), {1, 3}, Device::CUDA);
    Tensor d_slot_cpu = Tensor::empty({1}, Device::CPU, DataType::UInt8);
    d_slot_cpu.ptr<uint8_t>()[0] = 1u;
    Tensor d_slot = d_slot_cpu.to(Device::CUDA);
    Tensor d_rho = Tensor::from_vector(std::vector<float>(rho0.begin(), rho0.end()), {3}, Device::CUDA);
    Tensor d_sm = Tensor::zeros({3}, Device::CUDA);
    Tensor d_sv = Tensor::zeros({3}, Device::CUDA);
    Tensor d_sstep = Tensor::zeros({1}, Device::CUDA);
    Tensor d_st = Tensor::from_vector(std::vector<float>(strans0.begin(), strans0.end()), {3}, Device::CUDA);
    Tensor d_stm = Tensor::zeros({3}, Device::CUDA);
    Tensor d_stv = Tensor::zeros({3}, Device::CUDA);
    Tensor d_ststep = Tensor::zeros({1}, Device::CUDA);
    Tensor d_gw2c = Tensor::from_vector(std::vector<float>(g_w2c.begin(), g_w2c.end()), {16}, Device::CUDA);
    Tensor d_gc = Tensor::from_vector(std::vector<float>(g_c.begin(), g_c.end()), {3}, Device::CUDA);
    Tensor d_out_w2c = Tensor::zeros({1, 16}, Device::CUDA);
    Tensor d_out_c = Tensor::zeros({1, 3}, Device::CUDA);

    lfs::training::kernels::CameraPoseAdamStep adam{};
    adam.row = 0;
    adam.draw = 0;
    adam.first_draw = 0;
    adam.draw_count = 1;
    adam.lr_rotation = 1.0f;
    adam.lr_translation = 1.0f;
    adam.lr_shared_rot = 1.0f;
    adam.max_shared_rot = 1.0f;
    adam.lr_shared_trans = 1.0f;
    adam.max_shared_trans = 1.0f;
    adam.eps = 1.0f;
    lfs::training::kernels::launch_camera_pose_adam_step(
        d_w2c0.ptr<float>(), d_off.ptr<float>(), d_m.ptr<float>(), d_v.ptr<float>(), d_steps.ptr<float>(),
        d_F.ptr<float>(), d_gw2c.ptr<float>(), d_gc.ptr<float>(), d_out_w2c.ptr<float>(), d_out_c.ptr<float>(),
        adam, nullptr, d_R.ptr<float>(), d_o.ptr<float>(), d_slot.ptr<uint8_t>(),
        d_rho.ptr<float>(), d_sm.ptr<float>(), d_sv.ptr<float>(), d_sstep.ptr<float>(),
        d_st.ptr<float>(), d_stm.ptr<float>(), d_stv.ptr<float>(), d_ststep.ptr<float>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto off1 = d_off.cpu().to_vector();
    const auto rho1 = d_rho.cpu().to_vector();
    const auto st1 = d_st.cpu().to_vector();
    std::array<double, 6> off0_d{};
    for (int k = 0; k < 6; ++k)
        off0_d[k] = static_cast<double>(off0[k]);
    std::array<double, 3> rho0_d{}, st0_d{};
    for (int k = 0; k < 3; ++k) {
        rho0_d[k] = static_cast<double>(rho0[k]);
        st0_d[k] = static_cast<double>(strans0[k]);
    }
    constexpr double h = 1e-6;
    for (int k = 0; k < 6; ++k) {
        auto op = off0_d, om = off0_d;
        op[k] += h;
        om[k] -= h;
        const double fd = (eval_loss(op, rho0_d, st0_d) - eval_loss(om, rho0_d, st0_d)) / (2.0 * h);
        const double delta = static_cast<double>(off1[k] - off0[k]);
        const double an = -delta / (1.0 - std::abs(delta));
        const double scale = std::max(1e-7, std::abs(fd));
        EXPECT_NEAR(an, fd, 5e-4 * scale) << "off[" << k << "]";
    }
    for (int k = 0; k < 3; ++k) {
        auto rp = rho0_d, rm = rho0_d;
        rp[k] += h;
        rm[k] -= h;
        const double fd = (eval_loss(off0_d, rp, st0_d) - eval_loss(off0_d, rm, st0_d)) / (2.0 * h);
        const double delta = static_cast<double>(rho1[k] - rho0[k]);
        const double an = -delta / (1.0 - std::abs(delta));
        const double scale = std::max(1e-7, std::abs(fd));
        EXPECT_NEAR(an, fd, 5e-4 * scale) << "rho[" << k << "]";
    }
    for (int k = 0; k < 3; ++k) {
        auto sp = st0_d, sm = st0_d;
        sp[k] += h;
        sm[k] -= h;
        const double fd = (eval_loss(off0_d, rho0_d, sp) - eval_loss(off0_d, rho0_d, sm)) / (2.0 * h);
        const double delta = static_cast<double>(st1[k] - strans0[k]);
        const double an = -delta / (1.0 - std::abs(delta));
        const double scale = std::max(1e-7, std::abs(fd));
        EXPECT_NEAR(an, fd, 5e-4 * scale) << "shared_trans[" << k << "]";
    }
}

TEST(CameraPoseOffsetsTest, RigidDualLensCouplingMovesRestoresAndWritesBothLenses) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    lfs::test::licht::TemporaryDirectory temp;

    const Pose w2c1 = start_pose();
    // Construct lens2 rigidly attached to lens1 with baseline o_2 = (0.043, 0.006, -0.080) and R_21 != I.
    const float r21_aa[3] = {0.02f, 3.10f, -0.01f};
    float R_21[9], I9[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    cp::exp_so3(r21_aa, R_21);
    const float o_2[3] = {0.043f, 0.006f, -0.080f};
    float c1[3];
    for (int j = 0; j < 3; ++j)
        c1[j] = -(w2c1[j] * w2c1[3] + w2c1[4 + j] * w2c1[7] + w2c1[8 + j] * w2c1[11]);
    Pose w2c2{};
    float c2[3];
    cp::compose_rigid_draw(w2c1.data(), c1, I9, R_21, o_2, static_cast<const float*>(nullptr), false, w2c2.data(), c2);
    const double init_baseline = std::hypot(c2[0] - c1[0], c2[1] - c1[1], c2[2] - c1[2]);

    const auto make_named_cam = [&](const Pose& p, const std::string& name, const int uid, CameraModelType type = CameraModelType::PINHOLE) {
        const auto base = make_camera(p);
        return std::make_shared<Camera>(base.R(), base.T(), 70, 70, kWidth / 2, kHeight / 2, Tensor{}, Tensor{},
                                        type, name, temp.path / name, std::filesystem::path{},
                                        kWidth, kHeight, uid, 1);
    };
    const auto cam1 = make_named_cam(w2c1, "rig_000000000010_lens1.jpg", 101);
    const auto cam2 = make_named_cam(w2c2, "rig_000000000010_lens2.jpg", 102);
    const auto orig1 = cam1->world_view_transform().cpu().to_vector();
    const auto orig2 = cam2->world_view_transform().cpu().to_vector();

    std::vector<CameraViewGroup> groups{{cam1, {cam1}}, {cam2, {cam2}}};
    auto fit = CameraPoseRefinement::create(std::move(groups), 150, /*couple_rigs=*/true);
    ASSERT_TRUE(fit);
    ASSERT_TRUE((*fit)->is_rig_coupled());

    FastGSFusedExtraGradients extra{};
    (*fit)->bind_gradients(extra, 15);
    ASSERT_NE(extra.grad_w2c, nullptr);
    const Pose grad1{1.0f, -0.5f, 0.3f, 0.8f, -0.4f, 0.7f, 0.2f, -0.6f, 0.5f, 0.2f, -0.9f, 0.4f};
    const Pose grad2{-0.8f, 0.6f, -0.4f, -0.5f, 0.3f, -0.9f, 0.5f, 0.7f, -0.2f, 0.4f, 0.6f, -0.3f};
    ASSERT_EQ(cudaMemcpy(extra.grad_w2c, grad1.data(), sizeof(grad1), cudaMemcpyHostToDevice), cudaSuccess);
    (*fit)->step(*cam1, 15, nullptr);
    const auto rho_after_lens1 = (*fit)->shared_rho();
    EXPECT_EQ(rho_after_lens1[0], 0.0f);
    EXPECT_EQ(rho_after_lens1[1], 0.0f);
    EXPECT_EQ(rho_after_lens1[2], 0.0f);

    ASSERT_EQ(cudaMemcpy(extra.grad_w2c, grad2.data(), sizeof(grad2), cudaMemcpyHostToDevice), cudaSuccess);
    (*fit)->step(*cam2, 16, nullptr);
    const auto rho_after_lens2 = (*fit)->shared_rho();
    const double rho_norm = std::hypot(rho_after_lens2[0], rho_after_lens2[1], rho_after_lens2[2]);
    EXPECT_GT(rho_norm, 0.0);

    (*fit)->commit();
    const auto after1 = cam1->world_view_transform().cpu().to_vector();
    const auto after2 = cam2->world_view_transform().cpu().to_vector();
    // Both lenses must have moved and must preserve the exact rigid baseline.
    double diff1 = 0.0, diff2 = 0.0;
    for (int i = 0; i < 12; ++i) {
        diff1 += std::abs(after1[i] - orig1[i]);
        diff2 += std::abs(after2[i] - orig2[i]);
    }
    EXPECT_GT(diff1, 1e-5);
    EXPECT_GT(diff2, 1e-5);
    float nc1[3], nc2[3];
    for (int j = 0; j < 3; ++j) {
        nc1[j] = -(after1[j] * after1[3] + after1[4 + j] * after1[7] + after1[8 + j] * after1[11]);
        nc2[j] = -(after2[j] * after2[3] + after2[4 + j] * after2[7] + after2[8 + j] * after2[11]);
    }
    const double after_baseline = std::hypot(nc2[0] - nc1[0], nc2[1] - nc1[1], nc2[2] - nc1[2]);
    // Bounded elastic secondary-lens translation slack stays tightly within 1mm after 1 step.
    EXPECT_NEAR(after_baseline, init_baseline, 1e-3);

    // Table must report BOTH lens photographs (2 data lines + 1 header).
    const auto tsv = temp.path / "coupled_poses.tsv";
    ASSERT_TRUE((*fit)->write_table(tsv));
    std::ifstream in(tsv);
    std::string header, row1, row2, extra_row;
    ASSERT_TRUE(std::getline(in, header));
    ASSERT_TRUE(std::getline(in, row1));
    ASSERT_TRUE(std::getline(in, row2));
    EXPECT_FALSE(std::getline(in, extra_row));
    EXPECT_TRUE(row1.starts_with("rig_000000000010_lens1.jpg\t2\t"));
    EXPECT_TRUE(row2.starts_with("rig_000000000010_lens2.jpg\t2\t"));

    // A locked pair must ignore even nonzero calibration inherited from elastic rows.
    auto a = make_named_cam(w2c1, "clip_10_lens1.jpg", 201, CameraModelType::FISHEYE);
    auto b = make_named_cam(w2c2, "clip_10_lens2.jpg", 202, CameraModelType::FISHEYE);
    CameraPoseOffsets fixed({{a, {a}}, {b, {b}}}, true, {.01f, 0, 0}, {.002f, 0, 0}, RigExtrinsicsMode::Locked);
    ASSERT_TRUE(fixed.is_rig_coupled());
    ASSERT_EQ(fixed.row_members().front().back().lens_slot, 2u);
    upload_pose_gradient(fixed, grad2, {.5f, .2f, -.1f});
    fixed.step(*b, .001f, .001f, nullptr, .01f, .01f, .01f);
    const auto state = fixed.download();
    EXPECT_EQ(state.shared_step, 0);
    EXPECT_EQ(state.shared_trans[0], .002f);
    EXPECT_EQ(state.sec_trans, std::vector<float>(3, 0));
    for (bool commit : {false, true}) {
        if (commit)
            fixed.commit(state);
        const auto pose = a->world_view_transform().cpu().to_vector();
        const auto second = b->world_view_transform().cpu().to_vector();
        Pose expected{};
        float center[3];
        cp::compose_rigid_draw(pose.data(), c1, I9, R_21, o_2, static_cast<const float*>(nullptr), false, expected.data(), center);
        for (int i = 0; i < 12; ++i)
            EXPECT_NEAR(second[i], expected[i], 2e-6);
    }
}

TEST(CameraPoseOffsetsTest, NativeDualFisheyeLocksByDefaultAndRefreshesExplicitSharedCalibration) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    lfs::test::licht::TemporaryDirectory temp;

    const float r21_aa[3] = {0.01f, 3.12f, -0.015f};
    float R_21[9];
    const float I9[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    cp::exp_so3(r21_aa, R_21);
    const float o_2[3] = {0.0f, 0.0f, -0.025f};

    const auto make_pair_poses = [&](const float dx) {
        Pose p1 = start_pose();
        p1[3] -= dx;
        float c1[3];
        for (int j = 0; j < 3; ++j)
            c1[j] = -(p1[j] * p1[3] + p1[4 + j] * p1[7] + p1[8 + j] * p1[11]);
        Pose p2{};
        float c2[3];
        cp::compose_rigid_draw(p1.data(), c1, I9, R_21, o_2, static_cast<const float*>(nullptr), false, p2.data(), c2);
        return std::pair{p1, p2};
    };

    const auto make_native_cam = [&](const Pose& p, const std::string& name, const int uid,
                                     const CameraModelType type) {
        const auto base = make_camera(p);
        const Tensor radial = Tensor::from_vector({-0.02f, 0.005f, 0.0f, 0.0f}, {4}, Device::CPU);
        const Tensor tangential =
            type == CameraModelType::THIN_PRISM_FISHEYE
                ? Tensor::from_vector({0.001f, -0.001f, 0.002f, -0.002f, 0.0f, 0.0f}, {6}, Device::CPU)
                : Tensor{};
        return std::make_shared<Camera>(base.R(), base.T(), 70, 70, kWidth / 2, kHeight / 2, radial, tangential,
                                        type, name, temp.path / name, std::filesystem::path{},
                                        kWidth, kHeight, uid, 1);
    };

    for (const auto model : {CameraModelType::FISHEYE, CameraModelType::THIN_PRISM_FISHEYE}) {
        const auto [p0_1, p0_2] = make_pair_poses(0.0f);
        const auto [p1_1, p1_2] = make_pair_poses(0.4f);
        const auto c0_1 = make_native_cam(p0_1, "rig_000000000001_lens1.jpg", 301, model);
        const auto c0_2 = make_native_cam(p0_2, "rig_000000000001_lens2.jpg", 302, model);
        const auto c1_1 = make_native_cam(p1_1, "rig_000000000002_lens1.jpg", 303, model);
        const auto c1_2 = make_native_cam(p1_2, "rig_000000000002_lens2.jpg", 304, model);

        // Auto refines the rig body while preserving the calibrated transform.
        std::vector<CameraViewGroup> ref_groups{{c0_1, {c0_1}}, {c0_2, {c0_2}}, {c1_1, {c1_1}}, {c1_2, {c1_2}}};
        auto fit = CameraPoseRefinement::create(std::move(ref_groups), 150, /*couple_rigs=*/true);
        ASSERT_TRUE(fit);
        ASSERT_TRUE((*fit)->is_rig_coupled());
        const std::string idle_summary = (*fit)->summary(15);
        EXPECT_EQ(idle_summary.find("shared rot"), std::string::npos);
        EXPECT_EQ(idle_summary.find("shared trans"), std::string::npos);
        EXPECT_EQ(idle_summary.find("sec slack"), std::string::npos);

        FastGSFusedExtraGradients extra{};
        (*fit)->bind_gradients(extra, 15);
        ASSERT_NE(extra.grad_w2c, nullptr);
        ASSERT_NE(extra.grad_cam_position, nullptr);
        const Pose grad2{-0.8f, 0.6f, -0.4f, -0.5f, 0.3f, -0.9f, 0.5f, 0.7f, -0.2f, 0.4f, 0.6f, -0.3f};
        const std::array<float, 3> gc2{0.4f, -0.3f, 0.9f};
        ASSERT_EQ(cudaMemcpy(extra.grad_w2c, grad2.data(), sizeof(grad2), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(extra.grad_cam_position, gc2.data(), sizeof(gc2), cudaMemcpyHostToDevice), cudaSuccess);
        (*fit)->step(*c0_2, 15, nullptr);

        const auto rho = (*fit)->shared_rho();
        const auto st = (*fit)->shared_trans();
        EXPECT_EQ(rho, (std::array<float, 3>{}));
        EXPECT_EQ(st, (std::array<float, 3>{}));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto owner = c0_1->world_view_transform().cpu().to_vector();
        const auto center = c0_1->cam_position().cpu().to_vector();
        const auto secondary = c0_2->world_view_transform().cpu().to_vector();
        EXPECT_NE(owner[3], p0_1[3]);
        Pose locked{};
        float locked_center[3];
        cp::compose_rigid_draw(owner.data(), center.data(), I9, R_21, o_2,
                               static_cast<const float*>(nullptr), false, locked.data(), locked_center);
        for (int i = 0; i < 12; ++i)
            EXPECT_NEAR(secondary[i], locked[i], 2e-5f);

        // With zero image gradient, only the shared calibration spring acts.
        const std::array<float, 3> initial_rho{.002f, 0.f, 0.f}, initial_trans{0.f, .008f, 0.f};
        CameraPoseOffsets spring({{c1_1, {c1_1}}, {c1_2, {c1_2}}}, true, initial_rho, initial_trans,
                                 RigExtrinsicsMode::RigidSharedOnly);
        spring.sync_camera_pose(*c1_2, nullptr);
        upload_pose_gradient(spring, {}, {});
        spring.step(*c1_2, 0.f, 0.f, nullptr, 1e-4f, 1e-4f);
        const auto relaxed = spring.download();
        EXPECT_GT(relaxed.shared_rho[0], 0.f);
        EXPECT_LT(relaxed.shared_rho[0], initial_rho[0]);
        EXPECT_GT(relaxed.shared_trans[1], 0.f);
        EXPECT_LT(relaxed.shared_trans[1], initial_trans[1]);

        // Explicit shared calibration is global, with no per-frame translation slack.
        const auto d0_1 = make_native_cam(p0_1, "rig_000000000011_lens1.jpg", 401, model);
        const auto d0_2 = make_native_cam(p0_2, "rig_000000000011_lens2.jpg", 402, model);
        const auto d1_1 = make_native_cam(p1_1, "rig_000000000012_lens1.jpg", 403, model);
        const auto d1_2 = make_native_cam(p1_2, "rig_000000000012_lens2.jpg", 404, model);
        CameraPoseOffsets offsets({{d0_1, {d0_1}}, {d0_2, {d0_2}}, {d1_1, {d1_1}}, {d1_2, {d1_2}}},
                                  true, {}, {}, RigExtrinsicsMode::RigidSharedOnly);
        ASSERT_TRUE(offsets.is_rig_coupled());
        ASSERT_EQ(offsets.row_members().size(), 2u);
        EXPECT_EQ(offsets.row_members()[0][1].lens_slot, 3u);
        EXPECT_EQ(offsets.row_members()[1][1].lens_slot, 3u);

        // Push strong gradients on shared_trans and nonzero lr_sec_trans across multiple steps.
        for (int step_i = 0; step_i < 25; ++step_i) {
            offsets.sync_camera_pose(*d0_2, nullptr);
            upload_pose_gradient(offsets, grad2, {0.2f, -0.1f, 2.0f});
            offsets.step(*d0_2, 1e-4f, 1e-4f, nullptr, 1e-3f, 5e-3f, 5e-3f);
            offsets.sync_camera_pose(*d1_2, nullptr);
            upload_pose_gradient(offsets, grad2, {-0.1f, 0.2f, 2.0f});
            offsets.step(*d1_2, 1e-4f, 1e-4f, nullptr, 1e-3f, 5e-3f, 5e-3f);
        }
        const auto state = offsets.download();
        EXPECT_GT(state.shared_step, 0.0f);
        const double st_norm = std::hypot(state.shared_trans[0], state.shared_trans[1], state.shared_trans[2]);
        EXPECT_GT(st_norm, 0.015);
        EXPECT_LE(st_norm, 0.05 + 1e-5);
        ASSERT_EQ(state.sec_trans.size(), 6u);
        for (const float v : state.sec_trans)
            EXPECT_FLOAT_EQ(v, 0.0f);

        // Row 1 just updated the calibration. Drawing either lens in row 0 must refresh both.
        offsets.sync_camera_pose(*d0_1, nullptr);
        const auto refreshed = offsets.download();
        EXPECT_EQ(refreshed.steps, state.steps);
        EXPECT_EQ(refreshed.offsets, state.offsets);
        EXPECT_EQ(refreshed.shared_step, state.shared_step);
        EXPECT_EQ(refreshed.shared_trans, state.shared_trans);
        EXPECT_EQ(refreshed.shared_rho, state.shared_rho);
        for (const auto& [owner_cam, sec_cam] : std::array{std::pair{d0_1, d0_2}, std::pair{d1_1, d1_2}}) {
            const auto owner_pose = owner_cam->world_view_transform().cpu().to_vector();
            const auto sec_pose = sec_cam->world_view_transform().cpu().to_vector();
            float owner_c[3];
            for (int j = 0; j < 3; ++j)
                owner_c[j] = -(owner_pose[j] * owner_pose[3] + owner_pose[4 + j] * owner_pose[7] +
                               owner_pose[8 + j] * owner_pose[11]);
            const float eff_o[3] = {
                o_2[0] + state.shared_trans[0],
                o_2[1] + state.shared_trans[1],
                o_2[2] + state.shared_trans[2],
            };
            Pose expected{};
            float exp_c[3];
            cp::compose_rigid_draw(owner_pose.data(), owner_c, I9, R_21, eff_o,
                                   state.shared_rho.data(), true, expected.data(), exp_c);
            for (int i = 0; i < 12; ++i)
                EXPECT_NEAR(sec_pose[i], expected[i], 2e-5f);
            const auto actual_center = sec_cam->cam_position().cpu().to_vector();
            for (int i = 0; i < 3; ++i)
                EXPECT_NEAR(actual_center[i], exp_c[i], 2e-5f);
        }
        // A translation-only update must also invalidate a different row, even with rho frozen.
        const auto before = d1_2->cam_position().cpu().to_vector();
        upload_pose_gradient(offsets, {}, {20.f, 0.f, 0.f});
        offsets.step(*d0_2, 0.f, 0.f, nullptr, 0.f, 1e-3f);
        offsets.sync_camera_pose(*d1_2, nullptr);
        const auto translated = offsets.download();
        EXPECT_EQ(translated.shared_rho, state.shared_rho);
        EXPECT_EQ(translated.shared_step, state.shared_step);
        const auto after = d1_2->cam_position().cpu().to_vector();
        const auto body = d1_1->world_view_transform().cpu().to_vector();
        EXPECT_NE(before, after);
        for (int j = 0; j < 3; ++j) {
            float change = 0.f;
            for (int i = 0; i < 3; ++i)
                change += body[4 * i + j] * (translated.shared_trans[i] - state.shared_trans[i]);
            EXPECT_NEAR(after[j] - before[j], change, 2e-6f);
        }
        offsets.commit();
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto committed = d1_2->cam_position().cpu().to_vector();
        for (int i = 0; i < 3; ++i)
            EXPECT_NEAR(committed[i], after[i], 2e-6f);
    }
}

TEST(CameraPoseOffsetsTest, EvaluationStrideKeepsNativeRigFramesCoupled) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    param::TrainingParameters params;
    params.optimization.enable_eval = params.optimization.pose_opt = true;
    params.dataset.test_every = 2;
    std::vector<std::shared_ptr<Camera>> cameras;
    for (int i = 0; i < 8; ++i) {
        auto pose = start_pose();
        pose[3] += (i % 2) * .04f;
        const auto base = make_camera(pose);
        const auto name = std::format("frame_{}_lens{}.jpg", i / 2, 1 + i % 2);
        cameras.push_back(std::make_shared<Camera>(base.R(), base.T(), 70, 70, 32, 24, Tensor{}, Tensor{},
                                                   CameraModelType::FISHEYE, name, name, std::filesystem::path{},
                                                   kWidth, kHeight, i, 1));
    }
    assignEvaluationSplit(params, cameras);
    std::vector<CameraViewGroup> train, val;
    for (size_t i = 0; i < cameras.size(); ++i) {
        const auto& cam = cameras[i];
        ASSERT_EQ(cam->split(), i % 4 < 2 ? CameraSplit::Eval : CameraSplit::Train);
        (cam->split() == CameraSplit::Eval ? val : train).push_back({cam, {cam}});
    }
    for (auto* groups : {&train, &val}) {
        CameraPoseOffsets offsets(std::move(*groups), true);
        EXPECT_EQ(offsets.coupled_rig_count(), 2u);
    }
}

TEST(CameraPoseOffsetsTest, SharedCheckpointRoundTripBakedUnbakedAndRejectsMismatch) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    constexpr float I9[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
    const float R_21[9]{-1, 0, 0, 0, 1, 0, 0, 0, -1};
    const float o_2[3]{0.002f, -0.001f, 0.015f};
    const auto make_pair_poses = [&](const float dx) {
        auto p1 = start_pose();
        p1[3] += dx;
        float c1[3];
        for (int j = 0; j < 3; ++j)
            c1[j] = -(p1[j] * p1[3] + p1[4 + j] * p1[7] + p1[8 + j] * p1[11]);
        Pose p2{};
        float c2[3];
        cp::compose_rigid_draw(p1.data(), c1, I9, R_21, o_2, static_cast<const float*>(nullptr), false, p2.data(), c2);
        return std::pair{p1, p2};
    };
    const auto make_cam = [](const Pose& pose, const std::string& name, const int uid) {
        const auto base = make_camera(pose);
        return std::make_shared<Camera>(base.R(), base.T(), 70, 70, 32, 24, Tensor{}, Tensor{},
                                        CameraModelType::FISHEYE, name, name, std::filesystem::path{},
                                        kWidth, kHeight, uid, 1);
    };

    const auto [p0_1, p0_2] = make_pair_poses(0.0f);
    const auto [p1_1, p1_2] = make_pair_poses(0.3f);
    const auto c0_1 = make_cam(p0_1, "rig_0001_lens1.jpg", 601);
    const auto c0_2 = make_cam(p0_2, "rig_0001_lens2.jpg", 602);
    const auto c1_1 = make_cam(p1_1, "rig_0002_lens1.jpg", 603);
    const auto c1_2 = make_cam(p1_2, "rig_0002_lens2.jpg", 604);

    CameraPoseOffsets offsets({{c0_1, {c0_1}}, {c0_2, {c0_2}}, {c1_1, {c1_1}}, {c1_2, {c1_2}}},
                              true, {}, {}, RigExtrinsicsMode::RigidSharedOnly);
    const Pose grad2{-0.6f, 0.5f, -0.3f, -0.4f, 0.3f, -0.7f, 0.4f, 0.6f, -0.2f, 0.3f, 0.5f, -0.2f};
    for (int i = 0; i < 15; ++i) {
        offsets.sync_camera_pose(*c0_2, nullptr);
        upload_pose_gradient(offsets, grad2, {0.3f, -0.2f, 1.5f});
        offsets.step(*c0_2, 1e-4f, 1e-4f, nullptr, 5e-4f, 1e-3f, 0.0f);
    }
    offsets.commit();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto saved_pose_c0_2 = c0_2->world_view_transform().cpu().to_vector();
    const auto saved_center_c0_2 = c0_2->cam_position().cpu().to_vector();
    const auto exported = offsets.export_shared_checkpoint_state(/*poses_committed=*/true);
    EXPECT_GT(exported.shared_step, 0.0f);

    // 1) Simulate .licht reload: build new CameraPoseOffsets from ALREADY-COMMITTED cameras.
    CameraPoseOffsets reloaded({{c0_1, {c0_1}}, {c0_2, {c0_2}}, {c1_1, {c1_1}}, {c1_2, {c1_2}}},
                               true, {}, {}, RigExtrinsicsMode::RigidSharedOnly);
    ASSERT_TRUE(reloaded.restore_shared_checkpoint_state(exported, /*scene_poses_from_checkpoint=*/true));
    const auto rho_after = reloaded.shared_rho();
    const auto trans_after = reloaded.shared_trans();
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(rho_after[i], exported.shared_rho[i], 1e-6f);
        EXPECT_NEAR(trans_after[i], exported.shared_trans[i], 1e-6f);
    }
    // Committing immediately must NOT double-apply shared_rho / shared_trans.
    reloaded.commit();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto pose_after_commit = c0_2->world_view_transform().cpu().to_vector();
    const auto center_after_commit = c0_2->cam_position().cpu().to_vector();
    for (int i = 0; i < 12; ++i)
        EXPECT_NEAR(pose_after_commit[i], saved_pose_c0_2[i], 2e-5f);
    for (int i = 0; i < 3; ++i)
        EXPECT_NEAR(center_after_commit[i], saved_center_c0_2[i], 2e-5f);

    // Second save/reload cycle must preserve ref geometry AND Adam moments/counters.
    const auto exported2 = reloaded.export_shared_checkpoint_state(/*poses_committed=*/true);
    EXPECT_EQ(exported2.pair_fingerprint, exported.pair_fingerprint);
    EXPECT_FLOAT_EQ(exported2.shared_step, exported.shared_step);
    EXPECT_FLOAT_EQ(exported2.shared_trans_step, exported.shared_trans_step);
    for (int i = 0; i < 9; ++i)
        EXPECT_NEAR(exported2.ref_R_21[i], exported.ref_R_21[i], 1e-4f);
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(exported2.ref_o_2[i], exported.ref_o_2[i], 1e-5f);
        EXPECT_FLOAT_EQ(exported2.shared_m[i], exported.shared_m[i]);
        EXPECT_FLOAT_EQ(exported2.shared_v[i], exported.shared_v[i]);
        EXPECT_FLOAT_EQ(exported2.shared_trans_m[i], exported.shared_trans_m[i]);
        EXPECT_FLOAT_EQ(exported2.shared_trans_v[i], exported.shared_trans_v[i]);
    }

    // Reusing the same instance with default restore resets shared state cleanly.
    auto default_reset = reloaded.prepare_default_shared_restore();
    reloaded.adopt_shared_checkpoint_state(std::move(default_reset));
    EXPECT_EQ(reloaded.shared_rho(), (std::array<float, 3>{0.0f, 0.0f, 0.0f}));
    EXPECT_EQ(reloaded.shared_trans(), (std::array<float, 3>{0.0f, 0.0f, 0.0f}));

    // 2) Simulate standalone .resume on UNCOMMITTED original cameras (even with tiny 0.1 deg / 2 mm delta
    // that falls within geometry tolerances, explicit scene_poses_from_checkpoint=false must NOT un-bake!).
    const auto u0_1 = make_cam(p0_1, "rig_0001_lens1.jpg", 611);
    const auto u0_2 = make_cam(p0_2, "rig_0001_lens2.jpg", 612);
    const auto u1_1 = make_cam(p1_1, "rig_0002_lens1.jpg", 613);
    const auto u1_2 = make_cam(p1_2, "rig_0002_lens2.jpg", 614);
    CameraPoseOffsets uncommitted({{u0_1, {u0_1}}, {u0_2, {u0_2}}, {u1_1, {u1_1}}, {u1_2, {u1_2}}},
                                  true, {}, {}, RigExtrinsicsMode::RigidSharedOnly);
    auto small_exported = exported;
    small_exported.shared_rho = {0.0017f, 0.0f, 0.0f};  // ~0.1 deg (< 0.25 deg)
    small_exported.shared_trans = {0.0f, 0.0f, 0.002f}; // 2 mm (< 5 mm)
    ASSERT_TRUE(uncommitted.restore_shared_checkpoint_state(small_exported, /*scene_poses_from_checkpoint=*/false));
    uncommitted.sync_camera_pose(*u0_2, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto orig_u0_2_c = std::array<float, 3>{
        -(p0_2[0] * p0_2[3] + p0_2[4] * p0_2[7] + p0_2[8] * p0_2[11]),
        -(p0_2[1] * p0_2[3] + p0_2[5] * p0_2[7] + p0_2[9] * p0_2[11]),
        -(p0_2[2] * p0_2[3] + p0_2[6] * p0_2[7] + p0_2[10] * p0_2[11])};
    const auto applied_u0_2_c = u0_2->cam_position().cpu().to_vector();
    const double moved_mm = std::hypot(applied_u0_2_c[0] - orig_u0_2_c[0],
                                       applied_u0_2_c[1] - orig_u0_2_c[1],
                                       applied_u0_2_c[2] - orig_u0_2_c[2]) *
                            1000.0;
    EXPECT_NEAR(moved_mm, 2.0, 0.05);

    // Reusing the same instance with default restore MUST invalidate and recompose published camera poses
    // back to zero shared displacement (not leave the stale 2 mm displacement on u0_2).
    auto uncommitted_reset = uncommitted.prepare_default_shared_restore();
    uncommitted.adopt_shared_checkpoint_state(std::move(uncommitted_reset));
    uncommitted.sync_camera_pose(*u0_2, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto reset_u0_2_c = u0_2->cam_position().cpu().to_vector();
    const double reset_err_mm = std::hypot(reset_u0_2_c[0] - orig_u0_2_c[0],
                                           reset_u0_2_c[1] - orig_u0_2_c[1],
                                           reset_u0_2_c[2] - orig_u0_2_c[2]) *
                                1000.0;
    EXPECT_NEAR(reset_err_mm, 0.0, 0.02);

    // Zero-correction standalone restore (with zeroed step counters so only shared_revision_ triggers
    // recomposition) after a non-zero shared state must also recompose on commit().
    ASSERT_TRUE(uncommitted.restore_shared_checkpoint_state(small_exported, /*scene_poses_from_checkpoint=*/false));
    uncommitted.sync_camera_pose(*u0_2, nullptr);
    auto zero_exported = small_exported;
    zero_exported.shared_rho = {0.0f, 0.0f, 0.0f};
    zero_exported.shared_trans = {0.0f, 0.0f, 0.0f};
    zero_exported.shared_step = 0.0f;
    zero_exported.shared_trans_step = 0.0f;
    ASSERT_TRUE(uncommitted.restore_shared_checkpoint_state(zero_exported, /*scene_poses_from_checkpoint=*/false));
    uncommitted.commit();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto zero_commit_c = u0_2->cam_position().cpu().to_vector();
    const double zero_commit_mm = std::hypot(zero_commit_c[0] - orig_u0_2_c[0],
                                             zero_commit_c[1] - orig_u0_2_c[1],
                                             zero_commit_c[2] - orig_u0_2_c[2]) *
                                  1000.0;
    EXPECT_NEAR(zero_commit_mm, 0.0, 0.02);

    // 3) Reject changed split (different pair count), same-count different fingerprint, AND mismatched geometry.
    CameraPoseOffsets changed_split({{u0_1, {u0_1}}, {u0_2, {u0_2}}},
                                    true, {}, {}, RigExtrinsicsMode::RigidSharedOnly);
    EXPECT_FALSE(changed_split.restore_shared_checkpoint_state(exported, /*scene_poses_from_checkpoint=*/true));
    const auto f0_1 = make_cam(p0_1, "rig_9001_lens1.jpg", 621);
    const auto f0_2 = make_cam(p0_2, "rig_9001_lens2.jpg", 622);
    const auto f1_1 = make_cam(p1_1, "rig_9002_lens1.jpg", 623);
    const auto f1_2 = make_cam(p1_2, "rig_9002_lens2.jpg", 624);
    CameraPoseOffsets same_count_diff_fp({{f0_1, {f0_1}}, {f0_2, {f0_2}}, {f1_1, {f1_1}}, {f1_2, {f1_2}}},
                                         true, {}, {}, RigExtrinsicsMode::RigidSharedOnly);
    EXPECT_FALSE(same_count_diff_fp.restore_shared_checkpoint_state(exported, /*scene_poses_from_checkpoint=*/true));
    auto bad = exported;
    bad.ref_o_2[2] += 0.15f;
    EXPECT_FALSE(uncommitted.restore_shared_checkpoint_state(bad, /*scene_poses_from_checkpoint=*/false));
}

TEST(CameraPoseOffsetsTest, MixedRigFreezesOnlyRigidSharedRowsAfter75Percent) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    constexpr float I9[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
    const float R_21[9]{-1, 0, 0, 0, 1, 0, 0, 0, -1};
    const float o_2[3]{0.0f, 0.0f, 0.015f};
    const auto p1 = start_pose();
    float c1[3];
    for (int j = 0; j < 3; ++j)
        c1[j] = -(p1[j] * p1[3] + p1[4 + j] * p1[7] + p1[8 + j] * p1[11]);
    Pose p2{};
    float c2[3];
    cp::compose_rigid_draw(p1.data(), c1, I9, R_21, o_2, static_cast<const float*>(nullptr), false, p2.data(), c2);
    const auto make_cam = [](const Pose& pose, const std::string& name, const int uid) {
        const auto base = make_camera(pose);
        return std::make_shared<Camera>(base.R(), base.T(), 70, 70, 32, 24, Tensor{}, Tensor{},
                                        CameraModelType::FISHEYE, name, name, std::filesystem::path{},
                                        kWidth, kHeight, uid, 1);
    };
    const auto r1 = make_cam(p1, "rig_0001_lens1.jpg", 701);
    const auto r2 = make_cam(p2, "rig_0001_lens2.jpg", 702);
    const auto solo = make_cam(p1, "solo_frame.jpg", 703);

    auto fit = CameraPoseRefinement::create(
        {{r1, {r1}}, {r2, {r2}}, {solo, {solo}}}, 1000, /*couple_rigs=*/true, RigExtrinsicsMode::RigidSharedOnly);
    ASSERT_TRUE(fit);

    const Pose grad{0.5f, -0.3f, 0.2f, 0.4f, -0.2f, 0.5f, 0.1f, -0.3f, 0.3f, 0.2f, -0.4f, 0.5f};
    const std::array<float, 3> gc{0.2f, -0.1f, 0.3f};
    FastGSFusedExtraGradients extra{};
    // After 75% (iter 800 / 1000), gradients stay bound for unpaired solo camera,
    // coupled rig stays frozen, and solo camera keeps moving.
    (*fit)->bind_gradients(extra, 800);
    ASSERT_NE(extra.grad_w2c, nullptr);
    ASSERT_EQ(cudaMemcpy(extra.grad_w2c, grad.data(), sizeof(grad), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(extra.grad_cam_position, gc.data(), sizeof(gc), cudaMemcpyHostToDevice), cudaSuccess);
    const auto r1_before = r1->world_view_transform().cpu().to_vector();
    const auto solo_before = solo->world_view_transform().cpu().to_vector();
    (*fit)->step(*r1, 800, nullptr);
    (*fit)->step(*solo, 800, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(r1->world_view_transform().cpu().to_vector(), r1_before);
    EXPECT_NE(solo->world_view_transform().cpu().to_vector(), solo_before);
}

TEST(CameraPoseOffsetsTest, AdamOverflowGuardSurvivesExtremeGradientSpike) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    constexpr float I9[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
    const float R_21[9]{-1, 0, 0, 0, 1, 0, 0, 0, -1};
    const float o_2[3]{0.0f, 0.0f, 0.015f};
    const auto p1 = start_pose();
    float c1[3];
    for (int j = 0; j < 3; ++j)
        c1[j] = -(p1[j] * p1[3] + p1[4 + j] * p1[7] + p1[8 + j] * p1[11]);
    Pose p2{};
    float c2[3];
    cp::compose_rigid_draw(p1.data(), c1, I9, R_21, o_2, static_cast<const float*>(nullptr), false, p2.data(), c2);
    const auto make_cam = [](const Pose& pose, const std::string& name, const int uid) {
        const auto base = make_camera(pose);
        return std::make_shared<Camera>(base.R(), base.T(), 70, 70, 32, 24, Tensor{}, Tensor{},
                                        CameraModelType::FISHEYE, name, name, std::filesystem::path{},
                                        kWidth, kHeight, uid, 1);
    };
    const auto r1 = make_cam(p1, "rig_0001_lens1.jpg", 801);
    const auto r2 = make_cam(p2, "rig_0001_lens2.jpg", 802);
    CameraPoseOffsets offsets({{r1, {r1}}, {r2, {r2}}}, true, {}, {}, RigExtrinsicsMode::RigidSharedOnly);

    // Extreme finite spike (|g| = 1e25 -> g*g would overflow FP32 to +Inf without guard).
    Pose spike{};
    spike.fill(1.0e25f);
    upload_pose_gradient(offsets, spike, {1.0e25f, -1.0e25f, 1.0e25f});
    offsets.step(*r2, 1e-4f, 1e-4f, nullptr, 5e-4f, 1e-3f, 0.0f);

    // Subsequent normal gradient must still produce finite non-zero updates (no +Inf Adam stall).
    const Pose normal{-0.5f, 0.4f, -0.2f, -0.3f, 0.2f, -0.6f, 0.3f, 0.5f, -0.1f, 0.2f, 0.4f, -0.2f};
    upload_pose_gradient(offsets, normal, {0.2f, -0.3f, 1.2f});
    offsets.step(*r2, 1e-4f, 1e-4f, nullptr, 5e-4f, 1e-3f, 0.0f);
    const auto state = offsets.download();
    EXPECT_GT(state.shared_step, 0.0f);
    for (int i = 0; i < 3; ++i) {
        EXPECT_TRUE(std::isfinite(state.shared_rho[i]));
        EXPECT_TRUE(std::isfinite(state.shared_trans[i]));
    }
    EXPECT_GT(std::hypot(state.shared_trans[0], state.shared_trans[1], state.shared_trans[2]), 0.0f);
}

TEST(CameraPoseOffsetsTest, OpposingDualLensSharedTransEnforcesPhysicalHalfSpace) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    constexpr float I9[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
    // Back-to-back opposing dual-fisheye rig: R_21(2,2) = -1, near-concentric o_2.z = -0.14 mm.
    const float R_21[9]{-1, 0, 0, 0, 1, 0, 0, 0, -1};
    const float o_2[3]{0.0f, 0.0f, -0.00014f};
    const auto p1 = start_pose();
    float c1[3];
    for (int j = 0; j < 3; ++j)
        c1[j] = -(p1[j] * p1[3] + p1[4 + j] * p1[7] + p1[8 + j] * p1[11]);
    Pose p2{};
    float c2[3];
    cp::compose_rigid_draw(p1.data(), c1, I9, R_21, o_2, static_cast<const float*>(nullptr), false, p2.data(), c2);
    const auto make_cam = [](const Pose& pose, const std::string& name, const int uid) {
        const auto base = make_camera(pose);
        return std::make_shared<Camera>(base.R(), base.T(), 70, 70, 32, 24, Tensor{}, Tensor{},
                                        CameraModelType::FISHEYE, name, name, std::filesystem::path{},
                                        kWidth, kHeight, uid, 1);
    };
    const auto r1 = make_cam(p1, "rig_0001_lens1.jpg", 901);
    const auto r2 = make_cam(p2, "rig_0001_lens2.jpg", 902);
    CameraPoseOffsets offsets({{r1, {r1}}, {r2, {r2}}}, true, {}, {}, RigExtrinsicsMode::RigidSharedOnly);

    // Push strongly toward +Z in owner frame (trying to invert the opposing rig inside-out).
    // Remember: dL/d(o_eff)[2] = -owner_gradient[2,3] = -(R_lens * grad_w2c)[2,3] = +grad_w2c[2,3].
    // Negative grad_w2c[2,3] yields negative grad_oe[2], so Adam attempts to increase shared_trans[2].
    Pose push_pos_z{};
    push_pos_z[11] = -5.0f;
    for (int i = 0; i < 20; ++i) {
        upload_pose_gradient(offsets, push_pos_z, {});
        offsets.step(*r2, 0.0f, 0.0f, nullptr, 0.0f, 5e-3f, 0.0f);
    }
    const auto clamped = offsets.download();
    EXPECT_LE(o_2[2] + clamped.shared_trans[2], 1e-6f);

    // Now reverse gradient toward physical -Z: because outward Adam momentum was cleared at the wall,
    // shared_trans[2] must immediately move negative toward physical back-to-back separation.
    Pose push_neg_z{};
    push_neg_z[11] = +5.0f;
    for (int i = 0; i < 5; ++i) {
        upload_pose_gradient(offsets, push_neg_z, {});
        offsets.step(*r2, 0.0f, 0.0f, nullptr, 0.0f, 5e-3f, 0.0f);
    }
    const auto recovered = offsets.download();
    EXPECT_LT(o_2[2] + recovered.shared_trans[2], -0.005f);
}

TEST(CameraPoseMathTest, ProjectBallZEnforcesBothNormAndHalfSpaceSimultaneously) {
    // Exact counterexample: R = 50 mm, U = -2 mm, candidate = (50, 0, 0) mm -> (49.959984, 0, -2) mm.
    float v[3] = {0.050f, 0.0f, 0.0f};
    EXPECT_TRUE(cp::project_ball_z(v, 0.050f, -0.002f));
    EXPECT_NEAR(v[0], std::sqrt(0.050 * 0.050 - 0.002 * 0.002), 1e-6f);
    EXPECT_FLOAT_EQ(v[1], 0.0f);
    EXPECT_LE(v[2], -0.002f);
    EXPECT_NEAR(v[2], -0.002f, 1e-7f);
    EXPECT_LE(std::hypot(v[0], v[1], v[2]), 0.050f + 1e-6f);

    // Already feasible point stays unchanged.
    float ok[3] = {0.010f, -0.005f, -0.010f};
    EXPECT_FALSE(cp::project_ball_z(ok, 0.050f, -0.002f));
    EXPECT_FLOAT_EQ(ok[0], 0.010f);
    EXPECT_FLOAT_EQ(ok[2], -0.010f);
}

TEST(CameraPoseOffsetsTest, GroupWideOpposingBoundInvertedRepairAndMultiLensSupport) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    constexpr float I9[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
    const float R_opp[9]{-1, 0, 0, 0, 1, 0, 0, 0, -1};
    const auto make_pair = [&](const float dx, const float R[9], const float o[3],
                               const std::string& stem, const int uid_base,
                               const CameraModelType model = CameraModelType::FISHEYE) {
        auto p1 = start_pose();
        p1[3] += dx;
        float c1[3];
        for (int j = 0; j < 3; ++j)
            c1[j] = -(p1[j] * p1[3] + p1[4 + j] * p1[7] + p1[8 + j] * p1[11]);
        Pose p2{};
        float c2[3];
        cp::compose_rigid_draw(p1.data(), c1, I9, R, o, static_cast<const float*>(nullptr), false, p2.data(), c2);
        const auto mk = [&](const Pose& p, const std::string& name, const int uid) {
            const auto base = make_camera(p);
            return std::make_shared<Camera>(base.R(), base.T(), 70, 70, 32, 24, Tensor{}, Tensor{},
                                            model, name, name, std::filesystem::path{}, kWidth, kHeight, uid, 1);
        };
        return std::pair{mk(p1, stem + "_lens1.jpg", uid_base), mk(p2, stem + "_lens2.jpg", uid_base + 1)};
    };

    // 1) Multi-pair differing offsets (-1 mm & -4 mm): stepping ONLY on the -4 mm pair must still
    //    respect the -1 mm pair's tighter group-wide bound (shared_trans.z <= +1 mm, never +4 mm!).
    const float o_a[3]{0.0f, 0.0f, -0.001f};
    const float o_b[3]{0.0f, 0.0f, -0.004f};
    const auto [a1, a2] = make_pair(0.0f, R_opp, o_a, "grp_0001", 910);
    const auto [b1, b2] = make_pair(0.2f, R_opp, o_b, "grp_0002", 912);
    CameraPoseOffsets multi({{a1, {a1}}, {a2, {a2}}, {b1, {b1}}, {b2, {b2}}},
                            true, {}, {}, RigExtrinsicsMode::RigidSharedOnly);
    Pose push_pos_z{};
    push_pos_z[11] = -5.0f;
    for (int i = 0; i < 20; ++i) {
        upload_pose_gradient(multi, push_pos_z, {});
        multi.step(*b2, 0.0f, 0.0f, nullptr, 0.0f, 5e-3f, 0.0f);
    }
    const auto multi_st = multi.shared_trans();
    EXPECT_LE(o_a[2] + multi_st[2], 1e-6f);
    EXPECT_LE(o_b[2] + multi_st[2], -0.003f + 1e-5f);

    // 2) Already-inverted +2 mm back-to-back rig: constructor repairs immediately to -2 mm,
    //    and baked checkpoint restore with bad +3 mm shared_trans unbakes first, then projects to -2 mm.
    const float o_inv[3]{0.0f, 0.0f, +0.002f};
    const auto [i1, i2] = make_pair(0.0f, R_opp, o_inv, "inv_0001", 920);
    CameraPoseOffsets repaired({{i1, {i1}}, {i2, {i2}}}, true, {}, {}, RigExtrinsicsMode::RigidSharedOnly);
    const auto rep_st = repaired.shared_trans();
    EXPECT_LE(o_inv[2] + rep_st[2], 1e-6f);
    EXPECT_NEAR(rep_st[2], -0.002f, 1e-6f);

    // 3) Canted 120-deg non-opposing rig (R[8] = -0.5 > -cos(15 deg)) must NOT be falsely clamped!
    const float r120[3]{0.0f, 2.0943951f, 0.0f}; // 120 deg about Y -> R[8] = -0.5
    float R_canted[9];
    cp::exp_so3(r120, R_canted);
    const float o_canted[3]{0.0f, 0.0f, -0.001f};
    const auto [c1, c2] = make_pair(0.0f, R_canted, o_canted, "cant_0001", 930);
    CameraPoseOffsets canted({{c1, {c1}}, {c2, {c2}}}, true, {}, {}, RigExtrinsicsMode::RigidSharedOnly);
    // Push +Z in owner frame: dL/d(o_eff)[2] = -owner_grad[2,3] = -(R_canted * g_w2c)[2,3],
    // so positive (R_canted * g_w2c)[2,3] gives negative grad_oe[2] -> Adam increases shared_trans[2].
    Pose push_canted{};
    push_canted[3] = R_canted[6] * 5.0f;
    push_canted[7] = R_canted[7] * 5.0f;
    push_canted[11] = R_canted[8] * 5.0f;
    for (int i = 0; i < 10; ++i) {
        upload_pose_gradient(canted, push_canted, {});
        canted.step(*c2, 0.0f, 0.0f, nullptr, 0.0f, 5e-3f, 0.0f);
    }
    EXPECT_GT(o_canted[2] + canted.shared_trans()[2], 0.005f);

    // 4) 3-lens rig (_lens1, _lens2, _lens3) couples all three lenses into ONE pose group.
    const float o_3[3]{0.05f, 0.0f, 0.0f};
    const auto [m1, m2] = make_pair(0.0f, I9, o_a, "lidar_0001", 940, CameraModelType::PINHOLE);
    auto p1_m = start_pose();
    float c1_m[3];
    for (int j = 0; j < 3; ++j)
        c1_m[j] = -(p1_m[j] * p1_m[3] + p1_m[4 + j] * p1_m[7] + p1_m[8 + j] * p1_m[11]);
    Pose p3_m{};
    float c3_m[3];
    cp::compose_rigid_draw(p1_m.data(), c1_m, I9, I9, o_3, static_cast<const float*>(nullptr), false, p3_m.data(), c3_m);
    const auto base3 = make_camera(p3_m);
    const auto m3 = std::make_shared<Camera>(base3.R(), base3.T(), 70, 70, 32, 24, Tensor{}, Tensor{},
                                             CameraModelType::PINHOLE, "lidar_0001_lens3.jpg", "lidar_0001_lens3.jpg",
                                             std::filesystem::path{}, kWidth, kHeight, 942, 1);
    CameraPoseOffsets three_lens({{m1, {m1}}, {m2, {m2}}, {m3, {m3}}}, true, {}, {}, RigExtrinsicsMode::Locked);
    ASSERT_TRUE(three_lens.is_rig_coupled());
    ASSERT_EQ(three_lens.groups().size(), 1u);
    ASSERT_EQ(three_lens.row_members()[0].size(), 3u);
    EXPECT_EQ(three_lens.row_members()[0][0].lens_slot, 0u);
    EXPECT_EQ(three_lens.row_members()[0][1].lens_slot, 2u);
    EXPECT_EQ(three_lens.row_members()[0][2].lens_slot, 2u);

    // 5) Missing _lens2 in a second 3-lens exposure must NOT alias _lens3 into _lens2's validation
    //    or learnable slot: _lens3 stays locked (slot 2) in BOTH exposures while _lens2 is slot 3.
    const auto [n1, n2] = make_pair(0.0f, I9, o_a, "ml_0001", 950, CameraModelType::PINHOLE);
    const auto [n1b, _unused_n2b] = make_pair(0.3f, I9, o_a, "ml_0002", 953, CameraModelType::PINHOLE);
    auto make_l3 = [&](const std::shared_ptr<Camera>& owner, const std::string& name, const int uid) {
        const auto pw = owner->world_view_transform().cpu().to_vector();
        float co[3];
        for (int j = 0; j < 3; ++j)
            co[j] = -(pw[j] * pw[3] + pw[4 + j] * pw[7] + pw[8 + j] * pw[11]);
        Pose p3{};
        float c3[3];
        cp::compose_rigid_draw(pw.data(), co, I9, I9, o_3, static_cast<const float*>(nullptr), false, p3.data(), c3);
        const auto b3 = make_camera(p3);
        return std::make_shared<Camera>(b3.R(), b3.T(), 70, 70, 32, 24, Tensor{}, Tensor{},
                                        CameraModelType::PINHOLE, name, name, std::filesystem::path{},
                                        kWidth, kHeight, uid, 1);
    };
    const auto n3 = make_l3(n1, "ml_0001_lens3.jpg", 952);
    const auto n3b = make_l3(n1b, "ml_0002_lens3.jpg", 955);
    CameraPoseOffsets missing_mid({{n1, {n1}}, {n2, {n2}}, {n3, {n3}}, {n1b, {n1b}}, {n3b, {n3b}}},
                                  true, {}, {}, RigExtrinsicsMode::RigidSharedOnly);
    ASSERT_TRUE(missing_mid.is_rig_coupled());
    ASSERT_EQ(missing_mid.groups().size(), 2u);
    ASSERT_EQ(missing_mid.row_members()[0].size(), 3u);
    ASSERT_EQ(missing_mid.row_members()[1].size(), 2u);
    EXPECT_EQ(missing_mid.row_members()[0][1].lens_slot, 3u); // lens2 learnable
    EXPECT_EQ(missing_mid.row_members()[0][2].lens_slot, 2u); // lens3 locked
    EXPECT_EQ(missing_mid.row_members()[1][1].lens_slot, 2u); // lens3 stays locked even when lens2 is absent!

    // 5b) Physical lens identity MUST propagate into held-out evaluation and single-row private refit:
    //     training had {1, 2, 3} (learnable = 2), held-out has only {1, 3} -> lens 3 stays LOCKED (slot 2)
    //     and never receives lens 2's learned shared_trans/shared_rho.
    CameraPoseOffsets heldout_13({{n1b, {n1b}}, {n3b, {n3b}}}, true, {0.0f, 0.004f, 0.0f}, {0.0f, 0.0f, -0.02f},
                                 RigExtrinsicsMode::RigidSharedOnly, missing_mid.rig_layout_constraint());
    ASSERT_TRUE(heldout_13.is_rig_coupled());
    ASSERT_EQ(heldout_13.row_members().size(), 1u);
    ASSERT_EQ(heldout_13.row_members()[0].size(), 2u);
    EXPECT_EQ(heldout_13.row_members()[0][1].lens_slot, 2u);

    // 5c) Group opposing-rig qualification MUST propagate to single-row refit without independent flipping:
    //     two opposing rows at +4 mm and +6 mm have upper median +6 mm > +5 mm -> opposing bound disabled;
    //     propagating group layout to the +4 mm row alone preserves has_opposing_z_bound() == false and
    //     leaves shared_trans.z == 0 untouched.
    const float o_p4[3]{0.0f, 0.0f, 0.004f};
    const float o_p6[3]{0.0f, 0.0f, 0.006f};
    const auto [op4_a, op4_b] = make_pair(0.0f, R_opp, o_p4, "opp46_0001", 956, CameraModelType::FISHEYE);
    const auto [op6_a, op6_b] = make_pair(1.0f, R_opp, o_p6, "opp46_0002", 958, CameraModelType::FISHEYE);
    CameraPoseOffsets opp_group({{op4_a, {op4_a}}, {op4_b, {op4_b}}, {op6_a, {op6_a}}, {op6_b, {op6_b}}},
                                true, {}, {0.0f, 0.0f, 0.0f}, RigExtrinsicsMode::RigidSharedOnly);
    ASSERT_TRUE(opp_group.is_rig_coupled());
    EXPECT_FALSE(opp_group.has_opposing_z_bound());
    CameraPoseOffsets opp_single({{op4_a, {op4_a}}, {op4_b, {op4_b}}}, true, {}, opp_group.shared_trans(),
                                 RigExtrinsicsMode::RigidSharedOnly, opp_group.rig_layout_constraint());
    EXPECT_FALSE(opp_single.has_opposing_z_bound());
    EXPECT_NEAR(opp_single.shared_trans()[2], 0.0f, 1e-6f);

    // 6) Non-opposing parallel stereo rig enforces shared_trans norm limit AND max baked baseline reload:
    //    nominal 0.50 m + full 0.05 m (float32 0.550000012 m) reloads and unbakes cleanly, while a fresh
    //    0.54 m rig is capped to <= 0.01 m headroom so it can never bake beyond reload tolerance.
    const float o_stereo50[3]{0.50f, 0.0f, 0.0f};
    const auto [s1, s2] = make_pair(0.0f, I9, o_stereo50, "stereo50_0001", 960, CameraModelType::PINHOLE);
    CameraPoseOffsets stereo50({{s1, {s1}}, {s2, {s2}}}, true, {}, {0.20f, 0.0f, 0.0f},
                               RigExtrinsicsMode::RigidSharedOnly);
    ASSERT_TRUE(stereo50.is_rig_coupled());
    const auto st50 = stereo50.shared_trans();
    EXPECT_NEAR(std::hypot(st50[0], st50[1], st50[2]), 0.05f, 1e-4f);
    stereo50.commit();
    const auto ckpt50 = stereo50.export_shared_checkpoint_state(/*poses_committed=*/true);
    CameraPoseOffsets stereo50_reload({{s1, {s1}}, {s2, {s2}}}, true, {}, {}, RigExtrinsicsMode::RigidSharedOnly);
    ASSERT_TRUE(stereo50_reload.is_rig_coupled());
    EXPECT_TRUE(stereo50_reload.restore_shared_checkpoint_state(ckpt50, /*scene_poses_from_checkpoint=*/true));
    EXPECT_NEAR(stereo50_reload.shared_trans()[0], 0.05f, 1e-4f);

    const float o_stereo54[3]{0.54f, 0.0f, 0.0f};
    const auto [s3, s4] = make_pair(0.0f, I9, o_stereo54, "stereo54_0001", 962, CameraModelType::PINHOLE);
    CameraPoseOffsets stereo54({{s3, {s3}}, {s4, {s4}}}, true, {}, {0.05f, 0.0f, 0.0f},
                               RigExtrinsicsMode::RigidSharedOnly);
    ASSERT_TRUE(stereo54.is_rig_coupled());
    const auto st54 = stereo54.shared_trans();
    EXPECT_NEAR(std::hypot(st54[0], st54[1], st54[2]), 0.0f, 1e-6f);

    // 7) Zero-headroom rigs in the baked-only band (0.551m / 0.556m) MUST clamp strictly to {0,0,0}
    //    (never becoming unbounded), and an opposing (0.549, 0, 0.004) rig must not enable an
    //    unachievable opposing bound.
    for (const float bx : {0.551f, 0.556f}) {
        const float o_hi[3]{bx, 0.0f, 0.0f};
        const auto [h1, h2] = make_pair(0.0f, I9, o_hi, "hi_rig_0001", 964, CameraModelType::PINHOLE);
        CameraPoseOffsets hi_rig({{h1, {h1}}, {h2, {h2}}}, true, {}, {0.05f, 0.0f, 0.0f},
                                 RigExtrinsicsMode::RigidSharedOnly);
        ASSERT_TRUE(hi_rig.is_rig_coupled());
        const auto st_hi = hi_rig.shared_trans();
        EXPECT_NEAR(std::hypot(st_hi[0], st_hi[1], st_hi[2]), 0.0f, 1e-6f);
    }
    const float o_opp_hi[3]{0.549f, 0.0f, 0.004f};
    const auto [oh1, oh2] = make_pair(0.0f, R_opp, o_opp_hi, "opphi_0001", 968, CameraModelType::FISHEYE);
    CameraPoseOffsets opp_hi({{oh1, {oh1}}, {oh2, {oh2}}}, true, {}, {0.0f, 0.0f, 0.0f},
                             RigExtrinsicsMode::RigidSharedOnly);
    EXPECT_FALSE(opp_hi.has_opposing_z_bound());
    EXPECT_NEAR(opp_hi.shared_trans()[2], 0.0f, 1e-6f);

    // 7b) Inherited force_opposing_z_bound = true must NEVER override zero baseline headroom.
    RigLayoutConstraint force_opp{};
    force_opp.force_opposing_z_bound = true;
    CameraPoseOffsets opp_hi_forced({{oh1, {oh1}}, {oh2, {oh2}}}, true, {}, {0.0f, 0.0f, 0.0f},
                                    RigExtrinsicsMode::RigidSharedOnly, force_opp);
    EXPECT_FALSE(opp_hi_forced.has_opposing_z_bound());

    // 8) Baked Elastic checkpoint restore (nominal 0.500 m + legal +15 mm shared + legal +6 mm sec = 0.521 m):
    //    unbaking leaves 0.506 m nominal+sec, which MUST preserve the full +15 mm shared correction
    //    (recomposed baseline 0.521 m, never erased to 0.506 m), while a frozen 0.556 m Elastic rig
    //    disables BOTH shared_trans and sec_trans so it can never exceed the 0.557 m reload ceiling.
    {
        const float o_e50[3]{0.500f, 0.0f, 0.0f};
        const auto [e1, e2] = make_pair(0.0f, I9, o_e50, "el50_0001", 970, CameraModelType::PINHOLE);
        CameraPoseOffsets el50({{e1, {e1}}, {e2, {e2}}}, true, {}, {0.015f, 0.0f, 0.0f},
                               RigExtrinsicsMode::Elastic);
        ASSERT_TRUE(el50.is_rig_coupled());
        auto st = el50.download();
        ASSERT_EQ(st.sec_trans.size(), 3u);
        st.sec_trans = {0.006f, 0.0f, 0.0f};
        el50.commit(st);
        const auto ckpt_el = el50.export_shared_checkpoint_state(/*poses_committed=*/true);

        CameraPoseOffsets el50_reload({{e1, {e1}}, {e2, {e2}}}, true, {}, {}, RigExtrinsicsMode::Elastic);
        ASSERT_TRUE(el50_reload.is_rig_coupled());
        ASSERT_TRUE(el50_reload.restore_shared_checkpoint_state(ckpt_el, /*scene_poses_from_checkpoint=*/true));
        EXPECT_NEAR(el50_reload.shared_trans()[0], 0.015f, 1e-4f);
        el50_reload.commit();
        const auto c1 = e1->cam_position().cpu().to_vector();
        const auto c2 = e2->cam_position().cpu().to_vector();
        const float baked_b = std::hypot(c2[0] - c1[0], c2[1] - c1[1], c2[2] - c1[2]);
        EXPECT_NEAR(baked_b, 0.521f, 5e-4f);
    }
    {
        const float o_e556[3]{0.556f, 0.0f, 0.0f};
        const auto [f1, f2] = make_pair(0.0f, I9, o_e556, "el556_0001", 972, CameraModelType::PINHOLE);
        CameraPoseOffsets el556({{f1, {f1}}, {f2, {f2}}}, true, {}, {}, RigExtrinsicsMode::Elastic);
        ASSERT_TRUE(el556.is_rig_coupled());
        // Inject a nonzero camera-position gradient on the secondary lens and take an Elastic step:
        // frozen 0.556 m rig MUST keep sec_trans == 0 and baseline == 0.556 m.
        const std::vector<float> g_pos = {-100.0f, 0.0f, 0.0f};
        ASSERT_EQ(cudaMemcpy(el556.grad_cam_position(), g_pos.data(), 3 * sizeof(float), cudaMemcpyHostToDevice),
                  cudaSuccess);
        el556.step(*f2, /*lr_rotation=*/0.0f, /*lr_translation=*/0.0f, /*stream=*/nullptr,
                   /*lr_shared_rot=*/0.0f, /*lr_shared_trans=*/1e-3f, /*lr_sec_trans=*/1e-3f);
        const auto st_f = el556.download();
        ASSERT_EQ(st_f.sec_trans.size(), 3u);
        EXPECT_NEAR(std::hypot(st_f.sec_trans[0], st_f.sec_trans[1], st_f.sec_trans[2]), 0.0f, 1e-6f);
        EXPECT_NEAR(std::hypot(st_f.shared_trans[0], st_f.shared_trans[1], st_f.shared_trans[2]), 0.0f, 1e-6f);
        // P2 #1: Host commit(HostState) must also enforce max_sec_trans_ == 0 on frozen 0.556 m rig.
        auto supplied = st_f;
        supplied.steps[0] = 1.0f;
        supplied.sec_trans = {0.002f, 0.0f, 0.0f};
        el556.commit(supplied);
        const auto c1 = f1->cam_position().cpu().to_vector();
        const auto c2 = f2->cam_position().cpu().to_vector();
        EXPECT_NEAR(std::hypot(c2[0] - c1[0], c2[1] - c1[1], c2[2] - c1[2]), 0.556f, 2e-4f);
    }

    // 9) World-offset FP32 RigidSharedOnly restore (owner X=4096 m, nominal 0.500 m, +15 mm shared):
    //    FP32 rounding produces 0.500137 m unbaked nominal, yet saved ref_o_2=0.500 m MUST preserve
    //    the full +15 mm shared correction without freezing or erasing it.
    {
        const float o_r50[3]{0.500f, 0.0f, 0.0f};
        const auto [r1, r2] = make_pair(4096.0f, I9, o_r50, "far4096_0001", 974, CameraModelType::PINHOLE);
        CameraPoseOffsets far_rig({{r1, {r1}}, {r2, {r2}}}, true, {}, {0.015f, 0.0f, 0.0f},
                                  RigExtrinsicsMode::RigidSharedOnly);
        ASSERT_TRUE(far_rig.is_rig_coupled());
        far_rig.commit();
        const auto ckpt_far = far_rig.export_shared_checkpoint_state(/*poses_committed=*/true);
        CameraPoseOffsets far_reload({{r1, {r1}}, {r2, {r2}}}, true, {}, {}, RigExtrinsicsMode::RigidSharedOnly);
        ASSERT_TRUE(far_reload.is_rig_coupled());
        ASSERT_TRUE(far_reload.restore_shared_checkpoint_state(ckpt_far, /*scene_poses_from_checkpoint=*/true));
        EXPECT_NEAR(far_reload.shared_trans()[0], 0.015f, 2e-4f);
    }

    // 10) Multi-row Elastic checkpoint with opposite-sign legal secondary offsets (-6 mm vs +6 mm = 12 mm spread)
    //     MUST preserve rig coupling across BOTH exposures and restore cleanly.
    {
        const float o_m50[3]{0.500f, 0.0f, 0.0f};
        const auto [a1, a2] = make_pair(0.0f, I9, o_m50, "mel_0001", 976, CameraModelType::PINHOLE);
        const auto [b1, b2] = make_pair(2.0f, I9, o_m50, "mel_0002", 978, CameraModelType::PINHOLE);
        CameraPoseOffsets mel({{a1, {a1}}, {a2, {a2}}, {b1, {b1}}, {b2, {b2}}}, true, {}, {0.015f, 0.0f, 0.0f},
                              RigExtrinsicsMode::Elastic);
        ASSERT_EQ(mel.coupled_rig_count(), 2u);
        auto st = mel.download();
        ASSERT_EQ(st.sec_trans.size(), 6u);
        st.sec_trans = {-0.006f, 0.0f, 0.0f, +0.006f, 0.0f, 0.0f};
        mel.commit(st);
        const auto ckpt_mel = mel.export_shared_checkpoint_state(/*poses_committed=*/true);
        CameraPoseOffsets mel_reload({{a1, {a1}}, {a2, {a2}}, {b1, {b1}}, {b2, {b2}}}, true, {}, {},
                                     RigExtrinsicsMode::Elastic);
        EXPECT_EQ(mel_reload.coupled_rig_count(), 2u);
        EXPECT_TRUE(mel_reload.restore_shared_checkpoint_state(ckpt_mel, /*scene_poses_from_checkpoint=*/true));
        EXPECT_NEAR(mel_reload.shared_trans()[0], 0.015f, 2e-4f);
    }

    // 11) Elastic reload physical constraint preservation:
    //     11a) 180-deg opposing Elastic rig (nominal (0.10,0,0), shared_z=-6mm, sec_z=+6mm -> baked z=0)
    //          MUST retain has_opposing_z_bound()==true after restore and clamp subsequent +1 mm sec_z to 0.
    //     11b) Fresh 0.505 m frozen Elastic rig MUST stay frozen (0, 0) after export + baked restore.
    {
        const float o_op[3]{0.10f, 0.0f, 0.0f};
        const auto [p1, p2] = make_pair(0.0f, R_opp, o_op, "elopp_0001", 980, CameraModelType::FISHEYE);
        CameraPoseOffsets elopp({{p1, {p1}}, {p2, {p2}}}, true, {}, {0.0f, 0.0f, -0.006f},
                                RigExtrinsicsMode::Elastic);
        ASSERT_TRUE(elopp.has_opposing_z_bound());
        auto st = elopp.download();
        st.sec_trans = {0.0f, 0.0f, +0.006f};
        elopp.commit(st);
        const auto ckpt_op = elopp.export_shared_checkpoint_state(/*poses_committed=*/true);
        CameraPoseOffsets elopp_reload({{p1, {p1}}, {p2, {p2}}}, true, {}, {}, RigExtrinsicsMode::Elastic);
        ASSERT_TRUE(elopp_reload.restore_shared_checkpoint_state(ckpt_op, /*scene_poses_from_checkpoint=*/true));
        EXPECT_TRUE(elopp_reload.has_opposing_z_bound());
        auto st_try = elopp_reload.download();
        st_try.steps[0] = 1.0f;
        st_try.sec_trans = {0.0f, 0.0f, +0.001f};
        elopp_reload.commit(st_try);
        const auto c1 = p1->cam_position().cpu().to_vector();
        const auto c2 = p2->cam_position().cpu().to_vector();
        // Owner looks along +Z (start_pose), check owner-frame Z of c2 - c1 <= 0.
        const auto w1 = p1->world_view_transform().cpu().to_vector();
        const float rel_z = w1[8] * (c2[0] - c1[0]) + w1[9] * (c2[1] - c1[1]) + w1[10] * (c2[2] - c1[2]);
        EXPECT_LE(rel_z, 1e-4f);
    }
    {
        const float o_505[3]{0.505f, 0.0f, 0.0f};
        const auto [q1, q2] = make_pair(0.0f, I9, o_505, "el505_0001", 982, CameraModelType::PINHOLE);
        CameraPoseOffsets el505({{q1, {q1}}, {q2, {q2}}}, true, {}, {}, RigExtrinsicsMode::Elastic);
        el505.commit();
        const auto ckpt_505 = el505.export_shared_checkpoint_state(/*poses_committed=*/true);
        CameraPoseOffsets el505_reload({{q1, {q1}}, {q2, {q2}}}, true, {}, {}, RigExtrinsicsMode::Elastic);
        ASSERT_TRUE(el505_reload.restore_shared_checkpoint_state(ckpt_505, /*scene_poses_from_checkpoint=*/true));
        const std::vector<float> g_pos = {-100.0f, 0.0f, 0.0f};
        ASSERT_EQ(cudaMemcpy(el505_reload.grad_cam_position(), g_pos.data(), 3 * sizeof(float), cudaMemcpyHostToDevice),
                  cudaSuccess);
        el505_reload.step(*q2, 0.0f, 0.0f, nullptr, 0.0f, 1e-3f, 1e-3f);
        const auto st_505 = el505_reload.download();
        EXPECT_NEAR(std::hypot(st_505.shared_trans[0], st_505.shared_trans[1], st_505.shared_trans[2]), 0.0f, 1e-6f);
        EXPECT_NEAR(std::hypot(st_505.sec_trans[0], st_505.sec_trans[1], st_505.sec_trans[2]), 0.0f, 1e-6f);
    }

    // 12) Legacy RigidSharedOnly -> Locked migration must preserve per-member geometry without failing
    //     on multi-member rows.
    {
        const float o_mig[3]{0.08f, 0.0f, -0.02f};
        const auto [m1, m2] = make_pair(0.0f, R_opp, o_mig, "mig_0001", 984, CameraModelType::FISHEYE);
        CameraPoseOffsets src({{m1, {m1}}, {m2, {m2}}}, true, {}, {0.004f, -0.002f, 0.0f},
                              RigExtrinsicsMode::RigidSharedOnly);
        ASSERT_TRUE(src.is_rig_coupled());
        src.commit();
        const auto ckpt_mig = src.export_shared_checkpoint_state(/*poses_committed=*/true);

        CameraPoseOffsets dst({{m1, {m1}}, {m2, {m2}}}, true, {}, {}, RigExtrinsicsMode::Locked);
        ASSERT_TRUE(dst.is_rig_coupled());
        EXPECT_TRUE(dst.restore_shared_checkpoint_state(ckpt_mig, /*scene_poses_from_checkpoint=*/true));
        dst.commit();
        const auto c1 = m1->cam_position().cpu().to_vector();
        const auto c2 = m2->cam_position().cpu().to_vector();
        const float baseline = std::hypot(c2[0] - c1[0], c2[1] - c1[1], c2[2] - c1[2]);
        EXPECT_GT(baseline, 0.05f);
        EXPECT_LT(baseline, 0.12f);
    }

    // 13) project_local_trajectory_drift strips coherent low-frequency trajectory drift while
    //     preserving alternating high-frequency per-frame jitter corrections.
    {
        const float o_tr[3]{0.06f, 0.0f, 0.0f};
        std::vector<CameraViewGroup> traj_groups;
        std::vector<std::shared_ptr<Camera>> keep_alive;
        constexpr int kFrames = 25;
        for (int i = 0; i < kFrames; ++i) {
            const auto stem = std::format("traj_{:04d}", i);
            auto [a, b] = make_pair(static_cast<float>(i) * 0.5f, R_opp, o_tr, stem, 1000 + 2 * i,
                                    CameraModelType::FISHEYE);
            keep_alive.push_back(a);
            keep_alive.push_back(b);
            traj_groups.push_back({a, {a}});
            traj_groups.push_back({b, {b}});
        }
        CameraPoseOffsets traj(traj_groups, true, {}, {}, RigExtrinsicsMode::Locked);
        ASSERT_EQ(traj.coupled_rig_count(), static_cast<size_t>(kFrames));

        auto st = traj.download();
        ASSERT_EQ(st.offsets.size(), static_cast<size_t>(kFrames) * 6u);
        for (int i = 0; i < kFrames; ++i) {
            st.steps[static_cast<size_t>(i)] = 10.0f;
            const float coherent_drift = 0.020f;
            const float hf_jitter = (i % 2 == 0) ? +0.003f : -0.003f;
            st.offsets[static_cast<size_t>(i) * 6u + 3u] = coherent_drift + hf_jitter;
            st.offsets[static_cast<size_t>(i) * 6u + 0u] = 0.010f + ((i % 2 == 0) ? +0.0015f : -0.0015f);
        }
        traj.upload_offsets_for_testing(st.offsets, st.steps);
        traj.project_local_trajectory_drift(1.0f, 0.05f, 0.05f, nullptr);
        const auto after = traj.download();

        // Also verify sync_camera_pose recomposes locked rows after projection.
        traj.sync_camera_pose(*keep_alive[0], nullptr);
        const auto c_synced = keep_alive[0]->cam_position().cpu().to_vector();
        EXPECT_TRUE(std::isfinite(c_synced[0]));

        double mean_tx = 0.0;
        double hf_sum = 0.0;
        int hf_count = 0;
        for (int i = 4; i < kFrames - 4; ++i) {
            const float tx = after.offsets[static_cast<size_t>(i) * 6u + 3u];
            mean_tx += tx;
            const float sign = (i % 2 == 0) ? 1.0f : -1.0f;
            hf_sum += sign * tx;
            ++hf_count;
        }
        mean_tx /= hf_count;
        const double hf_amp = hf_sum / hf_count;
        EXPECT_LT(std::abs(mean_tx), 0.002);
        EXPECT_GT(hf_amp, 0.0024); // >80% of 0.003 m alternating jitter preserved
    }
}
