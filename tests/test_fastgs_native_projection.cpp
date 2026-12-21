/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "backward.h"
#include "core/camera.hpp"
#include "core/camera_distortion_layout.hpp"
#include "core/distortion_model.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "lfs/training/sh_value_codec.hpp"
#include "lfs/training/sh_value_storage.hpp"
#include "native_projection.cuh"
#include "training/kernels/mrnf_kernels.hpp"
#include "training/kernels/multiview.hpp"
#include "training/metrics/mesh_mask_kernels.cuh"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/rasterization/fast_rasterizer.hpp"
#include "training/rasterization/gsplat_rasterizer.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
    using namespace lfs::core;
    using namespace lfs::training;
    using fast_lfs::rasterization::NativeLens;
    using fast_lfs::rasterization::ProjectionKind;
    using lfs::core::CameraModelType;
    namespace native = fast_lfs::rasterization::native;

    constexpr double kPi = std::numbers::pi;

    // Synthetic wide-angle calibrations of realistic magnitude: k1..k4, then p1 p2 sx1 sy1.
    constexpr std::array<float, 4> kRadial = {0.0412f, 0.0187f, -0.0121f, 0.0016f};
    constexpr std::array<float, 4> kPrism = {-0.0006f, 0.0011f, 0.0024f, -0.0019f};
    constexpr double kFx = 1010.5, kFy = 1007.25, kCx = 1495.0, kCy = 1531.5;

    NativeLens make_lens(const bool prism, const float theta_limit = 2.6f) {
        NativeLens lens;
        lens.kind = ProjectionKind::Fisheye;
        std::array<float, 12> packed{};
        lens.num_distortion = packCameraDistortion(
            prism ? CameraModelType::THIN_PRISM_FISHEYE : CameraModelType::FISHEYE,
            std::span<const float>(kRadial), prism ? std::span<const float>(kPrism) : std::span<const float>(),
            std::span<float, 12>(packed));
        std::copy(packed.begin(), packed.end(), lens.distortion);
        lens.theta_limit = theta_limit;
        lens.has_prism_or_tangential = prism;
        return lens;
    }

    native::Projection<double> project(const NativeLens& lens, const std::array<double, 3>& p) {
        return native::project<double>(lens, kFx, kFy, kCx, kCy, p[0], p[1], p[2]);
    }

    std::array<double, 3> ray_at(const double theta, const double azimuth) {
        return {std::sin(theta) * std::cos(azimuth), std::sin(theta) * std::sin(azimuth), std::cos(theta)};
    }

    struct Point {
        const char* name;
        std::array<double, 3> p;
    };

    // Off axis, past 90 degrees, near the axis (series), on it, a hair off it, and either side of the series edge.
    const std::array<Point, 7> kPoints = {{
        {"off-axis", {0.7, -0.4, 1.3}},
        {"beyond 90 degrees", {1.1, 0.6, -0.5}},
        {"near axis", {0.05, -0.03, 2.0}},
        {"on axis", {0.0, 0.0, 1.7}},
        {"axis plus 1e-9", {1e-9, -2e-9, 1.7}},
        {"inside series edge", {0.24, 0.05, 1.0}},
        {"outside series edge", {0.26, 0.05, 1.0}},
    }};

    double step_for(const double v) { return 1e-6 * std::max(1.0, std::abs(v)); }

    // Anisotropic camera-space covariance with xz and yz terms.
    constexpr double kSigma[3][3] = {{0.02, 0.004, 0.006}, {0.004, 0.015, -0.005}, {0.006, -0.005, 0.03}};
    constexpr double kGradMean[2] = {0.37, -0.81};
    constexpr double kGradCov[3] = {0.13, -0.27, 0.41};
    constexpr double kGradDepth = 0.29;
    constexpr double kGradJ[6] = {0.13, -0.27, 0.41, 0.2, -0.1, 0.05};

    std::array<double, 3> covariance(const native::Projection<double>& p) {
        std::array<double, 3> c{};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                c[0] += p.j[i] * kSigma[i][j] * p.j[j];
                c[1] += p.j[i] * kSigma[i][j] * p.j[3 + j];
                c[2] += p.j[3 + i] * kSigma[i][j] * p.j[3 + j];
            }
        }
        return c;
    }

    double loss(const NativeLens& lens, const std::array<double, 3>& point) {
        const auto p = project(lens, point);
        const auto c = covariance(p);
        return kGradMean[0] * p.mean_x + kGradMean[1] * p.mean_y + kGradCov[0] * c[0] + kGradCov[1] * c[1] +
               kGradCov[2] * c[2] + kGradDepth * p.depth;
    }

    TEST(FastGSNativeProjection, JacobianMatchesCentralDifferences) {
        for (const bool prism : {false, true}) {
            const auto lens = make_lens(prism);
            for (const auto& [name, point] : kPoints) {
                SCOPED_TRACE(::testing::Message() << name << " prism=" << prism);
                const auto p = project(lens, point);
                ASSERT_TRUE(p.valid);
                double scale = 0.0, error = 0.0;
                for (int k = 0; k < 3; ++k) {
                    auto plus = point, minus = point;
                    const double h = step_for(point[k]);
                    plus[k] += h;
                    minus[k] -= h;
                    const auto a = project(lens, plus), b = project(lens, minus);
                    error = std::max({error, std::abs((a.mean_x - b.mean_x) / (2 * h) - p.j[k]),
                                      std::abs((a.mean_y - b.mean_y) / (2 * h) - p.j[3 + k])});
                    scale = std::max({scale, std::abs(p.j[k]), std::abs(p.j[3 + k])});
                }
                EXPECT_LT(error, 1e-6 * scale);
            }
        }
    }

    TEST(FastGSNativeProjection, CovarianceToMeanVjpMatchesCentralDifferences) {
        for (const bool prism : {false, true}) {
            const auto lens = make_lens(prism);
            for (const auto& [name, point] : kPoints) {
                SCOPED_TRACE(::testing::Message() << name << " prism=" << prism);
                const auto p = project(lens, point);
                ASSERT_TRUE(p.valid);
                double grad_j[6];
                for (int c = 0; c < 3; ++c) {
                    double row0 = 0.0, row1 = 0.0;
                    for (int i = 0; i < 3; ++i) {
                        row0 += kSigma[c][i] * p.j[i];
                        row1 += kSigma[c][i] * p.j[3 + i];
                    }
                    grad_j[c] = 2.0 * kGradCov[0] * row0 + kGradCov[1] * row1;
                    grad_j[3 + c] = kGradCov[1] * row0 + 2.0 * kGradCov[2] * row1;
                }
                double grad[3];
                native::project_vjp<double>(lens, p, kFx, kFy, kGradMean[0], kGradMean[1], grad_j, kGradDepth,
                                            grad[0], grad[1], grad[2]);
                double scale = 0.0, error = 0.0;
                for (int k = 0; k < 3; ++k) {
                    auto plus = point, minus = point;
                    const double h = step_for(point[k]);
                    plus[k] += h;
                    minus[k] -= h;
                    const double numeric = (loss(lens, plus) - loss(lens, minus)) / (2 * h);
                    error = std::max(error, std::abs(numeric - grad[k]));
                    scale = std::max(scale, std::abs(numeric));
                }
                EXPECT_LT(error, 1e-6 * scale);
            }
        }
    }

    TEST(FastGSNativeProjection, AxisReducesToPinholeWithMixedHessian) {
        for (const bool prism : {false, true}) {
            const auto lens = make_lens(prism);
            constexpr double z = 1.7;
            const auto p = project(lens, {0.0, 0.0, z});
            ASSERT_TRUE(p.valid);
            EXPECT_NEAR(p.mean_x, kCx, 1e-12);
            EXPECT_NEAR(p.mean_y, kCy, 1e-12);
            const double expected[6] = {kFx / z, 0.0, 0.0, 0.0, kFy / z, 0.0};
            for (int i = 0; i < 6; ++i)
                EXPECT_NEAR(p.j[i], expected[i], 1e-9 * kFx / z) << i;
            constexpr double h = 1e-6;
            const auto px = project(lens, {h, 0.0, z}), mx = project(lens, {-h, 0.0, z});
            const auto py = project(lens, {0.0, h, z}), my = project(lens, {0.0, -h, z});
            EXPECT_NEAR((px.j[2] - mx.j[2]) / (2 * h), -kFx / (z * z), 1e-6 * kFx / (z * z));
            EXPECT_NEAR((py.j[5] - my.j[5]) / (2 * h), -kFy / (z * z), 1e-6 * kFy / (z * z));
        }
    }

    TEST(FastGSNativeProjection, RejectsRaysItCannotProject) {
        const auto lens = make_lens(true, 1.0f);
        const auto expect_rejected = [](const native::Projection<double>& p) {
            EXPECT_FALSE(p.valid);
            EXPECT_EQ(p.mean_x, kCx);
            EXPECT_EQ(p.mean_y, kCy);
            for (const double v : p.j)
                EXPECT_EQ(v, 0.0);
        };
        expect_rejected(project(lens, {0.0, 0.0, -1.0}));
        expect_rejected(project(lens, {0.0, 0.0, 0.0}));
        expect_rejected(project(lens, {std::sin(1.2), 0.0, std::cos(1.2)}));
        EXPECT_TRUE(project(lens, {std::sin(0.9), 0.0, std::cos(0.9)}).valid);

        NativeLens folding;
        folding.kind = ProjectionKind::Fisheye;
        folding.theta_limit = 3.0f;
        folding.distortion[0] = -0.5f; // radial slope 1 - 1.5 theta^2 turns at 0.816 rad
        expect_rejected(project(folding, {std::sin(1.0), 0.0, std::cos(1.0)}));
        EXPECT_TRUE(project(folding, {std::sin(0.7), 0.0, std::cos(0.7)}).valid);

        NativeLens prism_fold;
        prism_fold.kind = ProjectionKind::Fisheye;
        prism_fold.theta_limit = 3.0f;
        prism_fold.distortion[6] = 0.8f; // det J_D = 1 + 1.6 a is negative at a = -1
        prism_fold.has_prism_or_tangential = true;
        expect_rejected(project(prism_fold, {-std::sin(1.0), 0.0, std::cos(1.0)}));
        EXPECT_TRUE(project(prism_fold, {std::sin(1.0), 0.0, std::cos(1.0)}).valid);
    }

    TEST(FastGSNativeProjection, RejectsAnInfiniteLensDeterminant) {
        // k1 = 1e30 keeps the radial slope and the image point finite in float 1 mrad off the axis, but det J_D
        // overflows. In double the same ray projects.
        NativeLens lens;
        lens.kind = ProjectionKind::Fisheye;
        lens.theta_limit = 3.0f;
        lens.distortion[0] = 1e30f;
        const auto ray = ray_at(1e-3, 0.0);
        EXPECT_TRUE(native::project<double>(lens, 500.0, 500.0, 500.0, 500.0, ray[0], ray[1], ray[2]).valid);
        const auto p = native::project<float>(lens, 500.0f, 500.0f, 500.0f, 500.0f, static_cast<float>(ray[0]),
                                              static_cast<float>(ray[1]), static_cast<float>(ray[2]));
        EXPECT_FALSE(p.valid);
        EXPECT_EQ(p.mean_x, 500.0f);
        EXPECT_EQ(p.mean_y, 500.0f);
    }

    TEST(FastGSNativeProjection, HessianFactorsKeepTheirScaleInFloat) {
        // Equidistant lens, fx = 500, P = (X, 0, X): X^2 dJ00/dx = -250 at every distance.
        NativeLens equidistant;
        equidistant.kind = ProjectionKind::Fisheye;
        equidistant.theta_limit = 3.0f;
        constexpr float grad_j_00[6] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (const float x : {1.0f, 1e3f, 1e9f, 2e9f}) {
            SCOPED_TRACE(x);
            const auto p = native::project<float>(equidistant, 500.0f, 500.0f, 0.0f, 0.0f, x, 0.0f, x);
            ASSERT_TRUE(p.valid);
            float grad[3];
            native::project_vjp<float>(equidistant, p, 500.0f, 500.0f, 0.0f, 0.0f, grad_j_00, 0.0f, grad[0], grad[1],
                                       grad[2]);
            EXPECT_NEAR(static_cast<double>(x) * x * grad[0], -250.0, 1e-3);
        }

        // The covariance part of the VJP through a distorted lens keeps float precision far from the origin.
        const auto lens = make_lens(true);
        float grad_j_f[6];
        std::ranges::transform(kGradJ, grad_j_f, [](const double v) { return static_cast<float>(v); });
        for (const double distance : {1.0, 1e3, 1e6, 1e9}) {
            SCOPED_TRACE(distance);
            const std::array<double, 3> point = {0.7 * distance, -0.4 * distance, 1.3 * distance};
            const auto pd = project(lens, point);
            const auto pf = native::project<float>(lens, static_cast<float>(kFx), static_cast<float>(kFy),
                                                   static_cast<float>(kCx), static_cast<float>(kCy),
                                                   static_cast<float>(point[0]), static_cast<float>(point[1]),
                                                   static_cast<float>(point[2]));
            ASSERT_TRUE(pd.valid);
            ASSERT_TRUE(pf.valid);
            double gd[3];
            float gf[3];
            native::project_vjp<double>(lens, pd, kFx, kFy, 0.0, 0.0, kGradJ, 0.0, gd[0], gd[1], gd[2]);
            native::project_vjp<float>(lens, pf, static_cast<float>(kFx), static_cast<float>(kFy), 0.0f, 0.0f,
                                       grad_j_f, 0.0f, gf[0], gf[1], gf[2]);
            double error = 0.0, scale = 0.0;
            for (int k = 0; k < 3; ++k) {
                error = std::max(error, std::abs(static_cast<double>(gf[k]) - gd[k]));
                scale = std::max(scale, std::abs(gd[k]));
            }
            EXPECT_GT(scale, 0.0);
            EXPECT_LT(error, 1e-5 * scale);
        }
    }

    Camera make_camera(const CameraModelType model, std::vector<float> radial, std::vector<float> tangential,
                       const float fx, const float fy, const float cx, const float cy, const int width,
                       const int height, const Device device = Device::CPU) {
        auto translation = Tensor::zeros({3}, Device::CPU);
        translation.ptr<float>()[2] = 3.0f;
        const auto as_tensor = [](const std::vector<float>& values) {
            return values.empty() ? Tensor{} : Tensor::from_vector(values, {values.size()}, Device::CPU);
        };
        return Camera(Tensor::eye(3, device), translation.to(device), fx, fy, cx, cy, as_tensor(radial),
                      as_tensor(tangential), model, "native_lens", "", std::filesystem::path{}, width, height, 0);
    }

    std::vector<float> radial_coefficients() { return {kRadial.begin(), kRadial.end()}; }
    std::vector<float> prism_coefficients() { return {kPrism.begin(), kPrism.end()}; }

    TEST(FastGSNativeLens, PreparedUndistortionRendersAsPinhole) {
        auto camera = make_camera(CameraModelType::FISHEYE, radial_coefficients(), {}, 24.0f, 22.0f, 16.0f, 12.0f, 32, 24);
        ASSERT_TRUE(renders_through_calibrated_lens(camera));
        UndistortParams params{};
        params.src_fx = params.dst_fx = 24.0f;
        params.src_fy = params.dst_fy = 22.0f;
        params.src_cx = params.dst_cx = 16.0f;
        params.src_cy = params.dst_cy = 12.0f;
        params.src_width = params.dst_width = 32;
        params.src_height = params.dst_height = 24;
        params.model_type = CameraModelType::FISHEYE;
        camera.adopt_undistortion(params, Camera::UndistortDestination::Explicit);
        camera.prepare_undistortion();
        ASSERT_TRUE(camera.is_undistort_prepared());
        EXPECT_FALSE(renders_through_calibrated_lens(camera));
        const auto lens = resolve_fastgs_lens(camera);
        ASSERT_TRUE(lens.has_value());
        EXPECT_EQ(lens->kind, ProjectionKind::Pinhole);
    }

    TEST(FastGSNativeLens, ResolvesPackedCalibration) {
        const auto fisheye = resolve_fastgs_lens(
            make_camera(CameraModelType::FISHEYE, radial_coefficients(), {}, 1010.5f, 1007.25f, 1495.0f, 1531.5f, 3000, 3000));
        ASSERT_TRUE(fisheye.has_value());
        EXPECT_EQ(fisheye->kind, ProjectionKind::Fisheye);
        EXPECT_EQ(fisheye->num_distortion, 4);
        EXPECT_FALSE(fisheye->has_prism_or_tangential);
        for (int i = 0; i < 4; ++i)
            EXPECT_EQ(fisheye->distortion[i], kRadial[i]);
        EXPECT_GT(fisheye->theta_limit, 0.0f);
        EXPECT_LE(fisheye->theta_limit, static_cast<float>(fisheye_radial_limit(fisheye->distortion)));

        const auto prism = resolve_fastgs_lens(make_camera(CameraModelType::THIN_PRISM_FISHEYE, radial_coefficients(),
                                                           prism_coefficients(), 1010.5f, 1007.25f, 1495.0f, 1531.5f,
                                                           3000, 3000));
        ASSERT_TRUE(prism.has_value());
        EXPECT_TRUE(prism->has_prism_or_tangential);
        EXPECT_EQ(prism->distortion[4], kPrism[0]);
        EXPECT_EQ(prism->distortion[5], kPrism[1]);
        EXPECT_EQ(prism->distortion[6], kPrism[2]);
        EXPECT_EQ(prism->distortion[8], kPrism[3]);
    }

    TEST(FastGSNativeLens, ResolvesOnlyCamerasItCanProject) {
        for (const auto& [radial, tangential] :
             {std::pair{std::vector<float>{}, std::vector<float>{}},
              std::pair{std::vector<float>{0.0f, 0.0f, 0.0f}, std::vector<float>{0.0f, 0.0f}}}) {
            const auto pinhole = resolve_fastgs_lens(
                make_camera(CameraModelType::PINHOLE, radial, tangential, 50.0f, 50.0f, 50.0f, 50.0f, 100, 100));
            ASSERT_TRUE(pinhole.has_value());
            EXPECT_EQ(pinhole->kind, ProjectionKind::Pinhole);
        }
        const auto rejected = [](const Camera& camera, const std::string_view reason) {
            const auto lens = resolve_fastgs_lens(camera);
            ASSERT_FALSE(lens.has_value());
            EXPECT_EQ(lens.error().code(), lfs::ErrorCode::InvalidArgument);
            EXPECT_NE(lens.error().user_message().find(reason), std::string::npos) << lens.error().user_message();
        };
        rejected(make_camera(CameraModelType::PINHOLE, {0.01f}, {}, 50, 50, 50, 50, 100, 100), "distorted");
        rejected(make_camera(CameraModelType::PINHOLE, {}, {0.0f, 0.001f}, 50, 50, 50, 50, 100, 100), "distorted");
        for (const auto model : {CameraModelType::EQUIRECTANGULAR, CameraModelType::ORTHO})
            rejected(make_camera(model, {}, {}, 50, 50, 50, 50, 100, 100),
                     "pinhole, fisheye and thin-prism fisheye cameras only");
    }

    TEST(FastGSNativeLens, LimitIsThePhysicalLensFold) {
        // An equidistant lens never folds: only the guard short of the rear axis limits it, at any sensor size.
        for (const int size : {100, 4000}) {
            SCOPED_TRACE(size);
            const auto open = resolve_fastgs_lens(
                make_camera(CameraModelType::FISHEYE, {0.0f}, {}, 50.0f, 50.0f, 50.0f, 50.0f, size, size));
            ASSERT_TRUE(open.has_value());
            EXPECT_LE(open->theta_limit, 0.999 * kPi);
            EXPECT_NEAR(open->theta_limit, 0.999 * kPi, 1e-6);

            // theta (1 - 0.25 theta^2) turns at 1 / sqrt(0.75).
            const auto fold = resolve_fastgs_lens(
                make_camera(CameraModelType::FISHEYE, {-0.25f}, {}, 10.0f, 10.0f, 50.0f, 50.0f, size, size));
            ASSERT_TRUE(fold.has_value());
            EXPECT_NEAR(fold->theta_limit, 1.0 / std::sqrt(0.75), 1e-6);
            EXPECT_LT(fold->theta_limit, 1.0 / std::sqrt(0.75));
        }

        // sx1 = sy1 = -0.3 gives det J_D = 1 - 0.6 (u + v), which folds first on the sampled azimuths 44 and 46
        // degrees, at 1 / (0.6 (cos 44 + sin 44)). Each azimuth is tested up to the fold found so far, so the sample
        // past it cannot hide this one.
        const auto prism = resolve_fastgs_lens(make_camera(CameraModelType::THIN_PRISM_FISHEYE, {},
                                                           {0.0f, 0.0f, -0.3f, -0.3f}, 50.0f, 50.0f, 50.0f, 50.0f,
                                                           100, 100));
        ASSERT_TRUE(prism.has_value());
        const double sampled = 1.0 / (0.6 * (std::cos(kPi * 44.0 / 180.0) + std::sin(kPi * 44.0 / 180.0)));
        EXPECT_LE(prism->theta_limit, sampled);
        EXPECT_NEAR(prism->theta_limit, sampled, 1e-6);
    }

    TEST(FastGSNativeLens, NarrowRadialFoldIsFoundExactly) {
        // The radial slope 1 - 2.0102 theta^2 + 1.0102 theta^4 dips below zero only between 0.9973 and 0.9977 rad,
        // finer than a sampled scan sees. Past the dip it recovers, so only the limit keeps 1.2 rad out.
        const std::vector<float> radial = {-0.6700515747070312f, 0.2020360678434372f, 0.0f, 0.0f};
        const double k1 = radial[0], k2 = radial[1];
        const auto slope = [&](const double theta) {
            const double s = theta * theta;
            return 1.0 + 3.0 * k1 * s + 5.0 * k2 * s * s;
        };
        const double deepest = std::sqrt(-3.0 * k1 / (10.0 * k2));
        ASSERT_LT(slope(deepest), 0.0);
        ASSERT_GT(slope(1.2), 0.0);

        const double limit = fisheye_radial_limit(radial.data());
        EXPECT_NEAR(limit, 0.9972697, 1e-6);
        EXPECT_LT(limit, deepest);
        EXPECT_NEAR(slope(limit), 0.0, 1e-9);

        const auto lens = resolve_fastgs_lens(
            make_camera(CameraModelType::FISHEYE, radial, {}, 500.0f, 500.0f, 500.0f, 500.0f, 1000, 1000));
        ASSERT_TRUE(lens.has_value());
        EXPECT_LE(lens->theta_limit, limit);
        EXPECT_NEAR(lens->theta_limit, limit, 1e-6);
        const auto at = [&](const double theta) {
            const auto ray = ray_at(theta, 0.3);
            return native::project<double>(*lens, 500.0, 500.0, 500.0, 500.0, ray[0], ray[1], ray[2]);
        };
        EXPECT_FALSE(at(1.2).valid);
        EXPECT_TRUE(at(0.9).valid);
    }

    TEST(FastGSNativeLens, NearTangentRadialFoldIsAFoldBoundary) {
        // The radial slope (1 - 225/256 theta^2)^2 + 7 k3 theta^6 touches zero at 16/15 rad and dips only 1e-17
        // below it, under the rounding of a double evaluation. Past the touch it recovers, so only the limit keeps
        // 1.2 rad out: a minimum this close to zero counts as a fold.
        const std::vector<float> radial = {-0.5859375f, 0.1544952392578125f, -1e-18f, 0.0f};
        const long double k3 = radial[2];
        const auto slope = [&](const long double s) {
            const long double tangent = 1.0L - 225.0L / 256.0L * s;
            return tangent * tangent + 7.0L * k3 * s * s * s;
        };
        ASSERT_LT(slope(256.0L / 225.0L), 0.0L);
        ASSERT_GT(slope(1.44L), 0.0L);

        const double limit = fisheye_radial_limit(radial.data());
        EXPECT_NEAR(limit, 16.0 / 15.0, 1e-6);
        EXPECT_LT(limit, 1.066666664954);

        const auto lens = resolve_fastgs_lens(
            make_camera(CameraModelType::FISHEYE, radial, {}, 500.0f, 500.0f, 500.0f, 500.0f, 1000, 1000));
        ASSERT_TRUE(lens.has_value());
        EXPECT_LE(lens->theta_limit, limit);
        const auto at = [&](const double theta) {
            const auto ray = ray_at(theta, 0.3);
            return native::project<double>(*lens, 500.0, 500.0, 500.0, 500.0, ray[0], ray[1], ray[2]);
        };
        EXPECT_FALSE(at(1.2).valid);
        EXPECT_TRUE(at(0.9).valid);
    }

    TEST(FastGSNativeLens, RadialLimitIsTheFirstZeroOfTheSlope) {
        constexpr int samples = 200000;
        constexpr double span = kPi * kPi;
        int folding = 0;
        for (const float k1 : {-0.3f, -0.1f, 0.0f, 0.05f}) {
            for (const float k2 : {-0.05f, 0.0f, 0.02f, 0.08f}) {
                for (const float k3 : {-0.02f, 0.0f, 0.01f}) {
                    for (const float k4 : {-0.004f, 0.0f, 0.002f}) {
                        SCOPED_TRACE(::testing::Message() << k1 << ' ' << k2 << ' ' << k3 << ' ' << k4);
                        const float k[4] = {k1, k2, k3, k4};
                        const auto slope = [&](const double s) {
                            return 1.0 + s * (3.0 * k1 + s * (5.0 * k2 + s * (7.0 * k3 + s * 9.0 * k4)));
                        };
                        const double limit = fisheye_radial_limit(k);
                        ASSERT_GT(limit, 0.0);
                        ASSERT_LE(limit, kPi);
                        const double limit_s = limit * limit;
                        for (int i = 0; i < samples; ++i) {
                            const double s = span * i / samples;
                            if (s >= limit_s)
                                break;
                            ASSERT_GT(slope(s), 0.0) << "positive slope required below the limit at s = " << s;
                        }
                        if (limit < kPi) {
                            ++folding;
                            EXPECT_NEAR(slope(limit_s), 0.0, 1e-9);
                        }
                    }
                }
            }
        }
        EXPECT_GT(folding, 20);
    }

    TEST(FastGSNativeLens, RejectsUnsupportedCalibrations) {
        const auto rejected = [](const Camera& camera) {
            const auto lens = resolve_fastgs_lens(camera);
            ASSERT_FALSE(lens.has_value());
            EXPECT_EQ(lens.error().code(), lfs::ErrorCode::InvalidArgument);
            EXPECT_NE(lens.error().user_message().find("native_lens"), std::string::npos);
        };
        rejected(make_camera(CameraModelType::FISHEYE, {0.01f, 0.0f, 0.0f, 0.0f, 0.001f}, {}, 50, 50, 50, 50, 100, 100));
        rejected(make_camera(CameraModelType::FISHEYE, radial_coefficients(), {0.001f, 0.0f}, 50, 50, 50, 50, 100, 100));
        rejected(make_camera(CameraModelType::THIN_PRISM_FISHEYE, radial_coefficients(),
                             std::vector<float>(7, 0.001f), 50, 50, 50, 50, 100, 100));
        rejected(make_camera(CameraModelType::FISHEYE, {std::nanf("")}, {}, 50, 50, 50, 50, 100, 100));
        rejected(make_camera(CameraModelType::FISHEYE, radial_coefficients(), {}, -50, 50, 50, 50, 100, 100));
    }

    // A wide sensor whose edges see 100 to 117 degrees off the axis.
    constexpr int kWidth = 96, kHeight = 80;
    constexpr float kGpuFx = 22.0f, kGpuFy = 21.0f, kGpuCx = 47.0f, kGpuCy = 41.0f;

    Camera gpu_camera(const bool prism, const float fx = kGpuFx, const float fy = kGpuFy, const float cx = kGpuCx,
                      const float cy = kGpuCy, const int width = kWidth, const int height = kHeight) {
        return make_camera(prism ? CameraModelType::THIN_PRISM_FISHEYE : CameraModelType::FISHEYE,
                           radial_coefficients(), prism ? prism_coefficients() : std::vector<float>{}, fx, fy, cx, cy,
                           width, height, Device::CUDA);
    }

    // The wide sensor at the world origin, turned by yaw about the vertical axis.
    Camera posed_camera(const bool prism, const float yaw) {
        const float c = std::cos(yaw), s = std::sin(yaw);
        return Camera(Tensor::from_vector({c, 0.0f, -s, 0.0f, 1.0f, 0.0f, s, 0.0f, c}, {3, 3}, Device::CUDA),
                      Tensor::zeros({3}, Device::CUDA), kGpuFx, kGpuFy, kGpuCx, kGpuCy,
                      Tensor::from_vector(radial_coefficients(), {kRadial.size()}, Device::CPU),
                      prism ? Tensor::from_vector(prism_coefficients(), {kPrism.size()}, Device::CPU) : Tensor{},
                      prism ? CameraModelType::THIN_PRISM_FISHEYE : CameraModelType::FISHEYE, "native_lens", "",
                      std::filesystem::path{}, kWidth, kHeight, 0);
    }

    SplatData single_gaussian(const std::array<float, 3>& camera_point, const float scale, const float logit) {
        auto mean = Tensor::from_vector({camera_point[0], camera_point[1], camera_point[2] - 3.0f}, {1, 3}, Device::CUDA);
        auto rotation = Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA);
        return SplatData(0, mean, Tensor::full({1, 1, 3}, 0.4f, Device::CUDA), Tensor::zeros({1, 0, 3}, Device::CUDA),
                         Tensor::full({1, 3}, std::log(scale), Device::CUDA), rotation,
                         Tensor::full({1}, logit, Device::CUDA), 1.0f);
    }

    struct Render {
        std::vector<float> image, alpha, depth;
    };

    Render fastgs_render(Camera& camera, SplatData& model, const bool mip, const float dilation_scale,
                         const std::array<int, 4>& tile = {}) {
        auto bg = Tensor::zeros({3}, Device::CUDA);
        auto result = fast_rasterize_forward(camera, model, bg, tile[0], tile[1], tile[2], tile[3], mip, {}, false,
                                             true, dilation_scale);
        if (!result)
            throw std::runtime_error(lfs::format_for_developer(result.error()));
        return {result->first.image.cpu().to_vector(), result->first.alpha.cpu().to_vector(),
                result->first.depth.cpu().to_vector()};
    }

    double alpha_sum(const Render& r) {
        double sum = 0.0;
        for (const float a : r.alpha)
            sum += a;
        return sum;
    }

    std::array<double, 3> alpha_centroid(const std::vector<float>& alpha, const int width) {
        double sum = 0.0, x = 0.0, y = 0.0;
        for (size_t i = 0; i < alpha.size(); ++i) {
            sum += alpha[i];
            x += alpha[i] * (static_cast<double>(i % width) + 0.5);
            y += alpha[i] * (static_cast<double>(i / width) + 0.5);
        }
        return {x / sum, y / sum, sum};
    }

    TEST(FastGSNativeLens, ThinPrismCarriesRaysPastTheRadialCornerOntoTheSensor) {
        // sx1 = sy1 = -0.1 pull the diagonal inwards: the ray 1.8 rad off the axis, past the 1.41 rad an equidistant
        // lens sees at the corner of this 1000 px sensor, lands at (974.4, 974.4) where det J_D = 0.491.
        auto camera = make_camera(CameraModelType::THIN_PRISM_FISHEYE, {0.0f, 0.0f, 0.0f, 0.0f},
                                  {0.0f, 0.0f, -0.1f, -0.1f}, 500.0f, 500.0f, 500.0f, 500.0f, 1000, 1000, Device::CUDA);
        const auto lens = resolve_fastgs_lens(camera);
        ASSERT_TRUE(lens.has_value());
        EXPECT_TRUE(lens->has_prism_or_tangential);
        EXPECT_GT(lens->theta_limit, 3.0f); // det J_D = 1 - 0.2 (a + b) stays positive up to the rear axis
        const auto ray = ray_at(1.8, kPi / 4.0);
        const auto p = native::project<double>(*lens, 500.0, 500.0, 500.0, 500.0, ray[0], ray[1], ray[2]);
        ASSERT_TRUE(p.valid);
        EXPECT_NEAR(p.mean_x, 974.3961, 1e-3);
        EXPECT_NEAR(p.mean_y, 974.3961, 1e-3);
        EXPECT_NEAR(p.jd_xx * p.jd_yy - p.jd_xy * p.jd_yx, 0.49088, 1e-4);
        EXPECT_TRUE(native::project<float>(*lens, 500.0f, 500.0f, 500.0f, 500.0f, static_cast<float>(ray[0]),
                                           static_cast<float>(ray[1]), static_cast<float>(ray[2]))
                        .valid);

        auto model = single_gaussian({static_cast<float>(ray[0]), static_cast<float>(ray[1]),
                                      static_cast<float>(ray[2])},
                                     0.003f, 1.0f);
        const auto render = fastgs_render(camera, model, false, 1.0f);
        const auto centroid = alpha_centroid(render.alpha, 1000);
        ASSERT_GT(centroid[2], 1.0);
        EXPECT_NEAR(centroid[0], p.mean_x, 0.05);
        EXPECT_NEAR(centroid[1], p.mean_y, 0.05);
    }

    TEST(FastGSNativeLens, InverseRaysShareTheProjectionDomain) {
        // k1 = -0.08 folds at 2.0412 rad, where the image radius peaks at 1.3608 focal lengths: the corners of the
        // 1000 px sensor (1.413) see no ray. A ray 1.6 rad off the axis lands at (949.83, 949.83).
        constexpr int size = 1000;
        auto camera = make_camera(CameraModelType::FISHEYE, {-0.08f}, {}, 500.0f, 500.0f, 500.0f, 500.0f, size, size,
                                  Device::CUDA);
        const auto lens = resolve_fastgs_lens(camera);
        ASSERT_TRUE(lens.has_value());
        EXPECT_NEAR(lens->theta_limit, 2.0412415, 1e-6);
        const auto ray = ray_at(1.6, kPi / 4.0);
        const auto p = native::project<double>(*lens, 500.0, 500.0, 500.0, 500.0, ray[0], ray[1], ray[2]);
        ASSERT_TRUE(p.valid);
        EXPECT_NEAR(p.mean_x, 949.83305, 1e-4);
        EXPECT_NEAR(p.mean_y, 949.83305, 1e-4);

        auto rays = Tensor::empty({size_t{size}, size_t{size}, 3}, Device::CUDA);
        auto validity = Tensor::empty({size_t{size}, size_t{size}}, Device::CUDA, DataType::UInt8);
        launch_lens_rays(rays.ptr<float>(), validity.ptr<uint8_t>(), native_lens_params(camera, *lens),
                         lens->theta_limit, 0, 0, size, size, nullptr);
        const auto shared = native_lens_validity(camera, *lens, nullptr).cpu().to_vector_uint8();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto directions = rays.cpu().to_vector();
        const auto valid = validity.cpu().to_vector_uint8();
        ASSERT_EQ(shared, valid);
        EXPECT_EQ(valid[949 * size + 949], 1);

        const double theta = lens->theta_limit;
        const double edge = 500.0 * theta * (1.0 + static_cast<double>(lens->distortion[0]) * theta * theta);
        int unreached = 0, outside_edge = 0;
        double worst = 0.0;
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                const size_t i = static_cast<size_t>(y) * size + x;
                const double radius = std::hypot(x + 0.5 - 500.0, y + 0.5 - 500.0);
                if (std::abs(radius - edge) > 0.5)
                    outside_edge += (radius < edge) != (valid[i] != 0);
                if (!valid[i]) {
                    ++unreached;
                    continue;
                }
                const auto q = native::project<double>(*lens, 500.0, 500.0, 500.0, 500.0, directions[3 * i],
                                                       directions[3 * i + 1], directions[3 * i + 2]);
                ASSERT_TRUE(q.valid) << x << ',' << y;
                worst = std::max(worst, std::hypot(q.mean_x - (x + 0.5), q.mean_y - (y + 0.5)));
            }
        }
        EXPECT_EQ(outside_edge, 0);
        EXPECT_GT(unreached, 1000);
        EXPECT_LT(worst, 0.02);

        // The cache hands every step the same mask until the calibration changes.
        NativeLensValidityCache cache;
        const auto first = cache.get(camera, *lens, nullptr);
        EXPECT_EQ(cache.get(camera, *lens, nullptr).data_ptr(), first.data_ptr());
        auto refit = *lens;
        refit.theta_limit = 1.5f;
        const auto narrower = cache.get(camera, refit, nullptr);
        EXPECT_NE(narrower.data_ptr(), first.data_ptr());
        const auto narrow = narrower.cpu().to_vector_uint8();
        EXPECT_EQ(narrow[949 * size + 949], 0);
        EXPECT_EQ(narrow[500 * size + 500], 1);
    }

    TEST(FastGSNativeLens, RenderValidityGatesTheRenderedTile) {
        // The trainer multiplies this gate into the photometric and reported ROI weights and the depth-coherence
        // pixel mask: the lens validity over the rendered tile, which the corners of k1 = -0.08 lack.
        constexpr int size = 1000;
        auto camera = make_camera(CameraModelType::FISHEYE, {-0.08f}, {}, 500.0f, 500.0f, 500.0f, 500.0f, size, size,
                                  Device::CUDA);
        const auto lens = resolve_fastgs_lens(camera);
        ASSERT_TRUE(lens.has_value());
        const auto full = native_lens_validity(camera, *lens, nullptr).cpu().to_vector_uint8();
        NativeLensValidityCache cache;
        FastRasterizeContext ctx;
        ctx.forward_ctx.lens = *lens;
        for (const auto& [x0, y0, w, h] : {std::array{0, 0, size, size}, std::array{688, 640, 312, 360}}) {
            ctx.tile_x_offset = x0;
            ctx.tile_y_offset = y0;
            ctx.width = w;
            ctx.height = h;
            const auto gate = cache.render_validity(camera, ctx, nullptr);
            ASSERT_EQ(gate.dtype(), DataType::Float32);
            ASSERT_EQ(gate.ndim(), 2u);
            ASSERT_EQ(gate.shape()[0], static_cast<size_t>(h));
            ASSERT_EQ(gate.shape()[1], static_cast<size_t>(w));
            const auto values = gate.cpu().to_vector();
            int differ = 0, unreached = 0;
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const float value = values[static_cast<size_t>(y) * w + x];
                    differ += value != (full[static_cast<size_t>(y0 + y) * size + x0 + x] != 0 ? 1.0f : 0.0f);
                    unreached += value == 0.0f;
                }
            }
            EXPECT_EQ(differ, 0) << x0 << ',' << y0;
            EXPECT_GT(unreached, 100) << x0 << ',' << y0;
        }
        ctx.forward_ctx.lens = NativeLens{};
        EXPECT_FALSE(cache.render_validity(camera, ctx, nullptr).is_valid());
    }

    TEST(FastGSNativeMasks, PointCoverageSeesRaysPastNinetyDegrees) {
        const auto camera = gpu_camera(false);
        const auto lens = resolve_fastgs_lens(camera);
        ASSERT_TRUE(lens.has_value());
        MeshMaskCamera mask_camera;
        mask_camera.fx = kGpuFx;
        mask_camera.fy = kGpuFy;
        mask_camera.cx = kGpuCx;
        mask_camera.cy = kGpuCy;
        mask_camera.width = kWidth;
        mask_camera.height = kHeight;
        const auto coverage = [&](const std::vector<float>& points, const bool through_lens) {
            const auto means = Tensor::from_vector(points, {points.size() / 3, 3}, Device::CUDA);
            const auto mask = through_lens ? splat_point_coverage(means, mask_camera, 1, 0, *lens)
                                           : splat_point_coverage(means, mask_camera, 1, 0);
            return mask.cpu().to_vector_uint8();
        };

        // 100 degrees off the axis: behind the image plane, yet on the sensor.
        const auto ray = ray_at(100.0 * kPi / 180.0, 0.2);
        const std::vector<float> behind = {2.0f * static_cast<float>(ray[0]), 2.0f * static_cast<float>(ray[1]),
                                           2.0f * static_cast<float>(ray[2])};
        const auto p = native::project<double>(*lens, kGpuFx, kGpuFy, kGpuCx, kGpuCy, behind[0], behind[1], behind[2]);
        ASSERT_TRUE(p.valid);
        ASSERT_GT(p.mean_x, 2.0);
        ASSERT_LT(p.mean_x, kWidth - 2.0);
        ASSERT_GT(p.mean_y, 2.0);
        ASSERT_LT(p.mean_y, kHeight - 2.0);
        const auto lens_mask = coverage(behind, true);
        EXPECT_EQ(lens_mask[static_cast<size_t>(std::floor(p.mean_y)) * kWidth + static_cast<size_t>(std::floor(p.mean_x))],
                  1);
        EXPECT_EQ(std::ranges::count(lens_mask, uint8_t{1}), 5);
        const auto perspective_mask = coverage(behind, false);
        EXPECT_EQ(std::ranges::count(perspective_mask, uint8_t{1}), 0);

        // The rear axis has no image point.
        EXPECT_EQ(std::ranges::count(coverage({0.0f, 0.0f, -2.0f}, true), uint8_t{1}), 0);
    }

    TEST(FastGSNativeRender, FilteringModesKeepTheirScreenSpaceKernels) {
        for (const bool prism : {false, true}) {
            SCOPED_TRACE(prism);
            auto camera = gpu_camera(prism);
            const std::array<float, 3> point = {1.1f, -0.6f, 1.6f};
            constexpr float scale = 0.15f;
            auto model = single_gaussian(point, scale, 0.0f);
            const auto plain = fastgs_render(camera, model, false, 1.0f);
            const auto mip = fastgs_render(camera, model, true, 1.0f);
            const auto bare = fastgs_render(camera, model, false, 0.0f);
            const auto bare_mip = fastgs_render(camera, model, true, 0.0f);

            const auto lens = resolve_fastgs_lens(camera);
            ASSERT_TRUE(lens.has_value());
            const auto p = native::project<double>(*lens, kGpuFx, kGpuFy, kGpuCx, kGpuCy, point[0], point[1], point[2]);
            ASSERT_TRUE(p.valid);
            double cov[3] = {};
            for (int i = 0; i < 3; ++i) {
                cov[0] += p.j[i] * p.j[i] * scale * scale;
                cov[1] += p.j[i] * p.j[3 + i] * scale * scale;
                cov[2] += p.j[3 + i] * p.j[3 + i] * scale * scale;
            }
            const auto det = [&](const double k) { return (cov[0] + k) * (cov[2] + k) - cov[1] * cov[1]; };
            ASSERT_GT(det(0.0), 1.0); // wide enough that pixel sums are the integral

            // Integrated alpha scales with sqrt(det) of the dilated covariance; mip compensation restores
            // the undilated mass, and without dilation it is one.
            const double base = alpha_sum(bare);
            ASSERT_GT(base, 0.0);
            EXPECT_NEAR(alpha_sum(plain) / base, std::sqrt(det(0.3) / det(0.0)), 0.015);
            EXPECT_NEAR(alpha_sum(mip) / base, 1.0, 0.015);
            float mip_off = 0.0f;
            for (size_t i = 0; i < bare.alpha.size(); ++i)
                mip_off = std::max(mip_off, std::abs(bare_mip.alpha[i] - bare.alpha[i]));
            EXPECT_LE(mip_off, 1e-6f);
            EXPECT_LT(*std::ranges::max_element(mip.alpha), *std::ranges::max_element(plain.alpha));
        }
    }

    TEST(FastGSNativeRender, FarFieldGaussianMatchesGut) {
        // Long focal length: a Gaussian a few pixels wide subtends milliradians, where EWA is exact.
        constexpr int size = 1280;
        constexpr float fx = 300.0f, fy = 296.0f, cx = 641.0f, cy = 637.0f;
        for (const bool prism : {false, true}) {
            for (const auto& point : {std::array<float, 3>{2.4f, 1.1f, 2.5f}, std::array<float, 3>{3.0f, -1.2f, -1.1f}}) {
                SCOPED_TRACE(::testing::Message() << "prism=" << prism << " z=" << point[2]);
                auto camera = gpu_camera(prism, fx, fy, cx, cy, size, size);
                auto model = single_gaussian(point, 0.03f, 1.0f);
                const auto fast = fastgs_render(camera, model, false, 1.0f);
                auto bg = Tensor::zeros({3}, Device::CUDA);
                const auto gut = gsplat_rasterize(camera, model, bg, 1.0f, false, GsplatRenderMode::RGB_D, true);
                const auto gut_alpha = gut.alpha.cpu().to_vector();
                const auto gut_depth = gut.depth.cpu().to_vector();
                ASSERT_EQ(gut_alpha.size(), fast.alpha.size());

                const auto lens = resolve_fastgs_lens(camera);
                ASSERT_TRUE(lens.has_value());
                const auto p = native::project<double>(*lens, fx, fy, cx, cy, point[0], point[1], point[2]);
                ASSERT_TRUE(p.valid);
                const auto a = alpha_centroid(fast.alpha, size), b = alpha_centroid(gut_alpha, size);
                ASSERT_GT(a[2], 0.0);
                ASSERT_GT(b[2], 0.0);
                EXPECT_NEAR(a[0], p.mean_x, 0.02);
                EXPECT_NEAR(a[1], p.mean_y, 0.02);
                EXPECT_NEAR(a[0], b[0], 0.1);
                EXPECT_NEAR(a[1], b[1], 0.1);

                // Depth renders accumulate weight times depth; one splat divides back to its own depth.
                const auto peak = static_cast<size_t>(std::ranges::max_element(fast.alpha) - fast.alpha.begin());
                ASSERT_GT(gut_alpha[peak], 0.0f);
                EXPECT_NEAR(fast.depth[peak] / fast.alpha[peak], p.depth, 1e-4 * p.depth);
                EXPECT_NEAR(gut_depth[peak] / gut_alpha[peak], p.depth, 1e-3 * p.depth);
            }
        }
    }

    struct GaussianCase {
        const char* name;
        std::array<float, 3> camera_point;
        std::array<float, 3> log_scale;
        std::array<float, 4> rotation;
        float logit;
    };

    // Rotation matrix of the normalized quaternion (w, x, y, z).
    std::array<double, 9> rotation_matrix(const std::array<float, 4>& q) {
        const double n = std::sqrt(static_cast<double>(q[0]) * q[0] + static_cast<double>(q[1]) * q[1] +
                                   static_cast<double>(q[2]) * q[2] + static_cast<double>(q[3]) * q[3]);
        const double w = q[0] / n, x = q[1] / n, y = q[2] / n, z = q[3] / n;
        return {1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)};
    }

    TEST(FastGSNativeRender, GradientsMatchFiniteDifferences) {
        // Anisotropic, rotated splats off the axis, 105 degrees off it, and inside the axis series. The loss weights
        // the image and the radial depth by smooth fields under a window that vanishes before the 1/255 alpha
        // cutoff, so the rendered loss is differentiable in every parameter.
        const std::array<GaussianCase, 3> cases = {{
            {"off axis", {0.45f, -0.3f, 1.4f}, {-1.6f, -1.1f, -2.0f}, {0.82f, 0.31f, -0.24f, 0.41f}, 0.2f},
            {"past 90 degrees", {1.55f, 0.55f, -0.45f}, {-1.8f, -2.1f, -1.6f}, {0.6f, -0.5f, 0.35f, 0.2f}, -0.1f},
            {"axis series", {0.04f, 0.03f, 1.6f}, {-1.8f, -1.3f, -1.5f}, {0.9f, 0.1f, 0.3f, -0.2f}, 0.4f},
        }};
        constexpr size_t pixels = static_cast<size_t>(kWidth) * kHeight;
        for (const bool prism : {false, true}) {
            for (const auto& gaussian : cases) {
                SCOPED_TRACE(::testing::Message() << gaussian.name << " prism=" << prism);
                auto camera = gpu_camera(prism);
                const auto lens = resolve_fastgs_lens(camera);
                ASSERT_TRUE(lens.has_value());
                const auto& c = gaussian.camera_point;
                const auto p = native::project<double>(*lens, kGpuFx, kGpuFy, kGpuCx, kGpuCy, c[0], c[1], c[2]);
                ASSERT_TRUE(p.valid);

                // Screen covariance J R S^2 R^T J^T with the 0.3 px^2 dilation.
                const auto r = rotation_matrix(gaussian.rotation);
                double world[3][3] = {};
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j)
                        for (int k = 0; k < 3; ++k)
                            world[i][j] += r[3 * i + k] * r[3 * j + k] * std::exp(2.0 * gaussian.log_scale[k]);
                double screen[3] = {0.3, 0.0, 0.3};
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        screen[0] += p.j[i] * world[i][j] * p.j[j];
                        screen[1] += p.j[i] * world[i][j] * p.j[3 + j];
                        screen[2] += p.j[3 + i] * world[i][j] * p.j[3 + j];
                    }
                }
                const double det = screen[0] * screen[2] - screen[1] * screen[1];
                ASSERT_GT(det, 1.0);
                // The window's covariance is 0.36 of the splat's: at the cutoff it is below 1e-6.
                const double window_scale = 1.0 / 0.36;
                std::vector<float> weight_image(3 * pixels), weight_depth(pixels);
                for (int y = 0; y < kHeight; ++y) {
                    for (int x = 0; x < kWidth; ++x) {
                        const double dx = x + 0.5 - p.mean_x, dy = y + 0.5 - p.mean_y;
                        const double mahalanobis = (screen[2] * dx * dx - 2.0 * screen[1] * dx * dy + screen[0] * dy * dy) / det;
                        const double window = std::exp(-0.5 * window_scale * mahalanobis);
                        const double u = dx / 4.0, v = dy / 4.0;
                        const size_t i = static_cast<size_t>(y) * kWidth + x;
                        for (int ch = 0; ch < 3; ++ch)
                            weight_image[ch * pixels + i] =
                                static_cast<float>(window * (0.6 - 0.2 * ch + 0.5 * u - 0.3 * v + 0.2 * u * v));
                        weight_depth[i] = static_cast<float>(window * (0.4 + 0.3 * v - 0.25 * u));
                    }
                }
                const auto rendered_loss = [&](SplatData& model) {
                    const auto render = fastgs_render(camera, model, false, 1.0f);
                    double sum = 0.0;
                    for (size_t i = 0; i < render.image.size(); ++i)
                        sum += static_cast<double>(weight_image[i]) * render.image[i];
                    for (size_t i = 0; i < render.depth.size(); ++i)
                        sum += static_cast<double>(weight_depth[i]) * render.depth[i];
                    return sum;
                };

                SplatData model(
                    0, Tensor::from_vector({c[0], c[1], c[2] - 3.0f}, {1, 3}, Device::CUDA),
                    Tensor::full({1, 1, 3}, 0.45f, Device::CUDA), Tensor::zeros({1, 0, 3}, Device::CUDA),
                    Tensor::from_vector({gaussian.log_scale[0], gaussian.log_scale[1], gaussian.log_scale[2]}, {1, 3},
                                        Device::CUDA),
                    Tensor::from_vector({gaussian.rotation[0], gaussian.rotation[1], gaussian.rotation[2],
                                         gaussian.rotation[3]},
                                        {1, 4}, Device::CUDA),
                    Tensor::full({1}, gaussian.logit, Device::CUDA), 1.0f);
                AdamOptimizer optimizer(model, {.lr = 0.0f});
                optimizer.allocate_gradients();
                optimizer.zero_grad(1);
                auto bg = Tensor::zeros({3}, Device::CUDA);
                auto forward = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, false, {}, false, true);
                ASSERT_TRUE(forward.has_value()) << lfs::format_for_developer(forward.error());
                fast_rasterize_backward(forward->second,
                                        Tensor::from_vector(weight_image, {3, static_cast<size_t>(kHeight), static_cast<size_t>(kWidth)},
                                                            Device::CUDA),
                                        model, optimizer, {}, {}, DensificationType::None, 1, {},
                                        Tensor::from_vector(weight_depth,
                                                            {static_cast<size_t>(kHeight), static_cast<size_t>(kWidth)},
                                                            Device::CUDA),
                                        {}, true);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

                const std::array<std::pair<ParamType, Tensor*>, 4> parameters = {{
                    {ParamType::Means, &model.means()},
                    {ParamType::Scaling, &model.scaling_raw()},
                    {ParamType::Rotation, &model.rotation_raw()},
                    {ParamType::Opacity, &model.opacity_raw()},
                }};
                for (const auto& [type, tensor] : parameters) {
                    SCOPED_TRACE(static_cast<int>(type));
                    const auto analytic = optimizer.get_grad(type).cpu().to_vector();
                    const auto original = tensor->cpu().to_vector();
                    ASSERT_EQ(analytic.size(), original.size());
                    std::vector<double> numeric(original.size());
                    constexpr float h = 1e-3f;
                    for (size_t k = 0; k < original.size(); ++k) {
                        const auto loss_at = [&](const float value) {
                            EXPECT_EQ(cudaMemcpy(tensor->ptr<float>() + k, &value, sizeof(float), cudaMemcpyHostToDevice),
                                      cudaSuccess);
                            return rendered_loss(model);
                        };
                        const float plus = original[k] + h, minus = original[k] - h;
                        numeric[k] = (loss_at(plus) - loss_at(minus)) / (static_cast<double>(plus) - minus);
                        loss_at(original[k]);
                    }
                    double scale = 0.0;
                    for (const double v : numeric)
                        scale = std::max(scale, std::abs(v));
                    ASSERT_GT(scale, 1e-3);
                    for (size_t k = 0; k < numeric.size(); ++k)
                        EXPECT_NEAR(analytic[k], numeric[k], 2e-2 * scale) << "component " << k;
                }
            }
        }
    }

    TEST(FastGSNativeRender, TilesMatchTheFullFrame) {
        // A wall of anisotropic splats across the frame and a few past 90 degrees, rendered whole and in four tiles.
        constexpr size_t count = 96;
        std::vector<float> means(3 * count), scales(3 * count), rotations(4 * count), sh0(3 * count), opacity(count);
        for (size_t i = 0; i < count; ++i) {
            const float f = static_cast<float>(i);
            const float azimuth = -2.0f + 4.0f * f / count;
            const float radius = 1.6f + 0.3f * static_cast<float>(i % 3);
            means[3 * i] = radius * std::sin(azimuth);
            means[3 * i + 1] = -0.9f + 0.2f * static_cast<float>(i % 10);
            means[3 * i + 2] = radius * std::cos(azimuth) - 3.0f;
            scales[3 * i] = -2.0f - 0.2f * static_cast<float>(i % 3);
            scales[3 * i + 1] = -2.4f + 0.25f * static_cast<float>(i % 4);
            scales[3 * i + 2] = -2.2f;
            rotations[4 * i] = 1.0f;
            rotations[4 * i + 1] = 0.4f * std::sin(f);
            rotations[4 * i + 2] = 0.3f * std::cos(1.7f * f);
            rotations[4 * i + 3] = 0.35f * std::sin(0.6f * f);
            for (size_t ch = 0; ch < 3; ++ch)
                sh0[3 * i + ch] = 0.2f + 0.05f * static_cast<float>((i + ch) % 7);
            opacity[i] = -0.5f + 0.2f * static_cast<float>(i % 9);
        }
        SplatData model(0, Tensor::from_vector(means, {count, 3}, Device::CUDA),
                        Tensor::from_vector(sh0, {count, 1, 3}, Device::CUDA), Tensor::zeros({count, 0, 3}, Device::CUDA),
                        Tensor::from_vector(scales, {count, 3}, Device::CUDA),
                        Tensor::from_vector(rotations, {count, 4}, Device::CUDA),
                        Tensor::from_vector(opacity, {count}, Device::CUDA), 1.0f);
        constexpr size_t pixels = static_cast<size_t>(kWidth) * kHeight;
        for (const bool prism : {false, true}) {
            SCOPED_TRACE(prism);
            auto camera = gpu_camera(prism);
            const auto full = fastgs_render(camera, model, false, 1.0f);
            ASSERT_GT(alpha_sum(full), 100.0);
            for (const auto& tile : {std::array<int, 4>{0, 0, 48, 48}, std::array<int, 4>{48, 0, 48, 48},
                                     std::array<int, 4>{0, 48, 48, 32}, std::array<int, 4>{48, 48, 48, 32}}) {
                SCOPED_TRACE(::testing::Message() << tile[0] << ',' << tile[1]);
                const auto part = fastgs_render(camera, model, false, 1.0f, tile);
                const size_t tile_pixels = static_cast<size_t>(tile[2]) * tile[3];
                ASSERT_EQ(part.alpha.size(), tile_pixels);
                float alpha_error = 0.0f, image_error = 0.0f, depth_error = 0.0f;
                for (int y = 0; y < tile[3]; ++y) {
                    for (int x = 0; x < tile[2]; ++x) {
                        const size_t t = static_cast<size_t>(y) * tile[2] + x;
                        const size_t f = static_cast<size_t>(y + tile[1]) * kWidth + (x + tile[0]);
                        alpha_error = std::max(alpha_error, std::abs(part.alpha[t] - full.alpha[f]));
                        depth_error = std::max(depth_error, std::abs(part.depth[t] - full.depth[f]) /
                                                                std::max(1.0f, std::abs(full.depth[f])));
                        for (size_t ch = 0; ch < 3; ++ch)
                            image_error = std::max(image_error, std::abs(part.image[ch * tile_pixels + t] -
                                                                         full.image[ch * pixels + f]));
                    }
                }
                EXPECT_LT(alpha_error, 1e-4f);
                EXPECT_LT(image_error, 1e-4f);
                EXPECT_LT(depth_error, 1e-4f);
            }
        }
    }

    struct GenericPreprocess {
        const bool previous = fast_lfs::rasterization::force_generic_preprocess_for_testing();
        explicit GenericPreprocess(const bool force) {
            fast_lfs::rasterization::set_force_generic_preprocess_for_testing(force);
        }
        ~GenericPreprocess() { fast_lfs::rasterization::set_force_generic_preprocess_for_testing(previous); }
        GenericPreprocess(const GenericPreprocess&) = delete;
        GenericPreprocess& operator=(const GenericPreprocess&) = delete;
    };

    struct ShValueQuant {
        explicit ShValueQuant(const bool on) { sh_value::set_sh_value_quant_enabled_for_testing(on); }
        ~ShValueQuant() { sh_value::set_sh_value_quant_enabled_for_testing(std::nullopt); }
        ShValueQuant(const ShValueQuant&) = delete;
        ShValueQuant& operator=(const ShValueQuant&) = delete;
    };

    // SH3 splats on a ring around the world origin, anisotropic and rotated; every 32nd on the rear axis of the
    // unturned camera.
    SplatData ring_model(const size_t count) {
        constexpr size_t rest = 15;
        std::vector<float> means(3 * count), scales(3 * count), rotations(4 * count), sh0(3 * count),
            shN(3 * rest * count), opacity(count);
        for (size_t i = 0; i < count; ++i) {
            const float f = static_cast<float>(i);
            const float azimuth = static_cast<float>(-kPi + 2.0 * kPi * (f + 0.5) / static_cast<double>(count));
            const float radius = 2.0f + 0.15f * static_cast<float>(i % 5);
            means[3 * i] = i % 32 == 0 ? 0.0f : radius * std::sin(azimuth);
            means[3 * i + 1] = i % 32 == 0 ? 0.0f : -0.6f + 0.12f * static_cast<float>(i % 11);
            means[3 * i + 2] = i % 32 == 0 ? -radius : radius * std::cos(azimuth);
            scales[3 * i] = -2.0f - 0.2f * static_cast<float>(i % 3);
            scales[3 * i + 1] = -2.5f + 0.25f * static_cast<float>(i % 4);
            scales[3 * i + 2] = -2.3f + 0.15f * static_cast<float>(i % 2);
            rotations[4 * i] = 1.0f;
            rotations[4 * i + 1] = 0.4f * std::sin(f);
            rotations[4 * i + 2] = 0.3f * std::cos(1.7f * f);
            rotations[4 * i + 3] = 0.35f * std::sin(0.6f * f);
            for (size_t ch = 0; ch < 3; ++ch)
                sh0[3 * i + ch] = 0.2f + 0.05f * static_cast<float>((i + ch) % 7);
            for (size_t k = 0; k < 3 * rest; ++k)
                shN[3 * rest * i + k] = 0.04f * std::sin(0.37f * f + 0.91f * static_cast<float>(k));
            opacity[i] = -0.6f + 0.2f * static_cast<float>(i % 9);
        }
        return SplatData(3, Tensor::from_vector(means, {count, 3}, Device::CUDA),
                         Tensor::from_vector(sh0, {count, 1, 3}, Device::CUDA),
                         Tensor::from_vector(shN, {count, rest, 3}, Device::CUDA),
                         Tensor::from_vector(scales, {count, 3}, Device::CUDA),
                         Tensor::from_vector(rotations, {count, 4}, Device::CUDA),
                         Tensor::from_vector(opacity, {count}, Device::CUDA), 1.0f);
    }

    TEST(FastGSNativeRender, MultistepMrnfSparseBackwardMatchesDense) {
        constexpr size_t count = 384;
        constexpr int steps = 4;
        constexpr float yaw_step = 0.5f;
        constexpr size_t pixels = static_cast<size_t>(kWidth) * kHeight;
        std::vector<Tensor> grad_images;
        for (int step = 0; step < steps; ++step) {
            std::vector<float> values(3 * pixels);
            for (size_t i = 0; i < values.size(); ++i)
                values[i] = 0.02f * std::sin(static_cast<float>(i) * 0.17f + static_cast<float>(step));
            grad_images.push_back(
                Tensor::from_vector(values, {3, static_cast<size_t>(kHeight), static_cast<size_t>(kWidth)}, Device::CUDA));
        }
        std::vector<float> error_values(pixels);
        for (size_t i = 0; i < pixels; ++i)
            error_values[i] = 0.5f + 0.4f * std::cos(static_cast<float>(i) * 0.11f);
        const Tensor error_map =
            Tensor::from_vector(error_values, {static_cast<size_t>(kHeight), static_cast<size_t>(kWidth)}, Device::CUDA);
        const auto initial = ring_model(count);
        const auto initial_means = initial.means().cpu().to_vector();
        const auto initial_opacity = initial.opacity_raw().cpu().to_vector();

        struct Run {
            std::vector<std::vector<float>> rendered;
            std::vector<std::vector<float>> fields; // means, scales, rotations, opacity, sh0, shN
            std::vector<float> peak, retire_key, densification;
            int sparse_steps = 0;
        };
        for (const bool prism : {false, true}) {
            for (const bool mip : {false, true}) {
                for (const bool q16 : {false, true}) {
                    SCOPED_TRACE(::testing::Message() << "prism=" << prism << " mip=" << mip << " q16=" << q16);
                    const auto run = [&](const bool dense) {
                        const GenericPreprocess mode(dense);
                        const ShValueQuant quant(q16);
                        SplatData model = ring_model(count);
                        if (q16 && !sh_value::apply_shN_value_quant(model))
                            throw std::runtime_error("SH value quantization did not apply");
                        model._densification_info = Tensor::zeros({2, count}, Device::CUDA);
                        // eps = 1 keeps Adam steps proportional to the gradient, so parity compares gradient values
                        // rather than their signs.
                        AdamOptimizer opt(model, AdamConfig{.lr = 1.0f, .beta1 = 0.9, .beta2 = 0.999, .eps = 1.0, .sh_warmup = false});
                        opt.allocate_gradients();
                        Tensor rendered_count = Tensor::zeros({count}, Device::CUDA);
                        Tensor peak = Tensor::zeros({count}, Device::CUDA);
                        auto bg = Tensor::full({3}, 0.1f, Device::CUDA);
                        Run result;
                        for (int step = 0; step < steps; ++step) {
                            auto camera = posed_camera(prism, yaw_step * static_cast<float>(step));
                            rendered_count.fill_(0.0f);
                            auto forward = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, mip, {}, false, false);
                            if (!forward)
                                throw std::runtime_error(lfs::format_for_developer(forward.error()));
                            FastGSFusedExtraGradients extra;
                            extra.reg_rendered_only = true;
                            extra.rendered_count = rendered_count.ptr<float>();
                            extra.blend_peak = peak.ptr<float>();
                            bool sparse_backward = false;
                            extra.post_backward_hook = {
                                .fn = [](void* user, const unsigned int*, size_t, const bool used_sparse_backward,
                                         cudaStream_t) { *static_cast<bool*>(user) = used_sparse_backward; },
                                .user = &sparse_backward};
                            fast_rasterize_backward(forward->second, grad_images[step], model, opt, {}, error_map,
                                                    DensificationType::MRNF, step + 1, extra, {}, {}, false);
                            result.sparse_steps += sparse_backward;
                            // MRNF's rendered-only opacity decay: rows this view did not render keep their opacity.
                            mrnf_strategy::launch_mrnf_decay(model.opacity_raw().ptr<float>(),
                                                             model.scaling_raw().ptr<float>(), nullptr, 0, 0.02f, 0.0f,
                                                             static_cast<float>(step) / 8.0f, count, nullptr,
                                                             rendered_count.ptr<float>());
                            if (cudaDeviceSynchronize() != cudaSuccess)
                                throw std::runtime_error("cudaDeviceSynchronize failed");
                            result.rendered.push_back(rendered_count.cpu().to_vector());
                        }
                        fast_rasterize_flush_lazy_adam(model, opt, steps);
                        auto retire_key = Tensor::empty({count}, Device::CUDA);
                        mrnf_strategy::launch_mrnf_retire_key(peak.ptr<float>(), model.opacity_raw().ptr<float>(), 0.01f,
                                                              count, retire_key.ptr<float>());
                        if (cudaDeviceSynchronize() != cudaSuccess)
                            throw std::runtime_error("cudaDeviceSynchronize failed");
                        result.fields = {model.means().cpu().to_vector(), model.scaling_raw().cpu().to_vector(),
                                         model.rotation_raw().cpu().to_vector(), model.opacity_raw().cpu().to_vector(),
                                         model.sh0().cpu().to_vector(), model.shN_canonical_cpu().to_vector()};
                        result.peak = peak.cpu().to_vector();
                        result.retire_key = retire_key.cpu().to_vector();
                        result.densification = model._densification_info.cpu().to_vector();
                        return result;
                    };
                    const auto sparse = run(false);
                    const auto dense = run(true);
                    ASSERT_EQ(sparse.sparse_steps, steps) << "the sparse geometry backward did not run";
                    ASSERT_EQ(dense.sparse_steps, 0);

                    int entered = 0, left = 0, never = 0, dead = 0;
                    for (int step = 0; step < steps; ++step)
                        EXPECT_EQ(sparse.rendered[step], dense.rendered[step]) << "step " << step;
                    for (size_t i = 0; i < count; ++i) {
                        const bool first = sparse.rendered.front()[i] > 0.0f, last = sparse.rendered.back()[i] > 0.0f;
                        entered += !first && last;
                        left += first && !last;
                        if (i % 32 == 0) {
                            EXPECT_FALSE(first) << "a splat on the rear axis rendered";
                        }
                        const bool any = std::ranges::any_of(sparse.rendered, [&](const auto& r) { return r[i] > 0.0f; });
                        if (!any) {
                            ++never;
                            for (size_t c = 0; c < 3; ++c)
                                EXPECT_EQ(sparse.fields[0][3 * i + c], initial_means[3 * i + c]) << i;
                            EXPECT_EQ(sparse.fields[3][i], initial_opacity[i]) << i;
                            EXPECT_EQ(dense.fields[3][i], initial_opacity[i]) << i;
                        } else {
                            EXPECT_NE(sparse.fields[3][i], initial_opacity[i]) << i;
                            dead += sparse.peak[i] < 0.01f;
                        }
                    }
                    EXPECT_GT(entered, 5);
                    EXPECT_GT(left, 5);
                    EXPECT_GT(never, 5);
                    for (size_t field = 0; field < sparse.fields.size(); ++field) {
                        ASSERT_EQ(sparse.fields[field].size(), dense.fields[field].size()) << "field " << field;
                        for (size_t k = 0; k < sparse.fields[field].size(); ++k)
                            EXPECT_NEAR(sparse.fields[field][k], dense.fields[field][k],
                                        2e-4f * std::max(1.0f, std::abs(dense.fields[field][k])))
                                << "field " << field << " value " << k;
                    }
                    for (size_t i = 0; i < count; ++i) {
                        EXPECT_NEAR(sparse.peak[i], dense.peak[i], 1e-6f) << i;
                        EXPECT_NEAR(sparse.retire_key[i], dense.retire_key[i], 1e-5f) << i;
                    }
                    ASSERT_EQ(sparse.densification.size(), dense.densification.size());
                    for (size_t i = 0; i < sparse.densification.size(); ++i)
                        EXPECT_NEAR(sparse.densification[i], dense.densification[i],
                                    5e-6f * std::max(1.0f, std::abs(dense.densification[i])))
                            << i;
                    RecordProperty(std::format("dead_rendered_rows_{}_{}_{}", prism, mip, q16), dead);
                }
            }
        }
    }

} // namespace
