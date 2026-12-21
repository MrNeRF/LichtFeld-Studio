/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "backward.h"
#include "core/camera.hpp"
#include "core/camera_distortion_layout.hpp"
#include "core/distortion_model.hpp"
#include "core/native_lens.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "lfs/training/sh_value_codec.hpp"
#include "lfs/training/sh_value_storage.hpp"
#include "native_projection.cuh"
#include "training/kernels/depth_loss.hpp"
#include "training/kernels/mrnf_kernels.hpp"
#include "training/kernels/multiview.hpp"
#include "training/kernels/parent_projection.cuh"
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
#include <limits>
#include <numbers>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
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

    NativeLens make_lens(const bool prism, const float domain_limit = 2.6f) {
        NativeLens lens;
        lens.kind = ProjectionKind::Fisheye;
        std::array<float, 12> packed{};
        lens.num_distortion = packCameraDistortion(
            prism ? CameraModelType::THIN_PRISM_FISHEYE : CameraModelType::FISHEYE,
            std::span<const float>(kRadial), prism ? std::span<const float>(kPrism) : std::span<const float>(),
            std::span<float, 12>(packed));
        std::copy(packed.begin(), packed.end(), lens.distortion);
        lens.domain_limit = domain_limit;
        lens.has_prism_or_tangential = prism;
        return lens;
    }

    Tensor coefficient_tensor(const std::vector<float>& values) {
        return values.empty() ? Tensor{} : Tensor::from_vector(values, {values.size()}, Device::CPU);
    }

    Camera make_camera(const CameraModelType model, std::vector<float> radial, std::vector<float> tangential,
                       const float fx, const float fy, const float cx, const float cy, const int width,
                       const int height, const Device device = Device::CPU) {
        auto translation = Tensor::zeros({3}, Device::CPU);
        translation.ptr<float>()[2] = 3.0f;
        return Camera(Tensor::eye(3, device), translation.to(device), fx, fy, cx, cy, coefficient_tensor(radial),
                      coefficient_tensor(tangential), model, "native_lens", "", std::filesystem::path{}, width, height,
                      0);
    }

    // A pinhole whose radial coefficients come as a 1x2 matrix rather than a vector.
    Camera matrix_coefficient_camera() {
        return Camera(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 50, 50, 50, 50,
                      Tensor::from_vector(std::vector<float>{0.01f, 0.02f}, {1, 2}, Device::CPU), Tensor{},
                      CameraModelType::PINHOLE, "native_lens", "", std::filesystem::path{}, 100, 100, 0);
    }

    std::vector<float> radial_coefficients() { return {kRadial.begin(), kRadial.end()}; }
    std::vector<float> prism_coefficients() { return {kPrism.begin(), kPrism.end()}; }

    // COLMAP pinhole lenses as cameras store them, radial k1.. and tangential p1 p2, with the edge cases of their
    // fold solve: a slope zero, a denominator pole and an azimuthal tangential fold.
    struct OpenCvModel {
        const char* name;
        std::vector<float> radial, tangential;
    };
    const std::array<OpenCvModel, 8> kOpenCvModels = {{
        {"SIMPLE_RADIAL", {-0.08f}, {}},
        {"RADIAL", {-0.12f, 0.03f}, {}},
        {"OPENCV", {-0.28f, 0.07f}, {0.0012f, -0.0009f}},
        {"FULL_OPENCV", {0.31f, -0.06f, 0.004f, 0.27f, -0.03f, 0.002f}, {0.0011f, 0.0017f}},
        {"strong barrel", {-0.45f}, {}},
        {"strong pincushion", {0.5f, 0.2f}, {}},
        {"negative-denominator pole", {0.0f, 0.0f, 0.0f, -0.5f, 0.0f, 0.0f}, {}},
        {"tangential fold", {0.05f}, {0.25f, -0.15f}},
    }};
    const OpenCvModel& kFullOpenCv = kOpenCvModels[3];

    NativeLens perspective_lens(const OpenCvModel& model) {
        return resolve_fastgs_lens(make_camera(CameraModelType::PINHOLE, model.radial, model.tangential,
                                               static_cast<float>(kFx), static_cast<float>(kFy),
                                               static_cast<float>(kCx), static_cast<float>(kCy), 3000, 3000))
            .value();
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

    // Largest central-difference error of the projection Jacobian at a valid point, relative to its largest entry.
    double jacobian_error(const NativeLens& lens, const std::array<double, 3>& point) {
        const auto p = project(lens, point);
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
        return error / scale;
    }

    // Largest central-difference error of the VJP of loss() at a valid point, relative to its largest gradient.
    double vjp_error(const NativeLens& lens, const std::array<double, 3>& point) {
        const auto p = project(lens, point);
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
        native::project_vjp<double>(lens, p, kFx, kFy, kGradMean[0], kGradMean[1], grad_j, kGradDepth, grad[0],
                                    grad[1], grad[2]);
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
        return error / scale;
    }

    TEST(FastGSNativeProjection, JacobianMatchesCentralDifferences) {
        for (const bool prism : {false, true}) {
            const auto lens = make_lens(prism);
            for (const auto& [name, point] : kPoints) {
                SCOPED_TRACE(::testing::Message() << name << " prism=" << prism);
                ASSERT_TRUE(project(lens, point).valid);
                EXPECT_LT(jacobian_error(lens, point), 1e-6);
            }
        }
    }

    TEST(FastGSNativeProjection, CovarianceToMeanVjpMatchesCentralDifferences) {
        for (const bool prism : {false, true}) {
            const auto lens = make_lens(prism);
            for (const auto& [name, point] : kPoints) {
                SCOPED_TRACE(::testing::Message() << name << " prism=" << prism);
                ASSERT_TRUE(project(lens, point).valid);
                EXPECT_LT(vjp_error(lens, point), 1e-6);
            }
        }
    }

    TEST(FastGSNativeProjection, AxisReducesToPinholeWithMixedHessian) {
        std::vector<NativeLens> lenses = {make_lens(false), make_lens(true)};
        for (const auto& model : kOpenCvModels)
            lenses.push_back(perspective_lens(model));
        for (const auto& lens : lenses) {
            SCOPED_TRACE(::testing::Message() << "kind " << static_cast<int>(lens.kind) << " k1 " << lens.distortion[0]);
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
        folding.domain_limit = 3.0f;
        folding.distortion[0] = -0.5f; // radial slope 1 - 1.5 theta^2 turns at 0.816 rad
        expect_rejected(project(folding, {std::sin(1.0), 0.0, std::cos(1.0)}));
        EXPECT_TRUE(project(folding, {std::sin(0.7), 0.0, std::cos(0.7)}).valid);

        NativeLens prism_fold;
        prism_fold.kind = ProjectionKind::Fisheye;
        prism_fold.domain_limit = 3.0f;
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
        lens.domain_limit = 3.0f;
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
        equidistant.domain_limit = 3.0f;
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
        float grad_j_f[6];
        std::ranges::transform(kGradJ, grad_j_f, [](const double v) { return static_cast<float>(v); });
        for (const auto& lens : {make_lens(true), perspective_lens(kFullOpenCv)})
            for (const double distance : {1.0, 1e3, 1e6, 1e9}) {
                SCOPED_TRACE(::testing::Message() << "kind " << static_cast<int>(lens.kind) << " distance " << distance);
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

    TEST(FastGSNativeLens, PreparedUndistortionRendersAsPinhole) {
        for (const auto& [model, radial, tangential] :
             {std::tuple{CameraModelType::FISHEYE, radial_coefficients(), std::vector<float>{}},
              std::tuple{CameraModelType::PINHOLE, kFullOpenCv.radial, kFullOpenCv.tangential}}) {
            SCOPED_TRACE(static_cast<int>(model));
            auto camera = make_camera(model, radial, tangential, 24.0f, 22.0f, 16.0f, 12.0f, 32, 24);
            ASSERT_TRUE(renders_through_calibrated_lens(camera));
            UndistortParams params{};
            params.src_fx = params.dst_fx = 24.0f;
            params.src_fy = params.dst_fy = 22.0f;
            params.src_cx = params.dst_cx = 16.0f;
            params.src_cy = params.dst_cy = 12.0f;
            params.src_width = params.dst_width = 32;
            params.src_height = params.dst_height = 24;
            params.model_type = model;
            camera.adopt_undistortion(params, Camera::UndistortDestination::Explicit);
            camera.prepare_undistortion();
            ASSERT_TRUE(camera.is_undistort_prepared());
            EXPECT_FALSE(renders_through_calibrated_lens(camera));
            const auto lens = resolve_fastgs_lens(camera);
            ASSERT_TRUE(lens.has_value());
            EXPECT_EQ(lens->kind, ProjectionKind::Pinhole);
        }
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
        EXPECT_GT(fisheye->domain_limit, 0.0f);
        EXPECT_LE(fisheye->domain_limit, static_cast<float>(fisheye_radial_limit(fisheye->distortion)));

        const auto prism = resolve_fastgs_lens(make_camera(CameraModelType::THIN_PRISM_FISHEYE, radial_coefficients(),
                                                           prism_coefficients(), 1010.5f, 1007.25f, 1495.0f, 1531.5f,
                                                           3000, 3000));
        ASSERT_TRUE(prism.has_value());
        EXPECT_TRUE(prism->has_prism_or_tangential);
        EXPECT_EQ(prism->distortion[4], kPrism[0]);
        EXPECT_EQ(prism->distortion[5], kPrism[1]);
        EXPECT_EQ(prism->distortion[6], kPrism[2]);
        EXPECT_EQ(prism->distortion[8], kPrism[3]);

        // Pinhole lenses take one layout whatever their coefficient counts: k1..k6 then p1 p2.
        for (const auto& model : kOpenCvModels) {
            SCOPED_TRACE(model.name);
            const auto lens = perspective_lens(model);
            EXPECT_EQ(lens.kind, ProjectionKind::DistortedPerspective);
            EXPECT_EQ(lens.num_distortion, 8);
            EXPECT_EQ(lens.has_prism_or_tangential, !model.tangential.empty());
            for (int i = 0; i < 6; ++i)
                EXPECT_EQ(lens.distortion[i], i < static_cast<int>(model.radial.size()) ? model.radial[i] : 0.0f) << i;
            for (int i = 0; i < 2; ++i)
                EXPECT_EQ(lens.distortion[6 + i], i < static_cast<int>(model.tangential.size()) ? model.tangential[i] : 0.0f)
                    << i;
            for (int i = 8; i < 12; ++i)
                EXPECT_EQ(lens.distortion[i], 0.0f) << i;
            EXPECT_GT(lens.domain_limit, 0.0f);
            EXPECT_LE(lens.domain_limit, static_cast<float>(perspective_radial_limit(lens.distortion, 100.0)));
        }
    }

    TEST(FastGSNativeLens, ResolvesOnlyCamerasItCanProject) {
        for (const auto& [radial, tangential] :
             {std::pair{std::vector<float>{}, std::vector<float>{}},
              std::pair{std::vector<float>{0.0f}, std::vector<float>{}},
              std::pair{std::vector<float>{0.0f, 0.0f}, std::vector<float>{0.0f, 0.0f}},
              std::pair{std::vector<float>(6, 0.0f), std::vector<float>{0.0f, 0.0f}}}) {
            const auto pinhole = resolve_fastgs_lens(
                make_camera(CameraModelType::PINHOLE, radial, tangential, 50.0f, 50.0f, 50.0f, 50.0f, 100, 100));
            ASSERT_TRUE(pinhole.has_value());
            EXPECT_EQ(pinhole->kind, ProjectionKind::Pinhole);
        }
        for (const auto& [radial, tangential] :
             {std::pair{std::vector<float>{0.01f}, std::vector<float>{}},
              std::pair{std::vector<float>{}, std::vector<float>{0.0f, 0.001f}},
              std::pair{std::vector<float>{0.01f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, std::vector<float>{0.001f, 0.0f}}}) {
            const auto distorted = resolve_fastgs_lens(
                make_camera(CameraModelType::PINHOLE, radial, tangential, 50.0f, 50.0f, 50.0f, 50.0f, 100, 100));
            ASSERT_TRUE(distorted.has_value());
            EXPECT_EQ(distorted->kind, ProjectionKind::DistortedPerspective);
        }
        const auto rejected = [](const Camera& camera, const std::string_view reason) {
            const auto lens = resolve_fastgs_lens(camera);
            ASSERT_FALSE(lens.has_value());
            EXPECT_EQ(lens.error().code(), lfs::ErrorCode::InvalidArgument);
            EXPECT_NE(lens.error().user_message().find(reason), std::string::npos) << lens.error().user_message();
        };
        // OpenCV has no four- or five-coefficient radial lens and p1 p2 come as a pair, as undistortion takes them;
        // coefficients come as float vectors.
        constexpr std::string_view opencv = "k1 k2 k3 or k1..k6 and none or both of p1 p2";
        rejected(make_camera(CameraModelType::PINHOLE, {0.01f, 0.0f, 0.0f, 0.001f}, {}, 50, 50, 50, 50, 100, 100), opencv);
        rejected(make_camera(CameraModelType::PINHOLE, std::vector<float>(5, 0.01f), {}, 50, 50, 50, 50, 100, 100), opencv);
        rejected(make_camera(CameraModelType::PINHOLE, {}, {0.001f, 0.0f, 0.001f}, 50, 50, 50, 50, 100, 100), opencv);
        rejected(make_camera(CameraModelType::PINHOLE, {0.01f}, {0.001f}, 50, 50, 50, 50, 100, 100), opencv);
        // All zero is a plain pinhole only in a layout undistortion takes.
        for (const auto& [radial, tangential] :
             {std::pair{std::vector<float>(5, 0.0f), std::vector<float>(3, 0.0f)},
              std::pair{std::vector<float>{}, std::vector<float>{0.0f}},
              std::pair{std::vector<float>(4, 0.0f), std::vector<float>{}}})
            rejected(make_camera(CameraModelType::PINHOLE, radial, tangential, 50, 50, 50, 50, 100, 100), opencv);
        rejected(matrix_coefficient_camera(), opencv);
        rejected(make_camera(CameraModelType::PINHOLE, {std::nanf("")}, {}, 50, 50, 50, 50, 100, 100), "not finite");
        // A plain pinhole is checked as a lens is: finite positive focal lengths, a finite principal point, an image.
        constexpr std::string_view intrinsics = "finite positive focal lengths";
        rejected(make_camera(CameraModelType::PINHOLE, {}, {}, -50, 50, 50, 50, 100, 100), intrinsics);
        rejected(make_camera(CameraModelType::PINHOLE, {0.0f, 0.0f}, {}, 50, 0, 50, 50, 100, 100), intrinsics);
        rejected(make_camera(CameraModelType::PINHOLE, {}, {}, 50, 50, std::nanf(""), 50, 100, 100), intrinsics);
        rejected(make_camera(CameraModelType::PINHOLE, {}, {}, 50, 50, 50, 50, 100, 0), intrinsics);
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
            EXPECT_LE(open->domain_limit, 0.999 * kPi);
            EXPECT_NEAR(open->domain_limit, 0.999 * kPi, 1e-6);

            // theta (1 - 0.25 theta^2) turns at 1 / sqrt(0.75).
            const auto fold = resolve_fastgs_lens(
                make_camera(CameraModelType::FISHEYE, {-0.25f}, {}, 10.0f, 10.0f, 50.0f, 50.0f, size, size));
            ASSERT_TRUE(fold.has_value());
            EXPECT_NEAR(fold->domain_limit, 1.0 / std::sqrt(0.75), 1e-6);
            EXPECT_LT(fold->domain_limit, 1.0 / std::sqrt(0.75));
        }

        // sx1 = sy1 = -0.3 gives det J_D = 1 - 0.6 (u + v), which folds first on the sampled azimuths 44 and 46
        // degrees, at 1 / (0.6 (cos 44 + sin 44)). Each azimuth is tested up to the fold found so far, so the sample
        // past it cannot hide this one.
        const auto prism = resolve_fastgs_lens(make_camera(CameraModelType::THIN_PRISM_FISHEYE, {},
                                                           {0.0f, 0.0f, -0.3f, -0.3f}, 50.0f, 50.0f, 50.0f, 50.0f,
                                                           100, 100));
        ASSERT_TRUE(prism.has_value());
        const double sampled = 1.0 / (0.6 * (std::cos(kPi * 44.0 / 180.0) + std::sin(kPi * 44.0 / 180.0)));
        EXPECT_LE(prism->domain_limit, sampled);
        EXPECT_NEAR(prism->domain_limit, sampled, 1e-6);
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
        EXPECT_LE(lens->domain_limit, limit);
        EXPECT_NEAR(lens->domain_limit, limit, 1e-6);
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
        EXPECT_LE(lens->domain_limit, limit);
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

    TEST(FastGSNativeLens, UndistortionSupportsTheLensesUndistortTakes) {
        const auto supports = [](const CameraModelType model, const std::vector<float>& radial,
                                 const std::vector<float>& tangential, const float fx = 50.0f, const int height = 100) {
            return undistortion_supports(make_camera(model, radial, tangential, fx, 50, 50, 50, 100, height));
        };
        EXPECT_TRUE(supports(CameraModelType::PINHOLE, kOpenCvModels[2].radial, kOpenCvModels[2].tangential));
        EXPECT_TRUE(supports(CameraModelType::PINHOLE, kFullOpenCv.radial, kFullOpenCv.tangential));
        EXPECT_TRUE(supports(CameraModelType::FISHEYE, radial_coefficients(), {}));
        EXPECT_TRUE(supports(CameraModelType::THIN_PRISM_FISHEYE, radial_coefficients(), prism_coefficients()));
        EXPECT_TRUE(supports(CameraModelType::EQUIRECTANGULAR, {}, {}));
        EXPECT_FALSE(supports(CameraModelType::ORTHO, {}, {}));
        // Layouts undistortion rejects, non-vector or non-finite coefficients and intrinsics it cannot crop.
        EXPECT_FALSE(supports(CameraModelType::PINHOLE, {0.01f, 0.0f, 0.0f, 0.001f}, {}));
        EXPECT_FALSE(supports(CameraModelType::PINHOLE, {0.01f}, {0.001f}));
        EXPECT_FALSE(supports(CameraModelType::FISHEYE, radial_coefficients(), {0.001f, 0.0f}));
        EXPECT_FALSE(undistortion_supports(matrix_coefficient_camera()));
        EXPECT_FALSE(supports(CameraModelType::PINHOLE, {std::nanf("")}, {}));
        EXPECT_FALSE(supports(CameraModelType::PINHOLE, {0.01f}, {}, -50.0f));
        EXPECT_FALSE(supports(CameraModelType::FISHEYE, radial_coefficients(), {}, 50.0f, 0));
    }

    // Points of a perspective lens on the plane z = 1.7 at radius r of (x / z, y / z): on the axis, a hair off it,
    // near it and at 15, 45 and 85 percent of its domain, at most r = 3.
    std::vector<std::array<double, 3>> perspective_points(const NativeLens& lens) {
        constexpr double z = 1.7;
        const double reach = std::min(static_cast<double>(lens.domain_limit), 3.0);
        const std::array<std::array<double, 2>, 6> spots = {
            {{0.0, 0.0}, {1e-9, 1.1}, {0.03, 2.0}, {0.15 * reach, 0.4}, {0.45 * reach, 2.3}, {0.85 * reach, 4.1}}};
        std::vector<std::array<double, 3>> points;
        for (const auto& [r, azimuth] : spots)
            points.push_back({r * std::cos(azimuth) * z, r * std::sin(azimuth) * z, z});
        return points;
    }

    TEST(FastGSNativePerspective, ProjectsThroughTheOpenCvLensWithExactDerivatives) {
        for (const auto& model : kOpenCvModels) {
            const auto lens = perspective_lens(model);
            double k[8];
            std::copy_n(lens.distortion, 8, k);
            for (const auto& point : perspective_points(lens)) {
                SCOPED_TRACE(::testing::Message() << model.name << " at " << point[0] << ',' << point[1]);
                const auto p = project(lens, point);
                ASSERT_TRUE(p.valid);
                EXPECT_EQ(p.depth, point[2]); // camera z, as a pinhole sorts and renders depth
                double dx, dy;
                lfs::core::detail::apply_distortion_pinhole(point[0] / point[2], point[1] / point[2], k, 8, dx, dy);
                EXPECT_NEAR(p.mean_x, kCx + kFx * dx, 1e-9 * kFx * (1.0 + std::abs(dx)));
                EXPECT_NEAR(p.mean_y, kCy + kFy * dy, 1e-9 * kFy * (1.0 + std::abs(dy)));
                EXPECT_LT(jacobian_error(lens, point), 1e-6);
                EXPECT_LT(vjp_error(lens, point), 1e-6);
            }
        }
    }

    // The quantities whose positivity keeps a perspective lens unfolded at s = r^2 along the radius: the denominator
    // Q, the numerator N and the radial slope h + 2 s h'. Their smallest, so it is positive where all are.
    double unfolding_margin(const float* coefficients, const double s) {
        double k[8] = {};
        std::copy_n(coefficients, 6, k);
        double h, dh, ddh;
        const double q = lfs::core::detail::opencv_radial(k, s, h, dh, ddh);
        return std::min({q, h * q, h + 2.0 * s * dh});
    }

    // det J_D of an OpenCV pinhole lens at radius r of (x / z, y / z) and azimuth phi, by its generic Jacobian.
    double lens_determinant(const double* k, const double r, const double phi) {
        double x, y, xx, xy, yy;
        lfs::core::detail::opencv_lens(k, r * std::cos(phi), r * std::sin(phi), x, y, xx, xy, yy);
        return xx * yy - xy * xy;
    }

    // The polar form perspective_lens_limit solves: with A = h + 2 s h', B = h, P = hypot(p1, p2) and
    // c = cos(phi - atan2(p1, p2)), det J_D = A B - 4 r^2 P^2 + 2 r P (A + 3 B) c + 16 r^2 P^2 c^2, a parabola in c
    // whose smallest value over all azimuths is at its vertex clamped to [-1, 1].
    struct PolarDeterminant {
        double a, b, rp, psi;
        double at(const double c) const {
            return a * b - 4.0 * rp * rp + 2.0 * rp * (a + 3.0 * b) * c + 16.0 * rp * rp * c * c;
        }
        double worst_c() const { return rp > 0.0 ? std::clamp(-(a + 3.0 * b) / (16.0 * rp), -1.0, 1.0) : -1.0; }
        double worst_azimuth() const { return psi + std::acos(worst_c()); }
        double minimum() const { return at(worst_c()); }
    };

    PolarDeterminant polar_determinant(const double* k, const double r) {
        double h, dh, ddh;
        lfs::core::detail::opencv_radial(k, r * r, h, dh, ddh);
        return {h + 2.0 * r * r * dh, h, r * std::hypot(k[6], k[7]), std::atan2(k[6], k[7])};
    }

    TEST(FastGSNativePerspective, LimitIsTheFirstLensFold) {
        const auto limit = [](const OpenCvModel& model) {
            return static_cast<double>(perspective_lens(model).domain_limit);
        };
        // The radial slope 1 + 3 k1 r^2 of a one-coefficient lens turns at r = 1 / sqrt(-3 k1).
        for (const auto* model : {&kOpenCvModels[0], &kOpenCvModels[4]}) {
            const double turn = 1.0 / std::sqrt(-3.0 * static_cast<double>(model->radial[0]));
            EXPECT_LE(limit(*model), turn) << model->name;
            EXPECT_NEAR(limit(*model), turn, 1e-6 * turn) << model->name;
        }
        // The denominator 1 - 0.5 r^2 reaches its pole at r = sqrt 2.
        EXPECT_LE(limit(kOpenCvModels[6]), std::sqrt(2.0));
        EXPECT_NEAR(limit(kOpenCvModels[6]), std::sqrt(2.0), 1e-6);
        // Lenses that never fold stop at tan(89.4 degrees).
        for (const auto* model : {&kOpenCvModels[1], &kOpenCvModels[2], &kOpenCvModels[3], &kOpenCvModels[5]})
            EXPECT_EQ(limit(*model), 100.0) << model->name;

        // Every lens stays unfolded below its limit and folds just past it unless the cap stopped it; tangential
        // terms can fold it first, where det J_D at its worst azimuth is positive below the limit and turns at it.
        for (const auto& model : kOpenCvModels) {
            SCOPED_TRACE(model.name);
            const auto lens = perspective_lens(model);
            const double radial = perspective_radial_limit(lens.distortion, 100.0);
            const double fold = lens.domain_limit;
            EXPECT_LE(fold, radial);
            for (int i = 1; i <= 100000; ++i) {
                const double r = radial * i / 100001.0;
                ASSERT_GT(unfolding_margin(lens.distortion, r * r), 0.0) << "r = " << r;
            }
            if (radial < 100.0) {
                EXPECT_LT(unfolding_margin(lens.distortion, radial * radial * (1.0 + 1e-6)), 1e-5);
            }
            if (!lens.has_prism_or_tangential)
                continue;
            double k[8];
            std::copy_n(lens.distortion, 8, k);
            for (int i = 1; i <= 20000; ++i) {
                const double r = fold * i / 20001.0;
                const auto polar = polar_determinant(k, r);
                ASSERT_GT(polar.minimum(), 0.0) << "r = " << r;
                ASSERT_GT(lens_determinant(k, r, polar.worst_azimuth()), 0.0) << "r = " << r;
            }
            if (fold < radial * (1.0 - 1e-9)) {
                const double r = fold * (1.0 + 1e-6);
                EXPECT_LT(lens_determinant(k, r, polar_determinant(k, r).worst_azimuth()), 1e-5);
            }
        }
    }

    TEST(FastGSNativePerspective, PolarDeterminantIsTheLensJacobian) {
        std::mt19937_64 rng(20261221);
        const auto uniform = [&rng](const double bound) {
            return std::uniform_real_distribution<double>(-bound, bound)(rng);
        };
        int compared = 0;
        double worst = 0.0;
        for (int i = 0; i < 10000; ++i) {
            const double k[8] = {uniform(0.5), uniform(0.2), uniform(0.05), uniform(0.5),
                                 uniform(0.2), uniform(0.05), uniform(0.3), uniform(0.3)};
            const double r = 1.0 + uniform(1.0), phi = kPi * (1.0 + uniform(1.0));
            double h, dh, ddh;
            if (!(lfs::core::detail::opencv_radial(k, r * r, h, dh, ddh) > 0.05))
                continue; // near a pole of h either form is ill conditioned
            const auto polar = polar_determinant(k, r);
            const double c = std::cos(phi - polar.psi);
            double x, y, xx, xy, yy;
            lfs::core::detail::opencv_lens(k, r * std::cos(phi), r * std::sin(phi), x, y, xx, xy, yy);
            const double scale = std::max({std::abs(polar.a * polar.b) + 4.0 * polar.rp * polar.rp +
                                               std::abs(2.0 * polar.rp * (polar.a + 3.0 * polar.b) * c) +
                                               16.0 * polar.rp * polar.rp * c * c,
                                           std::abs(xx * yy) + xy * xy, 1.0});
            worst = std::max(worst, std::abs(polar.at(c) - (xx * yy - xy * xy)) / scale);
            ++compared;
        }
        EXPECT_GT(compared, 9000);
        EXPECT_LT(worst, 1e-13);
    }

    TEST(FastGSNativePerspective, TangentialFoldIsExactAtEveryAzimuth) {
        const auto lens_of = [](std::vector<float> radial, std::vector<float> tangential) {
            return perspective_lens({"", std::move(radial), std::move(tangential)});
        };

        // Along +x, det J_D = (1 + 3 k1 r^2 - 6 |p2| r)(1 + k1 r^2 - 2 |p2| r): its first factor is negative only
        // between r = 1.00897 and 1.01124, a band a sampled grid steps over. Past it det J_D is positive again, so
        // only the limit keeps r = 1.1 out.
        {
            const auto lens = lens_of({0.3266996f}, {0.0f, -0.33f});
            const long double a = 3.0L * 0.3266996f, b = 6.0L * 0.33f;
            const double root = static_cast<double>((b - std::sqrt(b * b - 4.0L * a)) / (2.0L * a));
            EXPECT_LE(lens.domain_limit, 1.00896868);
            EXPECT_LE(lens.domain_limit, root);
            EXPECT_GT(lens.domain_limit, root * (1.0 - 1e-6));
            double k[8];
            std::copy_n(lens.distortion, 8, k);
            EXPECT_LT(lens_determinant(k, 1.01, 0.0), 0.0);
            EXPECT_GT(lens_determinant(k, 1.1, 0.0), 0.0);
            EXPECT_FALSE(project(lens, {1.1, 0.0, 1.0}).valid);
            EXPECT_FALSE(native::project<float>(lens, 500.0f, 500.0f, 500.0f, 500.0f, 1.1f, 0.0f, 1.0f).valid);
            EXPECT_TRUE(project(lens, {1.0, 0.0, 1.0}).valid);
        }

        // This lens first folds where the vertex of the parabola in c lies inside the azimuths, at c = -0.975; at
        // c = -1 det J_D stays positive far past it.
        {
            const auto lens = lens_of({3.25f, -1.5f, 0.375f}, {0.625f, 0.75f});
            double k[8];
            std::copy_n(lens.distortion, 8, k);
            const double fold = lens.domain_limit;
            EXPECT_LE(fold, 1.016299832786);
            EXPECT_NEAR(fold, 1.016299832786, 1e-6);
            const auto past = polar_determinant(k, fold * (1.0 + 1e-6));
            EXPECT_GT(past.worst_c(), -0.98);
            EXPECT_LT(lens_determinant(k, fold * (1.0 + 1e-6), past.worst_azimuth()), 0.0);
            EXPECT_GT(past.at(-1.0), 1e-3);
            for (int i = 1; i <= 20000; ++i)
                ASSERT_GT(polar_determinant(k, fold * i / 20001.0).minimum(), 0.0) << "r = " << fold * i / 20001.0;
        }

        // Without radial terms (1 - 6 r P)(1 - 2 r P) at c = -1 folds first at 1 / (6 P), or the cap stops it.
        for (const auto& [p1, p2] : {std::pair{0.25f, -0.15f}, std::pair{1.0f, 1.0f}, std::pair{-3.0f, 0.5f},
                                     std::pair{0.0f, 1e-4f}, std::pair{1e-7f, 0.0f}}) {
            SCOPED_TRACE(::testing::Message() << "p1 " << p1 << " p2 " << p2);
            const double fold = std::min(100.0, 1.0 / (6.0 * std::hypot(double{p1}, double{p2})));
            const auto lens = lens_of({}, {p1, p2});
            EXPECT_LE(lens.domain_limit, fold);
            EXPECT_NEAR(lens.domain_limit, fold, 1e-6 * fold);
        }

        // Random lenses with tangential terms up to 0.5: positive at the worst azimuth below the limit, turning at
        // the limit wherever the tangential fold comes before the radial one.
        std::mt19937_64 rng(1221);
        const auto uniform = [&rng](const double bound) {
            return static_cast<float>(std::uniform_real_distribution<double>(-bound, bound)(rng));
        };
        int tighter = 0;
        for (int i = 0; i < 300; ++i) {
            const float kf[8] = {uniform(0.5), uniform(0.2), uniform(0.05), uniform(0.4),
                                 uniform(0.1), uniform(0.02), uniform(0.5), uniform(0.5)};
            SCOPED_TRACE(::testing::Message() << "lens " << i);
            double k[8];
            std::copy_n(kf, 8, k);
            const double radial = perspective_radial_limit(kf, 100.0);
            const double fold = perspective_lens_limit(kf, 100.0);
            ASSERT_GT(fold, 0.0);
            ASSERT_LE(fold, radial);
            for (int j = 1; j < 2000; ++j) {
                const double r = fold * j / 2000.0;
                const auto polar = polar_determinant(k, r);
                ASSERT_GT(polar.minimum(), 0.0) << "r = " << r;
                ASSERT_GT(lens_determinant(k, r, polar.worst_azimuth()), 0.0) << "r = " << r;
            }
            if (fold < radial * (1.0 - 1e-9)) {
                ++tighter;
                const double r = fold * (1.0 + 1e-6);
                const auto at_fold = polar_determinant(k, fold);
                EXPECT_LT(lens_determinant(k, r, polar_determinant(k, r).worst_azimuth()),
                          1e-5 * (1.0 + std::abs(at_fold.a * at_fold.b)));
            }
        }
        EXPECT_GT(tighter, 150);
    }

    TEST(FastGSNativePerspective, RadialLimitIsTheFirstFoldOfAnyRationalLens) {
        constexpr int samples = 20000;
        int folding = 0;
        for (const float k1 : {-0.3f, -0.05f, 0.0f, 0.2f})
            for (const float k2 : {-0.04f, 0.0f, 0.03f})
                for (const float k3 : {-0.002f, 0.0f, 0.001f})
                    for (const float k4 : {-0.3f, 0.0f, 0.25f})
                        for (const float k5 : {-0.02f, 0.0f, 0.03f}) {
                            SCOPED_TRACE(::testing::Message() << k1 << ' ' << k2 << ' ' << k3 << ' ' << k4 << ' ' << k5);
                            const float k[6] = {k1, k2, k3, k4, k5, 0.5f * k3};
                            const double limit = perspective_radial_limit(k, 100.0);
                            ASSERT_GT(limit, 0.0);
                            ASSERT_LE(limit, 100.0);
                            for (int i = 1; i < samples; ++i) {
                                const double r = limit * i / samples;
                                ASSERT_GT(unfolding_margin(k, r * r), 0.0) << "unfolded below the limit at r = " << r;
                            }
                            if (limit < 100.0) {
                                ++folding;
                                EXPECT_LT(unfolding_margin(k, limit * limit * (1.0 + 1e-6)), 1e-5);
                            }
                        }
        EXPECT_GT(folding, 250);
    }

    TEST(FastGSNativePerspective, RejectsRaysItCannotProject) {
        const auto expect_rejected = [](const native::Projection<double>& p) {
            EXPECT_FALSE(p.valid);
            EXPECT_EQ(p.mean_x, kCx);
            EXPECT_EQ(p.mean_y, kCy);
            for (const double v : p.j)
                EXPECT_EQ(v, 0.0);
        };
        for (const auto& model : kOpenCvModels) {
            SCOPED_TRACE(model.name);
            const auto lens = perspective_lens(model);
            const double limit = lens.domain_limit;
            expect_rejected(project(lens, {0.1, 0.1, -1.0}));
            expect_rejected(project(lens, {0.1, 0.1, 0.0}));
            expect_rejected(project(lens, {1.0001 * limit, 0.0, 1.0}));
            EXPECT_TRUE(project(lens, {0.9 * std::min(limit, 3.0), 0.0, 1.0}).valid);
        }

        // Inside a domain wider than the lens: det J_D = (1 + 6 p2 a)(1 + 2 p2 a) at b = 0 is negative at a = -1.
        NativeLens tangential;
        tangential.kind = ProjectionKind::DistortedPerspective;
        tangential.num_distortion = 8;
        tangential.domain_limit = 3.0f;
        tangential.distortion[7] = 0.25f;
        tangential.has_prism_or_tangential = true;
        expect_rejected(project(tangential, {-1.0, 0.0, 1.0}));
        EXPECT_TRUE(project(tangential, {1.0, 0.0, 1.0}).valid);

        // k1 = 1e30 keeps the image point finite in float 1 mrad off the axis, but det J_D overflows. In double the
        // same ray projects.
        NativeLens steep;
        steep.kind = ProjectionKind::DistortedPerspective;
        steep.num_distortion = 8;
        steep.domain_limit = 3.0f;
        steep.distortion[0] = 1e30f;
        EXPECT_TRUE(native::project<double>(steep, 500.0, 500.0, 500.0, 500.0, 1e-3, 0.0, 1.0).valid);
        const auto p = native::project<float>(steep, 500.0f, 500.0f, 500.0f, 500.0f, 1e-3f, 0.0f, 1.0f);
        EXPECT_FALSE(p.valid);
        EXPECT_EQ(p.mean_x, 500.0f);
        EXPECT_EQ(p.mean_y, 500.0f);
    }

    TEST(FastGSNativePerspective, InverseRayIsTheUnfoldedOne) {
        // x (1 + x^2 - x^4 / 4) folds at x = 1.642152 and returns to 2 at x = 2, where its slope is -7: the image
        // point (2, 0) has the ray x = 1.089867 FastGS projects and the folded x = 2 it rejects. The normal prior's
        // inverse, parent::unproject on the lens domain, finds the first.
        const auto camera = make_camera(CameraModelType::PINHOLE, {1.0f, -0.25f}, {}, 1000, 1000, 500, 500, 1000, 1000);
        const auto lens = resolve_fastgs_lens(camera);
        ASSERT_TRUE(lens.has_value());
        EXPECT_NEAR(lens->domain_limit, 1.642151928, 1e-6);
        float3 d;
        ASSERT_TRUE(parent::unproject(native_lens_params(camera, *lens), 2500.0f, 500.0f, lens->domain_limit, d));
        EXPECT_NEAR(d.x / d.z, 1.089866757, 1e-5);
        EXPECT_EQ(d.y, 0.0f);
        EXPECT_FALSE(project(*lens, {2.0, 0.0, 1.0}).valid);
    }

    TEST(FastGSNativePerspective, ExtremeInverseCovarianceGradient) {
        const float a = 2.5e19f, c = 1.3f;
        const float3 g = {a, 2.f, 3.f};
        const auto d = native::inverse_covariance_grad(a, 0.f, c, a * c, g);
        EXPECT_NEAR(d.x * a, -1.f, 1e-6f);
        EXPECT_NEAR(d.y * a, -2.f / c, 1e-6f);
        EXPECT_NEAR(d.z, -3.f / (c * c), 1e-6f);
    }

    TEST(FastGSNativePerspective, RejectsFlushedInverseCovariance) {
        const auto lens = perspective_lens({"k3", {0.0f, 0.0f, 1e-3f}, {}});
        const auto p = native::project<float>(lens, 1000.0f, 1000.0f, 500.0f, 500.0f, 0.0f, 0.0f, 1.0f);
        ASSERT_TRUE(p.valid);
        const float opacity = 1.0f / (1.0f + std::exp(5.53f));
        ASSERT_GT(opacity, 1.0f / 255.0f);
        const float cov = p.j[0] * p.j[0] * std::exp(2.0f * 15.0f);
        const float det = cov * cov;
        ASSERT_TRUE(std::isfinite(det));
        // Model --use_fast_math even on a host with gradual underflow.
        const float rcp = 1.0f / det;
        ASSERT_LT(rcp, std::numeric_limits<float>::min());
        const float conic = cov * (rcp < std::numeric_limits<float>::min() ? 0.0f : rcp);
        EXPECT_FALSE(native::valid_ellipse_diagonals(cov, cov, conic, conic));
        EXPECT_FALSE(native::valid_ellipse_diagonals(-1.0f, -1.0f, 1.0f, 1.0f));
        EXPECT_FALSE(native::valid_ellipse_diagonals(1.0f, 1.0f, 1.0f, std::numeric_limits<float>::infinity()));
    }

    TEST(FastGSNativePerspective, FarProjectionsUseActualTileSpans) {
        const auto lens = perspective_lens({"k3", {0.0f, 0.0f, 1e-3f}, {}});
        const float radius_sq = 2.0f * std::log(0.5f * 255.0f);
        for (const float x : {16.0f, 20.0f, 32.0f}) {
            SCOPED_TRACE(x);
            const auto p = native::project<float>(lens, 1000.0f, 1000.0f, 500.0f, 500.0f, x, 0.0f, 1.0f);
            ASSERT_TRUE(p.valid);
            // On the central row the covariance is diagonal and the ellipse attains both x extrema.
            const float scale = x == 32.0f ? 0.05f : 0.1f;
            const float xx = scale * scale * (p.j[0] * p.j[0] + p.j[2] * p.j[2]) + 0.3f;
            const float yy = scale * scale * p.j[4] * p.j[4] + 0.3f;
            const float det_rcp = 1.0f / (xx * yy);
            const float a = yy * det_rcp;
            ASSERT_TRUE(native::valid_ellipse_diagonals(xx, yy, a, xx * det_rcp));
            const float dx = p.mean_x - 500.5f;
            const float alpha = 0.5f * std::exp(-0.5f * a * dx * dx);
            ASSERT_GT(alpha, 1.0f / 255.0f);
            if (x == 16.0f)
                EXPECT_NEAR(alpha, 0.180922f, 1e-6f);
            const float extent = (1.0f / a) * std::sqrt(a * radius_sq);
            const float lo = p.mean_x - 0.5f - extent;
            const float hi = p.mean_x - 0.5f + extent;
            EXPECT_LT(lo, 0.0f);
            EXPECT_EQ(hi >= 0x1p31f, x != 16.0f);
            EXPECT_EQ(native::clamp_box_edge(lo), -1.0f);
            EXPECT_EQ(native::clamp_box_edge(hi), 65536.0f);
            EXPECT_EQ(native::tile_span_in_int_range(lo, hi, 16), x != 32.0f);
        }
        // A sheared needle can exceed the tile range even with a small screen box.
        const float shear = 0.5f * 0.99f * std::sqrt(1e22f * 0.3f) / 0.3f;
        EXPECT_FALSE(native::tile_span_in_int_range(-shear, 500.0f, 16));
        EXPECT_FALSE(native::tile_span_in_int_range(0.0f, std::nanf(""), 16));
        EXPECT_TRUE(native::tile_span_in_int_range(-0x1p35f, std::nextafter(0x1p35f, 0.0f), 16));
        EXPECT_FALSE(native::tile_span_in_int_range(0.0f, 0x1p35f, 16));
    }

    TEST(FastGSNativePerspective, OverflowingLensCurvatureKeepsGradientsFinite) {
        // k1 = 4e19 over k4 = 2e19 keeps J_D finite at and near the axis in float, but h'' overflows there, where the
        // VJP would turn 0 * inf into NaN. Such a point passes no gradient to its mean rather than a non-finite one.
        NativeLens lens;
        lens.kind = ProjectionKind::DistortedPerspective;
        lens.num_distortion = 8;
        lens.domain_limit = 3.0f;
        lens.distortion[0] = 4e19f;
        lens.distortion[3] = 2e19f;
        constexpr float grad_j[6] = {0.13f, -0.27f, 0.41f, 0.2f, -0.1f, 0.05f};
        for (const auto& point : {std::array{0.0f, 0.0f, 1.0f}, std::array{1e-10f, 2e-10f, 1.0f},
                                  std::array{3e-10f, 0.0f, 1.0f}, std::array{0.2f, -0.1f, 1.0f}}) {
            SCOPED_TRACE(::testing::Message() << point[0] << ',' << point[1]);
            const auto p = native::project<float>(lens, 500.0f, 500.0f, 500.0f, 500.0f, point[0], point[1], point[2]);
            ASSERT_TRUE(p.valid);
            float grad[3];
            native::project_vjp<float>(lens, p, 500.0f, 500.0f, 0.37f, -0.81f, grad_j, 0.29f, grad[0], grad[1],
                                       grad[2]);
            for (const float g : grad)
                EXPECT_TRUE(std::isfinite(g)) << g;
        }
    }

    // A wide sensor whose edges see 100 to 117 degrees off the axis.
    constexpr int kWidth = 96, kHeight = 80;
    constexpr float kGpuFx = 22.0f, kGpuFy = 21.0f, kGpuCx = 47.0f, kGpuCy = 41.0f;

    // The lenses the render tests project through: a plain pinhole, the wide fisheye without and with thin-prism
    // terms, and a FULL_OPENCV pinhole lens.
    enum class Lens { Pinhole,
                      Fisheye,
                      ThinPrism,
                      OpenCv };
    constexpr std::array kNativeLenses = {Lens::Fisheye, Lens::ThinPrism, Lens::OpenCv};

    std::ostream& operator<<(std::ostream& os, const Lens lens) {
        constexpr std::array<const char*, 4> names = {"pinhole", "fisheye", "thin-prism fisheye", "OpenCV pinhole"};
        return os << names[static_cast<size_t>(lens)];
    }

    struct Calibration {
        CameraModelType model;
        std::vector<float> radial, tangential;
    };

    Calibration calibration(const Lens lens) {
        switch (lens) {
        case Lens::Fisheye: return {CameraModelType::FISHEYE, radial_coefficients(), {}};
        case Lens::ThinPrism: return {CameraModelType::THIN_PRISM_FISHEYE, radial_coefficients(), prism_coefficients()};
        case Lens::OpenCv: return {CameraModelType::PINHOLE, kFullOpenCv.radial, kFullOpenCv.tangential};
        case Lens::Pinhole: break;
        }
        return {CameraModelType::PINHOLE, {}, {}};
    }

    Camera gpu_camera(const Lens lens, const float fx = kGpuFx, const float fy = kGpuFy, const float cx = kGpuCx,
                      const float cy = kGpuCy, const int width = kWidth, const int height = kHeight) {
        const auto [model, radial, tangential] = calibration(lens);
        return make_camera(model, radial, tangential, fx, fy, cx, cy, width, height, Device::CUDA);
    }

    // The wide sensor at the world origin, turned by yaw about the vertical axis.
    Camera posed_camera(const Lens lens, const float yaw) {
        const float c = std::cos(yaw), s = std::sin(yaw);
        const auto [model, radial, tangential] = calibration(lens);
        return Camera(Tensor::from_vector({c, 0.0f, -s, 0.0f, 1.0f, 0.0f, s, 0.0f, c}, {3, 3}, Device::CUDA),
                      Tensor::zeros({3}, Device::CUDA), kGpuFx, kGpuFy, kGpuCx, kGpuCy, coefficient_tensor(radial),
                      coefficient_tensor(tangential), model, "native_lens", "", std::filesystem::path{}, kWidth,
                      kHeight, 0);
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
                         const std::array<int, 4>& tile = {}, bool surface = false) {
        auto bg = Tensor::zeros({3}, Device::CUDA);
        auto result = fast_rasterize_forward(camera, model, bg, tile[0], tile[1], tile[2], tile[3], mip, {}, false,
                                             true, dilation_scale, false, nullptr, surface);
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
        EXPECT_GT(lens->domain_limit, 3.0f); // det J_D = 1 - 0.2 (a + b) stays positive up to the rear axis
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

    TEST(FastGSNativeLens, DepthAnchorRejectsPixelCentreBeyondFold) {
        auto camera = make_camera(CameraModelType::FISHEYE, {-.25f}, {}, 100, 100, 80.2f, .5f, 160, 1, Device::CUDA);
        kernels::DepthCameraProjection projection{.model = int(CameraModelType::FISHEYE),
                                                  .native = resolve_fastgs_lens(camera).value()};
        // The 1.13 rad ray lands at 157.128, but 157.5 exceeds the fold at 157.180.
        const auto points = Tensor::from_vector({sinf(1.13f), 0.f, cosf(1.13f), 0.f, 0.f, 2.f}, {2, 3}, Device::CUDA);
        const auto w2c = Tensor::eye(4, Device::CUDA);
        const auto prior = Tensor::ones({1, 160}, Device::CUDA);
        const float lo[3] = {-3, -3, -3}, hi[3] = {3, 3, 3};
        const auto pairs = kernels::collect_depth_anchor_samples(
            points.ptr<float>(), 2, w2c.ptr<float>(), 100, 100, 80.2f, .5f, prior.ptr<float>(), 160, 1, .01f,
            lo, hi, nullptr, projection, {.min_samples = 1});
        ASSERT_EQ(pairs.size(), 1u);
        EXPECT_FLOAT_EQ(pairs.front().y, 2.f);
    }

    TEST(FastGSNativeLens, InverseRaysShareTheProjectionDomain) {
        // k1 = -0.08 folds at 2.0412, radians off the axis of a fisheye or radius of (x / z, y / z) of a pinhole, where
        // the image radius peaks at 1.3608 focal lengths: the corners of the 1000 px sensor (1.413) see no ray. A ray
        // at 1.6 lands at (949.83, 949.83).
        constexpr int size = 1000;
        for (const auto model : {CameraModelType::FISHEYE, CameraModelType::PINHOLE}) {
            SCOPED_TRACE(static_cast<int>(model));
            auto camera = make_camera(model, {-0.08f}, {}, 500.0f, 500.0f, 500.0f, 500.0f, size, size, Device::CUDA);
            const auto lens = resolve_fastgs_lens(camera);
            ASSERT_TRUE(lens.has_value());
            EXPECT_NEAR(lens->domain_limit, 2.0412415, 1e-6);
            const auto ray = model == CameraModelType::FISHEYE
                                 ? ray_at(1.6, kPi / 4.0)
                                 : std::array{1.6 * std::cos(kPi / 4.0), 1.6 * std::sin(kPi / 4.0), 1.0};
            const auto p = native::project<double>(*lens, 500.0, 500.0, 500.0, 500.0, ray[0], ray[1], ray[2]);
            ASSERT_TRUE(p.valid);
            EXPECT_NEAR(p.mean_x, 949.83305, 1e-4);
            EXPECT_NEAR(p.mean_y, 949.83305, 1e-4);

            auto rays = Tensor::empty({size_t{size}, size_t{size}, 3}, Device::CUDA);
            auto validity = Tensor::empty({size_t{size}, size_t{size}}, Device::CUDA, DataType::UInt8);
            launch_lens_rays(rays.ptr<float>(), validity.ptr<uint8_t>(), native_lens_params(camera, *lens),
                             lens->domain_limit, 0, 0, size, size, nullptr);
            const auto shared = native_lens_validity(camera, *lens, nullptr).cpu().to_vector_uint8();
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto directions = rays.cpu().to_vector();
            const auto valid = validity.cpu().to_vector_uint8();
            ASSERT_EQ(shared, valid);
            EXPECT_EQ(valid[949 * size + 949], 1);

            const double fold = lens->domain_limit;
            const double edge = 500.0 * fold * (1.0 + static_cast<double>(lens->distortion[0]) * fold * fold);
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
            refit.domain_limit = 1.5f;
            const auto narrower = cache.get(camera, refit, nullptr);
            EXPECT_NE(narrower.data_ptr(), first.data_ptr());
            const auto narrow = narrower.cpu().to_vector_uint8();
            EXPECT_EQ(narrow[949 * size + 949], 0);
            EXPECT_EQ(narrow[500 * size + 500], 1);
        }
    }

    TEST(FastGSNativeLens, RenderValidityGatesTheRenderedTile) {
        // The trainer multiplies this gate into the photometric and reported ROI weights and the depth-coherence
        // pixel mask: the lens validity over the rendered tile, which the corners of k1 = -0.08 lack.
        constexpr int size = 1000;
        for (const auto model : {CameraModelType::FISHEYE, CameraModelType::PINHOLE}) {
            SCOPED_TRACE(static_cast<int>(model));
            auto camera = make_camera(model, {-0.08f}, {}, 500.0f, 500.0f, 500.0f, 500.0f, size, size, Device::CUDA);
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
    }

    TEST(FastGSNativeMasks, PointCoverageSeesRaysPastNinetyDegrees) {
        const auto camera = gpu_camera(Lens::Fisheye);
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
        for (const auto lens_type : kNativeLenses) {
            SCOPED_TRACE(::testing::Message() << lens_type);
            auto camera = gpu_camera(lens_type);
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
        for (const auto lens_type : kNativeLenses) {
            for (const auto& point : {std::array<float, 3>{2.4f, 1.1f, 2.5f}, std::array<float, 3>{3.0f, -1.2f, -1.1f}}) {
                if (lens_type == Lens::OpenCv && point[2] < 0.0f)
                    continue; // behind the image plane
                SCOPED_TRACE(::testing::Message() << lens_type << " z=" << point[2]);
                auto camera = gpu_camera(lens_type, fx, fy, cx, cy, size, size);
                auto model = single_gaussian(point, 0.015f, 1.0f);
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

    TEST(FastGSNativeRender, UndilatedPlaneMatchesInverseRayDifferential) {
        auto bg = Tensor::zeros({3}, Device::CUDA);
        for (auto type : kNativeLenses) {
            auto camera = gpu_camera(type);
            const auto lens = resolve_fastgs_lens(camera).value();
            const auto params = native_lens_params(camera, lens);
            for (float angle : {0.f, 1e-5f, 0.244f, 0.246f, 0.6f, 1.55334f, float(kPi / 2), 1.72f}) {
                if (type == Lens::OpenCv && angle > 1)
                    continue;
                SCOPED_TRACE(::testing::Message() << type << " angle " << angle);
                const float x = 2 * std::sin(angle), z = angle == float(kPi / 2) ? 0.f : 2 * std::cos(angle);
                auto model = single_gaussian({x, 0, z}, 0.08f, 1.f);
                model.scaling_raw() = Tensor::from_vector({std::log(.16f), std::log(.08f), std::log(.08f)}, {1, 3}, Device::CUDA);
                auto f = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, false, {}, false, true, 0.f, false, nullptr, true);
                ASSERT_TRUE(f);
                ASSERT_EQ(f->second.forward_ctx.n_visible, 1);
                float3 plane;
                ASSERT_EQ(cudaMemcpy(&plane, f->second.forward_ctx.depth_planes, sizeof(plane), cudaMemcpyDeviceToHost), cudaSuccess);
                const auto p = native::project(lens, kGpuFx, kGpuFy, kGpuCx, kGpuCy, x, 0.f, z);
                EXPECT_NEAR(plane.x, p.inv_depth, 1e-6f);
                const auto inverse_depth = [&](float du, float dv) {
                    float3 r{};
                    EXPECT_TRUE(parent::unproject(params, p.mean_x + du, p.mean_y + dv, lens.domain_limit, r));
                    // The x variance is four times the other two.
                    return (.25f * x * r.x + z * r.z) / ((.25f * x * x + z * z) * (type == Lens::OpenCv ? r.z : 1.f));
                };
                constexpr float h = .05f;
                EXPECT_NEAR(plane.y, (inverse_depth(h, 0) - inverse_depth(-h, 0)) / (2 * h), 3e-5f);
                EXPECT_NEAR(plane.z, (inverse_depth(0, h) - inverse_depth(0, -h)) / (2 * h), 3e-5f);
            }
        }
    }

    struct GaussianCase {
        const char* name;
        std::array<float, 3> camera_point;
        std::array<float, 3> log_scale;
        std::array<float, 4> rotation;
        float logit;
        bool surface = false;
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
        // Anisotropic, rotated splats off the axis, 105 degrees off it (fisheyes only), and inside the axis series.
        // The loss weights the image and the depth by smooth fields under a window that vanishes before the 1/255
        // alpha cutoff, so the rendered loss is differentiable in every parameter.
        const std::array<GaussianCase, 5> cases = {{
            {"off axis", {0.45f, -0.3f, 1.4f}, {-1.6f, -1.1f, -2.0f}, {0.82f, 0.31f, -0.24f, 0.41f}, 0.2f},
            {"past 90 degrees", {1.55f, 0.55f, -0.45f}, {-1.8f, -2.1f, -1.6f}, {0.6f, -0.5f, 0.35f, 0.2f}, -0.1f},
            {"limited plane", {0, 0, 1.6f}, {-.5f, -.7f, -3.f}, {.92388f, 0, .38268f, 0}, 1.f, true},
            {"rear plane", {1.55f, 0.55f, -0.45f}, {-1.8f, -2.1f, -1.6f}, {0.6f, -0.5f, 0.35f, 0.2f}, -0.1f, true},
            {"axis series", {0.04f, 0.03f, 1.6f}, {-1.8f, -1.3f, -1.5f}, {0.9f, 0.1f, 0.3f, -0.2f}, 0.4f, true},
        }};
        constexpr size_t pixels = static_cast<size_t>(kWidth) * kHeight;
        for (const auto lens_type : kNativeLenses) {
            for (const auto& gaussian : cases) {
                if (lens_type == Lens::OpenCv && gaussian.camera_point[2] < 0.0f)
                    continue; // behind the image plane
                SCOPED_TRACE(::testing::Message() << gaussian.name << ' ' << lens_type);
                auto camera = gpu_camera(lens_type);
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
                    const auto render = fastgs_render(camera, model, false, 1.0f, {}, gaussian.surface);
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
                auto forward = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, false, {}, false, true, 1.f, false, nullptr, gaussian.surface);
                ASSERT_TRUE(forward.has_value()) << lfs::format_for_developer(forward.error());
                const auto alpha = forward->first.alpha.cpu().to_vector();
                const auto depth = forward->first.depth.cpu().to_vector();
                for (size_t i = 0; i < pixels; ++i) {
                    if (alpha[i] <= 0)
                        continue;
                    ASSERT_GE(depth[i] / alpha[i], .665 * p.depth);
                    ASSERT_LE(depth[i] / alpha[i], 2.001 * p.depth);
                }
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
        for (const auto lens_type : kNativeLenses) {
            SCOPED_TRACE(::testing::Message() << lens_type);
            auto camera = gpu_camera(lens_type);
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

    TEST(FastGSNativeRender, DistortedPerspectiveCullsGrazingOffFrustumSplats) {
        auto camera = posed_camera(Lens::OpenCv, 0.0f);
        auto grazing = SplatData(0, Tensor::from_vector({-2.35f, 0.0f, 0.056f}, {1, 3}, Device::CUDA),
                                 Tensor::full({1, 1, 3}, 0.4f, Device::CUDA), Tensor::zeros({1, 0, 3}, Device::CUDA),
                                 Tensor::full({1, 3}, -2.0f, Device::CUDA),
                                 Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA),
                                 Tensor::full({1}, 1.0f, Device::CUDA), 1.0f);
        const auto off_render = fastgs_render(camera, grazing, false, 1.0f);
        EXPECT_EQ(alpha_sum(off_render), 0.0);

        auto on_sensor = SplatData(0, Tensor::from_vector({0.5f, -0.3f, 2.0f}, {1, 3}, Device::CUDA),
                                   Tensor::full({1, 1, 3}, 0.4f, Device::CUDA), Tensor::zeros({1, 0, 3}, Device::CUDA),
                                   Tensor::full({1, 3}, -2.0f, Device::CUDA),
                                   Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA),
                                   Tensor::full({1}, 1.0f, Device::CUDA), 1.0f);
        const auto on_render = fastgs_render(camera, on_sensor, false, 1.0f);
        EXPECT_GT(alpha_sum(on_render), 1.0);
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
            // means, scales, rotations, opacity, sh0, shN after the first step and after the last
            std::vector<std::vector<float>> step0_fields, fields;
            std::vector<float> step0_peak, step0_densification, peak, retire_key, densification;
            int sparse_steps = 0;
        };
        const auto fields_of = [](SplatData& model) {
            return std::vector<std::vector<float>>{model.means().cpu().to_vector(), model.scaling_raw().cpu().to_vector(),
                                                   model.rotation_raw().cpu().to_vector(),
                                                   model.opacity_raw().cpu().to_vector(), model.sh0().cpu().to_vector(),
                                                   model.shN_canonical_cpu().to_vector()};
        };
        // The largest sparse-dense gap after the last step of each quantity: the fields and densification statistics
        // relative to max(1, |dense|), peak and retire key absolute. Past the first step the two paths drift apart
        // through the moments they store under different quantization bounds, whatever the lens, so every run, the
        // rotating plain pinhole included, holds the ceilings measured for the native fisheyes; shN is looser under
        // q16, whose sparse step clamps its values once before widening their bounds.
        constexpr std::array<const char*, 9> quantities = {"means", "scales", "rotations", "opacity", "sh0",
                                                           "shN", "peak", "retire key", "densification"};
        const auto ceilings = [](const bool q16) {
            return std::array<float, 9>{2e-4f, 2e-4f, 2e-4f, 2e-4f, 2e-4f, q16 ? 3e-3f : 5e-4f, 1e-4f, 1.5e-4f, 5e-4f};
        };
        // The first quantity of a run holding a non-finite value, after the first or the last step, or "".
        const auto first_nonfinite = [&quantities](const Run& run) -> std::string {
            const auto finite = [](const std::vector<float>& values) {
                return std::ranges::all_of(values, [](const float v) { return std::isfinite(v); });
            };
            for (size_t field = 0; field < run.fields.size(); ++field) {
                if (!finite(run.step0_fields[field]))
                    return std::format("step 0 {}", quantities[field]);
                if (!finite(run.fields[field]))
                    return quantities[field];
            }
            const std::array<std::pair<const char*, const std::vector<float>*>, 5> rest = {
                {{"step 0 peak", &run.step0_peak},
                 {"step 0 densification", &run.step0_densification},
                 {"peak", &run.peak},
                 {"retire key", &run.retire_key},
                 {"densification", &run.densification}}};
            for (const auto& [name, values] : rest)
                if (!finite(*values))
                    return name;
            return "";
        };
        const auto gaps = [](const Run& sparse, const Run& dense) {
            const auto relative = [](const float a, const float b) { return std::abs(a - b) / std::max(1.0f, std::abs(b)); };
            // Unlike std::max, a NaN gap stays.
            const auto widen = [](float& gap, const float value) {
                if (!(value <= gap))
                    gap = value;
            };
            std::array<float, 9> gap{};
            for (size_t field = 0; field < 6; ++field)
                for (size_t k = 0; k < dense.fields[field].size(); ++k)
                    widen(gap[field], relative(sparse.fields[field][k], dense.fields[field][k]));
            for (size_t i = 0; i < dense.peak.size(); ++i) {
                widen(gap[6], std::abs(sparse.peak[i] - dense.peak[i]));
                widen(gap[7], std::abs(sparse.retire_key[i] - dense.retire_key[i]));
            }
            for (size_t i = 0; i < dense.densification.size(); ++i)
                widen(gap[8], relative(sparse.densification[i], dense.densification[i]));
            return gap;
        };
        for (const bool mip : {false, true}) {
            for (const bool q16 : {false, true}) {
                // The rotating plain pinhole of this configuration runs first; each native lens records its drift
                // relative to it as a diagnostic.
                std::array<float, 9> pinhole{};
                for (const auto lens_type : {Lens::Pinhole, Lens::Fisheye, Lens::ThinPrism, Lens::OpenCv}) {
                    SCOPED_TRACE(::testing::Message() << lens_type << " mip=" << mip << " q16=" << q16);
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
                            auto camera = posed_camera(lens_type, yaw_step * static_cast<float>(step));
                            rendered_count.fill_(0.0f);
                            const bool surface = lens_type != Lens::Pinhole && step == 0;
                            auto forward = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, mip, {}, false, surface, 1.f, false, nullptr, surface);
                            if (!forward)
                                throw std::runtime_error(lfs::format_for_developer(forward.error()));
                            FastGSFusedExtraGradients extra;
                            extra.reg_rendered_only = true;
                            extra.value_only_geometry_grad = surface && mip;
                            extra.rendered_count = rendered_count.ptr<float>();
                            extra.blend_peak = peak.ptr<float>();
                            bool sparse_backward = false;
                            extra.post_backward_hook = {
                                .fn = [](void* user, const unsigned int*, size_t, const bool used_sparse_backward,
                                         cudaStream_t) { *static_cast<bool*>(user) = used_sparse_backward; },
                                .user = &sparse_backward};
                            fast_rasterize_backward(forward->second, grad_images[step], model, opt, {}, error_map,
                                                    DensificationType::MRNF, step + 1, extra, surface ? error_map * 0.002f : Tensor{}, {}, false);
                            result.sparse_steps += sparse_backward;
                            // MRNF's rendered-only opacity decay: rows this view did not render keep their opacity.
                            mrnf_strategy::launch_mrnf_decay(model.opacity_raw().ptr<float>(),
                                                             model.scaling_raw().ptr<float>(), nullptr, 0, 0.02f, 0.0f,
                                                             static_cast<float>(step) / 8.0f, count, nullptr,
                                                             rendered_count.ptr<float>());
                            if (cudaDeviceSynchronize() != cudaSuccess)
                                throw std::runtime_error("cudaDeviceSynchronize failed");
                            result.rendered.push_back(rendered_count.cpu().to_vector());
                            if (step == 0) {
                                result.step0_fields = fields_of(model);
                                result.step0_peak = peak.cpu().to_vector();
                                result.step0_densification = model._densification_info.cpu().to_vector();
                            }
                        }
                        // Only the sparse path defers the Adam steps of rows a view did not render.
                        if (!dense)
                            fast_rasterize_flush_lazy_adam(model, opt, steps);
                        auto retire_key = Tensor::empty({count}, Device::CUDA);
                        mrnf_strategy::launch_mrnf_retire_key(peak.ptr<float>(), model.opacity_raw().ptr<float>(), 0.01f,
                                                              count, retire_key.ptr<float>());
                        if (cudaDeviceSynchronize() != cudaSuccess)
                            throw std::runtime_error("cudaDeviceSynchronize failed");
                        result.fields = fields_of(model);
                        result.peak = peak.cpu().to_vector();
                        result.retire_key = retire_key.cpu().to_vector();
                        result.densification = model._densification_info.cpu().to_vector();
                        return result;
                    };
                    const auto sparse = run(false);
                    const auto dense = run(true);
                    ASSERT_EQ(sparse.sparse_steps, steps) << "the sparse geometry backward did not run";
                    ASSERT_EQ(dense.sparse_steps, 0);
                    for (size_t field = 0; field < sparse.fields.size(); ++field) {
                        ASSERT_EQ(sparse.step0_fields[field].size(), dense.step0_fields[field].size()) << "field " << field;
                        ASSERT_EQ(sparse.fields[field].size(), dense.fields[field].size()) << "field " << field;
                    }
                    ASSERT_EQ(sparse.densification.size(), dense.densification.size());
                    // Every value is finite before a comparison or reduction could pass over a NaN.
                    ASSERT_EQ(first_nonfinite(sparse), "") << "sparse run";
                    ASSERT_EQ(first_nonfinite(dense), "") << "dense run";

                    // The first step starts from zero moments, so both paths agree to GPU atomicAdd rounding; only the
                    // SH value quantization of shN, which the sparse step clamps once before widening its bounds,
                    // differs more.
                    for (size_t field = 0; field < sparse.step0_fields.size(); ++field) {
                        const float tolerance = field == 5 && q16 ? 3e-3f : 2.5e-6f;
                        for (size_t k = 0; k < sparse.step0_fields[field].size(); ++k)
                            EXPECT_NEAR(sparse.step0_fields[field][k], dense.step0_fields[field][k],
                                        tolerance * std::max(1.0f, std::abs(dense.step0_fields[field][k])))
                                << "step 0 field " << field << " value " << k;
                    }
                    for (size_t i = 0; i < count; ++i)
                        EXPECT_NEAR(sparse.step0_peak[i], dense.step0_peak[i], 1e-7f) << "step 0 peak " << i;
                    for (size_t i = 0; i < sparse.step0_densification.size(); ++i)
                        EXPECT_NEAR(sparse.step0_densification[i], dense.step0_densification[i],
                                    5e-6f * std::max(1.0f, std::abs(dense.step0_densification[i])))
                            << "step 0 densification " << i;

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
                    const auto gap = gaps(sparse, dense);
                    const auto ceiling = ceilings(q16);
                    // Multi-step peak / retire_key can jump by a single 1/255 transmittance step on an
                    // occasional splat when an occluder crosses min_alpha_threshold = 1/255 under 1e-5
                    // quantized moment drift; require all other splats to stay inside the strict ceiling.
                    int peak_step_jumps = 0, retire_step_jumps = 0;
                    for (size_t i = 0; i < count; ++i) {
                        if (std::abs(sparse.peak[i] - dense.peak[i]) > ceiling[6])
                            ++peak_step_jumps;
                        if (std::abs(sparse.retire_key[i] - dense.retire_key[i]) > ceiling[7])
                            ++retire_step_jumps;
                    }
                    EXPECT_LE(peak_step_jumps, 2);
                    EXPECT_LE(retire_step_jumps, 2);
                    for (size_t q = 0; q < gap.size(); ++q) {
                        RecordProperty(std::format("gap_{}_{}_{}_{}", static_cast<int>(lens_type), mip, q16, quantities[q]),
                                       std::format("{:.3g}", gap[q]));
                        const float q_ceiling = (q == 6) ? (1.0f / 255.0f) : (q == 7) ? 0.005f
                                                                                      : ceiling[q];
                        EXPECT_LE(gap[q], q_ceiling) << quantities[q] << " after " << steps << " steps";
                        if (lens_type == Lens::Pinhole)
                            pinhole[q] = gap[q];
                        else
                            RecordProperty(std::format("gap_over_pinhole_{}_{}_{}_{}", static_cast<int>(lens_type), mip,
                                                       q16, quantities[q]),
                                           std::format("{:.3g}", gap[q] / std::max(pinhole[q], 1e-12f)));
                    }
                    RecordProperty(std::format("dead_rendered_rows_{}_{}_{}", static_cast<int>(lens_type), mip, q16),
                                   dead);
                }
            }
        }
    }

} // namespace
