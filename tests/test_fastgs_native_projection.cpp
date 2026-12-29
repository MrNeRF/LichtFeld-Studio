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
#include "training/kernels/background_sh.hpp"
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
#include <limits>
#include <numbers>
#include <numeric>
#include <random>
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

    constexpr double kPi = std::numbers::pi, kFx = 1010.5, kFy = 1007.25, kCx = 1495.0, kCy = 1531.5;
    constexpr int kWidth = 96, kHeight = 80;
    constexpr float kGpuFx = 22.f, kGpuFy = 21.f, kGpuCx = 47.f, kGpuCy = 41.f;
    constexpr double kGradJ[6] = {0.13, -0.27, 0.41, 0.2, -0.1, 0.05};
    const std::vector<float> kRadial = {0.0412f, 0.0187f, -0.0121f, 0.0016f}, kPrism = {-0.0006f, 0.0011f, 0.0024f, -0.0019f};

    struct OpenCvModel {
        const char* name;
        std::vector<float> r, t;
    };
    const std::array<OpenCvModel, 5> kOpenCvModels = {{{"SIMPLE_RADIAL", {-0.08f}, {}}, {"OPENCV", {-0.28f, 0.07f}, {0.0012f, -0.0009f}}, {"FULL_OPENCV", {0.31f, -0.06f, 0.004f, 0.27f, -0.03f, 0.002f}, {0.0011f, 0.0017f}}, {"negative-denominator pole", {0, 0, 0, -0.5f, 0, 0}, {}}, {"tangential fold", {0.05f}, {0.25f, -0.15f}}}};
    const OpenCvModel& kFullOpenCv = kOpenCvModels[2];
    constexpr int kPinhole = 0, kFisheye = 1, kThinPrism = 2, kOpenCv = 3;
    constexpr std::array kNativeLenses = {kFisheye, kThinPrism, kOpenCv};

    Tensor coeff(const std::vector<float>& v) { return v.empty() ? Tensor{} : Tensor::from_vector(v, {v.size()}, Device::CPU); }
    NativeLens make_lens(bool prism, float limit = 2.6f) {
        NativeLens l{.kind = ProjectionKind::Fisheye, .domain_limit = limit, .has_prism_or_tangential = prism};
        l.num_distortion = packCameraDistortion<float>(prism ? CameraModelType::THIN_PRISM_FISHEYE : CameraModelType::FISHEYE,
                                                       kRadial, prism ? std::span<const float>(kPrism) : std::span<const float>(), std::span<float, 12>(l.distortion));
        return l;
    }
    TEST(FastGSNativeProjection, RadialDispatchUsesCoefficients) {
        using namespace fast_lfs::rasterization;
        for (int i = 4; i < 12; ++i) {
            auto lens = make_lens(false);
            lens.distortion[i] = 1.e-6f;
            dispatch_native_lens(lens, false, []<class T>(const T& selected) {
                EXPECT_TRUE((std::is_same_v<T, NativeLens>));
                EXPECT_TRUE(selected.has_prism_or_tangential);
            });
        }
    }

    TEST(FastGSNativeRender, SupportDoesNotAllocateRays) {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
            GTEST_SKIP();
        kernels::clear_camera_ray_cache();
        kernels::BackgroundShCamera view{.fx = 12.f, .fy = 12.f, .cx = 8.f, .cy = 8.f, .width = 16, .height = 16, .model = static_cast<int>(CameraModelType::FISHEYE), .radial_limit = 1.5f, .calibrated = true, .native_lens_domain = true};
        const auto support = kernels::cache_camera_support(view, nullptr);
        ASSERT_TRUE(support.active_tiles && support.pixel_validity);
        EXPECT_EQ(support.ray_bytes, 0u);
        const auto rays = kernels::cache_camera_rays(view, nullptr);
        ASSERT_TRUE(rays.storage);
        const auto again = kernels::cache_camera_support(view, nullptr);
        EXPECT_EQ(support.pixel_validity, again.pixel_validity);
        EXPECT_EQ(again.ray_bytes, 16 * 16 * sizeof(uint32_t));
        kernels::clear_camera_ray_cache();
    }

    Camera make_camera(CameraModelType m, const std::vector<float>& r, const std::vector<float>& t, float fx = 50,
                       float fy = 50, float cx = 50, float cy = 50, int w = 100, int h = 100, Device d = Device::CPU, float yaw = 0) {
        const float c = std::cos(yaw), s = std::sin(yaw);
        return Camera(Tensor::from_vector({c, 0.f, -s, 0.f, 1.f, 0.f, s, 0.f, c}, {3, 3}, d), Tensor::zeros({3}, d), fx, fy, cx, cy,
                      coeff(r), coeff(t), m, "native_lens", "", {}, w, h, 0);
    }
    Camera gpu_camera(int lt, float fx = kGpuFx, float fy = kGpuFy, float cx = kGpuCx, float cy = kGpuCy, int w = kWidth, int h = kHeight, float yaw = 0) {
        static const std::vector<float> empty;
        const auto m = lt == kFisheye ? CameraModelType::FISHEYE : lt == kThinPrism ? CameraModelType::THIN_PRISM_FISHEYE
                                                                                    : CameraModelType::PINHOLE;
        return make_camera(m, (lt == kFisheye || lt == kThinPrism) ? kRadial : (lt == kOpenCv ? kFullOpenCv.r : empty),
                           lt == kThinPrism ? kPrism : (lt == kOpenCv ? kFullOpenCv.t : empty), fx, fy, cx, cy, w, h, Device::CUDA, yaw);
    }
    NativeLens perspective_lens(const OpenCvModel& m) {
        return resolve_fastgs_lens(make_camera(CameraModelType::PINHOLE, m.r, m.t, static_cast<float>(kFx), static_cast<float>(kFy), static_cast<float>(kCx), static_cast<float>(kCy), 3000, 3000)).value();
    }
    native::Projection<double> project(const NativeLens& l, std::array<double, 3> p) { return native::project<double>(l, kFx, kFy, kCx, kCy, p[0], p[1], p[2]); }
    std::array<double, 3> ray_at(double th, double az) { return {std::sin(th) * std::cos(az), std::sin(th) * std::sin(az), std::cos(th)}; }

    std::pair<double, double> derivative_errors(const NativeLens& l, std::array<double, 3> pt) {
        constexpr double S[3][3] = {{0.02, 0.004, 0.006}, {0.004, 0.015, -0.005}, {0.006, -0.005, 0.03}}, gm[2] = {0.37, -0.81}, gc[3] = {0.13, -0.27, 0.41}, gd = 0.29;
        const auto loss = [&](std::array<double, 3> q) {
            const auto p = project(l, q);
            double c[3] = {};
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    c[0] += p.j[i] * S[i][j] * p.j[j], c[1] += p.j[i] * S[i][j] * p.j[3 + j], c[2] += p.j[3 + i] * S[i][j] * p.j[3 + j];
            return gm[0] * p.mean_x + gm[1] * p.mean_y + gc[0] * c[0] + gc[1] * c[1] + gc[2] * c[2] + gd * p.depth;
        };
        const auto p = project(l, pt);
        double gj[6] = {}, g[3], je = 0, js = 0, ve = 0, vs = 0;
        for (int c = 0; c < 3; ++c)
            for (int i = 0; i < 3; ++i)
                gj[c] += 2 * gc[0] * S[c][i] * p.j[i] + gc[1] * S[c][i] * p.j[3 + i], gj[3 + c] += gc[1] * S[c][i] * p.j[i] + 2 * gc[2] * S[c][i] * p.j[3 + i];
        native::project_vjp<double>(l, p, kFx, kFy, gm[0], gm[1], gj, gd, g[0], g[1], g[2]);
        for (int k = 0; k < 3; ++k) {
            auto a = pt, b = pt;
            const double h = 1e-6 * std::max(1.0, std::abs(pt[k]));
            a[k] += h, b[k] -= h;
            const auto pa = project(l, a), pb = project(l, b);
            const double num = (loss(a) - loss(b)) / (2 * h);
            je = std::max({je, std::abs((pa.mean_x - pb.mean_x) / (2 * h) - p.j[k]), std::abs((pa.mean_y - pb.mean_y) / (2 * h) - p.j[3 + k])});
            js = std::max({js, std::abs(p.j[k]), std::abs(p.j[3 + k])}), ve = std::max(ve, std::abs(num - g[k])), vs = std::max(vs, std::abs(num));
        }
        return {je / js, ve / vs};
    }

    SplatData single_gaussian(std::array<float, 3> pt, std::array<float, 3> ls, std::array<float, 4> rot = {1, 0, 0, 0}, float logit = 1.f, float sh0 = 0.4f) {
        return SplatData(0, Tensor::from_vector({pt[0], pt[1], pt[2]}, {1, 3}, Device::CUDA), Tensor::full({1, 1, 3}, sh0, Device::CUDA),
                         Tensor::zeros({1, 0, 3}, Device::CUDA), Tensor::from_vector({ls[0], ls[1], ls[2]}, {1, 3}, Device::CUDA),
                         Tensor::from_vector({rot[0], rot[1], rot[2], rot[3]}, {1, 4}, Device::CUDA), Tensor::full({1}, logit, Device::CUDA), 1.f);
    }
    SplatData single_gaussian(std::array<float, 3> pt, float sc, float logit) { return single_gaussian(pt, {std::log(sc), std::log(sc), std::log(sc)}, {1, 0, 0, 0}, logit); }

    SplatData make_ring_splats(size_t n, int sh_deg, bool arc = false) {
        const size_t rest = sh_deg == 3 ? 15 : 0;
        const float ds = arc ? 3.f : 1.f;
        std::vector<float> m(3 * n), sc(3 * n), rot(4 * n), sh0(3 * n), shN(3 * rest * n), op(n);
        for (size_t i = 0; i < n; ++i) {
            const float f = static_cast<float>(i), rad = (2.f + 0.15f * (i % 5)) * ds,
                        az = arc ? -0.9f + 1.8f * (f + 0.5f) / n : static_cast<float>(-kPi + 2 * kPi * (f + 0.5) / n);
            const bool rear = i % 32 == 0;
            m[3 * i] = rear ? 0.f : rad * std::sin(az), m[3 * i + 1] = rear ? 0.f : (-0.6f + 0.12f * (i % 11)) * ds, m[3 * i + 2] = rear ? -rad : rad * std::cos(az);
            sc[3 * i] = -2.f - 0.2f * (i % 3), sc[3 * i + 1] = -2.5f + 0.25f * (i % 4), sc[3 * i + 2] = -2.3f + 0.15f * (i % 2);
            rot[4 * i] = 1.f, rot[4 * i + 1] = 0.4f * std::sin(f), rot[4 * i + 2] = 0.3f * std::cos(1.7f * f), rot[4 * i + 3] = 0.35f * std::sin(0.6f * f);
            op[i] = -0.6f + 0.2f * (i % 9);
            for (size_t c = 0; c < 3; ++c)
                sh0[3 * i + c] = 0.2f + 0.05f * ((i + c) % 7);
            for (size_t k = 0; k < 3 * rest; ++k)
                shN[3 * rest * i + k] = 0.04f * std::sin(0.37f * f + 0.91f * k);
        }
        return SplatData(sh_deg, Tensor::from_vector(m, {n, 3}, Device::CUDA), Tensor::from_vector(sh0, {n, 1, 3}, Device::CUDA),
                         rest ? Tensor::from_vector(shN, {n, rest, 3}, Device::CUDA) : Tensor::zeros({n, 0, 3}, Device::CUDA),
                         Tensor::from_vector(sc, {n, 3}, Device::CUDA), Tensor::from_vector(rot, {n, 4}, Device::CUDA), Tensor::from_vector(op, {n}, Device::CUDA), 1.f);
    }

    struct Render {
        std::vector<float> image, alpha, depth;
    };
    auto fastgs_forward(Camera& c, SplatData& m, Tensor& bg, bool mip = false, bool depth = true, float dil = 1.f,
                        std::array<int, 4> tile = {}, bool surface = false) {
        auto r = fast_rasterize_forward(c, m, bg, tile[0], tile[1], tile[2], tile[3], mip, {}, false, depth, dil,
                                        false, nullptr, surface);
        if (!r)
            throw std::runtime_error(lfs::format_for_developer(r.error()));
        return std::move(*r);
    }
    Render fastgs_render(Camera& c, SplatData& m, bool mip = false, float dil = 1.f, std::array<int, 4> tile = {},
                         bool surface = false) {
        auto bg = Tensor::zeros({3}, Device::CUDA);
        auto [out, ctx] = fastgs_forward(c, m, bg, mip, true, dil, tile, surface);
        return {out.image.cpu().to_vector(), out.alpha.cpu().to_vector(), out.depth.cpu().to_vector()};
    }
    std::array<double, 3> centroid(const std::vector<float>& a, int w) {
        double s = 0, x = 0, y = 0;
        for (size_t i = 0; i < a.size(); ++i)
            s += a[i], x += a[i] * (i % w + 0.5), y += a[i] * (i / w + 0.5);
        return {x / s, y / s, s};
    }

    TEST(FastGSNativeProjection, OctRayRoundTrip) {
        float3 q{};
        EXPECT_FALSE(kernels::decode_oct_ray(0x80008000u, q));
        EXPECT_EQ(kernels::encode_oct_ray({}), 0x80008000u);
        double worst = 0;
        for (int i = 0; i <= 100000; ++i) {
            const double z = i / 50000. - 1., r = std::sqrt(1. - z * z), a = i * 2.399963229728653;
            const float3 p{float(r * std::cos(a)), float(r * std::sin(a)), float(z)};
            ASSERT_TRUE(kernels::decode_oct_ray(kernels::encode_oct_ray(p), q));
            const double chord = std::hypot(p.x - q.x, p.y - q.y, p.z - q.z);
            worst = std::max(worst, 2 * std::asin(chord * .5));
        }
        EXPECT_LT(worst, 5e-5);
    }

    TEST(FastGSNativeProjection, RadialMatchesGeneral) {
        const auto l = make_lens(false);
        for (double theta : {0., .01, .8, kPi / 2, 2.5}) {
            const auto v = ray_at(theta, .71);
            auto evaluate = [&](const auto& lens) {
                const auto p = native::project<double>(lens, kFx, kFy, kCx, kCy, v[0], v[1], v[2]);
                EXPECT_TRUE(p.valid);
                double x, y, z;
                native::project_vjp<double>(lens, p, kFx, kFy, .1, -.3, kGradJ, .4, x, y, z);
                return std::array{p.mean_x, p.mean_y, p.j[0], p.j[1], p.j[2], p.j[3], p.j[4], p.j[5], x, y, z};
            };
            EXPECT_EQ(evaluate(l), evaluate(fast_lfs::rasterization::RadialNativeLens{l}));
        }
    }

    TEST(FastGSNativeRender, DeadCornersPreserveValidPixelsAndGradients) {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
            GTEST_SKIP();
        // The same 32x32 tile ellipse, once aligned and once with a one-pixel crop
        // (the conservative unculled path). Shift cx to preserve every pixel ray.
        constexpr int n = 512;
        auto cam = make_camera(CameraModelType::FISHEYE, {-.08f}, {}, 180, 180, 256, 256, n, n, Device::CUDA);
        auto ref = make_camera(CameraModelType::FISHEYE, {-.08f}, {}, 180, 180, 257, 256, n + 1, n, Device::CUDA);
        const auto valid = native_lens_validity(cam, resolve_fastgs_lens(cam).value(), nullptr).cpu().to_vector_uint8();
        std::vector<float> weights(3 * n * n);
        for (size_t i = 0; i < weights.size(); ++i)
            weights[i] = valid[i % valid.size()] * 1.e-6f;
        auto run = [&](Camera& camera, int x) {
            auto model = single_gaussian({0, 0, 1}, 1.f, 1.f);
            auto bg = Tensor::zeros({3}, Device::CUDA);
            AdamOptimizer opt(model, {.lr = 0, .param_lrs = {}});
            opt.allocate_gradients();
            opt.zero_grad(1);
            auto [out, ctx] = fastgs_forward(camera, model, bg, false, true, 1.f, {x, 0, n, n});
            const int count = ctx.forward_ctx.n_instances;
            const auto rgb = out.image.cpu().to_vector();
            fast_rasterize_backward(ctx, Tensor::from_vector(weights, {3, n, n}, Device::CUDA), model, opt,
                                    {}, {}, DensificationType::None, 1, {}, {}, {}, true);
            std::vector<float> grads;
            for (auto type : {ParamType::Means, ParamType::Rotation, ParamType::Scaling, ParamType::Opacity, ParamType::Sh0}) {
                const auto g = opt.get_grad(type).cpu().to_vector();
                grads.insert(grads.end(), g.begin(), g.end());
            }
            return std::tuple{count, rgb, grads};
        };
        const auto [full, a, ga] = run(ref, 1);
        const auto [culled, b, gb] = run(cam, 0);
        ASSERT_LT(culled, full);
        ASSERT_GT(culled, 0);
        for (size_t i = 0; i < weights.size(); ++i)
            if (weights[i])
                ASSERT_EQ(a[i], b[i]);
        for (size_t i = 0; i < ga.size(); ++i)
            EXPECT_NEAR(ga[i], gb[i], 1e-6);
    }

    TEST(FastGSNativeProjection, DerivativesAndAxisHessianMatchCentralDifferences) {
        std::vector<NativeLens> all = {make_lens(false), make_lens(true)};
        for (const auto& l : all)
            for (const auto& pt : std::array<std::array<double, 3>, 7>{{{0.7, -0.4, 1.3}, {1.1, 0.6, -0.5}, {0.05, -0.03, 2.0}, {0, 0, 1.7}, {1e-9, -2e-9, 1.7}, {0.24, 0.05, 1.0}, {0.26, 0.05, 1.0}}}) {
                const auto [je, ve] = derivative_errors(l, pt);
                EXPECT_TRUE(project(l, pt).valid && je < 1e-6 && ve < 1e-6);
            }
        for (const auto& m : kOpenCvModels) {
            const auto l = perspective_lens(m);
            all.push_back(l);
            double k[8], reach = std::min<double>(l.domain_limit, 3.0), dx, dy;
            std::copy_n(l.distortion, 8, k);
            for (const auto& [r, az] : std::array<std::pair<double, double>, 5>{{{0, 0}, {1e-9, 1.1}, {0.03, 2.0}, {0.45 * reach, 2.3}, {0.85 * reach, 4.1}}}) {
                const std::array<double, 3> pt = {r * std::cos(az) * 1.7, r * std::sin(az) * 1.7, 1.7};
                const auto p = project(l, pt);
                const auto [je, ve] = derivative_errors(l, pt);
                lfs::core::detail::apply_distortion_pinhole(pt[0] / pt[2], pt[1] / pt[2], k, 8, dx, dy);
                EXPECT_TRUE(p.valid && p.depth == pt[2] && std::abs(p.mean_x - (kCx + kFx * dx)) < 1e-9 * kFx * (1 + std::abs(dx)) &&
                            std::abs(p.mean_y - (kCy + kFy * dy)) < 1e-9 * kFy * (1 + std::abs(dy)) && je < 1e-6 && ve < 1e-6)
                    << m.name;
            }
        }
        for (const auto& l : all) {
            constexpr double z = 1.7, h = 1e-6, ej[6] = {kFx / z, 0, 0, 0, kFy / z, 0};
            const auto p = project(l, {0, 0, z}), px = project(l, {h, 0, z}), mx = project(l, {-h, 0, z}), py = project(l, {0, h, z}), my = project(l, {0, -h, z});
            EXPECT_TRUE(p.valid && std::abs(p.mean_x - kCx) < 1e-12 && std::abs(p.mean_y - kCy) < 1e-12 &&
                        std::abs((px.j[2] - mx.j[2]) / (2 * h) + kFx / (z * z)) < 1e-6 * kFx / (z * z) &&
                        std::abs((py.j[5] - my.j[5]) / (2 * h) + kFy / (z * z)) < 1e-6 * kFy / (z * z));
            for (int i = 0; i < 6; ++i)
                EXPECT_NEAR(p.j[i], ej[i], 1e-9 * kFx / z);
        }
    }

    TEST(FastGSNativeLens, ResolvesValidAndRejectsMalformedLayoutsMatchingUndistort) {
        for (const auto& [m, r, t] : {std::tuple{CameraModelType::FISHEYE, kRadial, std::vector<float>{}}, std::tuple{CameraModelType::PINHOLE, kFullOpenCv.r, kFullOpenCv.t}}) {
            auto cam = make_camera(m, r, t, 24, 22, 16, 12, 32, 24);
            ASSERT_TRUE(renders_through_calibrated_lens(cam));
            cam.adopt_undistortion({.src_fx = 24, .src_fy = 22, .src_cx = 16, .src_cy = 12, .dst_fx = 24, .dst_fy = 22, .dst_cx = 16, .dst_cy = 12, .src_width = 32, .src_height = 24, .dst_width = 32, .dst_height = 24, .model_type = m, .distortion = {}, .num_distortion = 0},
                                   Camera::UndistortDestination::Explicit);
            cam.prepare_undistortion();
            EXPECT_TRUE(cam.is_undistort_prepared() && !renders_through_calibrated_lens(cam) && resolve_fastgs_lens(cam).value().kind == ProjectionKind::Pinhole);
        }
        const auto fe = resolve_fastgs_lens(make_camera(CameraModelType::FISHEYE, kRadial, {}, 1010.5f, 1007.25f, 1495, 1531.5f, 3000, 3000)).value(),
                   pr = resolve_fastgs_lens(make_camera(CameraModelType::THIN_PRISM_FISHEYE, kRadial, kPrism, 1010.5f, 1007.25f, 1495, 1531.5f, 3000, 3000)).value();
        const std::vector<float> packed_prism = {pr.distortion[4], pr.distortion[5], pr.distortion[6], pr.distortion[8]};
        EXPECT_TRUE(fe.kind == ProjectionKind::Fisheye && fe.num_distortion == 4 && !fe.has_prism_or_tangential && std::equal(kRadial.begin(), kRadial.end(), fe.distortion) &&
                    fe.domain_limit > 0 && fe.domain_limit <= static_cast<float>(fisheye_radial_limit(fe.distortion)) && pr.has_prism_or_tangential && packed_prism == kPrism);
        for (const auto& m : kOpenCvModels) {
            const auto l = perspective_lens(m);
            EXPECT_TRUE(l.kind == ProjectionKind::DistortedPerspective && l.num_distortion == 8 && l.has_prism_or_tangential == !m.t.empty() &&
                        l.domain_limit > 0 && l.domain_limit <= static_cast<float>(perspective_radial_limit(l.distortion, 100.0)));
            for (int i = 0; i < 12; ++i)
                EXPECT_EQ(l.distortion[i], i < 6 ? (i < static_cast<int>(m.r.size()) ? m.r[i] : 0.f) : (i < 8 && (i - 6) < static_cast<int>(m.t.size()) ? m.t[i - 6] : 0.f));
        }
        for (const auto& [r, t, k] : {std::tuple<std::vector<float>, std::vector<float>, ProjectionKind>{{}, {}, ProjectionKind::Pinhole}, {{0}, {}, ProjectionKind::Pinhole}, {{0, 0}, {0, 0}, ProjectionKind::Pinhole}, {std::vector<float>(6, 0), {0, 0}, ProjectionKind::Pinhole}, {{0.01f}, {}, ProjectionKind::DistortedPerspective}, {{}, {0, 0.001f}, ProjectionKind::DistortedPerspective}, {{0.01f, 0, 0, 0, 0, 0}, {0.001f, 0}, ProjectionKind::DistortedPerspective}})
            EXPECT_EQ(resolve_fastgs_lens(make_camera(CameraModelType::PINHOLE, r, t)).value().kind, k);
        for (const auto& ok : {make_camera(CameraModelType::PINHOLE, kOpenCvModels[1].r, kOpenCvModels[1].t), make_camera(CameraModelType::PINHOLE, kFullOpenCv.r, kFullOpenCv.t), make_camera(CameraModelType::FISHEYE, kRadial, {}), make_camera(CameraModelType::THIN_PRISM_FISHEYE, kRadial, kPrism)})
            EXPECT_TRUE(undistortion_supports(ok));

        constexpr std::string_view kOCV = "k1 k2 k3 or k1..k6 and none or both of p1 p2", kIntr = "finite positive focal lengths", kMod = "pinhole, fisheye and thin-prism fisheye cameras only";
        const auto bad = [](const Camera& c, std::string_view reason, bool und = false) {
            const auto l = resolve_fastgs_lens(c);
            EXPECT_TRUE(!l.has_value() && l.error().code() == lfs::ErrorCode::InvalidArgument && l.error().user_message().find(reason) != std::string::npos &&
                        l.error().user_message().find("native_lens") != std::string::npos && undistortion_supports(c) == und);
        };
        for (const auto& [r, t] : {std::pair<std::vector<float>, std::vector<float>>{{0.01f, 0, 0, 0.001f}, {}}, {std::vector<float>(5, 0.01f), {}}, {{}, {0.001f, 0, 0.001f}}, {{0.01f}, {0.001f}}, {std::vector<float>(4, 0), {}}, {{}, {0}}})
            bad(make_camera(CameraModelType::PINHOLE, r, t), kOCV);
        for (const auto& [m, r, t, reason, und] : {std::tuple{CameraModelType::PINHOLE, std::vector<float>{std::nanf("")}, std::vector<float>{}, std::string_view("not finite"), false}, {CameraModelType::EQUIRECTANGULAR, {}, {}, kMod, true}, {CameraModelType::ORTHO, {}, {}, kMod, false}, {CameraModelType::FISHEYE, {0.01f, 0, 0, 0, 0.001f}, {}, "native_lens", false}, {CameraModelType::FISHEYE, kRadial, {0.001f, 0}, "native_lens", false}, {CameraModelType::THIN_PRISM_FISHEYE, kRadial, std::vector<float>(7, 0.001f), "native_lens", false}, {CameraModelType::FISHEYE, {std::nanf("")}, {}, "not finite", false}})
            bad(make_camera(m, r, t), reason, und);
        for (const auto& [m, fx, fy, cx, h] : {std::tuple{CameraModelType::PINHOLE, -50.f, 50.f, 50.f, 100}, {CameraModelType::PINHOLE, 50.f, 0.f, 50.f, 100}, {CameraModelType::PINHOLE, 50.f, 50.f, std::nanf(""), 100}, {CameraModelType::PINHOLE, 50.f, 50.f, 50.f, 0}, {CameraModelType::FISHEYE, -50.f, 50.f, 50.f, 100}})
            bad(make_camera(m, {}, {}, fx, fy, cx, 50, 100, h), kIntr);
        bad(Camera(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 50, 50, 50, 50, Tensor::from_vector({0.01f, 0.02f}, {1, 2}, Device::CPU), Tensor{}, CameraModelType::PINHOLE, "native_lens", "", {}, 100, 100, 0), kOCV);
    }

    TEST(FastGSNativeLens, FisheyeFoldLimitMatchesRadialAndPrismBoundaries) {
        for (int sz : {100, 4000}) {
            const auto open = resolve_fastgs_lens(make_camera(CameraModelType::FISHEYE, {0}, {}, 50, 50, 50, 50, sz, sz)).value();
            const auto fold = resolve_fastgs_lens(make_camera(CameraModelType::FISHEYE, {-0.25f}, {}, 10, 10, 50, 50, sz, sz)).value();
            EXPECT_TRUE(open.domain_limit <= 0.999 * kPi && std::abs(open.domain_limit - 0.999 * kPi) < 1e-6 &&
                        fold.domain_limit < 1.0 / std::sqrt(0.75) && std::abs(fold.domain_limit - 1.0 / std::sqrt(0.75)) < 1e-6);
        }
        const auto prism = resolve_fastgs_lens(make_camera(CameraModelType::THIN_PRISM_FISHEYE, {}, {0, 0, -0.3f, -0.3f})).value();
        const double pb = 1.0 / (0.6 * (std::cos(kPi * 44.0 / 180.0) + std::sin(kPi * 44.0 / 180.0)));
        EXPECT_TRUE(prism.domain_limit <= pb && std::abs(prism.domain_limit - pb) < 1e-6);
        for (const auto& [k, exp, hi] : {std::tuple{std::vector<float>{-0.6700515747070312f, 0.2020360678434372f, 0, 0}, 0.9972697, 0.9975},
                                         std::tuple{std::vector<float>{-0.5859375f, 0.1544952392578125f, -1e-18f, 0}, 16.0 / 15.0, 1.066666664954}}) {
            const double lim = fisheye_radial_limit(k.data());
            const auto l = resolve_fastgs_lens(make_camera(CameraModelType::FISHEYE, k, {}, 500, 500, 500, 500, 1000, 1000)).value();
            const auto ro = ray_at(1.2, 0.3), ri = ray_at(0.9, 0.3);
            EXPECT_TRUE(lim < hi && std::abs(lim - exp) < 1e-6 && l.domain_limit <= lim &&
                        !native::project<double>(l, 500, 500, 500, 500, ro[0], ro[1], ro[2]).valid && native::project<double>(l, 500, 500, 500, 500, ri[0], ri[1], ri[2]).valid);
        }
        int folding = 0;
        for (float k1 : {-0.3f, -0.1f, 0.f, 0.05f})
            for (float k2 : {-0.05f, 0.f, 0.02f, 0.08f})
                for (const auto& [k3, k4] : {std::pair{-0.02f, -0.004f}, std::pair{0.f, 0.f}, std::pair{0.01f, 0.002f}, std::pair{-0.02f, 0.002f}}) {
                    const float k[4] = {k1, k2, k3, k4};
                    const auto slope = [&](double s) { return 1.0 + s * (3.0 * k1 + s * (5.0 * k2 + s * (7.0 * k3 + s * 9.0 * k4))); };
                    const double lim = fisheye_radial_limit(k);
                    ASSERT_TRUE(lim > 0 && lim <= kPi);
                    for (int i = 0; i < 600; ++i)
                        ASSERT_GT(slope(lim * lim * i / 600.0), 0.0);
                    if (lim < kPi && ++folding) {
                        EXPECT_NEAR(slope(lim * lim), 0.0, 1e-9);
                    }
                }
        EXPECT_GT(folding, 15);
    }

    TEST(FastGSNativePerspective, OpenCvRadialAndAnalyticalTangentialFoldLimitsAreExact) {
        const auto margin = [](const float* c, double s) {
            double k[8] = {}, h, dh, ddh, q = (std::copy_n(c, 6, k), lfs::core::detail::opencv_radial(k, s, h, dh, ddh));
            return std::min({q, h * q, h + 2 * s * dh});
        };
        const auto det_at = [](const double* k, double r, double phi) {
            double x, y, xx, xy, yy;
            return lfs::core::detail::opencv_lens(k, r * std::cos(phi), r * std::sin(phi), x, y, xx, xy, yy), xx * yy - xy * xy;
        };
        struct Polar {
            double a, b, rp, psi;
            double at(double c) const { return a * b - 4 * rp * rp + 2 * rp * (a + 3 * b) * c + 16 * rp * rp * c * c; }
            double wc() const { return rp > 0 ? std::clamp(-(a + 3 * b) / (16 * rp), -1.0, 1.0) : -1.0; }
        };
        const auto polar = [](const double* k, double r) -> Polar {
            double h, dh, ddh;
            return lfs::core::detail::opencv_radial(k, r * r, h, dh, ddh), Polar{h + 2 * r * r * dh, h, r * std::hypot(k[6], k[7]), std::atan2(k[6], k[7])};
        };

        const auto narrow = perspective_lens({"narrow", {0.3266996f}, {0.f, -0.33f}}), vtx = perspective_lens({"vertex", {3.25f, -1.5f, 0.375f}, {0.625f, 0.75f}});
        const long double qa = 3.0L * 0.3266996f, qb = 6.0L * 0.33f;
        const double root = static_cast<double>((qb - std::sqrt(qb * qb - 4.0L * qa)) / (2.0L * qa));
        double vk[8];
        std::copy_n(vtx.distortion, 8, vk);
        const auto past = polar(vk, vtx.domain_limit * (1 + 1e-6));
        EXPECT_TRUE(std::abs(perspective_lens(kOpenCvModels[0]).domain_limit - 1.0 / std::sqrt(3.0 * 0.08)) < 1e-6 &&
                    std::abs(perspective_lens(kOpenCvModels[3]).domain_limit - std::sqrt(2.0)) < 1e-6 &&
                    perspective_lens(kOpenCvModels[1]).domain_limit == 100.f && perspective_lens(kFullOpenCv).domain_limit == 100.f &&
                    narrow.domain_limit <= root && narrow.domain_limit > root * (1 - 1e-6) && !project(narrow, {1.1, 0, 1}).valid &&
                    !native::project<float>(narrow, 500, 500, 500, 500, 1.1f, 0, 1).valid && project(narrow, {1.0, 0, 1}).valid &&
                    vtx.domain_limit <= 1.016299832786 && std::abs(vtx.domain_limit - 1.016299832786) < 1e-6 &&
                    past.wc() > -0.98 && det_at(vk, vtx.domain_limit * (1 + 1e-6), past.psi + std::acos(past.wc())) < 0 && past.at(-1.0) > 1e-3);
        for (const auto& [p1, p2] : {std::pair{0.25f, -0.15f}, std::pair{1.f, 1.f}, std::pair{-3.f, 0.5f}, std::pair{0.f, 1e-4f}, std::pair{1e-7f, 0.f}}) {
            const double exp = std::min(100.0, 1.0 / (6.0 * std::hypot(double{p1}, double{p2})));
            const auto l = perspective_lens({"tan", {}, {p1, p2}});
            EXPECT_TRUE(l.domain_limit <= exp && std::abs(l.domain_limit - exp) < 1e-6 * exp);
        }
        std::mt19937_64 rng(20261221);
        const auto uni = [&](double b) { return std::uniform_real_distribution<double>(-b, b)(rng); };
        int rad_fold = 0, tan_tight = 0;
        double worst_id = 0;
        for (int i = 0; i < 150; ++i) {
            const float kf[8] = {static_cast<float>(uni(0.5)), static_cast<float>(uni(0.2)), static_cast<float>(uni(0.05)), static_cast<float>(uni(0.4)),
                                 static_cast<float>(uni(0.1)), static_cast<float>(uni(0.02)), static_cast<float>(uni(0.5)), static_cast<float>(uni(0.5))};
            double k[8], rad = perspective_radial_limit(kf, 100.0), fold = perspective_lens_limit(kf, 100.0);
            std::copy_n(kf, 8, k);
            ASSERT_TRUE(rad > 0 && rad <= 100.0 && fold > 0 && fold <= rad);
            for (int j = 1; j < 200; ++j) {
                const double rr = rad * j / 200.0, rf = fold * j / 200.0, phi = kPi * (j % 17) / 8.5;
                const auto pol = polar(k, rf);
                ASSERT_TRUE(margin(kf, rr * rr) > 0 && pol.at(pol.wc()) > 0);
                if (j == 100) {
                    const double d = det_at(k, rf, phi), pv = pol.at(std::cos(phi - pol.psi));
                    worst_id = std::max(worst_id, std::abs(pv - d) / std::max({std::abs(d), std::abs(pv), 1.0}));
                }
            }
            if (rad < 100.0 && ++rad_fold) {
                EXPECT_LT(margin(kf, rad * rad * (1 + 1e-6)), 1e-5);
            }
            if (fold < rad * (1 - 1e-9) && ++tan_tight) {
                const double r = fold * (1 + 1e-6);
                const auto af = polar(k, fold), pr = polar(k, r);
                EXPECT_LT(det_at(k, r, pr.psi + std::acos(pr.wc())), 1e-5 * (1 + std::abs(af.a * af.b)));
            }
        }
        EXPECT_TRUE(worst_id < 1e-13 && rad_fold > 60 && tan_tight > 50);
    }

    TEST(FastGSNativeProjection, NumericalFoldAndUnprojectionGuards) {
        const auto rej = [](const NativeLens& l, std::initializer_list<std::array<double, 3>> pts) {
            for (const auto& pt : pts) {
                const auto p = project(l, pt);
                EXPECT_TRUE(!p.valid && p.mean_x == kCx && p.mean_y == kCy && std::ranges::all_of(p.j, [](double v) { return v == 0; }));
            }
        };
        const auto gl = [](ProjectionKind k, int idx, float val, bool tan = false) {
            NativeLens l{.kind = k, .num_distortion = 8, .domain_limit = 3.f, .has_prism_or_tangential = tan};
            l.distortion[idx] = val;
            return l;
        };
        const auto fe = make_lens(true, 1.f), fe_f = gl(ProjectionKind::Fisheye, 0, -0.5f),
                   fe_p = gl(ProjectionKind::Fisheye, 6, 0.8f, true), ptan = gl(ProjectionKind::DistortedPerspective, 7, 0.25f, true);
        rej(fe, {{0, 0, -1}, {0, 0, 0}, ray_at(1.2, 0)}), rej(fe_f, {ray_at(1.0, 0)}), rej(fe_p, {{-std::sin(1.0), 0, std::cos(1.0)}}), rej(ptan, {{-1, 0, 1}});
        EXPECT_TRUE(project(fe, ray_at(0.9, 0)).valid && project(fe_f, ray_at(0.7, 0)).valid && project(fe_p, ray_at(1.0, 0)).valid && project(ptan, {1, 0, 1}).valid);
        for (const auto& m : kOpenCvModels) {
            const auto l = perspective_lens(m);
            rej(l, {{0.1, 0.1, -1}, {0.1, 0.1, 0}, {1.0001 * l.domain_limit, 0, 1}});
            EXPECT_TRUE(project(l, {0.9 * std::min<double>(l.domain_limit, 3.0), 0, 1}).valid);
        }
        for (const auto kind : {ProjectionKind::Fisheye, ProjectionKind::DistortedPerspective}) {
            const auto st = gl(kind, 0, 1e30f);
            const auto r = kind == ProjectionKind::Fisheye ? ray_at(1e-3, 0) : std::array{1e-3, 0.0, 1.0};
            const auto pf = native::project<float>(st, 500, 500, 500, 500, static_cast<float>(r[0]), 0, static_cast<float>(r[2]));
            EXPECT_TRUE(native::project<double>(st, 500, 500, 500, 500, r[0], r[1], r[2]).valid && !pf.valid && pf.mean_x == 500.f && pf.mean_y == 500.f);
        }
        const auto cam = make_camera(CameraModelType::PINHOLE, {1.f, -0.25f}, {}, 1000, 1000, 500, 500, 1000, 1000);
        const auto fl = resolve_fastgs_lens(cam).value();
        float3 d;
        ASSERT_TRUE(parent::unproject(native_lens_params(cam, fl), 2500.f, 500.f, fl.domain_limit, d));
        EXPECT_TRUE(std::abs(fl.domain_limit - 1.642151928) < 1e-6 && std::abs(d.x / d.z - 1.089866757) < 1e-5 && d.y == 0.f && !project(fl, {2, 0, 1}).valid);

        const NativeLens eq{.kind = ProjectionKind::Fisheye, .domain_limit = 3.f};
        float gj_f[6], gj0[6] = {1, 0, 0, 0, 0, 0}, gf[3];
        std::ranges::transform(kGradJ, gj_f, [](double v) { return static_cast<float>(v); });
        for (float x : {1.f, 1e3f, 1e9f, 2e9f}) {
            native::project_vjp<float>(eq, native::project<float>(eq, 500, 500, 0, 0, x, 0, x), 500, 500, 0, 0, gj0, 0, gf[0], gf[1], gf[2]);
            EXPECT_NEAR(static_cast<double>(x) * x * gf[0], -250.0, 1e-3);
        }
        for (const auto& l : {make_lens(true), perspective_lens(kFullOpenCv)})
            for (double dist : {1.0, 1e3, 1e6, 1e9}) {
                const std::array<double, 3> pt = {0.7 * dist, -0.4 * dist, 1.3 * dist};
                double gd[3], err = 0, sc = 0;
                native::project_vjp<double>(l, project(l, pt), kFx, kFy, 0, 0, kGradJ, 0, gd[0], gd[1], gd[2]);
                native::project_vjp<float>(l, native::project<float>(l, static_cast<float>(kFx), static_cast<float>(kFy), static_cast<float>(kCx), static_cast<float>(kCy), static_cast<float>(pt[0]), static_cast<float>(pt[1]), static_cast<float>(pt[2])),
                                           static_cast<float>(kFx), static_cast<float>(kFy), 0, 0, gj_f, 0, gf[0], gf[1], gf[2]);
                for (int k = 0; k < 3; ++k)
                    err = std::max(err, std::abs(gf[k] - gd[k])), sc = std::max(sc, std::abs(gd[k]));
                EXPECT_TRUE(sc > 0 && err < 1e-5 * sc);
            }
    }

    TEST(FastGSNativePerspective, FastMathConicUnderflowFarTilesAndCurvatureGradients) {
        const auto l = perspective_lens({"k3", {0, 0, 1e-3f}, {}});
        const auto p0 = native::project<float>(l, 1000, 1000, 500, 500, 0, 0, 1);
        const float cov = p0.j[0] * p0.j[0] * std::exp(30.f), det = cov * cov, rcp = 1.f / det, conic = cov * (rcp < std::numeric_limits<float>::min() ? 0.f : rcp), rsq = 2.f * std::log(0.5f * 255.f);
        EXPECT_TRUE(std::isfinite(det) && rcp < std::numeric_limits<float>::min() && !native::valid_ellipse_diagonals(cov, cov, conic, conic) &&
                    !native::valid_ellipse_diagonals(-1, -1, 1, 1) && !native::valid_ellipse_diagonals(1, 1, 1, std::numeric_limits<float>::infinity()));
        for (float x : {16.f, 20.f, 32.f}) {
            const auto p = native::project<float>(l, 1000, 1000, 500, 500, x, 0, 1);
            const float sc = x == 32.f ? 0.05f : 0.1f, xx = sc * sc * (p.j[0] * p.j[0] + p.j[2] * p.j[2]) + 0.3f, yy = sc * sc * p.j[4] * p.j[4] + 0.3f;
            const float a = yy / (xx * yy), dx = p.mean_x - 500.5f, alpha = 0.5f * std::exp(-0.5f * a * dx * dx), ext = (1.f / a) * std::sqrt(a * rsq), lo = p.mean_x - 0.5f - ext, hi = p.mean_x - 0.5f + ext;
            EXPECT_TRUE(p.valid && native::valid_ellipse_diagonals(xx, yy, a, xx / (xx * yy)) && alpha > 1.f / 255.f && (x != 16.f || std::abs(alpha - 0.180922f) < 1e-6f) &&
                        lo < 0 && (hi >= 0x1p31f) == (x != 16.f) && native::clamp_box_edge(lo) == -1 && native::clamp_box_edge(hi) == 65536 && native::tile_span_in_int_range(lo, hi, 16) == (x != 32.f));
        }
        const float shear = 0.5f * 0.99f * std::sqrt(1e22f * 0.3f) / 0.3f;
        EXPECT_TRUE(!native::tile_span_in_int_range(-shear, 500.f, 16) && !native::tile_span_in_int_range(0, std::nanf(""), 16) &&
                    native::tile_span_in_int_range(-0x1p35f, std::nextafter(0x1p35f, 0.f), 16) && !native::tile_span_in_int_range(0, 0x1p35f, 16));
        NativeLens curv{.kind = ProjectionKind::DistortedPerspective, .num_distortion = 8, .domain_limit = 3.f};
        curv.distortion[0] = 4e19f, curv.distortion[3] = 2e19f;
        constexpr float gj[6] = {0.13f, -0.27f, 0.41f, 0.2f, -0.1f, 0.05f};
        for (const auto& pt : {std::array{0.f, 0.f, 1.f}, std::array{1e-10f, 2e-10f, 1.f}, std::array{3e-10f, 0.f, 1.f}, std::array{0.2f, -0.1f, 1.f}}) {
            const auto p = native::project<float>(curv, 500, 500, 500, 500, pt[0], pt[1], pt[2]);
            float g[3];
            native::project_vjp<float>(curv, p, 500, 500, 0.37f, -0.81f, gj, 0.29f, g[0], g[1], g[2]);
            EXPECT_TRUE(p.valid && std::ranges::all_of(g, [](float v) { return std::isfinite(v); }));
        }
        const float ea = 2.5e19f, ec = 1.3f;
        const auto ed = native::inverse_covariance_grad(ea, 0.f, ec, ea * ec, float3{ea, 2.f, 3.f});
        EXPECT_TRUE(std::abs(ed.x * ea + 1.f) < 1e-6f && std::abs(ed.y * ea + 2.f / ec) < 1e-6f &&
                    std::abs(ed.z + 3.f / (ec * ec)) < 1e-6f);
    }

    TEST(FastGSNativeLens, DepthAnchorRejectsPixelCentreBeyondFold) {
        auto cam = make_camera(CameraModelType::FISHEYE, {-.25f}, {}, 100, 100, 80.2f, .5f, 160, 1, Device::CUDA);
        kernels::DepthCameraProjection proj{.model = int(CameraModelType::FISHEYE),
                                            .native = resolve_fastgs_lens(cam).value()};
        const auto pts = Tensor::from_vector({std::sin(1.13f), 0.f, std::cos(1.13f), 0.f, 0.f, 2.f}, {2, 3}, Device::CUDA);
        const auto w2c = Tensor::eye(4, Device::CUDA), prior = Tensor::ones({1, 160}, Device::CUDA);
        const float lo[3] = {-3, -3, -3}, hi[3] = {3, 3, 3};
        const auto pairs = kernels::collect_depth_anchor_samples(
            pts.ptr<float>(), 2, w2c.ptr<float>(), 100, 100, 80.2f, .5f, prior.ptr<float>(), 160, 1, .01f,
            lo, hi, nullptr, proj, {.min_samples = 1});
        ASSERT_EQ(pairs.size(), 1u);
        EXPECT_FLOAT_EQ(pairs.front().y, 2.f);
    }

    TEST(FastGSNativeLens, ThinPrismCornerAndBeyondNinetyPointCoverage) {
        auto cam = make_camera(CameraModelType::THIN_PRISM_FISHEYE, {0, 0, 0, 0}, {0, 0, -0.1f, -0.1f}, 500, 500, 500, 500, 1000, 1000, Device::CUDA);
        const auto lens = resolve_fastgs_lens(cam).value();
        const auto ray = ray_at(1.8, kPi / 4.0);
        const auto p = native::project<double>(lens, 500, 500, 500, 500, ray[0], ray[1], ray[2]);
        auto model = single_gaussian({static_cast<float>(ray[0]), static_cast<float>(ray[1]), static_cast<float>(ray[2])}, 0.003f, 1.f);
        const auto c = centroid(fastgs_render(cam, model).alpha, 1000);
        EXPECT_TRUE(lens.has_prism_or_tangential && lens.domain_limit > 3.f && p.valid && std::abs(p.mean_x - 974.3961) < 1e-3 && std::abs(p.mean_y - 974.3961) < 1e-3 &&
                    std::abs(p.jd_xx * p.jd_yy - p.jd_xy * p.jd_yx - 0.49088) < 1e-4 && c[2] > 1.0 && std::abs(c[0] - p.mean_x) < 0.05 && std::abs(c[1] - p.mean_y) < 0.05);

        const auto fe = resolve_fastgs_lens(gpu_camera(kFisheye)).value();
        MeshMaskCamera mc{.fx = kGpuFx, .fy = kGpuFy, .cx = kGpuCx, .cy = kGpuCy, .width = kWidth, .height = kHeight};
        const auto cov = [&](const std::vector<float>& pts, bool ul) {
            const auto m = Tensor::from_vector(pts, {pts.size() / 3, 3}, Device::CUDA);
            return (ul ? splat_point_coverage(m, mc, 1, 0, fe) : splat_point_coverage(m, mc, 1, 0)).cpu().to_vector_uint8();
        };
        const auto r = ray_at(100.0 * kPi / 180.0, 0.2);
        const std::vector<float> behind = {2.f * static_cast<float>(r[0]), 2.f * static_cast<float>(r[1]), 2.f * static_cast<float>(r[2])};
        const auto q = native::project<double>(fe, kGpuFx, kGpuFy, kGpuCx, kGpuCy, behind[0], behind[1], behind[2]);
        const auto lmask = cov(behind, true);
        EXPECT_TRUE(lmask[static_cast<size_t>(std::floor(q.mean_y)) * kWidth + static_cast<size_t>(std::floor(q.mean_x))] == 1 &&
                    std::ranges::count(lmask, uint8_t{1}) == 5 && std::ranges::count(cov(behind, false), uint8_t{1}) == 0 && std::ranges::count(cov({0, 0, -2}, true), uint8_t{1}) == 0);
    }

    TEST(FastGSNativeLens, InverseRaysAndValidityCacheGateRenderedTiles) {
        constexpr int sz = 1000;
        for (const auto m : {CameraModelType::FISHEYE, CameraModelType::PINHOLE}) {
            auto cam = make_camera(m, {-0.08f}, {}, 500, 500, 500, 500, sz, sz, Device::CUDA);
            const auto l = resolve_fastgs_lens(cam).value();
            const auto ray = m == CameraModelType::FISHEYE ? ray_at(1.6, kPi / 4.0) : std::array{1.6 * std::cos(kPi / 4.0), 1.6 * std::sin(kPi / 4.0), 1.0};
            const auto p = native::project<double>(l, 500, 500, 500, 500, ray[0], ray[1], ray[2]);
            auto rays = Tensor::empty({size_t{sz}, size_t{sz}, 3}, Device::CUDA), val = Tensor::empty({size_t{sz}, size_t{sz}}, Device::CUDA, DataType::UInt8);
            launch_lens_rays(rays.ptr<float>(), val.ptr<uint8_t>(), native_lens_params(cam, l), l.domain_limit, 0, 0, sz, sz, nullptr);
            const auto shared = native_lens_validity(cam, l, nullptr).cpu().to_vector_uint8(), valid = val.cpu().to_vector_uint8();
            const auto dirs = rays.cpu().to_vector();
            ASSERT_TRUE(std::abs(l.domain_limit - 2.0412415) < 1e-6 && p.valid && std::abs(p.mean_x - 949.83305) < 1e-4 &&
                        std::abs(p.mean_y - 949.83305) < 1e-4 && shared == valid && valid[949 * sz + 949] == 1);
            const double edge = 500.0 * l.domain_limit * (1 + static_cast<double>(l.distortion[0]) * l.domain_limit * l.domain_limit);
            int unreached = 0, outside = 0;
            double worst = 0;
            for (int i = 0; i < sz * sz; ++i) {
                const int x = i % sz, y = i / sz;
                if (const double rad = std::hypot(x + 0.5 - 500, y + 0.5 - 500); std::abs(rad - edge) > 0.5)
                    outside += (rad < edge) != (valid[i] != 0);
                if (!valid[i] && ++unreached)
                    continue;
                const auto q = native::project<double>(l, 500, 500, 500, 500, dirs[3 * i], dirs[3 * i + 1], dirs[3 * i + 2]);
                ASSERT_TRUE(q.valid);
                worst = std::max(worst, std::hypot(q.mean_x - (x + 0.5), q.mean_y - (y + 0.5)));
            }
            auto refit = l;
            refit.domain_limit = 1.5f;
            const auto first = native_lens_validity(cam, l, nullptr), narrow = native_lens_validity(cam, refit, nullptr);
            const auto nv = narrow.cpu().to_vector_uint8();
            EXPECT_TRUE(outside == 0 && unreached > 1000 && worst < 0.02 && native_lens_validity(cam, l, nullptr).data_ptr() == first.data_ptr() &&
                        narrow.data_ptr() != first.data_ptr() && nv[949 * sz + 949] == 0 && nv[500 * sz + 500] == 1);
            FastRasterizeContext ctx;
            ctx.forward_ctx.lens = l;
            for (const auto& [x0, y0, w, h] : {std::array{0, 0, sz, sz}, std::array{688, 640, 312, 360}}) {
                ctx.tile_x_offset = x0, ctx.tile_y_offset = y0, ctx.width = w, ctx.height = h;
                const auto gate = native_render_validity(cam, ctx, nullptr);
                const auto vals = gate.cpu().to_vector();
                int diff = 0, zeros = 0;
                for (int i = 0; i < w * h; ++i)
                    diff += vals[i] != (shared[static_cast<size_t>(y0 + i / w) * sz + x0 + i % w] ? 1.f : 0.f), zeros += vals[i] == 0.f;
                EXPECT_TRUE(gate.dtype() == DataType::Float32 && gate.shape() == TensorShape({size_t(h), size_t(w)}) && diff == 0 && zeros > 100);
                const auto gate_u8 = native_render_validity(cam, ctx, nullptr, DataType::UInt8);
                EXPECT_EQ(gate_u8.dtype(), DataType::UInt8);
                EXPECT_TRUE(gate_u8.is_contiguous());
                if (x0 == 0 && y0 == 0 && w == sz && h == sz)
                    EXPECT_EQ(gate_u8.data_ptr(), first.data_ptr());
            }
            ctx.forward_ctx.lens = NativeLens{};
            EXPECT_FALSE(native_render_validity(cam, ctx, nullptr).is_valid());
        }
    }

    // A scaled render covers the whole view with fewer pixels. Taking the camera-sized mask's top-left corner for it has
    // the right shape and the wrong pixels.
    TEST(FastGSNativeLens, ValidityOfScaledRendersCoversTheWholeLensCircle) {
        constexpr int n = 512;
        for (const auto m : {CameraModelType::FISHEYE, CameraModelType::PINHOLE}) {
            auto cam = make_camera(m, {-.08f}, {}, 180, 180, 256, 256, n, n, Device::CUDA);
            auto model = single_gaussian({0, 0, 1}, 1.f, 1.f);
            auto bg = Tensor::zeros({3}, Device::CUDA);
            // One render at a time may hold the rasterizer arena, so each context ends here.
            const auto render_validity = [&](std::array<int, 4> tile, int full_w, int full_h, DataType dtype = DataType::UInt8) {
                auto result = fast_rasterize_forward(cam, model, bg, tile[0], tile[1], tile[2], tile[3], false, {}, false, true,
                                                     1.f, false, nullptr, false, full_w, full_h);
                if (!result)
                    throw std::runtime_error(lfs::format_for_developer(result.error()));
                const auto& ctx = result->second;
                EXPECT_EQ(ctx.full_width, full_w > 0 ? full_w : n);
                EXPECT_EQ(ctx.full_height, full_h > 0 ? full_h : n);
                return std::pair{native_render_validity(cam, ctx, nullptr, dtype), ctx.forward_ctx.lens};
            };

            const auto [unscaled, lens] = render_validity({}, 0, 0);
            const auto full_mask = native_lens_validity(cam, lens, nullptr);
            EXPECT_EQ(unscaled.data_ptr(), full_mask.data_ptr());
            const auto full = full_mask.cpu().to_vector_uint8();
            const double limit = lens.domain_limit, circle = 180.0 * limit * (1.0 - 0.08 * limit * limit);

            for (const int factor : {2, 4}) {
                SCOPED_TRACE(factor);
                const int size = n / factor;
                std::vector<uint8_t> expected(static_cast<size_t>(size) * size, 1);
                int cropped_differently = 0;
                for (int y = 0; y < size; ++y)
                    for (int x = 0; x < size; ++x) {
                        auto& valid = expected[static_cast<size_t>(y) * size + x];
                        for (int i = 0; i < factor * factor; ++i)
                            valid &= full[static_cast<size_t>(y * factor + i / factor) * n + x * factor + i % factor];
                        cropped_differently += valid != full[static_cast<size_t>(y) * n + x];
                    }
                ASSERT_GT(cropped_differently, size * size / 10);

                const auto gate = render_validity({}, size, size).first;
                ASSERT_TRUE(gate.dtype() == DataType::UInt8 && gate.is_contiguous() &&
                            gate.shape() == TensorShape({size_t(size), size_t(size)}));
                const auto values = gate.cpu().to_vector_uint8();
                EXPECT_EQ(values, expected);
                // Later renders of this size reuse the mask instead of filtering the camera's again.
                EXPECT_EQ(render_validity({}, size, size).first.data_ptr(), gate.data_ptr());
                // The lens circle keeps its centre and shrinks with the render.
                int off_circle = 0;
                for (int i = 0; i < size * size; ++i) {
                    const double r = std::hypot(i % size + 0.5 - size / 2.0, i / size + 0.5 - size / 2.0);
                    if (std::abs(r - circle / factor) > 1.5)
                        off_circle += (r < circle / factor) != (values[i] != 0);
                }
                EXPECT_EQ(off_circle, 0);
                const auto weights = render_validity({}, size, size, DataType::Float32).first.cpu().to_vector();
                EXPECT_TRUE(std::ranges::equal(weights, expected, {}, {}, [](uint8_t v) { return static_cast<float>(v); }));

                // A tile of the scaled render takes its part of the scaled mask.
                const int x0 = size / 2 + 16, y0 = 16, tile_w = size / 4, tile_h = size / 2;
                const auto tile = render_validity({x0, y0, tile_w, tile_h}, size, size).first.cpu().to_vector_uint8();
                ASSERT_EQ(tile.size(), static_cast<size_t>(tile_w) * tile_h);
                int tile_diff = 0;
                for (int i = 0; i < tile_w * tile_h; ++i)
                    tile_diff += tile[i] != expected[static_cast<size_t>(y0 + i / tile_w) * size + x0 + i % tile_w];
                EXPECT_EQ(tile_diff, 0);
            }

            // Sizes that do not divide the camera's: a pixel counts only if everything under it is valid.
            const auto odd = render_validity({}, 171, 127).first.cpu().to_vector_uint8();
            ASSERT_EQ(odd.size(), size_t{171} * 127);
            int wrongly_valid = 0;
            for (int y = 0; y < 127; ++y)
                for (int x = 0; x < 171; ++x)
                    for (int v = y * n / 127; odd[static_cast<size_t>(y) * 171 + x] && v < ((y + 1) * n + 126) / 127; ++v)
                        for (int u = x * n / 171; u < ((x + 1) * n + 170) / 171; ++u)
                            wrongly_valid += full[static_cast<size_t>(v) * n + u] == 0;
            EXPECT_EQ(wrongly_valid, 0);
            EXPECT_EQ(odd[static_cast<size_t>(63) * 171 + 85], 1);
        }
    }

    // The forward reserves the backward's optional helpers on request only: a frame that cannot hold them must fail
    // there, where training retries, and frames without them must not grow.
    TEST(FastGSNativeRender, ForwardReservesOptionalBackwardHelpersOnRequest) {
        const auto aligned = [](size_t bytes) { return (bytes + 255) / 256 * 256; };
        auto bg = Tensor::zeros({3}, Device::CUDA);
        for (const int sh_degree : {0, 3}) {
            SCOPED_TRACE(sh_degree);
            auto cam = gpu_camera(kFisheye);
            auto model = make_ring_splats(4096, sh_degree);
            const auto reserved = [&](bool color_mean, bool edge) {
                auto result = fast_rasterize_forward(cam, model, bg, 0, 0, 0, 0, false, {}, false, true, 1.f, false, nullptr,
                                                     false, 0, 0, color_mean, edge);
                if (!result)
                    throw std::runtime_error(lfs::format_for_developer(result.error()));
                const auto& ctx = result->second.forward_ctx;
                return std::pair{fast_lfs::rasterization::phase_memory(ctx).backward_scratch_bytes,
                                 static_cast<size_t>(ctx.n_visible)};
            };
            const auto [base, n_visible] = reserved(false, false);
            ASSERT_GT(n_visible, 0u);
            const size_t color_mean = sh_degree > 0 ? aligned(n_visible * 3 * sizeof(float)) : 0;
            const size_t edge = aligned(n_visible * sizeof(float));
            EXPECT_EQ(reserved(true, false).first, base + color_mean);
            EXPECT_EQ(reserved(false, true).first, base + edge);
            EXPECT_EQ(reserved(true, true).first, base + color_mean + edge);
        }
    }

    TEST(FastGSNativeRender, FilteringModesAndGutParity) {
        const auto sum_a = [](const Render& r) { return std::accumulate(r.alpha.begin(), r.alpha.end(), 0.0); };
        for (const auto lt : kNativeLenses) {
            auto cam = gpu_camera(lt);
            constexpr std::array<float, 3> pt = {1.1f, -0.6f, 1.6f};
            constexpr float sc = 0.15f;
            auto model = single_gaussian(pt, sc, 0.f);
            const auto plain = fastgs_render(cam, model, false, 1), mip = fastgs_render(cam, model, true, 1),
                       bare = fastgs_render(cam, model, false, 0), bmip = fastgs_render(cam, model, true, 0);
            const auto p = native::project<double>(resolve_fastgs_lens(cam).value(), kGpuFx, kGpuFy, kGpuCx, kGpuCy, pt[0], pt[1], pt[2]);
            double c[3] = {};
            for (int i = 0; i < 3; ++i)
                c[0] += p.j[i] * p.j[i] * sc * sc, c[1] += p.j[i] * p.j[3 + i] * sc * sc, c[2] += p.j[3 + i] * p.j[3 + i] * sc * sc;
            const auto det = [&](double k) { return (c[0] + k) * (c[2] + k) - c[1] * c[1]; };
            const double base = sum_a(bare);
            EXPECT_TRUE(det(0) > 1.0 && base > 0.0 && std::abs(sum_a(plain) / base - std::sqrt(det(0.3) / det(0))) < 0.015 &&
                        std::abs(sum_a(mip) / base - 1.0) < 0.015 && *std::ranges::max_element(mip.alpha) < *std::ranges::max_element(plain.alpha));
            for (size_t i = 0; i < bare.alpha.size(); ++i)
                EXPECT_LE(std::abs(bmip.alpha[i] - bare.alpha[i]), 1e-6f);

            constexpr int sz = 1280;
            constexpr float fx = 300, fy = 296, cx = 641, cy = 637;
            auto bg = Tensor::zeros({3}, Device::CUDA);
            for (const auto& fpt : {std::array{2.4f, 1.1f, 2.5f}, std::array{3.0f, -1.2f, -1.1f}}) {
                if (lt == kOpenCv && fpt[2] < 0)
                    continue;
                auto fcam = gpu_camera(lt, fx, fy, cx, cy, sz, sz);
                auto fmod = single_gaussian(fpt, 0.015f, 1.f);
                const auto fast = fastgs_render(fcam, fmod);
                const auto fp = native::project<double>(resolve_fastgs_lens(fcam).value(), fx, fy, cx, cy, fpt[0], fpt[1], fpt[2]);
                const auto gut = gsplat_rasterize(fcam, fmod, bg, 1.f, false, GsplatRenderMode::RGB_D, true);
                const auto ga = gut.alpha.cpu().to_vector(), gd = gut.depth.cpu().to_vector();
                const auto a = centroid(fast.alpha, sz), b = centroid(ga, sz);
                const auto pk = static_cast<size_t>(std::ranges::max_element(fast.alpha) - fast.alpha.begin());
                EXPECT_TRUE(a[2] > 0 && b[2] > 0 && std::abs(a[0] - fp.mean_x) < 0.02 && std::abs(a[1] - fp.mean_y) < 0.02 && std::abs(a[0] - b[0]) < 0.1 &&
                            std::abs(a[1] - b[1]) < 0.1 && std::abs(fast.depth[pk] / fast.alpha[pk] - fp.depth) < 1e-4 * fp.depth && std::abs(gd[pk] / ga[pk] - fp.depth) < 1e-3 * fp.depth);
            }
        }
    }

    TEST(FastGSNativeRender, UndilatedPlaneMatchesInverseRayDifferential) {
        auto bg = Tensor::zeros({3}, Device::CUDA);
        for (const auto lt : kNativeLenses) {
            auto cam = gpu_camera(lt);
            const auto lens = resolve_fastgs_lens(cam).value();
            const auto params = native_lens_params(cam, lens);
            for (float angle : {0.f, 1e-5f, 0.244f, 0.246f, 0.6f, 1.55334f, float(kPi / 2), 1.72f}) {
                if (lt == kOpenCv && angle > 1.f)
                    continue;
                const float x = 2.f * std::sin(angle), z = angle == float(kPi / 2) ? 0.f : 2.f * std::cos(angle);
                auto model = single_gaussian({x, 0.f, z}, {std::log(.16f), std::log(.08f), std::log(.08f)});
                auto [out, ctx] = fastgs_forward(cam, model, bg, false, true, 0.f, {}, true);
                ASSERT_EQ(ctx.forward_ctx.n_visible, 1);
                float3 plane{};
                ASSERT_EQ(cudaMemcpy(&plane, ctx.forward_ctx.depth_planes, sizeof(plane), cudaMemcpyDeviceToHost), cudaSuccess);
                const auto p = native::project(lens, kGpuFx, kGpuFy, kGpuCx, kGpuCy, x, 0.f, z);
                EXPECT_NEAR(plane.x, p.inv_depth, 1e-6f);
                const auto inverse_depth = [&](float du, float dv) {
                    float3 r{};
                    EXPECT_TRUE(parent::unproject(params, p.mean_x + du, p.mean_y + dv, lens.domain_limit, r));
                    // The x variance is four times the other two.
                    return (.25f * x * r.x + z * r.z) / ((.25f * x * x + z * z) * (lt == kOpenCv ? r.z : 1.f));
                };
                constexpr float h = .05f;
                EXPECT_NEAR(plane.y, (inverse_depth(h, 0.f) - inverse_depth(-h, 0.f)) / (2.f * h), 3e-5f);
                EXPECT_NEAR(plane.z, (inverse_depth(0.f, h) - inverse_depth(0.f, -h)) / (2.f * h), 3e-5f);
            }
        }
    }

    TEST(FastGSNativeRender, GradientsMatchFiniteDifferences) {
        constexpr size_t px = static_cast<size_t>(kWidth) * kHeight;
        auto bg = Tensor::zeros({3}, Device::CUDA);
        for (const auto lt : kNativeLenses)
            for (const auto& [pt, ls, rot, logit, surf] : {std::tuple{std::array{0.45f, -0.3f, 1.4f}, std::array{-1.6f, -1.1f, -2.0f}, std::array{0.82f, 0.31f, -0.24f, 0.41f}, 0.2f, false},
                                                           {std::array{0.45f, -0.3f, 1.4f}, std::array{-1.6f, -1.1f, -2.0f}, std::array{0.82f, 0.31f, -0.24f, 0.41f}, 0.2f, true},
                                                           {std::array{1.55f, 0.55f, -0.45f}, std::array{-1.8f, -2.1f, -1.6f}, std::array{0.6f, -0.5f, 0.35f, 0.2f}, -0.1f, true},
                                                           {std::array{0.04f, 0.03f, 1.6f}, std::array{-1.8f, -1.3f, -1.5f}, std::array{0.9f, 0.1f, 0.3f, -0.2f}, 0.4f, true}}) {
                if (lt == kOpenCv && pt[2] < 0)
                    continue;
                auto cam = gpu_camera(lt);
                const auto p = native::project<double>(resolve_fastgs_lens(cam).value(), kGpuFx, kGpuFy, kGpuCx, kGpuCy, pt[0], pt[1], pt[2]);
                const double n = std::hypot(std::hypot(rot[0], rot[1]), std::hypot(rot[2], rot[3])), w = rot[0] / n, qx = rot[1] / n, qy = rot[2] / n, qz = rot[3] / n;
                const double r[9] = {1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - w * qz), 2 * (qx * qz + w * qy), 2 * (qx * qy + w * qz),
                                     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - w * qx), 2 * (qx * qz - w * qy), 2 * (qy * qz + w * qx), 1 - 2 * (qx * qx + qy * qy)};
                double s2[3] = {0.3, 0, 0.3};
                for (int k = 0; k < 3; ++k) {
                    const double ek = std::exp(ls[k]), j0 = (p.j[0] * r[k] + p.j[1] * r[3 + k] + p.j[2] * r[6 + k]) * ek, j1 = (p.j[3] * r[k] + p.j[4] * r[3 + k] + p.j[5] * r[6 + k]) * ek;
                    s2[0] += j0 * j0, s2[1] += j0 * j1, s2[2] += j1 * j1;
                }
                const double det = s2[0] * s2[2] - s2[1] * s2[1];
                std::vector<float> wi(3 * px), wd(px);
                for (size_t i = 0; i < px; ++i) {
                    const double dx = i % kWidth + 0.5 - p.mean_x, dy = i / kWidth + 0.5 - p.mean_y, u = dx / 4, v = dy / 4,
                                 win = std::exp(-0.5 * (s2[2] * dx * dx - 2 * s2[1] * dx * dy + s2[0] * dy * dy) / (0.36 * det));
                    wd[i] = static_cast<float>(win * (0.4 + 0.3 * v - 0.25 * u));
                    for (int ch = 0; ch < 3; ++ch)
                        wi[ch * px + i] = static_cast<float>(win * (0.6 - 0.2 * ch + 0.5 * u - 0.3 * v + 0.2 * u * v));
                }
                auto model = single_gaussian(pt, ls, rot, logit, 0.45f);
                AdamOptimizer opt(model, {.lr = 0, .param_lrs = {}});
                opt.allocate_gradients(), opt.zero_grad(1);
                auto [out, ctx] = fastgs_forward(cam, model, bg, false, true, 1.f, {}, surf);
                const auto fa = out.alpha.cpu().to_vector(), fd = out.depth.cpu().to_vector();
                for (size_t i = 0; i < px; ++i)
                    if (fa[i] > 0.f) {
                        ASSERT_GE(fd[i] / fa[i], .665 * p.depth);
                        ASSERT_LE(fd[i] / fa[i], 2.001 * p.depth);
                    }
                fast_rasterize_backward(ctx, Tensor::from_vector(wi, {3, size_t{kHeight}, size_t{kWidth}}, Device::CUDA), model, opt, {}, {},
                                        DensificationType::None, 1, {}, Tensor::from_vector(wd, {size_t{kHeight}, size_t{kWidth}}, Device::CUDA), {}, true);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                for (const auto& [type, t] : std::array<std::pair<ParamType, Tensor*>, 4>{{{ParamType::Means, &model.means()}, {ParamType::Scaling, &model.scaling_raw()}, {ParamType::Rotation, &model.rotation_raw()}, {ParamType::Opacity, &model.opacity_raw()}}}) {
                    const auto an = opt.get_grad(type).cpu().to_vector(), orig = t->cpu().to_vector();
                    std::vector<double> num(orig.size());
                    double sc = 0;
                    for (size_t k = 0; k < orig.size(); ++k) {
                        const auto at = [&](float v) {
                            EXPECT_EQ(cudaMemcpy(t->ptr<float>() + k, &v, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
                            const auto ren = fastgs_render(cam, model, false, 1.f, {}, surf);
                            return std::inner_product(wi.begin(), wi.end(), ren.image.begin(), 0.0) + std::inner_product(wd.begin(), wd.end(), ren.depth.begin(), 0.0);
                        };
                        const float pl = orig[k] + 1e-3f, mn = orig[k] - 1e-3f;
                        num[k] = (at(pl) - at(mn)) / (static_cast<double>(pl) - mn), at(orig[k]), sc = std::max(sc, std::abs(num[k]));
                    }
                    ASSERT_GT(sc, 1e-3);
                    for (size_t k = 0; k < num.size(); ++k)
                        EXPECT_NEAR(an[k], num[k], 2e-2 * sc);
                }
            }
    }

    TEST(FastGSNativeRender, TilesMatchTheFullFrame) {
        constexpr size_t px = static_cast<size_t>(kWidth) * kHeight;
        for (const auto lt : kNativeLenses) {
            const bool arc = lt == kOpenCv;
            auto model = make_ring_splats(96, 0, arc);
            auto cam = gpu_camera(lt, kGpuFx * (arc ? 3.f : 1.f), kGpuFy * (arc ? 3.f : 1.f));
            const auto full = fastgs_render(cam, model);
            ASSERT_GT(std::accumulate(full.alpha.begin(), full.alpha.end(), 0.0), 100.0);
            for (const auto& tile : {std::array{0, 0, 48, 48}, std::array{48, 0, 48, 48}, std::array{0, 48, 48, 32}, std::array{48, 48, 48, 32}}) {
                const auto part = fastgs_render(cam, model, false, 1.f, tile);
                const size_t tp = static_cast<size_t>(tile[2]) * tile[3];
                float ae = 0, ie = 0, de = 0;
                for (size_t i = 0; i < tp; ++i) {
                    const size_t f = (i / tile[2] + tile[1]) * kWidth + i % tile[2] + tile[0];
                    ae = std::max(ae, std::abs(part.alpha[i] - full.alpha[f])), de = std::max(de, std::abs(part.depth[i] - full.depth[f]) / std::max(1.f, std::abs(full.depth[f])));
                    for (size_t ch = 0; ch < 3; ++ch)
                        ie = std::max(ie, std::abs(part.image[ch * tp + i] - full.image[ch * px + f]));
                }
                EXPECT_TRUE(ae < 1e-4f && ie < 1e-4f && de < 1e-4f);
            }
        }
    }

    TEST(FastGSNativeRender, DistortedPerspectiveCullsGrazingOffFrustumSplats) {
        auto cam = gpu_camera(kOpenCv);
        auto grazing = single_gaussian({-2.35f, 0.f, 0.056f}, {-2.f, -2.f, -2.f});
        const auto off = fastgs_render(cam, grazing);
        EXPECT_EQ(std::accumulate(off.alpha.begin(), off.alpha.end(), 0.0), 0.0);
        auto on_sensor = single_gaussian({0.5f, -0.3f, 2.f}, {-2.f, -2.f, -2.f});
        const auto on = fastgs_render(cam, on_sensor);
        EXPECT_GT(std::accumulate(on.alpha.begin(), on.alpha.end(), 0.0), 1.0);
    }

    TEST(FastGSNativeRender, DistortedPerspectiveCullsWideAnglePolynomialBlowupAndShortAxisStreaks) {
        // Wide-angle 16:9 OPENCV calibration (k1 < 0, k2 > 0) whose radial polynomial never folds
        // (physical domain_limit == 100) and grows rapidly past the sensor corners (max_r ~ 1.62).
        auto cam = make_camera(CameraModelType::PINHOLE, {-0.207f, 0.039f}, {0.f, 0.f},
                               94.65f, 94.65f, 97.09f, 53.57f, 192, 108, Device::CUDA);
        // 1. Splat in the extrapolated polynomial blowup zone (r = 2.72, far below bottom-right):
        // previously 1.5*max_r+0.5=2.93 admitted it with a ~7x inflated Jacobian, streaking across center.
        auto blowup = single_gaussian({1.4f, 2.95f, 1.2f}, {-0.7f, -0.7f, -0.7f});
        const auto blowup_out = fastgs_render(cam, blowup);
        EXPECT_EQ(std::accumulate(blowup_out.alpha.begin(), blowup_out.alpha.end(), 0.0), 0.0);

        // 2. Splat well below the 16:9 bottom edge (b = 1.60 < diagonal corner r = 1.62, yet > 2x past
        // vertical half-FOV): must be culled by the rectangular distorted-space clip box.
        auto below_short_axis = single_gaussian({0.f, 1.60f, 1.0f}, {-0.7f, -0.7f, -0.7f});
        const auto short_out = fastgs_render(cam, below_short_axis);
        EXPECT_EQ(std::accumulate(short_out.alpha.begin(), short_out.alpha.end(), 0.0), 0.0);

        // 3. On-sensor near-corner splat still renders cleanly with full alpha contribution.
        auto near_corner = single_gaussian({1.25f, 0.68f, 1.0f}, {-1.5f, -1.5f, -1.5f});
        const auto corner_out = fastgs_render(cam, near_corner);
        EXPECT_GT(std::accumulate(corner_out.alpha.begin(), corner_out.alpha.end(), 0.0), 1.0);
    }

    TEST(FastGSNativeRender, FisheyeRearHemisphereSplatBoundedToPhysicalSupportCone) {
        // Wide-angle 190 deg THIN_PRISM_FISHEYE lens matching typical dual-fisheye capture geometry.
        auto cam = gpu_camera(kThinPrism, 110.f, 110.f, 192.f, 192.f, 384, 384);
        // 1. Rear-hemisphere splat at theta = 162 deg, depth = 1.5 m, physical 3-sigma radius = 0.66 m
        // (~26 deg half-angle): its true 3D support stays behind theta > 135 deg and must never leak
        // across the visible lower hemisphere (theta <= 95 deg) due to linearized EWA Jacobian blowup.
        const float th_rear = 162.f * 3.1415926535f / 180.f;
        auto rear = single_gaussian({0.f, 1.5f * std::sin(th_rear), 1.5f * std::cos(th_rear)},
                                    {std::log(0.12f), std::log(0.22f), std::log(0.02f)},
                                    {1.f, 0.f, 0.f, 0.f}, 2.f);
        const auto rear_out = fastgs_render(cam, rear);
        EXPECT_EQ(std::accumulate(rear_out.alpha.begin(), rear_out.alpha.end(), 0.0), 0.0);

        // 2. Legitimate near-seam splat at theta = 85 deg on the visible disk still renders normally.
        const float th_seam = 85.f * 3.1415926535f / 180.f;
        auto seam = single_gaussian({0.f, 1.5f * std::sin(th_seam), 1.5f * std::cos(th_seam)},
                                    {std::log(0.05f), std::log(0.05f), std::log(0.05f)},
                                    {1.f, 0.f, 0.f, 0.f}, 2.f);
        const auto seam_out = fastgs_render(cam, seam);
        EXPECT_GT(std::accumulate(seam_out.alpha.begin(), seam_out.alpha.end(), 0.0), 5.0);

        // 3. Conservative rear-hemisphere rim clip at diagonal azimuth (theta = 1.68 rad, az = 47 deg):
        // circumscribed 16-gon must preserve physically valid rim contributions (> 1/255) on diagonal pixels.
        auto diag_cam = make_camera(CameraModelType::FISHEYE, {0.f, 0.f, 0.f, 0.f}, {},
                                    1101.f, 1101.f, 1920.f, 1920.f, 3840, 3840, Device::CUDA);
        const float th_diag = 1.68f;
        const float az_diag = 47.f * 3.1415926535f / 180.f;
        auto diag_splat = single_gaussian(
            {std::sin(th_diag) * std::cos(az_diag), std::sin(th_diag) * std::sin(az_diag), std::cos(th_diag)},
            {std::log(0.05f), std::log(0.05f), std::log(0.05f)},
            {1.f, 0.f, 0.f, 0.f}, std::log(0.9f / 0.1f));
        const auto diag_out = fastgs_render(diag_cam, diag_splat);
        const float px_alpha = diag_out.alpha[size_t{3390} * 3840 + 2927];
        EXPECT_GT(px_alpha, 0.004f);

        // 4. Rear-hemisphere antipode-wrapping off-sensor splats (non-enclosing: d_mahal2 > k2,
        // cone stays strictly outside the sensor corner radius) must NEVER bleed onto visible pixels.
        for (const float sigma : {0.0929f, 0.0930f, 0.15f}) {
            const float th_wrap = 2.70f;
            auto wrap_splat = single_gaussian(
                {0.f, std::sin(th_wrap), std::cos(th_wrap)},
                {std::log(sigma), std::log(sigma), std::log(sigma)},
                {1.f, 0.f, 0.f, 0.f}, std::log(0.9f / 0.1f));
            const auto wrap_out = fastgs_render(cam, wrap_splat);
            EXPECT_EQ(std::accumulate(wrap_out.alpha.begin(), wrap_out.alpha.end(), 0.0), 0.0)
                << "rear antipode-wrapping/enclosing splat bled with sigma=" << sigma;
        }

        // 5. Elongated on-sensor rear-hemisphere Gaussians whose bounding sphere encloses the camera
        // or reaches the antipode, while the actual oriented ellipsoid stays compact and visible,
        // must NOT be falsely culled (ray-aligned along u at theta=1.68 rad, azimuth=0).
        {
            // Rotate local +X axis onto u = (sin(th), 0, cos(th)) via Ry(th - pi/2).
            const float half_rot = 0.5f * (th_diag - 1.5707963268f);
            const std::array<float, 4> q_ray = {std::cos(half_rot), 0.f, std::sin(half_rot), 0.f};
            for (const float long_sigma : {0.295f, 0.300f}) {
                auto elongated = single_gaussian(
                    {std::sin(th_diag), 0.f, std::cos(th_diag)},
                    {std::log(long_sigma), std::log(0.005f), std::log(0.005f)},
                    q_ray, std::log(0.9f / 0.1f));
                const auto elong_out = fastgs_render(diag_cam, elongated);
                // Center projects to (1920 + 1101 * 1.68, 1920) = (3769.68, 1920).
                const float center_alpha = elong_out.alpha[size_t{1920} * 3840 + 3770];
                EXPECT_GT(center_alpha, 0.5f)
                    << "legitimate elongated on-sensor rear fisheye splat falsely culled at sigma=" << long_sigma;
            }
        }

        // 6. Oblique asymmetric tangential-ray rear fisheye Gaussian (long axis halfway between u_dir
        // and e_tan): strongly asymmetric s_tan bounds must still capture the interior X extremum at
        // azimuth 0 without culling the on-sensor Gaussian center.
        {
            // Build orthonormal basis with col0 = (u_dir + e_tan)/sqrt(2), col2 = e_rad, col1 = col2 x col0.
            // Here u_dir = (sin(th), 0, cos(th)), e_tan = (0, 1, 0), e_rad = (-cos(th), 0, sin(th)).
            // Rotating Ry(th - pi/2) maps +X -> u_dir, +Y -> e_tan, +Z -> -e_rad; then Rz(pi/4) tilts +X
            // halfway toward +Y (e_tan).
            const float ha = 0.5f * (th_diag - 1.5707963268f);
            const float hb = 0.5f * (3.1415926535f * 0.25f);
            // Quaternion product q_y(ha) * q_z(hb):
            const std::array<float, 4> q_oblique = {
                std::cos(ha) * std::cos(hb),
                std::sin(ha) * std::sin(hb),
                std::sin(ha) * std::cos(hb),
                std::cos(ha) * std::sin(hb),
            };
            auto oblique = single_gaussian(
                {std::sin(th_diag), 0.f, std::cos(th_diag)},
                {std::log(0.35f), std::log(0.005f), std::log(0.005f)},
                q_oblique, std::log(0.9f / 0.1f));
            const auto ob_out = fastgs_render(diag_cam, oblique);
            const float center_alpha = ob_out.alpha[size_t{1920} * 3840 + 3770];
            EXPECT_GT(center_alpha, 0.5f)
                << "asymmetric oblique rear fisheye splat falsely culled by sparse cone sampling";
        }

        // 7. Crop-invariance for A <= 0 non-enclosing rear fisheye Gaussian (15 deg radial tilt):
        // rendering a tile ending at X = 3760 (excluding projected center X = 3769.68) must match the
        // full-frame alpha on overlapping pixels (e.g., X = 3740, Y = 1920).
        {
            const float tilt_rad = 15.f * 3.1415926535f / 180.f;
            // Ry(th_diag - pi/2 - tilt_rad) tilts local +X 15 deg from u_dir toward +e_rad.
            const float h_tilt = 0.5f * (th_diag - 1.5707963268f - tilt_rad);
            const std::array<float, 4> q_tilt = {std::cos(h_tilt), 0.f, std::sin(h_tilt), 0.f};
            auto tilted = single_gaussian(
                {std::sin(th_diag), 0.f, std::cos(th_diag)},
                {std::log(0.32f), std::log(0.005f), std::log(0.005f)},
                q_tilt, std::log(0.9f / 0.1f));
            const auto full_out = fastgs_render(diag_cam, tilted);
            Tensor bg = Tensor::zeros({3}, Device::CUDA);
            auto tile_fwd = fast_rasterize_forward(diag_cam, tilted, bg, 3600, 1888, 160, 64, false);
            ASSERT_TRUE(tile_fwd);
            const auto tile_alpha = tile_fwd->first.alpha.cpu().contiguous().to_vector();
            const float full_px = full_out.alpha[size_t{1920} * 3840 + 3740];
            const float tile_px = tile_alpha[size_t{1920 - 1888} * 160 + (3740 - 3600)];
            EXPECT_GT(full_px, 0.2f);
            EXPECT_NEAR(tile_px, full_px, 1e-5f)
                << "rear fisheye visibility depended on render crop tile";
        }

        // 8. Off-sensor near-antipode Gaussian whose support reaches far into the visible sensor
        //    (D=1m, theta=1.80 rad, az=0, sigma=0.29m, op=0.9: theta_min=0.526, theta_max=3.074)
        //    must NOT be rejected by an antipode threshold — for BOTH static and rolling-shutter cameras.
        {
            const float th_ant = 1.80f;
            auto near_ant = single_gaussian(
                {std::sin(th_ant), 0.f, std::cos(th_ant)},
                {std::log(0.29f), std::log(0.29f), std::log(0.29f)},
                {1.f, 0.f, 0.f, 0.f}, std::log(0.9f / 0.1f));
            const auto ant_out = fastgs_render(diag_cam, near_ant);
            EXPECT_GT(ant_out.alpha[size_t{1920} * 3840 + 3800], 0.80f)
                << "visible near-antipode rear fisheye splat falsely culled (static)";

            // Identical start/end rolling-shutter pose (valid rolling-shutter camera configuration):
            // variance inflation must never convert physical containment into complete rejection.
            Camera rs_diag_cam = make_camera(CameraModelType::FISHEYE, {0.f, 0.f, 0.f, 0.f}, {},
                                             1101.f, 1101.f, 1920.f, 1920.f, 3840, 3840, Device::CUDA);
            const std::array<float, 16> I16 = {1.f, 0.f, 0.f, 0.f,
                                               0.f, 1.f, 0.f, 0.f,
                                               0.f, 0.f, 1.f, 0.f,
                                               0.f, 0.f, 0.f, 1.f};
            rs_diag_cam.set_rolling_shutter_poses(lfs::core::ShutterType::ROLLING_TOP_TO_BOTTOM, I16, I16);
            const auto rs_out = fastgs_render(rs_diag_cam, near_ant);
            EXPECT_GT(rs_out.alpha[size_t{1920} * 3840 + 3800], 0.80f)
                << "visible near-antipode rear fisheye splat falsely culled (rolling shutter)";
        }

        // 9. Strongly anisotropic rear-hemisphere Gaussian (D=1m, theta=1.72, az=1.53,
        //    sigmas=(0.30, 0.10, 1.50) aligned with u_dir, e_rad, e_tan): interval-arithmetic
        //    circumscribed cone bounds must preserve valid coverage at pixel (3824, 3616) (alpha ~0.40).
        {
            const float th = 1.72f, az = 1.53f;
            const float ca = std::cos(az), sa = std::sin(az);
            const float st = std::sin(th), ct = std::cos(th);
            // Columns of R_g = [u_dir, e_rad, e_tan] (right-handed: u_dir x e_rad = e_tan? Check:
            // u = (st*ca, st*sa, ct), e_rad = (-ct*ca, -ct*sa, st), e_tan = (-sa, ca, 0).
            // u x e_rad = (st*sa*st - ct*(-ct*sa), ct*(-ct*ca) - st*ca*st, st*ca*(-ct*sa) - st*sa*(-ct*ca))
            //           = (sa, -ca, 0) = -e_tan, so col2 = -e_tan = (sa, -ca, 0) gives det = +1!).
            const float R[3][3] = {
                {st * ca, -ct * ca, sa},
                {st * sa, -ct * sa, -ca},
                {ct, st, 0.f},
            };
            // Convert rotation matrix R to unit quaternion (w, x, y, z).
            const float tr = R[0][0] + R[1][1] + R[2][2];
            float qw, qx, qy, qz;
            if (tr > 0.f) {
                const float s = 2.f * std::sqrt(tr + 1.f);
                qw = 0.25f * s;
                qx = (R[2][1] - R[1][2]) / s;
                qy = (R[0][2] - R[2][0]) / s;
                qz = (R[1][0] - R[0][1]) / s;
            } else if (R[0][0] > R[1][1] && R[0][0] > R[2][2]) {
                const float s = 2.f * std::sqrt(1.f + R[0][0] - R[1][1] - R[2][2]);
                qw = (R[2][1] - R[1][2]) / s;
                qx = 0.25f * s;
                qy = (R[0][1] + R[1][0]) / s;
                qz = (R[0][2] + R[2][0]) / s;
            } else if (R[1][1] > R[2][2]) {
                const float s = 2.f * std::sqrt(1.f + R[1][1] - R[0][0] - R[2][2]);
                qw = (R[0][2] - R[2][0]) / s;
                qx = (R[0][1] + R[1][0]) / s;
                qy = 0.25f * s;
                qz = (R[1][2] + R[2][1]) / s;
            } else {
                const float s = 2.f * std::sqrt(1.f + R[2][2] - R[0][0] - R[1][1]);
                qw = (R[1][0] - R[0][1]) / s;
                qx = (R[0][2] + R[2][0]) / s;
                qy = (R[1][2] + R[2][1]) / s;
                qz = 0.25f * s;
            }
            auto aniso = single_gaussian(
                {st * ca, st * sa, ct},
                {std::log(0.30f), std::log(0.10f), std::log(1.50f)},
                {qw, qx, qy, qz}, std::log(0.9f / 0.1f));
            const auto aniso_out = fastgs_render(diag_cam, aniso);
            EXPECT_GT(aniso_out.alpha[size_t{3616} * 3840 + 3824], 0.35f)
                << "strongly anisotropic rear fisheye splat clipped valid coverage at (3824, 3616)";
        }

        // 10. Rim continuity for camera-containing elongated rear fisheye splat (f=1101, 3840^2,
        //     D=1m, ray-aligned scales=(0.31, 0.005, 0.005), op=0.9): moving projected center
        //     from X=3839.5 (on sensor) to X=3840.5 (0.5 px outside sensor) must NOT create a
        //     discontinuous cull cliff at pixel (3839, 1920) for either static or rolling shutter.
        {
            Camera rs_rim_cam = make_camera(CameraModelType::FISHEYE, {0.f, 0.f, 0.f, 0.f}, {},
                                            1101.f, 1101.f, 1920.f, 1920.f, 3840, 3840, Device::CUDA);
            const std::array<float, 16> I16 = {1.f, 0.f, 0.f, 0.f,
                                               0.f, 1.f, 0.f, 0.f,
                                               0.f, 0.f, 1.f, 0.f,
                                               0.f, 0.f, 0.f, 1.f};
            rs_rim_cam.set_rolling_shutter_poses(lfs::core::ShutterType::ROLLING_TOP_TO_BOTTOM, I16, I16);
            for (const float target_x : {3839.5f, 3840.5f}) {
                const float th_rim = (target_x - 1920.f) / 1101.f;
                const float half_rot = 0.5f * (th_rim - 1.5707963268f);
                const std::array<float, 4> q_rim = {std::cos(half_rot), 0.f, std::sin(half_rot), 0.f};
                auto rim = single_gaussian(
                    {std::sin(th_rim), 0.f, std::cos(th_rim)},
                    {std::log(0.31f), std::log(0.005f), std::log(0.005f)},
                    q_rim, std::log(0.9f / 0.1f));
                const auto static_out = fastgs_render(diag_cam, rim);
                const auto rs_out = fastgs_render(rs_rim_cam, rim);
                EXPECT_GT(static_out.alpha[size_t{1920} * 3840 + 3839], 0.85f)
                    << "static rim discontinuity at X=" << target_x;
                EXPECT_GT(rs_out.alpha[size_t{1920} * 3840 + 3839], 0.85f)
                    << "rolling-shutter rim discontinuity at X=" << target_x;
            }
        }

        // 11. Moving rolling-shutter fisheye camera (3840x1080, f=1101, c=(1920,540), w2c Z from
        //     +0.2 to -0.2 m, theta=1.68, scales=(0.004, 0.08, 0.004), op=0.9, mip=false):
        //     scanline shear + readout sweep validly illuminates pixel (3822, 669) with alpha ~0.615
        //     and must NOT be discarded by single-pose static cone tightening.
        {
            Camera rs_move_cam = make_camera(CameraModelType::FISHEYE, {0.f, 0.f, 0.f, 0.f}, {},
                                             1101.f, 1101.f, 1920.f, 540.f, 3840, 1080, Device::CUDA);
            const std::array<float, 16> w2c_start = {1.f, 0.f, 0.f, 0.f,
                                                     0.f, 1.f, 0.f, 0.f,
                                                     0.f, 0.f, 1.f, 0.2f,
                                                     0.f, 0.f, 0.f, 1.f};
            const std::array<float, 16> w2c_end = {1.f, 0.f, 0.f, 0.f,
                                                   0.f, 1.f, 0.f, 0.f,
                                                   0.f, 0.f, 1.f, -0.2f,
                                                   0.f, 0.f, 0.f, 1.f};
            rs_move_cam.set_rolling_shutter_poses(lfs::core::ShutterType::ROLLING_TOP_TO_BOTTOM, w2c_start, w2c_end);
            auto moving_splat = single_gaussian(
                {std::sin(1.68f), 0.f, std::cos(1.68f)},
                {std::log(0.004f), std::log(0.08f), std::log(0.004f)},
                {1.f, 0.f, 0.f, 0.f}, std::log(0.9f / 0.1f));
            const auto move_out = fastgs_render(rs_move_cam, moving_splat);
            EXPECT_GT(move_out.alpha[size_t{669} * 3840 + 3822], 0.55f)
                << "moving rolling-shutter fisheye contribution discarded by single-pose cone";
        }
    }

    TEST(FastGSNativeRender, MultistepMrnfSparseBackwardMatchesDense) {
        struct ScopedModes {
            bool prev = fast_lfs::rasterization::force_generic_preprocess_for_testing();
            ScopedModes(bool d, bool q) { fast_lfs::rasterization::set_force_generic_preprocess_for_testing(d), sh_value::set_sh_value_quant_enabled_for_testing(q); }
            ~ScopedModes() { fast_lfs::rasterization::set_force_generic_preprocess_for_testing(prev), sh_value::set_sh_value_quant_enabled_for_testing(std::nullopt); }
        };
        constexpr size_t count = 384, px = static_cast<size_t>(kWidth) * kHeight;
        constexpr int steps = 4;
        std::vector<Tensor> grad_images;
        std::vector<float> v(3 * px), ev(px);
        for (int s = 0; s < steps; ++s) {
            for (size_t i = 0; i < v.size(); ++i)
                v[i] = 0.02f * std::sin(i * 0.17f + s);
            grad_images.push_back(Tensor::from_vector(v, {3, size_t{kHeight}, size_t{kWidth}}, Device::CUDA));
        }
        for (size_t i = 0; i < px; ++i)
            ev[i] = 0.5f + 0.4f * std::cos(i * 0.11f);
        const Tensor err_map = Tensor::from_vector(ev, {size_t{kHeight}, size_t{kWidth}}, Device::CUDA), bg = Tensor::full({3}, 0.1f, Device::CUDA);

        using Snap = std::array<std::vector<float>, 9>; // means, scales, rot, opacity, sh0, shN, peak, retire, dens
        const auto snap = [](SplatData& m, const Tensor& peak, const Tensor& ret) -> Snap {
            return {m.means().cpu().to_vector(), m.scaling_raw().cpu().to_vector(), m.rotation_raw().cpu().to_vector(), m.opacity_raw().cpu().to_vector(),
                    m.sh0().cpu().to_vector(), m.shN_canonical_cpu().to_vector(), peak.cpu().to_vector(), ret.is_valid() ? ret.cpu().to_vector() : std::vector<float>{}, m._densification_info.cpu().to_vector()};
        };
        const auto max_diff = [](const auto& a, const auto& b, bool rel) {
            float g = 0;
            for (size_t i = 0; i < b.size(); ++i)
                g = std::max(g, std::abs(a[i] - b[i]) / (rel ? std::max(1.f, std::abs(b[i])) : 1.f));
            return g;
        };
        for (bool mip : {false, true})
            for (bool q16 : {false, true})
                for (int lt : {kPinhole, kFisheye, kThinPrism, kOpenCv}) {
                    const auto init = make_ring_splats(count, 3, false);
                    const auto init_m = init.means().cpu().to_vector(), init_o = init.opacity_raw().cpu().to_vector();
                    const auto exec = [&](bool dense) {
                        const ScopedModes modes(dense, q16);
                        SplatData model = make_ring_splats(count, 3, false);
                        if (q16 && !sh_value::apply_shN_value_quant(model))
                            throw std::runtime_error("SH value quantization did not apply");
                        model._densification_info = Tensor::zeros({2, count}, Device::CUDA);
                        AdamOptimizer opt(model, {.lr = 1.f, .beta1 = 0.9, .beta2 = 0.999, .eps = 1.0, .sh_warmup = false});
                        opt.allocate_gradients();
                        Tensor rc = Tensor::zeros({count}, Device::CUDA), peak = Tensor::zeros({count}, Device::CUDA), ret = Tensor::empty({count}, Device::CUDA), bg_mut = bg;
                        std::vector<std::vector<float>> ren;
                        Snap s0;
                        int sp_cnt = 0;
                        for (int s = 0; s < steps; ++s) {
                            auto cam = gpu_camera(lt, kGpuFx, kGpuFy, kGpuCx, kGpuCy, kWidth, kHeight, 0.5f * s);
                            rc.fill_(0.f);
                            bool used = false;
                            const bool surf = lt != kPinhole && s == 0;
                            FastGSFusedExtraGradients ex;
                            ex.reg_rendered_only = true, ex.value_only_geometry_grad = surf && mip, ex.rendered_count = rc.ptr<float>(), ex.blend_peak = peak.ptr<float>(),
                            ex.post_backward_hook = {.fn = [](void* u, const unsigned int*, size_t, bool sp, cudaStream_t) { *static_cast<bool*>(u) = sp; }, .user = &used};
                            auto [out, ctx] = fastgs_forward(cam, model, bg_mut, mip, surf, 1.f, {}, surf);
                            fast_rasterize_backward(ctx, grad_images[s], model, opt, {}, err_map, DensificationType::MRNF, s + 1, ex, surf ? err_map * 0.002f : Tensor{}, {}, false);
                            sp_cnt += used;
                            mrnf_strategy::launch_mrnf_decay(model.opacity_raw().ptr<float>(), model.scaling_raw().ptr<float>(), nullptr, 0, 0.02f, 0, s / 8.f, count, nullptr, rc.ptr<float>());
                            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                            ren.push_back(rc.cpu().to_vector());
                            if (s == 0)
                                s0 = snap(model, peak, {});
                        }
                        if (!dense)
                            fast_rasterize_flush_lazy_adam(model, opt);
                        mrnf_strategy::launch_mrnf_retire_key(peak.ptr<float>(), model.opacity_raw().ptr<float>(), 0.01f, count, ret.ptr<float>());
                        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                        return std::tuple{sp_cnt, std::move(ren), std::move(s0), snap(model, peak, ret)};
                    };
                    const auto [sp_n, sp_ren, sp_s0, sp_fin] = exec(false);
                    const auto [dn_n, dn_ren, dn_s0, dn_fin] = exec(true);
                    const auto fin_ok = [](const Snap& s) { return std::ranges::all_of(s, [](const auto& w) { return std::ranges::all_of(w, [](float x) { return std::isfinite(x); }); }); };
                    ASSERT_TRUE(sp_n == steps && dn_n == 0 && fin_ok(sp_s0) && fin_ok(dn_s0) && fin_ok(sp_fin) && fin_ok(dn_fin) && sp_ren == dn_ren);
                    const std::array<float, 9> s0_tol = {2.5e-6f, 2.5e-6f, 2.5e-6f, 2.5e-6f, 2.5e-6f, q16 ? 3e-3f : 2.5e-6f, 1e-7f, 0, 5e-6f},
                                               fin_tol = {2e-4f, 2e-4f, 2e-4f, 2e-4f, 2e-4f, q16 ? 3e-3f : 5e-4f, 1e-4f, 1.5e-4f, 5e-4f};
                    int peak_jumps = 0, retire_jumps = 0;
                    for (size_t i = 0; i < count; ++i) {
                        peak_jumps += std::abs(sp_fin[6][i] - dn_fin[6][i]) > fin_tol[6];
                        retire_jumps += std::abs(sp_fin[7][i] - dn_fin[7][i]) > fin_tol[7];
                    }
                    EXPECT_TRUE(peak_jumps <= 2 && retire_jumps <= 2) << "mip=" << mip << " q16=" << q16 << " lt=" << lt;
                    for (size_t q = 0; q < 9; ++q) {
                        const float d0 = q == 7 ? 0.f : max_diff(sp_s0[q], dn_s0[q], q != 6 && q != 7);
                        const float df = max_diff(sp_fin[q], dn_fin[q], q != 6 && q != 7);
                        const float ft = q == 6 ? (1.f / 255.f) : (q == 7 ? 0.005f : fin_tol[q]);
                        EXPECT_LE(d0, s0_tol[q]) << "mip=" << mip << " q16=" << q16 << " lt=" << lt << " q=" << q;
                        EXPECT_LE(df, ft) << "mip=" << mip << " q16=" << q16 << " lt=" << lt << " q=" << q;
                    }
                    int entered = 0, left = 0, never = 0;
                    for (size_t i = 0; i < count; ++i) {
                        const bool f0 = sp_ren.front()[i] > 0, f1 = sp_ren.back()[i] > 0, seen = std::ranges::any_of(sp_ren, [&](const auto& r) { return r[i] > 0; });
                        entered += !f0 && f1, left += f0 && !f1, never += !seen;
                        EXPECT_TRUE(!(i % 32 == 0 && f0) && (seen ? (sp_fin[3][i] != init_o[i])
                                                                  : (std::equal(init_m.begin() + 3 * i, init_m.begin() + 3 * i + 3, sp_fin[0].begin() + 3 * i) && sp_fin[3][i] == init_o[i] && dn_fin[3][i] == init_o[i])));
                    }
                    EXPECT_TRUE(entered > 5 && left > 5 && never > 5);
                }
    }

} // namespace
