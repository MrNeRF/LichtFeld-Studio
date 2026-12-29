/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "buffer_utils.h"
#include "rasterization_api.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <glm/gtc/quaternion.hpp>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

namespace {
    using namespace fast_lfs::rasterization;
    using RS = RollingShutterParams;
    using glm::dmat3;
    using glm::dvec2;
    using glm::dvec3;
    constexpr int sensor = 3840, side = 64, pixels = side * side;
    constexpr float depth_weight = .08f;
    constexpr double focal = 1058., readout = .0118;
    constexpr std::array directions{RS::TopToBottom, RS::BottomToTop, RS::LeftToRight, RS::RightToLeft};

    struct Scene {
        bool prism;
        int direction;
        dvec3 x{.83, -.63, 2.1}, scale{-4.1, -4.7, -5.2};
        glm::dquat q{.92, .15, -.21, .24};
        dmat3 mid = glm::mat3_cast(glm::angleAxis(.13, glm::normalize(dvec3(1, 2, 3))));
        dvec3 t{.12, -.04, .15}, center = -(glm::transpose(mid) * t);
        NativeLens lens() const {
            if (!prism)
                return {};
            return {.kind = ProjectionKind::Fisheye, .num_distortion = 10, .distortion = {.04f, -.013f, .002f, -.0004f, .001f, -.002f, .003f, 0, -.002f, 0}, .domain_limit = 2.6f, .has_prism_or_tangential = true};
        }
        dmat3 B(double u) const {
            return glm::mat3_cast(glm::angleAxis((u - .5) * readout * .6, glm::normalize(dvec3(1, -2, .4))));
        }
        dvec3 endpoint(double u) const {
            return B(u) * t + (u - .5) * readout * 1.4 * glm::normalize(dvec3(-2, 1, .5));
        }
        dvec3 translation(double u) const {
            return (1 - u) * endpoint(0) + u * endpoint(1);
        }
        double time(dvec2 p) const {
            const bool horizontal = direction == RS::LeftToRight || direction == RS::RightToLeft;
            const double u = std::clamp(((horizontal ? p.x : p.y) - .5) / (sensor - 1), 0., 1.);
            return direction == RS::RightToLeft || direction == RS::BottomToTop ? 1. - u : u;
        }
        dvec2 distort(dvec2 v) const {
            const auto l = lens();
            const auto& k = l.distortion;
            const double r = glm::dot(v, v);
            const dvec2 tangent(k[5], k[4]);
            return v * (1 + r * (k[0] + r * (k[1] + r * (k[2] + r * k[3]))) + 2 * glm::dot(tangent, v)) +
                   r * (tangent + dvec2(k[6], k[8]));
        }
        // Independent double fixed point. No use of the rasterizer's projection or Jacobian.
        dvec2 project(dvec3 point) const {
            dvec2 uv(sensor / 2.);
            for (int i = 0; i < 10; ++i) {
                const double u = time(uv);
                const dvec3 p = B(u) * mid * point + translation(u);
                dvec2 v = dvec2(p) / p.z;
                if (prism)
                    v = distort(glm::normalize(v) * std::atan(glm::length(v)));
                uv = sensor / 2. + focal * v;
            }
            return uv;
        }
        // Invert the lens, then intersect the pixel-centre ray with a spherical Gaussian.
        double ray_alpha(dvec2 pixel) const {
            const double u = time(pixel);
            const auto p = B(u) * mid * x + translation(u);
            const auto v = (pixel - sensor / 2.) / focal;
            dvec3 ray = glm::normalize(dvec3(v, 1.));
            if (prism) {
                auto a = v;
                for (int i = 0; i < 12; ++i)
                    a += v - distort(a);
                const double theta = glm::length(a);
                ray = dvec3(glm::normalize(a) * std::sin(theta), std::cos(theta));
            }
            const auto delta = p - glm::dot(ray, p) * ray;
            const double alpha = .5 * std::exp(-.5 * glm::dot(delta, delta) / std::exp(2 * scale.x));
            return alpha < 1. / 255 ? 0. : alpha;
        }
        double red(double u) const {
            const auto c = center + glm::transpose(mid) * (t - glm::transpose(B(u)) * translation(u));
            const auto dir = glm::normalize(x - c);
            return .5 - .48860251190291987 * .35f * dir.y;
        }
        double loss(dvec2 pixel) const {
            // Independently difference the three projected principal axes to build J Sigma J^T.
            const auto uv = project(x);
            glm::dmat2 cov(config::dilation);
            const auto axes = glm::mat3_cast(glm::normalize(q));
            constexpr double h = 1.e-5;
            for (int i = 0; i < 3; ++i) {
                const auto a = (project(x + h * axes[i]) - project(x - h * axes[i])) * (std::exp(scale[i]) / (2 * h));
                cov += glm::outerProduct(a, a);
            }
            const auto delta = pixel - uv;
            const double u = time(uv);
            const auto p = B(u) * mid * x + translation(u);
            const double depth = prism ? glm::length(p) : p.z;
            return (red(u) + depth_weight * depth) * .5 * std::exp(-.5 * glm::dot(delta, glm::inverse(cov) * delta));
        }
    };

    void check(cudaError_t err) {
        if (err != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(err));
    }

    struct Output {
        std::vector<float> image, alpha;
        std::array<float, 29> grad{}; // x, log-scale, quaternion, 4x4 w2c, centre
        dvec2 mean{};
        double loss = 0.;
    };

    struct FastGSRollingShutter : testing::Test {
        float* gpu = nullptr;
        void SetUp() override {
            int devices = 0;
            if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
                GTEST_SKIP();
            check(cudaMalloc(&gpu, (9 * pixels + 1024) * sizeof(float)));
        }
        void TearDown() override {
            if (gpu)
                EXPECT_EQ(cudaSuccess, cudaFree(gpu));
        }
        Output render(const Scene& s, glm::ivec2 origin, bool gradients, bool omit_shutter = false,
                      bool sparse = false, float coherence_target = 0.f) {
            std::vector<float> data(9 * pixels + 1024);
            const auto pack = [&](int offset, dmat3 r, dvec3 t) {
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j)
                        data[offset + 4 * i + j] = float(r[j][i]);
                    data[offset + 4 * i + 3] = float(t[i]);
                }
                data[offset + 15] = 1;
            };
            pack(0, s.mid, s.t);
            pack(16, s.B(0) * s.mid, s.endpoint(0));
            pack(32, s.B(1) * s.mid, s.endpoint(1));
            for (int i = 0; i < 3; ++i) {
                data[48 + i] = float(s.center[i]);
                data[52 + i] = float(s.x[i]);
                data[56 + i] = float(s.scale[i]);
            }
            data[60] = float(s.q.w);
            data[61] = float(s.q.x);
            data[62] = float(s.q.y);
            data[63] = float(s.q.z);
            data[128] = .35f; // first red degree-one coefficient in swizzled shN
            constexpr int sample = 28 * side + 37;
            if (coherence_target > 0.f) {
                data[64] = 3.f; // Opaque enough to pass the five-tap depth gate.
            } else {
                data[1024 + 4 * pixels + sample] = 1;
                data[1024 + 8 * pixels + sample] = depth_weight;
            }
            check(cudaMemcpy(gpu, data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice));
            float* image = gpu + 1024;
            float* alpha = image + 3 * pixels;
            float* g = gpu + 82;
            const float cx = sensor / 2 - origin.x, cy = sensor / 2 - origin.y;
            const RS shutter{gpu + 16, gpu + 32, s.direction, sensor, sensor, origin.x, origin.y};
            const auto run = [&](auto... extra) {
                return forward_raw(gpu + 52, gpu + 56, gpu + 60, gpu + 64, gpu + 68, gpu + 128, gpu, gpu + 48,
                                   image, alpha, image + 7 * pixels, nullptr, nullptr, nullptr, 1, 4, 4, side, side,
                                   focal, focal, cx, cy, .01f, 100.f, false, nullptr, nullptr, 0, 0, nullptr,
                                   gradients ? 1.f : 0.f, false, false, s.lens(), {}, false, false, extra...);
            };
            const auto ctx = omit_shutter ? run() : run(shutter);
            if (!ctx.success)
                throw std::runtime_error(ctx.error_message);
            if (ctx.n_visible != 1) {
                release_forward_context(ctx);
                throw std::runtime_error("Expected one visible Gaussian");
            }
            char* blob = static_cast<char*>(ctx.per_primitive_buffers);
            const auto buffers = PerPrimitiveBuffers::from_persistent_blob(blob, ctx.visible_capacity);
            float2 mean{};
            check(cudaMemcpyAsync(&mean, buffers.projected_geometry, sizeof(mean), cudaMemcpyDeviceToHost, ctx.stream));
            check(cudaStreamSynchronize(ctx.stream));
            if (gradients) {
                FusedAdamSettings settings{};
                settings.enabled = true;
                settings.reg_rendered_only = sparse;
                if (!sparse) {
                    settings.means = {.gradient_out = g, .n_primitives = 1};
                    settings.scaling = {.gradient_out = g + 3, .n_primitives = 1};
                    settings.rotation = {.gradient_out = g + 6, .n_primitives = 1};
                }
                DepthCoherenceLoss coherence{};
                float* depth_grad = image + 8 * pixels;
                if (coherence_target > 0.f) {
                    // Only the centre has four valid neighbours. Hold alpha and the depth target
                    // fixed, just as the coherence prior does during differentiation.
                    constexpr int centre = (side / 2) * side + side / 2;
                    std::vector<float> map(pixels);
                    check(cudaMemcpy(map.data(), alpha, pixels * sizeof(float), cudaMemcpyDeviceToHost));
                    for (int i = 0; i < pixels; ++i) {
                        const int offset = std::abs(i - centre);
                        map[i] = (offset == 0 || offset == 1 || offset == side) ? map[i] * coherence_target : 0.f;
                    }
                    check(cudaMemcpy(depth_grad, map.data(), pixels * sizeof(float), cudaMemcpyHostToDevice));
                    coherence.depth_map = depth_grad;
                    coherence.weight = static_cast<float>(pixels);
                    depth_grad = nullptr;
                }
                const auto result = backward_raw(nullptr, nullptr, nullptr, alpha + pixels, {}, depth_grad, nullptr,
                                                 image, alpha, gpu + 52, gpu + 56, gpu + 60, gpu + 64, gpu + 128,
                                                 gpu, gpu + 48, ctx, g + 10, g + 26,
                                                 1, 1, 4, 4, side, side, focal, focal, cx, cy, false,
                                                 DensificationType::None, &settings, nullptr, 0, 0, nullptr, nullptr,
                                                 {}, {}, coherence);
                if (!result.success)
                    throw std::runtime_error(result.error_message);
                EXPECT_EQ(result.used_sparse_backward, sparse);
            } else {
                release_forward_context(ctx);
            }
            check(cudaStreamSynchronize(ctx.stream));
            check(cudaMemcpy(data.data(), gpu, data.size() * sizeof(float), cudaMemcpyDeviceToHost));
            Output out;
            out.mean = dvec2(mean.x, mean.y) + dvec2(origin);
            out.image.assign(data.begin() + 1024, data.begin() + 1024 + 3 * pixels);
            out.alpha.assign(data.begin() + 1024 + 3 * pixels, data.begin() + 1024 + 4 * pixels);
            out.loss = out.image[sample] + depth_weight * data[1024 + 7 * pixels + sample];
            std::copy_n(data.begin() + 82, out.grad.size(), out.grad.begin());
            return out;
        }
    };

    TEST_F(FastGSRollingShutter, GlobalIgnoresEndpointsExactly) {
        for (bool prism : {false, true}) {
            Scene s{prism, RS::Global};
            const auto origin = glm::ivec2(s.project(s.x)) - side / 2;
            const auto baseline = render(s, origin, true, true);
            const auto global = render(s, origin, true);
            EXPECT_EQ(global.image, baseline.image);
            EXPECT_EQ(global.alpha, baseline.alpha);
            EXPECT_EQ(global.grad, baseline.grad);
        }
    }

    TEST_F(FastGSRollingShutter, SensorCropsMatchScanlineRays) {
        for (bool prism : {false, true})
            for (int direction : directions) {
                SCOPED_TRACE(testing::Message() << prism << " direction " << direction);
                Scene s{prism, direction};
                s.scale = dvec3(std::log(.003));
                const auto uv = s.project(s.x);
                const auto origin = glm::ivec2(uv) - side / 2;
                const auto out = render(s, origin, false);
                EXPECT_LT(glm::length(out.mean - uv), .001);
                double max_alpha = 0., max_red = 0.;
                for (int i = 0; i < pixels; ++i) {
                    const auto pixel = dvec2(origin) + dvec2(i % side + .5, i / side + .5);
                    const auto alpha = s.ray_alpha(pixel);
                    max_alpha = std::max(max_alpha, std::abs(out.alpha[i] - alpha));
                    max_red = std::max(max_red, std::abs(out.image[i] - alpha * s.red(s.time(pixel))));
                }
                // EWA linearization and one fragment at the 1/255 cutoff.
                EXPECT_LT(max_alpha, .0045);
                EXPECT_LT(max_red, .003);
            }
    }

    TEST_F(FastGSRollingShutter, CoherenceDifferentiatesScanTimeButLeavesPoseUntouched) {
        for (bool prism : {false, true}) {
            for (int direction : directions) {
                SCOPED_TRACE(testing::Message() << prism << " direction " << direction);
                Scene s{prism, direction};
                const auto depth = [&] {
                    const double u = s.time(s.project(s.x));
                    const auto p = s.B(u) * s.mid * s.x + s.translation(u);
                    return prism ? glm::length(p) : p.z;
                };
                const auto origin = glm::ivec2(s.project(s.x)) - side / 2;
                const float target = static_cast<float>(0.98 * depth());
                const auto out = render(s, origin, true, false, false, target);
                const auto sparse = render(s, origin, true, false, true, target);
                for (int i = 10; i < 29; ++i) {
                    EXPECT_EQ(out.grad[i], 0.f);
                    EXPECT_EQ(sparse.grad[i], 0.f);
                }
                const double weight = out.alpha[(side / 2) * side + side / 2];
                ASSERT_GT(weight, 0.5);
                const auto loss = [&] {
                    const double r = (depth() - target) / (0.035 * target);
                    return 0.5 * weight * r * r / (1.0 + r * r);
                };
                constexpr double h = 1.e-6;
                for (int i = 0; i < 3; ++i) {
                    const double original = s.x[i];
                    s.x[i] = original + h;
                    const double plus = loss();
                    s.x[i] = original - h;
                    const double minus = loss();
                    s.x[i] = original;
                    EXPECT_NEAR(out.grad[i], (plus - minus) / (2 * h), 5.e-5) << i;
                }
            }
        }
    }

    TEST_F(FastGSRollingShutter, BackwardMatchesDoubleCentralDifferences) {
        for (bool prism : {false, true})
            for (int direction : directions) {
                SCOPED_TRACE(testing::Message() << prism << " direction " << direction);
                Scene s{prism, direction};
                const auto origin = glm::ivec2(s.project(s.x)) - side / 2;
                const auto out = render(s, origin, true);
                const auto sparse = render(s, origin, true, false, true);
                for (int i = 10; i < 29; ++i)
                    EXPECT_NEAR(sparse.grad[i], out.grad[i], 1.e-5f * std::max(1.f, std::abs(out.grad[i])));
                const auto pixel = dvec2(origin) + dvec2(37.5, 28.5);
                EXPECT_NEAR(out.loss, s.loss(pixel), 1.e-5);
                // Difference the independent double render to resolve subpixel perturbations
                // without loss of precision from differencing two rounded CUDA images.
                const auto group = [&](int offset, int count, double h, auto element) {
                    double error = 0., norm = 0.;
                    for (int i = 0; i < count; ++i) {
                        double& x = element(i);
                        const double old = x;
                        x = old + h;
                        const double plus = s.loss(pixel);
                        x = old - h;
                        const double minus = s.loss(pixel);
                        x = old;
                        const double fd = (plus - minus) / (2 * h);
                        error += std::pow(out.grad[offset + i] - fd, 2);
                        norm += fd * fd;
                    }
                    EXPECT_GT(norm, 0.);
                    EXPECT_LT(std::sqrt(error / norm), 1.e-4) << "gradient offset " << offset;
                };
                group(0, 3, 1.e-6, [&](int i) -> double& { return s.x[i]; });
                group(3, 3, 1.e-4, [&](int i) -> double& { return s.scale[i]; });
                group(6, 4, 1.e-4, [&](int i) -> double& { return i == 0 ? s.q.w : s.q[i - 1]; });
                group(10, 12, 1.e-6, [&](int i) -> double& { return i % 4 == 3 ? s.t[i / 4] : s.mid[i % 4][i / 4]; });
                group(26, 3, 1.e-4, [&](int i) -> double& { return s.center[i]; });
            }
    }

    TEST_F(FastGSRollingShutter, FarFromWorldOriginAvoidsFloat32CancellationRejection) {
        // Reproduces large street-walk coordinates (~60 m from world origin) where
        // naive R*mean + t suffers float32 cancellation and drops valid near-camera splats.
        const dvec3 world_shift(39.65, 1.94, 45.02);
        for (bool prism : {false, true}) {
            for (int direction : directions) {
                SCOPED_TRACE(testing::Message() << prism << " direction " << direction);
                Scene s{prism, direction};
                s.x += world_shift;
                s.center += world_shift;
                s.t = -(s.mid * s.center);
                const auto uv = s.project(s.x);
                const auto origin = glm::ivec2(uv) - side / 2;
                const auto out = render(s, origin, true);
                EXPECT_LT(glm::length(out.mean - uv), 0.005);
                const auto pixel = dvec2(origin) + dvec2(37.5, 28.5);
                EXPECT_NEAR(out.loss, s.loss(pixel), 5.e-5);
                double error = 0., norm = 0.;
                constexpr double h = 1.e-5;
                for (int i = 0; i < 3; ++i) {
                    const double old = s.x[i];
                    s.x[i] = old + h;
                    const double plus = s.loss(pixel);
                    s.x[i] = old - h;
                    const double minus = s.loss(pixel);
                    s.x[i] = old;
                    const double fd = (plus - minus) / (2 * h);
                    error += std::pow(out.grad[i] - fd, 2);
                    norm += fd * fd;
                }
                EXPECT_GT(norm, 0.);
                EXPECT_LT(std::sqrt(error / norm), 5.e-4);
            }
        }
    }
} // namespace
