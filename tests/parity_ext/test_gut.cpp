/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// The Vulkan 3DGUT rasterizer sorts in two stages, keeps the rays of a camera, hands out color gradients instead of
// SH-rest gradients and lends its idle buffers. Each shortcut is held against the way without it.

#include "core/camera.hpp"
#include "core/sh_layout.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "core/tensor_backend.hpp"
#include "joint_moments.hpp"
#include "lfs/training/ops/gsplat_services.hpp"
#include "lfs/training/ops/pair_sort_vulkan.hpp"
#include "lfs/training/ops/registry.hpp"
#include "training/vulkan/gsplat_state.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace {
    using namespace parity_ext;
    namespace ops = lfs::gpu_ops;
    using lfs::core::CameraModelType;
    using lfs::core::GpuBackend;
    using lfs::core::GpuBackendScope;
    using lfs::training::PairSortKeys;
    using lfs::training::vulkan::VulkanGsplatState;

    const ops::GsplatRasterOps& gut() { return *lfs::training::training_ops(GpuBackend::Vulkan).gsplat; }

    class ParityExtGut : public testing::Test {
    protected:
        void SetUp() override {
            if (!lfs::core::gpu_backend_available(GpuBackend::Vulkan))
                GTEST_SKIP() << "Vulkan device unavailable";
            scope_.emplace(GpuBackend::Vulkan);
        }
        void TearDown() override { scope_.reset(); }
        std::optional<GpuBackendScope> scope_;
    };

    Tensor words(const void* data, const size_t bytes_used, const DataType type = DataType::UInt32) {
        const size_t size = type == DataType::Int64 ? 8 : 4;
        auto t = Tensor::empty({(bytes_used + size - 1) / size}, Device::CPU, type);
        std::memcpy(t.data_ptr(), data, bytes_used);
        return t.gpu();
    }
    std::vector<uint32_t> sorted_values(const std::vector<uint32_t>& values, const Tensor& keys, const PairSortKeys width, const uint32_t bits) {
        Tensor keys_a = keys, keys_b = Tensor::empty(keys.shape(), Device::GPU, keys.dtype());
        Tensor values_a = words(values.data(), values.size() * 4), values_b = Tensor::empty(values_a.shape(), Device::GPU, DataType::UInt32);
        const bool in_a = lfs::training::vulkan_pair_sort({&keys_a, &keys_b, &values_a, &values_b}, uint32_t(values.size()), 0, bits, width);
        const auto raw = bytes(in_a ? values_a : values_b);
        std::vector<uint32_t> result(values.size());
        std::memcpy(result.data(), raw.data(), result.size() * 4);
        return result;
    }

    // Depth first, then the tile, gives the order of one sort by both, ties included.
    TEST_F(ParityExtGut, PairSortSixteenBitTilesKeepsTheOrderOfOneSort) {
        for (const uint32_t tiles : {1u, 6u, 4346u, 65535u, 65536u, 65537u})
            for (const size_t count : {size_t(1), size_t(255), size_t(200'003)}) {
                SCOPED_TRACE(std::to_string(tiles) + " tiles, " + std::to_string(count) + " pairs");
                std::mt19937 rng(tiles + uint32_t(count));
                std::vector<uint32_t> depth(count), tile(count), start(count);
                std::iota(start.begin(), start.end(), 0u);
                for (size_t i = 0; i < count; ++i) {
                    depth[i] = std::bit_cast<uint32_t>(0.1f + float(rng() % 5000) * 0.01f); // many equal depths
                    tile[i] = i % 97 == 0 ? tiles - 1 : rng() % tiles;
                }
                std::vector<uint64_t> both(count);
                for (size_t i = 0; i < count; ++i)
                    both[i] = uint64_t(tile[i]) << 32 | depth[i];
                const auto expected = sorted_values(start, words(both.data(), count * 8, DataType::Int64), PairSortKeys::Bits64, 64);

                const auto by_depth = sorted_values(start, words(depth.data(), count * 4), PairSortKeys::Bits32, 32);
                std::vector<uint32_t> result;
                if (tiles <= 65536) {
                    std::vector<uint16_t> keys(count);
                    for (size_t i = 0; i < count; ++i)
                        keys[i] = uint16_t(tile[by_depth[i]]);
                    result = sorted_values(by_depth, words(keys.data(), count * 2), PairSortKeys::Bits16, 16);
                } else {
                    std::vector<uint32_t> keys(count);
                    for (size_t i = 0; i < count; ++i)
                        keys[i] = tile[by_depth[i]];
                    result = sorted_values(by_depth, words(keys.data(), count * 4), PairSortKeys::Bits32, 17);
                }
                EXPECT_TRUE(result == expected);
            }
    }

    struct Scene {
        static constexpr size_t kCount = 4000, kWidth = 211, kHeight = 133;
        Tensor means, scales, quats, opacity, dc, rest, view, background, none;

        explicit Scene(const uint32_t seed = 3) {
            auto p = uniform(kCount * 3, -1.f, 1.f, seed);
            for (size_t i = 0; i < kCount; ++i) {
                p[i * 3] *= 4.f;
                p[i * 3 + 1] *= 3.f;
                p[i * 3 + 2] = 3.f + 3.5f * p[i * 3 + 2]; // some are behind the camera
            }
            means = gpu(p, {kCount, 3});
            scales = gpu(uniform(kCount * 3, -4.f, -1.8f, seed + 1), {kCount, 3});
            quats = gpu(uniform(kCount * 4, -1.f, 1.f, seed + 2), {kCount, 4});
            opacity = gpu(uniform(kCount, -3.f, 2.f, seed + 3), {kCount, 1});
            dc = gpu(uniform(kCount * 3, -1.f, 1.f, seed + 4), {kCount, 1, 3});
            const size_t cells = lfs::core::sh_swizzled_float_count(kCount, 15);
            rest = gpu(uniform(cells, -0.05f, 0.05f, seed + 5), {cells});
            view = gpu({.9950042f, 0.f, .09983342f, .05f, 0.f, 1.f, 0.f, -.04f, -.09983342f, 0.f, .9950042f, .08f, 0.f, 0.f, 0.f, 1.f}, {4, 4});
            background = gpu({.1f, .2f, .3f}, {3});
        }
        ops::SplatInputs inputs() const { return {means, scales, quats, opacity, dc, rest, none}; }
        ops::GsplatParams params(const CameraModelType model = CameraModelType::PINHOLE, const float focal = 120.f) const {
            return {.full_image = {int(kHeight), int(kWidth)}, .intrinsics = {focal, focal, kWidth * 0.5f, kHeight * 0.5f}, .sh = {.active_bases = 16, .layout_bases = 16}, .camera_model = model, .render_mode = ops::GsplatRenderMode::RGB_D};
        }
    };
    struct Coefficients {
        Tensor radial, tangential;
    };
    struct Images {
        Tensor image, alpha, depth, normal;
    };
    ops::GsplatSaved make_state() { return ops::GsplatSaved{.backend = gut().create()}; }
    VulkanGsplatState& state_of(ops::GsplatSaved& saved) { return static_cast<VulkanGsplatState&>(*saved.backend); }

    Images forward(ops::GsplatSaved& saved, const Scene& s, const ops::GsplatParams& params, const Coefficients& c = {}) {
        Images out;
        const auto status = gut().forward(saved, s.inputs(), s.view, c.radial, c.tangential, s.background, s.none, params,
                                          {out.image, out.alpha, out.depth, out.normal});
        EXPECT_EQ(status.code, ops::RasterResult::Code::Success) << status.message;
        return out;
    }

    struct Gradients {
        std::array<Tensor, 6> tensors;
        std::array<int, 6> asked{};
        explicit Gradients(const Scene& s) {
            const std::array sources{&s.means, &s.scales, &s.quats, &s.opacity, &s.dc, &s.rest};
            for (size_t i = 0; i < 6; ++i)
                tensors[i] = Tensor::zeros(sources[i]->shape(), Device::GPU);
        }
        ops::GsplatGradients bind() {
            return {this, [](void* self, const ops::AdamSlot slot) -> Tensor& {
                        auto& g = *static_cast<Gradients*>(self);
                        ++g.asked[size_t(slot)];
                        return g.tensors[size_t(slot)];
                    }};
        }
    };
    void backward(ops::GsplatSaved& saved, const Scene& s, const ops::GsplatGradients& gradients) {
        const size_t pixels = Scene::kWidth * Scene::kHeight;
        const Tensor image = gpu(uniform(pixels * 3, -0.01f, 0.01f, 21), {3, Scene::kHeight, Scene::kWidth});
        const Tensor alpha = gpu(uniform(pixels, -0.005f, 0.005f, 22), {1, Scene::kHeight, Scene::kWidth});
        Tensor none;
        gut().backward(saved, image, alpha, gradients, none, s.none, s.none, none, none);
    }

    // `limit` is relative to the largest value, and `outliers` may exceed it.
    void expect_close(const char* name, const Tensor& a, const Tensor& b, const double limit, const size_t outliers = 0) {
        const auto x = host(a), y = host(b);
        double top = 0;
        for (const float v : y)
            top = std::max(top, std::abs(double(v)));
        const auto d = compare(x, y, limit * top);
        std::printf("[gut] %-9s largest difference %.3g of %.3g\n", name, d.largest, top);
        EXPECT_GT(top, 0) << name;
        EXPECT_LE(d.above, outliers) << name << ": " << d.largest << " with limit " << limit * top;
    }
    constexpr std::array kNames{"means", "scaling", "rotation", "opacity", "sh0", "shN"};

    struct Lens {
        const char* name;
        CameraModelType model;
        std::vector<float> radial, tangential;
        float focal;
        Coefficients on(const Device device) const {
            const auto upload = [&](const std::vector<float>& v) { return v.empty() ? Tensor{} : Tensor::from_vector(v, {v.size()}, device); };
            return {upload(radial), upload(tangential)};
        }
        // K of a panorama holds the image size.
        ops::GsplatParams params(const Scene& scene) const {
            auto p = scene.params(model, focal);
            if (model == CameraModelType::EQUIRECTANGULAR)
                p.intrinsics = {float(Scene::kWidth), float(Scene::kHeight), 0.f, 0.f};
            return p;
        }
    };
    // The short focal lengths leave pixels no ray reaches.
    const std::vector<Lens>& lenses() {
        static const std::vector<Lens> all{
            {"pinhole", CameraModelType::PINHOLE, {}, {}, 120.f},
            {"distorted pinhole", CameraModelType::PINHOLE, {.02f, -.003f, .0004f, .001f, .0001f, 0.f}, {.001f, -.002f}, 120.f},
            {"wide distorted pinhole", CameraModelType::PINHOLE, {-.3f, .05f, 0.f, 0.f, 0.f, 0.f}, {.001f, -.002f}, 40.f},
            {"fisheye", CameraModelType::FISHEYE, {.01f, -.002f, .0003f, -.00001f}, {}, 70.f},
            {"wide fisheye", CameraModelType::FISHEYE, {.01f, -.002f, .0003f, -.00001f}, {}, 25.f},
            {"fisheye with two folds", CameraModelType::FISHEYE, {-.4f, 0.f, 0.f, .02f}, {}, 100.f},
            {"prism fisheye", CameraModelType::THIN_PRISM_FISHEYE, {.01f, -.002f, .0003f, -.00001f}, {.001f, -.002f, .0005f, -.0003f}, 70.f},
            {"panorama", CameraModelType::EQUIRECTANGULAR, {}, {}, 1.f}};
        return all;
    }

    // Every pixel against every splat, without bounds or tiles. A box that is too small shows as missing opacity.
    TEST_F(ParityExtGut, BoundsHoldEveryVisiblePixel) {
        Scene scene;
        auto scales = host(scene.scales);
        for (size_t i = 0; i < Scene::kCount; ++i) {
            if (i % 400 == 0) // some reach around the camera
                for (size_t c = 0; c < 3; ++c)
                    scales[i * 3 + c] += 1.8f;
            if (i % 5 == 0) // needles
                scales[i * 3 + i % 3] += 1.2f;
            if (i % 7 == 0) // discs
                scales[i * 3 + i % 3] -= 4.f;
        }
        // Faint ones next to the camera, across its plane.
        auto means = host(scene.means), logits = host(scene.opacity);
        for (size_t i = 7; i < Scene::kCount; i += 100) {
            means[i * 3 + 2] = 0.1f * means[i * 3 + 2] - 0.4f;
            means[i * 3] *= 0.3f;
            means[i * 3 + 1] *= 0.3f;
            logits[i] = -3.5f;
            for (size_t c = 0; c < 3; ++c)
                scales[i * 3 + c] += 1.f;
        }
        scene.means = gpu(means, {Scene::kCount, 3});
        scene.opacity = gpu(logits, {Scene::kCount, 1});
        scene.scales = gpu(scales, {Scene::kCount, 3});
        const auto quats = host(scene.quats), view = host(scene.view);
        const auto rotate = [&](const double* v) { // world to camera
            return std::array{view[0] * v[0] + view[1] * v[1] + view[2] * v[2], view[4] * v[0] + view[5] * v[1] + view[6] * v[2], view[8] * v[0] + view[9] * v[1] + view[10] * v[2]};
        };
        for (const auto& lens : lenses()) {
            SCOPED_TRACE(lens.name);
            auto params = lens.params(scene);
            params.camera_rays = true;
            auto saved = make_state();
            const auto out = forward(saved, scene, params, lens.on(Device::CPU));
            const auto alpha = host(out.alpha), rays = host(saved.camera_rays);
            ASSERT_EQ(rays.size(), alpha.size() * 3);

            struct Splat {
                double depth;
                std::array<double, 9> M; // camera to unit frame
                std::array<double, 3> gro;
                double opacity;
            };
            std::vector<Splat> splats;
            const bool pinhole = lens.model == CameraModelType::PINHOLE;
            for (size_t i = 0; i < Scene::kCount; ++i) {
                double q[4], length = 0;
                for (size_t c = 0; c < 4; ++c)
                    length += double(quats[i * 4 + c]) * quats[i * 4 + c];
                for (size_t c = 0; c < 4; ++c)
                    q[c] = quats[i * 4 + c] / std::sqrt(length);
                const auto [w, x, y, z] = std::array{q[0], q[1], q[2], q[3]};
                const double axes[3][3] = {{1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)},
                                           {2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)},
                                           {2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)}};
                const double world[3] = {means[i * 3], means[i * 3 + 1], means[i * 3 + 2]};
                auto centre = rotate(world);
                for (size_t c = 0; c < 3; ++c)
                    centre[c] += view[c * 4 + 3];
                Splat s{.depth = pinhole ? centre[2] : std::hypot(centre[0], centre[1], centre[2]), .opacity = 1 / (1 + std::exp(-double(logits[i])))};
                if (s.depth < 0.01)
                    continue;
                for (size_t a = 0; a < 3; ++a) {
                    const auto axis = rotate(axes[a]);
                    const double inverse = std::exp(-double(scales[i * 3 + a]));
                    s.gro[a] = -(axis[0] * centre[0] + axis[1] * centre[1] + axis[2] * centre[2]) * inverse;
                    for (size_t c = 0; c < 3; ++c)
                        s.M[a * 3 + c] = axis[c] * inverse;
                }
                splats.push_back(s);
            }
            std::ranges::stable_sort(splats, {}, &Splat::depth);

            size_t wrong = 0, covered = 0;
            double worst = 0;
#pragma omp parallel for reduction(+ : wrong, covered) reduction(max : worst)
            for (size_t pixel = 0; pixel < alpha.size(); ++pixel) {
                const double d[3] = {rays[pixel * 3], rays[pixel * 3 + 1], rays[pixel * 3 + 2]};
                double T = 1;
                if (std::isfinite(d[0]))
                    for (const Splat& s : splats) {
                        double g[3];
                        for (size_t a = 0; a < 3; ++a)
                            g[a] = s.M[a * 3] * d[0] + s.M[a * 3 + 1] * d[1] + s.M[a * 3 + 2] * d[2];
                        if (!(g[0] * s.gro[0] + g[1] * s.gro[1] + g[2] * s.gro[2] < 0))
                            continue;
                        const double x = g[1] * s.gro[2] - g[2] * s.gro[1], y = g[2] * s.gro[0] - g[0] * s.gro[2], z = g[0] * s.gro[1] - g[1] * s.gro[0];
                        const double a = s.opacity * std::exp(-0.5 * (x * x + y * y + z * z) / (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]));
                        if (a < 1. / 255)
                            continue;
                        T *= 1 - std::min(a, 0.999);
                        if (T < 1e-4)
                            break;
                    }
                const double difference = std::abs(1 - T - alpha[pixel]);
                covered += T < 0.9;
                worst = std::max(worst, difference);
                wrong += difference > 1e-4;
            }
            std::printf("[gut] %-22s %zu of %zu pixels off by more than 0.0001, largest %.2g, %zu covered\n", lens.name, wrong, alpha.size(), worst, covered);
            EXPECT_GT(covered, alpha.size() / 10);
            // A splat right at the visible limit of 1/255 may fall on either side of it.
            EXPECT_LE(wrong, 5u);
            EXPECT_LE(worst, 0.005);
            gut().release(saved);
        }
    }

    TEST_F(ParityExtGut, RayCacheMatchesPerPixelRays) {
        const Scene scene;
        for (const auto& lens : lenses()) {
            if (lens.radial.empty()) // needs coefficients, see below
                continue;
            SCOPED_TRACE(lens.name);
            const auto params = lens.params(scene);
            auto cached = make_state(), per_pixel = make_state();
            Gradients a(scene), b(scene);
            (void)forward(cached, scene, params, lens.on(Device::CPU));
            const auto with = forward(cached, scene, params, lens.on(Device::CPU));
            EXPECT_EQ(state_of(cached).ray_cache.size(), 1u);
            // Coefficients on the GPU cannot be compared with those of an earlier frame.
            const auto without = forward(per_pixel, scene, params, lens.on(Device::GPU));
            EXPECT_EQ(state_of(per_pixel).ray_cache.size(), 0u);
            // A splat right at the visible limit of 1/255 may fall on either side of it.
            constexpr size_t kEdge = 20;
            expect_close("image", with.image, without.image, 2e-5, kEdge);
            expect_close("alpha", with.alpha, without.alpha, 2e-5, kEdge);
            expect_close("depth", with.depth, without.depth, 2e-5, kEdge);
            backward(cached, scene, a.bind());
            backward(per_pixel, scene, b.bind());
            for (size_t slot = 0; slot < 6; ++slot)
                expect_close(kNames[slot], a.tensors[slot], b.tensors[slot], 2e-4, kEdge * 16);

            auto other = params;
            other.intrinsics.fx += 1.f;
            (void)forward(cached, scene, other, lens.on(Device::CPU));
            EXPECT_EQ(state_of(cached).ray_cache.size(), 2u);
            for (auto* saved : {&cached, &per_pixel}) {
                gut().release(*saved);
                (void)gut().release_caches(*saved);
            }
            EXPECT_TRUE(state_of(cached).ray_cache.empty());
        }
    }

    // 65536 tiles still have 16-bit keys, 65792 do not. The camera is the same, so the shared pixels are too.
    // Past the angle where the image radius stops growing, a lens would show the scene a second time. The slope of the
    // radius of this one is zero twice, at 0.981 and 1.177, and only the angles up to the first belong to the image.
    TEST_F(ParityExtGut, FisheyeRaysStopAtTheFirstFold) {
        const Scene scene;
        const std::vector<float> k{-.4f, 0.f, 0.f, .02f};
        const auto radius = [&](const double t) { return t * (1 + t * t * (k[0] + t * t * (k[1] + t * t * (k[2] + t * t * k[3])))); };
        double fold = 0;
        while (radius(fold + 1e-5) > radius(fold))
            fold += 1e-5;
        ASSERT_NEAR(fold, 0.9806, 1e-4);
        const float focal = 100.f;
        auto params = scene.params(CameraModelType::FISHEYE, focal);
        params.camera_rays = true;
        auto saved = make_state();
        forward(saved, scene, params, {Tensor::from_vector(k, {k.size()}, Device::CPU), {}});
        const auto rays = host(saved.camera_rays);
        size_t seen = 0, beyond = 0;
        for (size_t y = 0; y < Scene::kHeight; ++y)
            for (size_t x = 0; x < Scene::kWidth; ++x) {
                const float* d = &rays[3 * (y * Scene::kWidth + x)];
                const double r = std::hypot(double(x) + 0.5 - Scene::kWidth * 0.5, double(y) + 0.5 - Scene::kHeight * 0.5) / focal;
                if (r > radius(fold) * 1.001) {
                    ++beyond;
                    ASSERT_FALSE(std::isfinite(d[0])) << "pixel " << x << ", " << y;
                } else if (r < radius(fold) * 0.999) {
                    ++seen;
                    ASSERT_TRUE(std::isfinite(d[0])) << "pixel " << x << ", " << y;
                    const double angle = std::atan2(std::hypot(double(d[0]), double(d[1])), double(d[2]));
                    ASSERT_LT(angle, fold) << "pixel " << x << ", " << y;
                    ASSERT_NEAR(radius(angle), r, 1e-4) << "pixel " << x << ", " << y;
                }
            }
        EXPECT_GT(seen, 5000u);
        EXPECT_GT(beyond, 5000u);
        gut().release(saved);
    }

    TEST_F(ParityExtGut, BothTileKeyWidthsRenderTheSame) {
        Scene scene;
        auto p = host(scene.means);
        for (size_t i = 0; i < Scene::kCount; ++i) { // spread over the whole image, up to its last tiles
            p[i * 3 + 2] = 3.f + std::abs(p[i * 3 + 2]);
            p[i * 3] *= p[i * 3 + 2] / 7.f;
            p[i * 3 + 1] *= p[i * 3 + 2] / 5.f;
        }
        scene.means = gpu(p, {Scene::kCount, 3});
        scene.scales = gpu(uniform(Scene::kCount * 3, -6.f, -4.f, 61), {Scene::kCount, 3});
        scene.view = Tensor::eye(4, Device::GPU);
        std::array<Tensor, 2> images;
        for (size_t i = 0; i < 2; ++i) {
            const int width = i == 0 ? 4096 : 4112;
            auto saved = make_state();
            auto params = scene.params();
            params.full_image = {4096, width};
            params.intrinsics = {3400.f, 3400.f, 2048.f, 2048.f};
            params.render_mode = ops::GsplatRenderMode::RGB;
            images[i] = forward(saved, scene, params).image.slice(2, 0, 4096).contiguous();
            EXPECT_GT(state_of(saved).frame.intersections, 10000u);
            gut().release(saved);
            (void)gut().release_caches(saved);
        }
        EXPECT_TRUE(images[0].all_close(images[1], 0.f, 0.f));
        const auto last = images[0].slice(1, 3600, 4096).slice(2, 3600, 4096);
        EXPECT_GT(last.max().item<float>(), 0.35f) << "nothing was drawn near the last tiles";
    }

    // Optimizer state of SH-rest, degree 3.
    struct RestState {
        Tensor parameter, packed, bounds, value_bounds, tags;
        explicit RestState(const Scene& s) : parameter(s.rest.clone()) {
            packed = Tensor::zeros({s.rest.numel() * 2}, Device::GPU, DataType::UInt8);
            bounds = Tensor::zeros({(Scene::kCount + 255) / 256, 4}, Device::GPU);
            tags = Tensor::zeros({Scene::kCount, 2}, Device::GPU, DataType::UInt8);
        }
        void step(Tensor gradient, const ops::ShColorGradient* color) {
            const Tensor none;
            // Steps in proportion to the gradient, which a division by the second moment would hide.
            const ops::AdamHyper hyper{.beta1 = 0.9f, .beta2 = 0.999f, .eps = 1.f};
            lfs::training::training_ops(GpuBackend::Vulkan).adam->step_sh_lazy(parameter, packed, bounds, value_bounds, gradient, color, {tags, 1}, {.frozen = none, .crop_damping = none, .screen_share = none}, hyper, {}, {.primitives = int(Scene::kCount), .layout_slots = 12, .active_bases = 16, .step_size = 100.f, .bc2_sqrt_rcp = 0.f});
        }
    };

    TEST_F(ParityExtGut, ColorGradientStepsShRestLikeTheStoredGradient) {
        ASSERT_TRUE(gut().sh_color_gradient);
        const Scene scene;
        const auto params = scene.params();
        auto a = make_state(), b = make_state(), c = make_state();
        Gradients stored(scene), color(scene), discarded(scene);
        (void)forward(a, scene, params);
        backward(a, scene, stored.bind());
        EXPECT_GT(stored.asked[5], 0);

        ops::ShColorGradient binding;
        auto gradients = color.bind();
        gradients.sh_color_gradient = &binding;
        (void)forward(b, scene, params);
        backward(b, scene, gradients);
        gradients = discarded.bind();
        gradients.discard_sh_rest = true;
        (void)forward(c, scene, params);
        backward(c, scene, gradients);
        for (const Gradients* g : {&color, &discarded}) {
            EXPECT_EQ(g->asked[5], 0) << "SH-rest storage was asked for";
            for (size_t slot = 0; slot < 5; ++slot)
                expect_close(kNames[slot], g->tensors[slot], stored.tensors[slot], 1e-5);
        }

        ASSERT_TRUE(binding.color_gradient.is_valid());
        RestState with_stored(scene), with_color(scene);
        with_stored.step(stored.tensors[5].clone(), nullptr);
        with_color.step({}, &binding);
        expect_close("SH step", with_color.parameter.sub(scene.rest), with_stored.parameter.sub(scene.rest), 1e-3);
        for (auto* saved : {&a, &b, &c})
            gut().release(*saved);
    }

    TEST_F(ParityExtGut, LossPhaseLendsBuffersTheBackwardDoesNotNeed) {
        const Scene scene;
        const auto params = scene.params();
        auto lending = make_state(), keeping = make_state();
        Gradients a(scene), b(scene);
        const auto lent = forward(lending, scene, params), kept = forward(keeping, scene, params);
        const size_t available = gut().loss_phase_available_bytes(lending);
        ASSERT_GT(available, 0u);
        {
            const auto allocate = gut().begin_loss_phase(lending);
            std::vector<ops::StepScratch> scratch;
            scratch.push_back(allocate(available));
            for (int i = 0; i < 6; ++i)
                scratch.push_back(allocate(4096));
            for (auto& s : scratch) {
                ASSERT_TRUE(s.storage.is_valid());
                ASSERT_EQ(s.native, nullptr);
                auto noise = Tensor::empty(s.storage.shape(), Device::CPU, s.storage.dtype());
                std::memset(noise.data_ptr(), 0xa5, noise.bytes());
                s.storage.copy_(noise.gpu());
            }
        }
        backward(lending, scene, a.bind());
        backward(keeping, scene, b.bind());
        for (size_t slot = 0; slot < 6; ++slot)
            expect_close(kNames[slot], a.tensors[slot], b.tensors[slot], 1e-5);
        // The next frame takes the buffers back.
        const auto again = forward(lending, scene, params);
        EXPECT_TRUE(again.image.all_close(kept.image, 0.f, 0.f));
        EXPECT_TRUE(again.alpha.all_close(kept.alpha, 0.f, 0.f));
        for (auto* saved : {&lending, &keeping})
            gut().release(*saved);
    }

    TEST(ParityExtGutService, RejectsScalingModifier) {
        for (const auto backend : {GpuBackend::Vulkan, GpuBackend::CUDA}) {
            if (!lfs::core::gpu_backend_available(backend))
                continue;
            const GpuBackendScope scope(backend);
            const auto* table = lfs::training::training_ops(backend).gsplat;
            ops::GsplatSaved saved{.backend = table->create()};
            const lfs::core::Camera camera;
            lfs::core::SplatData model;
            const Tensor background = Tensor::zeros({3}, Device::GPU);
            for (const float modifier : {0.f, 0.5f, 1.0000001f, 2.f}) {
                lfs::training::RenderOutput output;
                const auto result = lfs::training::gsplat_render(*table, saved, camera, model, background, 0, 0, 0, 0, modifier, false, ops::GsplatRenderMode::RGB, {}, output);
                EXPECT_EQ(result.code, ops::RasterResult::Code::Failed);
                EXPECT_NE(std::string(result.message).find("scaling_modifier"), std::string::npos);
                EXPECT_FALSE(output.image.is_valid());
            }
        }
    }
} // namespace
