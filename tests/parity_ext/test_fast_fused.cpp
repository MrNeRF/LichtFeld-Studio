/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// The Vulkan FastGS backward steps the optimizer while it computes the gradients. These tests hold it against the
// path that stores the gradients and steps afterwards, and check that a frame whose compact buffers were too small
// leaves no trace.

#include "core/tensor.hpp"
#include "core/tensor_backend.hpp"
#include "joint_moments.hpp"
#include "lfs/training/ops/registry.hpp"
#include "training/vulkan/fast_state.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <optional>
#include <random>
#include <vector>

namespace {
    namespace ops = lfs::gpu_ops;
    using namespace parity_ext;
    using lfs::core::GpuBackend;
    using lfs::training::vulkan::FastState;

    constexpr size_t kWidth = 211, kHeight = 133;
    constexpr size_t kSlots = 12, kCells = 48, kRest = 45; // SH degree 3
    constexpr std::array<int, 5> kWidths{3, 3, 4, 1, 3};

    const ops::FastRasterOps& fast() { return *lfs::training::training_ops(GpuBackend::Vulkan).fast; }

    size_t padded(size_t n) { return (n + 31) / 32 * 32; }

    struct Model {
        size_t n = 0;
        ops::ShStorage storage = ops::ShStorage::Float32;
        std::array<Tensor, 6> values, moments, bounds;
        Tensor sh_bounds, ray, info, blend_peak, rendered, scale_loss, opacity_loss, erank_loss, dc_loss, sh_loss, row_tags, sh_tags;

        Model clone() const {
            Model m = *this;
            for (auto* group : {&m.values, &m.moments, &m.bounds})
                for (auto& t : *group)
                    t = t.clone();
            for (auto* t : {&m.sh_bounds, &m.ray, &m.info, &m.blend_peak, &m.rendered, &m.scale_loss, &m.opacity_loss,
                            &m.erank_loss, &m.dc_loss, &m.sh_loss, &m.row_tags, &m.sh_tags})
                if (t->is_valid())
                    *t = t->clone();
            return m;
        }
        std::vector<const Tensor*> all() const {
            std::vector<const Tensor*> result;
            for (const auto* group : {&values, &moments, &bounds})
                for (const auto& t : *group)
                    result.push_back(&t);
            for (const auto* t : {&sh_bounds, &ray, &info, &blend_peak, &rendered, &scale_loss, &opacity_loss, &erank_loss, &dc_loss, &sh_loss, &row_tags, &sh_tags})
                if (t->is_valid())
                    result.push_back(t);
            return result;
        }
    };

    Model make_model(size_t n, ops::ShStorage storage) {
        Model m{.n = n, .storage = storage};
        const size_t blocks = (n + 255) / 256;
        // A good part of the splats lies outside the view or behind it.
        auto means = uniform(n * 3, -1.f, 1.f, 1);
        for (size_t i = 0; i < n; ++i) {
            means[i * 3] *= 3.f;
            means[i * 3 + 1] *= 2.f;
            means[i * 3 + 2] = 1.5f + 3.f * means[i * 3 + 2];
        }
        const float size = n > 10000 ? -4.6f : -2.6f;
        auto rotations = uniform(n * 4, -1.f, 1.f, 3);
        for (size_t i = 0; i < n; ++i)
            rotations[i * 4] += 1.5f;
        m.values = {gpu(means, {n, 3}), gpu(uniform(n * 3, size - 0.8f, size + 0.8f, 2), {n, 3}), gpu(rotations, {n, 4}),
                    gpu(uniform(n, -4.f, 2.f, 4), {n, 1}), gpu(uniform(n * 3, -2.5f, 2.5f, 5), {n, 3}), Tensor{}};
        if (storage == ops::ShStorage::Q16) {
            auto codes = Tensor::empty({padded(n) * kRest}, Device::CPU, DataType::Float16);
            auto* data = static_cast<uint16_t*>(codes.data_ptr());
            std::mt19937 rng(6);
            for (size_t i = 0; i < codes.numel(); ++i)
                data[i] = uint16_t(rng());
            m.values[5] = codes.gpu();
            std::vector<float> bounds(blocks * 2);
            for (size_t b = 0; b < blocks; ++b) {
                bounds[b * 2] = -0.2f - 0.001f * float(b % 7);
                bounds[b * 2 + 1] = 0.25f;
            }
            m.sh_bounds = gpu(bounds, {blocks, 2});
        } else {
            m.values[5] = gpu(uniform(padded(n) * kCells, -0.2f, 0.2f, 6), {padded(n) * kCells});
            if (storage == ops::ShStorage::IeeeFloat16)
                m.values[5] = m.values[5].to(DataType::Float16);
        }
        for (size_t slot = 0; slot < 6; ++slot) {
            const size_t cells = slot == 5 ? padded(n) * kCells * 2 : n * kWidths[slot] * 4;
            m.moments[slot] = Tensor::zeros({cells}, Device::GPU, DataType::UInt8);
            m.bounds[slot] = Tensor::zeros({blocks, 4}, Device::GPU);
        }
        // Earlier views had other cameras; every fifth splat has not been seen before.
        auto ray = uniform(n * 6, -0.5f, 0.5f, 7);
        for (size_t i = 0; i < n; ++i) {
            ray[i * 6 + 3] = ray[i * 6 + 4] = 0.f;
            ray[i * 6 + 5] = i % 5 == 0 ? -1.f : 0.f;
        }
        m.ray = gpu(ray, {n, 6});
        m.info = Tensor::zeros({4, n}, Device::GPU);
        m.blend_peak = Tensor::zeros({n}, Device::GPU);
        m.rendered = Tensor::zeros({n}, Device::GPU);
        for (auto* t : {&m.scale_loss, &m.opacity_loss, &m.erank_loss, &m.dc_loss, &m.sh_loss})
            *t = Tensor::zeros({1}, Device::GPU);
        for (auto* t : {&m.row_tags, &m.sh_tags})
            *t = Tensor::zeros({n, 2}, Device::GPU, DataType::UInt8);
        return m;
    }

    struct Fixture {
        Tensor view = Tensor::eye(4, Device::GPU), camera = Tensor::zeros({3}, Device::GPU);
        Tensor background = gpu({0.12f, 0.07f, 0.18f}, {3});
        Tensor error = gpu(uniform(kWidth * kHeight, 0.f, 0.2f, 11), {kHeight, kWidth});
        Tensor frozen, crop, far, share;
        mutable Tensor none;

        explicit Fixture(size_t n) {
            const auto mask = [n](size_t every, size_t at) {
                auto t = Tensor::empty({n}, Device::CPU, DataType::Bool);
                auto* data = static_cast<uint8_t*>(t.data_ptr());
                for (size_t i = 0; i < n; ++i)
                    data[i] = i % every == at;
                return t.gpu();
            };
            frozen = mask(17, 3);
            crop = mask(13, 5);
            far = mask(7, 2);
            share = gpu(uniform(n, 0.f, 0.6f, 12), {n});
        }
    };

    struct Options {
        float beta1 = 0.9f, eps = 1e-15f, step = 1e-3f, bc2 = 1.02f;
        bool regularize = true, extras = true, render_normal = false, share = true;
        int gradient_seed = 21;
        uint32_t lazy_step = 0; // 0 steps every row
        bool one_pixel = false; // free of the order in which subgroups add their parts
        std::function<void(ops::BackwardAdam&)> adjust;
    };

    ops::RasterResult forward(ops::FastSaved& saved, const Fixture& f, Model& m, const Options& o, std::array<Tensor, 4>& out,
                              bool radial = false) {
        const ops::SplatInputs inputs{m.values[0], m.values[1], m.values[2], m.values[3], m.values[4], m.values[5], m.sh_bounds};
        const ops::FastParams params{.full_image = {int(kHeight), int(kWidth)}, .intrinsics = {140.f, 140.f, kWidth * 0.5f, kHeight * 0.5f}, .sh = {m.storage, 16, 16}, .render_normal = o.render_normal, .render_depth = true, .radial_sort = radial};
        return fast().forward(saved, inputs, f.view, f.camera, f.background, f.none, params,
                              {out[0], out[1], out[2], out[3]}, f.none);
    }

    ops::BackwardAdam make_adam(const Fixture& f, Model& m, const Options& o) {
        const auto group = [&](size_t slot) {
            const bool sh = slot == 5, q16 = sh && m.storage == ops::ShStorage::Q16;
            return ops::BackwardAdamParam{
                .parameter = m.values[slot],
                .packed_moments = m.moments[slot],
                .joint_bounds = m.bounds[slot],
                .sh_value_bounds = q16 ? m.sh_bounds : f.none,
                .frozen_mask = o.extras ? f.frozen : f.none,
                .crop_damping_mask = o.extras ? f.crop : f.none,
                .screen_share = o.extras && o.share && slot == 1 ? f.share : f.none,
                .joint_bits = sh ? 8 : 16,
                .value_bits = sh && m.storage != ops::ShStorage::Float32 ? 16 : 0,
                .value_cells = q16 ? int(kRest) : 0,
                .primitives = int(m.n),
                .elements = sh ? int(m.values[5].numel()) : int(m.n) * kWidths[slot],
                .attributes = sh ? int(kCells) : kWidths[slot],
                .step_size = o.step * float(slot + 1),
                .bc2_sqrt_rcp = o.bc2,
                .frozen_lr_scale = slot % 2 ? 0.f : 0.25f,
                .cropbox_lr_scale = 0.5f,
                .screen_share_limit = slot == 1 ? 0.3f : 0.f,
                .screen_share_penalty = slot == 1 ? 0.1f : 0.f,
                .enabled = true,
            };
        };
        ops::BackwardAdam adam{.groups = {group(0), group(1), group(2), group(3), group(4), group(5)},
                               .scale_reg_loss = m.scale_loss,
                               .opacity_reg_loss = m.opacity_loss,
                               .beta1 = o.beta1,
                               .eps = o.eps};
        adam.rendered_count = m.rendered;
        adam.blend_peak = m.blend_peak;
        if (o.regularize) {
            adam.scale_reg_weight = 0.01f;
            adam.flatten_reg_weight = 0.02f;
            adam.opacity_reg_weight = 0.03f;
            adam.erank_reg_weight = 0.01f;
            adam.dc_reg_weight = 0.02f;
            adam.sh_rest_reg_weight = 0.05f;
            adam.erank_reg_loss = m.erank_loss;
            adam.dc_reg_loss = m.dc_loss;
            adam.sh_rest_reg_loss = m.sh_loss;
        }
        if (o.extras) {
            adam.per_splat_mean_step = true;
            adam.mean_step_median_extent = 0.004f;
            adam.mean_step_far_mask = f.far;
            adam.ray_depth_state = m.ray;
            adam.ray_depth_lr = 0.01f;
            adam.ray_depth_mean_lr = o.step;
        }
        if (o.lazy_step != 0) {
            adam.step_seed = o.lazy_step;
            adam.lazy_geometry = {m.row_tags, o.lazy_step};
            adam.lazy_sh_rest = {m.sh_tags, o.lazy_step};
        }
        if (o.adjust)
            o.adjust(adam);
        return adam;
    }

    void backward(ops::FastSaved& saved, const Fixture& f, Model& m, const Options& o) {
        const auto adam = make_adam(f, m, o);
        const size_t pixels = kWidth * kHeight;
        auto image = uniform(pixels * 3, -0.01f, 0.01f, uint32_t(o.gradient_seed));
        auto depth = uniform(pixels, -0.002f, 0.002f, uint32_t(o.gradient_seed + 1));
        if (o.one_pixel) {
            const size_t at = (kHeight / 2) * kWidth + kWidth / 2;
            for (size_t i = 0; i < pixels; ++i) {
                if (i == at)
                    continue;
                image[i] = image[pixels + i] = image[2 * pixels + i] = 0.f;
                depth[i] = 0.f;
            }
        }
        const Tensor normal = o.render_normal ? gpu(uniform(pixels * 3, -0.002f, 0.002f, uint32_t(o.gradient_seed + 2)), {3, kHeight, kWidth}) : f.none;
        fast().backward(saved, {gpu(image, {3, kHeight, kWidth}), f.none, gpu(depth, {1, kHeight, kWidth}), normal},
                        m.info, o.one_pixel ? f.none : f.error, f.none, f.none, adam,
                        o.one_pixel ? DensificationType::None : DensificationType::MRNF);
    }

    ops::FastSaved make_state(bool fused = true) {
        ops::FastSaved saved{.backend = fast().create()};
        static_cast<FastState&>(*saved.backend).fused = fused;
        return saved;
    }
    FastState& state_of(ops::FastSaved& saved) { return static_cast<FastState&>(*saved.backend); }

    std::vector<float> decoded(const Model& m, size_t slot) {
        return decode_moments(m.moments[slot], m.bounds[slot], m.n, slot == 5 ? 0 : size_t(kWidths[slot]));
    }

    // SH-rest coefficients in whichever storage the model uses, without the padding rows.
    std::vector<float> sh_values(const Model& m) {
        if (m.storage != ops::ShStorage::Q16) {
            auto values = host(m.values[5]);
            for (size_t cell = 0; cell < values.size(); ++cell)
                if (sh_row(cell) >= m.n)
                    values[cell] = 0.f;
            return values;
        }
        return decode_q16(m.values[5], m.sh_bounds, m.n);
    }

    void expect_near(const char* name, const std::vector<float>& a, const std::vector<float>& b, double limit, size_t outliers = 0) {
        const auto d = compare(a, b, limit);
        std::printf("[fused] %-18s largest %.3g mean %.3g above %zu of %zu\n", name, d.largest, d.mean, d.above, d.count);
        EXPECT_LE(d.above, outliers) << name << ": largest difference " << d.largest << " with limit " << limit;
    }
    // The loss scalars are sums over workgroups in no fixed order, so two equal steps give them only nearly equal.
    void expect_same_bits(const Model& a, const Model& b, bool losses) {
        const auto x = a.all(), y = b.all();
        ASSERT_EQ(x.size(), y.size());
        for (size_t i = 0; i < x.size(); ++i) {
            if (losses || x[i]->numel() > 1)
                EXPECT_TRUE(bytes(*x[i]) == bytes(*y[i])) << "tensor " << i;
            else
                EXPECT_NEAR(host(*x[i])[0], host(*y[i])[0], 1e-5f * std::abs(host(*y[i])[0])) << "loss " << i;
        }
    }

    class ParityExtFast : public testing::Test {
    protected:
        void SetUp() override {
            if (!lfs::core::gpu_backend_available(GpuBackend::Vulkan))
                GTEST_SKIP() << "Vulkan device unavailable";
            scope_.emplace(GpuBackend::Vulkan);
        }
        void TearDown() override { scope_.reset(); }
        std::optional<lfs::core::GpuBackendScope> scope_;
    };

    constexpr const char* kNames[6] = {"means", "scaling", "rotation", "opacity", "sh0", "shN"};

    // The step moves a parameter by its first moment alone, so every value is linear in the gradients and the
    // comparison is not blurred by a division through a tiny second moment.
    TEST_F(ParityExtFast, SplitRecordsFusedStepMatchesStoredGradients) {
        struct Case {
            size_t n;
            ops::ShStorage storage;
            bool normal, linear;
        };
        for (const auto& [n, storage, normal, linear] : {Case{1000, ops::ShStorage::Float32, true, true},
                                                         Case{150000, ops::ShStorage::Q16, false, true},
                                                         Case{3001, ops::ShStorage::IeeeFloat16, false, true},
                                                         Case{3001, ops::ShStorage::Q16, false, false}}) {
            SCOPED_TRACE("splats " + std::to_string(n));
            std::printf("[fused] %zu splats\n", n);
            const Fixture f(n);
            Model fused = make_model(n, storage), stored = fused.clone();
            auto a = make_state(true), b = make_state(false);
            Options o{.render_normal = normal};
            if (linear)
                o = {.eps = 1.f, .step = 0.05f, .bc2 = 0.f, .render_normal = normal, .share = false};
            for (int step = 0; step < 3; ++step) {
                o.gradient_seed = 21 + 5 * step;
                for (auto [saved, model] : {std::pair{&a, &fused}, std::pair{&b, &stored}}) {
                    std::array<Tensor, 4> out;
                    ASSERT_EQ(forward(*saved, f, *model, o, out).code, ops::RasterResult::Code::Success);
                    backward(*saved, f, *model, o);
                }
            }
            // With the real settings a gradient of nearly 0 still makes a whole step, in either direction.
            const size_t outliers = linear ? 0 : n / 50;
            for (size_t slot = 0; slot < 6; ++slot) {
                const double quantum = slot == 5 && storage != ops::ShStorage::Float32 ? 3e-5 : 0;
                const auto x = slot == 5 ? sh_values(fused) : host(fused.values[slot]);
                const auto y = slot == 5 ? sh_values(stored) : host(stored.values[slot]);
                // One splat sits right in front of the camera. A single rounding step in the first frame, which the
                // unordered sums can cause, moves it by 5e-5 in the third.
                const size_t near_camera = linear && slot == 0 ? 3 : 0;
                expect_near(kNames[slot], x, y, 2e-5 + quantum, outliers + near_camera);
                if (near_camera != 0)
                    EXPECT_EQ(compare(x, y, 1e-4).above, 0u) << kNames[slot];
                expect_near((std::string(kNames[slot]) + " moments").c_str(), decoded(fused, slot), decoded(stored, slot),
                            slot == 5 ? 0.3 : 2e-2, outliers + n / 500);
            }
            EXPECT_GT(compare(host(stored.ray), host(make_model(n, storage).ray), 1e-4).above, n / 10);
            expect_near("ray depth", host(fused.ray), host(stored.ray), 1e-4);
            const auto statistics = host(stored.info);
            // Sums over many pixels in no fixed order.
            expect_near("statistics", host(fused.info), statistics, 1e-3 + 2e-6 * std::ranges::max(statistics));
            expect_near("blend peak", host(fused.blend_peak), host(stored.blend_peak), 1e-5);
            EXPECT_EQ(host(fused.rendered), host(stored.rendered));
            const std::array losses{std::tuple{"scale loss", fused.scale_loss, stored.scale_loss}, std::tuple{"opacity loss", fused.opacity_loss, stored.opacity_loss},
                                    std::tuple{"erank loss", fused.erank_loss, stored.erank_loss}, std::tuple{"dc loss", fused.dc_loss, stored.dc_loss},
                                    std::tuple{"sh loss", fused.sh_loss, stored.sh_loss}};
            for (const auto& [name, x, y] : losses) {
                EXPECT_GT(host(y)[0], 0.f) << name;
                expect_near(name, host(x), host(y), 1e-4 * std::abs(host(y)[0]));
            }
        }
    }

    TEST_F(ParityExtFast, CompactBuffersRegrowAndDeferredOverflowLeavesNoTrace) {
        constexpr size_t n = 150000;
        const Fixture f(n);
        for (const uint32_t lazy_step : {0u, 7u}) {
            SCOPED_TRACE("lazy step " + std::to_string(lazy_step));
            const Options o{.lazy_step = lazy_step, .one_pixel = true};
            const Model start = make_model(n, ops::ShStorage::Q16);
            Model roomy = start.clone(), tight = start.clone(), deferred = start.clone();
            std::array<Tensor, 4> expected, actual;

            auto a = make_state();
            state_of(a).visible_capacity = n;
            ASSERT_EQ(forward(a, f, roomy, o, expected).code, ops::RasterResult::Code::Success);
            const size_t rows = state_of(a).visible_rows;
            EXPECT_GT(rows, 2000u);
            EXPECT_LT(rows, n / 2);
            backward(a, f, roomy, o);

            const auto same_image = [&] {
                for (size_t i = 0; i < 3; ++i)
                    EXPECT_TRUE(bytes(actual[i]) == bytes(expected[i])) << "output " << i;
            };
            // The host sees the count at once and draws again.
            auto b = make_state();
            state_of(b).visible_capacity = 256;
            ASSERT_EQ(forward(b, f, tight, o, actual).code, ops::RasterResult::Code::Success);
            EXPECT_GE(state_of(b).visible_capacity, rows);
            EXPECT_LT(state_of(b).visible_capacity, n);
            same_image();
            backward(b, f, tight, o);
            expect_same_bits(tight, roomy, false);

            // The host sees it only after the backward, which then must not have touched anything.
            const auto& table = fast();
            auto c = make_state();
            for (const bool rows_overflow : {true, false}) {
                SCOPED_TRACE(rows_overflow ? "splats" : "instances");
                if (rows_overflow)
                    state_of(c).visible_capacity = 256;
                else
                    table.set_instance_capacity_for_testing(c, 256);
                table.set_deferred_count(c, true);
                ASSERT_EQ(forward(c, f, deferred, o, actual).code, ops::RasterResult::Code::Success);
                backward(c, f, deferred, o);
                EXPECT_EQ(table.resolve_deferred_count(c, true).code, ops::RasterResult::Code::CapacityOverflow);
                EXPECT_EQ(table.resolve_deferred_count(c, false).code, ops::RasterResult::Code::CapacityOverflow);
                expect_same_bits(deferred, start, true);
                table.set_instance_capacity_for_testing(c, 0);
            }
            ops::RasterResult result;
            for (int attempt = 0; attempt < 3; ++attempt) {
                table.set_deferred_count(c, true);
                ASSERT_EQ(forward(c, f, deferred, o, actual).code, ops::RasterResult::Code::Success);
                backward(c, f, deferred, o);
                result = table.resolve_deferred_count(c, true);
                if (result.code != ops::RasterResult::Code::CapacityOverflow)
                    break;
            }
            EXPECT_EQ(result.code, ops::RasterResult::Code::Success);
            EXPECT_TRUE(result.has_work);
            same_image();
            expect_same_bits(deferred, roomy, false);
        }
    }

    // Rows leave the view and come back. Left alone until then, or until everything is settled, they end up where a
    // step of every row takes them. A row that comes back is drawn before it catches up, so the shapes hardly move here
    // and the colours stay within the range where their gradients do not depend on them.
    TEST_F(ParityExtFast, LazyRowsMatchStepsOfEveryRow) {
        ASSERT_TRUE(fast().lazy_adam);
        const size_t n = 20000;
        for (const auto& [storage, regularize] : {std::pair{ops::ShStorage::Float32, false}, {ops::ShStorage::Q16, false}, {ops::ShStorage::Q16, true}}) {
            SCOPED_TRACE(testing::Message() << "storage " << int(storage) << " regularized " << regularize);
            std::printf("[fused] storage %d regularized %d\n", int(storage), regularize);
            Fixture f(n);
            Model lazy = make_model(n, storage);
            lazy.values[4] = gpu(uniform(n * 3, -0.4f, 0.4f, 5), {n, 3});
            if (storage == ops::ShStorage::Q16)
                lazy.sh_bounds = lazy.sh_bounds.mul(0.1f);
            else
                lazy.values[5] = lazy.values[5].mul(0.1f);
            Model every = lazy.clone();
            const Model start = lazy.clone();
            auto a = make_state(), b = make_state();
            constexpr std::array<float, 6> rates{1e-6f, 1e-6f, 1e-5f, 1e-6f, 1e-3f, 1e-4f};
            Options o{.regularize = regularize, .adjust = [&](ops::BackwardAdam& adam) {
                          for (size_t slot = 0; slot < 6; ++slot)
                              adam.groups[slot].step_size = rates[slot];
                          adam.ray_depth_state = f.none;
                      }};
            constexpr uint32_t steps = 24;
            std::vector<std::byte> first; // SH tags after the first step
            for (uint32_t step = 1; step <= steps; ++step) {
                // A pan to both sides, for a third of the way with an unmoved camera.
                const float shift = step % 3 == 0 ? 0.f : 2.5f * std::sin(float(step));
                f.view = gpu({1.f, 0.f, 0.f, shift, 0.f, 1.f, 0.f, 0.1f * shift, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f}, {4, 4});
                f.camera = gpu({-shift, -0.1f * shift, 0.f}, {3});
                o.gradient_seed = 21 + int(step) * 5;
                for (auto [saved, model] : {std::pair{&a, &lazy}, std::pair{&b, &every}}) {
                    o.lazy_step = model == &lazy ? step : 0;
                    std::array<Tensor, 4> out;
                    ASSERT_EQ(forward(*saved, f, *model, o, out).code, ops::RasterResult::Code::Success);
                    backward(*saved, f, *model, o);
                }
                if (step == 1)
                    first = bytes(lazy.sh_tags);
            }
            o.lazy_step = steps;
            const auto rendered = host(lazy.rendered);
            const auto stale = [&](const Tensor& tags) {
                const auto data = bytes(tags);
                std::array<size_t, 2> count{}; // rows that wait, rows that never stepped
                for (size_t row = 0; row < n; ++row) {
                    uint16_t tag;
                    std::memcpy(&tag, &data[row * 2], 2);
                    count[0] += tag != 0 && tag != steps;
                    count[1] += tag == 0;
                }
                return count;
            };
            const auto waiting = stale(lazy.sh_tags);
            EXPECT_GT(waiting[0], n / 20);
            EXPECT_GT(stale(lazy.row_tags)[0], n / 20);
            fast().settle_lazy(make_adam(f, lazy, o), {storage, 16, 16});
            EXPECT_EQ(stale(lazy.row_tags)[0], 0u);
            EXPECT_EQ(stale(lazy.sh_tags)[0], 0u);
            // The pull on SH-rest starts with a row's first gradient, a dense one at once.
            const auto late = [&](size_t row) { return first[row * 2] == std::byte{0}; };
            const auto sh = [&](const Model& m) {
                auto values = sh_values(m);
                for (size_t cell = 0; cell < values.size(); ++cell)
                    if (late(storage == ops::ShStorage::Q16 ? cell / kRest : std::min(sh_row(cell), n - 1)))
                        values[cell] = 0.f;
                return values;
            };
            for (size_t slot = 0; slot < 6; ++slot) {
                const auto values = [&](const Model& m) { return slot == 5 ? sh(m) : host(m.values[slot]); };
                const auto x = values(lazy), y = values(every);
                const double step_size = rates[slot];
                const auto d = compare(x, y, step_size * 0.5), moved = compare(y, values(start), step_size);
                std::printf("[fused] %-8s off by %.3g steps on average, %.3g at most, %zu of %zu by more than half a step; moved by %.3g steps\n",
                            kNames[slot], d.mean / step_size, d.largest / step_size, d.above, d.count, moved.mean / step_size);
                EXPECT_GT(moved.above, d.count / 20) << kNames[slot];
                // 8-bit moments make a dense step of SH-rest inexact, see ParityExtLazyAdam.
                EXPECT_LT(d.mean, moved.mean * (slot == 5 ? 0.1 : 0.02)) << kNames[slot];
            }
        }
    }

    TEST_F(ParityExtFast, DeferredEmptyFrameIsSkipped) {
        const size_t n = 1000;
        const Fixture f(n);
        Model m = make_model(n, ops::ShStorage::Float32);
        m.values[3].fill_(-100.f);
        const Model start = m.clone();
        const auto& table = fast();
        auto s = make_state();
        std::array<Tensor, 4> out;
        table.set_deferred_count(s, true);
        ASSERT_EQ(forward(s, f, m, {}, out).code, ops::RasterResult::Code::Success);
        backward(s, f, m, {});
        const auto result = table.resolve_deferred_count(s, true);
        EXPECT_EQ(result.code, ops::RasterResult::Code::Success);
        EXPECT_FALSE(result.has_work);
        expect_same_bits(m, start, true);
        for (const float v : host(out[1]))
            ASSERT_EQ(v, 0.f);
    }

    // Folding, noise and the limits on the shape give what the separate operations give after the step.
    TEST_F(ParityExtFast, FoldNoiseAndClampMatchSeparateOps) {
        const size_t n = 5000;
        const Fixture f(n);
        const auto* tables = lfs::training::training_ops(GpuBackend::Vulkan).mrnf;
        ASSERT_NE(tables, nullptr);
        ASSERT_NE(tables->growth, nullptr);
        struct Window {
            Tensor weight, views, peak, renders;
        };
        const auto window = [&] {
            return Window{gpu(uniform(n, 0.f, 1.f, 31), {n}), gpu(uniform(n, 0.f, 3.f, 32), {n}), gpu(uniform(n, 0.f, 0.2f, 33), {n}), Tensor::zeros({n}, Device::GPU)};
        };
        const auto visibility = gpu(uniform(n, -0.3f, 1.f, 34), {n});
        const float max_elongation = 1.8f, min_thickness = 0.4f;
        Model fused = make_model(n, ops::ShStorage::Float32), separate = fused.clone();
        auto low = host(fused.values[3]);
        for (float& v : low)
            v -= 4.f; // the noise reaches nearly transparent splats only
        for (size_t i = 0; i < n; i += 3)
            low[i] += 5.f;
        fused.values[3] = gpu(low, {n, 1});
        separate.values[3] = fused.values[3].clone();
        Window x = window(), y = window();
        size_t visible = 0;
        std::vector<int> rows;
        Tensor visible_rows;
        const float noise = 0.4f, median = 0.01f;
        const uint64_t seed = 0x1234567890abcdefull;
        Options o{.eps = 1.f, .step = 0.05f, .bc2 = 0.f, .extras = false};
        const auto run = [&](Model& m, const Window& w, bool in_backward) {
            auto s = make_state();
            std::array<Tensor, 4> out;
            Options local = o;
            local.adjust = [&](ops::BackwardAdam& adam) {
                adam.on_visible_rows = [&, in_backward](const Tensor& r, bool applied) {
                    EXPECT_EQ(applied, in_backward);
                    visible = r.numel();
                    visible_rows = r.clone();
                    const auto data = bytes(r);
                    rows.resize(visible);
                    std::memcpy(rows.data(), data.data(), data.size());
                };
                if (!in_backward)
                    return;
                adam.fold = {.refine_weight = w.weight, .densification_info = m.info, .coverage_views = w.views, .frozen = f.frozen, .step_peak = m.blend_peak, .peak = w.peak, .renders = w.renders, .inverse_peak_scale = 1.5f};
                adam.noise = {.enabled = true, .visibility = visibility, .frozen = f.crop, .lr_mean_noise_weight = noise, .median_scale = median, .max_logit = 1e30f, .seed = seed};
                adam.clamp = {.enabled = true, .max_elongation = max_elongation, .min_thickness = min_thickness, .deleted = f.far, .skip = f.frozen, .flat_skip = f.crop};
            };
            ASSERT_EQ(forward(s, f, m, local, out).code, ops::RasterResult::Code::Success);
            backward(s, f, m, local);
        };
        run(separate, y, false);
        const auto scales = host(separate.values[1]);
        ASSERT_GT(visible, 0u);
        EXPECT_TRUE(std::ranges::is_sorted(rows));
        const auto rendered = host(separate.rendered);
        EXPECT_EQ(size_t(std::ranges::count_if(rendered, [](float v) { return v > 0.f; })), visible);
        for (const int r : rows)
            ASSERT_GT(rendered[size_t(r)], 0.f);
        ASSERT_NE(tables->growth->fold_step_stats_sparse, nullptr);
        tables->growth->fold_step_stats_sparse(visible_rows, y.weight, separate.info, y.views, f.frozen, separate.blend_peak, y.peak, y.renders, 1.5f);
        tables->noise(separate.values[0], separate.values[3], visibility, f.crop, {.seed = seed, .lr_mean = noise, .noise_weight = 1.f, .median_scale = median});
        run(fused, x, true);
        ASSERT_GT(visible, 0u);

        expect_near("weights", host(x.weight), host(y.weight), 1e-5);
        expect_near("covered views", host(x.views), host(y.views), 0);
        // Large sums, whose last bits depend on the order in which the pixels arrive.
        const auto statistics = host(separate.info);
        expect_near("statistics", host(fused.info), statistics, 1e-3 + 2e-6 * std::ranges::max(statistics));
        expect_near("peaks", host(x.peak), host(y.peak), 1e-6);
        EXPECT_EQ(host(x.renders), host(y.renders));
        expect_near("noisy means", host(fused.values[0]), host(separate.values[0]), 2e-6);
        const auto quiet = compare(host(fused.values[0]), host(make_model(n, ops::ShStorage::Float32).values[0]), 1e-4);
        EXPECT_GT(quiet.above, n / 20) << "the noise moved nothing";

        const auto clamped = host(fused.values[1]);
        const auto flag = [](const Tensor& t) { return t.cpu().to(DataType::Int32).to_vector_int(); };
        const auto deleted = flag(f.far), skip = flag(f.frozen), flat = flag(f.crop);
        size_t changed = 0;
        for (size_t i = 0; i < n; ++i) {
            std::array<float, 3> s{scales[i * 3], scales[i * 3 + 1], scales[i * 3 + 2]}, sorted = s;
            std::ranges::sort(sorted);
            if (!deleted[i] && !skip[i])
                for (float& v : s) {
                    if (v == sorted[2])
                        v = std::min(v, sorted[1] + std::log(max_elongation));
                    else if (v == sorted[0] && !flat[i])
                        v = std::max(v, sorted[1] + std::log(min_thickness));
                }
            for (size_t c = 0; c < 3; ++c) {
                ASSERT_NEAR(clamped[i * 3 + c], s[c], 2e-5f) << "splat " << i << " axis " << c;
                changed += clamped[i * 3 + c] != scales[i * 3 + c] && std::abs(clamped[i * 3 + c] - scales[i * 3 + c]) > 1e-3f;
            }
        }
        EXPECT_GT(changed, n / 10);
        // A limited axis keeps no momentum that pushes it back out.
        const auto momentum = decoded(fused, 1);
        for (size_t i = 0; i < n; ++i)
            for (size_t c = 0; c < 3; ++c) {
                const float moved = clamped[i * 3 + c] - scales[i * 3 + c], u = momentum[(i * 3 + c) * 2];
                if (moved < -1e-3f)
                    ASSERT_GE(u, 0.f) << "splat " << i;
                else if (moved > 1e-3f)
                    ASSERT_LE(u, 0.f) << "splat " << i;
            }
    }

    // Sorted by distance the splat at the image's edge lies behind the one in the middle; by view depth in front.
    TEST_F(ParityExtFast, RadialSortOrdersByDistance) {
        for (const size_t fill : {size_t(0), size_t(140000)}) {
            SCOPED_TRACE(fill);
            const size_t n = fill + 2;
            // Everything after the first two is behind the camera.
            std::vector<float> means(n * 3, -5.f), scales(n * 3, 0.f), rotations(n * 4, 0.f), opacity(n, 6.f), colours(n * 3, -1.7f);
            const std::array<float, 6> both{0.f, 0.f, 2.f, 1.2f, 0.f, 1.9f};
            std::ranges::copy(both, means.begin());
            for (size_t i = 0; i < n; ++i)
                rotations[i * 4] = 1.f;
            colours[0] = 1.7f;     // the middle one is red
            colours[3 + 1] = 1.7f; // the one at the side green
            const ops::SplatInputs inputs{gpu(means, {n, 3}), gpu(scales, {n, 3}), gpu(rotations, {n, 4}), gpu(opacity, {n}), gpu(colours, {n, 3}), Tensor{}, Tensor{}};
            const Tensor view = Tensor::eye(4, Device::GPU), camera = Tensor::zeros({3}, Device::GPU);
            Tensor none;
            for (const bool radial : {false, true}) {
                auto s = make_state();
                Tensor image, alpha, depth, normal;
                const ops::FastParams params{.full_image = {32, 32}, .intrinsics = {20.f, 20.f, 12.f, 16.f}, .radial_sort = radial};
                ASSERT_EQ(fast().forward(s, inputs, view, camera, none, none, params, {image, alpha, depth, normal}, none).code,
                          ops::RasterResult::Code::Success);
                const auto pixels = host(image);
                const size_t at = 16 * 32 + 18;
                if (radial)
                    EXPECT_GT(pixels[at], pixels[32 * 32 + at]);
                else
                    EXPECT_LT(pixels[at], pixels[32 * 32 + at]);
            }
        }
    }
} // namespace
