/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// Lazy Adam leaves rows without a gradient alone and catches them up in closed form. These tests hold it against the
// dense steps it stands for, and the Vulkan kernels against the CUDA ones.

#include "core/tensor.hpp"
#include "core/tensor_backend.hpp"
#include "joint_moments.hpp"
#include "lfs/training/ops/registry.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <optional>
#include <string>

namespace {
    using namespace parity_ext;
    namespace ops = lfs::gpu_ops;
    using lfs::core::GpuBackend;
    using lfs::core::GpuBackendScope;

    constexpr size_t kRows = 1500; // the last of its 6 blocks is not full
    constexpr ops::AdamHyper kHyper{.beta1 = 0.9f, .beta2 = 0.999f, .eps = 1e-15f};
    constexpr ops::AdamModifiers kModifiers{.frozen_lr_scale = 0.f, .cropbox_lr_scale = 0.5f};

    const ops::AdamOps* cuda_lazy_ops() {
        if (!lfs::core::gpu_backend_available(GpuBackend::CUDA))
            return nullptr;
        const auto* table = lfs::training::training_ops(GpuBackend::CUDA).adam;
        return table && table->lazy ? table : nullptr;
    }
    const ops::AdamOps& vulkan_ops() { return *lfs::training::training_ops(GpuBackend::Vulkan).adam; }

    size_t padded() { return (kRows + 31) / 32 * 32; }
    // Which rows a step has a gradient for: some often, some once in a while, one block never.
    bool active(size_t row, int step) {
        if (row / 256 == 3)
            return false;
        const size_t period = 1 + row * 7 % 23;
        return (size_t(step) + row) % period == 0;
    }
    float gradient_at(size_t cell, int step, float scale) {
        uint32_t h = uint32_t(cell) * 0x9e3779b9u ^ uint32_t(step) * 0x85ebca6bu;
        h = (h ^ h >> 15) * 0x7feb352du;
        h = (h ^ h >> 13) * 0x846ca68bu;
        return scale * (float(h ^ h >> 16) / 2147483648.f - 1.f);
    }
    Tensor mask(size_t every, size_t at) {
        auto t = Tensor::empty({kRows}, Device::CPU, DataType::Bool);
        for (size_t i = 0; i < kRows; ++i)
            static_cast<uint8_t*>(t.data_ptr())[i] = i % every == at;
        return t.gpu();
    }

    // sh0 and rotation.
    struct Rows {
        std::array<Tensor, 2> parameter, packed, bounds, gradient;
        Tensor tags;
        Rows() {
            constexpr std::array<size_t, 2> widths{3, 4};
            for (size_t i = 0; i < 2; ++i) {
                parameter[i] = gpu(uniform(kRows * widths[i], -1.f, 1.f, uint32_t(3 + i)), {kRows, widths[i]});
                packed[i] = Tensor::zeros({kRows, widths[i] * 4}, Device::GPU, DataType::UInt8);
                bounds[i] = Tensor::zeros({(kRows + 255) / 256, 4}, Device::GPU);
            }
            tags = Tensor::zeros({kRows, 2}, Device::GPU, DataType::UInt8);
        }
        void set_gradient(int step, float scale) {
            constexpr std::array<size_t, 2> widths{3, 4};
            for (size_t i = 0; i < 2; ++i) {
                std::vector<float> g(kRows * widths[i], 0.f);
                for (size_t row = 0; row < kRows; ++row)
                    if (active(row, step))
                        for (size_t c = 0; c < widths[i]; ++c)
                            g[row * widths[i] + c] = gradient_at(row * 8 + i * 4 + c, step, scale);
                gradient[i] = gpu(g, {kRows, widths[i]});
            }
        }
        ops::JointStep joint(size_t i) {
            return {.parameter = parameter[i], .packed = packed[i], .bounds = bounds[i], .gradient = gradient[i], .primitives = int(kRows), .attributes = i == 0 ? 3 : 4, .bits = 16, .lr = i == 0 ? 2.5e-3f : 1e-3f, .bc1_rcp = 1.1f, .bc2_sqrt_rcp = 1.3f};
        }
    };
    // SH-rest of degree 3.
    struct Rest {
        ops::ShStorage storage;
        Tensor parameter, packed, bounds, value_bounds, tags, gradient, color, means, view;
        explicit Rest(ops::ShStorage s) : storage(s) {
            const size_t blocks = (kRows + 255) / 256;
            if (s == ops::ShStorage::Q16) {
                auto codes = Tensor::empty({padded() * 45}, Device::CPU, DataType::Float16);
                std::mt19937 rng(5);
                for (size_t i = 0; i < codes.numel(); ++i)
                    static_cast<uint16_t*>(codes.data_ptr())[i] = uint16_t(rng());
                parameter = codes.gpu();
                std::vector<float> b(blocks * 2);
                for (size_t i = 0; i < blocks; ++i) {
                    b[i * 2] = -0.02f;
                    b[i * 2 + 1] = i == 1 ? -0.02f : 0.02f; // a block whose values are all equal
                }
                value_bounds = gpu(b, {blocks, 2});
            } else {
                parameter = gpu(uniform(padded() * kShCells, -0.02f, 0.02f, 5), {padded() * kShCells});
                if (s == ops::ShStorage::IeeeFloat16)
                    parameter = parameter.to(DataType::Float16);
            }
            packed = Tensor::zeros({padded() * kShCells * 2}, Device::GPU, DataType::UInt8);
            bounds = Tensor::zeros({blocks, 4}, Device::GPU);
            tags = Tensor::zeros({kRows, 2}, Device::GPU, DataType::UInt8);
            means = gpu(uniform(kRows * 3, -2.f, 2.f, 8), {kRows, 3});
            view = gpu({0.8f, 0.f, 0.6f, 0.3f, 0.f, 1.f, 0.f, -0.2f, -0.6f, 0.f, 0.8f, 4.f, 0.f, 0.f, 0.f, 1.f}, {4, 4});
        }
        // Four channels, of which the last is not a colour.
        void set_color(int step, float scale) {
            std::vector<float> g(kRows * 4, 0.f);
            for (size_t row = 0; row < kRows; ++row)
                for (size_t c = 0; c < 4; ++c)
                    g[row * 4 + c] = c == 3 || active(row, step) ? gradient_at(row * 4 + c, step, scale) : 0.f;
            color = gpu(g, {kRows, 4});
        }
        void set_gradient(int step, float scale) {
            std::vector<float> g(padded() * kShCells, 0.f);
            for (size_t cell = 0; cell < g.size(); ++cell)
                if (const size_t row = sh_row(cell); row < kRows && active(row, step) && cell / 128 % 12 * 4 + cell % 4 < 45)
                    g[cell] = gradient_at(cell, step, scale);
            gradient = gpu(g, {g.size()});
        }
        ops::ShStepParams params() const {
            return {.primitives = int(kRows), .layout_slots = 12, .active_bases = 16, .value_bits = storage == ops::ShStorage::Float32 ? 0 : 16, .value_cells = storage == ops::ShStorage::Q16 ? 45 : 0, .step_size = 1.5e-4f, .bc2_sqrt_rcp = 1.3f};
        }
        std::vector<float> values() const {
            return storage == ops::ShStorage::Q16 ? decode_q16(parameter, value_bounds, kRows) : host(parameter);
        }
    };

    // `share` of the values may differ by more than the limit.
    void expect_near(const std::string& name, const std::vector<float>& a, const std::vector<float>& b, double limit, double share = 0) {
        const auto d = compare(a, b, limit);
        std::printf("[lazy] %-26s largest %.3g mean %.3g above %zu of %zu\n", name.c_str(), d.largest, d.mean, d.above, d.count);
        EXPECT_LE(double(d.above), share * double(d.count)) << name << ": largest difference " << d.largest << " with limit " << limit;
    }
    // Codes that differ, and by how much at most. Backends compute logarithms and exponentials to their own last bit.
    template <class Code>
    void expect_same_codes(const std::string& name, const Tensor& a, const Tensor& b, double share) {
        const auto x = bytes(a), y = bytes(b);
        ASSERT_EQ(x.size(), y.size());
        size_t differing = 0;
        int largest = 0;
        for (size_t i = 0; i + sizeof(Code) <= x.size(); i += sizeof(Code)) {
            Code p, q;
            std::memcpy(&p, &x[i], sizeof(Code));
            std::memcpy(&q, &y[i], sizeof(Code));
            differing += p != q;
            largest = std::max(largest, std::abs(int(p) - int(q)));
        }
        std::printf("[lazy] %-26s %zu of %zu codes differ, by at most %d\n", name.c_str(), differing, x.size() / sizeof(Code), largest);
        EXPECT_LE(double(differing), share * double(x.size() / sizeof(Code))) << name;
        EXPECT_LE(largest, 1) << name;
    }

    class ParityExtLazyAdam : public testing::Test {
    protected:
        void SetUp() override {
            if (!lfs::core::gpu_backend_available(GpuBackend::Vulkan))
                GTEST_SKIP() << "Vulkan device unavailable";
            scope_.emplace(GpuBackend::Vulkan);
            ASSERT_TRUE(vulkan_ops().lazy);
        }
        void TearDown() override { scope_.reset(); }
        std::optional<GpuBackendScope> scope_;
    };
    constexpr int kSteps = 60;

    // Adam in double precision.
    struct Reference {
        std::vector<double> value, m, v;
        explicit Reference(const std::vector<float>& start) : value(start.begin(), start.end()), m(start.size()), v(start.size()) {}
        void step(size_t i, double gradient, double rate, double bc2) {
            m[i] = 0.9 * m[i] + 0.1 * gradient;
            v[i] = 0.999 * v[i] + 0.001 * gradient * gradient;
            value[i] -= rate * m[i] / (std::sqrt(v[i]) * bc2 + 1e-15);
        }
    };
    double crop_rate(size_t row) { return row % 11 == 4 ? 0.5 : 1; }

    // Packed moments round, once per step when dense and once per gradient when lazy. Lazy steps may not be further from
    // the exact result than dense ones.
    void expect_no_worse(const std::string& name, const Reference& reference, const std::vector<float>& lazy, const std::vector<float>& dense) {
        const std::vector<float> exact(reference.value.begin(), reference.value.end());
        const auto l = compare(lazy, exact, 0), d = compare(dense, exact, 0);
        std::printf("[lazy] %-10s error of lazy steps: largest %.3g mean %.3g, of dense steps: largest %.3g mean %.3g\n",
                    name.c_str(), l.largest, l.mean, d.largest, d.mean);
        // Catching up rounds at random, by up to a whole code where a dense step rounds by half of one.
        EXPECT_LE(l.largest, d.largest * 4) << name;
        EXPECT_LE(l.mean, d.mean * 1.1) << name;
    }

    TEST_F(ParityExtLazyAdam, RowsMatchDenseSteps) {
        const auto& adam = vulkan_ops();
        const Tensor none, crop = mask(11, 4);
        const ops::AdamMasks masks{.frozen = none, .crop_damping = crop, .screen_share = none};
        Rows lazy, dense;
        const auto start = host(lazy.parameter[0]);
        std::array references{Reference(start), Reference(host(lazy.parameter[1]))};
        for (int step = 1; step <= kSteps; ++step) {
            for (Rows* rows : {&lazy, &dense})
                rows->set_gradient(step, 1e-3f);
            for (size_t i = 0; i < 2; ++i) {
                const auto gradient = host(lazy.gradient[i]);
                for (size_t cell = 0; cell < gradient.size(); ++cell)
                    references[i].step(cell, gradient[cell], double(lazy.joint(i).lr) * 1.1 * crop_rate(cell / (3 + i)), 1.3);
            }
            const ops::LazyRows tags{lazy.tags, uint32_t(step)};
            adam.step_lazy(lazy.joint(0), lazy.joint(1), tags, masks, kHyper, kModifiers);
            const std::array steps{dense.joint(0), dense.joint(1)};
            adam.step_batch(steps, masks, kHyper, kModifiers);
            if (step == 1 || step == kSteps)
                for (const auto& g : {lazy.gradient[0], lazy.gradient[1], dense.gradient[0], dense.gradient[1]})
                    EXPECT_EQ(compare(host(g), std::vector<float>(g.numel(), 0.f), 0).above, 0u) << "gradients are cleared";
        }
        adam.settle(lazy.joint(0), lazy.joint(1), {lazy.tags, kSteps}, masks, kHyper, kModifiers);
        EXPECT_GT(compare(host(lazy.parameter[0]), start, 1e-2).above, kRows);
        for (size_t i = 0; i < 2; ++i) {
            const std::string name = i == 0 ? "sh0" : "rotation";
            expect_no_worse(name, references[i], host(lazy.parameter[i]), host(dense.parameter[i]));
            const size_t width = i == 0 ? 3 : 4;
            expect_near(name + " moments", decode_moments(lazy.packed[i], lazy.bounds[i], kRows, width),
                        decode_moments(dense.packed[i], dense.bounds[i], kRows, width), 1e-2);
        }
        // Every row that ever stepped is at the last step now, and settling again changes nothing.
        const auto tags = bytes(lazy.tags);
        for (size_t row = 0; row < kRows; ++row) {
            uint16_t tag;
            std::memcpy(&tag, &tags[row * 2], 2);
            ASSERT_EQ(tag, row / 256 == 3 ? 0 : kSteps) << "row " << row;
        }
        const auto before = bytes(lazy.packed[1]);
        adam.settle(lazy.joint(0), lazy.joint(1), {lazy.tags, kSteps}, masks, kHyper, kModifiers);
        EXPECT_TRUE(before == bytes(lazy.packed[1]));
    }

    // Real spherical harmonics of degree 1 to 3 with the signs 3D Gaussian splatting uses.
    std::array<double, 15> sh_rest_basis(double x, double y, double z) {
        const double a = 0.4886025119029199, b = 1.0925484305920792, c = 0.5900435899266435, d = 1.4453057213202770;
        return {-a * y, a * z, -a * x,
                b * x * y, -b * y * z, 0.3153915652525200 * (3 * z * z - 1), -b * x * z, b / 2 * (x * x - y * y),
                -c * y * (3 * x * x - y * y), 2 * d * x * y * z, -0.4570457994644658 * y * (5 * z * z - 1),
                0.3731763325901154 * z * (5 * z * z - 3), -0.4570457994644658 * x * (5 * z * z - 1), d * z * (x * x - y * y),
                -c * x * (x * x - 3 * y * y)};
    }

    TEST_F(ParityExtLazyAdam, ShRestMatchesDenseSteps) {
        const auto& adam = vulkan_ops();
        const Tensor none, crop = mask(11, 4);
        const ops::AdamMasks masks{.frozen = none, .crop_damping = crop, .screen_share = none};
        for (const auto& [storage, color] : {std::pair{ops::ShStorage::Float32, false}, {ops::ShStorage::Float32, true}, {ops::ShStorage::IeeeFloat16, true}, {ops::ShStorage::Q16, false}, {ops::ShStorage::Q16, true}}) {
            SCOPED_TRACE(testing::Message() << "storage " << int(storage) << " color " << color);
            Rest lazy(storage), dense(storage);
            const auto start = lazy.values();
            Reference reference(start);
            // Coefficient and row of a value; Q16 keeps them row by row, the others in tiles of four.
            const auto position = [&](size_t i) {
                return storage == ops::ShStorage::Q16 ? std::pair{i % 45, i / 45} : std::pair{i / 128 % 12 * 4 + i % 4, sh_row(i)};
            };
            // The camera centre is -transpose(R) t.
            const auto means = host(lazy.means), view = host(lazy.view);
            std::vector<std::array<double, 15>> basis(kRows);
            for (size_t row = 0; row < kRows; ++row) {
                double d[3], length = 0;
                for (size_t c = 0; c < 3; ++c) {
                    d[c] = means[row * 3 + c];
                    for (size_t r = 0; r < 3; ++r)
                        d[c] += double(view[r * 4 + c]) * view[r * 4 + 3];
                    length += d[c] * d[c];
                }
                length = std::sqrt(length);
                basis[row] = sh_rest_basis(d[0] / length, d[1] / length, d[2] / length);
            }
            for (int step = 1; step <= kSteps; ++step) {
                for (Rest* rest : {&lazy, &dense}) {
                    if (color)
                        rest->set_color(step, 1e-3f);
                    else
                        rest->set_gradient(step, 1e-3f);
                }
                const auto gradient = host(color ? lazy.color : lazy.gradient);
                for (size_t i = 0; i < start.size(); ++i) {
                    const auto [k, row] = position(i);
                    if (row >= kRows || k >= 45)
                        continue;
                    const size_t cell = row / 32 * 32 * kShCells + k / 4 * 128 + row % 32 * 4 + k % 4;
                    const double g = color ? gradient[row * 4 + k % 3] * basis[row][k / 3] : gradient[cell];
                    reference.step(i, g, 1.5e-4 * crop_rate(row), 1.3);
                }
                for (Rest* rest : {&lazy, &dense}) {
                    const ops::ShColorGradient source{rest->color, rest->means, rest->view};
                    const ops::LazyRows tags = rest == &lazy ? ops::LazyRows{rest->tags, uint32_t(step)} : ops::LazyRows{};
                    adam.step_sh_lazy(rest->parameter, rest->packed, rest->bounds, rest->value_bounds, color ? none : rest->gradient,
                                      color ? &source : nullptr, tags, masks, kHyper, kModifiers, rest->params());
                    if (!color && step == 1)
                        EXPECT_EQ(compare(host(rest->gradient), std::vector<float>(rest->gradient.numel(), 0.f), 0).above, 0u);
                }
                if (step % 16 == 0)
                    adam.tighten_sh_bounds(lazy.packed, lazy.bounds, int(kRows), 12);
            }
            adam.settle_sh(lazy.parameter, lazy.packed, lazy.bounds, lazy.value_bounds, {lazy.tags, kSteps}, masks, kHyper, kModifiers, lazy.params());
            EXPECT_GT(compare(lazy.values(), start, 1e-3).above, kRows * 10);
            expect_no_worse("values", reference, lazy.values(), dense.values());
        }
    }

    // The 8-bit codes cannot follow a slow decay in small steps, so the closed form is held against a dense reference
    // in full precision.
    TEST_F(ParityExtLazyAdam, ClosedFormMatchesFullPrecision) {
        const auto& adam = vulkan_ops();
        const Tensor none;
        const ops::AdamMasks masks{.frozen = none, .crop_damping = none, .screen_share = none};
        for (const uint32_t wait : {1u, 2u, 40u, 3000u}) {
            Rows rows;
            std::vector<float> g(kRows * 3, 0.f);
            for (size_t i = 0; i < g.size(); ++i)
                g[i] = gradient_at(i, 1, 1e-3f);
            rows.gradient = {gpu(g, {kRows, 3}), Tensor::zeros({kRows, 4}, Device::GPU)};
            const auto start = host(rows.parameter[0]);
            adam.step_lazy(rows.joint(0), rows.joint(1), {rows.tags, 1}, masks, kHyper, kModifiers);
            adam.settle(rows.joint(0), rows.joint(1), {rows.tags, 1 + wait}, masks, kHyper, kModifiers);
            const auto actual = host(rows.parameter[0]);
            double largest = 0;
            for (size_t i = 0; i < g.size(); ++i) {
                double p = start[i], m = 0, v = 0;
                for (uint32_t step = 0; step <= wait; ++step) {
                    const double gradient = step == 0 ? g[i] : 0;
                    m = 0.9 * m + 0.1 * gradient;
                    v = 0.999 * v + 0.001 * gradient * gradient;
                    p -= 2.5e-3 * 1.1 * m / (std::sqrt(v) * 1.3 + 1e-15);
                }
                largest = std::max(largest, std::abs(p - actual[i]));
            }
            std::printf("[lazy] waited %u steps: largest error %.3g\n", wait, largest);
            EXPECT_LT(largest, 2e-6);
        }
    }

    TEST_F(ParityExtLazyAdam, MatchesCuda) {
        const auto* cuda = cuda_lazy_ops();
        if (!cuda)
            GTEST_SKIP() << "the CUDA backend has no lazy Adam";
        const auto run = [](const ops::AdamOps& adam, auto& rows, auto& rests) {
            const Tensor none, frozen = mask(17, 3), crop = mask(11, 4);
            const ops::AdamMasks masks{.frozen = frozen, .crop_damping = crop, .screen_share = none};
            // A jump in the size of the gradients, which the bounds have to follow.
            for (int step = 1; step <= kSteps; ++step) {
                const float scale = step == 40 ? 1e3f : 1e-3f;
                rows.set_gradient(step, scale);
                adam.step_lazy(rows.joint(0), rows.joint(1), {rows.tags, uint32_t(step)}, masks, kHyper, kModifiers);
                for (size_t i = 0; i < rests.size(); ++i) {
                    auto& rest = rests[i];
                    rest.set_color(step, scale);
                    rest.set_gradient(step, scale);
                    const ops::ShColorGradient source{rest.color, rest.means, rest.view};
                    adam.step_sh_lazy(rest.parameter, rest.packed, rest.bounds, rest.value_bounds, i % 2 ? none : rest.gradient,
                                      i % 2 ? &source : nullptr, {rest.tags, uint32_t(step)}, masks, kHyper, kModifiers, rest.params());
                    if (step == 30)
                        adam.tighten_sh_bounds(rest.packed, rest.bounds, int(kRows), 12);
                }
            }
            adam.settle(rows.joint(0), rows.joint(1), {rows.tags, kSteps + 5}, masks, kHyper, kModifiers);
            for (auto& rest : rests)
                adam.settle_sh(rest.parameter, rest.packed, rest.bounds, rest.value_bounds, {rest.tags, kSteps + 5}, masks, kHyper, kModifiers, rest.params());
        };
        const auto make_rests = [] {
            return std::array{Rest(ops::ShStorage::Float32), Rest(ops::ShStorage::Float32), Rest(ops::ShStorage::Q16), Rest(ops::ShStorage::Q16), Rest(ops::ShStorage::IeeeFloat16)};
        };
        Rows actual;
        auto actual_rests = make_rests();
        run(vulkan_ops(), actual, actual_rests);
        scope_.reset();
        const GpuBackendScope scope(GpuBackend::CUDA);
        Rows expected;
        auto expected_rests = make_rests();
        run(*cuda, expected, expected_rests);
        for (size_t i = 0; i < 2; ++i) {
            const std::string name = i == 0 ? "sh0" : "rotation";
            expect_near(name, host(actual.parameter[i]), host(expected.parameter[i]), 1e-5);
            EXPECT_TRUE(bytes(actual.bounds[i]) == bytes(expected.bounds[i])) << name;
            expect_same_codes<uint16_t>(name + " moments", actual.packed[i], expected.packed[i], 1e-3);
        }
        EXPECT_TRUE(bytes(actual.tags) == bytes(expected.tags));
        for (size_t i = 0; i < actual_rests.size(); ++i) {
            const auto &a = actual_rests[i], &b = expected_rests[i];
            const std::string name = "rest " + std::to_string(i);
            // A moment halfway between two codes may round either way, which moves its value by a fraction of a step.
            expect_near(name, a.values(), b.values(), 2e-5, 1e-4);
            EXPECT_LT(compare(a.values(), b.values(), 0).largest, 1.5e-4) << name;
            EXPECT_TRUE(bytes(a.bounds) == bytes(b.bounds)) << name;
            expect_same_codes<uint8_t>(name + " moments", a.packed, b.packed, 1e-4);
            EXPECT_TRUE(bytes(a.tags) == bytes(b.tags));
            if (a.storage == ops::ShStorage::Q16)
                EXPECT_TRUE(bytes(a.value_bounds) == bytes(b.value_bounds)) << name;
        }
    }
} // namespace
