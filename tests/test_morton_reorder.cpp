/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda/memory_arena.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/error.hpp"
#include "core/event_bridge/control_boundary.hpp"
#include "core/memory_pressure.hpp"
#include "core/parameters.hpp"
#include "core/scene.hpp"
#include "core/sh_value_quant.hpp"
#include "core/sh_value_quant_kernels.hpp"
#include "core/splat_data.hpp"
#include "core/splat_exportable_storage.hpp"
#include "core/tensor.hpp"
#include "core/tensor_cuda_interop.hpp"
#include "cuda_backend_test.hpp"
#include "kernels/morton_reorder_kernels.hpp"
#include "lfs/training/joint_adam_codec.hpp"
#include "lfs/training/live_model_mutation_guard.hpp"
#include "lfs/training/morton_reorder.hpp"
#include "lfs/training/ops/registry.hpp"
#include "lfs/training/sh_value_codec.hpp"
#include "lfs/training/sh_value_storage.hpp"
#include "optimizer/adam_optimizer.hpp"
#include "training/trainer.hpp"
#include "training/training_setup.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <filesystem>
#include <gtest/gtest.h>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace lfs::core;
using namespace lfs::training;

namespace {

    SplatData make_mixed_splat(const size_t n, const int sh_degree = 3) {
        const size_t rest = sh_degree > 0
                                ? static_cast<size_t>(sh_degree * (sh_degree + 2))
                                : size_t{0};
        std::vector<float> means(n * 3);
        std::vector<float> sh0(n * 3);
        std::vector<float> scaling(n * 3);
        std::vector<float> rotation(n * 4, 0.0f);
        std::vector<float> opacity(n, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            means[i * 3 + 0] = static_cast<float>((i * 17) % 97) * 0.03f;
            means[i * 3 + 1] = static_cast<float>((i * 13) % 89) * 0.04f;
            means[i * 3 + 2] = static_cast<float>((i * 11) % 83) * 0.05f;
            sh0[i * 3 + 0] = 0.01f * static_cast<float>(i + 1);
            sh0[i * 3 + 1] = 0.02f * static_cast<float>(i + 1);
            sh0[i * 3 + 2] = 0.03f * static_cast<float>(i + 1);
            scaling[i * 3 + 0] = -1.5f - 0.001f * static_cast<float>(i);
            scaling[i * 3 + 1] = -1.6f - 0.001f * static_cast<float>(i);
            scaling[i * 3 + 2] = -1.7f - 0.001f * static_cast<float>(i);
            rotation[i * 4] = 1.0f;
            rotation[i * 4 + 1] = 0.001f * static_cast<float>(i);
            opacity[i] = -1.0f + 0.0005f * static_cast<float>(i);
        }
        Tensor shN = rest == 0
                         ? Tensor::zeros({size_t{0}}, Device::GPU)
                         : Tensor::zeros({n, rest, size_t{3}}, Device::GPU);
        if (rest > 0) {
            auto cpu = shN.cpu();
            auto* p = cpu.ptr<float>();
            for (size_t i = 0; i < n * rest * 3; ++i) {
                p[i] = 0.02f * static_cast<float>((i % 11) + 1) *
                       (1.0f + 0.001f * static_cast<float>(i / 3));
            }
            shN = cpu.gpu();
        }
        return SplatData(
            sh_degree,
            Tensor::from_vector(means, {n, size_t{3}}, Device::GPU),
            Tensor::from_vector(sh0, {n, size_t{1}, size_t{3}}, Device::GPU),
            std::move(shN),
            Tensor::from_vector(scaling, {n, size_t{3}}, Device::GPU),
            Tensor::from_vector(rotation, {n, size_t{4}}, Device::GPU),
            Tensor::from_vector(opacity, {n, size_t{1}}, Device::GPU),
            1.0f);
    }

    void fill_joint_contiguous(
        AdamParamState& state,
        const size_t n,
        const int n_attr,
        const auto& m_of,
        const auto& v_of) {
        using C = joint_adam::Codec16;
        ASSERT_TRUE(state.is_joint());
        ASSERT_EQ(state.joint_bits, 16);
        const size_t nb = joint_adam::n_bounds_for_prims(n);
        std::vector<std::uint8_t> packed(n * static_cast<size_t>(n_attr) * 4, 0);
        std::vector<float> bounds(nb * 4, 0.0f);
        for (size_t b = 0; b < nb; ++b) {
            const size_t begin = b * 256;
            const size_t end = std::min(n, begin + 256);
            float mm[4];
            std::vector<float> bm;
            std::vector<float> bv;
            bm.reserve((end - begin) * static_cast<size_t>(n_attr));
            bv.reserve(bm.capacity());
            for (size_t i = begin; i < end; ++i) {
                for (int a = 0; a < n_attr; ++a) {
                    bm.push_back(m_of(i, a));
                    bv.push_back(v_of(i, a));
                }
            }
            C::reduce_bounds(bm.data(), bv.data(), bm.size(), mm);
            bounds[b * 4 + 0] = mm[0];
            bounds[b * 4 + 1] = mm[1];
            bounds[b * 4 + 2] = mm[2];
            bounds[b * 4 + 3] = mm[3];
            for (size_t i = begin; i < end; ++i) {
                for (int a = 0; a < n_attr; ++a) {
                    C::encode_g1g2(
                        packed.data(),
                        i * static_cast<size_t>(n_attr) + static_cast<size_t>(a),
                        m_of(i, a), v_of(i, a), mm[0], mm[1], mm[2], mm[3]);
                }
            }
        }
        ASSERT_EQ(cudaMemcpy(state.exp_avg.ptr<std::uint8_t>(), packed.data(),
                             packed.size(), cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(state.joint_bounds.ptr<float>(), bounds.data(),
                             bounds.size() * sizeof(float), cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }

    void decode_joint_contiguous_host(
        const AdamParamState& state,
        const size_t n,
        const int n_attr,
        std::vector<float>& m,
        std::vector<float>& v) {
        using C = joint_adam::Codec16;
        m.assign(n * static_cast<size_t>(n_attr), 0.0f);
        v.assign(n * static_cast<size_t>(n_attr), 0.0f);
        std::vector<std::uint8_t> packed(n * static_cast<size_t>(n_attr) * 4);
        const size_t nb = joint_adam::n_bounds_for_prims(n);
        std::vector<float> bounds(nb * 4);
        ASSERT_EQ(cudaMemcpy(packed.data(), state.exp_avg.ptr<std::uint8_t>(),
                             packed.size(), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(bounds.data(), state.joint_bounds.ptr<float>(),
                             bounds.size() * sizeof(float), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        for (size_t i = 0; i < n; ++i) {
            const float* mm = bounds.data() + 4 * (i / 256);
            for (int a = 0; a < n_attr; ++a) {
                const size_t cell = i * static_cast<size_t>(n_attr) + static_cast<size_t>(a);
                C::decode_g1g2(packed.data(), cell, mm[0], mm[1], mm[2], mm[3],
                               m[cell], v[cell]);
            }
        }
    }

    [[nodiscard]] double max_abs_diff(const Tensor& a, const Tensor& b) {
        auto ac = a.cpu().contiguous();
        auto bc = b.cpu().contiguous();
        EXPECT_EQ(ac.numel(), bc.numel());
        const auto* pa = ac.ptr<float>();
        const auto* pb = bc.ptr<float>();
        double m = 0.0;
        for (size_t i = 0; i < ac.numel(); ++i) {
            m = std::max(m, std::abs(static_cast<double>(pa[i]) - static_cast<double>(pb[i])));
        }
        return m;
    }

    struct ShValueQuantGuard {
        explicit ShValueQuantGuard(const bool enabled) {
            sh_value::set_sh_value_quant_enabled_for_testing(enabled);
        }
        ~ShValueQuantGuard() {
            sh_value::set_sh_value_quant_enabled_for_testing(std::nullopt);
        }
        ShValueQuantGuard(const ShValueQuantGuard&) = delete;
        ShValueQuantGuard& operator=(const ShValueQuantGuard&) = delete;
    };

    [[nodiscard]] size_t storage_capacity_elems(const Tensor& t) {
        if (!t.is_valid()) {
            return 0;
        }
        const size_t cap = t.capacity();
        return cap > 0 ? cap : t.numel();
    }

    void fill_capacity_tail(Tensor& t, const size_t logical_elems, const std::uint8_t pattern) {
        ASSERT_TRUE(t.is_valid());
        const size_t cap = storage_capacity_elems(t);
        ASSERT_GE(cap, logical_elems);
        if (cap == logical_elems) {
            return;
        }
        const size_t elem = dtype_size(t.dtype());
        auto* dst = static_cast<std::uint8_t*>(t.data_ptr()) + logical_elems * elem;
        ASSERT_EQ(cudaMemset(dst, static_cast<int>(pattern), (cap - logical_elems) * elem),
                  cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }

    [[nodiscard]] std::vector<std::uint8_t> copy_capacity_tail(
        const Tensor& t, const size_t logical_elems) {
        std::vector<std::uint8_t> out;
        if (!t.is_valid()) {
            return out;
        }
        const size_t cap = storage_capacity_elems(t);
        EXPECT_GE(cap, logical_elems);
        if (cap <= logical_elems) {
            return out;
        }
        const size_t elem = dtype_size(t.dtype());
        out.resize((cap - logical_elems) * elem);
        const auto* src = static_cast<const std::uint8_t*>(t.data_ptr()) + logical_elems * elem;
        EXPECT_EQ(cudaMemcpy(out.data(), src, out.size(), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return out;
    }

    [[nodiscard]] bool bytes_all_equal(
        const std::vector<std::uint8_t>& bytes, const std::uint8_t v) {
        return std::all_of(bytes.begin(), bytes.end(),
                           [v](const std::uint8_t b) { return b == v; });
    }

    [[nodiscard]] size_t sh_at_u16(const size_t prim, const size_t cell, const size_t n_cells) {
        constexpr size_t R = 32;
        return (prim / R) * (n_cells * R) + cell * R + (prim % R);
    }

} // namespace

TEST(MortonReorderTest, CadenceMatchesStopRefineAndZeroDisables) {
    EXPECT_FALSE(morton::should_reorder(0, 5000, 25000));
    EXPECT_FALSE(morton::should_reorder(1, 0, 25000));
    EXPECT_TRUE(morton::should_reorder(5000, 5000, 25000));
    EXPECT_TRUE(morton::should_reorder(25000, 5000, 25000));
    EXPECT_FALSE(morton::should_reorder(25001, 5000, 25000));
    EXPECT_FALSE(morton::should_reorder(4999, 5000, 25000));
}

// A few splats far outside the scene must not stretch the grid until the rest shares one Morton cell: equal codes
// would keep the near points in their (random) input order, and neighbouring rows would sit far apart in space.
// Runs on the selected tensor backend through its Morton ops.
TEST(MortonReorderTest, DistantOutliersKeepTheNearPointsSpreadOverManyCells) {
    if (!lfs::core::gpu_backend_available(lfs::core::default_gpu_backend()))
        GTEST_SKIP() << "GPU tensor backend unavailable";
    constexpr size_t kNear = 32768;
    constexpr size_t kFar = 8;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    std::vector<float> means;
    means.reserve((kNear + kFar) * 3);
    for (size_t i = 0; i < kNear * 3; ++i)
        means.push_back(unit(rng));
    for (size_t i = 0; i < kFar; ++i) {
        const float sign = (i % 2 == 0) ? 1.0f : -1.0f;
        means.insert(means.end(), {sign * 1e5f, sign * 2e5f * static_cast<float>(i + 1), -sign * 5e4f});
    }
    const auto n = kNear + kFar;
    const auto perm = lfs::training::training_morton_ops()
                          .permutation(Tensor::from_vector(means, {n, size_t{3}}, Device::GPU))
                          .to(DataType::Float32)
                          .cpu()
                          .to_vector();
    ASSERT_EQ(perm.size(), n);

    double step_sum = 0.0;
    size_t steps = 0;
    int64_t previous = -1;
    for (const float value : perm) {
        const auto row = static_cast<int64_t>(value);
        if (row >= static_cast<int64_t>(kNear))
            continue;
        if (previous >= 0) {
            const float* a = means.data() + previous * 3;
            const float* b = means.data() + row * 3;
            step_sum += std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                                  (a[2] - b[2]) * (a[2] - b[2]));
            ++steps;
        }
        previous = row;
    }
    ASSERT_EQ(steps, kNear - 1);
    // Unsorted, consecutive near points lie about 0.66 apart; sorted over a fine grid a few hundredths.
    EXPECT_LT(step_sum / static_cast<double>(steps), 0.1);
}

class MortonReorderCudaTest : public lfs::test::CudaBackendTest {};

TEST_F(MortonReorderCudaTest, PreservesPerRowAttributesAndAdamMoments) {
    const ShValueQuantGuard quant_guard{true};
    constexpr size_t n = 2048;
    auto splat = make_mixed_splat(n, 3);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(splat));
    ASSERT_TRUE(splat.shN_value_quantized());

    splat._densification_info = Tensor::zeros({size_t{2}, n}, Device::GPU);
    {
        auto cpu = splat._densification_info.cpu();
        auto* p = cpu.ptr<float>();
        for (size_t i = 0; i < n; ++i) {
            p[i] = static_cast<float>(i);
            p[n + i] = static_cast<float>(i) * 0.5f;
        }
        splat._densification_info = cpu.gpu();
    }

    AdamConfig cfg;
    cfg.initial_capacity = n;
    AdamOptimizer opt(splat, cfg);
    opt.allocate_gradients(n);

    auto* means_state = opt.get_state_mutable(ParamType::Means);
    ASSERT_NE(means_state, nullptr);
    fill_joint_contiguous(
        *means_state, n, 3,
        [](size_t i, int a) {
            return 0.01f * static_cast<float>(i + 1) * static_cast<float>(a + 1);
        },
        [](size_t i, int a) {
            return 1.0e-4f * static_cast<float>(i + 1) * static_cast<float>(a + 1);
        });

    std::vector<float> m_before;
    std::vector<float> v_before;
    decode_joint_contiguous_host(*means_state, n, 3, m_before, v_before);

    const auto means_before = splat.means().cpu().contiguous();
    const auto sh0_before = splat.sh0().cpu().contiguous();
    const auto scale_before = splat.scaling_raw().cpu().contiguous();
    const auto rot_before = splat.rotation_raw().cpu().contiguous();
    const auto opa_before = splat.opacity_raw().cpu().contiguous();
    const auto shN_before = splat.shN_canonical().cpu().contiguous();
    const auto dens_before = splat._densification_info.cpu().contiguous();

    const auto result = morton::apply_morton_reorder(splat, &opt);
    ASSERT_TRUE(result.applied);
    ASSERT_TRUE(result.permutation.is_valid());
    ASSERT_EQ(result.permutation.numel(), n);

    const auto perm = result.permutation.cpu().contiguous();
    const auto* ip = perm.ptr<std::int64_t>();
    bool moved = false;
    for (size_t i = 0; i < n; ++i) {
        if (ip[i] != static_cast<std::int64_t>(i)) {
            moved = true;
            break;
        }
    }
    EXPECT_TRUE(moved) << "synthetic positions should not already be Morton-sorted";

    auto gather_row = [](const Tensor& src, size_t row, size_t width) {
        std::vector<float> out(width);
        const auto* p = src.ptr<float>();
        std::memcpy(out.data(), p + row * width, width * sizeof(float));
        return out;
    };

    const auto means_after = splat.means().cpu().contiguous();
    const auto sh0_after = splat.sh0().cpu().contiguous();
    const auto scale_after = splat.scaling_raw().cpu().contiguous();
    const auto rot_after = splat.rotation_raw().cpu().contiguous();
    const auto opa_after = splat.opacity_raw().cpu().contiguous();
    const auto dens_after = splat._densification_info.cpu().contiguous();
    const auto shN_after = splat.shN_canonical().cpu().contiguous();

    for (size_t i = 0; i < n; ++i) {
        const auto src = static_cast<size_t>(ip[i]);
        EXPECT_EQ(gather_row(means_after, i, 3), gather_row(means_before, src, 3));
        EXPECT_EQ(gather_row(sh0_after, i, 3), gather_row(sh0_before, src, 3));
        EXPECT_EQ(gather_row(scale_after, i, 3), gather_row(scale_before, src, 3));
        EXPECT_EQ(gather_row(rot_after, i, 4), gather_row(rot_before, src, 4));
        EXPECT_EQ(gather_row(opa_after, i, 1), gather_row(opa_before, src, 1));
        EXPECT_FLOAT_EQ(dens_after.ptr<float>()[i], dens_before.ptr<float>()[src]);
        EXPECT_FLOAT_EQ(dens_after.ptr<float>()[n + i], dens_before.ptr<float>()[n + src]);
        const auto* shN_a = shN_after.ptr<float>() + i * 15 * 3;
        const auto* shN_b = shN_before.ptr<float>() + src * 15 * 3;
        double mse = 0.0;
        for (size_t k = 0; k < 45; ++k) {
            const double e = static_cast<double>(shN_a[k]) - static_cast<double>(shN_b[k]);
            mse += e * e;
        }
        mse /= 45.0;
        EXPECT_LT(mse, 1e-6) << "decoded shN row " << i << " src " << src;
    }

    std::vector<float> m_after;
    std::vector<float> v_after;
    const auto* means_state_after = opt.get_state(ParamType::Means);
    ASSERT_NE(means_state_after, nullptr);
    decode_joint_contiguous_host(*means_state_after, n, 3, m_after, v_after);
    for (size_t i = 0; i < n; ++i) {
        const auto src = static_cast<size_t>(ip[i]);
        for (int a = 0; a < 3; ++a) {
            const size_t di = i * 3 + static_cast<size_t>(a);
            const size_t si = src * 3 + static_cast<size_t>(a);
            const float m_tol = std::max(0.02f, 2.0e-4f * std::abs(m_before[si]));
            const float v_tol = std::max(0.01f, 2.0e-4f * std::abs(v_before[si]));
            EXPECT_NEAR(m_after[di], m_before[si], m_tol) << "m row " << i;
            EXPECT_NEAR(v_after[di], v_before[si], v_tol) << "v row " << i;
        }
    }

    ASSERT_TRUE(splat.shN_value_quantized());
}

// Three bound blocks leave the q16 SH bounds two floats past a float4
// boundary; the Adam bounds the reorder takes after them must stay aligned.
TEST_F(MortonReorderCudaTest, OddBoundBlockCountKeepsAdamMomentsAligned) {
    const ShValueQuantGuard quant_guard{true};
    constexpr size_t n = 3 * joint_adam::kBlockSize - 100;
    auto splat = make_mixed_splat(n, 3);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(splat));

    AdamConfig cfg;
    cfg.initial_capacity = n;
    AdamOptimizer opt(splat, cfg);
    opt.allocate_gradients(n);
    auto* means_state = opt.get_state_mutable(ParamType::Means);
    ASSERT_NE(means_state, nullptr);
    fill_joint_contiguous(
        *means_state, n, 3,
        [](size_t i, int a) { return 0.01f * static_cast<float>(i + 1) * static_cast<float>(a + 1); },
        [](size_t i, int a) { return 1.0e-4f * static_cast<float>(i + 1) * static_cast<float>(a + 1); });
    std::vector<float> m_before;
    std::vector<float> v_before;
    decode_joint_contiguous_host(*means_state, n, 3, m_before, v_before);

    const auto result = morton::apply_morton_reorder(splat, &opt);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_TRUE(result.applied);
    const auto perm = result.permutation.cpu().contiguous();
    const auto* ip = perm.ptr<std::int64_t>();

    std::vector<float> m_after;
    std::vector<float> v_after;
    decode_joint_contiguous_host(*opt.get_state(ParamType::Means), n, 3, m_after, v_after);
    for (size_t i = 0; i < n; ++i) {
        const auto src = static_cast<size_t>(ip[i]);
        for (int a = 0; a < 3; ++a) {
            const size_t di = i * 3 + static_cast<size_t>(a);
            const size_t si = src * 3 + static_cast<size_t>(a);
            EXPECT_NEAR(m_after[di], m_before[si], std::max(0.02f, 2.0e-4f * std::abs(m_before[si]))) << i;
            EXPECT_NEAR(v_after[di], v_before[si], std::max(0.01f, 2.0e-4f * std::abs(v_before[si]))) << i;
        }
    }
}

TEST_F(MortonReorderCudaTest, FrozenRangesSkipLeavesRowsUntouched) {
    const ShValueQuantGuard quant_guard{true};
    constexpr size_t n = 512;
    auto splat = make_mixed_splat(n, 3);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(splat));
    splat.set_frozen_ranges({{.start = 0, .count = 32}});

    const auto means_before = splat.means().cpu().contiguous();
    const auto shN_before = splat.shN_canonical().cpu().contiguous();

    const auto result = morton::apply_morton_reorder(splat, nullptr);
    EXPECT_FALSE(result.applied);
    EXPECT_FALSE(result.permutation.is_valid());
    EXPECT_LT(max_abs_diff(means_before, splat.means()), 1e-12);
    EXPECT_LT(max_abs_diff(shN_before, splat.shN_canonical()), 1e-12);
}

TEST_F(MortonReorderCudaTest, PermuteWritesNPrimsAndLeavesCapacityTailZero) {
    const ShValueQuantGuard quant_guard{true};
    constexpr size_t n = 300;
    constexpr size_t cap = 1024;
    constexpr std::uint8_t kPoison = 0x5A;

    auto splat = make_mixed_splat(n, 3);
    splat.reserve_capacity(cap);
    ASSERT_GE(splat.means().capacity(), cap);
    ASSERT_EQ(static_cast<size_t>(splat.size()), n);

    ASSERT_TRUE(sh_value::apply_shN_value_quant(splat));
    ASSERT_TRUE(splat.shN_value_quantized());
    ASSERT_TRUE(splat.shN_value_bounds().is_valid());

    const auto rest = static_cast<std::uint32_t>(splat.max_sh_coeffs_rest());
    const size_t n_cells = sh_value_quant::sh_value_u16_count(n, rest);
    const size_t cap_cells = sh_value_quant::sh_value_u16_count(cap, rest);
    const size_t n_bound_floats = sh_value_quant::n_bounds_for_prims(n) * 2;
    const size_t cap_bound_floats = sh_value_quant::n_bounds_for_prims(cap) * 2;
    ASSERT_GT(cap_cells, n_cells);
    ASSERT_GT(cap_bound_floats, n_bound_floats);

    ASSERT_EQ(splat.shN().numel(), n_cells);
    ASSERT_GE(storage_capacity_elems(splat.shN()), cap_cells);
    ASSERT_EQ(splat.shN_value_bounds().numel(), n_bound_floats);
    ASSERT_GE(storage_capacity_elems(splat.shN_value_bounds()), cap_bound_floats);

    AdamConfig cfg;
    cfg.initial_capacity = cap;
    AdamOptimizer opt(splat, cfg);

    fill_capacity_tail(splat.shN(), n_cells, kPoison);
    fill_capacity_tail(splat.shN_value_bounds(), n_bound_floats, kPoison);
    const void* const shN_ptr_before = splat.shN().data_ptr();
    const void* const bounds_ptr_before = splat.shN_value_bounds().data_ptr();

    const auto result = morton::apply_morton_reorder(splat, &opt);
    ASSERT_TRUE(result.applied);
    ASSERT_TRUE(result.permutation.is_valid());
    ASSERT_EQ(result.permutation.numel(), n);
    ASSERT_EQ(static_cast<size_t>(splat.size()), n);

    const auto perm = result.permutation.cpu().contiguous();
    const auto* ip = perm.ptr<std::int64_t>();
    std::vector<unsigned char> seen(n, 0);
    for (size_t i = 0; i < n; ++i) {
        const auto src = ip[i];
        ASSERT_GE(src, 0);
        ASSERT_LT(src, static_cast<std::int64_t>(n));
        EXPECT_EQ(seen[static_cast<size_t>(src)], 0) << "perm duplicate src " << src;
        seen[static_cast<size_t>(src)] = 1;
    }

    ASSERT_TRUE(splat.shN_value_quantized());
    ASSERT_EQ(splat.shN().numel(), n_cells);
    ASSERT_GE(storage_capacity_elems(splat.shN()), cap_cells);
    ASSERT_EQ(splat.shN_value_bounds().numel(), n_bound_floats);
    ASSERT_GE(storage_capacity_elems(splat.shN_value_bounds()), cap_bound_floats);

    const auto shN_tail = copy_capacity_tail(splat.shN(), n_cells);
    const auto bounds_tail = copy_capacity_tail(splat.shN_value_bounds(), n_bound_floats);
    ASSERT_FALSE(shN_tail.empty());
    ASSERT_FALSE(bounds_tail.empty());

    const bool shN_same_storage = splat.shN().data_ptr() == shN_ptr_before;
    const bool bounds_same_storage = splat.shN_value_bounds().data_ptr() == bounds_ptr_before;
    // In-place storage may keep the poisoned tail or re-zero it (the q16 commit
    // zero-fills [n, cap)); replaced storage must come back zeroed. Anything else
    // is a stray write past n.
    const auto tail_ok = [&](const std::vector<std::uint8_t>& tail, const bool same_storage) {
        return bytes_all_equal(tail, 0) || (same_storage && bytes_all_equal(tail, kPoison));
    };
    EXPECT_TRUE(tail_ok(shN_tail, shN_same_storage)) << "shN capacity tail [n, cap) holds stray data";
    EXPECT_TRUE(tail_ok(bounds_tail, bounds_same_storage)) << "shN bounds capacity tail holds stray data";

    std::vector<std::uint16_t> codes(splat.shN().numel());
    ASSERT_EQ(cudaMemcpy(codes.data(), splat.shN().data_ptr(),
                         codes.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    const size_t n_cells_per = static_cast<size_t>(sh_value_quant::n_value_cells_per_prim(rest));
    const size_t padded_n = ((n + 31u) / 32u) * 32u;
    for (size_t p = n; p < padded_n; ++p) {
        for (size_t c = 0; c < n_cells_per; ++c) {
            EXPECT_EQ(codes[sh_at_u16(p, c, n_cells_per)], 0)
                << "dest padded lane prim=" << p << " cell=" << c
                << " should stay zero when only n_prims rows are written";
        }
    }
}

class MortonReorderTrainingTest : public lfs::test::CudaBackendTest {};

TEST_F(MortonReorderTrainingTest, TrainingLossStaysContinuousAndCountMatches) {
    const auto data_path = std::filesystem::path(TEST_DATA_DIR) / "bicycle";
    if (!std::filesystem::exists(data_path / "sparse" / "0" / "cameras.bin")) {
        GTEST_SKIP() << "bicycle dataset not available";
    }

    auto run = [&](const size_t interval)
        -> std::tuple<std::vector<float>, std::vector<std::size_t>, std::size_t> {
        lfs::core::param::TrainingParameters params;
        params.dataset.data_path = data_path;
        params.dataset.images = "images_4";
        params.dataset.output_path = std::filesystem::temp_directory_path() /
                                     ("lfs_morton_reorder_" + std::to_string(interval));
        std::error_code ec;
        std::filesystem::create_directories(params.dataset.output_path, ec);
        params.optimization.iterations = 8;
        params.optimization.strategy = "mcmc";
        params.optimization.sh_degree = 1;
        params.optimization.headless = true;
        params.optimization.max_cap = 100000;
        params.optimization.refine_every = 100;
        params.optimization.start_refine = 0;
        params.optimization.stop_refine = 8;
        params.optimization.morton_reorder_interval = interval;
        params.optimization.save_steps = {};
        params.optimization.eval_steps = {};

        std::vector<float> losses;
        std::vector<std::size_t> counts;
        auto& boundary = ControlBoundary::instance();
        const auto handle = boundary.register_callback(
            ControlHook::PostStep, [&](const HookContext& ctx) {
                losses.push_back(ctx.loss);
                counts.push_back(ctx.num_gaussians);
            });

        Scene scene;
        const auto loaded = loadTrainingDataIntoScene(params, scene);
        if (!loaded) {
            ADD_FAILURE() << loaded.error();
            boundary.unregister_callback(ControlHook::PostStep, handle);
            return {std::vector<float>{}, std::vector<std::size_t>{}, std::size_t{0}};
        }
        const auto inited = initializeTrainingModel(params, scene);
        if (!inited) {
            ADD_FAILURE() << inited.error();
            boundary.unregister_callback(ControlHook::PostStep, handle);
            return {std::vector<float>{}, std::vector<std::size_t>{}, std::size_t{0}};
        }
        Trainer trainer(scene);
        const auto init = trainer.initialize(params);
        if (!init) {
            ADD_FAILURE() << init.error();
            boundary.unregister_callback(ControlHook::PostStep, handle);
            return {std::vector<float>{}, std::vector<std::size_t>{}, std::size_t{0}};
        }
        const auto trained = trainer.train();
        if (!trained) {
            ADD_FAILURE() << lfs::format_for_developer(trained.error());
            trainer.shutdown();
            boundary.unregister_callback(ControlHook::PostStep, handle);
            return {std::vector<float>{}, std::vector<std::size_t>{}, std::size_t{0}};
        }
        const std::size_t n_end = trainer.get_strategy().get_model().size();
        trainer.shutdown();
        boundary.unregister_callback(ControlHook::PostStep, handle);
        return std::tuple{losses, counts, n_end};
    };

    const auto [off_losses, off_counts, off_n] = run(0);
    const auto [on_losses, on_counts, on_n] = run(4);

    ASSERT_FALSE(off_losses.empty());
    ASSERT_EQ(off_n, on_n);
    ASSERT_EQ(off_counts.size(), on_counts.size());
    for (size_t i = 0; i < off_counts.size(); ++i) {
        EXPECT_EQ(off_counts[i], on_counts[i]) << "iter slot " << i;
    }

    ASSERT_GE(on_losses.size(), 4u);
    const size_t reorder_slot = 3; // 1-based iter 4, 0-based if every PostStep fired
    ASSERT_GT(on_losses.size(), reorder_slot);

    std::vector<float> deltas;
    for (size_t i = 1; i < on_losses.size(); ++i) {
        deltas.push_back(std::abs(on_losses[i] - on_losses[i - 1]));
    }
    std::vector<float> sorted = deltas;
    std::sort(sorted.begin(), sorted.end());
    const float median = sorted[sorted.size() / 2];
    const float cap = std::max(median * 25.0f, 0.5f);
    for (size_t i = 0; i < deltas.size(); ++i) {
        EXPECT_LT(deltas[i], cap)
            << "loss spike at step " << (i + 1) << " delta=" << deltas[i]
            << " median=" << median;
    }

    const float reorder_loss = on_losses[reorder_slot];
    const float prev_loss = on_losses[reorder_slot - 1];
    EXPECT_TRUE(std::isfinite(reorder_loss))
        << "loss at reorder step is not finite: " << reorder_loss;
    EXPECT_TRUE(std::isfinite(prev_loss))
        << "loss before reorder step is not finite: " << prev_loss;
    EXPECT_LT(std::abs(reorder_loss - prev_loss), cap)
        << "loss spike at reorder step slot=" << reorder_slot
        << " prev=" << prev_loss << " at=" << reorder_loss
        << " median_delta=" << median;
    if (reorder_slot + 1 < on_losses.size()) {
        const float next_loss = on_losses[reorder_slot + 1];
        EXPECT_TRUE(std::isfinite(next_loss))
            << "loss after reorder step is not finite: " << next_loss;
        EXPECT_LT(std::abs(next_loss - reorder_loss), cap)
            << "loss spike after reorder step slot=" << reorder_slot
            << " at=" << reorder_loss << " next=" << next_loss
            << " median_delta=" << median;
        const float lo = std::min(prev_loss, next_loss);
        const float hi = std::max(prev_loss, next_loss);
        const float span = std::max(hi - lo, 1e-4f);
        EXPECT_GE(reorder_loss, lo - span)
            << "reorder loss left the neighbor range: prev=" << prev_loss
            << " at=" << reorder_loss << " next=" << next_loss;
        EXPECT_LE(reorder_loss, hi + span)
            << "reorder loss left the neighbor range: prev=" << prev_loss
            << " at=" << reorder_loss << " next=" << next_loss;
    }

    const size_t cmp = std::min(off_losses.size(), on_losses.size());
    for (size_t i = 0; i < cmp; ++i) {
        const float denom = std::max(std::abs(off_losses[i]), 1e-4f);
        EXPECT_LT(std::abs(on_losses[i] - off_losses[i]) / denom, 0.25f)
            << "loss diverged at sample " << i << " off=" << off_losses[i]
            << " on=" << on_losses[i];
    }
}

// The exportable allocator hands out views at fixed region offsets per parameter
// name (the GUI renders straight from that block). A permute that gathers into a
// freshly "allocated" tensor of the same name therefore gathers a buffer into
// itself; rows must still come out exactly permuted.
TEST_F(MortonReorderCudaTest, ExportableAliasingAllocatorPermutesRowsExactly) {
    constexpr size_t n = 4096;
    constexpr int sh_degree = 1;
    auto storage_result = SplatExportableStorage::create(n, sh_degree, 0, n * 2);
    ASSERT_TRUE(storage_result.has_value()) << storage_result.error();
    auto storage = std::move(*storage_result);

    auto splat = make_mixed_splat(n, sh_degree);
    const auto means_before = splat.means().cpu().contiguous();
    const auto sh0_before = splat.sh0().cpu().contiguous();
    const auto scale_before = splat.scaling_raw().cpu().contiguous();
    const auto rot_before = splat.rotation_raw().cpu().contiguous();
    const auto opa_before = splat.opacity_raw().cpu().contiguous();
    const auto shN_before = splat.shN_canonical().cpu().contiguous();

    {
        auto ok = storage.rebindSplatData(splat, storage.make_allocator());
        ASSERT_TRUE(ok.has_value()) << ok.error();
    }
    splat.set_tensor_allocator(storage.make_allocator());
    ASSERT_TRUE(splat.means().has_exportable_provenance());

    const auto result = morton::apply_morton_reorder(splat, nullptr);
    ASSERT_TRUE(result.applied);
    ASSERT_EQ(result.permutation.numel(), n);
    const auto perm = result.permutation.cpu().contiguous();
    const auto* ip = perm.ptr<std::int64_t>();

    // Rows must still live in the exportable block after the reorder.
    EXPECT_TRUE(splat.means().has_exportable_provenance());
    EXPECT_TRUE(splat.opacity_raw().has_exportable_provenance());

    const auto check_rows = [&](const Tensor& before, const Tensor& after_gpu,
                                const size_t row_floats, const char* what) {
        const auto after = after_gpu.cpu().contiguous();
        const auto* b = before.ptr<float>();
        const auto* a = after.ptr<float>();
        size_t mismatches = 0;
        for (size_t i = 0; i < n; ++i) {
            const auto src = static_cast<size_t>(ip[i]);
            for (size_t k = 0; k < row_floats; ++k) {
                if (a[i * row_floats + k] != b[src * row_floats + k]) {
                    ++mismatches;
                    break;
                }
            }
        }
        EXPECT_EQ(mismatches, 0u) << what << ": " << mismatches << " of " << n
                                  << " rows differ from the permuted source";
    };
    check_rows(means_before, splat.means(), 3, "means");
    check_rows(sh0_before, splat.sh0(), 3, "sh0");
    check_rows(scale_before, splat.scaling_raw(), 3, "scaling");
    check_rows(rot_before, splat.rotation_raw(), 4, "rotation");
    check_rows(opa_before, splat.opacity_raw(), 1, "opacity");
    check_rows(shN_before, splat.shN_canonical(), 3 * 3, "shN");
}

void permute_shN_old_fp32_roundtrip(
    SplatData& splat, const Tensor& perm, cudaStream_t stream) {
    LiveModelMutationGuard guard("permute_shN_old_fp32_roundtrip");
    const bool expanded = sh_value::ensure_shN_fp32_for_mutation(splat);
    auto& live = splat.shN();
    const auto rest = static_cast<std::uint32_t>(splat.max_sh_coeffs_rest());
    const std::size_t n = static_cast<std::size_t>(splat.size());
    ASSERT_TRUE(live.is_valid());
    ASSERT_EQ(live.dtype(), DataType::Float32);
    const std::size_t logical = sh_swizzled_float_count(n, rest);
    Tensor scratch = Tensor::zeros_direct(
        TensorShape({logical}), logical, Device::GPU, DataType::Float32);
    scratch.set_stream(stream);
    if (live.stream() != stream) {
        live.set_stream(stream);
    }
    shN_swizzled_gather_self_i64(
        live.ptr<float>(),
        scratch.ptr<float>(),
        perm.ptr<std::int64_t>(),
        n,
        0,
        rest,
        stream);
    if (live.numel() == logical) {
        live.copy_from(scratch);
    } else {
        live.slice(0, 0, logical).copy_from(scratch);
    }
    if (expanded) {
        ASSERT_TRUE(sh_value::commit_shN_after_mutation(splat));
    }
}

TEST_F(MortonReorderCudaTest, Q16ChunkedPermuteMatchesOldRoundtripBitIdentical) {
    const ShValueQuantGuard quant_guard{true};
    constexpr size_t n = 70000; // not a multiple of 256 or 32
    auto splat = make_mixed_splat(n, 3);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(splat));
    ASSERT_TRUE(splat.shN_value_quantized());

    Tensor snapshot_fp32;
    {
        LiveModelMutationGuard guard("q16_permute_snapshot");
        ASSERT_TRUE(sh_value::ensure_shN_fp32_for_mutation(splat));
        snapshot_fp32 = splat.shN().clone();
        ASSERT_TRUE(sh_value::commit_shN_after_mutation(splat));
    }
    ASSERT_TRUE(splat.shN_value_quantized());

    std::vector<int> perm_host(n);
    std::iota(perm_host.begin(), perm_host.end(), 0);
    std::mt19937 rng(20260830);
    std::shuffle(perm_host.begin(), perm_host.end(), rng);
    auto perm = Tensor::from_vector(perm_host, TensorShape({n}), Device::GPU)
                    .to(DataType::Int64);

    auto splat_new = splat.clone();
    auto splat_old = splat.clone();
    ASSERT_TRUE(splat_new.shN_value_quantized());
    ASSERT_TRUE(splat_old.shN_value_quantized());

    const cudaStream_t stream = getCurrentCUDAStream();
    morton::permute_shN(splat_new, perm, lfs::core::TensorExecutionTarget::current());
    permute_shN_old_fp32_roundtrip(splat_old, perm, stream);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    ASSERT_EQ(splat_new.shN().numel(), splat_old.shN().numel());
    std::vector<std::uint16_t> codes_new(splat_new.shN().numel());
    std::vector<std::uint16_t> codes_old(splat_old.shN().numel());
    ASSERT_EQ(cudaMemcpy(codes_new.data(), splat_new.shN().data_ptr(),
                         codes_new.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(codes_old.data(), splat_old.shN().data_ptr(),
                         codes_old.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(codes_new, codes_old) << "chunked q16 permute must match old expand/gather/encode u16 cells";

    ASSERT_TRUE(splat_new.shN_value_bounds().is_valid());
    ASSERT_TRUE(splat_old.shN_value_bounds().is_valid());
    ASSERT_EQ(splat_new.shN_value_bounds().numel(), splat_old.shN_value_bounds().numel());
    const auto bounds_new = splat_new.shN_value_bounds().cpu().contiguous();
    const auto bounds_old = splat_old.shN_value_bounds().cpu().contiguous();
    const auto* bn = bounds_new.ptr<float>();
    const auto* bo = bounds_old.ptr<float>();
    for (size_t i = 0; i < bounds_new.numel(); ++i) {
        EXPECT_EQ(bn[i], bo[i]) << "dest bounds mismatch at " << i;
    }

    Tensor decoded_new;
    {
        LiveModelMutationGuard guard("decode_new");
        auto splat_decode = splat_new.clone();
        ASSERT_TRUE(sh_value::ensure_shN_fp32_for_mutation(splat_decode));
        decoded_new = splat_decode.shN().clone();
        ASSERT_TRUE(sh_value::commit_shN_after_mutation(splat_decode));
    }
    Tensor decoded_old;
    {
        LiveModelMutationGuard guard("decode_old");
        auto splat_decode = splat_old.clone();
        ASSERT_TRUE(sh_value::ensure_shN_fp32_for_mutation(splat_decode));
        decoded_old = splat_decode.shN().clone();
        ASSERT_TRUE(sh_value::commit_shN_after_mutation(splat_decode));
    }

    auto dn = decoded_new.cpu().contiguous();
    auto d_old = decoded_old.cpu().contiguous();
    ASSERT_EQ(dn.numel(), d_old.numel());
    const auto* pdn = dn.ptr<float>();
    const auto* pdo = d_old.ptr<float>();
    for (size_t i = 0; i < dn.numel(); ++i) {
        ASSERT_EQ(pdn[i], pdo[i]) << "decoded mismatch at " << i;
    }

    (void)snapshot_fp32;
}

namespace {
    [[nodiscard]] std::vector<std::uint8_t> device_bytes(const Tensor& t) {
        std::vector<std::uint8_t> out(t.bytes());
        EXPECT_EQ(cudaMemcpy(out.data(), t.data_ptr(), out.size(), cudaMemcpyDeviceToHost), cudaSuccess);
        return out;
    }

    void fill_random_bytes(Tensor& t, std::mt19937& rng) {
        std::vector<std::uint8_t> host(t.bytes());
        std::uniform_int_distribution<int> byte(0, 255);
        for (auto& b : host)
            b = static_cast<std::uint8_t>(byte(rng));
        ASSERT_EQ(cudaMemcpy(t.data_ptr(), host.data(), host.size(), cudaMemcpyHostToDevice), cudaSuccess);
    }

    void fill_joint_bounds(Tensor& bounds, std::mt19937& rng) {
        std::vector<float> host(bounds.numel());
        std::uniform_real_distribution<float> unit(0.0f, 1.0f);
        for (size_t i = 0; i + 3 < host.size(); i += 4) {
            host[i + 0] = -unit(rng);
            host[i + 1] = unit(rng);
            host[i + 2] = 0.0f;
            host[i + 3] = unit(rng);
        }
        ASSERT_EQ(cudaMemcpy(bounds.data_ptr(), host.data(), host.size() * sizeof(float),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
    }

    struct HeldArenaFrame {
        RasterizerMemoryArena& arena;
        cudaStream_t stream;
        uint64_t frame;
        HeldArenaFrame(RasterizerMemoryArena& a, cudaStream_t s)
            : arena(a),
              stream(s),
              frame(a.begin_frame(s)) {}
        ~HeldArenaFrame() { arena.end_frame(frame, stream); }
    };
} // namespace

// The SH destinations borrow the idle rasterizer arena. Fails if the borrowed
// buffer is copied back from the wrong place, before the gather finished, or
// not at all: the arena path must match the allocation fallback byte for byte.
TEST_F(MortonReorderCudaTest, ArenaScratchMatchesAllocationFallbackBytewise) {
    const ShValueQuantGuard quant_guard{true};
    constexpr size_t n = 70000;
    const cudaStream_t stream = getCurrentCUDAStream();
    auto& arena = GlobalArenaManager::instance().get_arena();

    auto base = make_mixed_splat(n, 3);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(base));
    auto arena_splat = base.clone();
    auto fallback_splat = base.clone();

    AdamConfig cfg;
    cfg.initial_capacity = n;
    AdamOptimizer arena_opt(arena_splat, cfg);
    AdamOptimizer fallback_opt(fallback_splat, cfg);
    arena_opt.allocate_gradients(n);
    fallback_opt.allocate_gradients(n);
    for (const auto type : AdamOptimizer::all_param_types()) {
        auto* a = arena_opt.get_state_mutable(type);
        auto* f = fallback_opt.get_state_mutable(type);
        if (a == nullptr || !a->is_joint() || !a->exp_avg.is_valid())
            continue;
        ASSERT_NE(f, nullptr);
        std::mt19937 rng_a(1000 + static_cast<unsigned>(type));
        std::mt19937 rng_f(1000 + static_cast<unsigned>(type));
        fill_random_bytes(a->exp_avg, rng_a);
        fill_random_bytes(f->exp_avg, rng_f);
        fill_joint_bounds(a->joint_bounds, rng_a);
        fill_joint_bounds(f->joint_bounds, rng_f);
    }
    const auto* shN_state = arena_opt.get_state(ParamType::ShN);
    ASSERT_NE(shN_state, nullptr);
    ASSERT_TRUE(shN_state->is_joint());

    const size_t scratch_bytes = std::max(arena_splat.shN().bytes(), shN_state->exp_avg.bytes());
    const size_t grown_bytes = scratch_bytes + (8u << 20);
    {
        const auto frame = arena.begin_frame(stream);
        ASSERT_NE(arena.get_allocator(frame, "test.morton_grow")(grown_bytes), nullptr);
        arena.end_frame(frame, stream);
    }
    ASSERT_GE(arena.get_memory_info().arena_capacity, grown_bytes);

    const auto shN_moments_before = device_bytes(shN_state->exp_avg);
    const auto arena_result = morton::apply_morton_reorder(arena_splat, &arena_opt, lfs::core::TensorExecutionTarget::current());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_NE(device_bytes(arena_opt.get_state(ParamType::ShN)->exp_avg), shN_moments_before)
        << "SH Adam moments were not permuted";
    ASSERT_TRUE(arena_result.applied);
    const auto arena_info = arena.get_memory_info();
    EXPECT_GT(arena_info.current_usage, 0u);
    EXPECT_LT(arena_info.current_usage, grown_bytes) << "reorder did not borrow the arena";

    const auto held = arena.begin_frame(stream);
    const auto fallback_result = morton::apply_morton_reorder(fallback_splat, &fallback_opt, lfs::core::TensorExecutionTarget::current());
    arena.end_frame(held, stream);
    ASSERT_TRUE(fallback_result.applied);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_EQ(device_bytes(arena_result.permutation), device_bytes(fallback_result.permutation));
    EXPECT_EQ(device_bytes(arena_splat.shN()), device_bytes(fallback_splat.shN()));
    EXPECT_EQ(device_bytes(arena_splat.shN_value_bounds()), device_bytes(fallback_splat.shN_value_bounds()));
    EXPECT_EQ(device_bytes(arena_splat.means()), device_bytes(fallback_splat.means()));
    EXPECT_EQ(device_bytes(arena_splat.rotation_raw()), device_bytes(fallback_splat.rotation_raw()));
    for (const auto type : AdamOptimizer::all_param_types()) {
        const auto* a = arena_opt.get_state(type);
        const auto* f = fallback_opt.get_state(type);
        if (a == nullptr || !a->is_joint() || !a->exp_avg.is_valid())
            continue;
        EXPECT_EQ(device_bytes(a->exp_avg), device_bytes(f->exp_avg)) << static_cast<int>(type);
        EXPECT_EQ(device_bytes(a->joint_bounds), device_bytes(f->joint_bounds)) << static_cast<int>(type);
    }
}

// The reorder only improves locality: with too little free VRAM for its
// copies it must leave the model untouched instead of failing halfway.
TEST_F(MortonReorderCudaTest, SkipsInsteadOfRunningOutOfVram) {
    constexpr size_t n = 70000;
    const cudaStream_t stream = getCurrentCUDAStream();
    auto splat = make_mixed_splat(n, 3);
    AdamConfig cfg;
    cfg.initial_capacity = n;
    AdamOptimizer opt(splat, cfg);
    ASSERT_TRUE(morton::apply_morton_reorder(splat, &opt, TensorExecutionTarget::current()).applied);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto means = device_bytes(splat.means());
    const auto shN = device_bytes(splat.shN());

    auto& arena = GlobalArenaManager::instance().get_arena();
    auto& pressure = MemoryPressureCoordinator::instance();
    morton::ReorderResult skipped;
    {
        const HeldArenaFrame held(arena, stream);
        // No room for the 13 MiB SH copy.
        pressure.set_allocation_probe(
            [](const MemoryDomain domain, const size_t bytes) {
                return domain == MemoryDomain::CudaDevice && bytes >= (size_t{8} << 20);
            });
        EXPECT_NO_THROW(skipped = morton::apply_morton_reorder(splat, &opt, TensorExecutionTarget::current()));
        pressure.set_allocation_probe(nullptr);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }
    EXPECT_FALSE(skipped.applied);
    EXPECT_FALSE(skipped.permutation.is_valid());
    EXPECT_EQ(device_bytes(splat.means()), means);
    EXPECT_EQ(device_bytes(splat.shN()), shN);

    EXPECT_TRUE(morton::apply_morton_reorder(splat, &opt, TensorExecutionTarget::current()).applied);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

// Running out of VRAM at any allocation of a reorder must leave the model as it
// was or finish the reorder, never move only some of its rows.
TEST_F(MortonReorderCudaTest, RunningOutOfVramNeverLeavesAPartialReorder) {
    constexpr size_t n = 70000;
    const cudaStream_t stream = getCurrentCUDAStream();
    AdamConfig cfg;
    cfg.initial_capacity = n;
    auto reference = make_mixed_splat(n, 3);
    AdamOptimizer reference_opt(reference, cfg);
    ASSERT_TRUE(morton::apply_morton_reorder(reference, &reference_opt, TensorExecutionTarget::current()).applied);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    auto& arena = GlobalArenaManager::instance().get_arena();
    auto& pressure = MemoryPressureCoordinator::instance();
    bool completed = false;
    for (int allowed = 0; !completed && allowed < 64; ++allowed) {
        SCOPED_TRACE(::testing::Message() << "allocations allowed: " << allowed);
        auto splat = make_mixed_splat(n, 3);
        AdamOptimizer opt(splat, cfg);
        const auto means = device_bytes(splat.means());
        const auto rotation = device_bytes(splat.rotation_raw());
        const auto shN = device_bytes(splat.shN());
        int calls = 0;
        morton::ReorderResult result;
        {
            // Without the arena every copy needs VRAM of its own.
            const HeldArenaFrame held(arena, stream);
            pressure.set_allocation_probe([&](const MemoryDomain domain, size_t) {
                return domain == MemoryDomain::CudaDevice && ++calls > allowed;
            });
            EXPECT_NO_THROW(result = morton::apply_morton_reorder(splat, &opt, TensorExecutionTarget::current()));
            pressure.set_allocation_probe(nullptr);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        if (!result.applied) {
            EXPECT_EQ(device_bytes(splat.means()), means);
            EXPECT_EQ(device_bytes(splat.rotation_raw()), rotation);
            EXPECT_EQ(device_bytes(splat.shN()), shN);
            continue;
        }
        completed = true;
        EXPECT_EQ(device_bytes(splat.means()), device_bytes(reference.means()));
        EXPECT_EQ(device_bytes(splat.rotation_raw()), device_bytes(reference.rotation_raw()));
        EXPECT_EQ(device_bytes(splat.shN()), device_bytes(reference.shN()));
    }
    EXPECT_TRUE(completed);
}

// Fails if a cell or slot group lands at the wrong offset, a group is skipped
// or overlaps, padding lanes differ, or the bounds pass differs from the
// one-shot kernels.
TEST_F(MortonReorderCudaTest, GroupedShPermutationMatchesOneShotBytewise) {
    const ShValueQuantGuard quant_guard{true};
    constexpr size_t n = 70000;
    constexpr std::uint32_t rest = 15;
    const cudaStream_t stream = getCurrentCUDAStream();
    auto splat = make_mixed_splat(n, 3);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(splat));

    std::vector<int> perm_host(n);
    std::iota(perm_host.begin(), perm_host.end(), 0);
    std::mt19937 rng(20260926);
    std::shuffle(perm_host.begin(), perm_host.end(), rng);
    const auto perm = Tensor::from_vector(perm_host, TensorShape({n}), Device::CUDA).to(DataType::Int64);
    const auto* perm_ptr = perm.ptr<std::int64_t>();

    const size_t code_count = sh_value_quant::sh_value_u16_count(n, rest);
    const size_t bound_floats = sh_value_quant::n_bounds_for_prims(n) * 2;
    const auto* src_codes = reinterpret_cast<const std::uint16_t*>(splat.shN().data_ptr());
    const auto* src_bounds = splat.shN_value_bounds().ptr<float>();

    auto one_codes = Tensor::zeros({code_count}, Device::CUDA, DataType::Float16);
    auto one_bounds = Tensor::zeros({bound_floats}, Device::CUDA);
    sh_value_quant::encode_shN_u16_gathered(
        src_codes, src_bounds, perm_ptr, reinterpret_cast<std::uint16_t*>(one_codes.data_ptr()),
        one_bounds.ptr<float>(), n, n, rest, stream);

    auto grouped_codes = Tensor::zeros({code_count}, Device::CUDA, DataType::Float16);
    auto grouped_bounds = Tensor::zeros({bound_floats}, Device::CUDA);
    sh_value_quant::gathered_shN_u16_block_bounds(
        src_codes, src_bounds, perm_ptr, grouped_bounds.ptr<float>(), n, n, rest, stream);
    constexpr std::uint32_t cells = rest * 3;
    constexpr std::uint32_t cells_per_group = 7;
    constexpr size_t R = kShReorderSize;
    const size_t tiles = sh_swizzled_padded_n(n) / R;
    auto group = Tensor::empty({tiles * R * cells_per_group}, Device::CUDA, DataType::Float16);
    auto* group_ptr = reinterpret_cast<std::uint16_t*>(group.data_ptr());
    auto* grouped_ptr = reinterpret_cast<std::uint16_t*>(grouped_codes.data_ptr());
    for (std::uint32_t first = 0; first < cells; first += cells_per_group) {
        const std::uint32_t last = std::min(first + cells_per_group, cells);
        const size_t width = (last - first) * R * sizeof(std::uint16_t);
        ASSERT_EQ(cudaMemsetAsync(group_ptr, 0, width * tiles, stream), cudaSuccess);
        sh_value_quant::encode_shN_u16_gathered_cells(
            src_codes, src_bounds, perm_ptr, grouped_bounds.ptr<float>(), group_ptr, n, n, rest, first, last,
            stream);
        ASSERT_EQ(cudaMemcpy2DAsync(grouped_ptr + first * R, cells * R * sizeof(std::uint16_t), group_ptr, width,
                                    width, tiles, cudaMemcpyDeviceToDevice, stream),
                  cudaSuccess);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(device_bytes(grouped_codes), device_bytes(one_codes));
    EXPECT_EQ(device_bytes(grouped_bounds), device_bytes(one_bounds));

    AdamConfig cfg;
    cfg.initial_capacity = n;
    AdamOptimizer opt(splat, cfg);
    opt.allocate_gradients(n);
    auto* state = opt.get_state_mutable(ParamType::ShN);
    ASSERT_NE(state, nullptr);
    ASSERT_TRUE(state->is_joint());
    std::mt19937 rng_m(77);
    fill_random_bytes(state->exp_avg, rng_m);
    fill_joint_bounds(state->joint_bounds, rng_m);
    const int slots = static_cast<int>(sh_float4_slots_for_rest(rest));
    const size_t moment_bounds = joint_adam::n_bounds_for_prims(n) * 4;

    auto one_packed = Tensor::zeros({state->exp_avg.bytes()}, Device::CUDA, DataType::UInt8);
    auto one_moment_bounds = Tensor::zeros({moment_bounds}, Device::CUDA);
    kernels::launch_joint_permute_shN(
        state->exp_avg.ptr<std::uint8_t>(), state->joint_bounds.ptr<float>(), one_packed.ptr<std::uint8_t>(),
        one_moment_bounds.ptr<float>(), perm_ptr, static_cast<int>(n), slots, state->joint_bits, stream);

    auto grouped_packed = state->exp_avg.clone();
    auto grouped_moment_bounds = Tensor::zeros({moment_bounds}, Device::CUDA);
    const size_t slot_bytes = tiles * R * 4 * static_cast<size_t>(joint_adam::bytes_per_cell(state->joint_bits));
    auto slot_scratch = Tensor::empty({slot_bytes * 3}, Device::CUDA, DataType::UInt8);
    kernels::launch_joint_permute_shN_grouped(
        grouped_packed.ptr<std::uint8_t>(), state->joint_bounds.ptr<float>(), grouped_moment_bounds.ptr<float>(),
        perm_ptr, static_cast<int>(n), slots, state->joint_bits, slot_scratch.ptr<std::uint8_t>(),
        slot_scratch.bytes(), stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(device_bytes(grouped_packed), device_bytes(one_packed));
    EXPECT_EQ(device_bytes(grouped_moment_bounds), device_bytes(one_moment_bounds));
}

TEST_F(MortonReorderCudaTest, GroupedArenaBorrowAvoidsFullShPrivateAllocation) {
    const ShValueQuantGuard quant_guard{true};
    constexpr size_t n = 200000;
    const cudaStream_t stream = getCurrentCUDAStream();
    auto& arena = GlobalArenaManager::instance().get_arena();

    auto reference = make_mixed_splat(n, 3);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(reference));
    auto splat = reference.clone();

    AdamConfig cfg;
    cfg.initial_capacity = n;
    AdamOptimizer reference_opt(reference, cfg);
    AdamOptimizer opt(splat, cfg);
    reference_opt.allocate_gradients(n);
    opt.allocate_gradients(n);
    for (const auto type : AdamOptimizer::all_param_types()) {
        auto* r = reference_opt.get_state_mutable(type);
        auto* s = opt.get_state_mutable(type);
        if (r == nullptr || !r->is_joint() || !r->exp_avg.is_valid())
            continue;
        // Mirror fused FastGS where gradients stay unallocated while joint moments are live.
        r->grad = {};
        s->grad = {};
        std::mt19937 rng_r(3000 + static_cast<unsigned>(type));
        std::mt19937 rng_s(3000 + static_cast<unsigned>(type));
        fill_random_bytes(r->exp_avg, rng_r);
        fill_random_bytes(s->exp_avg, rng_s);
        fill_joint_bounds(r->joint_bounds, rng_r);
        fill_joint_bounds(s->joint_bounds, rng_s);
    }

    const auto* shN_state = opt.get_state(ParamType::ShN);
    ASSERT_NE(shN_state, nullptr);
    ASSERT_TRUE(shN_state->is_joint());
    const size_t full_sh_bytes =
        std::max(splat.shN().bytes(), shN_state->exp_avg.bytes());
    ASSERT_GT(full_sh_bytes, size_t{16} << 20);

    // Hold the arena so Morton falls back to a private allocation; reject any
    // private allocation approaching the full SH size so only the grouped-SH
    // scratch path can succeed.
    auto& pressure = MemoryPressureCoordinator::instance();
    const auto reference_result = morton::apply_morton_reorder(reference, &reference_opt, TensorExecutionTarget::current());
    ASSERT_TRUE(reference_result.applied);

    morton::ReorderResult grouped_result;
    {
        const HeldArenaFrame held(arena, stream);
        pressure.set_allocation_probe(
            [limit = full_sh_bytes / 2](const MemoryDomain domain, const size_t bytes) {
                return domain == MemoryDomain::CudaDevice && bytes >= limit;
            });
        EXPECT_NO_THROW(grouped_result = morton::apply_morton_reorder(splat, &opt, TensorExecutionTarget::current()));
        pressure.set_allocation_probe(nullptr);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_TRUE(grouped_result.applied);
    EXPECT_EQ(device_bytes(grouped_result.permutation), device_bytes(reference_result.permutation));
    EXPECT_EQ(device_bytes(splat.shN()), device_bytes(reference.shN()));
    EXPECT_EQ(device_bytes(splat.shN_value_bounds()), device_bytes(reference.shN_value_bounds()));
    EXPECT_EQ(device_bytes(opt.get_state(ParamType::ShN)->exp_avg),
              device_bytes(reference_opt.get_state(ParamType::ShN)->exp_avg));
    EXPECT_EQ(device_bytes(opt.get_state(ParamType::ShN)->joint_bounds),
              device_bytes(reference_opt.get_state(ParamType::ShN)->joint_bounds));
}

TEST(MortonReorderTest, PermutesLinearOpacityInLockstepWithLogits) {
    if (!lfs::core::gpu_backend_available(lfs::core::default_gpu_backend()))
        GTEST_SKIP() << "GPU tensor backend unavailable";

    constexpr size_t n = 64;
    auto splat = make_mixed_splat(n, 0);
    std::vector<float> orig_linear(n);
    for (size_t i = 0; i < n; ++i) {
        orig_linear[i] = (i == 0) ? 0.0f : (i == n - 1 ? 1.5625f : 0.02f * static_cast<float>(i));
    }
    splat.set_opacity_linear(Tensor::from_vector(orig_linear, {n, size_t{1}}, Device::GPU));
    ASSERT_TRUE(splat.has_linear_opacity());

    const auto orig_logits_cpu = std::as_const(splat).opacity_raw().cpu().contiguous();
    const float* orig_logits = orig_logits_cpu.ptr<float>();

    const auto result = morton::apply_morton_reorder(splat, nullptr);
    ASSERT_TRUE(result.applied);
    ASSERT_TRUE(splat.has_linear_opacity());

    const auto perm_cpu = result.permutation.to(DataType::Int32).cpu().contiguous();
    const int32_t* perm = perm_cpu.ptr<int32_t>();
    bool non_identity = false;
    for (size_t i = 0; i < n; ++i) {
        if (perm[i] != static_cast<int32_t>(i))
            non_identity = true;
    }
    ASSERT_TRUE(non_identity);

    const auto after_logits_cpu = std::as_const(splat).opacity_raw().cpu().contiguous();
    const auto after_linear_cpu = splat.opacity_linear_raw().cpu().contiguous();
    const float* after_logits = after_logits_cpu.ptr<float>();
    const float* after_linear = after_linear_cpu.ptr<float>();
    for (size_t i = 0; i < n; ++i) {
        const auto src = static_cast<size_t>(perm[i]);
        EXPECT_FLOAT_EQ(after_logits[i], orig_logits[src]) << "row=" << i;
        EXPECT_FLOAT_EQ(after_linear[i], orig_linear[src]) << "row=" << i;
    }

    // Mutating opacity_raw() after reorder still invalidates preserved linear opacity.
    splat.opacity_raw().fill_(0.0f);
    EXPECT_FALSE(splat.has_linear_opacity());
}
