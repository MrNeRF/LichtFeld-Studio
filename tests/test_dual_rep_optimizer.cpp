/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "checkpoint_fixture.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/parameters.hpp"
#include "core/sh_value_quant.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "core/tensor_cuda_interop.hpp"
#include "core/tensor_upload.hpp"
#include "cuda_backend_test.hpp"
#include "lfs/training/joint_adam_codec.hpp"
#include "lfs/training/sh_value_codec.hpp"
#include "lfs/training/sh_value_storage.hpp"
#include "optimizer/adam_optimizer.hpp"
#include "training/checkpoint.hpp"
#include "training/strategies/improved_gs_plus.hpp"
#include "training/strategies/mcmc.hpp"
#include "training/strategies/mrnf.hpp"

#include "adam_api.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <gtest/gtest.h>
#include <sstream>
#include <vector>

using namespace lfs::core;
using namespace lfs::training;

class DualRepOptimizer : public lfs::test::CudaBackendTest {};

namespace {

    struct CodecsOnGuard {
        CodecsOnGuard() {
            sh_value::set_sh_value_quant_enabled_for_testing(true);
        }
        ~CodecsOnGuard() {
            sh_value::set_sh_value_quant_enabled_for_testing(std::nullopt);
        }
    };

    SplatData make_sh_splat(const size_t n, const int sh_degree = 3) {
        const size_t rest = sh_degree > 0
                                ? static_cast<size_t>(sh_degree * (sh_degree + 2))
                                : size_t{0};
        std::vector<float> means(n * 3, 0.0f);
        std::vector<float> rotations(n * 4, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            means[i * 3] = static_cast<float>(i) * 0.01f;
            rotations[i * 4] = 1.0f;
        }
        auto shN = rest == 0
                       ? Tensor::zeros({size_t{0}}, Device::GPU)
                       : Tensor::zeros({n, rest, size_t{3}}, Device::GPU);
        if (rest > 0) {
            auto cpu = shN.cpu();
            auto* p = cpu.ptr<float>();
            for (size_t i = 0; i < n * rest * 3; ++i)
                p[i] = 0.02f * static_cast<float>((i % 11) + 1);
            shN = cpu.gpu();
        }
        return SplatData(
            sh_degree,
            Tensor::from_vector(means, {n, size_t{3}}, Device::GPU),
            Tensor::zeros({n, size_t{1}, size_t{3}}, Device::GPU),
            std::move(shN),
            Tensor::full({n, size_t{3}}, -2.0f, Device::GPU),
            Tensor::from_vector(rotations, {n, size_t{4}}, Device::GPU),
            Tensor::full({n, size_t{1}}, 0.5f, Device::GPU),
            1.0f);
    }

    AdamConfig make_cfg(const size_t cap) {
        AdamConfig cfg;
        cfg.lr = 1e-3f;
        cfg.initial_capacity = cap;
        cfg.growth_factor = 1.5f;
        return cfg;
    }

} // namespace

// ---------------------------------------------------------------------------
// joint shN moments sized from float layout, not q16 cell count
// ---------------------------------------------------------------------------
TEST_F(DualRepOptimizer, JointShNMomentsUseFloatLayoutNotQ16Cells) {
    CodecsOnGuard guard;
    constexpr size_t n = 32;
    constexpr size_t cap = 64;
    auto splat = make_sh_splat(n, 3);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(splat));
    ASSERT_TRUE(splat.shN_value_quantized());

    const auto layout_rest = static_cast<uint32_t>(splat.max_sh_coeffs_rest());
    const size_t float_layout = sh_swizzled_float_count(n, layout_rest);
    const size_t u16_cells = lfs::core::sh_value_quant::sh_value_u16_count(n, layout_rest);
    ASSERT_GT(float_layout, 0u);
    ASSERT_NE(float_layout, u16_cells)
        << "test requires q16 cell count ≠ float layout (SH3: 45 vs 48 /prim)";

    AdamOptimizer opt(splat, make_cfg(cap));
    opt.allocate_gradients(cap);

    const auto* st = opt.get_state(ParamType::ShN);
    ASSERT_NE(st, nullptr);
    ASSERT_TRUE(st->is_joint());
    EXPECT_EQ(st->size, float_layout)
        << "state.size must be float4-swizzle cells, not q16 cells";
    // Joint packed: float_cells * bpc (8-bit → 2 B/cell)
    const int bpc = joint_adam::bytes_per_cell(st->joint_bits);
    ASSERT_EQ(bpc, 2);
    ASSERT_TRUE(st->exp_avg.is_valid());
    EXPECT_EQ(st->exp_avg.numel(), float_layout * static_cast<size_t>(bpc))
        << "packed moment buffer must cover float layout, not u16 cells";
    EXPECT_GE(st->exp_avg.capacity(),
              sh_swizzled_float_count(cap, layout_rest) * static_cast<size_t>(bpc));
}

// ---------------------------------------------------------------------------
// checkpoint roundtrip AFTER real fused prepare (heals state.size)
// ---------------------------------------------------------------------------
TEST_F(DualRepOptimizer, CheckpointRoundtripAfterFusedPrepareWithQuantOn) {
    CodecsOnGuard guard;
    constexpr size_t n = 24;
    constexpr size_t max_cap = 48;
    constexpr int sh_degree = 3;

    const auto temp_dir =
        std::filesystem::temp_directory_path() / "lfs_dual_rep_ckpt_after_step";
    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);
    std::filesystem::create_directories(temp_dir / "checkpoints");

    param::TrainingParameters params;
    params.dataset.output_path = temp_dir;
    params.optimization.strategy = "mcmc";
    params.optimization.max_cap = static_cast<int>(max_cap);

    auto model = std::make_unique<SplatData>(make_sh_splat(n, sh_degree));
    ASSERT_TRUE(sh_value::apply_shN_value_quant(*model));
    MCMC strategy(*model);
    strategy.initialize(params.optimization);

    auto& opt = strategy.get_optimizer();
    auto* shN_st = opt.get_state_mutable(ParamType::ShN);
    ASSERT_NE(shN_st, nullptr);
    ASSERT_TRUE(shN_st->is_joint());

    // Fused preparation past SH warmup must advance state.size to the float layout.
    constexpr int past_warmup = 1001;
    auto fused = opt.prepare_fastgs_fused_adam(past_warmup);
    EXPECT_TRUE(fastgs_adam_enabled(fused));
    const auto& shn = fused.groups[static_cast<std::size_t>(lfs::gpu_ops::AdamSlot::ShN)];
    if (shn.enabled) {
        EXPECT_EQ(shn.value_bits, 16)
            << "joint+q16 must keep value quant on the fused path";
    }
    opt.commit_fastgs_fused_adam(past_warmup);

    const auto layout_rest = static_cast<uint32_t>(model->max_sh_coeffs_rest());
    const size_t float_layout = sh_swizzled_float_count(n, layout_rest);
    shN_st = opt.get_state_mutable(ParamType::ShN);
    ASSERT_NE(shN_st, nullptr);
    EXPECT_EQ(shN_st->size, float_layout);

    ASSERT_TRUE(lfs::test::write_checkpoint_fixture(
                    temp_dir, past_warmup, strategy, params,
                    nullptr, nullptr, nullptr)
                    .has_value());

    auto target_model = std::make_unique<SplatData>(make_sh_splat(1, sh_degree));
    MCMC target(*target_model);
    target.initialize(params.optimization);
    auto load_params = params;
    const auto loaded = load_checkpoint(
        lfs::test::checkpoint_fixture_path(temp_dir), target,
        load_params, nullptr, nullptr, nullptr);
    ASSERT_TRUE(loaded.has_value()) << loaded.error()
                                    << " — save→load after fused prepare must not throw "
                                       "'state size does not match model'";
    EXPECT_EQ(*loaded, past_warmup);

    const auto* rst = target.get_optimizer().get_state(ParamType::ShN);
    ASSERT_NE(rst, nullptr);
    EXPECT_TRUE(rst->is_joint());
    EXPECT_EQ(rst->size, float_layout);

    std::filesystem::remove_all(temp_dir, ec);
}

TEST_F(DualRepOptimizer, JointEncodeZeroUnderBoundsExcludingZero) {
    CodecsOnGuard guard;
    constexpr int n = 8;
    constexpr int n_attr = 3;
    constexpr int bits = 16;
    const int bpc = joint_adam::bytes_per_cell(bits);
    ASSERT_EQ(bpc, 4);

    // One block; bounds exclude 0 on both u and log_s.
    std::vector<float> bounds_h = {0.5f, 1.5f, 0.25f, 1.0f}; // umin,umax,smin,smax
    auto bounds = Tensor::from_vector(bounds_h, {size_t{1}, size_t{4}}, Device::GPU);
    auto packed = Tensor::zeros({static_cast<size_t>(n), static_cast<size_t>(n_attr * bpc)},
                                Device::GPU, DataType::UInt8);
    // Seed non-zero codes so a no-op would leave garbage.
    {
        auto cpu = packed.cpu();
        auto* b = cpu.ptr<uint8_t>();
        for (size_t i = 0; i < cpu.numel(); ++i)
            b[i] = static_cast<uint8_t>(200);
        packed = cpu.gpu();
    }

    std::vector<int64_t> idx_h = {0, 3, 7};
    auto idx = Tensor::empty({idx_h.size()}, Device::CPU, DataType::Int64);
    std::memcpy(idx.ptr<int64_t>(), idx_h.data(), idx_h.size() * sizeof(int64_t));
    idx = idx.to(Device::GPU);

    const fast_lfs::optimizer::JointZeroBatchEntry entry{
        .packed = packed.ptr<uint8_t>(),
        .bounds = bounds.ptr<float>(),
        .cells_per_row = n_attr,
        .bits = bits};
    fast_lfs::optimizer::joint_encode_zero_at_indices(
        &entry, 1, idx.ptr<int64_t>(), static_cast<int>(idx_h.size()), n);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // Bounds must have been widened to include 0.
    auto bcpu = bounds.cpu();
    const float* bb = bcpu.ptr<float>();
    EXPECT_LE(bb[0], 0.0f) << "umin must include 0";
    EXPECT_GE(bb[1], 0.0f) << "umax must include 0";
    EXPECT_LE(bb[2], 0.0f) << "smin must include 0";
    EXPECT_GE(bb[3], 0.0f) << "smax must include 0";

    // Decode zeroed rows → (m,v) ≈ (0,0).
    auto pcpu = packed.cpu();
    const auto* bytes = pcpu.ptr<uint8_t>();
    for (int64_t prim : idx_h) {
        for (int a = 0; a < n_attr; ++a) {
            float m = 0.0f, v = 0.0f;
            joint_adam::Codec16::decode_g1g2(
                bytes, static_cast<size_t>(prim) * n_attr + static_cast<size_t>(a),
                bb[0], bb[1], bb[2], bb[3], m, v);
            EXPECT_NEAR(m, 0.0f, 1e-6f) << "prim=" << prim << " attr=" << a;
            EXPECT_NEAR(v, 0.0f, 1e-12f) << "prim=" << prim << " attr=" << a;
        }
    }
}

// ---------------------------------------------------------------------------
// joint grow then decode new rows ≈ 0 under live non-zero bounds
// ---------------------------------------------------------------------------
TEST_F(DualRepOptimizer, JointGrowZeroEncodesNewRows) {
    CodecsOnGuard guard;
    constexpr size_t n0 = 16;
    constexpr size_t n_grow = 4;
    auto splat = make_sh_splat(n0, 0); // degree 0 — exercise contiguous means
    // Rebuild without sh for simpler contiguous joint test
    splat = SplatData(
        0,
        Tensor::randn({n0, 3}, Device::GPU),
        Tensor::randn({n0, 1, 3}, Device::GPU),
        Tensor::zeros({size_t{0}}, Device::GPU),
        Tensor::randn({n0, 3}, Device::GPU),
        Tensor::randn({n0, 4}, Device::GPU),
        Tensor::randn({n0, 1}, Device::GPU),
        1.0f);

    AdamOptimizer opt(splat, make_cfg(64));
    opt.allocate_gradients(64);
    auto* st = opt.get_state_mutable(ParamType::Means);
    ASSERT_NE(st, nullptr);
    ASSERT_TRUE(st->is_joint());

    // Use nonzero block bounds so raw zero codes decode to nonzero values.
    {
        auto b = st->joint_bounds.cpu();
        auto* p = b.ptr<float>();
        for (size_t i = 0; i < b.shape()[0]; ++i) {
            p[i * 4 + 0] = 0.5f;
            p[i * 4 + 1] = 1.5f;
            p[i * 4 + 2] = 0.25f;
            p[i * 4 + 3] = 1.0f;
        }
        st->joint_bounds = b.gpu();
    }

    // Grow params + state
    for (auto t : {ParamType::Means, ParamType::Sh0, ParamType::Scaling,
                   ParamType::Rotation, ParamType::Opacity}) {
        auto& p = (t == ParamType::Means)      ? splat.means()
                  : (t == ParamType::Sh0)      ? splat.sh0()
                  : (t == ParamType::Scaling)  ? splat.scaling_raw()
                  : (t == ParamType::Rotation) ? splat.rotation_raw()
                                               : splat.opacity_raw();
        p.reserve(n0 + n_grow + 8);
        p.append_zeros(n_grow);
        opt.extend_state_for_new_params(t, n_grow);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    st = opt.get_state_mutable(ParamType::Means);
    ASSERT_NE(st, nullptr);
    EXPECT_EQ(st->size, n0 + n_grow);

    auto bcpu = st->joint_bounds.cpu();
    auto pcpu = st->exp_avg.cpu();
    const float* bb = bcpu.ptr<float>();
    const auto* bytes = pcpu.ptr<uint8_t>();
    const int bpc = joint_adam::bytes_per_cell(st->joint_bits);
    const int n_attr = static_cast<int>(pcpu.shape()[1] / static_cast<size_t>(bpc));

    for (size_t prim = n0; prim < n0 + n_grow; ++prim) {
        const size_t bidx = prim / 256;
        for (int a = 0; a < n_attr; ++a) {
            float m = 0.0f, v = 0.0f;
            joint_adam::Codec16::decode_g1g2(
                bytes, prim * static_cast<size_t>(n_attr) + static_cast<size_t>(a),
                bb[bidx * 4 + 0], bb[bidx * 4 + 1], bb[bidx * 4 + 2], bb[bidx * 4 + 3],
                m, v);
            EXPECT_NEAR(m, 0.0f, 1e-5f) << "new prim " << prim;
            EXPECT_NEAR(v, 0.0f, 1e-12f) << "new prim " << prim;
        }
    }
}

// ---------------------------------------------------------------------------
// joint add_new_params_gather(ShN) must grow moment tensor
// ---------------------------------------------------------------------------
TEST_F(DualRepOptimizer, JointAddNewParamsGatherShNGrowsMoments) {
    CodecsOnGuard guard;
    // Cross a reorder block boundary (R=32) so float_layout actually grows.
    constexpr size_t n0 = 30;
    constexpr size_t n_new = 8;
    auto splat = make_sh_splat(n0, 3);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(splat));

    AdamOptimizer opt(splat, make_cfg(64));
    opt.allocate_gradients(64);
    auto* st = opt.get_state_mutable(ParamType::ShN);
    ASSERT_NE(st, nullptr);
    ASSERT_TRUE(st->is_joint());
    const size_t packed_before = st->exp_avg.numel();
    const size_t size_before = st->size;

    // Densify-style: expand model first, then gather-duplicate parents into new slots.
    // Strategies dequant before shN mutation.
    ASSERT_TRUE(sh_value::ensure_shN_fp32_for_mutation(splat));

    // Grow contiguous params to new_N (as strategies do before shN gather).
    auto indices = Tensor::arange(0.0f, static_cast<float>(n_new), 1.0f)
                       .to(DataType::Int64)
                       .to(Device::GPU);
    // Manually bump splat size bookkeeping via means append (SplatData size tracks means).
    splat.means().reserve(n0 + n_new + 8);
    splat.means().append_zeros(n_new);
    splat.sh0().reserve(n0 + n_new + 8);
    splat.sh0().append_zeros(n_new);
    splat.scaling_raw().reserve(n0 + n_new + 8);
    splat.scaling_raw().append_zeros(n_new);
    splat.rotation_raw().reserve(n0 + n_new + 8);
    splat.rotation_raw().append_zeros(n_new);
    splat.opacity_raw().reserve(n0 + n_new + 8);
    splat.opacity_raw().append_zeros(n_new);

    // SplatData::size() follows means rows.
    ASSERT_EQ(static_cast<size_t>(splat.size()), n0 + n_new);

    opt.add_new_params_gather(ParamType::ShN, indices);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    st = opt.get_state_mutable(ParamType::ShN);
    ASSERT_NE(st, nullptr);
    const auto layout_rest = static_cast<uint32_t>(splat.max_sh_coeffs_rest());
    const size_t expected_floats = sh_swizzled_float_count(n0 + n_new, layout_rest);
    EXPECT_EQ(st->size, expected_floats)
        << "joint gather must advance shN moment size (was " << size_before << ")";
    EXPECT_GT(st->exp_avg.numel(), packed_before)
        << "joint gather must grow packed moment buffer";
}

// q16 growth stages its fp32 rows a few blocks at a time; the encoded result
// must be the same as staging every new row at once.
TEST_F(DualRepOptimizer, QuantizedShNGatherInPiecesMatchesOnePass) {
    CodecsOnGuard guard;
    constexpr size_t n0 = 300001;
    constexpr size_t n_new = 900003;
    std::vector<int> host_indices(n_new);
    for (size_t i = 0; i < n_new; ++i) {
        host_indices[i] = static_cast<int>((i * 7919u + 13u) % n0);
    }
    const auto indices =
        Tensor::from_vector(host_indices, TensorShape({n_new}), Device::GPU).to(DataType::Int64);
    const auto grow_rows = [](SplatData& splat) {
        for (auto* t : {&splat.means(), &splat.sh0(), &splat.scaling_raw(), &splat.rotation_raw(),
                        &splat.opacity_raw()}) {
            t->reserve(n0 + n_new);
            t->append_zeros(n_new);
        }
    };

    auto pieces = make_sh_splat(n0, 3);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(pieces));
    AdamOptimizer opt(pieces, make_cfg(n0 + n_new));
    opt.allocate_gradients(n0 + n_new);
    grow_rows(pieces);
    opt.add_new_params_gather(ParamType::ShN, indices);

    auto one_pass = make_sh_splat(n0, 3);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(one_pass));
    grow_rows(one_pass);
    auto canonical = Tensor::zeros({n_new, one_pass.max_sh_coeffs_rest(), size_t{3}}, Device::GPU);
    sh_value::gather_shN_to_canonical(one_pass, indices, canonical, n0);
    sh_value::append_canonical_to_shN(one_pass, canonical, n0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    ASSERT_TRUE(pieces.shN_value_quantized());
    const auto bytes_of = [](const Tensor& t) {
        const auto host = t.cpu();
        const auto* p = static_cast<const unsigned char*>(host.data_ptr());
        return std::vector<unsigned char>(p, p + host.bytes());
    };
    EXPECT_EQ(bytes_of(pieces.shN()), bytes_of(one_pass.shN()));
    EXPECT_EQ(bytes_of(pieces.shN_value_bounds()), bytes_of(one_pass.shN_value_bounds()));
}

// ---------------------------------------------------------------------------
// n_primitives set; N%256≠0 prepare does not set q16 OOB conditions
// ---------------------------------------------------------------------------
TEST_F(DualRepOptimizer, FusedPrepareSetsNPrimitivesForOverhangGuard) {
    CodecsOnGuard guard;
    constexpr size_t n = 300; // not divisible by 256 → grid overhang
    auto splat = make_sh_splat(n, 1);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(splat));

    AdamOptimizer opt(splat, make_cfg(512));
    opt.allocate_gradients(512);
    auto fused = opt.prepare_fastgs_fused_adam(1001);
    EXPECT_EQ(fused.groups[static_cast<std::size_t>(lfs::gpu_ops::AdamSlot::ShN)].primitives,
              static_cast<int>(n))
        << "kernel overhang guard needs live primitive count";
    EXPECT_EQ(fused.groups[static_cast<std::size_t>(lfs::gpu_ops::AdamSlot::Means)].primitives,
              static_cast<int>(n));
}

TEST_F(DualRepOptimizer, JointBoundsLoadAcceptsOversizedTable) {
    CodecsOnGuard guard;
    constexpr size_t n = 10;
    auto splat = make_sh_splat(n, 0);
    splat = SplatData(
        0,
        Tensor::randn({n, 3}, Device::GPU),
        Tensor::randn({n, 1, 3}, Device::GPU),
        Tensor::zeros({size_t{0}}, Device::GPU),
        Tensor::randn({n, 3}, Device::GPU),
        Tensor::randn({n, 4}, Device::GPU),
        Tensor::randn({n, 1}, Device::GPU),
        1.0f);

    AdamOptimizer opt(splat, make_cfg(32));
    opt.allocate_gradients(32);
    auto* st = opt.get_state_mutable(ParamType::Means);
    ASSERT_NE(st, nullptr);
    ASSERT_TRUE(st->is_joint());

    // Artificially grow bounds table past live N (compaction leftover).
    const size_t live_nb = joint_adam::n_bounds_for_prims(n);
    ensure_joint_bounds_capacity(st->joint_bounds, n + 200, n + 200, Device::GPU, false);
    EXPECT_GE(st->joint_bounds.shape()[0], live_nb);

    std::stringstream ss;
    opt.serialize(ss);
    AdamOptimizer loaded(splat, make_cfg(32));
    loaded.allocate_gradients(32);
    ASSERT_NO_THROW(loaded.deserialize(ss))
        << "oversized joint bounds table must not fail strict-equality load";
}

// ---------------------------------------------------------------------------
// Strategy suites with BOTH codecs ON (the gap that let this cluster survive)
// ---------------------------------------------------------------------------
TEST_F(DualRepOptimizer, MCMC_InitializeWithBothCodecsOn) {
    CodecsOnGuard guard;
    auto splat = make_sh_splat(20, 3);
    MCMC strategy(splat);
    param::OptimizationParameters opt_params;
    opt_params.iterations = 100;
    opt_params.max_cap = 40;
    ASSERT_NO_THROW(strategy.initialize(opt_params));
    EXPECT_TRUE(strategy.get_model().shN_value_quantized() ||
                strategy.get_model().shN_raw().dtype() == DataType::Float16);
    const auto* st = strategy.get_optimizer().get_state(ParamType::ShN);
    ASSERT_NE(st, nullptr);
    EXPECT_TRUE(st->is_joint());
    const auto layout_rest =
        static_cast<uint32_t>(strategy.get_model().max_sh_coeffs_rest());
    EXPECT_EQ(st->size,
              sh_swizzled_float_count(static_cast<size_t>(strategy.get_model().size()),
                                      layout_rest));
}

TEST_F(DualRepOptimizer, MCMC_InitializeWithPrequantizedShN) {
    CodecsOnGuard guard;
    constexpr size_t n = 20;
    constexpr size_t max_cap = 40;
    auto splat = make_sh_splat(n, 3);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(splat));
    ASSERT_TRUE(splat.shN_value_quantized());

    MCMC strategy(splat);
    param::OptimizationParameters opt_params;
    opt_params.iterations = 100;
    opt_params.max_cap = static_cast<int>(max_cap);
    ASSERT_NO_THROW(strategy.initialize(opt_params));

    const auto layout_rest = static_cast<uint32_t>(strategy.get_model().max_sh_coeffs_rest());
    EXPECT_GE(strategy.get_model().shN_raw().capacity(),
              sh_value_quant::sh_value_u16_count(max_cap, layout_rest));
    EXPECT_GE(strategy.get_model().scaling_raw().capacity(), max_cap);
    EXPECT_GE(strategy.get_model().rotation_raw().capacity(), max_cap);
    EXPECT_GE(strategy.get_model().opacity_raw().capacity(), max_cap);
}

TEST_F(DualRepOptimizer, MRNF_PerSplatMeanStepWithQuantizedAdamIsFinite) {
    CodecsOnGuard guard;
    auto splat = make_sh_splat(8, 3);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(splat));
    ASSERT_TRUE(splat.shN_value_quantized());

    MRNF strategy(splat);
    auto opt_params = param::OptimizationParameters::mrnf_defaults();
    opt_params.iterations = 200;
    opt_params.max_cap = 32;
    opt_params.sh_degree_interval = 10000;
    ASSERT_NO_THROW(strategy.initialize(opt_params));

    std::vector<float> log_s(8 * 3);
    for (size_t i = 0; i < 8; ++i) {
        const float v = (i % 2 == 0) ? -1.0f : 1.5f;
        log_s[i * 3 + 0] = v;
        log_s[i * 3 + 1] = v;
        log_s[i * 3 + 2] = v;
    }
    splat.scaling_raw() = Tensor::from_vector(log_s, {size_t{8}, size_t{3}}, Device::GPU);

    auto& opt = strategy.get_optimizer();
    EXPECT_TRUE(opt.per_splat_mean_step());
    const auto* means_st = opt.get_state(ParamType::Means);
    ASSERT_NE(means_st, nullptr);
    EXPECT_TRUE(means_st->is_joint());

    auto far_mask = Tensor::zeros_bool({size_t{8}}, Device::GPU).logical_not();
    opt.set_mean_step_far_mask(far_mask);
    EXPECT_NE(opt.mean_step_far_mask(), nullptr);
    EXPECT_EQ(opt.mean_step_far_mask_n(), 8);

    opt.get_grad(ParamType::Means).fill_(0.05f);
    ASSERT_NO_THROW(opt.step(1));

    const auto means = splat.means().cpu();
    const float* p = means.ptr<float>();
    for (size_t i = 0; i < means.numel(); ++i) {
        EXPECT_TRUE(std::isfinite(p[i])) << "means[" << i << "]";
        EXPECT_LT(std::abs(p[i]), 1.0e3f) << "means[" << i << "]";
    }
}

TEST_F(DualRepOptimizer, MRNF_InitializeWithBothCodecsOn) {
    CodecsOnGuard guard;
    auto splat = make_sh_splat(12, 3);
    MRNF strategy(splat);
    param::OptimizationParameters opt_params;
    opt_params.iterations = 100;
    opt_params.max_cap = 32;
    opt_params.sh_degree_interval = 10000;
    ASSERT_NO_THROW(strategy.initialize(opt_params));
    const auto* st = strategy.get_optimizer().get_state(ParamType::Means);
    ASSERT_NE(st, nullptr);
    EXPECT_TRUE(st->is_joint());
}

TEST_F(DualRepOptimizer, MCMC_QuantOn_MidRunSaveLoadResume) {
    CodecsOnGuard guard;
    constexpr size_t n0 = 48;
    constexpr size_t max_cap = 128;
    constexpr int sh_degree = 3;
    constexpr int mid_iter = 1200;
    constexpr int resume_to = 2000;

    const auto temp_dir =
        std::filesystem::temp_directory_path() / "lfs_dual_rep_mcmc_midrun_resume";
    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);
    std::filesystem::create_directories(temp_dir / "checkpoints");

    param::TrainingParameters params;
    params.dataset.output_path = temp_dir;
    params.optimization.strategy = "mcmc";
    params.optimization.max_cap = static_cast<int>(max_cap);
    params.optimization.iterations = resume_to;
    params.optimization.sh_degree = sh_degree;

    auto model = std::make_unique<SplatData>(make_sh_splat(n0, sh_degree));
    ASSERT_TRUE(sh_value::apply_shN_value_quant(*model));
    ASSERT_TRUE(model->shN_value_quantized());

    MCMC strategy(*model);
    strategy.initialize(params.optimization);
    auto& opt = strategy.get_optimizer();

    // shN step_count advances only after SH warmup.
    for (int it = 1; it <= mid_iter; ++it) {
        auto fused = opt.prepare_fastgs_fused_adam(it);
        EXPECT_TRUE(fastgs_adam_enabled(fused));
        opt.commit_fastgs_fused_adam(it);
    }

    auto* shN_st = opt.get_state_mutable(ParamType::ShN);
    ASSERT_NE(shN_st, nullptr);
    ASSERT_TRUE(shN_st->is_joint());
    const size_t n_live = static_cast<size_t>(strategy.get_model().size());
    const auto layout_rest =
        static_cast<uint32_t>(strategy.get_model().max_sh_coeffs_rest());
    EXPECT_EQ(shN_st->size, sh_swizzled_float_count(n_live, layout_rest));
    EXPECT_EQ(shN_st->step_count, mid_iter - 1000)
        << "shN step_count must not inflate during warmup";

    ASSERT_TRUE(lfs::test::write_checkpoint_fixture(
                    temp_dir, mid_iter, strategy, params,
                    nullptr, nullptr, nullptr)
                    .has_value());

    auto target_model = std::make_unique<SplatData>(make_sh_splat(1, sh_degree));
    MCMC target(*target_model);
    target.initialize(params.optimization);
    auto load_params = params;
    const auto loaded = load_checkpoint(
        lfs::test::checkpoint_fixture_path(temp_dir), target,
        load_params, nullptr, nullptr, nullptr);
    ASSERT_TRUE(loaded.has_value()) << loaded.error()
                                    << " — quantized mid-run resume must load";
    EXPECT_EQ(*loaded, mid_iter);
    EXPECT_EQ(static_cast<size_t>(target.get_model().size()), n_live);
    EXPECT_TRUE(target.get_model().shN_value_quantized() ||
                target.get_model().shN_raw().dtype() == DataType::Float16);

    auto& ropt = target.get_optimizer();
    for (int it = mid_iter + 1; it <= resume_to; ++it) {
        auto fused = ropt.prepare_fastgs_fused_adam(it);
        EXPECT_TRUE(fastgs_adam_enabled(fused));
        const auto& shn = fused.groups[static_cast<std::size_t>(lfs::gpu_ops::AdamSlot::ShN)];
        if (shn.enabled) {
            EXPECT_EQ(shn.value_bits, 16)
                << "joint+q16 must stay on after mid-run resume";
        }
        ropt.commit_fastgs_fused_adam(it);
    }
    const auto* rst = ropt.get_state(ParamType::ShN);
    ASSERT_NE(rst, nullptr);
    EXPECT_TRUE(rst->is_joint());
    EXPECT_EQ(rst->size, sh_swizzled_float_count(n_live, layout_rest));
    EXPECT_EQ(rst->step_count, (mid_iter - 1000) + (resume_to - mid_iter));

    std::filesystem::remove_all(temp_dir, ec);
}

TEST_F(DualRepOptimizer, ShortBoundsFailsLoud) {
    CodecsOnGuard guard;
    auto splat = make_sh_splat(300, 3); // >256 so n_bounds=2 → need 4 floats
    ASSERT_TRUE(sh_value::apply_shN_value_quant(splat));
    // Truncate bounds well below n_bounds_for_prims(N)*2.
    splat.shN_value_bounds() = Tensor::zeros({size_t{2}}, Device::GPU);
    EXPECT_THROW((void)sh_value::ensure_shN_fp32_for_mutation(splat), std::runtime_error);
    // Invalid bounds also refuse.
    splat.shN_value_bounds() = Tensor{};
    EXPECT_THROW((void)sh_value::ensure_shN_fp32_for_mutation(splat), std::runtime_error);
}

TEST_F(DualRepOptimizer, IGSPlus_QuantOnDensifyAndPrune) {
    CodecsOnGuard guard;
    constexpr size_t n = 32;
    constexpr size_t max_cap = 96;
    auto model = std::make_unique<SplatData>(make_sh_splat(n, 3));
    ASSERT_TRUE(sh_value::apply_shN_value_quant(*model));
    ASSERT_TRUE(model->shN_value_quantized());

    ImprovedGSPlus strategy(*model);
    param::OptimizationParameters opt_params =
        param::OptimizationParameters::igs_plus_defaults();
    opt_params.iterations = 200;
    opt_params.max_cap = static_cast<int>(max_cap);
    opt_params.start_refine = 0;
    opt_params.stop_refine = 150;
    opt_params.refine_every = 10;
    ASSERT_NO_THROW(strategy.initialize(opt_params));

    // Seed non-trivial joint moments so prune must clear them.
    auto* means_st = strategy.get_optimizer().get_state_mutable(ParamType::Means);
    ASSERT_NE(means_st, nullptr);
    ASSERT_TRUE(means_st->is_joint());
    {
        auto packed_cpu = means_st->exp_avg.cpu();
        auto* bytes = packed_cpu.ptr<uint8_t>();
        for (size_t i = 0; i < packed_cpu.numel(); ++i)
            bytes[i] = static_cast<uint8_t>((i * 13 + 7) & 0xff);
        means_st->exp_avg = packed_cpu.gpu();
    }

    // Densify via LAS_densify with uniform scores (must not abort on q16).
    auto scores = Tensor::ones({n}, Device::GPU);
    ASSERT_NO_THROW(strategy.densify_for_test(scores, 8));
    EXPECT_GE(static_cast<size_t>(strategy.get_model().size()), n);

    // Soft-prune a few rows — joint moments must reset (no early-return).
    auto prune = Tensor::zeros({static_cast<size_t>(strategy.get_model().size())},
                               Device::GPU, DataType::Bool);
    {
        auto cpu = prune.cpu();
        auto* p = cpu.ptr<bool>();
        p[0] = true;
        p[1] = true;
        p[2] = true;
        prune = cpu.gpu();
    }
    ASSERT_NO_THROW(strategy.remove_gaussians(prune));

    means_st = strategy.get_optimizer().get_state_mutable(ParamType::Means);
    ASSERT_NE(means_st, nullptr);
    EXPECT_TRUE(means_st->is_joint());
}

TEST_F(DualRepOptimizer, StepAndGradientResetUseExecutionQueue) {
    TensorWorkQueue producer(GpuBackend::CUDA);
    TensorWorkQueue consumer(GpuBackend::CUDA);
    TensorWorkQueue::Scope producer_scope(producer);
    auto model = make_sh_splat(32);
    model.set_active_sh_degree(3);
    AdamOptimizer optimizer(model, make_cfg(32));
    optimizer.allocate_gradients(32);
    for (auto type : {ParamType::Means, ParamType::Sh0, ParamType::ShN,
                      ParamType::Scaling, ParamType::Rotation, ParamType::Opacity})
        optimizer.get_grad(type).fill_(0.125f);
    {
        TensorWorkQueue::Scope consumer_scope(consumer);
        optimizer.step(1001);
        for (auto type : {ParamType::Means, ParamType::Sh0, ParamType::ShN,
                          ParamType::Scaling, ParamType::Rotation, ParamType::Opacity}) {
            const auto* state = optimizer.get_state(type);
            ASSERT_NE(state, nullptr);
            EXPECT_EQ(state->exp_avg.stream(), consumer.native_handle());
            EXPECT_EQ(state->joint_bounds.stream(), consumer.native_handle());
        }
    }
    // The step clears the gradients it used on its own queue, so nothing is left to reset here.
    optimizer.zero_grad(2);
    for (auto type : {ParamType::Means, ParamType::Sh0, ParamType::ShN,
                      ParamType::Scaling, ParamType::Rotation, ParamType::Opacity}) {
        EXPECT_EQ(optimizer.get_grad(type).stream(), consumer.native_handle());
        EXPECT_EQ(optimizer.get_grad(type).abs().max().item<float>(), 0.0f);
    }
}

TEST_F(DualRepOptimizer, FusedStepBindingsJoinExecutionQueue) {
    TensorWorkQueue producer(GpuBackend::CUDA);
    TensorWorkQueue consumer(GpuBackend::CUDA);
    TensorWorkQueue::Scope producer_scope(producer);
    auto model = make_sh_splat(32);
    model.set_active_sh_degree(3);
    AdamOptimizer optimizer(model, make_cfg(32));
    optimizer.allocate_gradients(32);
    {
        TensorWorkQueue::Scope consumer_scope(consumer);
        const auto bindings = optimizer.prepare_fastgs_fused_adam(
            1001, consumer);
        ASSERT_TRUE(fastgs_adam_enabled(bindings));
        EXPECT_EQ(model.means().stream(), consumer.native_handle());
        EXPECT_EQ(model.shN().stream(), consumer.native_handle());
        for (auto type : {ParamType::Means, ParamType::Sh0, ParamType::ShN,
                          ParamType::Scaling, ParamType::Rotation, ParamType::Opacity}) {
            const auto* state = optimizer.get_state(type);
            ASSERT_NE(state, nullptr);
            EXPECT_EQ(state->exp_avg.stream(), consumer.native_handle());
            EXPECT_EQ(state->joint_bounds.stream(), consumer.native_handle());
        }
        consumer.wait();
    }
}
