/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/tensor.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "core/tensor_spatial_ops.hpp"
#include "cuda/ba_pcg_cuda.hpp"
#include "cuda/rig_visibility_cuda.hpp"
#include "rig_session.hpp"
#include "slam/throughput.hpp"
#include "sparse_point_buffer.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <limits>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

using namespace lfs::core;
using namespace lfs::slam;
using namespace lfs::slam::engine;

namespace {
    bool hasCudaDevice() {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }

    Tensor makeU8Tensor(const std::vector<uint8_t>& vals, const TensorShape& shape, Device dev) {
        auto t = Tensor::empty_unpinned(shape, DataType::UInt8);
        if (!vals.empty())
            std::memcpy(t.ptr<uint8_t>(), vals.data(), vals.size());
        return dev == Device::CUDA ? t.to(Device::CUDA) : t;
    }

    Tensor makeI64Tensor(const std::vector<int64_t>& vals, const TensorShape& shape, Device dev) {
        auto t = Tensor::empty_unpinned(shape, DataType::Int64);
        if (!vals.empty())
            std::memcpy(t.ptr<int64_t>(), vals.data(), vals.size() * sizeof(int64_t));
        return dev == Device::CUDA ? t.to(Device::CUDA) : t;
    }
} // namespace

TEST(TensorPerfFixes, CudaToBoolHandlesNanNegativeZeroInfAndSubnormal) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA unavailable";
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    const float sub_v = std::numeric_limits<float>::denorm_min();
    const std::vector<float> vals{0.0f, -0.0f, 1.0f, -3.5f, nan_v, inf_v, -inf_v, sub_v, -sub_v};

    const auto cpu = Tensor::from_vector(vals, {vals.size()}, Device::CPU);
    const auto gpu = cpu.to(Device::CUDA);

    const auto cpu_b = cpu.to(DataType::Bool);
    const auto gpu_b = gpu.to(DataType::Bool).to(Device::CPU);
    ASSERT_EQ(cpu_b.numel(), vals.size());
    ASSERT_EQ(gpu_b.numel(), vals.size());
    const auto* cb = cpu_b.ptr<unsigned char>();
    const auto* gb = gpu_b.ptr<unsigned char>();
    for (size_t i = 0; i < vals.size(); ++i) {
        EXPECT_EQ(gb[i], cb[i]) << "Mismatch at index " << i;
    }
    EXPECT_EQ(gb[0], 0);
    EXPECT_EQ(gb[1], 0); // -0.0f must convert to false
    EXPECT_NE(gb[2], 0);
    EXPECT_NE(gb[4], 0); // NaN must convert to true
    EXPECT_NE(gb[5], 0);
    EXPECT_NE(gb[6], 0);
    EXPECT_NE(gb[7], 0);
}

TEST(TensorPerfFixes, CudaWhereSupportsMultiDtypesAndBroadcast) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA unavailable";

    const auto cond = makeU8Tensor({1, 0, 1, 0}, {2, 2}, Device::CUDA).to(DataType::Bool);

    // Int32
    {
        const auto x = Tensor::from_vector(std::vector<int32_t>{10, 20, 30, 40}, {2, 2}, Device::CUDA);
        const auto y = Tensor::from_vector(std::vector<int32_t>{-1, -2, -3, -4}, {2, 2}, Device::CUDA);
        const auto out = Tensor::where(cond, x, y).to(Device::CPU);
        ASSERT_EQ(out.dtype(), DataType::Int32);
        const auto* p = out.ptr<int32_t>();
        EXPECT_EQ(p[0], 10);
        EXPECT_EQ(p[1], -2);
        EXPECT_EQ(p[2], 30);
        EXPECT_EQ(p[3], -4);
    }

    // Int64 with broadcast
    {
        const auto x = makeI64Tensor({100, 200}, {1, 2}, Device::CUDA);
        const auto y = makeI64Tensor({-5, -6}, {2, 1}, Device::CUDA);
        const auto out = Tensor::where(cond, x, y).to(Device::CPU);
        ASSERT_EQ(out.dtype(), DataType::Int64);
        const auto* p = out.ptr<int64_t>();
        EXPECT_EQ(p[0], 100);
        EXPECT_EQ(p[1], -5);
        EXPECT_EQ(p[2], 100);
        EXPECT_EQ(p[3], -6);
    }

    // UInt8
    {
        const auto x = makeU8Tensor({7, 8, 9, 10}, {2, 2}, Device::CUDA);
        const auto y = makeU8Tensor({1, 2, 3, 4}, {2, 2}, Device::CUDA);
        const auto out = Tensor::where(cond, x, y).to(Device::CPU);
        ASSERT_EQ(out.dtype(), DataType::UInt8);
        const auto* p = out.ptr<uint8_t>();
        EXPECT_EQ(p[0], 7);
        EXPECT_EQ(p[1], 2);
        EXPECT_EQ(p[2], 9);
        EXPECT_EQ(p[3], 4);
    }
}

TEST(TensorPerfFixes, MisalignedSliceDotCountNonzeroAndNarrowColumnReduce) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA unavailable";

    constexpr size_t kN = 131073; // deliberately odd + large
    std::vector<float> a(kN), b(kN);
    double ref_dot = 0.0;
    size_t ref_nz = 0;
    for (size_t i = 0; i < kN; ++i) {
        a[i] = (i % 5 == 0) ? 0.0f : (float((int(i % 11) - 5)) * 0.25f);
        b[i] = float((int(i % 7) - 3)) * 0.5f;
        if (i >= 1) {
            ref_dot += double(a[i]) * double(b[i]);
            if (a[i] != 0.0f)
                ++ref_nz;
        }
    }
    const auto ga = Tensor::from_vector(a, {kN}, Device::CUDA).slice(0, 1, kN);
    const auto gb = Tensor::from_vector(b, {kN}, Device::CUDA).slice(0, 1, kN);
    const float got_dot = ga.dot(gb).item<float>();
    EXPECT_NEAR(got_dot, float(ref_dot), std::max(1e-2f, std::abs(float(ref_dot)) * 1e-4f));
    EXPECT_EQ(ga.count_nonzero(), ref_nz);

    // Narrow-column [N, 3] min/max/sum (tests narrow_column_reduce shared-mem safety)
    constexpr size_t kRows = 200003;
    std::vector<float> xyz(kRows * 3);
    std::array<float, 3> ref_min{1e30f, 1e30f, 1e30f};
    std::array<float, 3> ref_max{-1e30f, -1e30f, -1e30f};
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-500.0f, 500.0f);
    for (size_t i = 0; i < kRows; ++i) {
        for (int c = 0; c < 3; ++c) {
            const float v = dist(rng);
            xyz[3 * i + c] = v;
            ref_min[c] = std::min(ref_min[c], v);
            ref_max[c] = std::max(ref_max[c], v);
        }
    }
    const auto gxyz = Tensor::from_vector(xyz, {kRows, 3}, Device::CUDA);
    const auto mins = gxyz.min({0}, false).to(Device::CPU);
    const auto maxs = gxyz.max({0}, false).to(Device::CPU);
    for (int c = 0; c < 3; ++c) {
        EXPECT_FLOAT_EQ(mins.ptr<float>()[c], ref_min[c]);
        EXPECT_FLOAT_EQ(maxs.ptr<float>()[c], ref_max[c]);
    }
}

TEST(TensorPerfFixes, ReservePreservesAliasIsolationAndCrossStreamFill) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA unavailable";

    auto base = Tensor::from_vector(std::vector<float>{1.f, 2.f, 3.f, 4.f}, {4}, Device::CUDA);
    auto alias = base.slice(0, 0, 4);
    base.reserve(1024);
    base.fill_(9.0f);
    const auto alias_cpu = alias.to(Device::CPU);
    const auto base_cpu = base.to(Device::CPU);
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(base_cpu.ptr<float>()[i], 9.0f);
        EXPECT_FLOAT_EQ(alias_cpu.ptr<float>()[i], float(i + 1));
    }

    cudaStream_t s1 = nullptr, s2 = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking), cudaSuccess);
    {
        auto t = Tensor::empty({1024, 4}, Device::CUDA, DataType::Float32);
        t.set_stream(s1);
        t.fill_(3.25f, s1);
        // Strided view filled on another stream
        auto col = t.slice(1, 1, 3);
        col.fill_(-7.5f, s2);
        ASSERT_EQ(cudaStreamSynchronize(s2), cudaSuccess);
        const auto cpu = t.to(Device::CPU);
        const float* p = cpu.ptr<float>();
        for (size_t r = 0; r < 1024; ++r) {
            EXPECT_FLOAT_EQ(p[4 * r + 0], 3.25f);
            EXPECT_FLOAT_EQ(p[4 * r + 1], -7.5f);
            EXPECT_FLOAT_EQ(p[4 * r + 2], -7.5f);
            EXPECT_FLOAT_EQ(p[4 * r + 3], 3.25f);
        }
    }
    ASSERT_EQ(cudaStreamSynchronize(s1), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(s2), cudaSuccess);
    CudaMemoryPool::instance().release_stream(s1);
    CudaMemoryPool::instance().release_stream(s2);
    cudaStreamDestroy(s1);
    cudaStreamDestroy(s2);
}

TEST(TensorPerfFixes, LargeBatchMatmulGridZChunkingAndMinMaxWithIndices) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA unavailable";

    // Batch > 65535 exercises CUDA grid.z chunking in batched matmul
    constexpr size_t kB = 70000;
    std::vector<float> a(kB * 4), b(kB * 4);
    for (size_t i = 0; i < kB; ++i) {
        const float s = 1.0f + float(i % 13) * 0.1f;
        a[4 * i + 0] = s;
        a[4 * i + 1] = 0.5f;
        a[4 * i + 2] = -0.25f;
        a[4 * i + 3] = 2.0f;
        b[4 * i + 0] = 1.0f;
        b[4 * i + 1] = 2.0f;
        b[4 * i + 2] = 3.0f;
        b[4 * i + 3] = 4.0f;
    }
    const auto ga = Tensor::from_vector(a, {kB, 2, 2}, Device::CUDA);
    const auto gb = Tensor::from_vector(b, {kB, 2, 2}, Device::CUDA);
    const auto gc = ga.matmul(gb).to(Device::CPU);
    ASSERT_EQ(gc.shape(), TensorShape({kB, 2, 2}));
    const float* cp = gc.ptr<float>();
    for (size_t i : {size_t(0), size_t(65534), size_t(65535), size_t(65536), kB - 1}) {
        const float s = 1.0f + float(i % 13) * 0.1f;
        EXPECT_NEAR(cp[4 * i + 0], s * 1.0f + 0.5f * 3.0f, 1e-4f);
        EXPECT_NEAR(cp[4 * i + 1], s * 2.0f + 0.5f * 4.0f, 1e-4f);
        EXPECT_NEAR(cp[4 * i + 2], -0.25f * 1.0f + 2.0f * 3.0f, 1e-4f);
        EXPECT_NEAR(cp[4 * i + 3], -0.25f * 2.0f + 2.0f * 4.0f, 1e-4f);
    }

    // GPU min_with_indices / max_with_indices tie-breaking (lowest index wins)
    const std::vector<float> vals{
        5.f, 2.f, 2.f, 9.f,
        -1.f, -4.f, -4.f, 3.f};
    const auto g = Tensor::from_vector(vals, {2, 4}, Device::CUDA);
    const auto [min_v, min_i] = g.min_with_indices(1, false);
    const auto [max_v, max_i] = g.max_with_indices(1, false);
    const auto min_vc = min_v.to(Device::CPU);
    const auto min_ic = min_i.to(Device::CPU);
    const auto max_vc = max_v.to(Device::CPU);
    const auto max_ic = max_i.to(Device::CPU);
    EXPECT_FLOAT_EQ(min_vc.ptr<float>()[0], 2.f);
    EXPECT_EQ(min_ic.ptr<int64_t>()[0], 1);
    EXPECT_FLOAT_EQ(min_vc.ptr<float>()[1], -4.f);
    EXPECT_EQ(min_ic.ptr<int64_t>()[1], 1);
    EXPECT_FLOAT_EQ(max_vc.ptr<float>()[0], 9.f);
    EXPECT_EQ(max_ic.ptr<int64_t>()[0], 3);
    EXPECT_FLOAT_EQ(max_vc.ptr<float>()[1], 3.f);
    EXPECT_EQ(max_ic.ptr<int64_t>()[1], 3);
}

TEST(TensorSpatialOps, BoundsMinMaxQuantilesParityAndEdgeCases) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA unavailable";

    // Empty / all-NaN edge cases
    {
        const auto empty_t = Tensor::empty({0, 3}, Device::CUDA, DataType::Float32);
        EXPECT_FALSE(compute_sampled_xyz_bounds(empty_t).valid);
        EXPECT_FALSE(compute_finite_xyz_minmax(empty_t).valid);
        const std::array<float, 2> qs{0.05f, 0.95f};
        EXPECT_FALSE(compute_projected_quantiles(empty_t, {0.f, 1.f, 0.f}, 1024, qs).valid);

        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        const auto nan_t = Tensor::from_vector(std::vector<float>{nan_v, 1.f, 2.f, 3.f, nan_v, 4.f}, {2, 3}, Device::CUDA);
        EXPECT_FALSE(compute_sampled_xyz_bounds(nan_t).valid);
        EXPECT_FALSE(compute_finite_xyz_minmax(nan_t).valid);
    }

    // Large finite + injected NaN/Inf cloud: verify exact CPU vs CUDA parity
    constexpr size_t kN = 50000;
    std::vector<float> pts(kN * 3);
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-25.0f, 35.0f);
    for (size_t i = 0; i < kN; ++i) {
        pts[3 * i + 0] = dist(rng);
        pts[3 * i + 1] = dist(rng) * 0.5f;
        pts[3 * i + 2] = dist(rng) * 2.0f;
    }
    pts[3 * 17 + 0] = std::numeric_limits<float>::quiet_NaN();
    pts[3 * 99 + 2] = std::numeric_limits<float>::infinity();

    const auto cpu = Tensor::from_vector(pts, {kN, 3}, Device::CPU);
    const auto gpu = cpu.to(Device::CUDA);

    const auto mm_cpu = compute_finite_xyz_minmax(cpu);
    const auto mm_gpu = compute_finite_xyz_minmax(gpu);
    ASSERT_TRUE(mm_cpu.valid);
    ASSERT_TRUE(mm_gpu.valid);
    EXPECT_EQ(mm_gpu.valid_count, mm_cpu.valid_count);
    for (int c = 0; c < 3; ++c) {
        EXPECT_FLOAT_EQ(mm_gpu.min[c], mm_cpu.min[c]);
        EXPECT_FLOAT_EQ(mm_gpu.max[c], mm_cpu.max[c]);
    }

    const auto b_cpu = compute_sampled_xyz_bounds(cpu, 8192, 0.02f, 0.98f);
    const auto b_gpu = compute_sampled_xyz_bounds(gpu, 8192, 0.02f, 0.98f);
    ASSERT_TRUE(b_cpu.valid);
    ASSERT_TRUE(b_gpu.valid);
    EXPECT_EQ(b_gpu.valid_count, b_cpu.valid_count);
    for (int c = 0; c < 3; ++c) {
        EXPECT_NEAR(b_gpu.q_low[c], b_cpu.q_low[c], 1e-4f);
        EXPECT_NEAR(b_gpu.q_high[c], b_cpu.q_high[c], 1e-4f);
    }

    const std::array<float, 3> qs{0.03f, 0.5f, 0.96f};
    const std::array<float, 3> axis{0.2f, 0.9f, -0.3872983f};
    const auto pq_cpu = compute_projected_quantiles(cpu, axis, 4096, qs);
    const auto pq_gpu = compute_projected_quantiles(gpu, axis, 4096, qs);
    ASSERT_TRUE(pq_cpu.valid);
    ASSERT_TRUE(pq_gpu.valid);
    EXPECT_EQ(pq_gpu.valid_count, pq_cpu.valid_count);
    ASSERT_EQ(pq_gpu.values.size(), qs.size());
    for (size_t i = 0; i < qs.size(); ++i) {
        EXPECT_NEAR(pq_gpu.values[i], pq_cpu.values[i], 1e-4f);
    }
}

TEST(TensorSpatialOps, VoxelOccupancyCompactionErosionAndPackedBitmaskParity) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA unavailable";

    // 1. TensorVoxelOccupancy CUDA vs CPU parity (radius 0 and radius 1, incremental insert)
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    std::vector<float> p1(3000 * 3), p2(1000 * 3), q(4000 * 3);
    for (float& v : p1)
        v = dist(rng);
    for (float& v : p2)
        v = dist(rng);
    for (float& v : q)
        v = dist(rng);
    // Guarantee exact hits & 1-neighbor hits
    q[0] = p1[0];
    q[1] = p1[1];
    q[2] = p1[2];
    q[3] = p2[0] + 0.1f;
    q[4] = p2[1];
    q[5] = p2[2];
    q[6] = std::numeric_limits<float>::quiet_NaN();

    TensorVoxelOccupancy occ_cpu, occ_gpu;
    occ_cpu.reset(4000, 10.0f, Device::CPU);
    occ_gpu.reset(4000, 10.0f, Device::CUDA);
    occ_cpu.insert_points(Tensor::from_vector(p1, {3000, 3}, Device::CPU));
    occ_cpu.insert_points(Tensor::from_vector(p2, {1000, 3}, Device::CPU));
    occ_gpu.insert_points(Tensor::from_vector(p1, {3000, 3}, Device::CUDA));
    occ_gpu.insert_points(Tensor::from_vector(p2, {1000, 3}, Device::CUDA));

    for (int rad : {0, 1}) {
        const auto m_cpu = occ_cpu.query_occupied(Tensor::from_vector(q, {4000, 3}, Device::CPU), rad);
        const auto m_gpu = occ_gpu.query_occupied(Tensor::from_vector(q, {4000, 3}, Device::CUDA), rad).to(Device::CPU);
        ASSERT_EQ(m_cpu.numel(), 4000u);
        ASSERT_EQ(m_gpu.numel(), 4000u);
        EXPECT_EQ(std::memcmp(m_cpu.data_ptr(), m_gpu.data_ptr(), 4000u), 0) << "radius=" << rad;
        EXPECT_NE(m_gpu.ptr<uint8_t>()[0], 0);
        if (rad == 1)
            EXPECT_NE(m_gpu.ptr<uint8_t>()[1], 0);
        EXPECT_EQ(m_gpu.ptr<uint8_t>()[2], 0); // NaN must never match
    }

    // 2. compact_rows_by_mask + compact_rows_multi_by_mask (including all-false and all-true)
    const auto rows_a = Tensor::from_vector(p1, {3000, 3}, Device::CPU);
    std::vector<int32_t> row_ids(3000);
    std::vector<uint8_t> mask_alt(3000), mask_zero(3000, 0);
    for (size_t i = 0; i < 3000; ++i) {
        row_ids[i] = int32_t(i * 3 + 1);
        mask_alt[i] = (i % 3 == 0) ? 1 : 0;
    }
    const auto rows_b = Tensor::from_vector(row_ids, {3000}, Device::CPU);
    const auto mask_c = makeU8Tensor(mask_alt, {3000}, Device::CPU).to(DataType::Bool);
    const auto mask_g = mask_c.to(Device::CUDA);
    const std::array<Tensor, 2> ins_c{rows_a, rows_b};
    const std::array<Tensor, 2> ins_g{rows_a.to(Device::CUDA), rows_b.to(Device::CUDA)};
    const auto out_c = compact_rows_multi_by_mask(ins_c, mask_c);
    const auto out_g = compact_rows_multi_by_mask(ins_g, mask_g);
    ASSERT_EQ(out_c.size(), 2u);
    ASSERT_EQ(out_g.size(), 2u);
    EXPECT_EQ(out_g[0].shape(), out_c[0].shape());
    EXPECT_EQ(out_g[1].shape(), out_c[1].shape());
    EXPECT_EQ(std::memcmp(out_g[0].to(Device::CPU).data_ptr(), out_c[0].data_ptr(), out_c[0].bytes()), 0);
    EXPECT_EQ(std::memcmp(out_g[1].to(Device::CPU).data_ptr(), out_c[1].data_ptr(), out_c[1].bytes()), 0);

    const auto empty_comp = compact_rows_by_mask(
        ins_g[0], makeU8Tensor(mask_zero, {3000}, Device::CUDA).to(DataType::Bool));
    EXPECT_EQ(empty_comp.shape()[0], 0u);
    EXPECT_EQ(empty_comp.shape()[1], 3u);

    // 3. erode_binary_mask_u8 CUDA vs CPU exact parity
    constexpr int H = 97, W = 131;
    std::vector<uint8_t> img(size_t(H) * size_t(W), 255);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            if ((x - 40) * (x - 40) + (y - 30) * (y - 30) < 100 || (x == 90 && y == 60))
                img[size_t(y) * W + x] = 0;
    const auto m_src_c = makeU8Tensor(img, {size_t(H), size_t(W)}, Device::CPU);
    const auto m_src_g = m_src_c.to(Device::CUDA);
    for (int r : {0, 1, 4}) {
        const auto ec = erode_binary_mask_u8(m_src_c, r);
        const auto eg = erode_binary_mask_u8(m_src_g, r).to(Device::CPU);
        ASSERT_EQ(ec.shape(), eg.shape());
        EXPECT_EQ(std::memcmp(ec.data_ptr(), eg.data_ptr(), ec.bytes()), 0) << "erode radius=" << r;
    }

    // 4. apply_packed_bitmask_footprint_u8_ CUDA vs CPU exact parity
    constexpr int side = 64;
    const size_t bit_bytes = (side * side + 7) / 8;
    std::vector<uint8_t> bits_a(bit_bytes, 0), bits_b(bit_bytes, 0);
    bits_a[10] = 0x5A;
    bits_a[200] = 0xFF;
    bits_b[10] = 0x05;
    bits_b[400] = 0xC3;
    auto dst_c = Tensor::full({size_t(H), size_t(W)}, 255.0f, Device::CPU, DataType::UInt8);
    auto dst_g = dst_c.to(Device::CUDA);
    const auto ba_c = makeU8Tensor(bits_a, {bit_bytes}, Device::CPU);
    const auto bb_c = makeU8Tensor(bits_b, {bit_bytes}, Device::CPU);
    apply_packed_bitmask_footprint_u8_(dst_c, ba_c, bb_c, side);
    apply_packed_bitmask_footprint_u8_(dst_g, ba_c.to(Device::CUDA), bb_c.to(Device::CUDA), side);
    const auto dst_g_cpu = dst_g.to(Device::CPU);
    EXPECT_EQ(std::memcmp(dst_c.data_ptr(), dst_g_cpu.data_ptr(), dst_c.bytes()), 0);
    // 5. Cross-stream lifetime safety for compact_rows_multi_by_mask and erode_binary_mask_u8
    {
        cudaStream_t s1 = nullptr, s2 = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), cudaSuccess);
        ASSERT_EQ(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking), cudaSuccess);
        const auto eroded_ref = erode_binary_mask_u8(m_src_c, 2);
        {
            lfs::core::CUDAStreamGuard g1(s1);
            auto pts_s1 = Tensor::from_vector(p1, {3000, 3}, Device::CUDA);
            auto mask_s1 = makeU8Tensor(mask_alt, {3000}, Device::CUDA).to(DataType::Bool);
            auto img_s1 = makeU8Tensor(img, {size_t(H), size_t(W)}, Device::CUDA);
            auto eroded_s2 = erode_binary_mask_u8(img_s1, 2, s2);
            const std::array<Tensor, 1> planes_s1{pts_s1};
            auto compacted_s2 = compact_rows_multi_by_mask(planes_s1, mask_s1, s2);
            ASSERT_EQ(cudaStreamSynchronize(s2), cudaSuccess);
            const auto eroded_s2_cpu = eroded_s2.to(Device::CPU).contiguous();
            EXPECT_EQ(std::memcmp(eroded_ref.data_ptr(), eroded_s2_cpu.data_ptr(), eroded_ref.bytes()), 0);
            ASSERT_EQ(compacted_s2.size(), 1u);
            EXPECT_EQ(compacted_s2[0].shape()[0], out_c[0].shape()[0]);
            EXPECT_EQ(std::memcmp(compacted_s2[0].to(Device::CPU).data_ptr(), out_c[0].data_ptr(), out_c[0].bytes()),
                      0);
        }
        EXPECT_EQ(cudaStreamSynchronize(s1), cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(s2), cudaSuccess);
        CudaMemoryPool::instance().release_stream(s1);
        CudaMemoryPool::instance().release_stream(s2);
        EXPECT_EQ(cudaStreamDestroy(s1), cudaSuccess);
        EXPECT_EQ(cudaStreamDestroy(s2), cudaSuccess);
    }
}

TEST(GpuBlockPcgCuda, MatchesEigenLdltWithAndWithoutIntrinsicsAndRejectsIndefinite) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA unavailable";

    auto build_and_verify = [](const int n_var, const int intr_dim, GpuBlockPcgWorkspace& ws) {
        std::mt19937 rng(99 + n_var + intr_dim);
        std::uniform_real_distribution<double> u(-0.3, 0.3);

        // Build symmetric positive-definite block-6x6 graph (tridiagonal + loop edges)
        std::vector<std::pair<int, int>> edges;
        for (int i = 0; i < n_var; ++i)
            edges.emplace_back(i, i);
        for (int i = 0; i + 1 < n_var; ++i)
            edges.emplace_back(i, i + 1);
        for (int i = 0; i + 10 < n_var; i += 7)
            edges.emplace_back(i, i + 10);

        std::vector<Eigen::Matrix<double, 6, 6>> blocks(edges.size());
        Eigen::MatrixXd A_full = Eigen::MatrixXd::Zero(6 * n_var + intr_dim, 6 * n_var + intr_dim);

        for (size_t bi = 0; bi < edges.size(); ++bi) {
            const auto [va, vb] = edges[bi];
            if (va == vb) {
                Eigen::Matrix<double, 6, 6> M;
                for (int r = 0; r < 6; ++r)
                    for (int c = 0; c < 6; ++c)
                        M(r, c) = u(rng);
                blocks[bi] = M.transpose() * M + 10.0 * Eigen::Matrix<double, 6, 6>::Identity();
                A_full.block<6, 6>(6 * va, 6 * va) = blocks[bi];
            } else {
                Eigen::Matrix<double, 6, 6> M;
                for (int r = 0; r < 6; ++r)
                    for (int c = 0; c < 6; ++c)
                        M(r, c) = u(rng) * 0.25;
                blocks[bi] = M;
                A_full.block<6, 6>(6 * va, 6 * vb) = M;
                A_full.block<6, 6>(6 * vb, 6 * va) = M.transpose();
            }
        }

        // Build CSR
        std::vector<int32_t> counts(n_var, 0);
        for (const auto [va, vb] : edges) {
            ++counts[va];
            if (va != vb)
                ++counts[vb];
        }
        std::vector<int32_t> row_ptr(n_var + 1, 0);
        for (int i = 0; i < n_var; ++i)
            row_ptr[i + 1] = row_ptr[i] + counts[i];
        const size_t nnz = static_cast<size_t>(row_ptr[n_var]);
        std::vector<int32_t> col_idx(nnz);
        std::vector<int32_t> blk_idx(nnz);
        std::vector<uint8_t> blk_trans(nnz);
        auto pos = row_ptr;
        for (size_t bi = 0; bi < edges.size(); ++bi) {
            const auto [va, vb] = edges[bi];
            const int32_t pa = pos[va]++;
            col_idx[pa] = vb;
            blk_idx[pa] = int32_t(bi);
            blk_trans[pa] = 0;
            if (va != vb) {
                const int32_t pb = pos[vb]++;
                col_idx[pb] = va;
                blk_idx[pb] = int32_t(bi);
                blk_trans[pb] = 1;
            }
        }

        std::vector<Eigen::Matrix<double, 6, 6>> precond(n_var);
        const Eigen::Matrix<double, 6, 6> I6 = Eigen::Matrix<double, 6, 6>::Identity();
        for (int i = 0; i < n_var; ++i)
            precond[i] = blocks[i].llt().solve(I6);

        Eigen::MatrixXd S_ci, S_ii, intr_pre;
        Eigen::VectorXd rhs_c(6 * n_var), rhs_i(intr_dim);
        for (int i = 0; i < 6 * n_var; ++i)
            rhs_c[i] = u(rng) * 5.0;
        if (intr_dim > 0) {
            S_ci = Eigen::MatrixXd(6 * n_var, intr_dim);
            for (int r = 0; r < 6 * n_var; ++r)
                for (int c = 0; c < intr_dim; ++c)
                    S_ci(r, c) = u(rng) * 0.05;
            Eigen::MatrixXd K(intr_dim, intr_dim);
            for (int r = 0; r < intr_dim; ++r)
                for (int c = 0; c < intr_dim; ++c)
                    K(r, c) = u(rng);
            S_ii = K.transpose() * K + 20.0 * Eigen::MatrixXd::Identity(intr_dim, intr_dim);
            intr_pre = S_ii.llt().solve(Eigen::MatrixXd::Identity(intr_dim, intr_dim));
            for (int i = 0; i < intr_dim; ++i)
                rhs_i[i] = u(rng) * 5.0;
            A_full.topRightCorner(6 * n_var, intr_dim) = S_ci;
            A_full.bottomLeftCorner(intr_dim, 6 * n_var) = S_ci.transpose();
            A_full.bottomRightCorner(intr_dim, intr_dim) = S_ii;
        }

        Eigen::VectorXd rhs_full(6 * n_var + intr_dim);
        rhs_full.head(6 * n_var) = rhs_c;
        if (intr_dim > 0)
            rhs_full.tail(intr_dim) = rhs_i;
        const Eigen::VectorXd x_exact = A_full.ldlt().solve(rhs_full);

        Eigen::VectorXd out_c = Eigen::VectorXd::Zero(6 * n_var);
        Eigen::VectorXd out_i = Eigen::VectorXd::Zero(intr_dim);
        const double rhs_norm = rhs_full.norm();
        const auto res = solveBlock6x6PcgCuda(
            ws, n_var, intr_dim,
            row_ptr.data(), col_idx.data(), blk_idx.data(), blk_trans.data(), col_idx.size(),
            blocks.front().data(), blocks.size(), precond.front().data(), rhs_c.data(),
            intr_dim > 0 ? S_ci.data() : nullptr,
            intr_dim > 0 ? S_ii.data() : nullptr,
            intr_dim > 0 ? intr_pre.data() : nullptr,
            intr_dim > 0 ? rhs_i.data() : nullptr,
            rhs_norm, 1e-4 * rhs_norm, 300, {},
            out_c.data(), intr_dim > 0 ? out_i.data() : nullptr,
            /*min_gpu_n_var=*/16);

        ASSERT_TRUE(res.used_gpu);
        EXPECT_FALSE(res.reject_indefinite);
        EXPECT_TRUE(res.converged);
        EXPECT_GT(res.iterations, 0);

        Eigen::VectorXd x_gpu(6 * n_var + intr_dim);
        x_gpu.head(6 * n_var) = out_c;
        if (intr_dim > 0)
            x_gpu.tail(intr_dim) = out_i;
        const double rel_err = (x_gpu - x_exact).norm() / std::max(1e-12, x_exact.norm());
        EXPECT_LT(rel_err, 5e-2);
    };

    GpuBlockPcgWorkspace ws;
    build_and_verify(80, 0, ws);
    build_and_verify(80, 0, ws); // exercises workspace reuse
    build_and_verify(72, 5, ws);

    // Large-magnitude (> 1e18) SPD system exercises transparent FP64 fallback cleanly
    {
        const int n_var = 24;
        std::vector<int32_t> row_ptr(n_var + 1);
        std::vector<int32_t> col_idx(n_var), blk_idx(n_var);
        std::vector<uint8_t> blk_trans(n_var, 0);
        constexpr double kScale = 1e20;
        std::vector<Eigen::Matrix<double, 6, 6>> blocks(n_var, kScale * Eigen::Matrix<double, 6, 6>::Identity());
        std::vector<Eigen::Matrix<double, 6, 6>> precond(n_var, (1.0 / kScale) * Eigen::Matrix<double, 6, 6>::Identity());
        for (int i = 0; i < n_var; ++i) {
            row_ptr[i] = i;
            col_idx[i] = i;
            blk_idx[i] = i;
        }
        row_ptr[n_var] = n_var;
        Eigen::VectorXd rhs = Eigen::VectorXd::Ones(6 * n_var) * kScale;
        Eigen::VectorXd out = Eigen::VectorXd::Zero(6 * n_var);
        const auto res = solveBlock6x6PcgCuda(
            ws, n_var, 0,
            row_ptr.data(), col_idx.data(), blk_idx.data(), blk_trans.data(), col_idx.size(),
            blocks.front().data(), blocks.size(), precond.front().data(), rhs.data(),
            nullptr, nullptr, nullptr, nullptr, rhs.norm(), 1e-4 * rhs.norm(), 100, {},
            out.data(), nullptr, /*min_gpu_n_var=*/8);
        ASSERT_TRUE(res.used_gpu);
        EXPECT_FALSE(res.reject_indefinite);
        EXPECT_TRUE(res.converged);
        const Eigen::VectorXd expected = Eigen::VectorXd::Ones(6 * n_var);
        EXPECT_LT((out - expected).norm() / expected.norm(), 1e-4);
    }

    // Ill-conditioned coupled SPD system (wide diagonal scale spread)
    {
        const int n_var = 32;
        std::vector<std::pair<int, int>> edges;
        for (int i = 0; i < n_var; ++i)
            edges.emplace_back(i, i);
        for (int i = 0; i + 1 < n_var; ++i)
            edges.emplace_back(i, i + 1);
        std::vector<Eigen::Matrix<double, 6, 6>> blocks(edges.size());
        Eigen::MatrixXd A_full = Eigen::MatrixXd::Zero(6 * n_var, 6 * n_var);
        for (size_t bi = 0; bi < edges.size(); ++bi) {
            const auto [va, vb] = edges[bi];
            if (va == vb) {
                Eigen::Matrix<double, 6, 6> D = Eigen::Matrix<double, 6, 6>::Zero();
                for (int k = 0; k < 6; ++k)
                    D(k, k) = std::pow(10.0, double(k)) * (1.0 + 0.5 * double(va % 5));
                blocks[bi] = D;
                A_full.block<6, 6>(6 * va, 6 * va) = D;
            } else {
                Eigen::Matrix<double, 6, 6> C = Eigen::Matrix<double, 6, 6>::Zero();
                for (int k = 0; k < 6; ++k)
                    C(k, k) = -0.25 * std::pow(10.0, double(k));
                blocks[bi] = C;
                A_full.block<6, 6>(6 * va, 6 * vb) = C;
                A_full.block<6, 6>(6 * vb, 6 * va) = C.transpose();
            }
        }
        std::vector<int32_t> counts(n_var, 0);
        for (const auto [va, vb] : edges) {
            ++counts[va];
            if (va != vb)
                ++counts[vb];
        }
        std::vector<int32_t> row_ptr(n_var + 1, 0);
        for (int i = 0; i < n_var; ++i)
            row_ptr[i + 1] = row_ptr[i] + counts[i];
        const size_t nnz = static_cast<size_t>(row_ptr[n_var]);
        std::vector<int32_t> col_idx(nnz);
        std::vector<int32_t> blk_idx(nnz);
        std::vector<uint8_t> blk_trans(nnz);
        auto pos = row_ptr;
        for (size_t bi = 0; bi < edges.size(); ++bi) {
            const auto [va, vb] = edges[bi];
            const int32_t pa = pos[va]++;
            col_idx[pa] = vb;
            blk_idx[pa] = int32_t(bi);
            blk_trans[pa] = 0;
            if (va != vb) {
                const int32_t pb = pos[vb]++;
                col_idx[pb] = va;
                blk_idx[pb] = int32_t(bi);
                blk_trans[pb] = 1;
            }
        }
        std::vector<Eigen::Matrix<double, 6, 6>> precond(n_var);
        const Eigen::Matrix<double, 6, 6> I6 = Eigen::Matrix<double, 6, 6>::Identity();
        for (int i = 0; i < n_var; ++i)
            precond[i] = blocks[i].llt().solve(I6);
        Eigen::VectorXd rhs = Eigen::VectorXd::LinSpaced(6 * n_var, -10.0, 10.0);
        const Eigen::VectorXd x_exact = A_full.ldlt().solve(rhs);
        Eigen::VectorXd out = Eigen::VectorXd::Zero(6 * n_var);
        const auto res = solveBlock6x6PcgCuda(
            ws, n_var, 0,
            row_ptr.data(), col_idx.data(), blk_idx.data(), blk_trans.data(), col_idx.size(),
            blocks.front().data(), blocks.size(), precond.front().data(), rhs.data(),
            nullptr, nullptr, nullptr, nullptr, rhs.norm(), 1e-4 * rhs.norm(), 300, {},
            out.data(), nullptr, /*min_gpu_n_var=*/8);
        ASSERT_TRUE(res.used_gpu);
        EXPECT_FALSE(res.reject_indefinite);
        EXPECT_TRUE(res.converged);
        EXPECT_LT((out - x_exact).norm() / std::max(1e-12, x_exact.norm()), 1e-2);
    }

    // Indefinite matrix rejection
    {
        const int n_var = 16;
        std::vector<int32_t> row_ptr(n_var + 1);
        std::vector<int32_t> col_idx(n_var), blk_idx(n_var);
        std::vector<uint8_t> blk_trans(n_var, 0);
        std::vector<Eigen::Matrix<double, 6, 6>> blocks(n_var, -Eigen::Matrix<double, 6, 6>::Identity());
        std::vector<Eigen::Matrix<double, 6, 6>> precond(n_var, Eigen::Matrix<double, 6, 6>::Identity());
        for (int i = 0; i < n_var; ++i) {
            row_ptr[i] = i;
            col_idx[i] = i;
            blk_idx[i] = i;
        }
        row_ptr[n_var] = n_var;
        Eigen::VectorXd rhs = Eigen::VectorXd::Ones(6 * n_var);
        Eigen::VectorXd out = Eigen::VectorXd::Zero(6 * n_var);
        const auto res = solveBlock6x6PcgCuda(
            ws, n_var, 0,
            row_ptr.data(), col_idx.data(), blk_idx.data(), blk_trans.data(), col_idx.size(),
            blocks.front().data(), blocks.size(), precond.front().data(), rhs.data(),
            nullptr, nullptr, nullptr, nullptr, rhs.norm(), 1e-3 * rhs.norm(), 100, {},
            out.data(), nullptr, /*min_gpu_n_var=*/8);
        ASSERT_TRUE(res.used_gpu);
        EXPECT_TRUE(res.reject_indefinite);
    }
}

TEST(RigVisibilityCuda, MatchesCpuVisibilityBitForBit) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA unavailable";

    std::mt19937 rng(2026);
    std::uniform_real_distribution<double> u_xy(-4.0, 4.0);
    std::uniform_real_distribution<double> u_z(0.5, 15.0);

    std::vector<rig::MapPoint> map_pts;
    std::vector<double> xyz_d;
    std::vector<uint32_t> ids;
    constexpr size_t kNumPts = 8000;
    map_pts.reserve(kNumPts);
    xyz_d.reserve(kNumPts * 3);
    ids.reserve(kNumPts);
    for (size_t i = 0; i < kNumPts; ++i) {
        rig::MapPoint mp;
        mp.id = i + 1;
        mp.position = Eigen::Vector3d(u_xy(rng), u_xy(rng), u_z(rng));
        map_pts.push_back(mp);
        xyz_d.push_back(mp.position.x());
        xyz_d.push_back(mp.position.y());
        xyz_d.push_back(mp.position.z());
        ids.push_back(uint32_t(mp.id));
    }
    // Add a behind-camera point and an exact-pixel foreground occluder
    rig::MapPoint behind;
    behind.id = kNumPts + 1;
    behind.position = Eigen::Vector3d(0.0, 0.0, -3.0);
    map_pts.push_back(behind);
    xyz_d.insert(xyz_d.end(), {0.0, 0.0, -3.0});
    ids.push_back(uint32_t(behind.id));

    rig::MapPoint occluder_pt;
    occluder_pt.id = kNumPts + 2;
    occluder_pt.position = Eigen::Vector3d(0.0, 0.0, 2.0);
    map_pts.push_back(occluder_pt);
    xyz_d.insert(xyz_d.end(), {0.0, 0.0, 2.0});
    ids.push_back(uint32_t(occluder_pt.id));

    std::vector<CameraSample> cams(4);
    std::vector<RigVisibilityViewParam> gpu_views(4);
    for (int vi = 0; vi < 4; ++vi) {
        CameraSample& c = cams[vi];
        c.image_width = 256;
        c.image_height = 256;
        c.fx = c.fy = 128.0;
        c.cx = c.cy = 127.5;
        c.center = glm::dvec3(0.3 * vi, -0.2 * vi, 0.0);
        c.rotation = glm::dmat3(1.0);
        gpu_views[vi] = {
            c.rotation[0][0], c.rotation[0][1], c.rotation[0][2],
            c.rotation[1][0], c.rotation[1][1], c.rotation[1][2],
            c.rotation[2][0], c.rotation[2][1], c.rotation[2][2],
            c.center.x, c.center.y, c.center.z,
            c.fx, c.fy, c.cx, c.cy,
            c.image_width, c.image_height};
    }

    std::vector<RigOcclusionQuery> queries;
    std::vector<uint8_t> expected;
    for (int vi = 0; vi < 4; ++vi) {
        const auto cpu_vis = rigDepthProjectionVisibility(cams[vi], map_pts);
        const auto Rt = glm::transpose(cams[vi].rotation);
        // Query a mix of map points + intentionally occluded far point directly behind occluder_pt
        std::vector<glm::dvec3> test_worlds{{0.0, 0.0, 6.0}, {0.0, 0.0, 2.1}, {0.0, 0.0, 2.5}};
        for (size_t i = 0; i < 400; ++i)
            test_worlds.emplace_back(map_pts[i * 19].position.x(), map_pts[i * 19].position.y(),
                                     map_pts[i * 19].position.z() + 1.5);
        for (const auto& w : test_worlds) {
            const auto opt = Rt * (w - cams[vi].center);
            if (!(opt.z > 0.0))
                continue;
            const double u = cams[vi].fx * opt.x / opt.z + cams[vi].cx;
            const double v = cams[vi].fy * opt.y / opt.z + cams[vi].cy;
            if (u < 2 || v < 2 || u >= cams[vi].image_width - 2 || v >= cams[vi].image_height - 2)
                continue;
            const uint32_t px = uint32_t(size_t(std::lround(v)) * size_t(cams[vi].image_width) + size_t(std::lround(u)));
            queries.push_back({uint32_t(vi), px, float(opt.z * 0.9)});
            expected.push_back(cpu_vis.occluder(w).has_value() ? uint8_t{1} : uint8_t{0});
        }
    }

    std::vector<uint8_t> got;
    ASSERT_TRUE(evaluateRigOcclusionBatchCuda(xyz_d, ids, gpu_views, queries, got));
    ASSERT_EQ(got.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(got[i], expected[i]) << "Occlusion mismatch at query " << i;
    }
    // Check that the point at (0,0,6) behind (0,0,2) in view 0 was indeed occluded
    EXPECT_EQ(got[0], 1);

    // Oversized single view must fall back cleanly (returns false)
    RigVisibilityViewParam huge = gpu_views[0];
    huge.width = 8192;
    huge.height = 8192;
    const std::array<RigVisibilityViewParam, 1> huge_views{huge};
    const std::array<RigOcclusionQuery, 1> huge_q{{0, 0, 1.0f}};
    EXPECT_FALSE(evaluateRigOcclusionBatchCuda(xyz_d, ids, huge_views, huge_q, got));
}

TEST(SlamThroughputTracker, TracksRatesPauseResumeStageItemsAndKeptMediaCursor) {
    struct Seg {
        double start = 0.0;
        double end = 0.0;
    };
    const std::vector<Seg> segs{{10.0, 20.0}, {30.0, 45.0}};
    EXPECT_DOUBLE_EQ(KeptMediaCursor::duration(segs), 25.0);
    KeptMediaCursor cursor;
    EXPECT_DOUBLE_EQ(cursor.advance(segs, 5.0), 0.0);
    EXPECT_DOUBLE_EQ(cursor.advance(segs, 15.0), 5.0);
    EXPECT_DOUBLE_EQ(cursor.advance(segs, 25.0), 5.0); // crossed end of seg 0 at 20.0
    EXPECT_DOUBLE_EQ(cursor.advance(segs, 40.0), 10.0);
    EXPECT_DOUBLE_EQ(cursor.advance(segs, 50.0), 5.0);

    ThroughputTracker tracker;
    tracker.onStart(30.0, 100.0);
    std::this_thread::sleep_for(std::chrono::milliseconds(270));
    tracker.onFrameProcessed(1.0, 30);
    const auto s1 = tracker.snapshot();
    EXPECT_EQ(s1.processed_frames, 30u);
    EXPECT_NEAR(s1.media_advanced_sec, 1.0, 1e-6);
    EXPECT_GT(s1.fps, 10.0);
    EXPECT_GT(s1.realtime_factor, 0.5);

    tracker.onPause();
    const double elapsed_at_pause = tracker.snapshot().active_elapsed_sec;
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    EXPECT_NEAR(tracker.snapshot().active_elapsed_sec, elapsed_at_pause, 1e-6);
    EXPECT_DOUBLE_EQ(tracker.snapshot().fps, 0.0);

    tracker.onResume();
    tracker.onStageChange(2);
    tracker.setRateUnit("views");
    tracker.onStageItems(0, 100);
    std::this_thread::sleep_for(std::chrono::milliseconds(270));
    tracker.onStageItems(20, 100);
    const auto s2 = tracker.snapshot();
    EXPECT_EQ(s2.rate_unit, "views");
    EXPECT_GT(s2.fps, 10.0);
    EXPECT_DOUBLE_EQ(s2.realtime_factor, 0.0);

    tracker.onFinish();
    const auto s3 = tracker.snapshot();
    EXPECT_DOUBLE_EQ(s3.fps, 0.0);
    EXPECT_GT(s3.avg_fps, 0.0);

    // SparsePointBuffer::find O(1) lookup consistency across insert/update/remove
    rig::SparsePointBuffer buf;
    rig::MapPoint p1, p2, p3;
    p1.id = 10;
    p1.position = Eigen::Vector3d(1, 2, 3);
    p2.id = 20;
    p2.position = Eigen::Vector3d(4, 5, 6);
    p3.id = 30;
    p3.position = Eigen::Vector3d(7, 8, 9);
    ASSERT_TRUE(buf.apply({p1, p2, p3}, {}, true));
    ASSERT_NE(buf.find(20), nullptr);
    EXPECT_EQ(buf.find(20)->position, Eigen::Vector3d(4, 5, 6));
    ASSERT_TRUE(buf.apply({}, {20}, false));
    EXPECT_EQ(buf.find(20), nullptr);
    ASSERT_NE(buf.find(30), nullptr);
    EXPECT_EQ(buf.find(30)->position, Eigen::Vector3d(7, 8, 9));
}

TEST(TensorPerfHardeningCpu, ReserveShallowCopyIsolationZeroWidthAndVoxelOverflow) {
    // Runs even on CPU-only machines (not gated on CUDA availability).
    {
        auto cpu_base = Tensor::zeros({4}, Device::CPU);
        auto cpu_view = cpu_base.slice(0, 0, 4);
        const void* const view_ptr = cpu_view.data_ptr();
        cpu_view.reserve(0);
        EXPECT_TRUE(cpu_view.is_view());
        EXPECT_EQ(cpu_view.data_ptr(), view_ptr);

        auto cpu_view_alias = cpu_view;
        cpu_view.reserve(8);
        EXPECT_FALSE(cpu_view.is_view());
        EXPECT_EQ(cpu_view.capacity(), 8u);
        EXPECT_EQ(cpu_view_alias.capacity(), 0u);
        EXPECT_THROW(cpu_view_alias.append_zeros(4), std::runtime_error);

        // Shallow copy of a base tensor also stays isolated when base reallocates.
        auto base_alias = cpu_base;
        cpu_base.reserve(10);
        EXPECT_EQ(cpu_base.capacity(), 10u);
        EXPECT_EQ(base_alias.capacity(), 0u);
        EXPECT_THROW(base_alias.append_zeros(2), std::runtime_error);

        // Zero-width row reserve isolates shallow alias state too.
        auto zw_base = Tensor::zeros({4, 0}, Device::CPU);
        auto zw_alias = zw_base;
        zw_base.reserve(8);
        EXPECT_EQ(zw_base.capacity(), 8u);
        EXPECT_EQ(zw_alias.capacity(), 0u);
    }

    // CPU max-capacity saturation & overflow reporting.
    constexpr size_t kOverflowPts = 4200;
    std::vector<float> dense_distinct(kOverflowPts * 3);
    for (size_t i = 0; i < kOverflowPts; ++i) {
        dense_distinct[3 * i + 0] = float(i % 200) + 0.25f;
        dense_distinct[3 * i + 1] = float(i / 200) + 0.25f;
        dense_distinct[3 * i + 2] = 0.25f;
    }
    auto overflow_cpu = Tensor::from_vector(dense_distinct, {kOverflowPts, 3}, Device::CPU);
    TensorVoxelOccupancy cpu_ovf;
    cpu_ovf.reset(100, 1.0f, Device::CPU, nullptr, /*max_capacity=*/4096);
    cpu_ovf.insert_points(overflow_cpu);
    EXPECT_EQ(cpu_ovf.capacity(), 4096u);
    EXPECT_TRUE(cpu_ovf.had_overflow());
}

TEST(TensorPerfHardening, MixedStreamCompactionOffsetReserveAndVoxelCollisions) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA unavailable";

    // 1. P1-05, sibling-view preservation, reserve(0) identity, & shallow-copy capacity isolation:
    // reserve() on an offset slice view must not corrupt in-place cat(), must not invalidate
    // sibling views, reserve(0) must preserve storage/view identity, and detaching storage must
    // also detach TensorState so shallow aliases cannot observe expanded capacity on old backing.
    {
        auto base = Tensor::from_vector(std::vector<float>{0.f, 1.f, 2.f, 3.f, 4.f, 5.f}, {6}, Device::CUDA);
        auto sibling = base.slice(0, 0, 2); // [0, 1]
        auto slice = base.slice(0, 2, 6);   // [2, 3, 4, 5]
        const void* const slice_ptr_before = slice.data_ptr();
        ASSERT_TRUE(slice.is_view());
        slice.reserve(0); // must remain a no-op
        EXPECT_TRUE(slice.is_view());
        EXPECT_EQ(slice.data_ptr(), slice_ptr_before);

        auto shallow_view_alias = slice;
        slice.reserve(8);
        EXPECT_FALSE(slice.is_view());
        EXPECT_EQ(slice.capacity(), 8u);
        // Shallow alias of the old view must retain old backing & zero capacity (append_zeros throws).
        EXPECT_TRUE(shallow_view_alias.is_view());
        EXPECT_EQ(shallow_view_alias.data_ptr(), slice_ptr_before);
        EXPECT_EQ(shallow_view_alias.capacity(), 0u);
        EXPECT_THROW(shallow_view_alias.append_zeros(4), std::runtime_error);

        auto empty = Tensor::empty({0}, Device::CUDA, DataType::Float32);
        auto combined = Tensor::cat({slice, empty}, 0);
        const auto vals = combined.to_vector();
        ASSERT_EQ(vals.size(), 4u);
        EXPECT_FLOAT_EQ(vals[0], 2.f);
        EXPECT_FLOAT_EQ(vals[1], 3.f);
        EXPECT_FLOAT_EQ(vals[2], 4.f);
        EXPECT_FLOAT_EQ(vals[3], 5.f);
        // Sibling view must still be valid and read the original backing data.
        const auto sib_vals = sibling.to_vector();
        ASSERT_EQ(sib_vals.size(), 2u);
        EXPECT_FLOAT_EQ(sib_vals[0], 0.f);
        EXPECT_FLOAT_EQ(sib_vals[1], 1.f);
    }

    // 2. P0-01 & P0-08: compact_rows_by_mask with default-stream data + nonblocking-stream mask,
    // and cross-stream view write read back via base.to_vector() without manual stream sync.
    cudaStream_t s_a = nullptr, s_b = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&s_a, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&s_b, cudaStreamNonBlocking), cudaSuccess);
    {
        constexpr size_t kN = 4096;
        std::vector<float> host_data(kN);
        std::vector<uint8_t> host_mask(kN, 0);
        size_t expected_keep = 0;
        for (size_t i = 0; i < kN; ++i) {
            host_data[i] = float(i);
            if ((i % 3) == 0) {
                host_mask[i] = 1;
                ++expected_keep;
            }
        }
        auto d_data = Tensor::from_vector(host_data, {kN}, Device::CUDA);
        Tensor d_mask;
        {
            CUDAStreamGuard guard(s_b);
            d_mask = Tensor::empty({kN}, Device::CUDA, DataType::UInt8);
            ASSERT_EQ(cudaMemcpyAsync(d_mask.data_ptr(), host_mask.data(), kN, cudaMemcpyHostToDevice, s_b),
                      cudaSuccess);
        }
        auto compacted = compact_rows_by_mask(d_data, d_mask);
        const auto out = compacted.to_vector();
        ASSERT_EQ(out.size(), expected_keep);
        for (size_t k = 0; k < expected_keep; ++k) {
            EXPECT_FLOAT_EQ(out[k], float(k * 3));
        }

        // Inherited-stream multi-alias writers with forced in-flight GPU work on s_a:
        // 1. Allocate base on s_a and create two disjoint views (both inherit s_a).
        // 2. Rehome base to s_b; write v2 on s_b (fast, finishes first).
        // 3. Queue substantial GPU busy-work on s_a before writing v1 on its inherited stream s_a
        //    (no set_stream() on v1) so s_a is still outstanding when base.to_vector() runs.
        auto delay_buf = Tensor::zeros({4 * 1024 * 1024}, Device::CUDA, DataType::Float32);
        {
            Tensor base_ab;
            {
                CUDAStreamGuard guard(s_a);
                base_ab = Tensor::zeros({256, 2}, Device::CUDA, DataType::Float32);
            }
            auto v1 = base_ab.slice(0, 16, 64);  // inherits s_a
            auto v2 = base_ab.slice(0, 64, 128); // inherits s_a
            base_ab.set_stream(s_b);
            v2.fill_(5.5f, s_b);
            ASSERT_EQ(cudaStreamSynchronize(s_b), cudaSuccess); // s_b is now idle
            for (int rep = 0; rep < 24; ++rep) {
                delay_buf.fill_(float(rep), s_a);
            }
            v1.fill_(3.25f, s_a); // inherited stream s_a, no stream change on v1
            const auto vec = base_ab.to_vector();
            ASSERT_EQ(vec.size(), 512u);
            EXPECT_FLOAT_EQ(vec[0], 0.0f);
            EXPECT_FLOAT_EQ(vec[32], 3.25f);
            EXPECT_FLOAT_EQ(vec[127], 3.25f);
            EXPECT_FLOAT_EQ(vec[128], 5.5f);
            EXPECT_FLOAT_EQ(vec[255], 5.5f);
            EXPECT_FLOAT_EQ(vec[256], 0.0f);

            // Also verify contiguous reserve() on lazy CUDA storage (>= 8 MiB) synchronizes
            // a pending sibling copy_from on s_a before copying to replacement storage.
            Tensor src_a;
            {
                CUDAStreamGuard guard(s_a);
                src_a = Tensor::full({48, 2}, 9.75f, Device::CUDA, DataType::Float32);
            }
            for (int rep = 0; rep < 24; ++rep) {
                delay_buf.fill_(float(rep), s_a);
            }
            v1.copy_from(src_a);              // runs on v1's inherited stream s_a
            base_ab.reserve(2 * 1024 * 1024); // 16 MiB (> 8 MiB lazy CUDA threshold)
            const auto reserved_vec = base_ab.to_vector();
            ASSERT_EQ(reserved_vec.size(), 512u);
            EXPECT_FLOAT_EQ(reserved_vec[32], 9.75f);
            EXPECT_FLOAT_EQ(reserved_vec[127], 9.75f);
            EXPECT_FLOAT_EQ(reserved_vec[128], 5.5f);

            // Default-stream writer on a view read back via a nonblocking-stream base handle.
            auto def_base = Tensor::zeros({64}, Device::CUDA, DataType::Float32);
            auto def_view = def_base.slice(0, 8, 24);
            def_base.set_stream(s_b);
            def_view.fill_(7.25f, nullptr); // legacy default stream write
            const auto def_vec = def_base.to_vector();
            ASSERT_EQ(def_vec.size(), 64u);
            EXPECT_FLOAT_EQ(def_vec[7], 0.0f);
            EXPECT_FLOAT_EQ(def_vec[8], 7.25f);
            EXPECT_FLOAT_EQ(def_vec[23], 7.25f);
            EXPECT_FLOAT_EQ(def_vec[24], 0.0f);
        }

        // Unstamped from_external_owner() with a pinned async H2D producer on s_a:
        // direct readback, strided transpose readback, and Int32->Float32 converting readback
        // must all establish the external-producer barrier before reading storage.
        {
            constexpr size_t kRows = 8, kCols = 4;
            constexpr size_t kElems = kRows * kCols;
            int32_t* raw_dev = nullptr;
            int32_t* pinned_host = nullptr;
            ASSERT_EQ(cudaMalloc(&raw_dev, kElems * sizeof(int32_t)), cudaSuccess);
            ASSERT_EQ(cudaHostAlloc(&pinned_host, kElems * sizeof(int32_t), cudaHostAllocDefault),
                      cudaSuccess);
            ASSERT_EQ(cudaMemset(raw_dev, 0, kElems * sizeof(int32_t)), cudaSuccess);
            std::shared_ptr<void> ext_owner(raw_dev, [](void* p) {
                if (p)
                    cudaFree(p);
            });
            auto ext = Tensor::from_external_owner(
                raw_dev, {kRows, kCols}, Device::CUDA, DataType::Int32, ext_owner);

            // Direct contiguous readback
            for (size_t i = 0; i < kElems; ++i)
                pinned_host[i] = int32_t(i + 5);
            for (int rep = 0; rep < 24; ++rep) {
                delay_buf.fill_(float(rep), s_a);
            }
            ASSERT_EQ(cudaMemcpyAsync(raw_dev, pinned_host, kElems * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, s_a),
                      cudaSuccess);
            const auto direct = ext.to_vector_int();
            ASSERT_EQ(direct.size(), kElems);
            for (size_t i = 0; i < kElems; ++i) {
                EXPECT_EQ(direct[i], pinned_host[i]);
            }

            // Non-contiguous strided readback (transpose -> contiguous() -> D2H)
            for (size_t i = 0; i < kElems; ++i)
                pinned_host[i] = int32_t(i + 10);
            for (int rep = 0; rep < 24; ++rep) {
                delay_buf.fill_(float(rep), s_a);
            }
            ASSERT_EQ(cudaMemcpyAsync(raw_dev, pinned_host, kElems * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, s_a),
                      cudaSuccess);
            const auto transposed = ext.transpose(0, 1).to_vector_int();
            ASSERT_EQ(transposed.size(), kElems);
            for (size_t r = 0; r < kRows; ++r) {
                for (size_t c = 0; c < kCols; ++c) {
                    EXPECT_EQ(transposed[c * kRows + r], pinned_host[r * kCols + c]);
                }
            }

            // Dtype-converting Int32 -> Float32 to_vector()
            for (size_t i = 0; i < kElems; ++i)
                pinned_host[i] = int32_t(i + 100);
            for (int rep = 0; rep < 24; ++rep) {
                delay_buf.fill_(float(rep), s_a);
            }
            ASSERT_EQ(cudaMemcpyAsync(raw_dev, pinned_host, kElems * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, s_a),
                      cudaSuccess);
            const auto as_f32 = ext.to_vector();
            ASSERT_EQ(as_f32.size(), kElems);
            for (size_t i = 0; i < kElems; ++i) {
                EXPECT_FLOAT_EQ(as_f32[i], float(pinned_host[i]));
            }
            ASSERT_EQ(cudaStreamSynchronize(s_a), cudaSuccess);
            ASSERT_EQ(cudaFreeHost(pinned_host), cudaSuccess);
        }
    }

    // 3. P1-03 & P0-05: 65 distinct keys hashing to bucket 0 in a 4096-slot table must NOT be lost,
    // and cross-stream query followed immediately by reset on stream A must remain ordered.
    {
        auto hash_key = [](uint64_t key) -> uint64_t {
            key ^= key >> 33;
            key *= 0xff51afd7ed558ccdULL;
            key ^= key >> 33;
            key *= 0xc4ceb9fe1a85ec53ULL;
            key ^= key >> 33;
            return key;
        };
        auto pack_key = [](int64_t ix, int64_t iy, int64_t iz) -> uint64_t {
            constexpr int64_t kBias = 1LL << 20;
            constexpr uint64_t kMask = (1ULL << 21) - 1ULL;
            return ((uint64_t(ix + kBias) & kMask) << 42) |
                   ((uint64_t(iy + kBias) & kMask) << 21) |
                   (uint64_t(iz + kBias) & kMask);
        };
        std::vector<float> colliding_xyz;
        for (int x = 0; colliding_xyz.size() < 70 * 3 && x < 400000; ++x) {
            if ((hash_key(pack_key(x, 0, 0)) & 4095ULL) == 0ULL) {
                colliding_xyz.push_back(float(x) + 0.5f);
                colliding_xyz.push_back(0.5f);
                colliding_xyz.push_back(0.5f);
            }
        }
        const size_t n_pts = colliding_xyz.size() / 3;
        ASSERT_GE(n_pts, 65u);
        auto d_pts = Tensor::from_vector(colliding_xyz, {n_pts, 3}, Device::CUDA);

        TensorVoxelOccupancy grid;
        grid.reset(100, 1.0f, Device::CUDA, s_a);
        grid.insert_points(d_pts, s_a);
        EXPECT_FALSE(grid.had_overflow());
        auto occ = grid.query_occupied(d_pts, 0, s_b);
        // Immediately reset on s_a without manually synchronizing s_b (tests P0-05 ordering)
        grid.reset(100, 1.0f, Device::CUDA, s_a);
        const auto occ_host = occ.to_vector_bool();
        ASSERT_EQ(occ_host.size(), n_pts);
        for (size_t i = 0; i < n_pts; ++i) {
            EXPECT_TRUE(occ_host[i]) << "Lost colliding voxel key #" << i;
        }

        // CUDA max-capacity saturation & overflow reporting:
        // Insert 4,200 distinct voxel coordinates into a table capped at 4,096 slots.
        constexpr size_t kOverflowPts = 4200;
        std::vector<float> dense_distinct(kOverflowPts * 3);
        for (size_t i = 0; i < kOverflowPts; ++i) {
            dense_distinct[3 * i + 0] = float(i % 200) + 0.25f;
            dense_distinct[3 * i + 1] = float(i / 200) + 0.25f;
            dense_distinct[3 * i + 2] = 0.25f;
        }
        auto overflow_gpu = Tensor::from_vector(dense_distinct, {kOverflowPts, 3}, Device::CUDA);
        TensorVoxelOccupancy gpu_ovf;
        gpu_ovf.reset(100, 1.0f, Device::CUDA, s_a, /*max_capacity=*/4096);
        gpu_ovf.insert_points(overflow_gpu, s_a);
        EXPECT_EQ(gpu_ovf.capacity(), 4096u);
        EXPECT_TRUE(gpu_ovf.had_overflow());
    }

    // 4. P2-01 & P2-02: Sampling ceiling and zero-radius binary normalization
    {
        auto big = Tensor::zeros({799, 3}, Device::CUDA, DataType::Float32);
        const auto b = compute_sampled_xyz_bounds(big, 400);
        EXPECT_TRUE(b.valid);
        EXPECT_LE(b.valid_count, 400u);

        auto m_cpu = Tensor::empty({2, 2}, Device::CPU, DataType::UInt8);
        const uint8_t init_m[4] = {0, 1, 128, 255};
        std::memcpy(m_cpu.ptr<uint8_t>(), init_m, 4);
        const auto eroded = erode_binary_mask_u8(m_cpu.to(Device::CUDA), 0).to(Device::CPU);
        const uint8_t* p = eroded.ptr<uint8_t>();
        EXPECT_EQ(p[0], 0);
        EXPECT_EQ(p[1], 255);
        EXPECT_EQ(p[2], 255);
        EXPECT_EQ(p[3], 255);
    }

    ASSERT_EQ(cudaStreamSynchronize(s_a), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(s_b), cudaSuccess);
    CudaMemoryPool::instance().release_stream(s_a);
    CudaMemoryPool::instance().release_stream(s_b);
    cudaStreamDestroy(s_a);
    cudaStreamDestroy(s_b);
}

TEST(GpuBlockPcgBa, VerifiesTrueFp64ResidualAndHandlesMutatedCsrWithoutTopoGen) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA unavailable";

    using Eigen::Matrix;
    constexpr int kN = 64;
    // Embed ill-conditioned 2-DOF coupling [[1, 1 - 4e-8], [1 - 4e-8, 1]] in block (0, 1)
    // with identity diagonals elsewhere. FP32 rounds 1 - 4e-8 to 1 - 5.96e-8, yielding
    // ~32.9% true FP64 residual; solver must reject FP32 and fall back to exact FP64!
    std::vector<Matrix<double, 6, 6>> blocks;
    std::vector<int32_t> row_ptr(kN + 1, 0);
    std::vector<int32_t> col_idx;
    std::vector<int32_t> blk_idx;
    std::vector<uint8_t> blk_trans;

    // Blocks 0..63 = identity diagonals; block 64 = coupling between cam 0 and cam 1
    blocks.resize(kN + 1, Matrix<double, 6, 6>::Identity());
    blocks[kN].setZero();
    blocks[kN](0, 0) = 1.0 - 4.0e-8;

    for (int r = 0; r < kN; ++r) {
        row_ptr[r] = int32_t(col_idx.size());
        col_idx.push_back(r);
        blk_idx.push_back(r);
        blk_trans.push_back(0);
        if (r == 0) {
            col_idx.push_back(1);
            blk_idx.push_back(kN);
            blk_trans.push_back(0);
        } else if (r == 1) {
            col_idx.push_back(0);
            blk_idx.push_back(kN);
            blk_trans.push_back(1);
        }
    }
    row_ptr[kN] = int32_t(col_idx.size());

    std::vector<Matrix<double, 6, 6>> precond(kN, Matrix<double, 6, 6>::Identity());
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(kN * 6);
    rhs(0) = 1.0;
    rhs(6) = -1.0;
    const double rhs_norm = rhs.norm();
    Eigen::VectorXd x = Eigen::VectorXd::Zero(kN * 6);

    GpuBlockPcgWorkspace ws;
    const auto res = solveBlock6x6PcgCuda(
        ws, kN, 0, row_ptr.data(), col_idx.data(), blk_idx.data(), blk_trans.data(), col_idx.size(),
        blocks.front().data(), blocks.size(), precond.front().data(), rhs.data(),
        nullptr, nullptr, nullptr, nullptr, rhs_norm, 0.02 * rhs_norm, 200,
        [] { return false; }, x.data(), nullptr, 64, /*topology_generation=*/0);
    ASSERT_TRUE(res.used_gpu);
    ASSERT_TRUE(res.converged);
    // Exact solution for [0] and [6] is +/- 1 / (4e-8) = +/- 2.5e7
    EXPECT_NEAR(x(0), 2.5e7, 2.5e7 * 0.03);
    EXPECT_NEAR(x(6), -2.5e7, 2.5e7 * 0.03);

    // P1-06: Mutate CSR interior column in-place while keeping topology_generation == 0:
    // solver must re-upload CSR instead of reusing stale GPU topology.
    blocks[kN](0, 0) = 0.5;
    col_idx[1] = 2; // now couples cam 0 <-> cam 2 instead of cam 0 <-> cam 1
    // Find row 1's off-diagonal entry (move it to row 2)
    std::vector<int32_t> row_ptr2(kN + 1, 0), col_idx2, blk_idx2;
    std::vector<uint8_t> blk_trans2;
    for (int r = 0; r < kN; ++r) {
        row_ptr2[r] = int32_t(col_idx2.size());
        col_idx2.push_back(r);
        blk_idx2.push_back(r);
        blk_trans2.push_back(0);
        if (r == 0) {
            col_idx2.push_back(2);
            blk_idx2.push_back(kN);
            blk_trans2.push_back(0);
        } else if (r == 2) {
            col_idx2.push_back(0);
            blk_idx2.push_back(kN);
            blk_trans2.push_back(1);
        }
    }
    row_ptr2[kN] = int32_t(col_idx2.size());
    row_ptr = row_ptr2;
    col_idx = col_idx2;
    blk_idx = blk_idx2;
    blk_trans = blk_trans2;
    rhs.setZero();
    rhs(0) = 1.5;
    rhs(12) = 1.5;
    x.setZero();
    const auto res2 = solveBlock6x6PcgCuda(
        ws, kN, 0, row_ptr.data(), col_idx.data(), blk_idx.data(), blk_trans.data(), col_idx.size(),
        blocks.front().data(), blocks.size(), precond.front().data(), rhs.data(),
        nullptr, nullptr, nullptr, nullptr, rhs.norm(), 0.02 * rhs.norm(), 200,
        [] { return false; }, x.data(), nullptr, 64, /*topology_generation=*/0);
    ASSERT_TRUE(res2.used_gpu);
    ASSERT_TRUE(res2.converged);
    EXPECT_NEAR(x(0), 1.0, 0.03);
    EXPECT_NEAR(x(12), 1.0, 0.03);
    EXPECT_NEAR(x(6), 0.0, 0.03);
}

TEST(TensorPerfHardening, AliasSyncBoundsZerosDirectVmmStreamAndNanQuantiles) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA unavailable";

    cudaStream_t s_a = nullptr, s_b = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&s_a, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&s_b, cudaStreamNonBlocking), cudaSuccess);

    // 1. zeros_direct VMM lazy path (capacity > current_size && total_bytes >= 8 MiB) must stamp getCurrentCUDAStream().
    {
        CUDAStreamGuard guard(s_a);
        auto big_vmm = Tensor::zeros_direct({4, 2}, 2 * 1024 * 1024,
                                            Device::CUDA, DataType::Float32);
        EXPECT_EQ(big_vmm.stream(), s_a);
    }

    // 2. compute_finite_xyz_minmax and compute_sampled_xyz_bounds must synchronize cross-stream
    //    alias writes before launching kernels on the base handle's stream.
    {
        cudaStream_t gate_holder = nullptr;
        cudaEvent_t gate_ev = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&gate_holder, cudaStreamNonBlocking), cudaSuccess);
        ASSERT_EQ(cudaEventCreateWithFlags(&gate_ev, cudaEventDisableTiming), cudaSuccess);

        Tensor base_pts, src_42, src_neg;
        {
            CUDAStreamGuard guard(s_a);
            base_pts = Tensor::zeros({256, 3}, Device::CUDA, DataType::Float32);
            src_42 = Tensor::full({256, 3}, 42.0f, Device::CUDA, DataType::Float32);
            src_neg = Tensor::full({256, 3}, -17.5f, Device::CUDA, DataType::Float32);
        }
        ASSERT_EQ(cudaStreamSynchronize(s_a), cudaSuccess);
        auto view_pts = base_pts.slice(0, 0, 256); // inherits s_a
        base_pts.set_stream(s_b);
        ASSERT_EQ(cudaStreamSynchronize(s_b), cudaSuccess);
        // Warm up spatial-ops pool buffers on s_b so no first-use cudaMalloc sync masks a missing stream wait.
        (void)compute_finite_xyz_minmax(base_pts);
        (void)compute_sampled_xyz_bounds(base_pts, 256, 0.1f, 0.9f);

        auto run_gated_write = [&](const Tensor& src, auto&& fn) {
            std::atomic<bool> released{false};
            struct ReleaseGuard {
                std::atomic<bool>& flag;
                cudaStream_t holder;
                cudaStream_t worker;
                ~ReleaseGuard() {
                    flag.store(true, std::memory_order_release);
                    cudaStreamSynchronize(holder);
                    cudaStreamSynchronize(worker);
                }
            } release_guard{released, gate_holder, s_a};
            ASSERT_EQ(cudaLaunchHostFunc(
                          gate_holder,
                          [](void* p) {
                              auto* flag = static_cast<std::atomic<bool>*>(p);
                              while (!flag->load(std::memory_order_acquire)) {
                                  std::this_thread::yield();
                              }
                          },
                          &released),
                      cudaSuccess);
            ASSERT_EQ(cudaEventRecord(gate_ev, gate_holder), cudaSuccess);
            ASSERT_EQ(cudaStreamWaitEvent(s_a, gate_ev, 0), cudaSuccess);
            // D2D async copy on view_pts's inherited stream s_a (never syncs host).
            view_pts.copy_from(src);
            std::jthread opener([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                released.store(true, std::memory_order_release);
            });
            fn();
            released.store(true, std::memory_order_release);
            opener.join();
            ASSERT_EQ(cudaStreamSynchronize(gate_holder), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(s_a), cudaSuccess);
        };

        run_gated_write(src_42, [&] {
            const auto mm = compute_finite_xyz_minmax(base_pts);
            ASSERT_TRUE(mm.valid);
            EXPECT_FLOAT_EQ(mm.min[0], 42.0f);
            EXPECT_FLOAT_EQ(mm.max[2], 42.0f);
        });

        run_gated_write(src_neg, [&] {
            const auto sb = compute_sampled_xyz_bounds(base_pts, 256, 0.1f, 0.9f);
            ASSERT_TRUE(sb.valid);
            EXPECT_FLOAT_EQ(sb.min[0], -17.5f);
            EXPECT_FLOAT_EQ(sb.max[2], -17.5f);
        });

        run_gated_write(src_42, [&] {
            EXPECT_FLOAT_EQ(base_pts.slice(0, 0, 1).slice(1, 0, 1).item<float>(), 42.0f);
        });

        run_gated_write(src_neg, [&] {
            EXPECT_FLOAT_EQ(base_pts.reshape({256 * 3})[0].item_as<float>(), -17.5f);
        });

        ASSERT_EQ(cudaEventDestroy(gate_ev), cudaSuccess);
        ASSERT_EQ(cudaStreamDestroy(gate_holder), cudaSuccess);
    }

    // 3. NaN quantiles must deterministically clamp to rank 0 on both CPU and CUDA.
    {
        const float nan_q = std::numeric_limits<float>::quiet_NaN();
        const std::array<float, 2> qs{nan_q, 1.0f};
        auto vals_cpu = Tensor::from_vector(std::vector<float>{10.f, 20.f, 30.f, 40.f}, {4}, Device::CPU);
        auto vals_gpu = vals_cpu.to(Device::CUDA);
        const auto q_cpu = compute_1d_quantiles(vals_cpu, qs);
        const auto q_gpu = compute_1d_quantiles(vals_gpu, qs);
        ASSERT_TRUE(q_cpu.valid);
        ASSERT_TRUE(q_gpu.valid);
        EXPECT_FLOAT_EQ(q_cpu.values[0], 10.0f);
        EXPECT_FLOAT_EQ(q_gpu.values[0], 10.0f);
        EXPECT_FLOAT_EQ(q_cpu.values[1], 40.0f);
        EXPECT_FLOAT_EQ(q_gpu.values[1], 40.0f);

        auto pts_cpu = Tensor::from_vector(
            std::vector<float>{1.f, 0.f, 0.f, 5.f, 0.f, 0.f, 9.f, 0.f, 0.f}, {3, 3}, Device::CPU);
        const auto pq_cpu = compute_projected_quantiles(pts_cpu, {1.f, 0.f, 0.f}, 0, qs);
        const auto pq_gpu = compute_projected_quantiles(pts_cpu.to(Device::CUDA), {1.f, 0.f, 0.f}, 0, qs);
        ASSERT_TRUE(pq_cpu.valid);
        ASSERT_TRUE(pq_gpu.valid);
        EXPECT_FLOAT_EQ(pq_cpu.values[0], 1.0f);
        EXPECT_FLOAT_EQ(pq_gpu.values[0], 1.0f);

        const auto sb_cpu = compute_sampled_xyz_bounds(pts_cpu, 0, nan_q, nan_q);
        const auto sb_gpu = compute_sampled_xyz_bounds(pts_cpu.to(Device::CUDA), 0, nan_q, nan_q);
        ASSERT_TRUE(sb_cpu.valid);
        ASSERT_TRUE(sb_gpu.valid);
        EXPECT_FLOAT_EQ(sb_cpu.q_low[0], 1.0f);
        EXPECT_FLOAT_EQ(sb_gpu.q_low[0], 1.0f);
    }

    // 4. Invalid mask dtype (Int32) must be rejected by compact_rows_by_mask & compact_rows_multi_by_mask.
    {
        auto data = Tensor::zeros({4, 3}, Device::CPU, DataType::Float32);
        auto bad_mask = Tensor::ones({4}, Device::CPU, DataType::Int32);
        EXPECT_THROW((void)compact_rows_by_mask(data, bad_mask), std::exception);
        const std::array<Tensor, 1> planes{data};
        EXPECT_THROW((void)compact_rows_multi_by_mask(planes, bad_mask), std::exception);
    }

    // 5. Cross-stream reuse of GpuBlockPcgWorkspace with matching topology_generation must stay ordered.
    {
        using Eigen::Matrix;
        constexpr int kN = 64;
        std::vector<Matrix<double, 6, 6>> blocks(kN, Matrix<double, 6, 6>::Identity());
        std::vector<int32_t> row_ptr(kN + 1, 0), col_idx(kN), blk_idx(kN);
        std::vector<uint8_t> blk_trans(kN, 0);
        for (int r = 0; r < kN; ++r) {
            row_ptr[r] = r;
            col_idx[r] = r;
            blk_idx[r] = r;
        }
        row_ptr[kN] = kN;
        std::vector<Matrix<double, 6, 6>> precond(kN, Matrix<double, 6, 6>::Identity());
        Eigen::VectorXd rhs = Eigen::VectorXd::Ones(kN * 6);
        Eigen::VectorXd x = Eigen::VectorXd::Zero(kN * 6);
        GpuBlockPcgWorkspace ws;
        {
            CUDAStreamGuard guard(s_a);
            const auto r1 = solveBlock6x6PcgCuda(
                ws, kN, 0, row_ptr.data(), col_idx.data(), blk_idx.data(), blk_trans.data(), col_idx.size(),
                blocks.front().data(), blocks.size(), precond.front().data(), rhs.data(),
                nullptr, nullptr, nullptr, nullptr, rhs.norm(), 1e-4 * rhs.norm(), 50,
                [] { return false; }, x.data(), nullptr, 64, /*topology_generation=*/777);
            ASSERT_TRUE(r1.used_gpu);
            ASSERT_TRUE(r1.converged);
        }
        {
            CUDAStreamGuard guard(s_b);
            x.setZero();
            const auto r2 = solveBlock6x6PcgCuda(
                ws, kN, 0, row_ptr.data(), col_idx.data(), blk_idx.data(), blk_trans.data(), col_idx.size(),
                blocks.front().data(), blocks.size(), precond.front().data(), rhs.data(),
                nullptr, nullptr, nullptr, nullptr, rhs.norm(), 1e-4 * rhs.norm(), 50,
                [] { return false; }, x.data(), nullptr, 64, /*topology_generation=*/777);
            ASSERT_TRUE(r2.used_gpu);
            ASSERT_TRUE(r2.converged);
            EXPECT_NEAR(x(0), 1.0, 1e-4);
        }
    }

    ASSERT_EQ(cudaStreamSynchronize(s_a), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(s_b), cudaSuccess);
    CudaMemoryPool::instance().release_stream(s_a);
    CudaMemoryPool::instance().release_stream(s_b);
    cudaStreamDestroy(s_a);
    cudaStreamDestroy(s_b);
}

TEST(TensorPerfHardening, SpatialOpsSurviveRetiredProducerStream) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA unavailable";

    cudaStream_t s_dead = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&s_dead, cudaStreamNonBlocking), cudaSuccess);

    Tensor pts, vals, mask, img, bits;
    TensorVoxelOccupancy occ;
    {
        CUDAStreamGuard guard(s_dead);
        pts = Tensor::from_vector(
            std::vector<float>{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f}, {3, 3}, Device::CUDA);
        vals = Tensor::from_vector(std::vector<float>{10.f, 20.f, 30.f}, {3}, Device::CUDA);
        mask = Tensor::from_vector(std::vector<bool>{true, false, true}, {3}, Device::CUDA);
        img = Tensor::full({8, 8}, 255.f, Device::CUDA, DataType::UInt8);
        bits = Tensor::zeros({2}, Device::CUDA, DataType::UInt8);
        occ.reset(32, 1.0f, Device::CUDA, s_dead);
        occ.insert_points(pts, s_dead);
    }

    // Drain, retire, and destroy s_dead while the tensors and occupancy table still reference it.
    ASSERT_EQ(cudaStreamSynchronize(s_dead), cudaSuccess);
    CudaMemoryPool::instance().release_stream(s_dead);
    ASSERT_EQ(cudaStreamDestroy(s_dead), cudaSuccess);

    EXPECT_FLOAT_EQ(vals[2].item_as<float>(), 30.0f);
    EXPECT_FLOAT_EQ(vals.slice(0, 1, 2).item<float>(), 20.0f);

    const auto mm = compute_finite_xyz_minmax(pts);
    ASSERT_TRUE(mm.valid);
    EXPECT_FLOAT_EQ(mm.min[0], 1.0f);
    EXPECT_FLOAT_EQ(mm.max[2], 9.0f);

    const auto sb = compute_sampled_xyz_bounds(pts, 16, 0.0f, 1.0f);
    ASSERT_TRUE(sb.valid);
    EXPECT_FLOAT_EQ(sb.q_high[0], 7.0f);

    const std::array<float, 2> qs{0.0f, 1.0f};
    const auto q1 = compute_1d_quantiles(vals, qs);
    ASSERT_TRUE(q1.valid);
    EXPECT_FLOAT_EQ(q1.values[1], 30.0f);

    const auto qp = compute_projected_quantiles(pts, {1.f, 0.f, 0.f}, 0, qs);
    ASSERT_TRUE(qp.valid);
    EXPECT_FLOAT_EQ(qp.values[1], 7.0f);

    const auto c1 = compact_rows_by_mask(pts, mask);
    EXPECT_EQ(c1.shape()[0], 2u);

    const std::array<Tensor, 2> planes{pts, vals};
    const auto cm = compact_rows_multi_by_mask(planes, mask);
    EXPECT_EQ(cm[0].shape()[0], 2u);
    EXPECT_EQ(cm[1].shape()[0], 2u);

    auto out_idx = Tensor::empty({3}, Device::CUDA, DataType::Int32);
    auto out_cnt = Tensor::empty({1}, Device::CUDA, DataType::Int32);
    flagged_indices_async(mask, out_idx, out_cnt);
    EXPECT_EQ(out_cnt.item<int32_t>(), 2);

    const auto eroded = erode_binary_mask_u8(img, 1);
    EXPECT_EQ(eroded.shape()[0], 8u);

    apply_packed_bitmask_footprint_u8_(img, bits, Tensor{}, 4);

    EXPECT_FALSE(occ.had_overflow());
    const auto q_occ = occ.query_occupied(pts, 0);
    ASSERT_EQ(q_occ.numel(), 3u);
    const auto q_occ_host = q_occ.to_vector_bool();
    EXPECT_TRUE(q_occ_host[0]);
    EXPECT_TRUE(q_occ_host[2]);
    occ.insert_points(pts);

    // Also verify GpuBlockPcgWorkspace survives reuse after its creating stream is retired/destroyed.
    {
        using Eigen::Matrix;
        constexpr int kN = 64;
        std::vector<Matrix<double, 6, 6>> blocks(kN, Matrix<double, 6, 6>::Identity());
        std::vector<int32_t> row_ptr(kN + 1, 0), col_idx(kN), blk_idx(kN);
        std::vector<uint8_t> blk_trans(kN, 0);
        for (int r = 0; r < kN; ++r) {
            row_ptr[r] = r;
            col_idx[r] = r;
            blk_idx[r] = r;
        }
        row_ptr[kN] = kN;
        std::vector<Matrix<double, 6, 6>> precond(kN, Matrix<double, 6, 6>::Identity());
        Eigen::VectorXd rhs = Eigen::VectorXd::Ones(kN * 6);
        Eigen::VectorXd x = Eigen::VectorXd::Zero(kN * 6);
        GpuBlockPcgWorkspace ws;

        cudaStream_t s_pcg_dead = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&s_pcg_dead, cudaStreamNonBlocking), cudaSuccess);
        {
            CUDAStreamGuard guard(s_pcg_dead);
            const auto r1 = solveBlock6x6PcgCuda(
                ws, kN, 0, row_ptr.data(), col_idx.data(), blk_idx.data(), blk_trans.data(), col_idx.size(),
                blocks.front().data(), blocks.size(), precond.front().data(), rhs.data(),
                nullptr, nullptr, nullptr, nullptr, rhs.norm(), 1e-4 * rhs.norm(), 50,
                [] { return false; }, x.data(), nullptr, 64, /*topology_generation=*/901);
            ASSERT_TRUE(r1.used_gpu);
            ASSERT_TRUE(r1.converged);
        }
        ASSERT_EQ(cudaStreamSynchronize(s_pcg_dead), cudaSuccess);
        CudaMemoryPool::instance().release_stream(s_pcg_dead);
        ASSERT_EQ(cudaStreamDestroy(s_pcg_dead), cudaSuccess);

        x.setZero();
        const auto r2 = solveBlock6x6PcgCuda(
            ws, kN, 0, row_ptr.data(), col_idx.data(), blk_idx.data(), blk_trans.data(), col_idx.size(),
            blocks.front().data(), blocks.size(), precond.front().data(), rhs.data(),
            nullptr, nullptr, nullptr, nullptr, rhs.norm(), 1e-4 * rhs.norm(), 50,
            [] { return false; }, x.data(), nullptr, 64, /*topology_generation=*/901);
        ASSERT_TRUE(r2.used_gpu);
        ASSERT_TRUE(r2.converged);
        EXPECT_NEAR(x(0), 1.0, 1e-4);
    }
}
