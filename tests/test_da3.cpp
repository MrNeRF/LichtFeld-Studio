/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/nn.hpp"
#include "core/nn/models/da3.hpp"
#include "core/nn/models/da3_default.hpp"
#include "core/tensor/internal/memory_pool.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <vector>

namespace {
    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::Tensor;
    using lfs::core::TensorShape;
    using lfs::core::nn::models::Da3ForwardOptions;
    using lfs::core::nn::models::Da3Intrinsics;
    using lfs::core::nn::models::Da3Metric;

    bool has_cuda() {
        int devices = 0;
        return cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;
    }
} // namespace

TEST(Da3Test, TokenGridPreservesAspectRatio) {
    int h = 0, w = 0;
    Da3Metric::token_grid(480, 640, 972, h, w);
    EXPECT_EQ(h, 27);
    EXPECT_EQ(w, 36);
    Da3Metric::token_grid(504, 504, 972, h, w);
    EXPECT_EQ(h, 31);
    EXPECT_EQ(w, 31);
    Da3Metric::token_grid(240, 320, 256, h, w);
    EXPECT_EQ(h, 14);
    EXPECT_EQ(w, 18);
}

TEST(Da3Test, DepthToNormalFrontoParallelAndTiltedPlane) {
    if (!has_cuda())
        GTEST_SKIP() << "CUDA device unavailable";
    constexpr int H = 64, W = 64;
    constexpr float fx = 60.0f, fy = 60.0f, cx = 32.0f, cy = 32.0f;

    // 1. Fronto-parallel plane Z = 2.0 -> OpenCV camera-facing normal must be (0, 0, -1).
    std::vector<float> z_flat(H * W, 2.0f);
    auto d_flat = Tensor::from_vector(z_flat, TensorShape({1, H, W}), Device::CUDA);
    auto n_flat = lfs::core::nn::depth_to_normal(d_flat, nullptr, fx, fy, cx, cy, 0.1f);
    auto n_flat_cpu = n_flat.to(Device::CPU).contiguous().to_vector();
    ASSERT_EQ(n_flat_cpu.size(), size_t(H * W * 3));
    for (int y = 2; y < H - 2; ++y) {
        for (int x = 2; x < W - 2; ++x) {
            const size_t i = (size_t(y) * W + x) * 3;
            EXPECT_NEAR(n_flat_cpu[i + 0], 0.0f, 1e-4f);
            EXPECT_NEAR(n_flat_cpu[i + 1], 0.0f, 1e-4f);
            EXPECT_NEAR(n_flat_cpu[i + 2], -1.0f, 1e-4f);
        }
    }

    // 2. Tilted plane: X*nx + Y*ny + Z*nz = d with unit normal n = (0.3, -0.4, -sqrt(0.75)).
    const float nx_gt = 0.3f, ny_gt = -0.4f;
    const float nz_gt = -std::sqrt(1.0f - nx_gt * nx_gt - ny_gt * ny_gt);
    const float plane_d = -3.0f;
    std::vector<float> z_tilt(H * W, 0.0f);
    for (int y = 0; y < H; ++y) {
        const float v = (float(y) + 0.5f - cy) / fy;
        for (int x = 0; x < W; ++x) {
            const float u = (float(x) + 0.5f - cx) / fx;
            z_tilt[size_t(y) * W + x] = plane_d / (u * nx_gt + v * ny_gt + nz_gt);
        }
    }
    auto d_tilt = Tensor::from_vector(z_tilt, TensorShape({1, H, W}), Device::CUDA);
    auto n_tilt = lfs::core::nn::depth_to_normal(d_tilt, nullptr, fx, fy, cx, cy, 0.1f);
    auto n_tilt_cpu = n_tilt.to(Device::CPU).contiguous().to_vector();
    for (int y = 4; y < H - 4; ++y) {
        for (int x = 4; x < W - 4; ++x) {
            const size_t i = (size_t(y) * W + x) * 3;
            EXPECT_NEAR(n_tilt_cpu[i + 0], nx_gt, 2e-3f);
            EXPECT_NEAR(n_tilt_cpu[i + 1], ny_gt, 2e-3f);
            EXPECT_NEAR(n_tilt_cpu[i + 2], nz_gt, 2e-3f);
        }
    }

    // 3. Zero mask must produce zero normals on masked pixels.
    std::vector<float> m_zero(H * W, 0.0f);
    auto mask_t = Tensor::from_vector(m_zero, TensorShape({1, H, W}), Device::CUDA);
    auto n_masked = lfs::core::nn::depth_to_normal(d_flat, &mask_t, fx, fy, cx, cy, 0.1f);
    auto n_masked_cpu = n_masked.to(Device::CPU).contiguous().to_vector();
    for (float v : n_masked_cpu)
        EXPECT_EQ(v, 0.0f);
}

TEST(Da3Test, SuppressDepthEdgesAttenuatesDiscontinuitiesPreservesSmoothPlanes) {
    if (!has_cuda())
        GTEST_SKIP() << "CUDA device unavailable";
    constexpr int H = 48, W = 64;

    // 1. Sharp step discontinuity at x = W/2: left = 1.5 m, right = 4.0 m.
    std::vector<float> z_step(H * W, 1.5f);
    for (int y = 0; y < H; ++y)
        for (int x = W / 2; x < W; ++x)
            z_step[size_t(y) * W + x] = 4.0f;
    std::vector<float> ones(H * W, 1.0f);
    auto d_step = Tensor::from_vector(z_step, TensorShape({1, H, W}), Device::CUDA);
    auto m_ones = Tensor::from_vector(ones, TensorShape({1, H, W}), Device::CUDA);
    auto m_out = lfs::core::nn::suppress_depth_edges(d_step, m_ones, 0.06f, 0.12f);
    auto m_cpu = m_out.to(Device::CPU).contiguous().to_vector();
    ASSERT_EQ(m_cpu.size(), size_t(H * W));
    for (int y = 1; y < H - 1; ++y) {
        EXPECT_FLOAT_EQ(m_cpu[size_t(y) * W + (W / 2 - 1)], 0.0f);
        EXPECT_FLOAT_EQ(m_cpu[size_t(y) * W + (W / 2)], 0.0f);
        EXPECT_FLOAT_EQ(m_cpu[size_t(y) * W + (W / 2 - 3)], 1.0f);
        EXPECT_FLOAT_EQ(m_cpu[size_t(y) * W + (W / 2 + 2)], 1.0f);
    }

    // 2. Smooth 75-deg tilted wall (fx = 400): per-pixel dZ/Z < 1.5% must keep mask = 1.0.
    std::vector<float> z_wall(H * W, 2.0f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            z_wall[size_t(y) * W + x] = 2.0f + 0.02f * float(x);
    auto d_wall = Tensor::from_vector(z_wall, TensorShape({1, H, W}), Device::CUDA);
    auto m_wall = lfs::core::nn::suppress_depth_edges(d_wall, m_ones, 0.06f, 0.12f);
    auto m_wall_cpu = m_wall.to(Device::CPU).contiguous().to_vector();
    for (float v : m_wall_cpu)
        EXPECT_FLOAT_EQ(v, 1.0f);
}

TEST(Da3Test, EndToEndInferenceWhenWeightsAvailable) {
    if (!has_cuda())
        GTEST_SKIP() << "CUDA device unavailable";
    const auto weights = lfs::core::nn::models::defaultDa3WeightsPath();
    if (weights.empty() || !std::filesystem::is_regular_file(weights))
        GTEST_SKIP() << "DA3 weights not cached locally";

    auto loaded = Da3Metric::load(weights, Device::CUDA);
    ASSERT_TRUE(loaded.has_value()) << std::string(loaded.error().detail());

    constexpr int H = 192, W = 256;
    std::vector<float> img_data(size_t(3) * H * W);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t p = size_t(y) * W + x;
            img_data[0 * H * W + p] = float(x) / float(W);
            img_data[1 * H * W + p] = float(y) / float(H);
            img_data[2 * H * W + p] = 0.5f;
        }
    }
    auto rgb = Tensor::from_vector(img_data, TensorShape({1, 3, H, W}), Device::CUDA);

    Da3ForwardOptions opts;
    opts.num_tokens = 256;
    opts.intrinsics = Da3Intrinsics{220.0f, 220.0f, 128.0f, 96.0f};
    opts.compute_normal = true;
    auto out = loaded->forward(rgb, opts);
    ASSERT_TRUE(out.has_value()) << std::string(out.error().detail());
    EXPECT_EQ(out->depth.shape(), TensorShape({1, H, W}));
    EXPECT_EQ(out->mask.shape(), TensorShape({1, H, W}));
    EXPECT_EQ(out->normal.shape(), TensorShape({1, H, W, 3}));
    EXPECT_EQ(out->global_desc.shape(), TensorShape({2, 1024}));

    auto depth_cpu = out->depth.to(Device::CPU).contiguous().to_vector();
    for (float z : depth_cpu) {
        ASSERT_TRUE(std::isfinite(z));
        EXPECT_GT(z, 0.0f);
    }

    auto gdesc_only = loaded->encode_global_descriptor(rgb, 256);
    ASSERT_TRUE(gdesc_only.has_value()) << std::string(gdesc_only.error().detail());
    EXPECT_EQ(gdesc_only->shape(), TensorShape({2, 1024}));
    auto g1 = out->global_desc.to(Device::CPU).contiguous().to_vector();
    auto g2 = gdesc_only->to(Device::CPU).contiguous().to_vector();
    double dot = 0, n1 = 0, n2 = 0;
    for (size_t i = 0; i < g1.size(); ++i) {
        dot += double(g1[i]) * double(g2[i]);
        n1 += double(g1[i]) * double(g1[i]);
        n2 += double(g2[i]) * double(g2[i]);
    }
    EXPECT_GT(dot / std::sqrt(n1 * n2), 0.9999);
}

TEST(Da3Test, DefaultPrincipalPointAndMultiStreamForward) {
    if (!has_cuda())
        GTEST_SKIP() << "CUDA device unavailable";
    const auto weights = lfs::core::nn::models::defaultDa3WeightsPath();
    if (weights.empty() || !std::filesystem::is_regular_file(weights))
        GTEST_SKIP() << "DA3 weights not cached locally";

    auto loaded = Da3Metric::load(weights, Device::CUDA);
    ASSERT_TRUE(loaded.has_value()) << std::string(loaded.error().detail());

    constexpr int H = 192, W = 256;
    std::vector<float> img_data(size_t(3) * H * W);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t p = size_t(y) * W + x;
            img_data[0 * H * W + p] = float(x) / float(W);
            img_data[1 * H * W + p] = float(y) / float(H);
            img_data[2 * H * W + p] = 0.25f + 0.5f * float((x + y) % 17) / 16.0f;
        }
    }

    cudaStream_t s1 = nullptr;
    cudaStream_t s2 = nullptr;
    ASSERT_EQ(cudaStreamCreate(&s1), cudaSuccess);
    ASSERT_EQ(cudaStreamCreate(&s2), cudaSuccess);
    struct StreamGuard {
        cudaStream_t a, b;
        ~StreamGuard() {
            for (auto s : {a, b}) {
                if (s) {
                    cudaStreamSynchronize(s);
                    lfs::core::CudaMemoryPool::instance().release_stream(s);
                    cudaStreamDestroy(s);
                }
            }
        }
    } guard{s1, s2};

    std::vector<float> d1, d2, n1, g1, g2;
    {
        lfs::core::CUDAStreamGuard g(s1);
        auto rgb = Tensor::from_vector(img_data, TensorShape({1, 3, H, W}), Device::CUDA);
        Da3ForwardOptions opts;
        opts.num_tokens = 256;
        // Leave cx/cy at 0 to verify forward() centers the principal point at (W/2, H/2).
        opts.intrinsics = Da3Intrinsics{220.0f, 220.0f, 0.0f, 0.0f};
        opts.compute_normal = true;
        opts.suppress_depth_edges = true;
        auto out = loaded->forward(rgb, opts);
        ASSERT_TRUE(out.has_value()) << std::string(out.error().detail());
        auto d1_cpu = out->depth.to(Device::CPU, s1).contiguous();
        auto n1_cpu = out->normal.to(Device::CPU, s1).contiguous();
        auto enc = loaded->encode_global_descriptor(rgb, 256);
        ASSERT_TRUE(enc.has_value()) << std::string(enc.error().detail());
        auto g1_cpu = enc->to(Device::CPU, s1).contiguous();
        ASSERT_EQ(cudaStreamSynchronize(s1), cudaSuccess);
        d1 = d1_cpu.to_vector();
        n1 = n1_cpu.to_vector();
        g1 = g1_cpu.to_vector();
    }
    {
        lfs::core::CUDAStreamGuard g(s2);
        auto rgb = Tensor::from_vector(img_data, TensorShape({1, 3, H, W}), Device::CUDA);
        Da3ForwardOptions opts;
        opts.num_tokens = 256;
        opts.intrinsics = Da3Intrinsics{220.0f, 220.0f, 0.5f * float(W), 0.5f * float(H)};
        opts.compute_normal = true;
        opts.suppress_depth_edges = true;
        auto out = loaded->forward(rgb, opts);
        ASSERT_TRUE(out.has_value()) << std::string(out.error().detail());
        auto d2_cpu = out->depth.to(Device::CPU, s2).contiguous();
        auto enc = loaded->encode_global_descriptor(rgb, 256);
        ASSERT_TRUE(enc.has_value()) << std::string(enc.error().detail());
        auto g2_cpu = enc->to(Device::CPU, s2).contiguous();
        ASSERT_EQ(cudaStreamSynchronize(s2), cudaSuccess);
        d2 = d2_cpu.to_vector();
        g2 = g2_cpu.to_vector();
    }

    ASSERT_EQ(d1.size(), d2.size());
    for (size_t i = 0; i < d1.size(); ++i)
        EXPECT_NEAR(d1[i], d2[i], 1e-4f);
    ASSERT_EQ(g1.size(), g2.size());
    for (size_t i = 0; i < g1.size(); ++i)
        EXPECT_NEAR(g1[i], g2[i], 1e-4f);
    size_t valid_normals = 0;
    for (size_t i = 0; i < d1.size(); ++i) {
        const float nx = n1[3 * i + 0], ny = n1[3 * i + 1], nz = n1[3 * i + 2];
        ASSERT_TRUE(std::isfinite(nx) && std::isfinite(ny) && std::isfinite(nz));
        const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (len > 0.1f) {
            EXPECT_NEAR(len, 1.0f, 1e-3f);
            ++valid_normals;
        }
    }
    EXPECT_GT(valid_normals, d1.size() / 2);
}

TEST(Da3Test, BatchedForwardMatchesSingleItem) {
    if (!has_cuda())
        GTEST_SKIP() << "CUDA device unavailable";
    const auto weights = lfs::core::nn::models::defaultDa3WeightsPath();
    if (weights.empty() || !std::filesystem::is_regular_file(weights))
        GTEST_SKIP() << "DA3 weights not cached locally";

    auto loaded = Da3Metric::load(weights, Device::CUDA);
    ASSERT_TRUE(loaded.has_value()) << std::string(loaded.error().detail());

    constexpr int B = 4;
    constexpr int H = 192, W = 256;
    const size_t plane = static_cast<size_t>(H) * W;
    std::vector<float> batch_img(static_cast<size_t>(B) * 3 * plane);
    std::vector<Da3Intrinsics> intrinsics_vec;
    intrinsics_vec.reserve(B);
    for (int b = 0; b < B; ++b) {
        intrinsics_vec.push_back(Da3Intrinsics{
            200.0f + 15.0f * float(b),
            200.0f + 15.0f * float(b),
            0.5f * float(W),
            0.5f * float(H),
        });
        float* dst = batch_img.data() + static_cast<size_t>(b) * 3 * plane;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t p = static_cast<size_t>(y) * W + x;
                dst[0 * plane + p] = float((x + b * 37) % W) / float(W);
                dst[1 * plane + p] = float((y + b * 23) % H) / float(H);
                dst[2 * plane + p] = 0.2f + 0.15f * float(b);
            }
        }
    }

    auto batch_rgb = Tensor::from_vector(batch_img, TensorShape({size_t(B), 3, H, W}), Device::CUDA);
    Da3ForwardOptions batch_opts;
    batch_opts.num_tokens = 256;
    batch_opts.batch_intrinsics = intrinsics_vec;
    batch_opts.compute_normal = true;
    batch_opts.compute_global_desc = false;
    batch_opts.suppress_depth_edges = true;
    auto batch_out = loaded->forward(batch_rgb, batch_opts);
    ASSERT_TRUE(batch_out.has_value()) << std::string(batch_out.error().detail());
    ASSERT_EQ(batch_out->depth.shape(), TensorShape({size_t(B), H, W}));
    ASSERT_EQ(batch_out->normal.shape(), TensorShape({size_t(B), H, W, 3}));
    ASSERT_EQ(batch_out->mask.shape(), TensorShape({size_t(B), H, W}));

    const auto bd = batch_out->depth.to(Device::CPU).contiguous().to_vector();
    const auto bn = batch_out->normal.to(Device::CPU).contiguous().to_vector();
    const auto bm = batch_out->mask.to(Device::CPU).contiguous().to_vector();

    for (int b = 0; b < B; ++b) {
        std::vector<float> single_img(batch_img.begin() + static_cast<ptrdiff_t>(b * 3 * plane),
                                      batch_img.begin() + static_cast<ptrdiff_t>((b + 1) * 3 * plane));
        auto single_rgb = Tensor::from_vector(single_img, TensorShape({1, 3, H, W}), Device::CUDA);
        Da3ForwardOptions single_opts;
        single_opts.num_tokens = 256;
        single_opts.intrinsics = intrinsics_vec[static_cast<size_t>(b)];
        single_opts.compute_normal = true;
        single_opts.compute_global_desc = false;
        single_opts.suppress_depth_edges = true;
        auto single_out = loaded->forward(single_rgb, single_opts);
        ASSERT_TRUE(single_out.has_value()) << std::string(single_out.error().detail());

        const auto sd = single_out->depth.to(Device::CPU).contiguous().to_vector();
        const auto sn = single_out->normal.to(Device::CPU).contiguous().to_vector();
        const auto sm = single_out->mask.to(Device::CPU).contiguous().to_vector();

        double max_rel_depth_err = 0.0;
        double min_normal_cos = 1.0;
        size_t normal_checked = 0;
        for (size_t p = 0; p < plane; ++p) {
            const float z_ref = sd[p];
            const float z_bat = bd[static_cast<size_t>(b) * plane + p];
            const double rel = std::abs(double(z_bat) - double(z_ref)) / std::max(1e-3, double(z_ref));
            max_rel_depth_err = std::max(max_rel_depth_err, rel);
            if (sm[p] > 0.9f && bm[static_cast<size_t>(b) * plane + p] > 0.9f) {
                const size_t ni = (static_cast<size_t>(b) * plane + p) * 3;
                const double dot = double(sn[3 * p + 0]) * bn[ni + 0] +
                                   double(sn[3 * p + 1]) * bn[ni + 1] +
                                   double(sn[3 * p + 2]) * bn[ni + 2];
                if (std::isfinite(dot)) {
                    min_normal_cos = std::min(min_normal_cos, dot);
                    ++normal_checked;
                }
            }
        }
        EXPECT_LT(max_rel_depth_err, 5e-3) << "batch item " << b;
        EXPECT_GT(normal_checked, plane / 4) << "batch item " << b;
        EXPECT_GT(min_normal_cos, 0.995) << "batch item " << b;
    }
}
