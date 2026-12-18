/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Gsplat / 3DGUT path: forward smoke + persistent high-water isect buffers.
 */

#include "core/alloc_counter.hpp"
#include "core/camera.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/cuda/vmm_device_buffer.hpp"
#include "core/environment.hpp"
#include "core/image_io.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "lfs/training/sh_value_codec.hpp"
#include "lfs/training/sh_value_storage.hpp"
#include "optimizer/adam_optimizer.hpp"
#include "training/components/ppisp.hpp"
#include "training/depth_anchor/depth_anchor_cache.hpp"
#include "training/kernels/densification_kernels.hpp"
#include "training/kernels/depth_loss.hpp"
#include "training/kernels/normal_consistency_loss.hpp"
#include "training/rasterization/fast_rasterizer.hpp"
#include "training/rasterization/gsplat/Common.h"
#include "training/rasterization/gsplat/GeometryFeatures.h"
#include "training/rasterization/gsplat/IntersectionCount.h"
#include "training/rasterization/gsplat/Ops.h"
#include "training/rasterization/gsplat_rasterizer.hpp"
#include "training/strategies/mrnf.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace lfs::training;
using namespace lfs::core;

namespace {

    void release_ctx_arena(GsplatRasterizeContext& ctx) {
        // Isect pointers are TLS high-water — never cudaFree them.
        ctx.isect_ids_ptr = nullptr;
        ctx.flatten_ids_ptr = nullptr;
        GlobalArenaManager::instance().get_arena().end_frame(ctx.frame_id, ctx.stream);
    }

    Camera make_camera(int w, int h, float offset_x = 0.f) {
        // Qualify CameraModelType: gsplat Common.h also defines a global enum
        // of the same name (Cameras.cuh compat), which shadows lfs::core's.
        std::vector<float> R_data = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        std::vector<float> T_data = {offset_x, 0, 3};
        auto R = Tensor::from_blob(R_data.data(), {3, 3}, Device::CPU, DataType::Float32).to(Device::CUDA);
        auto T = Tensor::from_blob(T_data.data(), {3}, Device::CPU, DataType::Float32).to(Device::CUDA);
        return Camera(
            R, T,
            500.f, 500.f,
            static_cast<float>(w) * 0.5f, static_cast<float>(h) * 0.5f,
            Tensor(), Tensor(),
            lfs::core::CameraModelType::PINHOLE,
            "test",
            "",
            std::filesystem::path{},
            w, h,
            0);
    }

    // London OPENCV_FISHEYE (COLMAP model 5, 3504x2336) scaled to (w,h).
    Camera make_fisheye_camera(int w, int h) {
        std::vector<float> R_data = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        std::vector<float> T_data = {0, 0, 3};
        auto R = Tensor::from_blob(R_data.data(), {3, 3}, Device::CPU, DataType::Float32).to(Device::CUDA);
        auto T = Tensor::from_blob(T_data.data(), {3}, Device::CPU, DataType::Float32).to(Device::CUDA);
        const float fx = 1212.4493198497419f * (static_cast<float>(w) / 3504.f);
        const float fy = 1212.5428599857478f * (static_cast<float>(h) / 2336.f);
        auto radial = Tensor::from_vector(
            {0.03556234340872849f, 0.007709264733622488f,
             0.0006652110074087792f, -0.0003144582282973898f},
            {4}, Device::CPU);
        return Camera(
            R, T,
            fx, fy,
            static_cast<float>(w) * 0.5f, static_cast<float>(h) * 0.5f,
            radial, Tensor(),
            lfs::core::CameraModelType::FISHEYE,
            "test_fisheye",
            "",
            std::filesystem::path{},
            w, h,
            0);
    }

    std::unique_ptr<SplatData> make_visible_splat(int n) {
        auto means = Tensor::zeros({static_cast<size_t>(n), 3}, Device::CUDA);
        if (n > 0) {
            auto cpu = means.to(Device::CPU);
            float* p = cpu.ptr<float>();
            for (int i = 0; i < n; ++i) {
                p[i * 3 + 0] = (i % 5) * 0.3f - 0.6f;
                p[i * 3 + 1] = (i / 5) * 0.3f - 0.6f;
                p[i * 3 + 2] = 0.0f; // in front of camera at z=3
            }
            means = cpu.to(Device::CUDA);
        }
        auto sh0 = Tensor::full({static_cast<size_t>(n), 1, 3}, 0.5f, Device::CUDA);
        auto shN = Tensor::zeros({static_cast<size_t>(n), 0, 3}, Device::CUDA);
        auto scaling = Tensor::full({static_cast<size_t>(n), 3}, -2.0f, Device::CUDA);
        std::vector<float> rot(static_cast<size_t>(n) * 4, 0.f);
        for (int i = 0; i < n; ++i) {
            rot[static_cast<size_t>(i) * 4] = 1.f;
        }
        auto rotation = Tensor::from_blob(rot.data(), {static_cast<size_t>(n), 4}, Device::CPU, DataType::Float32)
                            .to(Device::CUDA);
        auto opacity = Tensor::full({static_cast<size_t>(n)}, 2.0f, Device::CUDA);
        return std::make_unique<SplatData>(0, means, sh0, shN, scaling, rotation, opacity, 1.0f);
    }

    // Deterministic ~50k-splat GUT fixture for gradient / image parity.
    std::unique_ptr<SplatData> make_parity_splat(int n, uint32_t seed) {
        std::vector<float> means(static_cast<size_t>(n) * 3);
        std::vector<float> sh0(static_cast<size_t>(n) * 3);
        std::vector<float> scaling(static_cast<size_t>(n) * 3);
        std::vector<float> rotation(static_cast<size_t>(n) * 4);
        std::vector<float> opacity(static_cast<size_t>(n));
        uint32_t s = seed;
        auto rnd = [&]() {
            s = s * 1664525u + 1013904223u;
            return static_cast<float>(s >> 8) * (1.0f / 16777216.0f);
        };
        for (int i = 0; i < n; ++i) {
            means[static_cast<size_t>(i) * 3 + 0] = rnd() * 2.4f - 1.2f;
            means[static_cast<size_t>(i) * 3 + 1] = rnd() * 2.4f - 1.2f;
            means[static_cast<size_t>(i) * 3 + 2] = rnd() * 1.0f - 0.5f;
            sh0[static_cast<size_t>(i) * 3 + 0] = rnd() * 0.8f + 0.1f;
            sh0[static_cast<size_t>(i) * 3 + 1] = rnd() * 0.8f + 0.1f;
            sh0[static_cast<size_t>(i) * 3 + 2] = rnd() * 0.8f + 0.1f;
            scaling[static_cast<size_t>(i) * 3 + 0] = -3.2f + rnd() * 0.6f;
            scaling[static_cast<size_t>(i) * 3 + 1] = -3.2f + rnd() * 0.6f;
            scaling[static_cast<size_t>(i) * 3 + 2] = -3.2f + rnd() * 0.6f;
            rotation[static_cast<size_t>(i) * 4 + 0] = 0.7f + rnd();
            rotation[static_cast<size_t>(i) * 4 + 1] = rnd() * 0.4f - 0.2f;
            rotation[static_cast<size_t>(i) * 4 + 2] = rnd() * 0.4f - 0.2f;
            rotation[static_cast<size_t>(i) * 4 + 3] = rnd() * 0.4f - 0.2f;
            opacity[static_cast<size_t>(i)] = 0.5f + rnd() * 2.0f;
        }
        auto means_t = Tensor::from_blob(means.data(), {static_cast<size_t>(n), 3}, Device::CPU, DataType::Float32)
                           .to(Device::CUDA);
        auto sh0_t = Tensor::from_blob(sh0.data(), {static_cast<size_t>(n), 1, 3}, Device::CPU, DataType::Float32)
                         .to(Device::CUDA);
        auto shN_t = Tensor::zeros({static_cast<size_t>(n), 0, 3}, Device::CUDA);
        auto scaling_t = Tensor::from_blob(scaling.data(), {static_cast<size_t>(n), 3}, Device::CPU, DataType::Float32)
                             .to(Device::CUDA);
        auto rotation_t = Tensor::from_blob(rotation.data(), {static_cast<size_t>(n), 4}, Device::CPU, DataType::Float32)
                              .to(Device::CUDA);
        auto opacity_t = Tensor::from_blob(opacity.data(), {static_cast<size_t>(n)}, Device::CPU, DataType::Float32)
                             .to(Device::CUDA);
        return std::make_unique<SplatData>(0, means_t, sh0_t, shN_t, scaling_t, rotation_t, opacity_t, 1.0f);
    }

    void write_float_bin(const std::filesystem::path& path, const Tensor& t) {
        auto cpu = t.cpu();
        std::ofstream out(path, std::ios::binary);
        ASSERT_TRUE(out) << "failed to write " << path;
        const auto n = static_cast<size_t>(cpu.numel());
        out.write(reinterpret_cast<const char*>(cpu.ptr<float>()),
                  static_cast<std::streamsize>(n * sizeof(float)));
        ASSERT_TRUE(out) << "failed to write " << path;
    }

    std::vector<float> read_float_bin(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        EXPECT_TRUE(in) << "failed to read " << path;
        if (!in) {
            return {};
        }
        const auto bytes = static_cast<size_t>(in.tellg());
        in.seekg(0);
        std::vector<float> v(bytes / sizeof(float));
        in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(bytes));
        return v;
    }

    float max_rel_diff(const Tensor& a, const std::vector<float>& b) {
        auto cpu = a.cpu();
        const auto n = static_cast<size_t>(cpu.numel());
        EXPECT_EQ(n, b.size());
        if (n != b.size()) {
            return 1.0f;
        }
        const float* p = cpu.ptr<float>();
        float max_abs = 0.0f;
        float max_diff = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            max_abs = std::max(max_abs, std::abs(p[i]));
            max_diff = std::max(max_diff, std::abs(p[i] - b[i]));
        }
        const float denom = std::max(max_abs, 1e-8f);
        return max_diff / denom;
    }

    float max_rel_diff_tensors(const Tensor& a, const Tensor& b) {
        auto ac = a.cpu();
        auto bc = b.cpu();
        const auto n = static_cast<size_t>(ac.numel());
        EXPECT_EQ(n, static_cast<size_t>(bc.numel()));
        const float* pa = ac.ptr<float>();
        const float* pb = bc.ptr<float>();
        float max_abs = 0.0f;
        float max_diff = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            max_abs = std::max(max_abs, std::abs(pa[i]));
            max_diff = std::max(max_diff, std::abs(pa[i] - pb[i]));
        }
        return max_diff / std::max(max_abs, 1e-8f);
    }

    float max_abs_diff_tensors(const Tensor& a, const Tensor& b) {
        auto ac = a.cpu();
        auto bc = b.cpu();
        const auto n = static_cast<size_t>(ac.numel());
        EXPECT_EQ(n, static_cast<size_t>(bc.numel()));
        const float* pa = ac.ptr<float>();
        const float* pb = bc.ptr<float>();
        float max_diff = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            max_diff = std::max(max_diff, std::abs(pa[i] - pb[i]));
        }
        return max_diff;
    }

} // namespace

class GsplatRasterizerTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Create minimal test data
        const size_t N = 100; // Number of Gaussians
        const int sh_degree = 0;

        // Create random Gaussian parameters
        means_ = Tensor::randn({N, 3}, Device::CUDA, DataType::Float32);
        sh0_ = Tensor::randn({N, 1, 3}, Device::CUDA, DataType::Float32);            // sh0 is [N, 1, 3]
        shN_ = Tensor::zeros({N, 0, 3}, Device::CUDA, DataType::Float32);            // No higher SH for degree 0
        scaling_ = Tensor::randn({N, 3}, Device::CUDA, DataType::Float32).mul(0.1f); // Small scales
        rotation_ = Tensor::randn({N, 4}, Device::CUDA, DataType::Float32);
        opacity_ = Tensor::randn({N}, Device::CUDA, DataType::Float32);

        // Create SplatData
        splat_data_ = std::make_unique<SplatData>(
            sh_degree,
            means_,
            sh0_,
            shN_,
            scaling_,
            rotation_,
            opacity_,
            1.0f // scene_scale
        );

        // Create camera
        auto R = Tensor::eye(3, Device::CUDA);
        auto T = Tensor::zeros({3}, Device::CUDA, DataType::Float32);

        // Set camera at z=3 looking at origin
        std::vector<float> T_data = {0.0f, 0.0f, 3.0f};
        T = Tensor::from_blob(T_data.data(), {3}, Device::CPU, DataType::Float32).to(Device::CUDA);

        camera_ = std::make_unique<Camera>(
            R, T,
            500.0f, 500.0f, // focal_x, focal_y
            320.0f, 240.0f, // center_x, center_y
            Tensor(),       // radial_distortion
            Tensor(),       // tangential_distortion
            lfs::core::CameraModelType::PINHOLE,
            "test_image",
            "",
            std::filesystem::path{}, // mask_path
            640, 480,                // camera_width, camera_height (constructor sets image_width/height too)
            0                        // uid
        );

        // Background color
        bg_color_ = Tensor::zeros({3}, Device::CUDA, DataType::Float32);
        bg_color_.fill_(0.5f); // Gray background
    }

    void TearDown() override {
#if LFS_CUDA_FAILURE_INJECTION_ENABLED
        gsplat_lfs::set_cuda_allocation_failure_for_testing(false);
#endif
        (void)gsplat_lfs::release_intersect_thread_local_cache();
        (void)release_gsplat_rasterizer_thread_local_caches();
        GlobalArenaManager::instance().get_arena().full_reset();
    }

    std::unique_ptr<SplatData> splat_data_;
    std::unique_ptr<Camera> camera_;
    Tensor means_, sh0_, shN_, scaling_, rotation_, opacity_;
    Tensor bg_color_;
};

TEST(VmmDeviceBufferTest, GrowsInPlace) {
    constexpr size_t kMiB = 1024u * 1024u;
    constexpr size_t kFirstCommit = 256u * kMiB;
    constexpr size_t kSecondCommit = 512u * kMiB;
    constexpr size_t kKeptPrefix = 128u * kMiB;
    auto result = VmmDeviceBuffer::create(1024u * kMiB,
                                          "test.gsplat.vmm_intersection");
    ASSERT_TRUE(result) << format_for_developer(result.error());
    auto buffer = std::move(*result);
    const size_t granularity = buffer.granularity_bytes();

    ASSERT_TRUE(buffer.commit(kFirstCommit));
    void* const initial_address = buffer.data();
    EXPECT_EQ(buffer.committed_bytes(), kFirstCommit);

    ASSERT_TRUE(buffer.commit(kSecondCommit));
    EXPECT_EQ(buffer.data(), initial_address);
    EXPECT_EQ(buffer.committed_bytes(), kSecondCommit);

    ASSERT_EQ(cudaMemset(buffer.data(), 0x5a, kKeptPrefix), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    size_t free_before = 0;
    size_t total_bytes = 0;
    ASSERT_EQ(cudaMemGetInfo(&free_before, &total_bytes), cudaSuccess);
    ASSERT_TRUE(buffer.decommit_tail(kKeptPrefix));
    EXPECT_EQ(buffer.data(), initial_address);
    EXPECT_GE(buffer.committed_bytes(), kKeptPrefix);
    EXPECT_EQ(buffer.committed_bytes() % granularity, 0u);

    std::array<unsigned char, 4> kept_prefix{};
    ASSERT_EQ(cudaMemcpy(kept_prefix.data(), buffer.data(), kept_prefix.size(), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(kept_prefix, (std::array<unsigned char, 4>{0x5a, 0x5a, 0x5a, 0x5a}));

    size_t free_after = 0;
    ASSERT_EQ(cudaMemGetInfo(&free_after, &total_bytes), cudaSuccess);
    ASSERT_TRUE(buffer.commit(kSecondCommit));
    EXPECT_EQ(buffer.data(), initial_address);
    EXPECT_EQ(buffer.committed_bytes(), kSecondCommit);
    ASSERT_EQ(cudaMemcpy(kept_prefix.data(), buffer.data(), kept_prefix.size(), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(kept_prefix, (std::array<unsigned char, 4>{0x5a, 0x5a, 0x5a, 0x5a}));

    if (free_after < free_before + 256u * kMiB) {
        GTEST_SKIP() << "CUDA free-memory jitter masked VMM decommit reclaim: before="
                     << free_before << " after=" << free_after;
    }
}

#if LFS_CUDA_FAILURE_INJECTION_ENABLED
TEST_F(GsplatRasterizerTest, CudaAllocationFailureAbortsAndRecovers) {
    gsplat_lfs::set_cuda_allocation_failure_for_testing(true);
    EXPECT_THROW(
        (void)gsplat_rasterize_forward(
            *camera_, *splat_data_, bg_color_,
            0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB),
        std::runtime_error);

    gsplat_lfs::set_cuda_allocation_failure_for_testing(false);
    auto result = gsplat_rasterize_forward(
        *camera_, *splat_data_, bg_color_,
        0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB);
    ASSERT_TRUE(result.has_value());

    auto& ctx = result->second;
    release_ctx_arena(ctx);
}
#endif

TEST(GsplatRasterizerPPISP, NegativeShRadianceDoesNotCreateBrightPixels) {
    constexpr int width = 32;
    constexpr int height = 32;
    auto camera = make_camera(width, height);
    auto model = make_visible_splat(1);
    model->means_raw().fill_(0.0f);
    auto background = Tensor::zeros({3}, Device::CUDA);
    PPISP ppisp(100);
    ppisp.register_frame(0, 0);
    ppisp.finalize();

    for (const auto& color : {std::array{-0.20f, 0.05f, 0.05f},
                              std::array{-0.10f, -0.10f, 0.05f}}) {
        const std::vector<float> sh{
            (color[0] - 0.5f) / 0.28209479177387814f,
            (color[1] - 0.5f) / 0.28209479177387814f,
            (color[2] - 0.5f) / 0.28209479177387814f};
        model->sh0_raw() = Tensor::from_vector(sh, {1, 1, 3}, Device::CUDA);
        auto result = gsplat_rasterize_forward(
            camera, *model, background,
            0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(result.has_value()) << result.error();
        auto raw = result->first.image.clone();
        release_ctx_arena(result->second);
        ASSERT_LT(raw.min().item<float>(), -0.01f) << "Fixture must reach PPISP with negative radiance";
        const auto corrected = ppisp.apply(raw, 0, 0).cpu();
        const auto* pixels = corrected.ptr<float>();
        for (int c = 0; c < 3; ++c) {
            for (int p = 0; p < width * height; ++p) {
                ASSERT_TRUE(std::isfinite(pixels[c * width * height + p]));
                ASSERT_LE(pixels[c * width * height + p], std::max(color[c], 0.0f) + 1e-4f)
                    << "channel=" << c << ", pixel=" << p;
            }
        }
    }
}

TEST_F(GsplatRasterizerTest, ForwardPassBasic) {
    // Just test that forward pass doesn't crash
    auto result = gsplat_rasterize_forward(
        *camera_, *splat_data_, bg_color_,
        0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB);

    ASSERT_TRUE(result.has_value()) << "Forward pass failed: " << result.error();

    auto& [render_output, ctx] = result.value();

    // Check output dimensions
    EXPECT_EQ(render_output.width, 640);
    EXPECT_EQ(render_output.height, 480);
    EXPECT_TRUE(render_output.image.is_valid());
    EXPECT_EQ(render_output.image.shape()[0], 3); // CHW format
    EXPECT_EQ(render_output.image.shape()[1], 480);
    EXPECT_EQ(render_output.image.shape()[2], 640);

    // Check alpha
    EXPECT_TRUE(render_output.alpha.is_valid());
    EXPECT_EQ(render_output.alpha.shape()[0], 1);
    EXPECT_EQ(render_output.alpha.shape()[1], 480);
    EXPECT_EQ(render_output.alpha.shape()[2], 640);

    std::cout << "Forward pass succeeded!" << std::endl;
    std::cout << "  Image shape: [" << render_output.image.shape()[0] << ", "
              << render_output.image.shape()[1] << ", "
              << render_output.image.shape()[2] << "]" << std::endl;

    release_ctx_arena(ctx);
}

TEST_F(GsplatRasterizerTest, ShDegreeRampUpUsesAllocatedLayoutForForwardAndGradient) {
    constexpr uint32_t count = 65;
    constexpr uint32_t active_degree = 1;
    constexpr uint32_t layout_degree = 3;
    constexpr uint32_t slots_per_primitive = 12; // 45 RGB-rest floats, padded to float4
    constexpr float sh_c0 = 0.2820947917738781f;
    constexpr float sh_c1 = 0.48860251190292f;

    std::vector<float> dirs(count * 3u);
    std::vector<float> sh0(count * 3u);
    std::vector<float> swizzled(((count + 31u) / 32u) * slots_per_primitive * 32u * 4u, -7.0f);
    std::vector<float> color_grads(count * 3u);
    auto coeff = [&](const uint32_t primitive, const uint32_t rest, const uint32_t channel) {
        const uint32_t flat = rest * 3u + channel;
        const uint32_t slot = flat / 4u;
        const uint32_t component = flat % 4u;
        const uint32_t index = (primitive / 32u) * (slots_per_primitive * 32u) +
                               slot * 32u + primitive % 32u;
        return swizzled[index * 4u + component];
    };
    for (uint32_t i = 0; i < count; ++i) {
        dirs[i * 3u + 0] = 0.1f + static_cast<float>(i) * 0.003f;
        dirs[i * 3u + 1] = -0.4f + static_cast<float>(i) * 0.001f;
        dirs[i * 3u + 2] = 1.0f + static_cast<float>(i % 7u) * 0.02f;
        color_grads[i * 3u + 0] = 0.3f;
        color_grads[i * 3u + 1] = 0.7f;
        color_grads[i * 3u + 2] = 1.1f;
        for (uint32_t c = 0; c < 3u; ++c) {
            sh0[i * 3u + c] = 0.02f * static_cast<float>(c + 1u);
            for (uint32_t k = 0; k < 15u; ++k) {
                const uint32_t flat = k * 3u + c;
                const uint32_t slot = flat / 4u;
                const uint32_t component = flat % 4u;
                const uint32_t index = (i / 32u) * (slots_per_primitive * 32u) +
                                       slot * 32u + i % 32u;
                swizzled[index * 4u + component] =
                    0.0007f * static_cast<float>(1u + i * 19u + k * 5u + c);
            }
        }
    }

    const auto dirs_gpu = Tensor::from_vector(dirs, {count, 3u}, Device::CUDA);
    const auto sh0_gpu = Tensor::from_vector(sh0, {count, 1u, 3u}, Device::CUDA);
    const auto shn_gpu = Tensor::from_vector(swizzled, {swizzled.size()}, Device::CUDA);
    const auto grads_gpu = Tensor::from_vector(color_grads, {count, 3u}, Device::CUDA);
    auto colors_gpu = Tensor::empty({count, 3u}, Device::CUDA, DataType::Float32);
    gsplat_lfs::spherical_harmonics_swizzled_fwd(
        active_degree, layout_degree, dirs_gpu.ptr<float>(), sh0_gpu.ptr<float>(),
        shn_gpu.ptr<float>(), nullptr, count, colors_gpu.ptr<float>(), 3u);

    auto expected_color = std::vector<float>(count * 3u);
    for (uint32_t i = 0; i < count; ++i) {
        const float x0 = dirs[i * 3u + 0];
        const float y0 = dirs[i * 3u + 1];
        const float z0 = dirs[i * 3u + 2];
        const float inv = 1.0f / std::sqrt(x0 * x0 + y0 * y0 + z0 * z0);
        for (uint32_t c = 0; c < 3u; ++c) {
            expected_color[i * 3u + c] = 0.5f + sh_c0 * sh0[i * 3u + c] + sh_c1 * (-y0 * inv * coeff(i, 0u, c) + z0 * inv * coeff(i, 1u, c) - x0 * inv * coeff(i, 2u, c));
        }
    }
    const auto actual_color = colors_gpu.cpu();
    float first_block_color_error = 0.0f;
    float later_block_color_error = 0.0f;
    for (uint32_t i = 0; i < count * 3u; ++i) {
        const float error = std::abs(actual_color.ptr<float>()[i] - expected_color[i]);
        if (i / 3u < 32u) {
            first_block_color_error = std::max(first_block_color_error, error);
        } else {
            later_block_color_error = std::max(later_block_color_error, error);
        }
    }
    EXPECT_LT(first_block_color_error, 2e-5f);
    EXPECT_LT(later_block_color_error, 2e-5f) << "forward error after primitive 31";

    constexpr uint32_t active_coefficients = 4;
    auto coeff_grads_gpu = Tensor::zeros({count, active_coefficients, 3u}, Device::CUDA);
    auto dir_grads_gpu = Tensor::zeros({count, 3u}, Device::CUDA);
    gsplat_lfs::spherical_harmonics_swizzled_bwd(
        active_coefficients, active_degree, layout_degree, dirs_gpu.ptr<float>(),
        sh0_gpu.ptr<float>(), shn_gpu.ptr<float>(), nullptr, grads_gpu.ptr<float>(),
        count, true, coeff_grads_gpu.ptr<float>(), dir_grads_gpu.ptr<float>(), 3u);

    auto actual_coeff_grads = coeff_grads_gpu.cpu();
    auto actual_dir_grads = dir_grads_gpu.cpu();
    float coefficient_gradient_error = 0.0f;
    float direction_gradient_error = 0.0f;
    for (uint32_t i = 0; i < count; ++i) {
        const float x0 = dirs[i * 3u + 0];
        const float y0 = dirs[i * 3u + 1];
        const float z0 = dirs[i * 3u + 2];
        const float inv = 1.0f / std::sqrt(x0 * x0 + y0 * y0 + z0 * z0);
        const float x = x0 * inv, y = y0 * inv, z = z0 * inv;
        for (uint32_t c = 0; c < 3u; ++c) {
            const float v = color_grads[i * 3u + c];
            const auto base = i * active_coefficients * 3u;
            coefficient_gradient_error = std::max(coefficient_gradient_error,
                                                  std::abs(actual_coeff_grads.ptr<float>()[base + c] - sh_c0 * v));
            coefficient_gradient_error = std::max(coefficient_gradient_error,
                                                  std::abs(actual_coeff_grads.ptr<float>()[base + 3u + c] + sh_c1 * y * v));
            coefficient_gradient_error = std::max(coefficient_gradient_error,
                                                  std::abs(actual_coeff_grads.ptr<float>()[base + 6u + c] - sh_c1 * z * v));
            coefficient_gradient_error = std::max(coefficient_gradient_error,
                                                  std::abs(actual_coeff_grads.ptr<float>()[base + 9u + c] + sh_c1 * x * v));
        }

        auto reference = [&](float dx, float dy, float dz) {
            const float norm = std::sqrt(dx * dx + dy * dy + dz * dz);
            const float nx = dx / norm, ny = dy / norm, nz = dz / norm;
            float value = 0.0f;
            for (uint32_t c = 0; c < 3u; ++c) {
                value += color_grads[i * 3u + c] * sh_c1 *
                         (-ny * coeff(i, 0u, c) + nz * coeff(i, 1u, c) - nx * coeff(i, 2u, c));
            }
            return value;
        };
        constexpr float eps = 1e-3f;
        const std::array expected_dir_grad{
            (reference(x0 + eps, y0, z0) - reference(x0 - eps, y0, z0)) / (2.0f * eps),
            (reference(x0, y0 + eps, z0) - reference(x0, y0 - eps, z0)) / (2.0f * eps),
            (reference(x0, y0, z0 + eps) - reference(x0, y0, z0 - eps)) / (2.0f * eps)};
        for (uint32_t axis = 0; axis < 3u; ++axis) {
            direction_gradient_error = std::max(direction_gradient_error,
                                                std::abs(actual_dir_grads.ptr<float>()[i * 3u + axis] - expected_dir_grad[axis]));
        }
    }
    EXPECT_LT(coefficient_gradient_error, 1e-6f);
    EXPECT_LT(direction_gradient_error, 2e-3f);
    EXPECT_EQ(active_degree, 1u);
    EXPECT_EQ(layout_degree, 3u);
}

TEST_F(GsplatRasterizerTest, GutDepthModesMatchSingleSplatCpuCompositing) {
    constexpr int width = 32;
    constexpr int height = 32;
    constexpr size_t center = (height / 2) * width + width / 2;
    constexpr float camera_depth = 3.0f;
    auto camera = make_camera(width, height);
    auto splat = make_visible_splat(1);
    splat->means_raw().fill_(0.0f);
    auto background = Tensor::zeros({3u}, Device::CUDA);

    struct ModeCase {
        GsplatRenderMode mode;
        bool returns_rgb;
        bool returns_expected_depth;
    };
    const std::array cases{
        ModeCase{GsplatRenderMode::D, false, false},
        ModeCase{GsplatRenderMode::ED, false, true},
        ModeCase{GsplatRenderMode::RGB_D, true, false},
        ModeCase{GsplatRenderMode::RGB_ED, true, true}};

    for (const auto& mode_case : cases) {
        auto result = gsplat_rasterize_forward(
            camera, *splat, background, 0, 0, 0, 0, 1.0f, false,
            mode_case.mode, /*use_gut=*/true);
        ASSERT_TRUE(result.has_value()) << result.error();
        auto output = std::move(result->first);
        auto context = std::move(result->second);
        const auto alpha = output.alpha.cpu();
        const float opacity = alpha.ptr<float>()[center];
        ASSERT_GT(opacity, 0.1f) << "fixture's center ray must hit the splat";
        ASSERT_TRUE(output.depth.is_valid());
        const auto depth = output.depth.cpu();
        // CPU reference: a single constant-depth splat contributes z * alpha;
        // expected depth divides that accumulated contribution by alpha.
        const float expected = mode_case.returns_expected_depth ? camera_depth : camera_depth * opacity;
        EXPECT_NEAR(depth.ptr<float>()[center], expected, 1e-4f)
            << "render_mode=" << static_cast<int>(mode_case.mode);
        if (mode_case.returns_rgb) {
            ASSERT_TRUE(output.image.is_valid());
            EXPECT_EQ(output.image.shape()[0], 3u);
        }
        release_ctx_arena(context);
    }
}

TEST_F(GsplatRasterizerTest, InferenceWrapper) {
    // Test the convenience wrapper
    EXPECT_NO_THROW({
        auto output = gsplat_rasterize(*camera_, *splat_data_, bg_color_);
        EXPECT_TRUE(output.image.is_valid());
    });
}

// The gsplat intersection buffers are grow-only thread-local storage; a second
// same-size forward must not allocate them again.
TEST_F(GsplatRasterizerTest, SteadyStateSecondForwardHasZeroIsectAllocs) {
    // Visible fixture so n_isects > 0 and the isect/sort path runs.
    auto camera = make_camera(64, 64);
    auto splat = make_visible_splat(32);
    auto bg = Tensor::zeros({3}, Device::CUDA);

    auto run_once = [&]() {
        auto r = gsplat_rasterize_forward(
            camera, *splat, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB,
            /*use_gut=*/true);
        ASSERT_TRUE(r.has_value()) << r.error();
        ASSERT_GT(r->second.n_isects, 0)
            << "fixture must produce intersections so the isect path runs";
        release_ctx_arena(r->second);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    };

    // Warmup: arena + TLS image caches + first isect/sort/CUB growth.
    run_once();
    // Second pass at same size — may still finish residual growth; absorb it.
    {
        const auto snap = alloc_counter::snapshot();
        run_once();
        (void)alloc_counter::delta_since(snap);
    }

    // Steady-state third forward: high-water pools must issue 0 driver allocs.
    const auto snap2 = alloc_counter::snapshot();
    run_once();
    const auto delta2 = alloc_counter::delta_since(snap2);
    EXPECT_EQ(delta2, 0u)
        << "steady-state gsplat forward at fixed size must issue 0 real device "
           "allocs (isect_ids, flatten_ids, sort pairs, CUB WS, cum_tiles are "
           "grow-only). Observed delta="
        << delta2;
}

TEST_F(GsplatRasterizerTest, GutModeSteadyStateAllocs) {
    auto camera = make_camera(128, 128);
    auto splat = make_visible_splat(256);
    auto bg = Tensor::zeros({3}, Device::CUDA);

    constexpr int kWarmup = 5;
    constexpr int kIters = 30;

    for (int i = 0; i < kWarmup; ++i) {
        auto r = gsplat_rasterize_forward(
            camera, *splat, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(r.has_value()) << r.error();
        release_ctx_arena(r->second);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::uint64_t allocs = 0;
    for (int i = 0; i < kIters; ++i) {
        const auto snap = alloc_counter::snapshot();
        auto r = gsplat_rasterize_forward(
            camera, *splat, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(r.has_value()) << r.error();
        ASSERT_GT(r->second.n_isects, 0);
        release_ctx_arena(r->second);
        allocs += alloc_counter::delta_since(snap);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const double allocs_per = static_cast<double>(allocs) / static_cast<double>(kIters);

    // Steady high-water: average allocs per forward should be ~0.
    EXPECT_LT(allocs_per, 0.5)
        << "gut steady-state should not touch the driver every forward";
}

// gut/gsplat forward+backward with default quant ON + sh_degree>0.
// Forward and backward retain the resident q16 storage.
TEST(GsplatRasterizerQuantTest, GutForwardBackwardWithDefaultQuantAndShDegree) {
    // Default flags: quant ON (no force-off).
    lfs::training::sh_value::set_sh_value_quant_enabled_for_testing(true);

    auto camera = make_camera(64, 64);
    constexpr size_t n = 24;
    constexpr int sh_degree = 3;
    constexpr size_t rest = 15;

    std::vector<float> means(n * 3, 0.0f);
    std::vector<float> rots(n * 4, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        means[i * 3 + 0] = (static_cast<float>(i % 5) * 0.3f) - 0.6f;
        means[i * 3 + 1] = (static_cast<float>(i / 5) * 0.3f) - 0.6f;
        means[i * 3 + 2] = 0.0f;
        rots[i * 4] = 1.0f;
    }
    auto shN = Tensor::full({n, rest, size_t{3}}, 0.05f, Device::CUDA);
    auto splat = SplatData(
        sh_degree,
        Tensor::from_vector(means, {n, size_t{3}}, Device::CUDA),
        Tensor::full({n, size_t{1}, size_t{3}}, 0.5f, Device::CUDA),
        std::move(shN),
        Tensor::full({n, size_t{3}}, -2.0f, Device::CUDA),
        Tensor::from_vector(rots, {n, size_t{4}}, Device::CUDA),
        Tensor::full({n, size_t{1}}, 2.0f, Device::CUDA),
        1.0f);
    ASSERT_TRUE(lfs::training::sh_value::apply_shN_value_quant(splat));
    ASSERT_TRUE(splat.shN_value_quantized());

    AdamConfig cfg;
    cfg.lr = 1e-3f;
    cfg.initial_capacity = n * 2;
    AdamOptimizer opt(splat, cfg);
    opt.allocate_gradients(n * 2);

    auto bg = Tensor::zeros({3}, Device::CUDA);
    auto result = gsplat_rasterize_forward(
        camera, splat, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB,
        /*use_gut=*/true);
    ASSERT_TRUE(result.has_value()) << result.error();
    auto& [output, ctx] = *result;
    ASSERT_TRUE(ctx.shN.is_valid());
    EXPECT_EQ(ctx.shN.dtype(), DataType::Float16);
    EXPECT_EQ(ctx.shN.data_ptr(), splat.shN().data_ptr());

    auto grad_image = Tensor::ones_like(output.image);
    auto grad_alpha = Tensor::zeros_like(output.alpha);
    ASSERT_NO_THROW({
        gsplat_rasterize_backward(ctx, grad_image, grad_alpha, splat, opt, Tensor{});
    });

    // Arena cleanup
    ctx.isect_ids_ptr = nullptr;
    ctx.flatten_ids_ptr = nullptr;
    GlobalArenaManager::instance().get_arena().end_frame(ctx.frame_id, ctx.stream);

    lfs::training::sh_value::set_sh_value_quant_enabled_for_testing(std::nullopt);
}

TEST(GsplatRasterizerQuantTest, RejectsFloat16ShRestWithoutQ16Bounds) {
    auto camera = make_camera(32, 32);
    constexpr size_t n = 4;
    constexpr size_t rest = 3;

    std::vector<float> rotations(n * 4, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        rotations[i * 4] = 1.0f;
    }
    auto splat = SplatData(
        1,
        Tensor::zeros({n, size_t{3}}, Device::CUDA),
        Tensor::full({n, size_t{1}, size_t{3}}, 0.5f, Device::CUDA),
        Tensor::full({n, rest, size_t{3}}, 0.05f, Device::CUDA),
        Tensor::full({n, size_t{3}}, -2.0f, Device::CUDA),
        Tensor::from_vector(rotations, {n, size_t{4}}, Device::CUDA),
        Tensor::full({n, size_t{1}}, 2.0f, Device::CUDA),
        1.0f);
    // Canonical construction currently accepts Float32 only. Convert the valid
    // resident float4 swizzle afterward to model the viewer's IEEE-f16 storage
    // without q16 bounds.
    splat.shN() = splat.shN().to(DataType::Float16);
    ASSERT_EQ(splat.shN().dtype(), DataType::Float16);
    ASSERT_FALSE(splat.shN_value_quantized());

    auto background = Tensor::zeros({3}, Device::CUDA);
    try {
        (void)gsplat_rasterize_forward(
            camera, splat, background, 0, 0, 0, 0, 1.0f, false,
            GsplatRenderMode::RGB, /*use_gut=*/true);
        FAIL() << "gsplat accepted non-q16 Float16 SH-rest";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string_view(error.what()).find("unsupported SH-rest storage"),
                  std::string_view::npos);
    }
}

TEST(GsplatRasterizerEdgeScores, GutFusedScoresRespectEdgeMapAndCameraModel) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        GTEST_SKIP() << "CUDA device unavailable";
    }

    auto run = [](Camera camera, const Tensor& edge_map) {
        auto splat = make_visible_splat(32);
        AdamConfig cfg;
        cfg.lr = 1e-3f;
        cfg.initial_capacity = 64;
        AdamOptimizer optimizer(*splat, cfg);
        optimizer.allocate_gradients(64);
        auto background = Tensor::zeros({3}, Device::CUDA);
        auto scores = Tensor::zeros({32}, Device::CUDA);

        auto result = gsplat_rasterize_forward(
            camera, *splat, background, 0, 0, 0, 0, 1.0f, false,
            GsplatRenderMode::RGB, true);
        EXPECT_TRUE(result.has_value()) << result.error();
        if (!result) {
            return scores.cpu();
        }
        auto output = std::move(result->first);
        auto context = std::move(result->second);
        if (context.n_isects == 0) {
            ADD_FAILURE() << "fixture must produce intersections";
            return scores.cpu();
        }
        auto grad_image = Tensor::ones_like(output.image);
        auto grad_alpha = Tensor::zeros_like(output.alpha);
        gsplat_rasterize_backward(
            context, grad_image, grad_alpha, *splat, optimizer, Tensor{}, edge_map, scores);
        return scores.cpu();
    };

    const auto pinhole_ones = run(make_camera(64, 64), Tensor::ones({64, 64}, Device::CUDA));
    bool has_positive = false;
    for (size_t i = 0; i < static_cast<size_t>(pinhole_ones.numel()); ++i) {
        const float value = pinhole_ones.ptr<float>()[i];
        ASSERT_TRUE(std::isfinite(value));
        ASSERT_GE(value, 0.0f);
        has_positive |= value > 0.0f;
    }
    EXPECT_TRUE(has_positive);

    const auto pinhole_zeros = run(make_camera(64, 64), Tensor::zeros({64, 64}, Device::CUDA));
    for (size_t i = 0; i < static_cast<size_t>(pinhole_zeros.numel()); ++i) {
        EXPECT_FLOAT_EQ(pinhole_zeros.ptr<float>()[i], 0.0f);
    }

    const auto fisheye_ones = run(make_fisheye_camera(64, 64), Tensor::ones({64, 64}, Device::CUDA));
    bool fisheye_has_positive = false;
    for (size_t i = 0; i < static_cast<size_t>(fisheye_ones.numel()); ++i) {
        const float value = fisheye_ones.ptr<float>()[i];
        ASSERT_TRUE(std::isfinite(value));
        ASSERT_GE(value, 0.0f);
        fisheye_has_positive |= value > 0.0f;
    }
    EXPECT_TRUE(fisheye_has_positive);
}

TEST(GsplatRasterizerEdgeScores, GutAndFastGsHavePositiveScoreCorrelation) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        GTEST_SKIP() << "CUDA device unavailable";
    }

    constexpr int width = 64;
    constexpr int height = 64;
    constexpr int count = 32;
    auto camera = make_camera(width, height);
    const auto edge_map = Tensor::ones({height, width}, Device::CUDA);

    auto gut_model = make_visible_splat(count);
    AdamConfig gut_config;
    gut_config.lr = 1e-3f;
    gut_config.initial_capacity = 64;
    AdamOptimizer gut_optimizer(*gut_model, gut_config);
    gut_optimizer.allocate_gradients(64);
    auto background = Tensor::zeros({3}, Device::CUDA);
    auto gut_scores = Tensor::zeros({count}, Device::CUDA);
    auto gut_result = gsplat_rasterize_forward(
        camera, *gut_model, background, 0, 0, 0, 0, 1.0f, false,
        GsplatRenderMode::RGB, true);
    ASSERT_TRUE(gut_result.has_value()) << gut_result.error();
    auto gut_output = std::move(gut_result->first);
    auto gut_context = std::move(gut_result->second);
    gsplat_rasterize_backward(
        gut_context, Tensor::ones_like(gut_output.image), Tensor::zeros_like(gut_output.alpha),
        *gut_model, gut_optimizer, Tensor{}, edge_map, gut_scores);

    auto fast_model = make_visible_splat(count);
    AdamOptimizer fast_optimizer(*fast_model, gut_config);
    fast_optimizer.allocate_gradients(64);
    auto fast_result = fast_rasterize_forward(
        camera, *fast_model, background, 0, 0, 0, 0, false);
    ASSERT_TRUE(fast_result.has_value()) << lfs::format_for_developer(fast_result.error());
    auto fast_output = std::move(fast_result->first);
    auto fast_context = std::move(fast_result->second);
    auto fast_scores = Tensor::zeros({count}, Device::CUDA);
    FastGSFusedExtraGradients fused;
    fused.edge_weight_map = edge_map.ptr<float>();
    fused.edge_score_out = fast_scores.ptr<float>();
    fast_rasterize_backward(
        fast_context, Tensor::ones_like(fast_output.image), *fast_model, fast_optimizer,
        Tensor{}, Tensor{}, DensificationType::None, 0, fused);

    const auto gut_cpu = gut_scores.cpu();
    const auto fast_cpu = fast_scores.cpu();
    float gut_mean = 0.0f;
    float fast_mean = 0.0f;
    for (int i = 0; i < count; ++i) {
        gut_mean += gut_cpu.ptr<float>()[i];
        fast_mean += fast_cpu.ptr<float>()[i];
    }
    gut_mean /= static_cast<float>(count);
    fast_mean /= static_cast<float>(count);
    float covariance = 0.0f;
    float gut_variance = 0.0f;
    float fast_variance = 0.0f;
    for (int i = 0; i < count; ++i) {
        const float gut_delta = gut_cpu.ptr<float>()[i] - gut_mean;
        const float fast_delta = fast_cpu.ptr<float>()[i] - fast_mean;
        covariance += gut_delta * fast_delta;
        gut_variance += gut_delta * gut_delta;
        fast_variance += fast_delta * fast_delta;
    }
    ASSERT_GT(gut_variance, 0.0f);
    ASSERT_GT(fast_variance, 0.0f);
    const float correlation = covariance / std::sqrt(gut_variance * fast_variance);
    EXPECT_GT(correlation, 0.75f);
}

namespace {
    // Splats whose scales lie in [e^log_scale, e^(log_scale + 1.53)], in front of make_camera (f = 500, depth 2.7
    // to 3.3), so their screen sigma is about 167 times the scale.
    std::unique_ptr<SplatData> make_mixed_size_splat(int n, float log_scale, float log_scale_span) {
        std::vector<float> means, sh0, scaling, rotation, opacity;
        uint32_t s = 0x5EED3940u;
        auto rnd = [&]() {
            s = s * 1664525u + 1013904223u;
            return static_cast<float>(s >> 8) * (1.0f / 16777216.0f);
        };
        for (int i = 0; i < n; ++i) {
            means.insert(means.end(), {rnd() * 0.5f - 0.25f, rnd() * 0.34f - 0.17f, rnd() * 0.6f - 0.3f});
            sh0.insert(sh0.end(), {rnd() * 0.8f + 0.1f, rnd() * 0.8f + 0.1f, rnd() * 0.8f + 0.1f});
            const float base = log_scale + log_scale_span * rnd();
            scaling.insert(scaling.end(), {base + rnd() * 0.6f, base + rnd() * 0.6f, base + rnd() * 0.6f});
            rotation.insert(rotation.end(), {0.7f + rnd(), rnd() * 0.4f - 0.2f, rnd() * 0.4f - 0.2f, rnd() * 0.4f - 0.2f});
            opacity.push_back(0.5f + rnd() * 2.0f);
        }
        const auto rows = static_cast<size_t>(n);
        return std::make_unique<SplatData>(
            0, Tensor::from_vector(means, {rows, 3}, Device::CUDA), Tensor::from_vector(sh0, {rows, 1, 3}, Device::CUDA),
            Tensor::zeros({rows, 0, 3}, Device::CUDA), Tensor::from_vector(scaling, {rows, 3}, Device::CUDA),
            Tensor::from_vector(rotation, {rows, 4}, Device::CUDA), Tensor::from_vector(opacity, {rows}, Device::CUDA), 1.0f);
    }

    double mean_abs_diff(const Tensor& a, const Tensor& b) {
        const auto ac = a.cpu();
        const auto bc = b.cpu();
        EXPECT_EQ(ac.numel(), bc.numel());
        double sum = 0.0;
        for (size_t i = 0; i < ac.numel(); ++i)
            sum += std::abs(static_cast<double>(ac.ptr<float>()[i]) - bc.ptr<float>()[i]);
        return sum / static_cast<double>(ac.numel());
    }

    double image_sum(const Tensor& image) {
        const auto host = image.cpu();
        double sum = 0.0;
        for (size_t i = 0; i < host.numel(); ++i)
            sum += host.ptr<float>()[i];
        return sum;
    }

    // A single splat; scales and quaternion as given, opacity logit 0.
    SplatData make_single_splat(const std::array<float, 3>& mean, const std::array<float, 3>& log_scales,
                                const std::array<float, 4>& quat) {
        return SplatData(0, Tensor::from_vector({mean[0], mean[1], mean[2]}, {1, 3}, Device::CUDA),
                         Tensor::full({1, 1, 3}, .5f, Device::CUDA), Tensor::zeros({1, 0, 3}, Device::CUDA),
                         Tensor::from_vector({log_scales[0], log_scales[1], log_scales[2]}, {1, 3}, Device::CUDA),
                         Tensor::from_vector({quat[0], quat[1], quat[2], quat[3]}, {1, 4}, Device::CUDA),
                         Tensor::from_vector({0.f}, {1}, Device::CUDA), 1.f);
    }
} // namespace

// GUT with the mip filter against FastGS with the filter, by splat size. The GUT kernel is the 3D Gaussian along
// each pixel ray, FastGS splats the EWA 2D Gaussian, so the two never agree exactly; the filter must bring GUT
// clearly closer to FastGS's filtered image than GUT ignoring the setting, most of all for sub-pixel splats.
TEST_F(GsplatRasterizerTest, GutMipFilterMatchesFastGsMipFilter) {
    auto camera = make_camera(96, 64);
    auto bg = Tensor::zeros({3}, Device::CUDA);
    auto compare = [&](SplatData& model) {
        auto render = [&](const bool gut, const bool mip_filter) {
            auto output = gut ? gsplat_rasterize(camera, model, bg, 1.0f, mip_filter, GsplatRenderMode::RGB, true)
                              : fast_rasterize(camera, model, bg, mip_filter);
            return output.image.clone();
        };
        const auto fast_mip = render(false, true);
        return std::array{mean_abs_diff(render(false, false), render(true, false)),
                          mean_abs_diff(fast_mip, render(true, true)), mean_abs_diff(fast_mip, render(true, false))};
    };
    auto mixed = make_mixed_size_splat(400, -8.0f, 4.0f);
    const auto [plain, filtered, ignored] = compare(*mixed);
    std::cout << "mean |fastgs - gsplat|: plain=" << plain << " mip=" << filtered << " mip ignored=" << ignored << std::endl;
    EXPECT_LE(filtered, plain);
    EXPECT_GT(ignored, 2.0 * filtered);
    for (float log_scale = -8.0f; log_scale < -2.5f; log_scale += 1.0f) {
        auto band = make_mixed_size_splat(400, log_scale, 0.93f);
        const auto [band_plain, band_filtered, band_ignored] = compare(*band);
        const double sigma_px = 500.0 / 3.0 * std::exp(log_scale);
        std::cout << "sigma " << sigma_px << " to " << sigma_px * std::exp(1.53) << " px: plain=" << band_plain
                  << " mip=" << band_filtered << " mip ignored=" << band_ignored << std::endl;
        EXPECT_LE(band_filtered, band_ignored) << "sigma from " << sigma_px << " px";
        if (sigma_px * std::exp(1.53) < 2.0)
            EXPECT_LE(2.0 * band_filtered, band_ignored) << "sigma from " << sigma_px << " px";
    }
}

// What the filter is for: a sub-pixel splat moved across a pixel. Without the filter the pixel grid samples its
// narrow kernel and the rendered sum swings with the offset; with it the swing shrinks to that of FastGS's filter
// (a sampled Gaussian of variance v swings about 4 exp(-2 pi^2 v), 6 % at v = 0.35^2 + 0.1 px^2) and the sums match.
TEST_F(GsplatRasterizerTest, GutMipFilterKeepsSubPixelSplatSumAcrossOffsets) {
    auto camera = make_camera(16, 16); // f = 500, principal point (8, 8), splat depth 3
    auto bg = Tensor::zeros({3}, Device::CUDA);
    const float log_scale = std::log(0.35f * 3.f / 500.f); // sigma 0.35 px
    std::vector<double> plain, filtered, fast;
    for (int k = 0; k < 8; ++k) {
        const float offset_px = 0.125f * static_cast<float>(k);
        auto splat = make_single_splat({offset_px * 3.f / 500.f, 0.25f * 3.f / 500.f, 0.f},
                                       {log_scale, log_scale, log_scale}, {1.f, 0.f, 0.f, 0.f});
        plain.push_back(image_sum(gsplat_rasterize(camera, splat, bg, 1.f, false, GsplatRenderMode::RGB, true).image));
        filtered.push_back(image_sum(gsplat_rasterize(camera, splat, bg, 1.f, true, GsplatRenderMode::RGB, true).image));
        fast.push_back(image_sum(fast_rasterize(camera, splat, bg, true).image));
    }
    auto swing = [](const std::vector<double>& v) {
        const auto [lo, hi] = std::minmax_element(v.begin(), v.end());
        return (*hi - *lo) / *hi;
    };
    std::cout << "sum swing over offsets: plain=" << swing(plain) << " mip=" << swing(filtered)
              << " fastgs mip=" << swing(fast) << std::endl;
    EXPECT_GT(swing(plain), 0.1);
    EXPECT_LT(swing(filtered), 0.08);
    EXPECT_LT(4.0 * swing(filtered), swing(plain));
    for (size_t k = 0; k < fast.size(); ++k)
        EXPECT_NEAR(filtered[k] / fast[k], 1.0, 0.02) << "offset " << 0.125 * static_cast<double>(k) << " px";
}

// Gradients with the filter on against central differences of the rendered, weighted image. The backward holds the
// per-camera world variance sigma2 and the opacity compensation c constant, so the comparison removes what flows
// through them: numeric = FD(loss) - dL/dc * FD(c) - dL/dsigma2 * FD(sigma2). dL/dc follows from the opacity
// (the loss sees c only through sigmoid(o) * c), and dL/dsigma2 from the scales (it adds to every squared scale):
// dL/dsigma2 = sum_i (FD_i(loss) - dL/dc * FD_i(c)) / (2 s_i^2) over the log scales i.
TEST_F(GsplatRasterizerTest, GutMipFilterGradientsMatchFiniteDifferences) {
    constexpr size_t w = 64, h = 64;
    auto camera = make_camera(w, h); // f = 500
    const std::array<float, 3> log_scales = {-5.5f, -6.2f, -4.8f};
    auto splat = make_single_splat({.02f, -.015f, .3f}, log_scales, {1.f, .08f, -.05f, .3f});
    auto bg = Tensor::zeros({3}, Device::CUDA);

    // Pixels near the 1/255 alpha cut get no weight: a step of the mean moves the cut across pixels, and the steps
    // in the rendered sum would swamp the central differences. Weighted pixels keep alpha above 8/255.
    const auto alpha0 = gsplat_rasterize(camera, splat, bg, 1.f, true, GsplatRenderMode::RGB, true).alpha.cpu();
    std::vector<float> weights(3 * w * h);
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = alpha0.ptr<float>()[i % (w * h)] > 8.f / 255.f
                         ? std::sin(0.37f * static_cast<float>(i % w) + 0.23f * static_cast<float>(i / w % h) +
                                    static_cast<float>(i / (w * h)))
                         : 0.f;
    const auto grad_image = Tensor::from_vector(weights, {3, h, w}, Device::CUDA);
    auto objective = [&]() {
        const auto image = gsplat_rasterize(camera, splat, bg, 1.f, true, GsplatRenderMode::RGB, true).image.cpu();
        double sum = 0.0;
        for (size_t i = 0; i < weights.size(); ++i)
            sum += static_cast<double>(weights[i]) * image.ptr<float>()[i];
        return sum;
    };
    auto mip_terms = [&]() {
        auto result = gsplat_rasterize_forward(camera, splat, bg, 0, 0, 0, 0, 1.f, true, GsplatRenderMode::RGB, true);
        EXPECT_TRUE(result.has_value());
        std::array<float, 2> values{};
        EXPECT_NE(result->second.dilations_ptr, nullptr);
        EXPECT_EQ(cudaMemcpy(&values[0], result->second.compensations_ptr, sizeof(float), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(cudaMemcpy(&values[1], result->second.dilations_ptr, sizeof(float), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        release_ctx_arena(result->second);
        return values;
    };
    auto central_difference = [&](Tensor& param, const size_t j, auto&& f, const float eps = 1e-3f) {
        const float original = param.cpu().ptr<float>()[j];
        float v = original + eps;
        EXPECT_EQ(cudaMemcpy(param.ptr<float>() + j, &v, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        const double plus = f();
        v = original - eps;
        EXPECT_EQ(cudaMemcpy(param.ptr<float>() + j, &v, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        const double minus = f();
        EXPECT_EQ(cudaMemcpy(param.ptr<float>() + j, &original, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        return (plus - minus) / (2.0 * eps);
    };
    auto compensation = [&]() { return static_cast<double>(mip_terms()[0]); };
    auto sigma2 = [&]() { return static_cast<double>(mip_terms()[1]); };
    const double compensation0 = compensation();
    // Near the optical axis sigma2 is 0.1 px^2 at depth 3.3 and f = 500 (forward differences: 0.5 % slack).
    const double expected_sigma2 = 0.1 * (3.3 / 500.0) * (3.3 / 500.0);
    EXPECT_NEAR(sigma2(), expected_sigma2, 5e-3 * expected_sigma2);
    EXPECT_LT(compensation0, 0.99);

    AdamConfig cfg;
    cfg.initial_capacity = 1;
    AdamOptimizer opt(splat, cfg);
    opt.allocate_gradients(1);
    auto result = gsplat_rasterize_forward(camera, splat, bg, 0, 0, 0, 0, 1.f, true, GsplatRenderMode::RGB, true);
    ASSERT_TRUE(result.has_value()) << result.error();
    gsplat_rasterize_backward(result->second, grad_image, Tensor::zeros_like(result->first.alpha), splat, opt);

    const double numeric_opacity = central_difference(splat.opacity_raw(), 0, objective);
    std::cout << "opacity: analytic " << opt.get_grad(ParamType::Opacity).cpu().ptr<float>()[0] << ", numeric "
              << numeric_opacity << "; sigma2 " << sigma2() << " (expected " << expected_sigma2 << "), c " << compensation0
              << std::endl;
    EXPECT_NEAR(opt.get_grad(ParamType::Opacity).cpu().ptr<float>()[0], numeric_opacity, 1e-3 * std::abs(numeric_opacity));
    const double dloss_dcompensation = 2.0 * numeric_opacity / compensation0; // sigmoid(0) / sigmoid'(0) = 2
    double dloss_dsigma2 = 0.0;
    std::array<double, 3> scale_numeric{};
    for (size_t j = 0; j < 3; ++j) {
        scale_numeric[j] = central_difference(splat.scaling_raw(), j, objective) -
                           dloss_dcompensation * central_difference(splat.scaling_raw(), j, compensation);
        dloss_dsigma2 += scale_numeric[j] / (2.0 * std::exp(2.0 * log_scales[j]));
    }
    auto check = [&](ParamType type, const size_t j, const double numeric, const char* name) {
        const float analytic = opt.get_grad(type).cpu().ptr<float>()[j];
        std::cout << name << " " << j << ": analytic " << analytic << ", numeric " << numeric << std::endl;
        // The floor is float noise: the ray distance cancels |o - mu| / s ~ 800 down to a few units.
        EXPECT_NEAR(analytic, numeric, 5e-3 + .05 * std::abs(numeric)) << name << " component " << j;
    };
    for (size_t j = 0; j < 3; ++j)
        check(ParamType::Scaling, j, scale_numeric[j], "log scale");
    for (size_t j = 0; j < 4; ++j)
        check(ParamType::Rotation, j,
              central_difference(splat.rotation_raw(), j, objective) -
                  dloss_dcompensation * central_difference(splat.rotation_raw(), j, compensation),
              "rotation");
    constexpr float mean_step = 2.5e-4f; // 0.04 px: the filtered splat is only 0.4 px wide along its thinnest axis
    for (size_t j = 0; j < 3; ++j)
        check(ParamType::Means, j,
              central_difference(splat.means(), j, objective, mean_step) -
                  dloss_dcompensation * central_difference(splat.means(), j, compensation, mean_step) -
                  dloss_dsigma2 * central_difference(splat.means(), j, sigma2, mean_step),
              "mean");
}

// These count checks do not allocate tensors or call CUDA.
TEST(GsplatIntersectionCount, AcceptsNonnegativeAggregateCounts) {
    for (const int64_t count : {int64_t{0}, int64_t{1}, gsplat_lfs::kMaxIntersectionCount,
                                gsplat_lfs::kMaxIntersectionCount + 1, int64_t{2241098778},
                                std::numeric_limits<int64_t>::max()}) {
        EXPECT_TRUE(gsplat_lfs::validate_intersection_count(count)) << count;
    }
}

TEST(GsplatIntersectionCount, RejectsNegativeCount) {
    for (const int64_t count : {int64_t{-1}, std::numeric_limits<int64_t>::min()}) {
        const auto status = gsplat_lfs::validate_intersection_count(count);
        ASSERT_FALSE(status);
        EXPECT_EQ(status.error().code(), lfs::ErrorCode::Internal);
    }
}

TEST(GsplatIntersectionCount, RoundedCapacityCannotOverflowSignedSortCount) {
    const size_t limit = static_cast<size_t>(gsplat_lfs::kMaxIntersectionCount);
    EXPECT_EQ(gsplat_lfs::intersection_sort_capacity(0, limit), 0u);
    EXPECT_EQ(gsplat_lfs::intersection_sort_capacity(1024, limit), 1024u);
    EXPECT_EQ(gsplat_lfs::intersection_sort_capacity(limit, limit), limit);
    EXPECT_EQ(gsplat_lfs::intersection_sort_capacity(limit + 1, limit), limit);
    EXPECT_EQ(gsplat_lfs::intersection_sort_capacity(limit + 65536, limit), limit);
    EXPECT_EQ(gsplat_lfs::intersection_sort_capacity(limit + 65536, 1024), 1024u);
    EXPECT_EQ(gsplat_lfs::intersection_sort_capacity(512, 1024), 512u);
    EXPECT_EQ(gsplat_lfs::intersection_sort_capacity(limit + 65536, limit + 65536), limit);
}

TEST(GsplatRasterizerTestPositive, AggregateIntersectionsRenderOnColdAndWarmCache) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        GTEST_SKIP() << "CUDA device unavailable";
    }
    struct CacheCleanup {
        ~CacheCleanup() { (void)gsplat_lfs::release_intersect_thread_local_cache(); }
    } cleanup;

    // Preserve #2185's 32769-splat / 256x256-tile fixture and exact pair count.
    // Project coincident splats across the full grid, then exercise the production
    // partitioner and renderer. 64 copies already saturate every pixel, providing
    // an independent unbatched reference for the large frame.
    constexpr uint32_t n = 32769;
    constexpr uint32_t tiles = 256;
    constexpr int64_t count = int64_t{n} * tiles * tiles;
    static_assert(count == 2147549184LL);
    auto make_model = [](size_t size) {
        auto rotations = Tensor::zeros({size, 4}, Device::CPU);
        for (size_t i = 0; i < size; ++i)
            rotations.ptr<float>()[4 * i] = 1.f;
        return SplatData(0, Tensor::zeros({size, 3}, Device::CUDA),
                         Tensor::full({size, 1, 3}, 0.5f, Device::CUDA),
                         Tensor::zeros({size, 0, 3}, Device::CUDA),
                         Tensor::zeros({size, 3}, Device::CUDA),
                         rotations.to(Device::CUDA), Tensor::full({size}, 2.f, Device::CUDA), 1.f);
    };
    auto model = make_model(n);
    auto reference_model = make_model(64);
    auto R = Tensor::eye(3, Device::CUDA);
    auto T = Tensor::from_vector({0.f, 0.f, 3.f}, {3}, Device::CUDA);
    Camera camera(R, T, 5000.f, 5000.f, 2048.f, 2048.f, Tensor(), Tensor(),
                  lfs::core::CameraModelType::PINHOLE, "aggregate_2185", "",
                  std::filesystem::path{}, 4096, 4096, 0);
    auto background = Tensor::full({3}, 0.25f, Device::CUDA);
    auto render = [&](SplatData& splats) {
        return gsplat_rasterize_forward(camera, splats, background,
                                        0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
    };
    auto reference = render(reference_model);
    ASSERT_TRUE(reference.has_value()) << reference.error();
    ASSERT_TRUE(reference->second.batches.empty());
    auto reference_image = reference->first.image.clone();
    auto reference_alpha = reference->first.alpha.clone();
    auto reference_image_cpu = reference_image.cpu();
    auto reference_alpha_cpu = reference_alpha.cpu();
    bool saturated_reference = true;
    for (size_t i = 0; i < reference_alpha_cpu.numel(); ++i) {
        const float alpha = reference_alpha_cpu.ptr<float>()[i];
        saturated_reference = saturated_reference && std::isfinite(alpha) && alpha > 0.999f && alpha < 1.f;
    }
    ASSERT_TRUE(saturated_reference);
    release_ctx_arena(reference->second);
    reference = {};

    for (const bool warm : {false, true}) {
        SCOPED_TRACE(warm ? "warm cache" : "cold cache");
        ASSERT_TRUE(gsplat_lfs::release_intersect_thread_local_cache());
        if (warm) {
            auto seed = render(reference_model);
            ASSERT_TRUE(seed.has_value()) << seed.error();
            ASSERT_TRUE(seed->second.batches.empty());
            release_ctx_arena(seed->second);
        }
        auto result = render(model);
        ASSERT_TRUE(result.has_value()) << result.error();
        EXPECT_EQ(result->second.n_isects, count);
        ASSERT_GT(result->second.batches.size(), 1u);
        int64_t sum = 0;
        uint32_t next_tile = 0;
        for (const auto& batch : result->second.batches) {
            EXPECT_EQ(batch.tiles.begin, next_tile);
            EXPECT_GT(batch.tiles.end, batch.tiles.begin);
            EXPECT_EQ(batch.count, int64_t{n} * (batch.tiles.end - batch.tiles.begin));
            EXPECT_LE(batch.count, gsplat_lfs::kMaxIntersectionCount);
            sum += batch.count;
            next_tile = batch.tiles.end;
        }
        EXPECT_EQ(sum, count);
        EXPECT_EQ(next_tile, tiles * tiles);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        auto image_cpu = result->first.image.cpu();
        auto alpha_cpu = result->first.alpha.cpu();
        EXPECT_EQ(std::memcmp(reference_image_cpu.ptr<float>(), image_cpu.ptr<float>(),
                              image_cpu.numel() * sizeof(float)),
                  0);
        EXPECT_EQ(std::memcmp(reference_alpha_cpu.ptr<float>(), alpha_cpu.ptr<float>(),
                              alpha_cpu.numel() * sizeof(float)),
                  0);
        std::cout << "#2185 " << (warm ? "warm" : "cold") << " pairs=" << sum
                  << " batches=" << result->second.batches.size()
                  << " RGB/alpha match unbatched reference" << std::endl;
        release_ctx_arena(result->second);
    }
}

TEST(GsplatRasterizerErrors, GutArenaExhaustionPreservesTypedResourceError) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        GTEST_SKIP() << "CUDA device unavailable";
    }

    lfs::core::RasterizerMemoryArena::Config config;
    config.virtual_size = 64ULL << 20;
    config.max_physical = 4ULL << 10;
    config.granularity = 4ULL << 10;
    config.enable_vmm = false;
    auto& manager = lfs::core::GlobalArenaManager::instance();
    manager.reconfigure_for_testing(config);

    auto camera = make_camera(64, 64);
    auto splat = make_visible_splat(32);
    auto background = Tensor::zeros({3}, Device::CUDA);
    bool caught_typed_resource_error = false;
    try {
        (void)gsplat_rasterize_forward(
            camera, *splat, background, 0, 0, 0, 0, 1.0f, false,
            GsplatRenderMode::RGB, true);
    } catch (const lfs::Exception& exception) {
        caught_typed_resource_error =
            exception.error().code() == lfs::ErrorCode::ResourceExhausted &&
            exception.error().detail().find("gsplat forward arena allocation failed") !=
                std::string::npos;
    }
    manager.reset();
    EXPECT_TRUE(caught_typed_resource_error);
}

TEST_F(GsplatRasterizerTest, ForwardWritesChwAndBackwardIsStable) {
    auto camera = make_camera(32, 32);
    auto splat = make_visible_splat(16);
    auto bg = Tensor::zeros({3}, Device::CUDA);

    AdamConfig cfg;
    cfg.lr = 1e-3f;
    cfg.initial_capacity = 32;
    AdamOptimizer opt(*splat, cfg);
    opt.allocate_gradients(32);

    auto run_once = [&]() {
        auto r = gsplat_rasterize_forward(
            camera, *splat, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB,
            /*use_gut=*/true);
        EXPECT_TRUE(r.has_value()) << r.error();
        auto output = std::move(r->first);
        auto ctx = std::move(r->second);
        EXPECT_TRUE(output.image.is_valid());
        EXPECT_EQ(output.image.ndim(), 3);
        EXPECT_EQ(output.image.shape()[0], 3u);
        auto grad_image = Tensor::ones_like(output.image);
        auto grad_alpha = Tensor::zeros_like(output.alpha);
        gsplat_rasterize_backward(ctx, grad_image, grad_alpha, *splat, opt, Tensor{});
        return output.image.clone();
    };

    auto image0 = run_once();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    auto means_g = opt.get_grad(ParamType::Means).clone().cpu();
    auto scale_g = opt.get_grad(ParamType::Scaling).clone().cpu();
    auto quat_g = opt.get_grad(ParamType::Rotation).clone().cpu();
    auto opa_g = opt.get_grad(ParamType::Opacity).clone().cpu();
    float max_abs = 0.0f;
    auto bump = [&](const Tensor& t) {
        const auto* p = t.ptr<float>();
        for (size_t i = 0; i < static_cast<size_t>(t.numel()); ++i) {
            max_abs = std::max(max_abs, std::abs(p[i]));
            EXPECT_TRUE(std::isfinite(p[i]));
        }
    };
    bump(means_g);
    bump(scale_g);
    bump(quat_g);
    bump(opa_g);
    EXPECT_GT(max_abs, 0.0f);

    opt.zero_grad(1);
    auto image1 = run_once();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    auto means_g2 = opt.get_grad(ParamType::Means).cpu();
    const auto* a = means_g.ptr<float>();
    const auto* b = means_g2.ptr<float>();
    float max_rel = 0.0f;
    for (size_t i = 0; i < static_cast<size_t>(means_g.numel()); ++i) {
        const float denom = std::max(max_abs, 1e-8f);
        max_rel = std::max(max_rel, std::abs(a[i] - b[i]) / denom);
    }
    EXPECT_LT(max_rel, 1e-5f);

    auto img0 = image0.cpu();
    auto img1 = image1.cpu();
    ASSERT_EQ(img0.numel(), img1.numel());
    const auto* p0 = img0.ptr<float>();
    const auto* p1 = img1.ptr<float>();
    for (size_t i = 0; i < static_cast<size_t>(img0.numel()); ++i) {
        EXPECT_EQ(p0[i], p1[i]);
        EXPECT_TRUE(std::isfinite(p0[i]));
    }
}

void run_gut_from_world_parity(Camera& camera, const char* dump_env, const char* ref_env, const bool mip_filter = false) {
    constexpr int kN = 50000;
    auto splat = make_parity_splat(kN, 0xC0FFEE01u);
    splat->_max_screen_share = Tensor::zeros({static_cast<size_t>(kN)}, Device::CUDA);
    auto bg = Tensor::zeros({3}, Device::CUDA);
    bg.fill_(0.25f);

    AdamConfig cfg;
    cfg.lr = 1e-3f;
    cfg.initial_capacity = static_cast<size_t>(kN);
    AdamOptimizer opt(*splat, cfg);
    opt.allocate_gradients(static_cast<size_t>(kN));

    Tensor image0, image1, alpha0, alpha1;
    auto run_once = [&](Tensor& image_out, Tensor& alpha_out) {
        auto r = gsplat_rasterize_forward(
            camera, *splat, bg, 0, 0, 0, 0, 1.0f, mip_filter, GsplatRenderMode::RGB,
            /*use_gut=*/true);
        ASSERT_TRUE(r.has_value()) << r.error();
        auto output = std::move(r->first);
        auto ctx = std::move(r->second);
        ASSERT_GT(ctx.n_isects, 0);
        std::cout << "pairs=" << ctx.n_isects << " batches=" << std::max(size_t{1}, ctx.batches.size()) << std::endl;
        if (std::getenv("LFS_GSPLAT_PAIR_BUDGET"))
            EXPECT_GT(ctx.batches.size(), 1u);
        auto grad_image = Tensor::ones_like(output.image);
        auto grad_alpha = Tensor::zeros_like(output.alpha);
        gsplat_rasterize_backward(ctx, grad_image, grad_alpha, *splat, opt, Tensor{});
        EXPECT_EQ(splat->_max_screen_share.max().item<float>(), 0.f);
        image_out = output.image.clone();
        alpha_out = output.alpha.clone();
        ctx.isect_ids_ptr = nullptr;
        ctx.flatten_ids_ptr = nullptr;
    };

    run_once(image0, alpha0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    auto means_g = opt.get_grad(ParamType::Means).clone();
    auto scale_g = opt.get_grad(ParamType::Scaling).clone();
    auto quat_g = opt.get_grad(ParamType::Rotation).clone();
    auto opa_g = opt.get_grad(ParamType::Opacity).clone();
    auto color_g = opt.get_grad(ParamType::Sh0).clone();

    opt.zero_grad(1);
    run_once(image1, alpha1);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_EQ(max_abs_diff_tensors(image0, image1), 0.0f);
    EXPECT_EQ(max_abs_diff_tensors(alpha0, alpha1), 0.0f);
    EXPECT_LT(max_rel_diff_tensors(means_g, opt.get_grad(ParamType::Means)), 1e-4f);
    EXPECT_LT(max_rel_diff_tensors(scale_g, opt.get_grad(ParamType::Scaling)), 1e-4f);
    EXPECT_LT(max_rel_diff_tensors(quat_g, opt.get_grad(ParamType::Rotation)), 1e-4f);
    EXPECT_LT(max_rel_diff_tensors(opa_g, opt.get_grad(ParamType::Opacity)), 1e-4f);
    EXPECT_LT(max_rel_diff_tensors(color_g, opt.get_grad(ParamType::Sh0)), 1e-4f);

    if (const char* dump_dir = std::getenv(dump_env)) {
        std::filesystem::create_directories(dump_dir);
        write_float_bin(std::filesystem::path(dump_dir) / "v_means.bin", means_g);
        write_float_bin(std::filesystem::path(dump_dir) / "v_scales.bin", scale_g);
        write_float_bin(std::filesystem::path(dump_dir) / "v_quats.bin", quat_g);
        write_float_bin(std::filesystem::path(dump_dir) / "v_opacities.bin", opa_g);
        write_float_bin(std::filesystem::path(dump_dir) / "v_colors.bin", color_g);
        write_float_bin(std::filesystem::path(dump_dir) / "render.bin", image0);
        write_float_bin(std::filesystem::path(dump_dir) / "alpha.bin", alpha0);
        std::cout << dump_env << " wrote tensors to " << dump_dir << std::endl;
    }
    if (const char* ref_dir = std::getenv(ref_env)) {
        const auto rel_means = max_rel_diff(means_g, read_float_bin(std::filesystem::path(ref_dir) / "v_means.bin"));
        const auto rel_scales = max_rel_diff(scale_g, read_float_bin(std::filesystem::path(ref_dir) / "v_scales.bin"));
        const auto rel_quats = max_rel_diff(quat_g, read_float_bin(std::filesystem::path(ref_dir) / "v_quats.bin"));
        const auto rel_opa = max_rel_diff(opa_g, read_float_bin(std::filesystem::path(ref_dir) / "v_opacities.bin"));
        const auto rel_color = max_rel_diff(color_g, read_float_bin(std::filesystem::path(ref_dir) / "v_colors.bin"));
        auto alpha_ref = read_float_bin(std::filesystem::path(ref_dir) / "alpha.bin");
        auto alpha_cpu = alpha0.cpu();
        ASSERT_EQ(alpha_ref.size(), alpha_cpu.numel());
        EXPECT_EQ(std::memcmp(alpha_ref.data(), alpha_cpu.ptr<float>(), alpha_ref.size() * sizeof(float)), 0);
        auto render_ref = read_float_bin(std::filesystem::path(ref_dir) / "render.bin");
        auto render_cpu = image0.cpu();
        float render_max_abs = 0.0f;
        const auto nimg = static_cast<size_t>(render_cpu.numel());
        ASSERT_EQ(nimg, render_ref.size());
        const float* pi = render_cpu.ptr<float>();
        bool render_bit_identical = true;
        for (size_t i = 0; i < nimg; ++i) {
            render_max_abs = std::max(render_max_abs, std::abs(pi[i] - render_ref[i]));
            render_bit_identical = render_bit_identical && (pi[i] == render_ref[i]);
        }
        std::cout << ref_env << " max|a-b|/max|a| means=" << rel_means
                  << " scales=" << rel_scales << " quats=" << rel_quats
                  << " opacities=" << rel_opa << " colors=" << rel_color
                  << " render_max_abs=" << render_max_abs
                  << " render_bit_identical=" << (render_bit_identical ? "yes" : "no")
                  << std::endl;
        EXPECT_LT(rel_means, 1e-4f);
        EXPECT_LT(rel_scales, 1e-4f);
        EXPECT_LT(rel_quats, 1e-4f);
        EXPECT_LT(rel_opa, 1e-4f);
        EXPECT_LT(rel_color, 1e-4f);
        EXPECT_EQ(render_max_abs, 0.f);
        EXPECT_EQ(std::memcmp(render_ref.data(), pi, nimg * sizeof(float)), 0);
        EXPECT_TRUE(render_bit_identical);
    }
}

TEST_F(GsplatRasterizerTest, GutFromWorldGradParity) {
    constexpr int kW = 96;
    constexpr int kH = 64;
    auto camera = make_camera(kW, kH);
    run_gut_from_world_parity(camera, "GUT_GRAD_DUMP", "GUT_GRAD_REF");
}

TEST_F(GsplatRasterizerTest, GutFromWorldFisheyeGradParity) {
    constexpr int kW = 96;
    constexpr int kH = 64;
    auto camera = make_fisheye_camera(kW, kH);
    run_gut_from_world_parity(camera, "GUT_FISHEYE_GRAD_DUMP", "GUT_FISHEYE_GRAD_REF");
}

TEST_F(GsplatRasterizerTest, GutFromWorldMipFilterGradParity) {
    auto camera = make_camera(96, 64);
    run_gut_from_world_parity(camera, "GUT_MIP_GRAD_DUMP", "GUT_MIP_GRAD_REF", true);
}

TEST_F(GsplatRasterizerTest, GutFromWorldFisheyeMipFilterGradParity) {
    auto camera = make_fisheye_camera(96, 64);
    run_gut_from_world_parity(camera, "GUT_FISHEYE_MIP_GRAD_DUMP", "GUT_FISHEYE_MIP_GRAD_REF", true);
}

namespace {
    Camera make_extra_parity_camera(lfs::core::CameraModelType model, int w = 96, int h = 64) {
        auto R = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
        auto T = Tensor::from_vector({0.f, 0.f, 3.f}, {3}, Device::CUDA);
        Tensor radial, tangential;
        if (model == lfs::core::CameraModelType::PINHOLE) {
            radial = Tensor::from_vector(
                {0.03f, -0.01f, 0.002f, 0.004f, -0.001f, 0.0002f},
                {6}, Device::CPU);
            tangential = Tensor::from_vector({0.001f, -0.002f}, {2}, Device::CPU);
        } else if (model == lfs::core::CameraModelType::THIN_PRISM_FISHEYE) {
            radial = Tensor::from_vector({0.035f, 0.007f, 0.0006f, -0.0003f}, {4}, Device::CPU);
            tangential = Tensor::from_vector({0.001f, -0.002f, 0.0003f, -0.0004f}, {4}, Device::CPU);
        }
        return Camera(R, T, 40.f, 40.f, w * 0.5f, h * 0.5f,
                      radial, tangential, model, "parity", "", std::filesystem::path{}, w, h, 0);
    }
} // namespace

TEST_F(GsplatRasterizerTest, GutFromWorldDistortedGradParity) {
    auto camera = make_extra_parity_camera(lfs::core::CameraModelType::PINHOLE);
    run_gut_from_world_parity(camera, "GUT_DISTORTED_GRAD_DUMP", "GUT_DISTORTED_GRAD_REF");
}
TEST_F(GsplatRasterizerTest, GutFromWorldEquirectangularGradParity) {
    auto camera = make_extra_parity_camera(lfs::core::CameraModelType::EQUIRECTANGULAR);
    run_gut_from_world_parity(camera, "GUT_EQUIRECTANGULAR_GRAD_DUMP", "GUT_EQUIRECTANGULAR_GRAD_REF");
}
TEST_F(GsplatRasterizerTest, GutFromWorldThinPrismGradParity) {
    auto camera = make_extra_parity_camera(lfs::core::CameraModelType::THIN_PRISM_FISHEYE);
    run_gut_from_world_parity(camera, "GUT_THIN_PRISM_GRAD_DUMP", "GUT_THIN_PRISM_GRAD_REF");
}

// Opt-in because this emits 2.4986 billion pairs, bounded by the tile batches.
TEST_F(GsplatRasterizerTest, AggregateOverflowTrainingStep) {
    if (!std::getenv("GUT_LARGE_FRAME"))
        GTEST_SKIP();
    constexpr size_t n = 2600000;
    auto R = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
    auto T = Tensor::zeros({3}, Device::CUDA);
    Camera camera(R, T, 1920.f, 1920.f, 1920.f, 1080.f, Tensor(), Tensor(),
                  lfs::core::CameraModelType::PINHOLE, "aggregate", "", std::filesystem::path{}, 3840, 2160, 0);
    auto means = Tensor::zeros({n, 3}, Device::CPU);
    auto rotations = Tensor::zeros({n, 4}, Device::CPU);
    for (size_t i = 0; i < n; ++i) {
        means.ptr<float>()[3 * i + 2] = 5.f;
        rotations.ptr<float>()[4 * i] = 1.f;
    }
    SplatData model(0, means.to(Device::CUDA), Tensor::full({n, 1, 3}, 0.5f, Device::CUDA),
                    Tensor::zeros({n, 0, 3}, Device::CUDA), Tensor::full({n, 3}, std::log(0.2f), Device::CUDA),
                    rotations.to(Device::CUDA), Tensor::zeros({n}, Device::CUDA), 1.f);
    AdamConfig cfg;
    cfg.initial_capacity = n;
    AdamOptimizer opt(model, cfg);
    opt.allocate_gradients(n);
    auto background = Tensor::zeros({3}, Device::CUDA);
    auto r = gsplat_rasterize_forward(camera, model, background,
                                      0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
    ASSERT_TRUE(r.has_value()) << r.error();
    EXPECT_EQ(static_cast<int64_t>(r->second.n_isects), 2498600000LL);
    ASSERT_GT(r->second.batches.size(), 1u);
    int64_t sum = 0, largest = 0;
    for (const auto& batch : r->second.batches) {
        sum += batch.count;
        largest = std::max(largest, batch.count);
    }
    EXPECT_EQ(sum, 2498600000LL);
    std::cout << "large batches=" << r->second.batches.size() << " max_pairs=" << largest << std::endl;
    auto before = model.sh0().clone();
    gsplat_rasterize_backward(r->second, Tensor::ones_like(r->first.image),
                              Tensor::zeros_like(r->first.alpha), model, opt, Tensor{});
    opt.step(1);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    auto after = model.sh0();
    EXPECT_GT(max_abs_diff_tensors(before, after), 0.f);
    std::cout << "Aggregate frame: forward/backward/Adam step complete, pairs=2498600000" << std::endl;
}

TEST_F(GsplatRasterizerTest, TileRangesPreserveCountsAndStableDepthOrder) {
    constexpr uint32_t n = 64, tw = 7, th = 5;
    std::vector<float> means(n * 2);
    std::vector<int32_t> radii(n * 2);
    for (uint32_t i = 0; i < n; ++i) {
        means[2 * i] = float((i * 17) % 140);
        means[2 * i + 1] = float((i * 23) % 100);
        radii[2 * i] = i % 9 == 0 ? 0 : 8 + (i * 11) % 80;
        radii[2 * i + 1] = 4 + (i * 7) % 70;
    }
    auto m = Tensor::from_blob(means.data(), {n, 2}, Device::CPU, DataType::Float32).to(Device::CUDA);
    auto r = Tensor::from_blob(radii.data(), {n, 2}, Device::CPU, DataType::Int32).to(Device::CUDA);
    auto d = Tensor::ones({n}, Device::CUDA); // Equal depth: stable tie order matters.
    auto counts = Tensor::empty({n}, Device::CUDA, DataType::Int32);
    auto offsets = Tensor::empty({tw * th + 1}, Device::CUDA, DataType::Int32);
    auto intersect = [&](gsplat_lfs::TileRange range) {
        return gsplat_lfs::intersect_tile(m.ptr<float>(), r.ptr<int32_t>(), d.ptr<float>(),
                                          nullptr, nullptr, 1, n, 16, tw, th, true, counts.ptr<int32_t>(), nullptr,
                                          offsets.ptr<int32_t>(), range);
    };
    const auto full = intersect({});
    ASSERT_GT(full.n_sort, 0);
    std::vector<int64_t> keys(full.n_isects);
    std::vector<int32_t> ids(full.n_isects), totals(n, 0), expected_counts(n);
    ASSERT_EQ(cudaMemcpy(keys.data(), full.isect_ids, keys.size() * sizeof(int64_t), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(ids.data(), full.flatten_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(expected_counts.data(), counts.ptr<int32_t>(), n * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
    int64_t sum = 0;
    // Includes partial rows, empty tiles, one-tile ranges and the last tile.
    for (uint32_t begin = 0; begin < tw * th;) {
        const uint32_t end = std::min(tw * th, begin + 1 + begin % 6);
        const auto batch = intersect({begin, end});
        std::vector<int64_t> batch_keys(batch.n_isects);
        std::vector<int32_t> batch_ids(batch.n_isects), batch_counts(n);
        ASSERT_EQ(cudaMemcpy(batch_keys.data(), batch.isect_ids, batch_keys.size() * sizeof(int64_t), cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(batch_ids.data(), batch.flatten_ids, batch_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(batch_counts.data(), counts.ptr<int32_t>(), n * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
        std::vector<int64_t> wanted_keys;
        std::vector<int32_t> wanted_ids;
        for (size_t j = 0; j < keys.size(); ++j) {
            const auto tile = uint32_t(uint64_t(keys[j]) >> 32);
            if (tile >= begin && tile < end) {
                wanted_keys.push_back(keys[j]);
                wanted_ids.push_back(ids[j]);
            }
        }
        EXPECT_EQ(batch_keys, wanted_keys);
        EXPECT_EQ(batch_ids, wanted_ids);
        for (size_t j = 0; j < n; ++j)
            totals[j] += batch_counts[j];
        sum += batch.n_isects;
        begin = end;
    }
    EXPECT_EQ(totals, expected_counts);
    EXPECT_EQ(sum, full.n_isects);
}

TEST_F(GsplatRasterizerTest, TileBatchesPreserveShRestAlphaAndDensificationGradients) {
    constexpr size_t n = 50000;
    auto seed = make_parity_splat(n, 0xC0FFEE01u);
    SplatData model(3, seed->means_raw(), seed->sh0_raw(),
                    Tensor::full({n, 15, 3}, 0.025f, Device::CUDA),
                    seed->scaling_raw(), seed->rotation_raw(), seed->opacity_raw(), 1.f);
    model.set_active_sh_degree(3);
    auto camera = make_extra_parity_camera(lfs::core::CameraModelType::THIN_PRISM_FISHEYE, 99, 67);
    auto bg = Tensor::full({3}, 0.25f, Device::CUDA);
    AdamConfig config;
    config.initial_capacity = n;
    AdamOptimizer opt(model, config);
    opt.allocate_gradients(n);
    auto error_map = Tensor::full({67, 99}, 0.2f, Device::CUDA);
    auto edge_map = Tensor::full({67, 99}, 0.3f, Device::CUDA);
    auto scores = Tensor::zeros({n}, Device::CUDA);
    const auto prior = lfs::core::environment::value("LFS_GSPLAT_PAIR_BUDGET");
    struct RestoreBudget {
        std::optional<std::string> prior;
        ~RestoreBudget() {
            (void)lfs::core::environment::set_value("LFS_GSPLAT_PAIR_BUDGET", prior.value_or(""));
        }
    } restore{prior};
    Tensor reference_image, reference_alpha, reference_scores, reference_densification;
    std::vector<Tensor> gradients;
    for (int arm = 0; arm < 2; ++arm) {
        ASSERT_TRUE(gsplat_lfs::release_intersect_thread_local_cache());
        ASSERT_TRUE(lfs::core::environment::set_value("LFS_GSPLAT_PAIR_BUDGET", arm ? "1" : ""));
        opt.zero_grad(1);
        scores.fill_(0.f);
        model._densification_info = Tensor::zeros({2, n}, Device::CUDA);
        auto result = gsplat_rasterize_forward(camera, model, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(result.has_value()) << result.error();
        EXPECT_EQ(result->second.batches.empty(), arm == 0);
        // Nonzero opacity-output derivatives exercise the alpha/background terms.
        gsplat_rasterize_backward(result->second, Tensor::full(result->first.image.shape(), 0.7f, Device::CUDA),
                                  Tensor::full(result->first.alpha.shape(), 0.4f, Device::CUDA), model, opt,
                                  error_map, edge_map, scores);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        if (arm == 0) {
            reference_image = result->first.image.clone();
            reference_alpha = result->first.alpha.clone();
            reference_scores = scores.clone();
            reference_densification = model._densification_info.clone();
            for (auto param : AdamOptimizer::all_param_types())
                gradients.push_back(opt.get_grad(param).clone());
        } else {
            EXPECT_EQ(max_abs_diff_tensors(reference_image, result->first.image), 0.f);
            EXPECT_EQ(max_abs_diff_tensors(reference_alpha, result->first.alpha), 0.f);
            EXPECT_LT(max_rel_diff_tensors(reference_scores, scores), 1e-4f);
            EXPECT_LT(max_rel_diff_tensors(reference_densification, model._densification_info), 1e-4f);
            size_t i = 0;
            for (auto param : AdamOptimizer::all_param_types()) {
                EXPECT_LT(max_rel_diff_tensors(gradients[i++], opt.get_grad(param)), 1e-4f);
            }
        }
    }
}

// [N] holds the error row alone: it must equal row 1 of [2, N], and dropping
// the weight row must leave every parameter gradient unchanged.
TEST_F(GsplatRasterizerTest, ErrorRowOnlyMatchesTwoRowLayout) {
    constexpr size_t n = 4096;
    auto model = make_parity_splat(n, 0xC0FFEE02u);
    auto camera = make_extra_parity_camera(lfs::core::CameraModelType::PINHOLE, 96, 64);
    auto bg = Tensor::full({3}, 0.25f, Device::CUDA);
    AdamConfig config;
    config.initial_capacity = n;
    AdamOptimizer opt(*model, config);
    opt.allocate_gradients(n);
    for (const bool with_error_map : {true, false}) {
        SCOPED_TRACE(with_error_map ? "pixel error map" : "screen gradient");
        const auto error_map = with_error_map ? Tensor::full({64, 96}, 0.2f, Device::CUDA) : Tensor{};
        Tensor two_rows;
        std::vector<Tensor> gradients;
        for (const bool error_row_only : {false, true}) {
            opt.zero_grad(1);
            model->_densification_info = error_row_only ? Tensor::zeros({n}, Device::CUDA)
                                                        : Tensor::zeros({2, n}, Device::CUDA);
            auto result = gsplat_rasterize_forward(camera, *model, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
            ASSERT_TRUE(result.has_value()) << result.error();
            gsplat_rasterize_backward(result->second, Tensor::full(result->first.image.shape(), 0.7f, Device::CUDA),
                                      Tensor::full(result->first.alpha.shape(), 0.4f, Device::CUDA), *model, opt,
                                      error_map);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            if (!error_row_only) {
                two_rows = model->_densification_info.clone();
                EXPECT_GT(two_rows.slice(0, 0, 1).abs().max().item<float>(), 0.f) << "weight row";
                for (auto param : AdamOptimizer::all_param_types())
                    gradients.push_back(opt.get_grad(param).clone());
                continue;
            }
            ASSERT_EQ(model->_densification_info.ndim(), 1u);
            const auto error_row = two_rows.slice(0, 1, 2).contiguous().reshape({static_cast<int>(n)});
            EXPECT_LT(max_rel_diff_tensors(error_row, model->_densification_info), 1e-4f);
            if (with_error_map)
                EXPECT_GT(model->_densification_info.abs().max().item<float>(), 0.f);
            size_t i = 0;
            for (auto param : AdamOptimizer::all_param_types())
                EXPECT_LT(max_rel_diff_tensors(gradients[i++], opt.get_grad(param)), 1e-4f);
        }
    }
}

TEST(FastGSInference, PreservesTrainingStateAndScaleRefinement) {
    int device_count = 0;
    ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
    if (device_count == 0)
        GTEST_SKIP() << "CUDA device unavailable";

    auto model = make_visible_splat(1);
    model->means() = Tensor::zeros({1, 3}, Device::CUDA);
    model->scaling_raw() = Tensor::zeros({1, 3}, Device::CUDA);
    model->_max_screen_share = Tensor::zeros({1}, Device::CUDA);
    model->_densification_info = Tensor::full({2, 1}, 0.125f, Device::CUDA);
    auto camera = make_camera(64, 64);
    auto background = Tensor::zeros({3}, Device::CUDA);

    const std::array<const Tensor*, 8> state{
        &model->means(), &model->sh0(), &model->rotation_raw(),
        &model->scaling_raw(), &model->opacity_raw(), &model->shN(),
        &model->_densification_info, &model->_max_screen_share};
    std::vector<Tensor> before;
    for (const auto* tensor : state)
        before.push_back(tensor->cpu().clone());

    auto reference_scales = model->scaling_raw().clone();
    auto reference_share = model->_max_screen_share.clone();
    const auto output = fast_rasterize(camera, *model, background);
    ASSERT_TRUE(output.image.is_valid());
    ASSERT_GT(output.alpha.max().item<float>(), 0.f);
    for (size_t i = 0; i < state.size(); ++i) {
        SCOPED_TRACE(i);
        const auto after = state[i]->cpu();
        ASSERT_EQ(before[i].bytes(), after.bytes());
        if (after.bytes() != 0)
            EXPECT_EQ(std::memcmp(before[i].data_ptr(), after.data_ptr(), after.bytes()), 0);
    }

    // Both strategies consume this statistic through the same scale clip.
    kernels::launch_clip_log_scale_by_screen_share(
        reference_scales.ptr<float>(), reference_share.ptr<float>(), nullptr, 0, 0.01f, 1);
    kernels::launch_clip_log_scale_by_screen_share(
        model->scaling_raw().ptr<float>(), model->_max_screen_share.ptr<float>(), nullptr, 0, 0.01f, 1);
    const auto expected = reference_scales.cpu();
    const auto actual = model->scaling_raw().cpu();
    EXPECT_EQ(std::memcmp(expected.data_ptr(), actual.data_ptr(), expected.bytes()), 0);

    // The training forward must still collect a nonzero measurement.
    auto training = fast_rasterize_forward(camera, *model, background);
    ASSERT_TRUE(training.has_value());
    training->second.release_forward_context();
    EXPECT_GT(model->_max_screen_share.max().item<float>(), 0.01f);
}

TEST_F(GsplatRasterizerTest, TemporalDurationGradientMatchesRenderedLoss) {
    constexpr int n = 1;
    auto camera = make_camera(96, 64);
    auto model = make_single_splat({0.f, 0.f, 0.f}, {-4.f, -4.f, -4.f}, {1.f, 0.f, 0.f, 0.f});
    auto bg = Tensor::zeros({3}, Device::CUDA);
    AdamConfig config;
    config.initial_capacity = n;
    AdamOptimizer optimizer(model, config);
    optimizer.allocate_gradients(n);
    const auto evaluate = [&](double log_duration, double* derivative) {
        std::vector<TemporalMotion> rows(n);
        for (auto& row : rows)
            row.log_duration = log_duration;
        TemporalMotionState state(rows);
        auto sample = state.sample(0.8);
        auto result = gsplat_rasterize_forward(camera, model, bg, 0, 0, 0, 0, 1.f, false,
                                               GsplatRenderMode::RGB, true, {}, &sample);
        EXPECT_TRUE(result.has_value());
        if (!result)
            return 0.0;
        const auto image = result->first.image.cpu().contiguous();
        double loss = 0;
        for (size_t i = 0; i < image.numel(); ++i)
            loss += image.ptr<float>()[i];
        if (derivative) {
            gsplat_rasterize_backward(result->second, Tensor::ones_like(result->first.image), Tensor{},
                                      model, optimizer);
            const auto grad = sample.gradient.cpu();
            const auto* motion = reinterpret_cast<const TemporalMotion*>(grad.ptr<std::int32_t>());
            for (int i = 0; i < n; ++i)
                *derivative += motion[i].log_duration;
        } else {
            release_ctx_arena(result->second);
        }
        return loss;
    };
    constexpr double epsilon = 0.002;
    double analytic = 0;
    evaluate(0, &analytic);
    const double numeric = (evaluate(epsilon, nullptr) - evaluate(-epsilon, nullptr)) / (2 * epsilon);
    EXPECT_GT(numeric, 0.01);
    EXPECT_NEAR(analytic, numeric, 0.02 * std::abs(numeric));
}

TEST_F(GsplatRasterizerTest, TemporalMotionAndGeometryGradientsAccumulateAcrossViews) {
    constexpr int w = 96, h = 64, n = 2;
    auto first = make_camera(w, h);
    auto second = make_camera(w, h, -.01f);
    auto bg = Tensor::zeros({3}, Device::CUDA);
    // Sample the interior of each projection so the finite differences do not cross an alpha cutoff.
    constexpr size_t left = 33 * w + 39, right = 36 * w + 61;
    std::vector<float> weights(3 * w * h);
    weights[left] = weights[right] = 0.5f;
    const auto pixel_grad = Tensor::from_vector(weights, {3, h, w}, Device::CUDA);

    // In order: first mean x, second raw quaternion z, first linear velocity x, second angular velocity z.
    using Parameters = std::array<float, 4>;
    const auto evaluate = [&](const Parameters& offset, Parameters* derivative) {
        SplatData model(0, Tensor::from_vector({-.07f + offset[0], 0.f, 0.f, .07f, 0.f, 0.f}, {n, 3}, Device::CUDA),
                        Tensor::full({n, 1, 3}, .5f, Device::CUDA), Tensor::zeros({n, 0, 3}, Device::CUDA),
                        Tensor::from_vector({-3.5f, -4.2f, -4.f, -3.4f, -4.4f, -4.f}, {n, 3}, Device::CUDA),
                        Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, .1f + offset[1]}, {n, 4}, Device::CUDA),
                        Tensor::zeros({n}, Device::CUDA), 1.f);
        std::array<TemporalMotion, n> rows{};
        rows[0].base.linear.x = .012 + offset[2];
        rows[1].anchor.x = .07;
        rows[1].base.angular.z = .35 + offset[3];
        TemporalMotionState state(rows);
        auto sample = state.sample(.8);
        TemporalRasterTensors shared_pose;
        sample.batch_pose = &shared_pose;
        AdamConfig config;
        config.initial_capacity = n;
        AdamOptimizer opt(model, config);
        if (derivative) {
            opt.allocate_gradients(n);
            model._densification_info = Tensor::zeros({2, n}, Device::CUDA);
        }
        double loss = 0;
        std::array<float, 3 * n> previous{};
        std::array<double, n> norm_sum{};
        for (auto* camera : {&first, &second}) {
            auto result = gsplat_rasterize_forward(*camera, model, bg, 0, 0, 0, 0, 1.f, false,
                                                   GsplatRenderMode::RGB, true, {}, &sample);
            EXPECT_TRUE(result.has_value());
            if (!result)
                return 0.0;
            const auto image = result->first.image.cpu().contiguous();
            loss += .5 * (image.ptr<float>()[left] + image.ptr<float>()[right]);
            if (!derivative) {
                release_ctx_arena(result->second);
                continue;
            }
            gsplat_rasterize_backward(result->second, pixel_grad, Tensor{}, model, opt);
            const auto means = opt.get_grad(ParamType::Means).cpu();
            const auto density = model._densification_info.cpu();
            for (int row = 0; row < n; ++row) {
                // The rigid pose preserves the norm of each view's mean gradient.
                double squared = 0;
                for (int axis = 0; axis < 3; ++axis) {
                    const int i = row * 3 + axis;
                    const float value = means.ptr<float>()[i];
                    const float delta = value - previous[i];
                    squared += delta * delta;
                    previous[i] = value;
                }
                EXPECT_GT(squared, 1e-8);
                norm_sum[row] += std::sqrt(squared);
                EXPECT_NEAR(density.ptr<float>()[row], norm_sum[row], 1e-5 * norm_sum[row]);
            }
        }
        if (derivative) {
            const auto motion = sample.gradient.cpu();
            const auto* grad = reinterpret_cast<const TemporalMotion*>(motion.ptr<std::int32_t>());
            *derivative = {previous[0], opt.get_grad(ParamType::Rotation).cpu().ptr<float>()[7],
                           static_cast<float>(grad[0].base.linear.x), static_cast<float>(grad[1].base.angular.z)};
        }
        return loss;
    };
    Parameters analytic{};
    evaluate({}, &analytic);
    constexpr Parameters epsilon{.0001f, .001f, .0001f, .001f};
    for (size_t i = 0; i < analytic.size(); ++i) {
        SCOPED_TRACE(i);
        Parameters offset{};
        offset[i] = epsilon[i];
        const double plus = evaluate(offset, nullptr);
        offset[i] = -epsilon[i];
        const double numeric = (plus - evaluate(offset, nullptr)) / (2 * epsilon[i]);
        EXPECT_GT(std::abs(numeric), .001);
        EXPECT_NEAR(analytic[i], numeric, .02 * std::abs(numeric));
    }
}

// Regression for issue #2189. Run with and without the existing pair-budget
// test override to cover both the single-list and tile replay dispatch paths.
class GutScreenShare : public ::testing::TestWithParam<int> {};

TEST_P(GutScreenShare, PublishedOncePerFrameAndConstrainsOnlyWhenEnabled) {
    using Model = lfs::core::CameraModelType;
    const int variant = GetParam();
    auto camera = variant == 0 ? make_camera(96, 64)
                               : make_extra_parity_camera(variant == 1   ? Model::PINHOLE
                                                          : variant == 2 ? Model::FISHEYE
                                                          : variant == 3 ? Model::EQUIRECTANGULAR
                                                                         : Model::THIN_PRISM_FISHEYE);
    constexpr size_t n = 50000;
    auto model = make_parity_splat(n, 0xC0FFEE01u);
    model->_max_screen_share = Tensor::zeros({n}, Device::CUDA);
    auto bg = Tensor::full({3}, .25f, Device::CUDA);
    AdamConfig config;
    config.initial_capacity = n;
    AdamOptimizer opt(*model, config);
    opt.allocate_gradients(n);
    opt.set_collect_projected_screen_share(true);
    // Statistics must not depend on hinge strength: clipping and splitting
    // still need them when the hinge is disabled.
    opt.set_screen_share_cap(model->_max_screen_share.ptr<float>(), n, .0001f, 0.f);
    auto r = gsplat_rasterize_forward(camera, *model, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
    ASSERT_TRUE(r.has_value()) << r.error();
    if (lfs::core::environment::value("LFS_GSPLAT_PAIR_BUDGET") == "1")
        EXPECT_GT(r->second.batches.size(), 1u);
    EXPECT_EQ(model->_max_screen_share.max().item<float>(), 0.f);
    auto reference = r->first.image.clone();
    gsplat_rasterize_backward(r->second, Tensor::ones_like(r->first.image), Tensor{}, *model, opt);
    auto shares = model->_max_screen_share.clone();
    ASSERT_GT(shares.max().item<float>(), 0.f) << "GUT must publish screen-share measurements";
    EXPECT_LE(shares.max().item<float>(), 1.f);
    auto again = gsplat_rasterize_forward(camera, *model, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
    ASSERT_TRUE(again.has_value());
    EXPECT_EQ(max_abs_diff_tensors(reference, again->first.image), 0.f);
    gsplat_rasterize_backward(again->second, Tensor::ones_like(again->first.image), Tensor{}, *model, opt);
    EXPECT_EQ(max_abs_diff_tensors(shares, model->_max_screen_share), 0.f)
        << "Revisiting the same splat in tiles/frames must not sum its area";

    // With no reconstruction gradient, an unset limit is a strict Adam no-op.
    auto before = model->scaling_raw().clone();
    opt.zero_grad(1);
    opt.set_screen_share_cap(nullptr, 0, 0.f, 0.f);
    opt.step(1);
    EXPECT_EQ(max_abs_diff_tensors(before, model->scaling_raw()), 0.f);
    // The configured limit must actually alter oversized splats via production Adam.
    opt.set_screen_share_cap(model->_max_screen_share.ptr<float>(), n, .0001f, 1.f);
    opt.step(2);
    EXPECT_GT(max_abs_diff_tensors(before, model->scaling_raw()), 0.f);
    auto a = before.cpu(), b = model->scaling_raw().cpu(), h = shares.cpu();
    size_t oversized = 0;
    for (size_t i = 0; i < n; ++i) {
        if (h.ptr<float>()[i] > .0001f) {
            ++oversized;
            EXPECT_LT(b.ptr<float>()[3 * i], a.ptr<float>()[3 * i]);
        } else {
            EXPECT_FLOAT_EQ(b.ptr<float>()[3 * i], a.ptr<float>()[3 * i]);
        }
    }
    EXPECT_GT(oversized, 0u);
}

INSTANTIATE_TEST_SUITE_P(CameraModels, GutScreenShare, ::testing::Values(0, 1, 2, 3, 4));

TEST_P(GutScreenShare, MatchesClippedProjectionAndKeepsRefinementWindowMaximum) {
    using Model = lfs::core::CameraModelType;
    const int variant = GetParam();
    auto camera = variant == 0 ? make_camera(96, 64)
                               : make_extra_parity_camera(variant == 1   ? Model::PINHOLE
                                                          : variant == 2 ? Model::FISHEYE
                                                          : variant == 3 ? Model::EQUIRECTANGULAR
                                                                         : Model::THIN_PRISM_FISHEYE);
    constexpr size_t n = 50000;
    auto model = make_parity_splat(n, 0xC0FFEE01u);
    model->_max_screen_share = Tensor::zeros({n}, Device::CUDA);
    auto bg = Tensor::full({3}, .25f, Device::CUDA);
    AdamConfig config;
    config.initial_capacity = n;
    AdamOptimizer opt(*model, config);
    opt.allocate_gradients(n);
    opt.set_collect_projected_screen_share(true);
    opt.set_screen_share_cap(model->_max_screen_share.ptr<float>(), n, .1f, 0.f);
    Tensor first;
    for (int frame = 0; frame < 3; ++frame) {
        if (frame == 1)
            model->scaling_raw().add_(-1.f);
        if (frame == 2)
            model->_max_screen_share.zero_();
        auto prior = model->_max_screen_share.cpu();
        auto r = gsplat_rasterize_forward(camera, *model, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(r.has_value()) << r.error();
        std::vector<int32_t> radii(2 * n);
        std::vector<float> means2d(2 * n);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(radii.data(), r->second.radii_ptr, 2 * n * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(means2d.data(), r->second.means2d_ptr, 2 * n * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
        gsplat_rasterize_backward(r->second, Tensor::ones_like(r->first.image), Tensor{}, *model, opt);
        auto actual = model->_max_screen_share.cpu();
        for (size_t i = 0; i < n; ++i) {
            float expected = prior.ptr<float>()[i];
            if (radii[2 * i] > 0 && radii[2 * i + 1] > 0) {
                const float x = means2d[2 * i], y = means2d[2 * i + 1];
                const float dx = std::max(0.f, std::min(96.f, x + radii[2 * i]) - std::max(0.f, x - radii[2 * i]));
                const float dy = std::max(0.f, std::min(64.f, y + radii[2 * i + 1]) - std::max(0.f, y - radii[2 * i + 1]));
                expected = std::max(expected, (dx / 96.f) * (dy / 64.f));
            }
            EXPECT_NEAR(actual.ptr<float>()[i], expected, 1e-7f) << "splat=" << i << " frame=" << frame;
        }
        if (frame == 0)
            first = model->_max_screen_share.clone();
        // Shrinking 3D scales can also move the unscented projected center;
        // the per-splat CPU comparison above verifies the running maximum.
        if (frame == 2)
            EXPECT_LT(model->_max_screen_share.max().item<float>(), first.max().item<float>());
    }
}

TEST_P(GutScreenShare, MrnfPreservesGrowthCoverageAndConstrainsMatureSplats) {
    using Model = lfs::core::CameraModelType;
    const int variant = GetParam();
    auto camera = variant == 0 ? make_camera(96, 64)
                               : make_extra_parity_camera(variant == 1   ? Model::PINHOLE
                                                          : variant == 2 ? Model::FISHEYE
                                                          : variant == 3 ? Model::EQUIRECTANGULAR
                                                                         : Model::THIN_PRISM_FISHEYE);
    constexpr size_t n = 50000;
    for (bool enabled : {false, true}) {
        for (bool mature : {false, true}) {
            auto model = make_parity_splat(n, 0xC0FFEE01u);
            MRNF strategy(*model);
            auto params = lfs::core::param::OptimizationParameters::mrnf_defaults();
            params.gut = true;
            params.sh_degree = 0;
            params.max_cap = n;
            params.use_edge_map = false;
            params.start_refine = 2000;
            params.refine_every = 250;
            params.grow_until_iter = 15000;
            params.stop_refine = 28500;
            params.iterations = 30000;
            params.max_screen_share = enabled ? .0001f : 0.f;
            params.screen_share_penalty = 1.f;
            params.means_noise_weight = 0.f;
            params.scale_decay = 0.f;
            params.opacity_decay = 0.f;
            strategy.initialize(params);
            auto& opt = strategy.get_optimizer();
            opt.allocate_gradients(n);
            const int iteration = mature ? 15001 : 100;
            auto bg = Tensor::full({3}, .25f, Device::CUDA);
            auto r = gsplat_rasterize_forward(camera, *model, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
            ASSERT_TRUE(r.has_value()) << r.error();
            auto before = model->scaling_raw().clone();
            gsplat_rasterize_backward(r->second, Tensor::zeros_like(r->first.image), Tensor{}, *model, opt);
            if (enabled)
                EXPECT_GT(model->_max_screen_share.max().item<float>(), params.max_screen_share);
            opt.zero_grad(iteration);
            // Exercise the actual strategy publication/schedule, not a test
            // manually binding the cap directly to Adam.
            strategy.step(iteration);
            const float diff = max_abs_diff_tensors(before, model->scaling_raw());
            if (enabled && mature)
                EXPECT_GT(diff, 0.f);
            else
                EXPECT_EQ(diff, 0.f);
        }
    }
}

TEST(GutScreenShareGeometry, ClippingVisibilityWindowResetAndNonDefaultStream) {
    auto radii = Tensor::from_vector(std::vector<int32_t>{10, 10, 10, 10, 0, 10, 100, 100}, {4, 2}, Device::CUDA);
    auto centers = Tensor::from_vector({5.f, 5.f, 95.f, 45.f, 50.f, 25.f, 50.f, 25.f}, {4, 2}, Device::CUDA);
    auto shares = Tensor::from_vector({.1f, 0.f, .3f, 0.f}, {4}, Device::CUDA);
    struct Stream {
        cudaStream_t value = nullptr;
        ~Stream() {
            if (value)
                cudaStreamDestroy(value);
        }
    } stream;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream.value, cudaStreamNonBlocking), cudaSuccess);
    auto record = [&] {
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        kernels::launch_accumulate_projected_screen_share(radii.ptr<int32_t>(), centers.ptr<float>(), shares.ptr<float>(), 4, 100, 50, stream.value);
        ASSERT_EQ(cudaStreamSynchronize(stream.value), cudaSuccess);
    };
    record();
    auto h = shares.cpu();
    EXPECT_FLOAT_EQ(h.ptr<float>()[0], .1f);
    EXPECT_NEAR(h.ptr<float>()[1], 225.f / 5000.f, 1e-7f);
    EXPECT_FLOAT_EQ(h.ptr<float>()[2], .3f); // invisible retains earlier views
    EXPECT_FLOAT_EQ(h.ptr<float>()[3], 1.f);
    auto previous = shares.clone();
    radii = Tensor::from_vector(std::vector<int32_t>{1, 1, 1, 1, 0, 1, 1, 1}, {4, 2}, Device::CUDA);
    record();
    EXPECT_EQ(max_abs_diff_tensors(previous, shares), 0.f);
    shares.zero_();
    record();
    h = shares.cpu();
    for (size_t i : {0u, 1u, 3u})
        EXPECT_NEAR(h.ptr<float>()[i], 4.f / 5000.f, 1e-8f);
    EXPECT_EQ(h.ptr<float>()[2], 0.f);
}

TEST(GutScreenShareStrategy, RendererSwitchStartsANewMeasurementWindow) {
    auto model = make_parity_splat(100, 42);
    MRNF strategy(*model);
    auto params = lfs::core::param::OptimizationParameters::mrnf_defaults();
    params.gut = true;
    params.max_cap = 100;
    params.sh_degree = 0;
    strategy.initialize(params);
    ASSERT_TRUE(strategy.get_optimizer().collect_projected_screen_share());
    model->_max_screen_share.fill_(.5f);
    params.gut = false;
    strategy.set_optimization_params(params);
    EXPECT_FALSE(strategy.get_optimizer().collect_projected_screen_share());
    EXPECT_EQ(model->_max_screen_share.max().item<float>(), 0.f);
    model->_max_screen_share.fill_(.5f);
    params.gut = true;
    strategy.set_optimization_params(params);
    EXPECT_TRUE(strategy.get_optimizer().collect_projected_screen_share());
    EXPECT_EQ(model->_max_screen_share.max().item<float>(), 0.f);
    params.max_screen_share = 0.f;
    strategy.set_optimization_params(params);
    EXPECT_FALSE(strategy.get_optimizer().collect_projected_screen_share());
}

TEST_F(GsplatRasterizerTest, GeometryChannelsAndGradientsMatchEveryCameraModel) {
    struct ForwardStream {
        cudaStream_t stream = nullptr;
        ForwardStream() {
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
                throw std::runtime_error("failed to create test stream");
        }
        ~ForwardStream() {
            release_gsplat_rasterizer_thread_local_caches();
            gsplat_lfs::release_intersect_thread_local_cache();
            CudaMemoryPool::instance().release_stream(stream);
            cudaStreamDestroy(stream);
        }
    } forward_stream;
    for (const auto model : {lfs::core::CameraModelType::PINHOLE,
                             lfs::core::CameraModelType::FISHEYE,
                             lfs::core::CameraModelType::EQUIRECTANGULAR,
                             lfs::core::CameraModelType::THIN_PRISM_FISHEYE}) {
        SCOPED_TRACE(static_cast<int>(model));
        const size_t w = 64, h = 48;
        auto R = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
        auto T = Tensor::zeros({3}, Device::CUDA);
        const bool pinhole = model == lfs::core::CameraModelType::PINHOLE;
        Camera camera(R, T, 28.f, 28.f, w / 2.f, h / 2.f,
                      Tensor::zeros({pinhole ? 3UL : 4UL}, Device::CPU),
                      Tensor::zeros({pinhole ? 2UL : 4UL}, Device::CPU),
                      model, "geometry", "", {}, w, h, 0);
        auto means = Tensor::from_vector({.4f, .2f, 3.f}, {1, 3}, Device::CUDA);
        auto rotation = Tensor::from_vector({1.f, .1f, .2f, .05f}, {1, 4}, Device::CUDA);
        auto scales = Tensor::from_vector({-.3f, -.5f, -1.5f}, {1, 3}, Device::CUDA);
        SplatData splat(0, means, Tensor::full({1, 1, 3}, .5f, Device::CUDA),
                        Tensor::zeros({1, 0, 3}, Device::CUDA), scales, rotation,
                        Tensor::full({1}, 2.f, Device::CUDA), 1.f);
        auto bg = Tensor::full({3}, .25f, Device::CUDA);
        auto rgb = gsplat_rasterize(camera, splat, bg, 1.f, false, GsplatRenderMode::RGB, true).image.cpu();
        auto plain_depth = gsplat_rasterize(camera, splat, bg, 1.f, false, GsplatRenderMode::RGB_D, true);
        auto depth_cpu = plain_depth.depth.cpu();
        auto alpha_cpu = plain_depth.alpha.cpu();
        auto image_cpu = plain_depth.image.cpu();
        const float expected = model == lfs::core::CameraModelType::PINHOLE ? 3.f : std::sqrt(9.2f);
        int covered = 0;
        for (size_t i = 0; i < w * h; ++i) {
            if (alpha_cpu.ptr<float>()[i] > .1f) {
                ++covered;
                EXPECT_NEAR(depth_cpu.ptr<float>()[i] / alpha_cpu.ptr<float>()[i], expected, 2e-5f);
            }
            for (int c = 0; c < 3; ++c)
                EXPECT_NEAR(image_cpu.ptr<float>()[c * w * h + i], rgb.ptr<float>()[c * w * h + i], 2e-5f);
        }
        EXPECT_GT(covered, 10);
        AdamConfig cfg;
        cfg.initial_capacity = 1;
        AdamOptimizer opt(splat, cfg);
        opt.allocate_gradients(1);
        auto r = [&] {
            CUDAStreamGuard guard(forward_stream.stream);
            return gsplat_rasterize_forward(camera, splat, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB_D_N, true);
        }();
        ASSERT_TRUE(r.has_value());
        std::vector<float> depth_weights(w * h);
        for (size_t i = 0; i < w * h; ++i)
            depth_weights[i] = alpha_cpu.ptr<float>()[i] > .2f ? .3f / (w * h) : 0.f;
        auto gd = Tensor::from_vector(depth_weights, {h, w}, Device::CUDA);
        std::vector<float> normal_weights(3 * w * h);
        for (size_t i = 0; i < w * h; ++i) {
            normal_weights[i] = depth_weights[i] * (2.f / 3.f);
            normal_weights[w * h + i] = depth_weights[i] * (-4.f / 3.f);
            normal_weights[2 * w * h + i] = depth_weights[i] / 3.f;
        }
        auto gn = Tensor::from_vector(normal_weights, {3, h, w}, Device::CUDA);
        gsplat_rasterize_backward(r->second, Tensor::zeros_like(r->first.image),
                                  Tensor::zeros_like(r->first.alpha), splat, opt, {}, {}, {}, gd, gn);
        auto gm = opt.get_grad(ParamType::Means).cpu();
        auto gq = opt.get_grad(ParamType::Rotation).cpu();
        auto objective = [&]() {
            auto out = gsplat_rasterize(camera, splat, bg, 1.f, false, GsplatRenderMode::RGB_D_N, true);
            auto d = out.depth.cpu(), n = out.normal.cpu();
            double sum = 0;
            for (size_t i = 0; i < w * h; ++i)
                sum += depth_weights[i] * d.ptr<float>()[i] + normal_weights[i] * n.ptr<float>()[i] + normal_weights[w * h + i] * n.ptr<float>()[w * h + i] + normal_weights[2 * w * h + i] * n.ptr<float>()[2 * w * h + i];
            return sum;
        };
        auto check = [&](Tensor& param, const Tensor& grad) {
            auto host = param.cpu();
            for (size_t j = 0; j < param.numel(); ++j) {
                const float original = host.ptr<float>()[j], eps = 1e-3f;
                float v = original + eps;
                ASSERT_EQ(cudaMemcpy(param.ptr<float>() + j, &v, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
                const double plus = objective();
                v = original - eps;
                ASSERT_EQ(cudaMemcpy(param.ptr<float>() + j, &v, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
                const double minus = objective();
                ASSERT_EQ(cudaMemcpy(param.ptr<float>() + j, &original, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
                const double numeric = (plus - minus) / (2 * eps);
                EXPECT_NEAR(grad.ptr<float>()[j], numeric, 2e-4 + .03 * std::abs(numeric)) << "component " << j;
            }
        };
        check(means, gm);
        check(rotation, gq);
    }
}

TEST_F(GsplatRasterizerTest, GeometryAnchorsAndDepthNormalsFollowCameraRays) {
    constexpr size_t w = 64, h = 48, pixels = w * h;
    auto view = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f}, {16}, Device::CUDA);
    for (const auto model : {::CameraModelType::PINHOLE, ::CameraModelType::FISHEYE,
                             ::CameraModelType::EQUIRECTANGULAR, ::CameraModelType::THIN_PRISM_FISHEYE}) {
        SCOPED_TRACE(static_cast<int>(model));
        const bool equi = model == ::CameraModelType::EQUIRECTANGULAR;
        auto K = Tensor::from_vector({equi ? float(w) : 28.f, 0.f, equi ? 0.f : w / 2.f,
                                      0.f, equi ? float(h) : 28.f, equi ? 0.f : h / 2.f, 0.f, 0.f, 1.f},
                                     {9}, Device::CUDA);
        auto radial = Tensor::from_vector({.02f, -.003f, 0.f, 0.f, 0.f, 0.f}, {6}, Device::CUDA);
        auto rays = Tensor::empty({h, w, 3}, Device::CUDA);
        gsplat_lfs::geometry_camera_rays(rays.ptr<float>(), w, h, K.ptr<float>(), model, radial.ptr<float>(), nullptr, nullptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto host = rays.cpu();
        std::vector<float> points(3 * pixels), prior(pixels), normals(3 * pixels), depths(pixels, 2.f);
        size_t valid = 0;
        for (size_t i = 0; i < pixels; ++i) {
            const float d = 2.f + .001f * i;
            prior[i] = 2.f * d + 1.f;
            if (std::isfinite(host.ptr<float>()[3 * i]))
                ++valid;
            for (int c = 0; c < 3; ++c) {
                points[3 * i + c] = d * host.ptr<float>()[3 * i + c];
                normals[c * pixels + i] = model == ::CameraModelType::PINHOLE ? (c == 2 ? -1.f : 0.f) : -host.ptr<float>()[3 * i + c];
            }
        }
        auto pts = Tensor::from_vector(points, {pixels, 3}, Device::CUDA);
        auto pr = Tensor::from_vector(prior, {h, w}, Device::CUDA);
        kernels::DepthCameraProjection projection;
        projection.model = static_cast<int>(model);
        projection.radial[0] = .02f;
        projection.radial[1] = -.003f;
        const float lo[3] = {-100, -100, -100}, hi[3] = {100, 100, 100};
        auto pairs = kernels::collect_depth_anchor_samples(pts.ptr<float>(), pixels, view.ptr<float>(), 28, 28, w / 2.f, h / 2.f,
                                                           pr.ptr<float>(), w, h, .01f, lo, hi, nullptr, projection);
        EXPECT_EQ(pairs.size(), valid);
        EXPECT_GT(pairs.size(), pixels / 2);
        for (auto pair : pairs)
            EXPECT_NEAR(pair.y, (pair.x - 1.f) / 2.f, 2e-5f);
        const auto fit = kernels::fit_depth_anchor_from_samples(pairs);
        ASSERT_TRUE(fit.depth.valid);
        EXPECT_NEAR(fit.depth.scale, .5f, 2e-4f);
        EXPECT_NEAR(fit.depth.shift, -.5f, 2e-4f);
        auto normal = Tensor::from_vector(normals, {3, h, w}, Device::CUDA);
        auto depth = Tensor::from_vector(depths, {h, w}, Device::CUDA);
        auto alpha = Tensor::ones({h, w}, Device::CUDA);
        auto gn = Tensor::zeros_like(normal), gd = Tensor::zeros_like(depth), ga = Tensor::zeros_like(depth);
        auto loss = Tensor::zeros({1}, Device::CUDA);
        auto partials = Tensor::empty({kernels::normal_consistency_partial_count(pixels)}, Device::CUDA);
        kernels::launch_normal_consistency_loss(normal.ptr<float>(), depth.ptr<float>(), alpha.ptr<float>(),
                                                gn.ptr<float>(), gd.ptr<float>(), ga.ptr<float>(), loss.ptr<float>(), partials.ptr<float>(),
                                                w, h, 28, 28, w / 2.f, h / 2.f, 1.f, nullptr, nullptr, rays.ptr<float>(), equi);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_NEAR(loss.cpu().ptr<float>()[0], 0.f, 2e-4f);
        const auto stats = partials.cpu();
        EXPECT_EQ(stats.ptr<float>()[kernels::normal_consistency_slots::kValid], 1.f);
        if (equi)
            EXPECT_EQ(stats.ptr<float>()[kernels::normal_consistency_slots::kCount], float(w * (h - 2)));
    }
}

class DepthAnchorSetupTest : public ::testing::Test {
protected:
    std::filesystem::path directory;
    Tensor means;

    void SetUp() override {
        directory = std::filesystem::temp_directory_path() /
                    ("lfs_anchor_setup_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(directory);
        means = Tensor::from_vector({0.f, 0.f, 2.f}, {1, 3}, Device::CUDA);
    }

    void TearDown() override { std::filesystem::remove_all(directory); }

    std::shared_ptr<Camera> camera(const std::filesystem::path& depth_path) {
        auto rotation = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CPU);
        auto cam = std::make_shared<Camera>(
            rotation, Tensor::zeros({3}, Device::CPU), 50, 50, 32, 24, Tensor(), Tensor(),
            lfs::core::CameraModelType::PINHOLE, "view.png", std::filesystem::path{}, std::filesystem::path{},
            64, 48, 0, 0, depth_path);
        cam->set_image_dimensions(64, 48);
        return cam;
    }
};

TEST_F(DepthAnchorSetupTest, FingerprintTracksDepthContentWithPreservedMetadata) {
    const auto path = directory / "view.png";
    std::vector<std::uint16_t> prior(64 * 48, 100);
    ASSERT_TRUE(save_png(path, prior.data(), 64, 48, 1, 16, 0));
    const auto cam = camera(path);
    const auto original = computeAnchorFingerprint(means, {cam});
    const auto size = std::filesystem::file_size(path);
    const auto mtime = std::filesystem::last_write_time(path);
    prior[100] = 200;
    ASSERT_TRUE(save_png(path, prior.data(), 64, 48, 1, 16, 0));
    std::filesystem::last_write_time(path, mtime);
    ASSERT_EQ(std::filesystem::file_size(path), size);
    EXPECT_NE(computeAnchorFingerprint(means, {cam}), original);
}

TEST_F(DepthAnchorSetupTest, FingerprintTracksObservedGeometry) {
    const auto path = directory / "view.png";
    std::ofstream(path) << "depth";
    const auto cam = camera(path);
    cam->set_sfm_observations({{0.f, 0.f, 0.f, 0.f, 2.f}});
    const auto original = computeAnchorFingerprint(means, {cam});
    cam->set_sfm_observations({{0.f, 0.f, 0.f, 0.f, 4.f}});
    EXPECT_NE(computeAnchorFingerprint(means, {cam}), original);
}

TEST_F(DepthAnchorSetupTest, FingerprintTracksSeedGeometryAndPreservesDeviceParity) {
    // The original v3 fingerprint with no cameras equals the persisted seed prefix.
    // Preserve its exact value when changing the sidecar schema in the future.
    EXPECT_EQ(computeAnchorSeedFingerprint(means), 0xc215545aa50c5be4ULL);
    const auto path = directory / "view.png";
    std::ofstream(path) << "depth";
    const auto cam = camera(path);
    const auto original = computeAnchorFingerprint(means, {cam});
    EXPECT_EQ(computeAnchorFingerprint(means.cpu(), {cam}), original);
    const auto changed = Tensor::from_vector({0.f, 0.f, 4.f}, {1, 3}, Device::CUDA);
    const auto sidecar = depthAnchorSidecarPath({cam});
    ASSERT_TRUE(writeDepthAnchorSidecar(sidecar, {}, original));
    EXPECT_NE(computeAnchorFingerprint(changed, {cam}), original);
    EXPECT_FALSE(readDepthAnchorSidecar(sidecar, computeAnchorFingerprint(changed, {cam})));
    EXPECT_TRUE(readDepthAnchorSidecar(sidecar, computeAnchorFingerprint(means, {cam})));
}

TEST_F(DepthAnchorSetupTest, UnreadableDepthCannotReuseOrPublishSidecar) {
    const auto path = directory / "missing.png";
    const auto cam = camera(path);
    const auto fingerprint = computeAnchorFingerprint(means, {cam});
    const auto sidecar = depthAnchorSidecarPath({cam});
    EXPECT_FALSE(writeDepthAnchorSidecar(sidecar, {}, fingerprint));
    std::ofstream(sidecar) << R"({"schema_version":0,"fingerprint":"0000000000000000","anchors":{}})";
    EXPECT_FALSE(readDepthAnchorSidecar(sidecar, fingerprint));
}

TEST_F(DepthAnchorSetupTest, FingerprintAndSidecarPreserveUnchangedInputs) {
    const auto path = directory / "view.png";
    std::ofstream(path) << "depth";
    const auto cam = camera(path);
    const auto original = computeAnchorFingerprint(means, {cam});
    EXPECT_EQ(computeAnchorFingerprint(means, {nullptr, camera({}), cam}), original);
    EXPECT_EQ(computeAnchorFingerprint(means, {camera(path)}), original);
    const auto copy = directory / "copy.png";
    std::filesystem::copy_file(path, copy);
    std::filesystem::last_write_time(copy, std::filesystem::last_write_time(path));
    EXPECT_EQ(computeAnchorFingerprint(means, {camera(copy)}), original);

    kernels::DepthAnchor anchor;
    anchor.valid = true;
    anchor.model = 1;
    anchor.scale = 3.25f;
    anchor.shift = 0.5f;
    anchor.floor = 0.01f;
    anchor.corr = 0.98f;
    anchor.samples = 250;
    anchor.depth = {true, 3.25f, 0.5f, 0.98f, 250};
    const auto sidecar = depthAnchorSidecarPath({cam});
    ASSERT_TRUE(writeDepthAnchorSidecar(sidecar, {{cam->image_name(), anchor}}, original));
    const auto cached = readDepthAnchorSidecar(sidecar, original);
    ASSERT_TRUE(cached);
    ASSERT_EQ(cached->size(), 1);
    const auto& actual = cached->at(cam->image_name());
    EXPECT_EQ(actual.valid, anchor.valid);
    EXPECT_EQ(actual.model, anchor.model);
    EXPECT_EQ(actual.scale, anchor.scale);
    EXPECT_EQ(actual.shift, anchor.shift);
    EXPECT_EQ(actual.floor, anchor.floor);
    EXPECT_EQ(actual.corr, anchor.corr);
    EXPECT_EQ(actual.samples, anchor.samples);
    EXPECT_EQ(actual.depth.valid, anchor.depth.valid);
    EXPECT_EQ(actual.depth.scale, anchor.depth.scale);
    EXPECT_EQ(actual.depth.shift, anchor.depth.shift);
    EXPECT_EQ(actual.depth.corr, anchor.depth.corr);
    EXPECT_EQ(actual.depth.samples, anchor.depth.samples);
    auto mismatch = original;
    ++mismatch.hash;
    EXPECT_FALSE(readDepthAnchorSidecar(sidecar, mismatch));
    mismatch = original;
    ++mismatch.version;
    EXPECT_FALSE(readDepthAnchorSidecar(sidecar, mismatch));
    std::ofstream(sidecar) << "{invalid";
    EXPECT_FALSE(readDepthAnchorSidecar(sidecar, original));
}

TEST_F(DepthAnchorSetupTest, FingerprintStillTracksMetadataAndPose) {
    const auto path = directory / "view.png";
    std::ofstream(path) << "depth";
    const auto cam = camera(path);
    const auto original = computeAnchorFingerprint(means, {cam});
    const auto mtime = std::filesystem::last_write_time(path);
    std::filesystem::last_write_time(path, mtime + std::chrono::seconds(1));
    EXPECT_NE(computeAnchorFingerprint(means, {cam}), original);
    std::filesystem::last_write_time(path, mtime);
    cam->translate(Tensor::from_vector({1.f, 0.f, 0.f}, {3}, Device::CPU));
    EXPECT_NE(computeAnchorFingerprint(means, {cam}), original);
}

TEST_F(DepthAnchorSetupTest, DamagedDepthPropagatesDecodeError) {
    const auto path = directory / "view.tiff";
    std::ofstream(path) << "not an image\n";
    auto cam = camera(path);
    // The caller must receive the decoder error after the fit workers have joined.
    EXPECT_THROW((void)computeRawDepthAnchors(means, {cam}, -1, 0), std::exception);
}

TEST_F(DepthAnchorSetupTest, ProgressFailurePropagatesWithIdleWorkers) {
    const auto path = directory / "view.png";
    std::vector<std::uint16_t> prior(64 * 48, 0);
    ASSERT_TRUE(save_png(path, prior.data(), 64, 48, 1, 16, 1));
    auto cam = camera(path);
    EXPECT_THROW((void)computeRawDepthAnchors(means, {cam}, -1, 0,
                                              [](std::size_t, std::size_t) { throw std::runtime_error("progress failed"); }),
                 std::runtime_error);
}

TEST_F(DepthAnchorSetupTest, MissingAndZeroDepthRemainEmpty) {
    EXPECT_TRUE(computeRawDepthAnchors(means, {nullptr, camera({})}, -1, 0).empty());
    const auto path = directory / "view.png";
    std::vector<std::uint16_t> prior(64 * 48, 0);
    ASSERT_TRUE(save_png(path, prior.data(), 64, 48, 1, 16, 1));
    std::size_t calls = 0;
    EXPECT_TRUE(computeRawDepthAnchors(means, {nullptr, camera({}), camera(path)}, -1, 0,
                                       [&](std::size_t completed, std::size_t total) {
                                           EXPECT_EQ(completed, 1);
                                           EXPECT_EQ(total, 1);
                                           ++calls;
                                       })
                    .empty());
    EXPECT_EQ(calls, 1);
    EXPECT_TRUE(computeRawDepthAnchors(Tensor(), {camera(path)}, -1, 0).empty());
}

// The anchor must come from the surface the camera sees. The sparse cloud also holds points behind that surface on
// the same rays; fitting the prior against them made every target too far. Here the hidden points are the
// majority, so an anchor fitted against the whole cloud lands on them (shift near 3) instead of the surface.
TEST(DepthAnchorFit, UsesOnlyThePointsTheCameraObserved) {
    constexpr int width = 64;
    constexpr int height = 48;
    constexpr float focal = 50.0f;
    const auto surface_depth = [](const float u) { return 2.0f + 2.0f * u / width; };

    const auto directory = std::filesystem::temp_directory_path() / "lfs_depth_anchor_visible";
    std::filesystem::create_directories(directory);
    const auto depth_path = directory / "view.png";
    std::vector<std::uint16_t> prior(static_cast<size_t>(width) * height);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            prior[static_cast<size_t>(y) * width + x] =
                static_cast<std::uint16_t>(std::lround(surface_depth(x + 0.5f) / 10.0f * 65535.0f));
    ASSERT_TRUE(lfs::core::save_png(depth_path, prior.data(), width, height, 1, 16, 1));

    auto R = Tensor::from_vector(std::vector<float>{1, 0, 0, 0, 1, 0, 0, 0, 1}, {3, 3}, Device::CPU);
    auto T = Tensor::zeros({3}, Device::CPU);
    auto camera = std::make_shared<lfs::core::Camera>(
        R, T, focal, focal, width / 2.0f, height / 2.0f, Tensor(), Tensor(), lfs::core::CameraModelType::PINHOLE,
        "view.png", std::filesystem::path{}, std::filesystem::path{}, width, height, 0, 0, depth_path);
    camera->set_image_dimensions(width, height);

    std::vector<lfs::core::Camera::SfmObservation> observations;
    std::vector<float> cloud;
    for (int y = 1; y < height; y += 2) {
        for (int x = 1; x < width; x += 2) {
            const float u = x + 0.5f;
            const float v = y + 0.5f;
            const float rx = (u - width / 2.0f) / focal;
            const float ry = (v - height / 2.0f) / focal;
            const float z = surface_depth(u);
            observations.push_back({u, v, rx * z, ry * z, z});
            cloud.insert(cloud.end(), {rx * z, ry * z, z});
            for (int k = 0; k < 3; ++k) {
                const float hidden = z + 3.0f + 0.01f * k;
                cloud.insert(cloud.end(), {rx * hidden, ry * hidden, hidden});
            }
        }
    }
    camera->set_sfm_observations(std::move(observations));
    const auto means = Tensor::from_vector(cloud, {cloud.size() / 3, size_t{3}}, Device::CUDA);

    const auto anchors = lfs::training::computeRawDepthAnchors(means, {camera}, -1, 0);
    std::filesystem::remove_all(directory);
    ASSERT_TRUE(anchors.contains("view.png"));
    const auto& depth = anchors.at("view.png").depth;
    ASSERT_TRUE(depth.valid);
    EXPECT_NEAR(depth.scale, 10.0f, 0.1f);
    EXPECT_NEAR(depth.shift, 0.0f, 0.05f);
}

TEST_F(GsplatRasterizerTest, ExpectedRadialDepthBehindCameraHasCorrectGradients) {
    for (const auto model : {lfs::core::CameraModelType::EQUIRECTANGULAR, lfs::core::CameraModelType::FISHEYE, lfs::core::CameraModelType::THIN_PRISM_FISHEYE}) {
        SCOPED_TRACE(static_cast<int>(model));
        auto R = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
        Camera camera(R, Tensor::zeros({3}, Device::CUDA), 16, 16, 32, 24, {}, {},
                      model, "rear", "", {}, 64, 48, 0);
        auto splat = make_visible_splat(1);
        const float pos[3] = {3.f, .2f, -.4f};
        ASSERT_EQ(cudaMemcpy(splat->means().ptr<float>(), pos, sizeof(pos), cudaMemcpyHostToDevice), cudaSuccess);
        const float scales[3] = {-.3f, -.5f, -1.5f};
        ASSERT_EQ(cudaMemcpy(splat->scaling_raw().ptr<float>(), scales, sizeof(scales), cudaMemcpyHostToDevice), cudaSuccess);
        auto bg = Tensor::full({3}, .7f, Device::CUDA);
        for (const auto mode : {GsplatRenderMode::ED, GsplatRenderMode::RGB_ED}) {
            AdamConfig cfg;
            cfg.initial_capacity = 1;
            AdamOptimizer opt(*splat, cfg);
            opt.allocate_gradients(1);
            auto r = gsplat_rasterize_forward(camera, *splat, bg, 0, 0, 0, 0, 1.f, false, mode, true);
            ASSERT_TRUE(r.has_value());
            auto alpha = r->first.alpha.cpu(), depth = r->first.depth.cpu();
            std::vector<float> weights(64 * 48, 0.f);
            int count = 0;
            for (size_t i = 0; i < weights.size(); ++i)
                if (alpha.ptr<float>()[i] > .2f) {
                    weights[i] = 1.f;
                    ++count;
                    EXPECT_NEAR(depth.ptr<float>()[i], std::sqrt(9.2f), 2e-5f);
                }
            if (count <= 10) {
                release_ctx_arena(r->second);
                FAIL() << "Insufficient rear-hemisphere coverage: " << count;
            }
            for (auto& weight : weights)
                weight /= count;
            auto gd = Tensor::from_vector(weights, {48, 64}, Device::CUDA);
            gsplat_rasterize_backward(r->second, {}, {}, *splat, opt, {}, {}, {}, gd, {}, .6f);
            auto gm = opt.get_grad(ParamType::Means).cpu();
            for (int c = 0; c < 3; ++c)
                EXPECT_NEAR(gm.ptr<float>()[c], pos[c] / std::sqrt(9.2f), 2e-4f);
            auto go = opt.get_grad(ParamType::Opacity).cpu();
            EXPECT_NEAR(go.ptr<float>()[0], 0.f, 1e-5f);
            auto gs = opt.get_grad(ParamType::Scaling).cpu();
            EXPECT_NEAR(gs.ptr<float>()[0], 0.f, 1e-5f);
            EXPECT_NEAR(gs.ptr<float>()[1], 0.f, 1e-5f);
            EXPECT_NEAR(gs.ptr<float>()[2], .6f * std::exp(-1.5f), 1e-5f);
        }
    }
}

namespace {

    struct GutQuantGuard {
        GutQuantGuard() { sh_value::set_sh_value_quant_enabled_for_testing(true); }
        ~GutQuantGuard() { sh_value::set_sh_value_quant_enabled_for_testing(std::nullopt); }
    };

    std::vector<uint8_t> gut_tensor_bytes(const Tensor& tensor) {
        const auto host = tensor.cpu().contiguous();
        const auto* data = static_cast<const uint8_t*>(host.data_ptr());
        return {data, data + host.bytes()};
    }

    // Fisheye distortion with the pinhole fixture's focal length, so the
    // millimetre-sized SH fixture covers pixels of a single 16x16 tile.
    Camera make_narrow_fisheye_camera(int w, int h) {
        auto R = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
        auto T = Tensor::from_vector({0.f, 0.f, 3.f}, {3}, Device::CUDA);
        auto radial = Tensor::from_vector(
            {0.03556234340872849f, 0.007709264733622488f,
             0.0006652110074087792f, -0.0003144582282973898f},
            {4}, Device::CPU);
        return Camera(
            R, T,
            500.f, 500.f,
            static_cast<float>(w) * 0.5f, static_cast<float>(h) * 0.5f,
            radial, Tensor(),
            lfs::core::CameraModelType::FISHEYE,
            "test_narrow_fisheye",
            "",
            std::filesystem::path{},
            w, h,
            0);
    }

    SplatData make_sh_storage_fixture(size_t n, int degree) {
        const size_t rest = sh_rest_coefficients_for_degree(degree);
        std::vector<float> means(n * 3), rotation(n * 4, 0.f), sh(n * rest * 3);
        std::vector<float> opacity(n, -100.f);
        for (size_t i = 0; i < n; ++i) {
            means[3 * i] = (static_cast<float>(i % 17) - 8.f) * 0.001f;
            means[3 * i + 1] = (static_cast<float>(i % 13) - 6.f) * 0.001f;
            rotation[4 * i] = 1.f;
            for (size_t j = 0; j < rest * 3; ++j)
                sh[i * rest * 3 + j] = (static_cast<float>((i * 7 + j * 11) % 43) - 21.f) *
                                       (0.003f + 0.001f * static_cast<float>(i / 256));
        }
        opacity[0] = 2.f;
        opacity[256] = 1.f;
        return SplatData(degree,
                         Tensor::from_vector(means, {n, 3}, Device::CUDA),
                         Tensor::full({n, 1, 3}, 0.3f, Device::CUDA),
                         Tensor::from_vector(sh, {n, rest, 3}, Device::CUDA),
                         Tensor::full({n, 3}, -4.f, Device::CUDA),
                         Tensor::from_vector(rotation, {n, 4}, Device::CUDA),
                         Tensor::from_vector(opacity, {n, 1}, Device::CUDA), 1.f);
    }

    SplatData decoded_sh_reference(const SplatData& quantized) {
        auto reference = quantized.clone();
        reference.shN() = Tensor::zeros(
            {sh_swizzled_float_count(quantized.size(), quantized.max_sh_coeffs_rest())}, Device::CUDA);
        sh_value::decode_shN_u16_to_float4(
            reinterpret_cast<const uint16_t*>(quantized.shN().data_ptr()),
            quantized.shN_value_bounds().ptr<float>(), reference.shN().ptr<float>(),
            quantized.size(), quantized.max_sh_coeffs_rest());
        reference.shN_value_bounds() = {};
        return reference;
    }

} // namespace

TEST(GsplatRasterizerQuantTest, DecodedFp32AndQ16AreBitwiseEqualAcrossBandsAndWarmup) {
    GutQuantGuard guard;
    constexpr size_t n = 257;
    for (const int layout_degree : {1, 2, 3}) {
        auto seed = make_sh_storage_fixture(n, layout_degree);
        ASSERT_TRUE(sh_value::apply_shN_value_quant(seed));
        auto decoded = decoded_sh_reference(seed);
        for (bool fisheye : {false, true}) {
            auto camera = fisheye ? make_narrow_fisheye_camera(16, 16) : make_camera(16, 16);
            auto bg = Tensor::full({3}, 0.2f, Device::CUDA);
            for (int active_degree = 0; active_degree <= layout_degree; ++active_degree) {
                for (const int iteration : {999, 1000, 1001}) {
                    SCOPED_TRACE(::testing::Message() << layout_degree << '/' << active_degree
                                                      << " fisheye=" << fisheye << " iteration=" << iteration);
                    Tensor reference_image, reference_alpha, reference_grad, reference_moments, reference_bounds;
                    for (int arm = 0; arm < 2; ++arm) {
                        auto model = arm ? seed.clone() : decoded.clone();
                        model.set_active_sh_degree(active_degree);
                        AdamConfig cfg;
                        cfg.initial_capacity = n + 256;
                        AdamOptimizer opt(model, cfg);
                        opt.allocate_gradients();
                        auto result = gsplat_rasterize_forward(
                            camera, model, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
                        ASSERT_TRUE(result.has_value()) << result.error();
                        ASSERT_GT(result->second.n_isects, 0);
                        EXPECT_GT(result->first.alpha.max().item<float>(), 0.f);
                        if (!arm) {
                            reference_image = result->first.image.clone();
                            reference_alpha = result->first.alpha.clone();
                        } else {
                            EXPECT_EQ(gut_tensor_bytes(result->first.image), gut_tensor_bytes(reference_image));
                            EXPECT_EQ(gut_tensor_bytes(result->first.alpha), gut_tensor_bytes(reference_alpha));
                            EXPECT_EQ(result->second.shN.data_ptr(), model.shN().data_ptr());
                            EXPECT_EQ(result->second.shN.dtype(), DataType::Float16);
                        }
                        auto grad_image = Tensor::full(result->first.image.shape(), 0.7f, Device::CUDA);
                        auto grad_alpha = Tensor::full(result->first.alpha.shape(), 0.3f, Device::CUDA);
                        gsplat_rasterize_backward(result->second, grad_image, grad_alpha, model, opt, Tensor{});
                        auto& grad = opt.get_grad(ParamType::ShN);
                        if (!arm) {
                            reference_grad = grad.clone();
                        } else {
                            // Color gradients are summed with atomics across warps, so the
                            // arms differ only in rounding; step both from one gradient.
                            const float scale = reference_grad.abs().max().item<float>();
                            EXPECT_LE((grad - reference_grad).abs().max().item<float>(), 1e-5f * scale);
                            grad.copy_from(reference_grad);
                        }
                        const auto params_before = gut_tensor_bytes(model.shN());
                        opt.step(iteration);
                        const auto* state = opt.get_state(ParamType::ShN);
                        ASSERT_NE(state, nullptr);
                        EXPECT_EQ(state->step_count, active_degree > 0 && iteration > 1000 ? 1 : 0);
                        if (iteration <= 1000 || active_degree == 0)
                            EXPECT_EQ(gut_tensor_bytes(model.shN()), params_before);
                        if (!arm) {
                            reference_moments = state->exp_avg.clone();
                            reference_bounds = state->joint_bounds.clone();
                        } else {
                            EXPECT_EQ(gut_tensor_bytes(state->exp_avg), gut_tensor_bytes(reference_moments));
                            EXPECT_EQ(gut_tensor_bytes(state->joint_bounds), gut_tensor_bytes(reference_bounds));
                        }
                    }
                }
            }
        }
    }
}

TEST(GsplatRasterizerQuantTest, ShBackwardWithoutDirectionGradNeedsNoCoefficientStorage) {
    GutQuantGuard guard;
    constexpr size_t n = 257;
    auto model = make_sh_storage_fixture(n, 3);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(model));
    auto reference = decoded_sh_reference(model);
    auto dirs = Tensor::full({n, 3}, 0.3f, Device::CUDA);
    auto v_colors = Tensor::full({n, 3}, 0.7f, Device::CUDA);
    for (uint32_t degree = 0; degree <= 3; ++degree) {
        auto expected = Tensor::zeros({n, 16, 3}, Device::CUDA);
        auto actual = Tensor::zeros_like(expected);
        auto without_values = Tensor::zeros_like(expected);
        auto expected_dirs = Tensor::zeros({n, 3}, Device::CUDA);
        auto actual_dirs = Tensor::zeros_like(expected_dirs);
        gsplat_lfs::spherical_harmonics_swizzled_bwd(
            16, degree, 3, dirs.ptr<float>(), reference.sh0().ptr<float>(), reference.shN().ptr<float>(),
            nullptr, v_colors.ptr<float>(), n, true, expected.ptr<float>(), expected_dirs.ptr<float>());
        gsplat_lfs::spherical_harmonics_swizzled_bwd(
            16, degree, 3, dirs.ptr<float>(), model.sh0().ptr<float>(),
            reinterpret_cast<const float*>(model.shN().data_ptr()), nullptr, v_colors.ptr<float>(), n,
            true, actual.ptr<float>(), actual_dirs.ptr<float>(), 3, nullptr, model.shN_value_bounds().ptr<float>());
        gsplat_lfs::spherical_harmonics_swizzled_bwd(
            16, degree, 3, dirs.ptr<float>(), nullptr, nullptr, nullptr, v_colors.ptr<float>(), n,
            false, without_values.ptr<float>(), nullptr);
        EXPECT_EQ(gut_tensor_bytes(actual), gut_tensor_bytes(expected));
        EXPECT_EQ(gut_tensor_bytes(without_values), gut_tensor_bytes(expected));
        EXPECT_LT(max_abs_diff_tensors(actual_dirs, expected_dirs), 1e-6f);
    }
}

// The training backward adds SH gradients straight into the optimizer's sh0
// and swizzled shN gradients; it must match the canonical [N, K, 3] output.
TEST(GsplatRasterizerQuantTest, ShBackwardAddsIntoSwizzledGradients) {
    GutQuantGuard guard;
    constexpr size_t n = 257;
    constexpr float kPrior = 0.25f;
    auto model = make_sh_storage_fixture(n, 3);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(model));
    const auto reference = decoded_sh_reference(model);
    auto dirs = Tensor::full({n, 3}, 0.3f, Device::CUDA);
    auto v_colors = Tensor::full({n, 3}, 0.7f, Device::CUDA);
    for (uint32_t degree = 0; degree <= 3; ++degree) {
        SCOPED_TRACE(degree);
        auto canonical = Tensor::zeros({n, 16, 3}, Device::CUDA);
        gsplat_lfs::spherical_harmonics_swizzled_bwd(
            16, degree, 3, dirs.ptr<float>(), reference.sh0().ptr<float>(), reference.shN().ptr<float>(),
            nullptr, v_colors.ptr<float>(), n, false, canonical.ptr<float>(), nullptr);

        auto sh0_grad = Tensor::full({n, 1, 3}, kPrior, Device::CUDA);
        auto shN_grad = Tensor::full({sh_swizzled_float_count(n, kShMaxCoeffsRest)}, kPrior, Device::CUDA);
        const gsplat_lfs::ShGradientTarget target{
            .sh0 = sh0_grad.ptr<float>(),
            .shN = shN_grad.ptr<float>(),
            .shN_slots = sh_float4_slots_for_rest(kShMaxCoeffsRest),
        };
        gsplat_lfs::spherical_harmonics_swizzled_bwd(
            16, degree, 3, dirs.ptr<float>(), model.sh0().ptr<float>(),
            reinterpret_cast<const float*>(model.shN().data_ptr()), nullptr, v_colors.ptr<float>(), n,
            false, nullptr, nullptr, 3, nullptr, model.shN_value_bounds().ptr<float>(), target);

        const auto expected = canonical.cpu().to_vector();
        const auto sh0 = sh0_grad.cpu().to_vector();
        const auto shN = shN_grad.cpu().to_vector();
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t c = 0; c < 3; ++c) {
                ASSERT_FLOAT_EQ(sh0[i * 3 + c], kPrior + expected[i * 48 + c]);
                for (uint32_t k = 1; k < 16; ++k) {
                    const uint32_t offset = (k - 1) * 3 + c;
                    const size_t at = size_t{sh_swizzled_index(i, offset / 4)} * 4 + offset % 4;
                    ASSERT_FLOAT_EQ(shN[at], kPrior + expected[i * 48 + k * 3 + c]) << "i=" << i << " k=" << k;
                }
            }
        }
    }
}

TEST(GsplatRasterizerQuantTest, FirstQ16AndSteadyForwardsAllocateNoDecodedShTensor) {
    GutQuantGuard guard;
    ASSERT_TRUE(release_gsplat_rasterizer_thread_local_caches());
    auto model = make_sh_storage_fixture(4097, 3);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(model));
    auto reference = decoded_sh_reference(model);
    model.set_active_sh_degree(3);
    reference.set_active_sh_degree(3);
    auto camera = make_camera(16, 16);
    auto bg = Tensor::zeros({3}, Device::CUDA);
    for (int i = 0; i < 5; ++i) {
        auto result = gsplat_rasterize_forward(
            camera, reference, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(result.has_value()) << result.error();
        release_ctx_arena(result->second);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    Tensor::trim_memory_pool();
    for (int i = 0; i < 30; ++i) {
        const auto before = alloc_counter::snapshot();
        auto result = gsplat_rasterize_forward(
            camera, model, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(result.has_value()) << result.error();
        ASSERT_GT(result->second.n_isects, 0);
        EXPECT_EQ(result->second.shN.data_ptr(), model.shN().data_ptr());
        EXPECT_EQ(result->second.shN.dtype(), DataType::Float16);
        release_ctx_arena(result->second);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(alloc_counter::delta_since(before), 0u) << "q16 forward " << i;
    }
}

TEST(RasterizerBackgroundImage, RejectsBackgroundOfAnotherSize) {
    // The blend reads a background image with the strides of the rendered region; a background made at
    // another size (for example the camera's full resolution while training renders a downscaled image)
    // must be refused instead of mixing up pixels and colour planes.
    constexpr int width = 32;
    constexpr int height = 24;
    auto camera = make_camera(width, height);
    auto model = make_visible_splat(4);
    auto background = Tensor::zeros({3}, Device::CUDA);
    const auto wrong = Tensor::full({size_t{3}, size_t{height * 2}, size_t{width * 2}}, 0.5f, Device::CUDA);
    const auto right = Tensor::full({size_t{3}, size_t{height}, size_t{width}}, 0.5f, Device::CUDA);

    auto rejected = fast_rasterize_forward(camera, *model, background, 0, 0, 0, 0, false, wrong);
    ASSERT_FALSE(rejected.has_value());
    EXPECT_EQ(rejected.error().code(), lfs::ErrorCode::InvalidArgument);

    auto accepted = fast_rasterize_forward(camera, *model, background, 0, 0, 0, 0, false, right);
    ASSERT_TRUE(accepted.has_value()) << lfs::format_for_developer(accepted.error());
    accepted->second.release_forward_context();

    for (const bool use_gut : {false, true}) {
        try {
            (void)gsplat_rasterize_forward(
                camera, *model, background, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB, use_gut, wrong);
            FAIL() << "gsplat accepted a background of another size (gut=" << use_gut << ")";
        } catch (const std::runtime_error& error) {
            EXPECT_NE(std::string_view(error.what()).find("does not match"), std::string_view::npos);
        }
        auto ok = gsplat_rasterize_forward(
            camera, *model, background, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB, use_gut, right);
        ASSERT_TRUE(ok.has_value()) << ok.error();
        release_ctx_arena(ok->second);
    }
}

TEST_F(GsplatRasterizerTest, NonMipGutDoesNotCullSubpixelGaussianWithOpacity) {
    constexpr int width = 32;
    constexpr int height = 32;
    auto camera = make_camera(width, height);
    auto model = make_visible_splat(1);
    // Land dead-center on pixel (16, 16) at pixel coordinate (16.5, 16.5) with z = 3, fx = 500.
    const float px_world = (16.5f - 16.0f) * 3.0f / 500.0f;
    model->means_raw().copy_from(Tensor::from_vector({px_world, px_world, 0.0f}, {1, 3}, Device::CUDA));
    // Sub-pixel scale: 500 * 8e-5 / 3 = 0.0133 px -> mip compensation ~ 6e-4, so
    // opacity(0.5) * compensation (~3e-4) < 1/255 would falsely cull if applied when mip_filter=false.
    model->scaling_raw().fill_(std::log(8.0e-5f));
    model->opacity_raw().fill_(0.0f); // sigmoid(0) = 0.5
    auto background = Tensor::zeros({3}, Device::CUDA);

    auto result = gsplat_rasterize_forward(
        camera, *model, background, 0, 0, 0, 0, 1.0f, /*mip_filter=*/false,
        GsplatRenderMode::RGB, /*use_gut=*/true);
    ASSERT_TRUE(result.has_value()) << result.error();
    const auto alpha_cpu = result->first.alpha.cpu().to_vector();
    release_ctx_arena(result->second);
    EXPECT_NEAR(alpha_cpu[16 * width + 16], 0.5f, 0.05f);
}

TEST_F(GsplatRasterizerTest, SurfaceDepthInclinedPlaneMatchesAnalyticAndParity) {
    constexpr size_t w = 64, h = 48;
    const float fx = 80.0f, fy = 80.0f, cx = w * 0.5f, cy = h * 0.5f;
    auto R = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
    auto T = Tensor::zeros({3}, Device::CUDA);
    Camera camera(R, T, fx, fy, cx, cy, Tensor::zeros({3}, Device::CPU), Tensor::zeros({2}, Device::CPU),
                  lfs::core::CameraModelType::PINHOLE, "inclined_plane", "", {}, w, h, 0);

    // 60-degree tilted flat Gaussian (local Z rotated around Y by 60 deg):
    // n = (sin 60, 0, cos 60), s_t = exp(-1.1) ~= 0.333m at z = 3.0m -> rho ~= 0.32 < 0.5 (no limiter clamp).
    const float angle = 60.0f * 3.14159265f / 180.0f;
    const float half = 0.5f * angle;
    const float nx = std::sin(angle), nz = std::cos(angle);
    auto means = Tensor::from_vector({0.0f, 0.0f, 3.0f}, {1, 3}, Device::CUDA);
    auto rotation = Tensor::from_vector({std::cos(half), 0.0f, std::sin(half), 0.0f}, {1, 4}, Device::CUDA);
    auto scales = Tensor::from_vector({-1.1f, -1.1f, -5.0f}, {1, 3}, Device::CUDA);
    SplatData splat(0, means, Tensor::full({1, 1, 3}, 0.5f, Device::CUDA),
                    Tensor::zeros({1, 0, 3}, Device::CUDA), scales, rotation,
                    Tensor::full({1}, 2.0f, Device::CUDA), 1.0f);
    auto bg = Tensor::full({3}, 0.2f, Device::CUDA);

    auto gut_surf = gsplat_rasterize(camera, splat, bg, 1.f, false, GsplatRenderMode::RGB_D, true, {}, true);
    const auto gut_d = gut_surf.depth.cpu().to_vector();
    const auto gut_a = gut_surf.alpha.cpu().to_vector();
    auto gut_center = gsplat_rasterize(camera, splat, bg, 1.f, false, GsplatRenderMode::RGB_D, true, {}, false);
    const auto gut_cd = gut_center.depth.cpu().to_vector();
    auto fast_surf = fast_rasterize(camera, splat, bg, false, {}, false, 1.0f, true);
    const auto fast_d = fast_surf.depth.cpu().to_vector();
    const auto fast_a = fast_surf.alpha.cpu().to_vector();
    auto fast_center = fast_rasterize(camera, splat, bg, false, {}, false, 1.0f, false);
    const auto fast_cd = fast_center.depth.cpu().to_vector();

    int covered = 0;
    float max_plane_swing = 0.0f;
    for (size_t y = 0; y < h; ++y) {
        for (size_t x = 0; x < w; ++x) {
            const size_t i = y * w + x;
            if (gut_a[i] <= 0.25f || fast_a[i] <= 0.25f)
                continue;
            ++covered;
            const float rx = (static_cast<float>(x) + 0.5f - cx) / fx;
            const float z_plane = (3.0f * nz) / (nx * rx + nz);
            const float z_gut = gut_d[i] / gut_a[i];
            const float z_fast = fast_d[i] / fast_a[i];
            const float z_gut_c = gut_cd[i] / gut_a[i];
            const float z_fast_c = fast_cd[i] / fast_a[i];
            max_plane_swing = std::max(max_plane_swing, std::abs(z_plane - 3.0f));
            EXPECT_NEAR(z_gut, z_plane, 0.01f) << "GUT surface depth at (" << x << "," << y << ")";
            EXPECT_NEAR(z_fast, z_plane, 0.015f) << "FastGS surface depth at (" << x << "," << y << ")";
            EXPECT_NEAR(z_gut, z_fast, 0.015f) << "GUT vs FastGS parity at (" << x << "," << y << ")";
            EXPECT_NEAR(z_gut_c, 3.0f, 1e-4f);
            EXPECT_NEAR(z_fast_c, 3.0f, 1e-4f);
        }
    }
    EXPECT_GT(covered, 50);
    EXPECT_GT(max_plane_swing, 0.25f) << "inclined plane must span meaningful depth variation";
}

TEST_F(GsplatRasterizerTest, GutSurfaceDepthGradientsMatchFiniteDifferences) {
    for (const auto model : {lfs::core::CameraModelType::PINHOLE, lfs::core::CameraModelType::FISHEYE,
                             lfs::core::CameraModelType::EQUIRECTANGULAR, lfs::core::CameraModelType::THIN_PRISM_FISHEYE}) {
        SCOPED_TRACE(static_cast<int>(model));
        constexpr size_t w = 64, h = 48;
        auto R = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
        auto T = Tensor::zeros({3}, Device::CUDA);
        const bool pinhole = model == lfs::core::CameraModelType::PINHOLE;
        Camera camera(R, T, 32.f, 32.f, w / 2.f, h / 2.f,
                      Tensor::zeros({pinhole ? 3UL : 4UL}, Device::CPU),
                      Tensor::zeros({pinhole ? 2UL : 4UL}, Device::CPU),
                      model, "gut_surface_fd", "", {}, w, h, 0);
        auto means = Tensor::from_vector({0.25f, -0.15f, 3.0f}, {1, 3}, Device::CUDA);
        auto rotation = Tensor::from_vector({0.90f, 0.15f, 0.38f, -0.12f}, {1, 4}, Device::CUDA);
        auto scales = Tensor::from_vector({-0.6f, -0.8f, -2.0f}, {1, 3}, Device::CUDA);
        SplatData splat(0, means, Tensor::full({1, 1, 3}, 0.5f, Device::CUDA),
                        Tensor::zeros({1, 0, 3}, Device::CUDA), scales, rotation,
                        Tensor::full({1}, 1.5f, Device::CUDA), 1.0f);
        auto bg = Tensor::full({3}, 0.25f, Device::CUDA);

        AdamConfig cfg;
        cfg.initial_capacity = 1;
        AdamOptimizer opt(splat, cfg);
        opt.allocate_gradients(1);
        auto fwd = gsplat_rasterize_forward(
            camera, splat, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB_D, true, {}, nullptr, true);
        ASSERT_TRUE(fwd.has_value()) << fwd.error();
        const auto alpha_cpu = fwd->first.alpha.cpu().to_vector();
        std::vector<float> dw(w * h, 0.0f);
        int active_px = 0;
        for (size_t y = 0; y < h; ++y) {
            for (size_t x = 0; x < w; ++x) {
                const size_t i = y * w + x;
                if (alpha_cpu[i] > 0.2f) {
                    ++active_px;
                    dw[i] = (static_cast<float>(x) - w * 0.5f) * 0.02f + (static_cast<float>(y) - h * 0.5f) * 0.015f + 0.1f;
                }
            }
        }
        ASSERT_GT(active_px, 10);
        auto gd = Tensor::from_vector(dw, {h, w}, Device::CUDA);
        gsplat_rasterize_backward(fwd->second, Tensor::zeros_like(fwd->first.image),
                                  Tensor::zeros_like(fwd->first.alpha), splat, opt, {}, {}, {}, gd);
        const auto gm = opt.get_grad(ParamType::Means).cpu().to_vector();
        const auto gs = opt.get_grad(ParamType::Scaling).cpu().to_vector();
        const auto gq = opt.get_grad(ParamType::Rotation).cpu().to_vector();

        auto objective = [&]() {
            auto out = gsplat_rasterize(camera, splat, bg, 1.f, false, GsplatRenderMode::RGB_D, true, {}, true);
            const auto d = out.depth.cpu().to_vector();
            double sum = 0.0;
            for (size_t i = 0; i < w * h; ++i)
                sum += static_cast<double>(dw[i]) * static_cast<double>(d[i]);
            return sum;
        };
        auto check = [&](Tensor& param, const std::vector<float>& grad, const char* label) {
            const auto host = param.cpu().to_vector();
            for (size_t j = 0; j < host.size(); ++j) {
                const float orig = host[j], eps = 1e-3f;
                float v = orig + eps;
                ASSERT_EQ(cudaMemcpy(param.ptr<float>() + j, &v, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
                const double plus = objective();
                v = orig - eps;
                ASSERT_EQ(cudaMemcpy(param.ptr<float>() + j, &v, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
                const double minus = objective();
                ASSERT_EQ(cudaMemcpy(param.ptr<float>() + j, &orig, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
                const double num = (plus - minus) / (2.0 * eps);
                EXPECT_NEAR(grad[j], num, 2e-3 + 0.03 * std::abs(num)) << label << "[" << j << "]";
            }
        };
        check(means, gm, "means");
        check(scales, gs, "scales");
        check(rotation, gq, "rotation");
    }
}

TEST_F(GsplatRasterizerTest, FastGSSurfaceDepthGradientsMatchFiniteDifferences) {
    constexpr size_t w = 64, h = 48;
    auto R = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
    auto T = Tensor::zeros({3}, Device::CUDA);
    Camera camera(R, T, 70.f, 70.f, w / 2.f, h / 2.f, Tensor(), Tensor(),
                  lfs::core::CameraModelType::PINHOLE, "fastgs_surface_fd", "", {}, w, h, 0);

    // Tilted anisotropic surfel well inside rho < 0.5 (no limiter clamp).
    auto means = Tensor::from_vector({0.15f, -0.10f, 3.2f}, {1, 3}, Device::CUDA);
    auto rotation = Tensor::from_vector({0.90f, 0.14f, 0.38f, -0.15f}, {1, 4}, Device::CUDA);
    auto scales = Tensor::from_vector({-1.15f, -1.35f, -3.2f}, {1, 3}, Device::CUDA);
    SplatData splat(0, means, Tensor::full({1, 1, 3}, 0.5f, Device::CUDA),
                    Tensor::zeros({1, 0, 3}, Device::CUDA), scales, rotation,
                    Tensor::full({1}, 1.5f, Device::CUDA), 1.0f);
    auto bg = Tensor::full({3}, 0.25f, Device::CUDA);

    auto fwd0 = fast_rasterize(camera, splat, bg, false, {}, false, 1.0f, true);
    const auto alpha_cpu = fwd0.alpha.cpu().to_vector();
    std::vector<float> dw(w * h, 0.0f);
    int active_px = 0;
    for (size_t y = 0; y < h; ++y) {
        for (size_t x = 0; x < w; ++x) {
            const size_t i = y * w + x;
            if (alpha_cpu[i] > 0.2f) {
                ++active_px;
                dw[i] = (static_cast<float>(x) - w * 0.5f) * 0.03f + (static_cast<float>(y) - h * 0.5f) * 0.02f + 0.1f;
            }
        }
    }
    ASSERT_GT(active_px, 10);
    auto gd = Tensor::from_vector(dw, {h, w}, Device::CUDA);

    // 1. Full analytical backward vs central finite differences (means, scales, rotation).
    {
        AdamConfig cfg;
        cfg.initial_capacity = 1;
        AdamOptimizer opt(splat, cfg);
        opt.allocate_gradients(1);
        opt.zero_grad(0);
        auto fwd = fast_rasterize_forward(camera, splat, bg, 0, 0, 0, 0, false, {}, false, true, 1.0f, false, nullptr, true);
        ASSERT_TRUE(fwd.has_value()) << lfs::format_for_developer(fwd.error());
        FastGSFusedExtraGradients extra;
        extra.value_only_geometry_grad = false;
        fast_rasterize_backward(fwd->second, Tensor::zeros_like(fwd->first.image), splat, opt, {}, {},
                                DensificationType::None, 1, extra, gd, {}, /*defer_optimizer_step=*/true);
        const auto gm = opt.get_grad(ParamType::Means).cpu().to_vector();
        const auto gs = opt.get_grad(ParamType::Scaling).cpu().to_vector();
        const auto gq = opt.get_grad(ParamType::Rotation).cpu().to_vector();

        auto objective = [&]() {
            auto out = fast_rasterize(camera, splat, bg, false, {}, false, 1.0f, true);
            const auto d = out.depth.cpu().to_vector();
            double sum = 0.0;
            for (size_t i = 0; i < w * h; ++i)
                sum += static_cast<double>(dw[i]) * static_cast<double>(d[i]);
            return sum;
        };
        auto check = [&](Tensor& param, const std::vector<float>& grad, const char* label) {
            const auto host = param.cpu().to_vector();
            for (size_t j = 0; j < host.size(); ++j) {
                const float orig = host[j], eps = 1e-3f;
                float v = orig + eps;
                ASSERT_EQ(cudaMemcpy(param.ptr<float>() + j, &v, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
                const double plus = objective();
                v = orig - eps;
                ASSERT_EQ(cudaMemcpy(param.ptr<float>() + j, &v, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
                const double minus = objective();
                ASSERT_EQ(cudaMemcpy(param.ptr<float>() + j, &orig, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
                const double num = (plus - minus) / (2.0 * eps);
                EXPECT_NEAR(grad[j], num, 2e-3 + 0.03 * std::abs(num)) << label << "[" << j << "]";
            }
        };
        check(means, gm, "means");
        check(scales, gs, "scales");
        check(rotation, gq, "rotation");
    }

    // 2. value_only_geometry_grad=true (LiDAR FastGS path): depth loss still drives rotation,
    // scale, and mean gradients via the conjugate plane while keeping opacity gradient exact 0.
    {
        AdamConfig cfg;
        cfg.initial_capacity = 1;
        AdamOptimizer opt(splat, cfg);
        opt.allocate_gradients(1);
        opt.zero_grad(0);
        auto fwd = fast_rasterize_forward(camera, splat, bg, 0, 0, 0, 0, false, {}, false, true, 1.0f, false, nullptr, true);
        ASSERT_TRUE(fwd.has_value()) << lfs::format_for_developer(fwd.error());
        FastGSFusedExtraGradients extra;
        extra.value_only_geometry_grad = true;
        fast_rasterize_backward(fwd->second, Tensor::zeros_like(fwd->first.image), splat, opt, {}, {},
                                DensificationType::None, 1, extra, gd, {}, /*defer_optimizer_step=*/true);
        const auto gm = opt.get_grad(ParamType::Means).cpu().to_vector();
        const auto gs = opt.get_grad(ParamType::Scaling).cpu().to_vector();
        const auto gq = opt.get_grad(ParamType::Rotation).cpu().to_vector();
        const auto go = opt.get_grad(ParamType::Opacity).cpu().to_vector();
        EXPECT_FLOAT_EQ(go[0], 0.0f);
        EXPECT_GT(std::abs(gm[0]) + std::abs(gm[1]) + std::abs(gm[2]), 1e-3f);
        EXPECT_GT(std::abs(gs[0]) + std::abs(gs[1]) + std::abs(gs[2]), 1e-3f);
        EXPECT_GT(std::abs(gq[0]) + std::abs(gq[1]) + std::abs(gq[2]) + std::abs(gq[3]), 1e-3f);
        // Scale gradient from the conjugate plane q alone is invariant to uniform scaling (sum ~ 0 modulo dilation).
        for (float v : gm)
            EXPECT_TRUE(std::isfinite(v));
        for (float v : gs)
            EXPECT_TRUE(std::isfinite(v));
        for (float v : gq)
            EXPECT_TRUE(std::isfinite(v));
    }
}

TEST_F(GsplatRasterizerTest, GUTSurfaceDepthValueOnlyAndClampBehavior) {
    constexpr size_t w = 64, h = 48;
    auto R = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
    auto T = Tensor::zeros({3}, Device::CUDA);
    Camera camera(R, T, 48.f, 48.f, w * 0.5f, h * 0.5f,
                  Tensor::zeros({3}, Device::CPU), Tensor::zeros({2}, Device::CPU),
                  lfs::core::CameraModelType::PINHOLE, "gut_vo", "", {}, w, h, 0);
    auto bg = Tensor::zeros({3}, Device::CUDA);

    // 1. value_only_geometry_grad=true on RGB_D_N keeps opacity gradient exact 0 under pure depth+normal
    // loss while still driving non-zero finite means/scales/rotation gradients through surface depth & normal.
    {
        const float half_a = 0.5f * (60.f * 3.14159265f / 180.f);
        auto means = Tensor::from_vector({0.0f, 0.0f, 3.0f}, {1, 3}, Device::CUDA);
        auto rotation = Tensor::from_vector({std::cos(half_a), 0.f, std::sin(half_a), 0.f}, {1, 4}, Device::CUDA);
        auto scales = Tensor::from_vector({std::log(0.9f), std::log(0.9f), std::log(0.03f)}, {1, 3}, Device::CUDA);
        SplatData splat(0, means, Tensor::full({1, 1, 3}, 0.5f, Device::CUDA),
                        Tensor::zeros({1, 0, 3}, Device::CUDA), scales, rotation,
                        Tensor::full({1}, 1.2f, Device::CUDA), 1.f);
        auto fwd = gsplat_rasterize_forward(camera, splat, bg, 0, 0, 0, 0, 1.f, false,
                                            GsplatRenderMode::RGB_D_N, true, {}, nullptr, true);
        ASSERT_TRUE(fwd.has_value());
        const auto alpha_cpu = fwd->first.alpha.cpu().to_vector();
        std::vector<float> dw(w * h, 0.f), nw(3 * w * h, 0.f);
        int active_px = 0;
        for (size_t i = 0; i < w * h; ++i) {
            if (alpha_cpu[i] > 0.2f) {
                ++active_px;
                dw[i] = 0.05f;
                nw[i] = 0.02f;
                nw[w * h + i] = -0.01f;
                nw[2 * w * h + i] = 0.015f;
            }
        }
        ASSERT_GT(active_px, 10);
        auto gd = Tensor::from_vector(dw, {h, w}, Device::CUDA);
        auto gn = Tensor::from_vector(nw, {3, h, w}, Device::CUDA);
        AdamConfig cfg;
        cfg.initial_capacity = 1;
        AdamOptimizer opt(splat, cfg);
        opt.allocate_gradients(1);
        opt.zero_grad(0);
        gsplat_rasterize_backward(fwd->second, Tensor::zeros_like(fwd->first.image),
                                  Tensor::zeros_like(fwd->first.alpha), splat, opt,
                                  {}, {}, {}, gd, gn, 0.f, nullptr, /*value_only_geometry_grad=*/true);
        const auto gm = opt.get_grad(ParamType::Means).cpu().to_vector();
        const auto gs = opt.get_grad(ParamType::Scaling).cpu().to_vector();
        const auto gq = opt.get_grad(ParamType::Rotation).cpu().to_vector();
        const auto go = opt.get_grad(ParamType::Opacity).cpu().to_vector();
        EXPECT_FLOAT_EQ(go[0], 0.0f);
        EXPECT_GT(std::abs(gm[0]) + std::abs(gm[1]) + std::abs(gm[2]), 1e-3f);
        EXPECT_GT(std::abs(gs[0]) + std::abs(gs[1]) + std::abs(gs[2]), 1e-3f);
        EXPECT_GT(std::abs(gq[0]) + std::abs(gq[1]) + std::abs(gq[2]) + std::abs(gq[3]), 1e-3f);
        for (float v : gm)
            EXPECT_TRUE(std::isfinite(v));
        for (float v : gs)
            EXPECT_TRUE(std::isfinite(v));
        for (float v : gq)
            EXPECT_TRUE(std::isfinite(v));
    }

    // 2. Grazing elongated surfel: t_star must stay clamped within [0.67 * t_c, 2.0 * t_c]
    // (no extreme depth spikes) and backward must stay finite.
    {
        const float half_a = 0.5f * (84.f * 3.14159265f / 180.f);
        auto means = Tensor::from_vector({0.0f, 0.0f, 2.0f}, {1, 3}, Device::CUDA);
        auto rotation = Tensor::from_vector({std::cos(half_a), 0.f, std::sin(half_a), 0.f}, {1, 4}, Device::CUDA);
        auto scales = Tensor::from_vector({std::log(2.5f), std::log(1.5f), std::log(0.01f)}, {1, 3}, Device::CUDA);
        SplatData splat(0, means, Tensor::full({1, 1, 3}, 0.5f, Device::CUDA),
                        Tensor::zeros({1, 0, 3}, Device::CUDA), scales, rotation,
                        Tensor::full({1}, 1.5f, Device::CUDA), 1.f);
        auto fwd = gsplat_rasterize_forward(camera, splat, bg, 0, 0, 0, 0, 1.f, false,
                                            GsplatRenderMode::RGB_D, true, {}, nullptr, true);
        ASSERT_TRUE(fwd.has_value());
        const auto depth_cpu = fwd->first.depth.cpu().to_vector();
        const auto alpha_cpu = fwd->first.alpha.cpu().to_vector();
        int checked = 0;
        for (size_t y = 0; y < h; ++y) {
            for (size_t x = 0; x < w; ++x) {
                const size_t i = y * w + x;
                if (alpha_cpu[i] <= 0.1f)
                    continue;
                const float z_norm = depth_cpu[i] / alpha_cpu[i];
                const float rx = (static_cast<float>(x) + 0.5f - w * 0.5f) / 48.f;
                const float ry = (static_cast<float>(y) + 0.5f - h * 0.5f) / 48.f;
                const float z_tc = 2.0f / (1.0f + rx * rx + ry * ry);
                EXPECT_GE(z_norm, 0.67f * z_tc - 1e-3f);
                EXPECT_LE(z_norm, 2.00f * z_tc + 1e-3f);
                ++checked;
            }
        }
        EXPECT_GT(checked, 20);
        auto gd = Tensor::full({h, w}, 0.05f, Device::CUDA);
        AdamConfig cfg;
        cfg.initial_capacity = 1;
        AdamOptimizer opt(splat, cfg);
        opt.allocate_gradients(1);
        opt.zero_grad(0);
        gsplat_rasterize_backward(fwd->second, Tensor::zeros_like(fwd->first.image),
                                  Tensor::zeros_like(fwd->first.alpha), splat, opt,
                                  {}, {}, {}, gd, {}, 0.f, nullptr, /*value_only_geometry_grad=*/true);
        for (const auto p : {ParamType::Means, ParamType::Scaling, ParamType::Rotation, ParamType::Opacity}) {
            for (float v : opt.get_grad(p).cpu().to_vector()) {
                EXPECT_TRUE(std::isfinite(v));
            }
        }
        EXPECT_FLOAT_EQ(opt.get_grad(ParamType::Opacity).cpu().to_vector()[0], 0.0f);

        // Verify clamped t* mean gradient matches central finite differences on pixels where t* is clamped.
        std::vector<float> clamp_w(w * h, 0.f);
        int clamped_px = 0;
        for (size_t y = 0; y < h; ++y) {
            for (size_t x = 0; x < w; ++x) {
                const size_t i = y * w + x;
                if (alpha_cpu[i] <= 0.1f)
                    continue;
                const float z_norm = depth_cpu[i] / alpha_cpu[i];
                const float rx = (static_cast<float>(x) + 0.5f - w * 0.5f) / 48.f;
                const float ry = (static_cast<float>(y) + 0.5f - h * 0.5f) / 48.f;
                const float z_tc = 2.0f / (1.0f + rx * rx + ry * ry);
                if (std::abs(z_norm - 0.67f * z_tc) < 2e-3f || std::abs(z_norm - 2.0f * z_tc) < 2e-3f) {
                    clamp_w[i] = 0.05f;
                    ++clamped_px;
                }
            }
        }
        EXPECT_GT(clamped_px, 5);
        auto gd_clamp = Tensor::from_vector(clamp_w, {h, w}, Device::CUDA);
        opt.zero_grad(0);
        auto fwd2 = gsplat_rasterize_forward(camera, splat, bg, 0, 0, 0, 0, 1.f, false,
                                             GsplatRenderMode::RGB_D, true, {}, nullptr, true);
        ASSERT_TRUE(fwd2.has_value());
        gsplat_rasterize_backward(fwd2->second, Tensor::zeros_like(fwd2->first.image),
                                  Tensor::zeros_like(fwd2->first.alpha), splat, opt,
                                  {}, {}, {}, gd_clamp, {}, 0.f, nullptr, /*value_only_geometry_grad=*/false);
        const auto gm_clamp = opt.get_grad(ParamType::Means).cpu().to_vector();
        auto obj_clamp = [&]() {
            auto out = gsplat_rasterize(camera, splat, bg, 1.f, false, GsplatRenderMode::RGB_D, true, {}, true);
            const auto d = out.depth.cpu().to_vector();
            double sum = 0.0;
            for (size_t i = 0; i < w * h; ++i)
                sum += static_cast<double>(clamp_w[i]) * static_cast<double>(d[i]);
            return sum;
        };
        const auto m_host = means.cpu().to_vector();
        for (size_t j = 0; j < 3; ++j) {
            const float orig = m_host[j], eps = 1e-3f;
            float v = orig + eps;
            ASSERT_EQ(cudaMemcpy(means.ptr<float>() + j, &v, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
            const double plus = obj_clamp();
            v = orig - eps;
            ASSERT_EQ(cudaMemcpy(means.ptr<float>() + j, &v, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
            const double minus = obj_clamp();
            ASSERT_EQ(cudaMemcpy(means.ptr<float>() + j, &orig, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
            const double num = (plus - minus) / (2.0 * eps);
            EXPECT_NEAR(gm_clamp[j], num, 2e-3 + 0.03 * std::abs(num)) << "clamped mean[" << j << "]";
        }
    }

    // 3. GUT RGB_ED with value_only_geometry_grad=true must NOT leak expected-depth alpha
    // denominator gradients into opacity, and FastGS RGB-only forward must reject grad_depth.
    {
        auto means = Tensor::from_vector({0.0f, 0.0f, 3.0f}, {1, 3}, Device::CUDA);
        auto rotation = Tensor::from_vector({1.f, 0.f, 0.f, 0.f}, {1, 4}, Device::CUDA);
        auto scales = Tensor::from_vector({std::log(0.4f), std::log(0.4f), std::log(0.1f)}, {1, 3}, Device::CUDA);
        SplatData splat(0, means, Tensor::full({1, 1, 3}, 0.5f, Device::CUDA),
                        Tensor::zeros({1, 0, 3}, Device::CUDA), scales, rotation,
                        Tensor::full({1}, 1.0f, Device::CUDA), 1.f);
        auto fwd_ed = gsplat_rasterize_forward(camera, splat, bg, 0, 0, 0, 0, 1.f, false,
                                               GsplatRenderMode::RGB_ED, true, {}, nullptr, true);
        ASSERT_TRUE(fwd_ed.has_value());
        auto gd = Tensor::full({h, w}, 0.05f, Device::CUDA);
        AdamConfig cfg;
        cfg.initial_capacity = 1;
        AdamOptimizer opt(splat, cfg);
        opt.allocate_gradients(1);
        opt.zero_grad(0);
        gsplat_rasterize_backward(fwd_ed->second, Tensor::zeros_like(fwd_ed->first.image),
                                  Tensor::zeros_like(fwd_ed->first.alpha), splat, opt,
                                  {}, {}, {}, gd, {}, 0.f, nullptr, /*value_only_geometry_grad=*/true);
        EXPECT_FLOAT_EQ(opt.get_grad(ParamType::Opacity).cpu().to_vector()[0], 0.0f);

        // FastGS RGB-only forward must throw cleanly if backward supplies grad_depth.
        auto fwd_rgb = fast_rasterize_forward(camera, splat, bg, 0, 0, 0, 0, false, {}, false, false, 1.0f, false, nullptr, true);
        ASSERT_TRUE(fwd_rgb.has_value());
        EXPECT_THROW(
            fast_rasterize_backward(fwd_rgb->second, Tensor::zeros_like(fwd_rgb->first.image), splat, opt, {}, {},
                                    DensificationType::None, 1, {}, gd, {}, /*defer_optimizer_step=*/true),
            std::runtime_error);
    }
}
