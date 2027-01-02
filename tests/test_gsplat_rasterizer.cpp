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
#include "gsplat_view_render.hpp"
#include "gut_camera_model_cuda.hpp"
#include "io/cache_image_loader.hpp"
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
#include <glm/gtc/quaternion.hpp>
#include <gtest/gtest.h>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

using namespace lfs::training;
using namespace lfs::core;

namespace {

    void release_ctx_arena(GsplatRasterizeContext& ctx) {
        // Isect pointers are TLS high-water — never cudaFree them.
        ctx.flatten_ids_ptr = nullptr;
        GlobalArenaManager::instance().get_arena().end_frame(ctx.frame_id, ctx.stream);
    }

    using TilePairs = std::vector<std::pair<uint32_t, int32_t>>;

    // (tile, primitive id) of every intersection in output order.
    TilePairs read_tile_pairs(const gsplat_lfs::IntersectTileResult& isect, const Tensor& tile_offsets) {
        std::vector<int32_t> ids(isect.n_sort);
        if (!ids.empty()) {
            EXPECT_EQ(cudaMemcpy(ids.data(), isect.flatten_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
        }
        const auto offsets_cpu = tile_offsets.cpu();
        const int32_t* const offsets = offsets_cpu.ptr<int32_t>();
        TilePairs pairs;
        pairs.reserve(ids.size());
        for (uint32_t tile = 0; tile + 1u < tile_offsets.numel(); ++tile) {
            for (int32_t i = offsets[tile]; i < offsets[tile + 1u]; ++i) {
                pairs.emplace_back(tile, ids.at(static_cast<size_t>(i)));
            }
        }
        EXPECT_EQ(pairs.size(), ids.size());
        return pairs;
    }

    TilePairs pairs_in_tiles(const TilePairs& pairs, const uint32_t begin, const uint32_t end) {
        TilePairs selected;
        std::copy_if(pairs.begin(), pairs.end(), std::back_inserter(selected),
                     [&](const auto& pair) { return pair.first >= begin && pair.first < end; });
        return selected;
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

    // Seen from the origin, a primitive's position is its view direction.
    const auto camera = Tensor::eye(4, Device::CUDA);
    const auto dirs_gpu = Tensor::from_vector(dirs, {count, 3u}, Device::CUDA);
    const auto sh0_gpu = Tensor::from_vector(sh0, {count, 1u, 3u}, Device::CUDA);
    const auto shn_gpu = Tensor::from_vector(swizzled, {swizzled.size()}, Device::CUDA);
    const auto grads_gpu = Tensor::from_vector(color_grads, {count, 3u}, Device::CUDA);
    auto colors_gpu = Tensor::empty({count, 3u}, Device::CUDA, DataType::Float32);
    gsplat_lfs::launch_spherical_harmonics_swizzled_fwd_kernel(active_degree, layout_degree, 3, dirs_gpu.ptr<float>(), camera.ptr<float>(), 1, count, sh0_gpu.ptr<float>(), shn_gpu.ptr<float>(), nullptr, nullptr, colors_gpu.ptr<float>());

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
    gsplat_lfs::launch_spherical_harmonics_swizzled_bwd_kernel(active_degree, layout_degree, 3, dirs_gpu.ptr<float>(), camera.ptr<float>(), 1, count, sh0_gpu.ptr<float>(), shn_gpu.ptr<float>(), nullptr, grads_gpu.ptr<float>(), active_coefficients, true, coeff_grads_gpu.ptr<float>(), dir_grads_gpu.ptr<float>());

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

TEST(GsplatRasterizerTestPositive, AggregateIntersectionsRenderOnColdAndWarmCache) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        GTEST_SKIP() << "CUDA device unavailable";
    }
    struct CacheCleanup {
        std::optional<std::string> prior_bin = lfs::core::environment::value("LFS_GSPLAT_BIN_SIZE");
        ~CacheCleanup() {
            (void)lfs::core::environment::set_value("LFS_GSPLAT_BIN_SIZE", prior_bin.value_or(""));
            (void)gsplat_lfs::release_intersect_thread_local_cache();
        }
    } cleanup;
    // Pin 16px tiles so this fixture exercises the 256x256-tile #2185 partitioner
    // rather than auto-coarsening to 64px macro-bins.
    ASSERT_TRUE(lfs::core::environment::set_value("LFS_GSPLAT_BIN_SIZE", "16"));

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

    // Start at frame zero even when earlier tests have used the arena. An empty
    // rolling-shutter cache slot must not shadow the global-shutter view matrix.
    GlobalArenaManager::instance().reset();
    auto run_once = [&](uint64_t expected_frame_id) {
        auto r = gsplat_rasterize_forward(
            camera, *splat, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB,
            /*use_gut=*/true);
        EXPECT_TRUE(r.has_value()) << r.error();
        auto output = std::move(r->first);
        auto ctx = std::move(r->second);
        EXPECT_EQ(ctx.frame_id, expected_frame_id);
        EXPECT_TRUE(output.image.is_valid());
        EXPECT_EQ(output.image.ndim(), 3);
        EXPECT_EQ(output.image.shape()[0], 3u);
        auto grad_image = Tensor::ones_like(output.image);
        auto grad_alpha = Tensor::zeros_like(output.alpha);
        gsplat_rasterize_backward(ctx, grad_image, grad_alpha, *splat, opt, Tensor{});
        return output.image.clone();
    };

    auto image0 = run_once(0);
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
    auto image1 = run_once(1);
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
    struct RestoreBin {
        std::optional<std::string> prior = lfs::core::environment::value("LFS_GSPLAT_BIN_SIZE");
        ~RestoreBin() {
            (void)lfs::core::environment::set_value("LFS_GSPLAT_BIN_SIZE", prior.value_or(""));
        }
    } restore_bin;
    ASSERT_TRUE(lfs::core::environment::set_value("LFS_GSPLAT_BIN_SIZE", "16"));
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
        return gsplat_lfs::intersect_tile(m.ptr<float>(), r.ptr<int32_t>(), d.ptr<float>(), n, 16, tw, th, counts.ptr<int32_t>(), offsets.ptr<int32_t>(), nullptr, range);
    };
    const auto full = intersect({});
    ASSERT_GT(full.n_sort, 0);
    const auto full_pairs = read_tile_pairs(full, offsets);
    EXPECT_TRUE(std::is_sorted(full_pairs.begin(), full_pairs.end())) << "equal depths must keep the primitive order";
    std::vector<int32_t> totals(n, 0), expected_counts(n);
    ASSERT_EQ(cudaMemcpy(expected_counts.data(), counts.ptr<int32_t>(), n * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
    int64_t sum = 0;
    // Includes partial rows, empty tiles, one-tile ranges and the last tile.
    for (uint32_t begin = 0; begin < tw * th;) {
        const uint32_t end = std::min(tw * th, begin + 1 + begin % 6);
        const auto batch = intersect({begin, end});
        EXPECT_EQ(read_tile_pairs(batch, offsets), pairs_in_tiles(full_pairs, begin, end));
        std::vector<int32_t> batch_counts(n);
        ASSERT_EQ(cudaMemcpy(batch_counts.data(), counts.ptr<int32_t>(), n * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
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

TEST(DepthAnchorFit, SparseObservationsAreNotSwampedByCorruptedCloudProjection) {
    constexpr int width = 64;
    constexpr int height = 48;
    constexpr float focal = 50.0f;
    const auto surface_depth = [](const float u) { return 2.0f + 4.0f * u / width; };

    const auto directory = std::filesystem::temp_directory_path() / "lfs_depth_anchor_sparse_obs";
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

    // Only 48 true observed tracks (< 256 legacy threshold) alongside 1,500 corrupted cloud points
    // at wrong depths: observation-first LMedS must fit the 48 real tracks cleanly without swamping.
    std::vector<lfs::core::Camera::SfmObservation> observations;
    std::vector<float> cloud;
    for (int iy = 0; iy < 6; ++iy) {
        for (int ix = 0; ix < 8; ++ix) {
            const float u = 4.5f + ix * 7.5f;
            const float v = 4.5f + iy * 7.5f;
            const float rx = (u - width / 2.0f) / focal;
            const float ry = (v - height / 2.0f) / focal;
            const float z = surface_depth(u);
            observations.push_back({u, v, rx * z, ry * z, z});
            cloud.insert(cloud.end(), {rx * z, ry * z, z});
        }
    }
    for (int y = 0; y < height; y += 2) {
        for (int x = 0; x < width; x += 2) {
            const float u = x + 0.5f;
            const float v = y + 0.5f;
            const float rx = (u - width / 2.0f) / focal;
            const float ry = (v - height / 2.0f) / focal;
            const float z_wrong = 1.0f + 0.2f * (static_cast<float>(x) / width);
            cloud.insert(cloud.end(), {rx * z_wrong, ry * z_wrong, z_wrong});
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

TEST(DepthAnchorFit, HonorsMaskPolicyInversionNoneAndThreeClass) {
    struct ScopedImageLoader {
        ScopedImageLoader() {
            lfs::core::set_image_loader([](const lfs::core::ImageLoadParams& p) {
                auto [data, w, h, c] = lfs::core::load_image(p.path, p.resize_factor, p.max_width);
                if (!data)
                    throw std::runtime_error("failed to load test mask");
                std::vector<float> buf(static_cast<size_t>(h) * w);
                for (size_t i = 0; i < buf.size(); ++i)
                    buf[i] = static_cast<float>(data[i * static_cast<size_t>(c)]) / 255.0f;
                lfs::core::free_image(data);
                return Tensor::from_vector(
                    buf, TensorShape({static_cast<size_t>(1), static_cast<size_t>(h), static_cast<size_t>(w)}),
                    Device::CPU);
            });
        }
        ~ScopedImageLoader() { lfs::core::set_image_loader({}); }
    } loader_guard;

    constexpr int width = 64;
    constexpr int height = 48;
    constexpr float focal = 50.0f;
    // Left half (x < 32): prior encodes z/10 (true scale = 10).
    // Right half (x >= 32): prior encodes z/20 (true scale = 20).
    // Strong vertical gradient keeps var(prior) >> kDepthLossTargetVarRidge on both halves.
    const auto surface_depth = [](const float u, const float v) {
        return 2.0f + 2.0f * u / width + 6.0f * v / height;
    };

    const auto directory = std::filesystem::temp_directory_path() / "lfs_depth_anchor_mask_policy";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto depth_path = directory / "view.png";
    const auto uniform_depth_path = directory / "view_uniform.png";
    const auto bin_mask_path = directory / "mask_bin.png";
    const auto three_mask_path = directory / "mask_3c.png";

    std::vector<std::uint16_t> prior(static_cast<size_t>(width) * height);
    std::vector<std::uint16_t> uniform_prior(static_cast<size_t>(width) * height);
    std::vector<std::uint8_t> bin_mask(static_cast<size_t>(width) * height);
    std::vector<std::uint8_t> three_mask(static_cast<size_t>(width) * height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const float z = surface_depth(x + 0.5f, y + 0.5f);
            const bool left = x < width / 2;
            const float denom = left ? 10.0f : 20.0f;
            prior[static_cast<size_t>(y) * width + x] =
                static_cast<std::uint16_t>(std::lround(z / denom * 65535.0f));
            uniform_prior[static_cast<size_t>(y) * width + x] =
                static_cast<std::uint16_t>(std::lround(z / 10.0f * 65535.0f));
            // Binary mask: 255 on left, 0 on right.
            bin_mask[static_cast<size_t>(y) * width + x] = left ? 255 : 0;
            // Three-class mask: left = Segment (128, excluded), right = Keep (255, kept).
            three_mask[static_cast<size_t>(y) * width + x] = left ? 128 : 255;
        }
    }
    ASSERT_TRUE(lfs::core::save_png(depth_path, prior.data(), width, height, 1, 16, 1));
    ASSERT_TRUE(lfs::core::save_png(uniform_depth_path, uniform_prior.data(), width, height, 1, 16, 1));
    ASSERT_TRUE(lfs::core::save_png(bin_mask_path, bin_mask.data(), width, height, 1, 8, 1));
    ASSERT_TRUE(lfs::core::save_png(three_mask_path, three_mask.data(), width, height, 1, 8, 1));

    auto make_cam = [&](const std::filesystem::path& dp, const std::filesystem::path& mp) {
        auto R = Tensor::from_vector(std::vector<float>{1, 0, 0, 0, 1, 0, 0, 0, 1}, {3, 3}, Device::CPU);
        auto T = Tensor::zeros({3}, Device::CPU);
        auto cam = std::make_shared<lfs::core::Camera>(
            R, T, focal, focal, width / 2.0f, height / 2.0f, Tensor(), Tensor(),
            lfs::core::CameraModelType::PINHOLE,
            "view.png", std::filesystem::path{}, mp, width, height, 0, 0, dp);
        cam->set_image_dimensions(width, height);
        std::vector<lfs::core::Camera::SfmObservation> obs;
        for (int y = 1; y < height; y += 2) {
            for (int x = 1; x < width; x += 2) {
                const float u = x + 0.5f;
                const float v = y + 0.5f;
                const float rx = (u - width / 2.0f) / focal;
                const float ry = (v - height / 2.0f) / focal;
                const float z = surface_depth(u, v);
                obs.push_back({u, v, rx * z, ry * z, z});
            }
        }
        cam->set_sfm_observations(std::move(obs));
        return cam;
    };

    std::vector<float> cloud;
    for (int y = 1; y < height; y += 2) {
        for (int x = 1; x < width; x += 2) {
            const float u = x + 0.5f;
            const float v = y + 0.5f;
            const float rx = (u - width / 2.0f) / focal;
            const float ry = (v - height / 2.0f) / focal;
            const float z = surface_depth(u, v);
            cloud.insert(cloud.end(), {rx * z, ry * z, z});
        }
    }
    const auto means = Tensor::from_vector(cloud, {cloud.size() / 3, size_t{3}}, Device::CUDA);

    // 1) Ignore (non-inverted): selects left half -> scale ~ 10.
    {
        auto cam = make_cam(depth_path, bin_mask_path);
        const lfs::training::DepthAnchorMaskPolicy pol{
            .mode = lfs::core::param::MaskMode::Ignore,
            .invert_masks = false,
            .mask_threshold = 0.5f};
        const auto anchors = lfs::training::computeRawDepthAnchors(means, {cam}, -1, 0, {}, true, pol);
        ASSERT_TRUE(anchors.contains("view.png"));
        ASSERT_TRUE(anchors.at("view.png").depth.valid);
        EXPECT_NEAR(anchors.at("view.png").depth.scale, 10.0f, 0.25f);
    }
    // 2) Ignore (inverted): selects right half -> scale ~ 20.
    {
        auto cam = make_cam(depth_path, bin_mask_path);
        const lfs::training::DepthAnchorMaskPolicy pol{
            .mode = lfs::core::param::MaskMode::Ignore,
            .invert_masks = true,
            .mask_threshold = 0.5f};
        const auto anchors = lfs::training::computeRawDepthAnchors(means, {cam}, -1, 0, {}, true, pol);
        ASSERT_TRUE(anchors.contains("view.png"));
        ASSERT_TRUE(anchors.at("view.png").depth.valid);
        EXPECT_NEAR(anchors.at("view.png").depth.scale, 20.0f, 0.5f);
    }
    // 3) SegmentAndIgnore (three-class): excludes left Segment (128), keeps right Keep (255) -> scale ~ 20.
    {
        auto cam = make_cam(depth_path, three_mask_path);
        const lfs::training::DepthAnchorMaskPolicy pol{
            .mode = lfs::core::param::MaskMode::SegmentAndIgnore,
            .invert_masks = false,
            .mask_threshold = 0.5f};
        const auto anchors = lfs::training::computeRawDepthAnchors(means, {cam}, -1, 0, {}, true, pol);
        ASSERT_TRUE(anchors.contains("view.png"));
        ASSERT_TRUE(anchors.at("view.png").depth.valid);
        EXPECT_NEAR(anchors.at("view.png").depth.scale, 20.0f, 0.5f);
    }
    // 4) MaskMode::None: ignores missing/declared mask paths cleanly instead of skipping the camera.
    {
        auto cam = make_cam(uniform_depth_path, directory / "does_not_exist.png");
        const lfs::training::DepthAnchorMaskPolicy pol{
            .mode = lfs::core::param::MaskMode::None,
            .invert_masks = false,
            .mask_threshold = 0.5f};
        const auto anchors = lfs::training::computeRawDepthAnchors(means, {cam}, -1, 0, {}, true, pol);
        ASSERT_TRUE(anchors.contains("view.png"));
        ASSERT_TRUE(anchors.at("view.png").depth.valid);
        EXPECT_NEAR(anchors.at("view.png").depth.scale, 10.0f, 0.25f);
    }
    // 5) use_alpha_as_mask: excludes right half via RGBA alpha channel -> scale ~ 10; inverted -> ~ 20;
    //    and content-hashes mask files & in-memory masks even if file path/size/mtime or revision match.
    {
        const auto rgba_path = directory / "view_rgba.png";
        std::vector<std::uint8_t> rgba(static_cast<size_t>(width) * height * 4, 128);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                rgba[(static_cast<size_t>(y) * width + x) * 4 + 3] = (x < width / 2) ? 255 : 0;
            }
        }
        ASSERT_TRUE(lfs::core::save_png(rgba_path, rgba.data(), width, height, 4, 8, 1));
        auto R = Tensor::from_vector(std::vector<float>{1, 0, 0, 0, 1, 0, 0, 0, 1}, {3, 3}, Device::CPU);
        auto T = Tensor::zeros({3}, Device::CPU);
        auto cam_alpha = std::make_shared<lfs::core::Camera>(
            R, T, focal, focal, width / 2.0f, height / 2.0f, Tensor(), Tensor(),
            lfs::core::CameraModelType::PINHOLE,
            "view_rgba.png", rgba_path, std::filesystem::path{}, width, height, 0, 0, depth_path);
        cam_alpha->set_image_dimensions(width, height);
        cam_alpha->set_has_alpha(true);
        std::vector<lfs::core::Camera::SfmObservation> obs;
        for (int y = 1; y < height; y += 2) {
            for (int x = 1; x < width; x += 2) {
                const float u = x + 0.5f, v = y + 0.5f;
                const float z = surface_depth(u, v);
                obs.push_back({u, v, ((u - width / 2.0f) / focal) * z, ((v - height / 2.0f) / focal) * z, z});
            }
        }
        cam_alpha->set_sfm_observations(std::move(obs));

        const lfs::training::DepthAnchorMaskPolicy pol_alpha{
            .mode = lfs::core::param::MaskMode::Ignore,
            .invert_masks = false,
            .mask_threshold = 0.5f,
            .use_alpha_as_mask = true};
        const auto anchors_a = lfs::training::computeRawDepthAnchors(means, {cam_alpha}, -1, 0, {}, true, pol_alpha);
        ASSERT_TRUE(anchors_a.contains("view_rgba.png"));
        ASSERT_TRUE(anchors_a.at("view_rgba.png").depth.valid);
        EXPECT_NEAR(anchors_a.at("view_rgba.png").depth.scale, 10.0f, 0.25f);

        const lfs::training::DepthAnchorMaskPolicy pol_alpha_inv{
            .mode = lfs::core::param::MaskMode::Ignore,
            .invert_masks = true,
            .mask_threshold = 0.5f,
            .use_alpha_as_mask = true};
        const auto anchors_ai = lfs::training::computeRawDepthAnchors(means, {cam_alpha}, -1, 0, {}, true, pol_alpha_inv);
        ASSERT_TRUE(anchors_ai.contains("view_rgba.png"));
        ASSERT_TRUE(anchors_ai.at("view_rgba.png").depth.valid);
        EXPECT_NEAR(anchors_ai.at("view_rgba.png").depth.scale, 20.0f, 0.5f);

        // Two fresh cameras with different in-memory masks (both at revision=1) MUST yield distinct fingerprints!
        auto cam_m1 = make_cam(depth_path, {});
        auto cam_m2 = make_cam(depth_path, {});
        cam_m1->set_mask_tensor(Tensor::ones({height, width}, Device::CPU));
        cam_m2->set_mask_tensor(Tensor::zeros({height, width}, Device::CPU));
        const auto seed_fp = lfs::training::computeAnchorSeedFingerprint(means);
        const lfs::training::DepthAnchorMaskPolicy pol_ig{
            .mode = lfs::core::param::MaskMode::Ignore,
            .invert_masks = false,
            .mask_threshold = 0.5f};
        const auto fp_m1 = lfs::training::computeAnchorFingerprint(seed_fp, {cam_m1}, -1, 0, {}, true, pol_ig);
        const auto fp_m2 = lfs::training::computeAnchorFingerprint(seed_fp, {cam_m2}, -1, 0, {}, true, pol_ig);
        EXPECT_NE(fp_m1.hash, fp_m2.hash);

        // UInt8(1) (normalizes to 1/255) vs Float32(1.0) MUST NOT collide in the fingerprint!
        auto cam_u8 = make_cam(depth_path, {});
        cam_u8->set_mask_tensor(Tensor::full({height, width}, 1.0f, Device::CPU).to(DataType::UInt8));
        const auto fp_u8 = lfs::training::computeAnchorFingerprint(seed_fp, {cam_u8}, -1, 0, {}, true, pol_ig);
        EXPECT_NE(fp_m1.hash, fp_u8.hash);

        // 6) Same-size, same-mtime disk mask replacement MUST bypass shared CacheLoader and never return stale pixels.
        const auto write_uncompressed_bmp = [&](const std::filesystem::path& path, const bool keep_left) {
            const uint32_t row_bytes = static_cast<uint32_t>(width) * 3u;
            const uint32_t img_bytes = row_bytes * static_cast<uint32_t>(height);
            const uint32_t file_bytes = 54u + img_bytes;
            std::vector<uint8_t> bmp(file_bytes, 0u);
            bmp[0] = 'B';
            bmp[1] = 'M';
            std::memcpy(bmp.data() + 2, &file_bytes, 4);
            const uint32_t off = 54u, dib = 40u;
            const int32_t bw = width, bh = height;
            const uint16_t planes = 1u, bpp = 24u;
            std::memcpy(bmp.data() + 10, &off, 4);
            std::memcpy(bmp.data() + 14, &dib, 4);
            std::memcpy(bmp.data() + 18, &bw, 4);
            std::memcpy(bmp.data() + 22, &bh, 4);
            std::memcpy(bmp.data() + 26, &planes, 2);
            std::memcpy(bmp.data() + 28, &bpp, 2);
            std::memcpy(bmp.data() + 34, &img_bytes, 4);
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    const uint8_t v = ((x < width / 2) == keep_left) ? 255u : 0u;
                    const size_t idx = 54u + static_cast<size_t>(height - 1 - y) * row_bytes + static_cast<size_t>(x) * 3u;
                    bmp[idx] = bmp[idx + 1] = bmp[idx + 2] = v;
                }
            }
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            ASSERT_TRUE(out.good());
            out.write(reinterpret_cast<const char*>(bmp.data()), static_cast<std::streamsize>(bmp.size()));
            ASSERT_TRUE(out.good());
        };
        const auto swap_mask_path = directory / "swap_mask.bmp";
        write_uncompressed_bmp(swap_mask_path, /*keep_left=*/true);
        const auto orig_size = std::filesystem::file_size(swap_mask_path);
        const auto orig_mtime = std::filesystem::last_write_time(swap_mask_path);
        auto cam_swap = make_cam(depth_path, swap_mask_path);

        // Install the exact production CacheLoader-backed image loader callback so Camera::read_mask_prior
        // exercises the shared CPU cache and genuinely serves stale pixels on same-size/same-mtime overwrites.
        auto& cache_loader = lfs::io::CacheLoader::getInstance(true);
        cache_loader.reset_cache();
        cache_loader.update_cache_params(true, 1, /*min_free_gb=*/0.0f, /*min_free_ratio=*/0.0f,
                                         false, lfs::io::DEFAULT_PRINT_STATUS_FREQ);
        lfs::core::set_image_loader([](const lfs::core::ImageLoadParams& p) {
            return lfs::io::CacheLoader::getInstance().load_cached_image(
                p.path,
                {.resize_factor = p.resize_factor,
                 .max_width = p.max_width,
                 .cuda_stream = p.stream,
                 .output_uint8 = p.output_uint8,
                 .skip_blob_cache = p.skip_blob_cache,
                 .mask_grayscale = p.mask_grayscale});
        });
        // Warm the production CacheLoader via Camera::read_mask_prior on the left-half mask.
        auto warmed = cam_swap->read_mask_prior(1, 0, false, 0.5f, true, false, lfs::core::MaskSampling::Continuous);
        ASSERT_TRUE(warmed.is_valid());
        const auto fp_before = lfs::training::computeAnchorFingerprint(seed_fp, {cam_swap}, -1, 0, {}, true, pol_ig);
        const auto anc_before = lfs::training::computeRawDepthAnchors(means, {cam_swap}, -1, 0, {}, true, pol_ig);
        ASSERT_TRUE(anc_before.contains("view.png"));
        ASSERT_TRUE(anc_before.at("view.png").depth.valid);
        EXPECT_NEAR(anc_before.at("view.png").depth.scale, 10.0f, 0.25f);

        // Overwrite with right-half mask having the EXACT same byte size and mtime!
        write_uncompressed_bmp(swap_mask_path, /*keep_left=*/false);
        std::filesystem::last_write_time(swap_mask_path, orig_mtime);
        ASSERT_EQ(std::filesystem::file_size(swap_mask_path), orig_size);
        ASSERT_EQ(std::filesystem::last_write_time(swap_mask_path), orig_mtime);

        // Prove production Camera::read_mask_prior WOULD return stale cached left-half pixels even after
        // releasing camera cache, while both computeRawDepthAnchors and loadFreshCameraMaskForPrior (used by
        // Step-0 TSDF) bypass CacheLoader and observe the fresh right-half mask!
        cam_swap->release_cached_mask();
        auto stale_mask = cam_swap->read_mask_prior(1, 0, false, 0.5f, true, false, lfs::core::MaskSampling::Continuous)
                              .cpu()
                              .to(DataType::Float32)
                              .contiguous();
        ASSERT_TRUE(stale_mask.is_valid());
        EXPECT_GT(stale_mask.ptr<float>()[0], 0.5f) << "Expected production CacheLoader to hold stale left-half mask";

        const auto fp_after = lfs::training::computeAnchorFingerprint(seed_fp, {cam_swap}, -1, 0, {}, true, pol_ig);
        EXPECT_NE(fp_before.hash, fp_after.hash);
        const auto anc_after = lfs::training::computeRawDepthAnchors(means, {cam_swap}, -1, 0, {}, true, pol_ig);
        ASSERT_TRUE(anc_after.contains("view.png"));
        ASSERT_TRUE(anc_after.at("view.png").depth.valid);
        EXPECT_NEAR(anc_after.at("view.png").depth.scale, 20.0f, 0.5f)
            << "Depth anchor mask decode returned stale CacheLoader pixels after same-size/same-mtime overwrite!";

        auto fresh_tsdf_mask = lfs::training::loadFreshCameraMaskForPrior(
                                   *cam_swap, 1, 0, false, 0.5f, true, false,
                                   lfs::core::MaskSampling::Continuous, false)
                                   .cpu()
                                   .to(DataType::Float32)
                                   .contiguous();
        ASSERT_TRUE(fresh_tsdf_mask.is_valid());
        EXPECT_LT(fresh_tsdf_mask.ptr<float>()[0], 0.5f) << "TSDF fresh mask must see cleared left half";
        EXPECT_GT(fresh_tsdf_mask.ptr<float>()[width - 1], 0.5f) << "TSDF fresh mask must see active right half";
    }

    std::filesystem::remove_all(directory);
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
    // Seen from the origin, a primitive's position is its view direction.
    const auto camera = Tensor::eye(4, Device::CUDA);
    auto dirs = Tensor::full({n, 3}, 0.3f, Device::CUDA);
    auto v_colors = Tensor::full({n, 3}, 0.7f, Device::CUDA);
    for (uint32_t degree = 0; degree <= 3; ++degree) {
        auto expected = Tensor::zeros({n, 16, 3}, Device::CUDA);
        auto actual = Tensor::zeros_like(expected);
        auto without_values = Tensor::zeros_like(expected);
        auto expected_dirs = Tensor::zeros({n, 3}, Device::CUDA);
        auto actual_dirs = Tensor::zeros_like(expected_dirs);
        gsplat_lfs::launch_spherical_harmonics_swizzled_bwd_kernel(degree, 3, 3, dirs.ptr<float>(), camera.ptr<float>(), 1, n, reference.sh0().ptr<float>(), reference.shN().ptr<float>(), nullptr, v_colors.ptr<float>(), 16, true, expected.ptr<float>(), expected_dirs.ptr<float>());
        gsplat_lfs::launch_spherical_harmonics_swizzled_bwd_kernel(degree, 3, 3, dirs.ptr<float>(), camera.ptr<float>(), 1, n, model.sh0().ptr<float>(), reinterpret_cast<const float*>(model.shN().data_ptr()), nullptr, v_colors.ptr<float>(), 16, true, actual.ptr<float>(), actual_dirs.ptr<float>(), nullptr, model.shN_value_bounds().ptr<float>());
        gsplat_lfs::launch_spherical_harmonics_swizzled_bwd_kernel(degree, 3, 3, dirs.ptr<float>(), camera.ptr<float>(), 1, n, nullptr, nullptr, nullptr, v_colors.ptr<float>(), 16, false, without_values.ptr<float>(), nullptr);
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
    // Seen from the origin, a primitive's position is its view direction.
    const auto camera = Tensor::eye(4, Device::CUDA);
    auto dirs = Tensor::full({n, 3}, 0.3f, Device::CUDA);
    auto v_colors = Tensor::full({n, 3}, 0.7f, Device::CUDA);
    for (uint32_t degree = 0; degree <= 3; ++degree) {
        SCOPED_TRACE(degree);
        auto canonical = Tensor::zeros({n, 16, 3}, Device::CUDA);
        gsplat_lfs::launch_spherical_harmonics_swizzled_bwd_kernel(degree, 3, 3, dirs.ptr<float>(), camera.ptr<float>(), 1, n, reference.sh0().ptr<float>(), reference.shN().ptr<float>(), nullptr, v_colors.ptr<float>(), 16, false, canonical.ptr<float>(), nullptr);

        auto sh0_grad = Tensor::full({n, 1, 3}, kPrior, Device::CUDA);
        auto shN_grad = Tensor::full({sh_swizzled_float_count(n, kShMaxCoeffsRest)}, kPrior, Device::CUDA);
        const gsplat_lfs::ShGradientTarget target{
            .sh0 = sh0_grad.ptr<float>(),
            .shN = shN_grad.ptr<float>(),
            .shN_slots = sh_float4_slots_for_rest(kShMaxCoeffsRest),
        };
        gsplat_lfs::launch_spherical_harmonics_swizzled_bwd_kernel(degree, 3, 3, dirs.ptr<float>(), camera.ptr<float>(), 1, n, model.sh0().ptr<float>(), reinterpret_cast<const float*>(model.shN().data_ptr()), nullptr, v_colors.ptr<float>(), 16, false, nullptr, nullptr, nullptr, model.shN_value_bounds().ptr<float>(), target.sh0, target.shN, target.shN_slots);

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

        // Verify clamped t* mean gradient matches central finite differences on pixels strictly inside
        // the clamped region (well away from the clamp kink) and converges across step sizes.
        std::vector<float> clamp_w(w * h, 0.f);
        int clamped_px = 0;
        const float cs = std::cos(2.f * half_a), sn = std::sin(2.f * half_a);
        for (size_t y = 0; y < h; ++y) {
            for (size_t x = 0; x < w; ++x) {
                const size_t i = y * w + x;
                if (alpha_cpu[i] <= 0.15f)
                    continue;
                const float rx = (static_cast<float>(x) + 0.5f - w * 0.5f) / 48.f;
                const float ry = (static_cast<float>(y) + 0.5f - h * 0.5f) / 48.f;
                const float rd_norm = std::sqrt(rx * rx + ry * ry + 1.f);
                const float dx = rx / rd_norm, dy = ry / rd_norm, dz = 1.f / rd_norm;
                // Compute raw_t = -dot(grd, gro) / |grd|^2 directly to ensure a strict margin past the clamp kink.
                const float grd_x = (cs * dx - sn * dz) / 2.5f;
                const float grd_y = dy / 1.5f;
                const float grd_z = (sn * dx + cs * dz) / 0.01f;
                const float gro_x = (sn * 2.f) / 2.5f;
                const float gro_z = (-cs * 2.f) / 0.01f;
                const float raw_t = -(grd_x * gro_x + grd_z * gro_z) / (grd_x * grd_x + grd_y * grd_y + grd_z * grd_z);
                const float t_c = 2.0f * dz;
                if (raw_t < 0.62f * t_c || raw_t > 2.15f * t_c) {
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
        auto fd_mean = [&](size_t j, float eps) {
            const float orig = m_host[j];
            float v = orig + eps;
            EXPECT_EQ(cudaMemcpy(means.ptr<float>() + j, &v, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
            const double plus = obj_clamp();
            v = orig - eps;
            EXPECT_EQ(cudaMemcpy(means.ptr<float>() + j, &v, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
            const double minus = obj_clamp();
            EXPECT_EQ(cudaMemcpy(means.ptr<float>() + j, &orig, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
            return (plus - minus) / (2.0 * eps);
        };
        for (size_t j = 0; j < 3; ++j) {
            // Away from the clamp kink, central finite differences at 1e-3 and 1e-4 both match analytic tightly.
            const double num_coarse = fd_mean(j, 1e-3f);
            const double num_fine = fd_mean(j, 1e-4f);
            EXPECT_NEAR(gm_clamp[j], num_fine, 2e-3 + 0.015 * std::abs(num_fine)) << "clamped mean[" << j << "]";
            EXPECT_NEAR(num_fine, num_coarse, 5e-3 + 0.02 * std::abs(num_fine)) << "step consistency mean[" << j << "]";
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

TEST_F(GsplatRasterizerTest, GutExactFootprintMatchesBruteForceAcrossCameraModels) {
    constexpr uint32_t N = 1500;
    constexpr uint32_t W = 256;
    constexpr uint32_t H = 192;
    constexpr uint32_t tile_size = 16;
    constexpr uint32_t tw = (W + tile_size - 1) / tile_size;
    constexpr uint32_t th = (H + tile_size - 1) / tile_size;
    constexpr float near_plane = 0.01f;
    constexpr float far_plane = 10000.0f;

    std::mt19937 rng(20261120u);
    auto uf = [&](float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>(rng() & 0xffffffu) / 16777215.0f;
    };

    std::vector<float> means_h(N * 3), quats_h(N * 4), scales_h(N * 3), opac_h(N), colors_h(N * 3);
    for (uint32_t i = 0; i < N; ++i) {
        for (int k = 0; k < 3; ++k)
            means_h[3 * i + k] = uf(-5.f, 5.f);
        for (int k = 0; k < 4; ++k)
            quats_h[4 * i + k] = uf(-1.f, 1.f);
        const float size = (i % 10 == 0) ? uf(-0.5f, 1.2f) : uf(-5.f, -1.f);
        for (int k = 0; k < 3; ++k)
            scales_h[3 * i + k] = size + uf(-1.5f, 0.f);
        if (i % 5 == 1)
            scales_h[3 * i + (i % 3)] = size - uf(3.f, 8.f);
        opac_h[i] = uf(-4.f, 6.f);
        for (int k = 0; k < 3; ++k)
            colors_h[3 * i + k] = uf(0.05f, 0.95f);
    }
    for (uint32_t i = 0; i < N; ++i) {
        float n2 = 0.f;
        for (int k = 0; k < 4; ++k)
            n2 += quats_h[4 * i + k] * quats_h[4 * i + k];
        const float inv = n2 > 1e-6f ? 1.f / std::sqrt(n2) : 0.f;
        for (int k = 0; k < 4; ++k)
            quats_h[4 * i + k] = inv > 0.f ? quats_h[4 * i + k] * inv : (k == 0 ? 1.f : 0.f);
    }

    const float c20 = std::cos(0.2f), s20 = std::sin(0.2f);
    const std::vector<float> vm_h = {
        c20, 0.f, s20, 0.3f,
        0.f, 1.f, 0.f, -0.2f,
        -s20, 0.f, c20, 0.5f,
        0.f, 0.f, 0.f, 1.f};

    auto means = Tensor::from_vector(means_h, {N, 3}, Device::CUDA);
    auto quats = Tensor::from_vector(quats_h, {N, 4}, Device::CUDA);
    auto scales = Tensor::from_vector(scales_h, {N, 3}, Device::CUDA);
    auto opac = Tensor::from_vector(opac_h, {N}, Device::CUDA);
    auto colors = Tensor::from_vector(colors_h, {1, N, 3}, Device::CUDA);
    auto vm = Tensor::from_vector(vm_h, {1, 4, 4}, Device::CUDA);

    struct ViewCase {
        const char* name;
        ::CameraModelType model;
        float fx, fy, cx, cy;
        std::vector<float> radial;
        std::vector<float> tangential;
        std::vector<float> thin_prism;
    };

    const std::vector<ViewCase> cases = {
        {"PINHOLE_CLEAN", ::PINHOLE, 150.f, 152.f, W * 0.5f + 1.5f, H * 0.5f - 2.5f, {}, {}, {}},
        {"PINHOLE_OPENCV", ::PINHOLE, 150.f, 152.f, W * 0.5f + 1.5f, H * 0.5f - 2.5f, {-0.28f, 0.11f, -0.02f, 0.01f, 0.f, 0.f}, {0.002f, -0.001f}, {}},
        {"FISHEYE_230_CLEAN", ::FISHEYE, 75.f, 75.f, W * 0.5f + 1.5f, H * 0.5f - 2.5f, {}, {}, {}},
        {"FISHEYE_230_DIST", ::FISHEYE, 75.f, 75.f, W * 0.5f + 1.5f, H * 0.5f - 2.5f, {0.03556f, 0.00771f, 0.00067f, -0.00031f}, {}, {}},
        {"FISHEYE_STRONG_DIST", ::FISHEYE, 75.f, 75.f, W * 0.5f + 1.5f, H * 0.5f - 2.5f, {-0.05f, 0.01f, -0.002f, 0.0004f}, {}, {}},
        {"THIN_PRISM_FISHEYE", ::THIN_PRISM_FISHEYE, 75.f, 75.f, W * 0.5f + 1.5f, H * 0.5f - 2.5f, {-0.03f, 0.01f, -0.003f, 0.0005f}, {}, {0.001f, -0.001f, 0.002f, -0.002f}},
        {"EQUIRECTANGULAR", ::EQUIRECTANGULAR, static_cast<float>(W), static_cast<float>(H), 0.f, 0.f, {}, {}, {}},
    };

    auto compare = [&](const std::vector<float>& a_rgb, const std::vector<float>& a_alpha,
                       const std::vector<float>& b_rgb, const std::vector<float>& b_alpha) {
        float max_diff = 0.f;
        double mse = 0.0;
        size_t bad1 = 0, bad2 = 0, nonfinite = 0;
        const size_t npix = size_t(W) * H;
        for (size_t p = 0; p < npix; ++p) {
            if (!std::isfinite(a_alpha[p]) || !std::isfinite(b_alpha[p])) {
                ++nonfinite;
                continue;
            }
            float p_worst = std::fabs(a_alpha[p] - b_alpha[p]);
            for (int c = 0; c < 3; ++c) {
                const float av = a_rgb[c * npix + p];
                const float bv = b_rgb[c * npix + p];
                if (!std::isfinite(av) || !std::isfinite(bv)) {
                    ++nonfinite;
                    continue;
                }
                const float d = std::fabs(av - bv);
                p_worst = std::max(p_worst, d);
                mse += double(d) * double(d);
            }
            max_diff = std::max(max_diff, p_worst);
            if (p_worst > 1.f / 255.f)
                ++bad1;
            if (p_worst > 2.f / 255.f)
                ++bad2;
        }
        EXPECT_EQ(nonfinite, 0u);
        mse /= double(npix * 3);
        const double psnr = (nonfinite == 0 && mse == 0.0) ? 999.0 : -10.0 * std::log10(mse);
        return std::tuple{psnr, max_diff, 100.0 * double(bad1) / double(npix), 100.0 * double(bad2) / double(npix)};
    };

    auto radii = Tensor::empty({1, N, 2}, Device::CUDA, DataType::Int32);
    auto means2d = Tensor::empty({1, N, 2}, Device::CUDA, DataType::Float32);
    auto depths = Tensor::empty({1, N}, Device::CUDA, DataType::Float32);
    auto conics = Tensor::empty({1, N, 3}, Device::CUDA, DataType::Float32);
    auto compensations = Tensor::empty({1, N}, Device::CUDA, DataType::Float32);
    auto dilations = Tensor::empty({1, N}, Device::CUDA, DataType::Float32);
    auto tiles_per_gauss = Tensor::empty({1, N}, Device::CUDA, DataType::Int32);
    auto tile_offsets = Tensor::empty({tw * th + 1}, Device::CUDA, DataType::Int32);
    auto renders = Tensor::empty({1, 3, H, W}, Device::CUDA, DataType::Float32);
    auto alphas = Tensor::empty({1, H, W, 1}, Device::CUDA, DataType::Float32);
    auto last_ids = Tensor::empty({1, H, W}, Device::CUDA, DataType::Int32);

    const UnscentedTransformParameters ut_params{};
    for (const bool mip : {false, true}) {
        std::cout << "\n=== 3DGUT Footprint Exact Coverage Audit (N=" << N << ", " << W << "x" << H
                  << ", mip=" << (mip ? "on" : "off") << ") ===\n";
        for (const auto& vc : cases) {
            const std::vector<float> K_h = {vc.fx, 0.f, vc.cx, 0.f, vc.fy, vc.cy, 0.f, 0.f, 1.f};
            auto K = Tensor::from_vector(K_h, {1, 3, 3}, Device::CUDA);
            Tensor rad_t, tan_t, tp_t;
            const float* rad_p = nullptr;
            const float* tan_p = nullptr;
            const float* tp_p = nullptr;
            if (!vc.radial.empty()) {
                rad_t = Tensor::from_vector(vc.radial, {1, vc.radial.size()}, Device::CUDA);
                rad_p = rad_t.ptr<float>();
            }
            if (!vc.tangential.empty()) {
                tan_t = Tensor::from_vector(vc.tangential, {1, vc.tangential.size()}, Device::CUDA);
                tan_p = tan_t.ptr<float>();
            }
            if (!vc.thin_prism.empty()) {
                tp_t = Tensor::from_vector(vc.thin_prism, {1, vc.thin_prism.size()}, Device::CUDA);
                tp_p = tp_t.ptr<float>();
            }

            float* comp_p = mip ? compensations.ptr<float>() : nullptr;
            float* dil_p = mip ? dilations.ptr<float>() : nullptr;
            if (mip) {
                compensations.fill_(1.0f);
                dilations.fill_(0.0f);
            }

            gsplat_lfs::projection_ut_3dgs_fused(
                means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(), opac.ptr<float>(),
                vm.ptr<float>(), nullptr, K.ptr<float>(), N, 1, W, H,
                mip ? 0.1f : 0.3f, near_plane, far_plane, 0.0f, mip, vc.model, ut_params, ::ShutterType::GLOBAL,
                rad_p, tan_p, tp_p,
                radii.ptr<int32_t>(), means2d.ptr<float>(), depths.ptr<float>(), conics.ptr<float>(),
                comp_p, dil_p, nullptr);
            const auto isect_box = gsplat_lfs::intersect_tile(means2d.ptr<float>(), radii.ptr<int32_t>(), depths.ptr<float>(), N, tile_size, tw, th, tiles_per_gauss.ptr<int32_t>(), tile_offsets.ptr<int32_t>());
            const auto isect = gsplat_lfs::intersect_tile(means2d.ptr<float>(), radii.ptr<int32_t>(), depths.ptr<float>(), N, tile_size, tw, th, tiles_per_gauss.ptr<int32_t>(), tile_offsets.ptr<int32_t>(), nullptr, {}, conics.ptr<float>());
            gsplat_lfs::launch_rasterize_fwd({.means = means.ptr<float>(), .quats = quats.ptr<float>(), .scales = scales.ptr<float>(), .colors = colors.ptr<float>(), .opacities = opac.ptr<float>(), .compensations = comp_p, .dilations = dil_p, .N = N, .n_isects = static_cast<uint32_t>(isect.n_isects), .image_width = W, .image_height = H, .tile_size = tile_size, .viewmats0 = vm.ptr<float>(), .Ks = K.ptr<float>(), .camera_model = vc.model, .radial_coeffs = rad_p, .tangential_coeffs = tan_p, .thin_prism_coeffs = tp_p, .tile_offsets = tile_offsets.ptr<int32_t>(), .flatten_ids = isect.flatten_ids}, 3, {renders.ptr<float>(), alphas.ptr<float>(), last_ids.ptr<int32_t>()});
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto binned_rgb = renders.cpu().to_vector();
            const auto binned_alpha = alphas.cpu().to_vector();

            std::vector<int32_t> radii_h(N * 2);
            ASSERT_EQ(cudaMemcpy(radii_h.data(), radii.ptr<int32_t>(), radii_h.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
            std::vector<float> comp_h(N, 1.0f);
            if (mip) {
                ASSERT_EQ(cudaMemcpy(comp_h.data(), compensations.ptr<float>(), comp_h.size() * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
            }

            const bool is_pinhole = (vc.model == ::PINHOLE);
            std::vector<std::pair<float, int32_t>> all_surviving, proj_surviving;
            for (uint32_t i = 0; i < N; ++i) {
                const float* m = &means_h[3 * i];
                const float cx_ = vm_h[0] * m[0] + vm_h[1] * m[1] + vm_h[2] * m[2] + vm_h[3];
                const float cy_ = vm_h[4] * m[0] + vm_h[5] * m[1] + vm_h[6] * m[2] + vm_h[7];
                const float cz_ = vm_h[8] * m[0] + vm_h[9] * m[1] + vm_h[10] * m[2] + vm_h[11];
                const float depth = is_pinhole ? cz_ : std::sqrt(cx_ * cx_ + cy_ * cy_ + cz_ * cz_);
                const float op = (1.f / (1.f + std::exp(-opac_h[i]))) * comp_h[i];
                if (depth < near_plane || depth > far_plane || op < 1.f / 255.f)
                    continue;
                all_surviving.emplace_back(depth, static_cast<int32_t>(i));
                if (radii_h[2 * i] > 0 && radii_h[2 * i + 1] > 0)
                    proj_surviving.emplace_back(depth, static_cast<int32_t>(i));
            }
            auto cmp = [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
            };
            std::stable_sort(all_surviving.begin(), all_surviving.end(), cmp);
            std::stable_sort(proj_surviving.begin(), proj_surviving.end(), cmp);

            auto run_brute = [&](const std::vector<std::pair<float, int32_t>>& list) {
                const uint32_t n_tiles = tw * th;
                const uint32_t M = static_cast<uint32_t>(list.size());
                std::vector<int32_t> offs(n_tiles + 1);
                std::vector<int32_t> fids(size_t(n_tiles) * M);
                for (uint32_t t = 0; t < n_tiles; ++t) {
                    offs[t] = static_cast<int32_t>(t * M);
                    for (uint32_t k = 0; k < M; ++k)
                        fids[size_t(t) * M + k] = list[k].second;
                }
                offs[n_tiles] = static_cast<int32_t>(n_tiles * M);
                auto offs_d = Tensor::from_vector(offs, {n_tiles + 1}, Device::CUDA);
                auto fids_d = Tensor::from_vector(fids, {fids.size()}, Device::CUDA);
                gsplat_lfs::launch_rasterize_fwd({.means = means.ptr<float>(), .quats = quats.ptr<float>(), .scales = scales.ptr<float>(), .colors = colors.ptr<float>(), .opacities = opac.ptr<float>(), .compensations = comp_p, .dilations = dil_p, .N = N, .n_isects = static_cast<uint32_t>(fids.size()), .image_width = W, .image_height = H, .tile_size = tile_size, .viewmats0 = vm.ptr<float>(), .Ks = K.ptr<float>(), .camera_model = vc.model, .radial_coeffs = rad_p, .tangential_coeffs = tan_p, .thin_prism_coeffs = tp_p, .tile_offsets = offs_d.ptr<int32_t>(), .flatten_ids = fids_d.ptr<int32_t>()}, 3, {renders.ptr<float>(), alphas.ptr<float>(), last_ids.ptr<int32_t>()});
                EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                return std::pair{renders.cpu().to_vector(), alphas.cpu().to_vector()};
            };

            const auto [full_rgb, full_alpha] = run_brute(all_surviving);
            const auto [proj_rgb, proj_alpha] = run_brute(proj_surviving);

            const auto [psnr_all, max_all, bad1_all, bad2_all] = compare(binned_rgb, binned_alpha, full_rgb, full_alpha);
            const auto [psnr_box, max_box, bad1_box, bad2_box] = compare(binned_rgb, binned_alpha, proj_rgb, proj_alpha);

            std::cout << std::left << std::setw(21) << vc.name
                      << " | pairs=" << std::setw(5) << isect.n_isects << " (box=" << std::setw(5) << isect_box.n_isects << ")"
                      << " | keep=" << std::setw(4) << proj_surviving.size() << "/" << std::setw(4) << all_surviving.size()
                      << " | TOTAL: PSNR=" << std::fixed << std::setprecision(2) << std::setw(6) << psnr_all
                      << " max=" << std::setprecision(4) << max_all
                      << " >1/255=" << std::setprecision(1) << std::setw(4) << bad1_all << "%"
                      << " | SLAB_BOX: PSNR=" << std::setprecision(2) << std::setw(6) << psnr_box
                      << " max=" << std::setprecision(4) << max_box << "\n";
            EXPECT_EQ(max_all, 0.0f) << vc.name << " mip=" << mip;
        }
    }

    // Unoccluded low-opacity audit on a second random seed (opacity ~ 0.04 so foreground splats never saturate T
    // and cannot conceal missing background candidates).
    {
        std::mt19937 rng2(20261222u);
        auto uf2 = [&](float lo, float hi) {
            return lo + (hi - lo) * static_cast<float>(rng2() & 0xffffffu) / 16777215.0f;
        };
        std::vector<float> m2(N * 3), q2(N * 4), s2(N * 3), o2(N, -3.2f), c2(N * 3);
        for (uint32_t i = 0; i < N; ++i) {
            for (int k = 0; k < 3; ++k)
                m2[3 * i + k] = uf2(-4.f, 4.f);
            float n2 = 0.f;
            for (int k = 0; k < 4; ++k) {
                q2[4 * i + k] = uf2(-1.f, 1.f);
                n2 += q2[4 * i + k] * q2[4 * i + k];
            }
            const float inv = 1.f / std::sqrt(std::max(n2, 1e-6f));
            for (int k = 0; k < 4; ++k)
                q2[4 * i + k] *= inv;
            const float sz = (i % 8 == 0) ? uf2(-0.8f, 0.8f) : uf2(-4.5f, -1.2f);
            for (int k = 0; k < 3; ++k)
                s2[3 * i + k] = sz + uf2(-1.5f, 0.f);
            for (int k = 0; k < 3; ++k)
                c2[3 * i + k] = uf2(0.1f, 0.9f);
        }
        auto m2_d = Tensor::from_vector(m2, {N, 3}, Device::CUDA);
        auto q2_d = Tensor::from_vector(q2, {N, 4}, Device::CUDA);
        auto s2_d = Tensor::from_vector(s2, {N, 3}, Device::CUDA);
        auto o2_d = Tensor::from_vector(o2, {N}, Device::CUDA);
        auto c2_d = Tensor::from_vector(c2, {1, N, 3}, Device::CUDA);
        for (const auto& vc : cases) {
            const std::vector<float> K_h = {vc.fx, 0.f, vc.cx, 0.f, vc.fy, vc.cy, 0.f, 0.f, 1.f};
            auto K = Tensor::from_vector(K_h, {1, 3, 3}, Device::CUDA);
            Tensor rad_t, tan_t, tp_t;
            const float* rad_p = nullptr;
            const float* tan_p = nullptr;
            const float* tp_p = nullptr;
            if (!vc.radial.empty()) {
                rad_t = Tensor::from_vector(vc.radial, {1, vc.radial.size()}, Device::CUDA);
                rad_p = rad_t.ptr<float>();
            }
            if (!vc.tangential.empty()) {
                tan_t = Tensor::from_vector(vc.tangential, {1, vc.tangential.size()}, Device::CUDA);
                tan_p = tan_t.ptr<float>();
            }
            if (!vc.thin_prism.empty()) {
                tp_t = Tensor::from_vector(vc.thin_prism, {1, vc.thin_prism.size()}, Device::CUDA);
                tp_p = tp_t.ptr<float>();
            }
            gsplat_lfs::projection_ut_3dgs_fused(
                m2_d.ptr<float>(), q2_d.ptr<float>(), s2_d.ptr<float>(), o2_d.ptr<float>(),
                vm.ptr<float>(), nullptr, K.ptr<float>(), N, 1, W, H,
                0.3f, near_plane, far_plane, 0.0f, false, vc.model, ut_params, ::ShutterType::GLOBAL,
                rad_p, tan_p, tp_p,
                radii.ptr<int32_t>(), means2d.ptr<float>(), depths.ptr<float>(), conics.ptr<float>(),
                nullptr, nullptr, nullptr);
            const auto isect = gsplat_lfs::intersect_tile(means2d.ptr<float>(), radii.ptr<int32_t>(), depths.ptr<float>(), N, tile_size, tw, th, tiles_per_gauss.ptr<int32_t>(), tile_offsets.ptr<int32_t>(), nullptr, {}, conics.ptr<float>());
            gsplat_lfs::launch_rasterize_fwd({.means = m2_d.ptr<float>(), .quats = q2_d.ptr<float>(), .scales = s2_d.ptr<float>(), .colors = c2_d.ptr<float>(), .opacities = o2_d.ptr<float>(), .N = N, .n_isects = static_cast<uint32_t>(isect.n_isects), .image_width = W, .image_height = H, .tile_size = tile_size, .viewmats0 = vm.ptr<float>(), .Ks = K.ptr<float>(), .camera_model = vc.model, .radial_coeffs = rad_p, .tangential_coeffs = tan_p, .thin_prism_coeffs = tp_p, .tile_offsets = tile_offsets.ptr<int32_t>(), .flatten_ids = isect.flatten_ids}, 3, {renders.ptr<float>(), alphas.ptr<float>(), last_ids.ptr<int32_t>()});
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto b_rgb = renders.cpu().to_vector();
            const auto b_a = alphas.cpu().to_vector();

            const bool is_pinhole = (vc.model == ::PINHOLE);
            std::vector<std::pair<float, int32_t>> surv;
            for (uint32_t i = 0; i < N; ++i) {
                const float* m = &m2[3 * i];
                const float cx_ = vm_h[0] * m[0] + vm_h[1] * m[1] + vm_h[2] * m[2] + vm_h[3];
                const float cy_ = vm_h[4] * m[0] + vm_h[5] * m[1] + vm_h[6] * m[2] + vm_h[7];
                const float cz_ = vm_h[8] * m[0] + vm_h[9] * m[1] + vm_h[10] * m[2] + vm_h[11];
                const float depth = is_pinhole ? cz_ : std::sqrt(cx_ * cx_ + cy_ * cy_ + cz_ * cz_);
                if (depth >= near_plane && depth <= far_plane)
                    surv.emplace_back(depth, static_cast<int32_t>(i));
            }
            std::stable_sort(surv.begin(), surv.end(), [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
            });
            const uint32_t n_tiles = tw * th;
            const uint32_t M = static_cast<uint32_t>(surv.size());
            std::vector<int32_t> offs(n_tiles + 1), fids(size_t(n_tiles) * M);
            for (uint32_t t = 0; t < n_tiles; ++t) {
                offs[t] = static_cast<int32_t>(t * M);
                for (uint32_t k = 0; k < M; ++k)
                    fids[size_t(t) * M + k] = surv[k].second;
            }
            offs[n_tiles] = static_cast<int32_t>(n_tiles * M);
            auto offs_d = Tensor::from_vector(offs, {n_tiles + 1}, Device::CUDA);
            auto fids_d = Tensor::from_vector(fids, {fids.size()}, Device::CUDA);
            gsplat_lfs::launch_rasterize_fwd({.means = m2_d.ptr<float>(), .quats = q2_d.ptr<float>(), .scales = s2_d.ptr<float>(), .colors = c2_d.ptr<float>(), .opacities = o2_d.ptr<float>(), .N = N, .n_isects = static_cast<uint32_t>(fids.size()), .image_width = W, .image_height = H, .tile_size = tile_size, .viewmats0 = vm.ptr<float>(), .Ks = K.ptr<float>(), .camera_model = vc.model, .radial_coeffs = rad_p, .tangential_coeffs = tan_p, .thin_prism_coeffs = tp_p, .tile_offsets = offs_d.ptr<int32_t>(), .flatten_ids = fids_d.ptr<int32_t>()}, 3, {renders.ptr<float>(), alphas.ptr<float>(), last_ids.ptr<int32_t>()});
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto [psnr_u, max_u, bad1_u, bad2_u] = compare(b_rgb, b_a, renders.cpu().to_vector(), alphas.cpu().to_vector());
            EXPECT_EQ(max_u, 0.0f) << "unoccluded " << vc.name << " psnr=" << psnr_u;
        }
    }

    // Forward-ray sign contract: a splat straight ahead (0, 0, +2) must not cast an antipodal
    // ghost at the rear azimuth (0, 0, -2) in equirectangular even if placed in every tile.
    {
        auto m1 = Tensor::from_vector({0.0f, 0.0f, 2.0f}, {1, 3}, Device::CUDA);
        auto q1 = Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA);
        auto s1 = Tensor::from_vector({std::log(0.4f), std::log(0.4f), std::log(0.4f)}, {1, 3}, Device::CUDA);
        auto o1 = Tensor::from_vector({4.0f}, {1}, Device::CUDA);
        auto c1 = Tensor::from_vector({1.0f, 0.5f, 0.25f}, {1, 1, 3}, Device::CUDA);
        auto vm_id = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f,
                                          0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f},
                                         {1, 4, 4}, Device::CUDA);
        auto K_eq = Tensor::from_vector({static_cast<float>(W), 0.f, 0.f, 0.f, static_cast<float>(H), 0.f, 0.f, 0.f, 1.f},
                                        {1, 3, 3}, Device::CUDA);
        const uint32_t n_tiles = tw * th;
        std::vector<int32_t> offs(n_tiles + 1), fids(n_tiles, 0);
        for (uint32_t t = 0; t <= n_tiles; ++t)
            offs[t] = static_cast<int32_t>(t);
        auto offs_d = Tensor::from_vector(offs, {n_tiles + 1}, Device::CUDA);
        auto fids_d = Tensor::from_vector(fids, {n_tiles}, Device::CUDA);
        gsplat_lfs::launch_rasterize_fwd({.means = m1.ptr<float>(), .quats = q1.ptr<float>(), .scales = s1.ptr<float>(), .colors = c1.ptr<float>(), .opacities = o1.ptr<float>(), .N = 1, .n_isects = n_tiles, .image_width = W, .image_height = H, .tile_size = tile_size, .viewmats0 = vm_id.ptr<float>(), .Ks = K_eq.ptr<float>(), .camera_model = ::EQUIRECTANGULAR, .tile_offsets = offs_d.ptr<int32_t>(), .flatten_ids = fids_d.ptr<int32_t>()}, 3, {renders.ptr<float>(), alphas.ptr<float>(), last_ids.ptr<int32_t>()});
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto eq_alpha = alphas.cpu().to_vector();
        // Front center (W/2, H/2) sees the splat; antipodal seam (0, H/2) sees zero.
        EXPECT_GT(eq_alpha[(H / 2) * W + (W / 2)], 0.9f);
        EXPECT_FLOAT_EQ(eq_alpha[(H / 2) * W + 0], 0.0f);
        EXPECT_FLOAT_EQ(eq_alpha[(H / 2) * W + (W - 1)], 0.0f);
    }
}

TEST_F(GsplatRasterizerTest, GutExactFootprintEdgeCasesAndRegressions) {
    constexpr uint32_t tile_size = 16;
    const UnscentedTransformParameters ut_params{};
    const std::vector<float> id_vm_h = {1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f,
                                        0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f};
    auto id_vm = Tensor::from_vector(id_vm_h, {1, 4, 4}, Device::CUDA);

    auto run_single_splat_vs_brute = [&](const char* label,
                                         ::CameraModelType model,
                                         uint32_t W, uint32_t H,
                                         const std::vector<float>& K_h,
                                         const std::vector<float>& rad_h,
                                         const std::vector<float>& tp_h,
                                         const std::vector<float>& mean_h,
                                         const std::vector<float>& quat_h,
                                         const std::vector<float>& scale_act_h,
                                         float opac_act,
                                         uint32_t probe_x, uint32_t probe_y,
                                         float expected_alpha_lo,
                                         bool check_full_image = true) {
        SCOPED_TRACE(label);
        const uint32_t tw = (W + tile_size - 1) / tile_size;
        const uint32_t th = (H + tile_size - 1) / tile_size;
        const std::vector<float> scale_log_h = {
            std::log(scale_act_h[0]), std::log(scale_act_h[1]), std::log(scale_act_h[2])};
        const float opac_logit = std::log(opac_act / (1.0f - opac_act));

        auto m = Tensor::from_vector(mean_h, {1, 3}, Device::CUDA);
        auto q = Tensor::from_vector(quat_h, {1, 4}, Device::CUDA);
        auto s = Tensor::from_vector(scale_log_h, {1, 3}, Device::CUDA);
        auto o = Tensor::from_vector({opac_logit}, {1}, Device::CUDA);
        auto c = Tensor::from_vector({0.8f, 0.4f, 0.2f}, {1, 1, 3}, Device::CUDA);
        auto K = Tensor::from_vector(K_h, {1, 3, 3}, Device::CUDA);
        Tensor rad_t, tp_t;
        const float* rad_p = nullptr;
        const float* tp_p = nullptr;
        if (!rad_h.empty()) {
            rad_t = Tensor::from_vector(rad_h, {1, rad_h.size()}, Device::CUDA);
            rad_p = rad_t.ptr<float>();
        }
        if (!tp_h.empty()) {
            tp_t = Tensor::from_vector(tp_h, {1, tp_h.size()}, Device::CUDA);
            tp_p = tp_t.ptr<float>();
        }

        auto radii = Tensor::empty({1, 1, 2}, Device::CUDA, DataType::Int32);
        auto means2d = Tensor::empty({1, 1, 2}, Device::CUDA, DataType::Float32);
        auto depths = Tensor::empty({1, 1}, Device::CUDA, DataType::Float32);
        auto conics = Tensor::empty({1, 1, 3}, Device::CUDA, DataType::Float32);
        auto tiles_per_gauss = Tensor::empty({1, 1}, Device::CUDA, DataType::Int32);
        auto tile_offsets = Tensor::empty({tw * th + 1}, Device::CUDA, DataType::Int32);

        gsplat_lfs::projection_ut_3dgs_fused(
            m.ptr<float>(), q.ptr<float>(), s.ptr<float>(), o.ptr<float>(),
            id_vm.ptr<float>(), nullptr, K.ptr<float>(), 1, 1, W, H,
            0.3f, 0.01f, 10000.0f, 0.0f, false, model, ut_params, ::ShutterType::GLOBAL,
            rad_p, nullptr, tp_p,
            radii.ptr<int32_t>(), means2d.ptr<float>(), depths.ptr<float>(), conics.ptr<float>(),
            nullptr, nullptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto radii_h = radii.cpu().to_vector();
        ASSERT_GT(radii_h[0], 0) << label;
        ASSERT_GT(radii_h[1], 0) << label;

        const uint32_t probe_tile = (probe_y / tile_size) * tw + (probe_x / tile_size);
        const gsplat_lfs::TileRange range = check_full_image
                                                ? gsplat_lfs::TileRange{}
                                                : gsplat_lfs::TileRange{probe_tile, probe_tile + 1};

        const auto isect = gsplat_lfs::intersect_tile(means2d.ptr<float>(), radii.ptr<int32_t>(), depths.ptr<float>(), 1, tile_size, tw, th, tiles_per_gauss.ptr<int32_t>(), tile_offsets.ptr<int32_t>(), nullptr, range, conics.ptr<float>());
        ASSERT_GT(isect.n_isects, 0) << label << " missed target tile";

        auto renders = Tensor::zeros({1, 3, H, W}, Device::CUDA, DataType::Float32);
        auto alphas = Tensor::zeros({1, H, W, 1}, Device::CUDA, DataType::Float32);
        auto last_ids = Tensor::zeros({1, H, W}, Device::CUDA, DataType::Int32);
        gsplat_lfs::launch_rasterize_fwd({.means = m.ptr<float>(), .quats = q.ptr<float>(), .scales = s.ptr<float>(), .colors = c.ptr<float>(), .opacities = o.ptr<float>(), .N = 1, .n_isects = static_cast<uint32_t>(isect.n_isects), .image_width = W, .image_height = H, .tile_size = tile_size, .viewmats0 = id_vm.ptr<float>(), .Ks = K.ptr<float>(), .camera_model = model, .radial_coeffs = rad_p, .thin_prism_coeffs = tp_p, .tile_offsets = tile_offsets.ptr<int32_t>(), .flatten_ids = isect.flatten_ids, .tiles = range}, 3, {renders.ptr<float>(), alphas.ptr<float>(), last_ids.ptr<int32_t>()});
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const size_t pix = static_cast<size_t>(probe_y) * W + probe_x;
        float exact_alpha = 0.0f;
        ASSERT_EQ(cudaMemcpy(&exact_alpha, alphas.ptr<float>() + pix, sizeof(float), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_TRUE(std::isfinite(exact_alpha));
        EXPECT_GT(exact_alpha, expected_alpha_lo) << label;

        std::vector<int32_t> brute_offs(tw * th + 1, 0);
        std::vector<int32_t> brute_fids;
        if (check_full_image) {
            brute_fids.assign(tw * th, 0);
            for (uint32_t t = 0; t <= tw * th; ++t)
                brute_offs[t] = static_cast<int32_t>(t);
        } else {
            brute_fids.assign(1, 0);
            for (uint32_t t = probe_tile + 1; t <= tw * th; ++t)
                brute_offs[t] = 1;
        }
        auto boffs_d = Tensor::from_vector(brute_offs, {tw * th + 1}, Device::CUDA);
        auto bfids_d = Tensor::from_vector(brute_fids, {brute_fids.size()}, Device::CUDA);
        auto renders_b = Tensor::zeros({1, 3, H, W}, Device::CUDA, DataType::Float32);
        auto alphas_b = Tensor::zeros({1, H, W, 1}, Device::CUDA, DataType::Float32);
        gsplat_lfs::launch_rasterize_fwd({.means = m.ptr<float>(), .quats = q.ptr<float>(), .scales = s.ptr<float>(), .colors = c.ptr<float>(), .opacities = o.ptr<float>(), .N = 1, .n_isects = static_cast<uint32_t>(brute_fids.size()), .image_width = W, .image_height = H, .tile_size = tile_size, .viewmats0 = id_vm.ptr<float>(), .Ks = K.ptr<float>(), .camera_model = model, .radial_coeffs = rad_p, .thin_prism_coeffs = tp_p, .tile_offsets = boffs_d.ptr<int32_t>(), .flatten_ids = bfids_d.ptr<int32_t>(), .tiles = range}, 3, {renders_b.ptr<float>(), alphas_b.ptr<float>(), last_ids.ptr<int32_t>()});
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        float brute_alpha = 0.0f;
        ASSERT_EQ(cudaMemcpy(&brute_alpha, alphas_b.ptr<float>() + pix, sizeof(float), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_NEAR(exact_alpha, brute_alpha, 1e-6f) << label;
        if (check_full_image) {
            const auto a1 = alphas.cpu().to_vector();
            const auto a2 = alphas_b.cpu().to_vector();
            float worst = 0.f;
            for (size_t i = 0; i < a1.size(); ++i) {
                ASSERT_TRUE(std::isfinite(a1[i]) && std::isfinite(a2[i]));
                worst = std::max(worst, std::fabs(a1[i] - a2[i]));
            }
            EXPECT_EQ(worst, 0.0f) << label;
        }
    };

    // 1a. PerfectPinhole camera-plane crossing counterexample (max_z < old artificial zn).
    run_single_splat_vs_brute(
        "PerfectPinholeNearPlaneCrossing", ::PINHOLE, 64, 64,
        {64.f, 0.f, 32.f, 0.f, 64.f, 32.f, 0.f, 0.f, 1.f}, {}, {},
        {20.f, 0.f, 1.f}, {1.f, 0.f, 0.f, 0.f}, {50.f, 50.f, 0.304f}, 0.9f,
        32, 32, 0.80f, true);

    // 1b. OpenCVFisheye near-max_angle rim counterexample.
    run_single_splat_vs_brute(
        "OpenCVFisheyeNearRim", ::FISHEYE, 2048, 2048,
        {724.f, 0.f, 1024.f, 0.f, 724.f, 1024.f, 0.f, 0.f, 1.f}, {-0.03f, 0.f, 0.f, 0.f}, {},
        {0.59485416f, 0.59485416f, -0.54064503f}, {0.98078528f, 0.f, 0.f, 0.19509032f},
        {0.045276696f, 0.045276696f, 0.045276696f}, 0.9f,
        1924, 1924, 0.005f, false);

    // 1c. OpenCVPinhole strong negative k3 fold-boundary counterexample.
    run_single_splat_vs_brute(
        "OpenCVPinholeNegativeK3", ::PINHOLE, 4096, 4096,
        {1400.f, 0.f, 2048.5f, 0.f, 1400.f, 2048.5f, 0.f, 0.f, 1.f}, {0.f, 0.f, -0.0085f, 0.f, 0.f, 0.f}, {},
        {0.92424357f, 0.f, 0.38180337f}, {1.f, 0.f, 0.f, 0.f},
        {0.05908055f, 0.05908055f, 0.05908055f}, 0.9f,
        3952, 2048, 0.0045f, false);

    // 1d. High-res Equirectangular north pole with nonzero tile offset (16384x8192, tile offset 8064, 0).
    run_single_splat_vs_brute(
        "EquirectPoleHighResOffset", ::EQUIRECTANGULAR, 256, 256,
        {16384.f, 0.f, 8064.f, 0.f, 8192.f, 0.f, 0.f, 0.f, 1.f}, {}, {},
        {0.f, -1.f, 0.0001917476f}, {1.f, 0.f, 0.f, 0.f},
        {1e-5f, 1e-5f, 1e-5f}, 0.9f,
        128, 0, 0.85f, true);

    // 1f. OpenCVPinhole mild monotonic distortion with steep grazing anisotropic splat (all 8 samples visible).
    run_single_splat_vs_brute(
        "OpenCVPinholeGrazingAnisotropic", ::PINHOLE, 2048, 2048,
        {1024.f, 0.f, 1024.f, 0.f, 1024.f, 1024.f, 0.f, 0.f, 1.f}, {0.001f, 0.f, 0.f, 0.f, 0.f, 0.f}, {},
        {-0.49940971f, -0.16158544f, 1.f}, {0.30972092f, -0.42079634f, -0.42982796f, -0.73637715f},
        {0.32124932f, 0.00283015f, 0.01726386f}, 0.9f,
        705, 330, 0.004f, false);

    // 1g. OpenCVPinhole non-monotonic multi-branch polynomial where f(2) = 2 is valid in inverse Newton.
    run_single_splat_vs_brute(
        "OpenCVPinholeOuterValidBranch", ::PINHOLE, 2200, 256,
        {512.f, 0.f, 1100.5f, 0.f, 512.f, 128.5f, 0.f, 0.f, 1.f}, {-0.75f, 0.1875f, 0.f, 0.f, 0.f, 0.f}, {},
        {2.f, 0.f, 1.f}, {1.f, 0.f, 0.f, 0.f},
        {0.001f, 0.001f, 0.001f}, 0.9f,
        2124, 128, 0.85f, true);

    // 1h. ThinPrismFisheye strong thin-prism coefficient: converged inverse must match forward projection & tiles.
    {
        const float th_star = (-1.0f + std::sqrt(1.9f)) / 0.3f;
        run_single_splat_vs_brute(
            "ThinPrismFisheyeConvergedInverse", ::THIN_PRISM_FISHEYE, 3072, 1024,
            {800.f, 0.f, 1536.5f, 0.f, 800.f, 512.5f, 0.f, 0.f, 1.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.05f, 0.f, 0.f},
            {std::sin(th_star), 0.f, std::cos(th_star)}, {1.f, 0.f, 0.f, 0.f},
            {0.0001f, 0.0001f, 0.0001f}, 0.9f,
            2736, 512, 0.85f, false);
    }

    // 1i. PerfectPinhole centered subpixel Gaussian with radius_clip == 0 (raw half-extent rounds to 0 in fp32).
    run_single_splat_vs_brute(
        "PerfectPinholeCenteredSubpixel", ::PINHOLE, 64, 64,
        {64.f, 0.f, 32.5f, 0.f, 64.f, 32.5f, 0.f, 0.f, 1.f}, {}, {},
        {0.f, 0.f, 2.f}, {1.f, 0.f, 0.f, 0.f},
        {1e-9f, 1e-9f, 1e-9f}, 0.9f,
        32, 32, 0.85f, true);

    // 1j. OpenCVPinhole disc crossing camera plane z = 0 with mild distortion (must fail open, no missed tiles).
    run_single_splat_vs_brute(
        "OpenCVPinholeCrossesCameraPlane", ::PINHOLE, 2048, 2048,
        {1024.f, 0.f, 1024.f, 0.f, 1024.f, 1024.f, 0.f, 0.f, 1.f}, {0.001f, 0.f, 0.f, 0.f, 0.f, 0.f}, {},
        {-0.98485536f, 0.66858466f, 1.f}, {-0.35408288f, -0.22494091f, 0.24853428f, 0.87307366f},
        {0.04939185f, 0.10441737f, 2.31985444f}, 0.9f,
        1200, 2000, 0.0045f, false);

    // 1k. OpenCVPinhole interior distortion fold (k1 = -0.3, fold crest strictly inside rotated ellipse).
    run_single_splat_vs_brute(
        "OpenCVPinholeInteriorFold", ::PINHOLE, 2048, 2048,
        {1024.f, 0.f, 1024.5f, 0.f, 1024.f, 1024.5f, 0.f, 0.f, 1.f}, {-0.3f, 0.f, 0.f, 0.f, 0.f, 0.f}, {},
        {0.f, 0.f, 1.f}, {0.92387953f, 0.f, 0.f, 0.38268343f},
        {0.52f, 0.51f, 0.01f}, 0.9f,
        1624, 1024, 0.35f, false);

    // 1l. ThinPrismFisheye stronger thin-prism (p2 = 0.09) where fixed-point is slow and 2D Newton polish recovers the ray.
    {
        const float th_star = (-1.0f + std::sqrt(1.0f + 4.0f * 0.27f * 1.5f)) / (2.0f * 0.27f);
        run_single_splat_vs_brute(
            "ThinPrismFisheyeStrongPrismNewton", ::THIN_PRISM_FISHEYE, 3072, 1024,
            {800.f, 0.f, 1536.5f, 0.f, 800.f, 512.5f, 0.f, 0.f, 1.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.09f, 0.f, 0.f},
            {std::sin(th_star), 0.f, std::cos(th_star)}, {1.f, 0.f, 0.f, 0.f},
            {0.0001f, 0.0001f, 0.0001f}, 0.9f,
            2736, 512, 0.85f, false);
    }

    // 1m. Fisheye & ThinPrismFisheye wide anisotropic needle passing near +Z (32-point sampling misses vertical extremum).
    for (const auto fmodel : {::FISHEYE, ::THIN_PRISM_FISHEYE}) {
        run_single_splat_vs_brute(
            fmodel == ::FISHEYE ? "FisheyeWideAnisotropicNeedle" : "ThinPrismWideAnisotropicNeedle",
            fmodel, 2048, 2048,
            {500.f, 0.f, 1024.5f, 0.f, 500.f, 1024.5f, 0.f, 0.f, 1.f}, {0.f, 0.f, 0.f, 0.f},
            fmodel == ::THIN_PRISM_FISHEYE ? std::vector<float>{0.f, 0.f, 0.f, 0.f} : std::vector<float>{},
            {5.f, 0.f, 1.f}, {1.f, 0.f, 0.f, 0.f},
            {15.f, 0.45f, 0.02f}, 0.9f,
            1024, 1350, 0.19f, false);
    }

    // 1n. Fold-free OpenCVPinhole wide anisotropic splat partially clipped by reach2 (clamping loses vertical extremum).
    run_single_splat_vs_brute(
        "OpenCVPinholePartiallyClippedWide", ::PINHOLE, 2048, 2048,
        {500.f, 0.f, 1024.5f, 0.f, 500.f, 1024.5f, 0.f, 0.f, 1.f}, {0.3f, 0.f, 0.f, 0.f, 0.f, 0.f}, {},
        {0.f, 0.f, 1.f}, {1.f, 0.f, 0.f, 0.f},
        {4.5f, 0.2f, 0.02f}, 0.9f,
        2024, 1465, 0.015f, false);

    // 1o. Fisheye & ThinPrismFisheye nonzero k4 with two positive stationary points: must select first root (1.0896).
    for (const auto fmodel : {::FISHEYE, ::THIN_PRISM_FISHEYE}) {
        const float th = 0.81484216f;
        run_single_splat_vs_brute(
            fmodel == ::FISHEYE ? "FisheyeNonzeroK4FirstRoot" : "ThinPrismNonzeroK4FirstRoot",
            fmodel, 2048, 2048,
            {500.f, 0.f, 1024.5f, 0.f, 500.f, 1024.5f, 0.f, 0.f, 1.f}, {-0.4f, 0.06f, 0.f, 0.0001f},
            fmodel == ::THIN_PRISM_FISHEYE ? std::vector<float>{0.f, 0.f, 0.f, 0.f} : std::vector<float>{},
            {std::sin(th), 0.f, std::cos(th)}, {1.f, 0.f, 0.f, 0.f},
            {0.001f, 0.001f, 0.001f}, 0.9f,
            1334, 1024, 0.85f, false);
    }

    // 1p. OpenCVPinhole high-aspect-ratio minor eigenvalue cancellation (1e-6 ratio must keep exact vertical extent).
    run_single_splat_vs_brute(
        "OpenCVPinholeHighAspectMinorEigenvalue", ::PINHOLE, 2048, 2048,
        {2044.f, 0.f, 1024.5f, 0.f, 2044.f, 1024.5f, 0.f, 0.f, 1.f}, {1e-7f, 0.f, 0.f, 0.f, 0.f, 0.f}, {},
        {0.f, 0.f, 1.f}, {1.f, 0.f, 0.f, 0.f},
        {73.5f, 0.07387f, 0.074f}, 0.9f,
        1024, 1536, 0.0040f, false);

    // 1r. PerfectPinhole ill-conditioned diagonal needle: double-precision covariance and slab must match
    // full-image brute force including both rim tiles (1536, 831) [col 96] and (1552, 863) [col 97].
    {
        // Angle 0.85054 rad produces cov ~ (1.1375e11, 1.2963e11, 1.4772e11) with exact minor radius 514.271 px.
        const float half_ang = 0.5f * 0.85054f;
        run_single_splat_vs_brute(
            "PinholeDiagonalSlabIllConditionedFullImage", ::PINHOLE, 2048, 2048,
            {2044.f, 0.f, 1024.5f, 0.f, 2044.f, 1024.5f, 0.f, 0.f, 1.f}, {}, {},
            {0.f, 0.f, 1.f}, {std::cos(half_ang), 0.f, 0.f, std::sin(half_ang)},
            {73.5f, 0.074f, 0.074f}, 0.9f,
            1536, 831, 0.0040f, true);
        run_single_splat_vs_brute(
            "PinholeDiagonalSlabIllConditionedTile97", ::PINHOLE, 2048, 2048,
            {2044.f, 0.f, 1024.5f, 0.f, 2044.f, 1024.5f, 0.f, 0.f, 1.f}, {}, {},
            {0.f, 0.f, 1.f}, {std::cos(half_ang), 0.f, 0.f, std::sin(half_ang)},
            {73.5f, 0.074f, 0.074f}, 0.9f,
            1552, 863, 0.0040f, false);
    }

    // 1s. FTZ-proof rescaled quaternion projection: extreme finite scales (1e20, 1e-24, subnormal 1e-40)
    // and mixed normal+subnormal components must match unit normalization exactly, while NaN is culled cleanly.
    {
        for (const float qscale : {1e20f, 1e-24f, 1e-40f}) {
            run_single_splat_vs_brute(
                qscale > 1.0f ? "ProjectionHugeQuatNorm"
                              : (qscale < 1e-38f ? "ProjectionSubnormalQuatNorm" : "ProjectionTinyQuatNorm"),
                ::PINHOLE, 64, 64,
                {64.f, 0.f, 32.5f, 0.f, 64.f, 32.5f, 0.f, 0.f, 1.f}, {}, {},
                {0.f, 0.f, 2.f}, {qscale, 0.f, 0.f, 0.f},
                {0.2f, 0.2f, 0.2f}, 0.9f,
                32, 32, 0.85f, true);
        }
        run_single_splat_vs_brute(
            "ProjectionMixedNormalSubnormalQuat",
            ::PINHOLE, 64, 64,
            {64.f, 0.f, 32.5f, 0.f, 64.f, 32.5f, 0.f, 0.f, 1.f}, {}, {},
            {0.f, 0.f, 2.f}, {1.5e-38f, 0.f, 0.f, 1.0e-38f},
            {0.4f, 0.08f, 0.2f}, 0.9f,
            32, 32, 0.85f, true);
        auto R_q = Tensor::eye(3, Device::CPU);
        auto T_q = Tensor::zeros({3}, Device::CPU);
        Camera nan_cam(R_q, T_q, 64.f, 64.f, 32.5f, 32.5f,
                       Tensor(), Tensor(), lfs::core::CameraModelType::PINHOLE,
                       "nan_quat_cam", "", {}, 64, 64, 0);
        auto m_q = Tensor::from_vector({0.f, 0.f, 2.f}, {1, 3}, Device::CUDA);
        auto s_q = Tensor::from_vector({std::log(0.2f), std::log(0.2f), std::log(0.2f)}, {1, 3}, Device::CUDA);
        auto q_nan = Tensor::from_vector({std::numeric_limits<float>::quiet_NaN(), 1.f, 0.f, 0.f}, {1, 4}, Device::CUDA);
        auto sh0_q = Tensor::full({1, 1, 3}, 1.0f, Device::CUDA);
        auto shn_q = Tensor::zeros({1, 0, 3}, Device::CUDA);
        auto op_q = Tensor::full({1}, 2.0f, Device::CUDA);
        auto bg_q = Tensor::zeros({3}, Device::CUDA);
        SplatData sp_nan(0, m_q, sh0_q, shn_q, s_q, q_nan, op_q, 1.f);
        auto fwd_nan = gsplat_rasterize_forward(nan_cam, sp_nan, bg_q, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(fwd_nan.has_value());
        EXPECT_EQ(fwd_nan->second.n_isects, 0);
        for (float a : fwd_nan->first.alpha.cpu().to_vector()) {
            ASSERT_TRUE(std::isfinite(a));
            EXPECT_FLOAT_EQ(a, 0.0f);
        }
        GlobalArenaManager::instance().get_arena().end_frame(
            fwd_nan->second.frame_id, fwd_nan->second.stream);
    }

    // 1t. Large world translation cancellation: projection must subtract world ray origin (-R_inv * t)
    // before rotating into camera space so translated micro-splats cover the exact rasterized tile.
    {
        constexpr uint32_t W_t = 4096, H_t = 4096;
        const uint32_t tw_t = (W_t + tile_size - 1) / tile_size;
        const uint32_t th_t = (H_t + tile_size - 1) / tile_size;
        // R maps (x, y, z) -> (z, x, y); t = (-2^-11, -16384, 0); mean = (16384, 1, 2^-11) => exact mean_c = (0, 0, 1).
        auto vm_t = Tensor::from_vector({
                                            0.f,
                                            0.f,
                                            1.f,
                                            -1.f / 2048.f,
                                            1.f,
                                            0.f,
                                            0.f,
                                            -16384.f,
                                            0.f,
                                            1.f,
                                            0.f,
                                            0.f,
                                            0.f,
                                            0.f,
                                            0.f,
                                            1.f,
                                        },
                                        {1, 4, 4}, Device::CUDA);
        auto K_t = Tensor::from_vector({4096.f, 0.f, 2048.5f, 0.f, 4096.f, 2048.5f, 0.f, 0.f, 1.f}, {1, 3, 3}, Device::CUDA);
        auto m_t = Tensor::from_vector({16384.f, 1.f, 1.f / 2048.f}, {1, 3}, Device::CUDA);
        auto q_t = Tensor::from_vector({1.f, 0.f, 0.f, 0.f}, {1, 4}, Device::CUDA);
        const float ls_t = std::log(5e-5f);
        auto s_t = Tensor::from_vector({ls_t, ls_t, ls_t}, {1, 3}, Device::CUDA);
        auto o_t = Tensor::from_vector({std::log(0.9f / 0.1f)}, {1}, Device::CUDA);
        auto c_t = Tensor::from_vector({0.8f, 0.4f, 0.2f}, {1, 1, 3}, Device::CUDA);
        auto radii_t = Tensor::empty({1, 1, 2}, Device::CUDA, DataType::Int32);
        auto means2d_t = Tensor::empty({1, 1, 2}, Device::CUDA, DataType::Float32);
        auto depths_t = Tensor::empty({1, 1}, Device::CUDA, DataType::Float32);
        auto conics_t = Tensor::empty({1, 1, 3}, Device::CUDA, DataType::Float32);
        auto tpg_t = Tensor::empty({1, 1}, Device::CUDA, DataType::Int32);
        auto toffs_t = Tensor::empty({tw_t * th_t + 1}, Device::CUDA, DataType::Int32);
        gsplat_lfs::projection_ut_3dgs_fused(
            m_t.ptr<float>(), q_t.ptr<float>(), s_t.ptr<float>(), o_t.ptr<float>(),
            vm_t.ptr<float>(), nullptr, K_t.ptr<float>(), 1, 1, W_t, H_t,
            0.3f, 0.01f, 10000.0f, 0.0f, false, ::PINHOLE, ut_params, ::ShutterType::GLOBAL,
            nullptr, nullptr, nullptr,
            radii_t.ptr<int32_t>(), means2d_t.ptr<float>(), depths_t.ptr<float>(), conics_t.ptr<float>(),
            nullptr, nullptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const uint32_t probe_tile_t = (2048u / tile_size) * tw_t + (2048u / tile_size);
        const gsplat_lfs::TileRange range_t{probe_tile_t, probe_tile_t + 1};
        const auto isect_t = gsplat_lfs::intersect_tile(means2d_t.ptr<float>(), radii_t.ptr<int32_t>(), depths_t.ptr<float>(), 1, tile_size, tw_t, th_t, tpg_t.ptr<int32_t>(), toffs_t.ptr<int32_t>(), nullptr, range_t, conics_t.ptr<float>());
        ASSERT_GT(isect_t.n_isects, 0) << "PinholeLargeWorldTranslationCancellation missed target tile (col 128)";
        auto rend_t = Tensor::zeros({1, 3, H_t, W_t}, Device::CUDA, DataType::Float32);
        auto alp_t = Tensor::zeros({1, H_t, W_t, 1}, Device::CUDA, DataType::Float32);
        auto lids_t = Tensor::zeros({1, H_t, W_t}, Device::CUDA, DataType::Int32);
        gsplat_lfs::launch_rasterize_fwd({.means = m_t.ptr<float>(), .quats = q_t.ptr<float>(), .scales = s_t.ptr<float>(), .colors = c_t.ptr<float>(), .opacities = o_t.ptr<float>(), .N = 1, .n_isects = static_cast<uint32_t>(isect_t.n_isects), .image_width = W_t, .image_height = H_t, .tile_size = tile_size, .viewmats0 = vm_t.ptr<float>(), .Ks = K_t.ptr<float>(), .tile_offsets = toffs_t.ptr<int32_t>(), .flatten_ids = isect_t.flatten_ids, .tiles = range_t}, 3, {rend_t.ptr<float>(), alp_t.ptr<float>(), lids_t.ptr<int32_t>()});
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        float a_t = 0.0f;
        ASSERT_EQ(cudaMemcpy(&a_t, alp_t.ptr<float>() + static_cast<size_t>(2048) * W_t + 2048,
                             sizeof(float), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_GT(a_t, 0.85f) << "PinholeLargeWorldTranslationCancellation";

        // 1t2. Global-shutter pose parity on rotated translated camera (Z rotation 1.446127 rad, t=(0,16384,0)):
        // projection and rasterizer must use the identical global-shutter pose (no slerp(q,q,0.5) vs 0.0 drift).
        const float rz_ang = 1.446127f;
        const float cz = std::cos(rz_ang), sz = std::sin(rz_ang);
        // R_w2c = Rz(rz_ang), t = (0, 16384, 0) => R_inv = Rz(-rz_ang), cam_o = -R_inv * t = (-16384*sz, -16384*cz, 0).
        auto vm_z = Tensor::from_vector({
                                            cz,
                                            -sz,
                                            0.f,
                                            0.f,
                                            sz,
                                            cz,
                                            0.f,
                                            16384.f,
                                            0.f,
                                            0.f,
                                            1.f,
                                            0.f,
                                            0.f,
                                            0.f,
                                            0.f,
                                            1.f,
                                        },
                                        {1, 4, 4}, Device::CUDA);
        const glm::fquat qz = glm::quat_cast(glm::fmat3(cz, sz, 0.f, -sz, cz, 0.f, 0.f, 0.f, 1.f));
        const glm::fmat3 R_inv_z = glm::mat3_cast(glm::inverse(qz));
        const glm::fvec3 cam_o_z = -R_inv_z * glm::fvec3(0.f, 16384.f, 0.f);
        const glm::fvec3 mean_z_w = cam_o_z + R_inv_z * glm::fvec3(0.f, 0.f, 1.f);
        auto m_z = Tensor::from_vector({mean_z_w.x, mean_z_w.y, mean_z_w.z}, {1, 3}, Device::CUDA);
        gsplat_lfs::projection_ut_3dgs_fused(
            m_z.ptr<float>(), q_t.ptr<float>(), s_t.ptr<float>(), o_t.ptr<float>(),
            vm_z.ptr<float>(), nullptr, K_t.ptr<float>(), 1, 1, W_t, H_t,
            0.3f, 0.01f, 10000.0f, 0.0f, false, ::PINHOLE, ut_params, ::ShutterType::GLOBAL,
            nullptr, nullptr, nullptr,
            radii_t.ptr<int32_t>(), means2d_t.ptr<float>(), depths_t.ptr<float>(), conics_t.ptr<float>(),
            nullptr, nullptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto isect_z = gsplat_lfs::intersect_tile(means2d_t.ptr<float>(), radii_t.ptr<int32_t>(), depths_t.ptr<float>(), 1, tile_size, tw_t, th_t, tpg_t.ptr<int32_t>(), toffs_t.ptr<int32_t>(), nullptr, gsplat_lfs::TileRange{}, conics_t.ptr<float>());
        ASSERT_GT(isect_z.n_isects, 0) << "GlobalShutterRotatedTranslationPoseParity emitted zero intersections";
        const auto m2d_z = means2d_t.cpu().to_vector();
        const uint32_t px_z = static_cast<uint32_t>(std::clamp(static_cast<int>(std::floor(m2d_z[0])), 0, static_cast<int>(W_t) - 1));
        const uint32_t py_z = static_cast<uint32_t>(std::clamp(static_cast<int>(std::floor(m2d_z[1])), 0, static_cast<int>(H_t) - 1));
        const uint32_t tile_z = (py_z / tile_size) * tw_t + (px_z / tile_size);
        const gsplat_lfs::TileRange range_z{tile_z, tile_z + 1};
        rend_t.zero_();
        alp_t.zero_();
        gsplat_lfs::launch_rasterize_fwd({.means = m_z.ptr<float>(), .quats = q_t.ptr<float>(), .scales = s_t.ptr<float>(), .colors = c_t.ptr<float>(), .opacities = o_t.ptr<float>(), .N = 1, .n_isects = static_cast<uint32_t>(isect_z.n_isects), .image_width = W_t, .image_height = H_t, .tile_size = tile_size, .viewmats0 = vm_z.ptr<float>(), .Ks = K_t.ptr<float>(), .tile_offsets = toffs_t.ptr<int32_t>(), .flatten_ids = isect_z.flatten_ids, .tiles = range_z}, 3, {rend_t.ptr<float>(), alp_t.ptr<float>(), lids_t.ptr<int32_t>()});
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        // Verify brute-force rasterization agrees identically on the target tile (and hits alpha > 0.85).
        std::vector<int32_t> brute_offs_z(tw_t * th_t + 1, 0);
        for (uint32_t t = tile_z + 1; t <= tw_t * th_t; ++t)
            brute_offs_z[t] = 1;
        auto boffs_z = Tensor::from_vector(brute_offs_z, {tw_t * th_t + 1}, Device::CUDA);
        auto bfids_z = Tensor::from_vector({0}, {1}, Device::CUDA);
        auto alp_zb = Tensor::zeros({1, H_t, W_t, 1}, Device::CUDA, DataType::Float32);
        gsplat_lfs::launch_rasterize_fwd({.means = m_z.ptr<float>(), .quats = q_t.ptr<float>(), .scales = s_t.ptr<float>(), .colors = c_t.ptr<float>(), .opacities = o_t.ptr<float>(), .N = 1, .n_isects = 1, .image_width = W_t, .image_height = H_t, .tile_size = tile_size, .viewmats0 = vm_z.ptr<float>(), .Ks = K_t.ptr<float>(), .tile_offsets = boffs_z.ptr<int32_t>(), .flatten_ids = bfids_z.ptr<int32_t>(), .tiles = range_z}, 3, {rend_t.ptr<float>(), alp_zb.ptr<float>(), lids_t.ptr<int32_t>()});
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        // Compare all 256 pixels in the projected tile: exact must match brute-force bit-for-bit
        // (and hit a contributing pixel well above ALPHA_THRESHOLD; scale=5e-5 is ~0.2 px wide).
        const uint32_t tx_z = (tile_z % tw_t) * tile_size;
        const uint32_t ty_z = (tile_z / tw_t) * tile_size;
        float max_brute_z = 0.0f, max_diff_z = 0.0f;
        std::vector<float> row_e(tile_size), row_b(tile_size);
        for (uint32_t dy = 0; dy < tile_size; ++dy) {
            const size_t row_off = static_cast<size_t>(ty_z + dy) * W_t + tx_z;
            ASSERT_EQ(cudaMemcpy(row_e.data(), alp_t.ptr<float>() + row_off, tile_size * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(row_b.data(), alp_zb.ptr<float>() + row_off, tile_size * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
            for (uint32_t dx = 0; dx < tile_size; ++dx) {
                max_brute_z = std::max(max_brute_z, row_b[dx]);
                max_diff_z = std::max(max_diff_z, std::fabs(row_e[dx] - row_b[dx]));
            }
        }
        EXPECT_GT(max_brute_z, 0.02f) << "GlobalShutterRotatedTranslationPoseParity";
        EXPECT_FLOAT_EQ(max_diff_z, 0.0f) << "GlobalShutterRotatedTranslationPoseParity";

        // 1v. Mip dilation camera-space Jacobian under large world translation (65536, 0, 1) with t=(-65536, 0, 0):
        // world-space finite differences would cancel h=0.001 and zero out dilation (alpha 0.9 instead of ~0.1104).
        auto vm_m = Tensor::from_vector({
                                            1.f,
                                            0.f,
                                            0.f,
                                            -65536.f,
                                            0.f,
                                            1.f,
                                            0.f,
                                            0.f,
                                            0.f,
                                            0.f,
                                            1.f,
                                            0.f,
                                            0.f,
                                            0.f,
                                            0.f,
                                            1.f,
                                        },
                                        {1, 4, 4}, Device::CUDA);
        auto m_m = Tensor::from_vector({65536.f, 0.f, 1.f}, {1, 3}, Device::CUDA);
        auto comp_m = Tensor::empty({1, 1}, Device::CUDA, DataType::Float32);
        auto dil_m = Tensor::empty({1, 1}, Device::CUDA, DataType::Float32);
        gsplat_lfs::projection_ut_3dgs_fused(
            m_m.ptr<float>(), q_t.ptr<float>(), s_t.ptr<float>(), o_t.ptr<float>(),
            vm_m.ptr<float>(), nullptr, K_t.ptr<float>(), 1, 1, W_t, H_t,
            0.3f, 0.01f, 10000.0f, 0.0f, true, ::PINHOLE, ut_params, ::ShutterType::GLOBAL,
            nullptr, nullptr, nullptr,
            radii_t.ptr<int32_t>(), means2d_t.ptr<float>(), depths_t.ptr<float>(), conics_t.ptr<float>(),
            comp_m.ptr<float>(), dil_m.ptr<float>(), nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const float dil_val = dil_m.cpu().to_vector()[0];
        const float comp_val = comp_m.cpu().to_vector()[0];
        EXPECT_GT(dil_val, 1e-8f) << "PinholeMipDilationLargeWorldTranslation";
        EXPECT_NEAR(comp_val * 0.9f, 0.1104f, 0.01f) << "PinholeMipDilationLargeWorldTranslation";

        // 1w. OpenCVPinhole valid distorted splat with 0 < icD <= 0.8 (k1=-0.21, mean_c=(1,0,1), icD=0.79):
        // unbounded mip-Jacobian queries must not reject physical rays at the UT icD > 0.8 threshold.
        {
            auto K_d = Tensor::from_vector({1000.f, 0.f, 1024.5f, 0.f, 1000.f, 1024.5f, 0.f, 0.f, 1.f}, {1, 3, 3}, Device::CUDA);
            auto rad_d = Tensor::from_vector({-0.21f, 0.f, 0.f, 0.f, 0.f, 0.f}, {1, 6}, Device::CUDA);
            auto m_d = Tensor::from_vector({1.f, 0.f, 1.f}, {1, 3}, Device::CUDA);
            const float ls_d = std::log(1e-4f);
            auto s_d = Tensor::from_vector({ls_d, ls_d, ls_d}, {1, 3}, Device::CUDA);
            gsplat_lfs::projection_ut_3dgs_fused(
                m_d.ptr<float>(), q_t.ptr<float>(), s_d.ptr<float>(), o_t.ptr<float>(),
                id_vm.ptr<float>(), nullptr, K_d.ptr<float>(), 1, 1, 2048, 2048,
                0.1f, 0.01f, 10000.0f, 0.0f, true, ::PINHOLE, ut_params, ::ShutterType::GLOBAL,
                rad_d.ptr<float>(), nullptr, nullptr,
                radii_t.ptr<int32_t>(), means2d_t.ptr<float>(), depths_t.ptr<float>(), conics_t.ptr<float>(),
                comp_m.ptr<float>(), dil_m.ptr<float>(), nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const float dil_d = dil_m.cpu().to_vector()[0];
            const float comp_d = comp_m.cpu().to_vector()[0];
            EXPECT_NEAR(dil_d, 2.4133e-7f, 2e-8f) << "OpenCVPinholeMipDilationLowIcD";
            EXPECT_NEAR(comp_d * 0.9f, 0.03581f, 3e-3f) << "OpenCVPinholeMipDilationLowIcD";

            // 1w2. OpenCVPinhole valid distorted splat right beside rational denominator pole
            // (k=(-1.2783203125, 0.28125, 0, -0.99609375, 0, 0), p=(0, -1/12), mean_c=(-1, 0, 1)):
            // analytic camera-space Jacobian must yield dilation ~4.47182e-9 and alpha ~0.019686.
            auto rad_p = Tensor::from_vector({-1.2783203125f, 0.28125f, 0.f, -0.99609375f, 0.f, 0.f}, {1, 6}, Device::CUDA);
            auto tan_p = Tensor::from_vector({0.f, -1.f / 12.f}, {1, 2}, Device::CUDA);
            auto m_p = Tensor::from_vector({-1.f, 0.f, 1.f}, {1, 3}, Device::CUDA);
            const float ls_p = std::log(1e-5f);
            auto s_p = Tensor::from_vector({ls_p, ls_p, ls_p}, {1, 3}, Device::CUDA);
            gsplat_lfs::projection_ut_3dgs_fused(
                m_p.ptr<float>(), q_t.ptr<float>(), s_p.ptr<float>(), o_t.ptr<float>(),
                id_vm.ptr<float>(), nullptr, K_d.ptr<float>(), 1, 1, 2048, 2048,
                0.1f, 0.01f, 10000.0f, 0.0f, true, ::PINHOLE, ut_params, ::ShutterType::GLOBAL,
                rad_p.ptr<float>(), tan_p.ptr<float>(), nullptr,
                radii_t.ptr<int32_t>(), means2d_t.ptr<float>(), depths_t.ptr<float>(), conics_t.ptr<float>(),
                comp_m.ptr<float>(), dil_m.ptr<float>(), nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const float dil_p = dil_m.cpu().to_vector()[0];
            const float comp_p = comp_m.cpu().to_vector()[0];
            EXPECT_NEAR(dil_p, 4.47182e-9f, 5e-11f) << "OpenCVPinholeMipDilationNearPole";
            EXPECT_NEAR(comp_p * 0.9f, 0.019686f, 2e-4f) << "OpenCVPinholeMipDilationNearPole";

            // 1w3. OpenCVPinhole double-zero rational pole (icD = 1, huge dicD ~ 2.94e7):
            // factored double-precision area Jacobian avoids FP32 row rounding and preserves dilation ~8.38207e-15.
            auto K_dp = Tensor::from_vector({576.f, 0.f, 512.5f, 0.f, 576.f, 512.5f, 0.f, 0.f, 1.f}, {1, 3, 3}, Device::CUDA);
            auto rad_dp = Tensor::from_vector({-3.f, 0.5000002384185791f, 3.f, -1.9999998807907104f, 0.f, 0.f}, {1, 6}, Device::CUDA);
            auto m_dp = Tensor::from_vector({0.5f, 0.5f, 1.f}, {1, 3}, Device::CUDA);
            const float ls_dp = std::log(1e-8f);
            auto s_dp = Tensor::from_vector({ls_dp, ls_dp, ls_dp}, {1, 3}, Device::CUDA);
            gsplat_lfs::projection_ut_3dgs_fused(
                m_dp.ptr<float>(), q_t.ptr<float>(), s_dp.ptr<float>(), o_t.ptr<float>(),
                id_vm.ptr<float>(), nullptr, K_dp.ptr<float>(), 1, 1, 1024, 1024,
                0.1f, 0.01f, 10000.0f, 0.0f, true, ::PINHOLE, ut_params, ::ShutterType::GLOBAL,
                rad_dp.ptr<float>(), nullptr, nullptr,
                radii_t.ptr<int32_t>(), means2d_t.ptr<float>(), depths_t.ptr<float>(), conics_t.ptr<float>(),
                comp_m.ptr<float>(), dil_m.ptr<float>(), nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_NEAR(dil_m.cpu().to_vector()[0], 8.38207e-15f, 1e-16f) << "OpenCVPinholeMipDoubleZeroPole";
            EXPECT_NEAR(comp_m.cpu().to_vector()[0] * 0.9f, 0.010611f, 2e-4f) << "OpenCVPinholeMipDoubleZeroPole";

            // 1w6. Same angular geometry as 1w3 scaled down 64x (scale=1.5625e-10, sigma2=2.0464e-18):
            // normalized double-precision mip_compensation must avoid FP32 FTZ numerator underflow (~6e-40)
            // and preserve both alpha ~0.010611 and nonzero footprint radii.
            auto m_dp64 = Tensor::from_vector({0.5f / 64.f, 0.5f / 64.f, 1.f / 64.f}, {1, 3}, Device::CUDA);
            const float ls_dp64 = std::log(1e-8f / 64.f);
            auto s_dp64 = Tensor::from_vector({ls_dp64, ls_dp64, ls_dp64}, {1, 3}, Device::CUDA);
            gsplat_lfs::projection_ut_3dgs_fused(
                m_dp64.ptr<float>(), q_t.ptr<float>(), s_dp64.ptr<float>(), o_t.ptr<float>(),
                id_vm.ptr<float>(), nullptr, K_dp.ptr<float>(), 1, 1, 1024, 1024,
                0.1f, 0.01f, 10000.0f, 0.0f, true, ::PINHOLE, ut_params, ::ShutterType::GLOBAL,
                rad_dp.ptr<float>(), nullptr, nullptr,
                radii_t.ptr<int32_t>(), means2d_t.ptr<float>(), depths_t.ptr<float>(), conics_t.ptr<float>(),
                comp_m.ptr<float>(), dil_m.ptr<float>(), nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_NEAR(dil_m.cpu().to_vector()[0], 2.04640e-18f, 5e-20f) << "MipCompensationTinyScaleNoFtzUnderflow";
            EXPECT_NEAR(comp_m.cpu().to_vector()[0] * 0.9f, 0.010611f, 2e-4f) << "MipCompensationTinyScaleNoFtzUnderflow";
            EXPECT_GT(radii_t.cpu().to_vector()[0], 0) << "MipCompensationTinyScaleNoFtzUnderflow";

            // 1w7. Mip effective-scale overflow guard (scale=(1e20, 1, 1), mean=(0,0,2), f=512, eps2d=0.1):
            // safe_hypot2 in dilated_scale must not square 1e20 into Inf and cull a visible splat.
            auto K_ov = Tensor::from_vector({512.f, 0.f, 32.5f, 0.f, 512.f, 32.5f, 0.f, 0.f, 1.f}, {1, 3, 3}, Device::CUDA);
            auto m_ov = Tensor::from_vector({0.f, 0.f, 2.f}, {1, 3}, Device::CUDA);
            auto s_ov = Tensor::from_vector({std::log(1e20f), 0.f, 0.f}, {1, 3}, Device::CUDA);
            gsplat_lfs::projection_ut_3dgs_fused(
                m_ov.ptr<float>(), q_t.ptr<float>(), s_ov.ptr<float>(), o_t.ptr<float>(),
                id_vm.ptr<float>(), nullptr, K_ov.ptr<float>(), 1, 1, 64, 64,
                0.1f, 0.01f, 10000.0f, 0.0f, true, ::PINHOLE, ut_params, ::ShutterType::GLOBAL,
                nullptr, nullptr, nullptr,
                radii_t.ptr<int32_t>(), means2d_t.ptr<float>(), depths_t.ptr<float>(), conics_t.ptr<float>(),
                comp_m.ptr<float>(), dil_m.ptr<float>(), nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_GT(radii_t.cpu().to_vector()[0], 0) << "MipDilatedScaleOverflowGuard";
            EXPECT_NEAR(comp_m.cpu().to_vector()[0] * 0.9f, 0.9f, 1e-3f) << "MipDilatedScaleOverflowGuard";

            // 1w4. Fisheye near first radial fold (k1=-1/3, theta=0.9995, f=1000, scale=0.00063):
            // analytic area Jacobian must give alpha ~0.002821 (below 1/255), avoiding finite-difference truncation.
            auto rad_ff = Tensor::from_vector({-1.f / 3.f, 0.f, 0.f, 0.f}, {1, 4}, Device::CUDA);
            const float th_ff = 0.9995f;
            auto m_ff = Tensor::from_vector({-std::sin(th_ff), 0.f, std::cos(th_ff)}, {1, 3}, Device::CUDA);
            const float ls_ff = std::log(0.00063f);
            auto s_ff = Tensor::from_vector({ls_ff, ls_ff, ls_ff}, {1, 3}, Device::CUDA);
            gsplat_lfs::projection_ut_3dgs_fused(
                m_ff.ptr<float>(), q_t.ptr<float>(), s_ff.ptr<float>(), o_t.ptr<float>(),
                id_vm.ptr<float>(), nullptr, K_d.ptr<float>(), 1, 1, 2048, 2048,
                0.1f, 0.01f, 10000.0f, 0.0f, true, ::FISHEYE, ut_params, ::ShutterType::GLOBAL,
                rad_ff.ptr<float>(), nullptr, nullptr,
                radii_t.ptr<int32_t>(), means2d_t.ptr<float>(), depths_t.ptr<float>(), conics_t.ptr<float>(),
                comp_m.ptr<float>(), dil_m.ptr<float>(), nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_NEAR(comp_m.cpu().to_vector()[0] * 0.9f, 0.002821f, 5e-5f) << "FisheyeMipNearFold";

            // 1w5. Equirectangular near north pole (pixel (8192, 0) in 16384x8192, scale=1.5e-7):
            // analytic area Jacobian must give alpha ~0.007124 (above 1/255), avoiding finite-difference error.
            const double elev_eq = 3.14159265358979323846 * (0.5 / 8192.0 - 0.5);
            auto m_eq = Tensor::from_vector({0.f, static_cast<float>(std::sin(elev_eq)), static_cast<float>(std::cos(elev_eq))},
                                            {1, 3}, Device::CUDA);
            const float ls_eq = std::log(1.5e-7f);
            auto s_eq = Tensor::from_vector({ls_eq, ls_eq, ls_eq}, {1, 3}, Device::CUDA);
            auto K_eq = Tensor::from_vector({16384.f, 0.f, 0.f, 0.f, 8192.f, 0.f, 0.f, 0.f, 1.f}, {1, 3, 3}, Device::CUDA);
            gsplat_lfs::projection_ut_3dgs_fused(
                m_eq.ptr<float>(), q_t.ptr<float>(), s_eq.ptr<float>(), o_t.ptr<float>(),
                id_vm.ptr<float>(), nullptr, K_eq.ptr<float>(), 1, 1, 16384, 8192,
                0.1f, 0.01f, 10000.0f, 0.0f, true, ::EQUIRECTANGULAR, ut_params, ::ShutterType::GLOBAL,
                nullptr, nullptr, nullptr,
                radii_t.ptr<int32_t>(), means2d_t.ptr<float>(), depths_t.ptr<float>(), conics_t.ptr<float>(),
                comp_m.ptr<float>(), dil_m.ptr<float>(), nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_NEAR(comp_m.cpu().to_vector()[0] * 0.9f, 0.007124f, 1e-4f) << "EquirectMipNearNorthPole";
        }

        // 1x. Empty exact footprint (n_isects == 0) must preserve both constant and per-pixel backgrounds
        // on RGB and RGB_D (never clearing RGB to zero regardless of cold/warm intersection cache).
        {
            auto R_e = Tensor::eye(3, Device::CPU);
            auto T_e = Tensor::zeros({3}, Device::CPU);
            Camera empty_cam(R_e, T_e, 64.f, 64.f, 32.f, 32.5f,
                             Tensor(), Tensor(), lfs::core::CameraModelType::PINHOLE,
                             "empty_bg_cam", "", {}, 64, 64, 0);
            auto m_e = Tensor::from_vector({0.5f, 0.f, 1.f}, {1, 3}, Device::CUDA);
            const float ls_e = std::log(0.001f);
            auto s_e = Tensor::from_vector({ls_e, ls_e, ls_e}, {1, 3}, Device::CUDA);
            auto q_e = Tensor::from_vector({1.f, 0.f, 0.f, 0.f}, {1, 4}, Device::CUDA);
            auto sh0_e = Tensor::full({1, 1, 3}, 1.0f, Device::CUDA);
            auto shn_e = Tensor::zeros({1, 0, 3}, Device::CUDA);
            auto op_e = Tensor::full({1}, std::log(0.9f / 0.1f), Device::CUDA);
            SplatData sp_e(0, m_e, sh0_e, shn_e, s_e, q_e, op_e, 1.f);
            auto bg_const = Tensor::from_vector({0.25f, 0.5f, 0.75f}, {3}, Device::CUDA);
            std::vector<float> bg_img_h(3 * 64 * 64);
            for (int c = 0; c < 3; ++c)
                for (int i = 0; i < 64 * 64; ++i)
                    bg_img_h[c * 64 * 64 + i] = 0.1f * (c + 1) + 0.0001f * static_cast<float>(i % 64);
            auto bg_img = Tensor::from_vector(bg_img_h, {3, 64, 64}, Device::CUDA);

            auto m_warm = Tensor::from_vector({0.f, 0.f, 1.f}, {1, 3}, Device::CUDA);
            const float ls_warm = std::log(0.2f);
            auto s_warm = Tensor::from_vector({ls_warm, ls_warm, ls_warm}, {1, 3}, Device::CUDA);
            SplatData sp_warm(0, m_warm, sh0_e, shn_e, s_warm, q_e, op_e, 1.f);

            for (const bool cold_cache : {true, false}) {
                for (const auto mode : {GsplatRenderMode::RGB, GsplatRenderMode::RGB_D}) {
                    if (cold_cache) {
                        gsplat_lfs::release_intersect_thread_local_cache();
                    } else {
                        auto fwd_w = gsplat_rasterize_forward(empty_cam, sp_warm, bg_const, 0, 0, 0, 0, 1.f, false, mode, true);
                        ASSERT_TRUE(fwd_w.has_value());
                        ASSERT_GT(fwd_w->second.n_isects, 0);
                        GlobalArenaManager::instance().get_arena().end_frame(fwd_w->second.frame_id, fwd_w->second.stream);
                    }
                    // Constant background
                    auto fwd_c = gsplat_rasterize_forward(empty_cam, sp_e, bg_const, 0, 0, 0, 0, 1.f, false, mode, true);
                    ASSERT_TRUE(fwd_c.has_value());
                    EXPECT_EQ(fwd_c->second.n_isects, 0);
                    const auto img_c = fwd_c->first.image.cpu().to_vector();
                    const auto alp_c = fwd_c->first.alpha.cpu().to_vector();
                    for (int i = 0; i < 64 * 64; ++i) {
                        EXPECT_FLOAT_EQ(img_c[0 * 64 * 64 + i], 0.25f);
                        EXPECT_FLOAT_EQ(img_c[1 * 64 * 64 + i], 0.50f);
                        EXPECT_FLOAT_EQ(img_c[2 * 64 * 64 + i], 0.75f);
                        EXPECT_FLOAT_EQ(alp_c[i], 0.0f);
                    }
                    if (mode == GsplatRenderMode::RGB_D) {
                        for (float d : fwd_c->first.depth.cpu().to_vector())
                            EXPECT_FLOAT_EQ(d, 0.0f);
                    }
                    GlobalArenaManager::instance().get_arena().end_frame(fwd_c->second.frame_id, fwd_c->second.stream);

                    // Per-pixel background image
                    if (cold_cache)
                        gsplat_lfs::release_intersect_thread_local_cache();
                    auto fwd_i = gsplat_rasterize_forward(empty_cam, sp_e, bg_const, 0, 0, 0, 0, 1.f, false, mode, true, bg_img);
                    ASSERT_TRUE(fwd_i.has_value());
                    EXPECT_EQ(fwd_i->second.n_isects, 0);
                    const auto img_i = fwd_i->first.image.cpu().to_vector();
                    for (size_t idx = 0; idx < bg_img_h.size(); ++idx)
                        EXPECT_FLOAT_EQ(img_i[idx], bg_img_h[idx]);
                    if (mode == GsplatRenderMode::RGB_D) {
                        for (float d : fwd_i->first.depth.cpu().to_vector())
                            EXPECT_FLOAT_EQ(d, 0.0f);
                    }
                    GlobalArenaManager::instance().get_arena().end_frame(fwd_i->second.frame_id, fwd_i->second.stream);
                }
            }
        }

        // 1y. PerfectPinhole image-edge FP32 unprojection rounding (fx=512, cx=-511.500030517578125,
        // mean=(4096,0,4096), scale=2^-16): padded AABB must include pixel (0, 32) matching brute force.
        run_single_splat_vs_brute(
            "PerfectPinholeEdgeUnprojectionRounding", ::PINHOLE, 64, 64,
            {512.f, 0.f, -511.500030517578125f, 0.f, 512.f, 32.5f, 0.f, 0.f, 1.f}, {}, {},
            {4096.f, 0.f, 4096.f}, {1.f, 0.f, 0.f, 0.f},
            {1.f / 65536.f, 1.f / 65536.f, 1.f / 65536.f}, 0.9f,
            0, 32, 0.85f, true);

        // 1z. OpenCVPinhole tiny normalized ellipse (half-width ~2.68e-8 < 0.5 ULP of 1.0f) under steep
        // distortion slope (~6145): double-precision rim evaluation + Jacobian-amplified FP32 quantization pad
        // must cover edge pixel (4095, 2047) even when opac=0.01 and k0=-0.9990233182907104.
        run_single_splat_vs_brute(
            "OpenCVPinholeSmallRimSteepSlopeEdge", ::PINHOLE, 4096, 4096,
            {2048.f, 0.f, 2047.5f, 0.f, 2048.f, 2047.5f, 0.f, 0.f, 1.f},
            {-0.9990233778953552f, 0.f, 0.f, 0.5009765625f, 0.f, -1.5f}, {},
            {8192.f, 0.f, 8192.f}, {1.f, 0.f, 0.f, 0.f},
            {1.f / 16384.f, 1.f / 16384.f, 1.f / 16384.f}, 0.1f,
            4095, 2047, 0.05f, false);
        run_single_splat_vs_brute(
            "OpenCVPinholeQuantizedInverseRayEdge", ::PINHOLE, 4096, 4096,
            {2048.f, 0.f, 2047.5f, 0.f, 2048.f, 2047.5f, 0.f, 0.f, 1.f},
            {-0.9990233182907104f, 0.f, 0.f, 0.5009765625f, 0.f, -1.5f}, {},
            {8192.f, 0.f, 8192.f}, {1.f, 0.f, 0.f, 0.f},
            {1.f / 16384.f, 1.f / 16384.f, 1.f / 16384.f}, 0.01f,
            4095, 2047, 0.008f, false);
        // Near-cancelling rational radial polynomial: FP32 Horner rounding shifts icD differently from double.
        run_single_splat_vs_brute(
            "OpenCVPinholeRationalPolyRoundingEdge", ::PINHOLE, 4096, 4096,
            {2048.f, 0.f, 2047.5f, 0.f, 2048.f, 2047.5f, 0.f, 0.f, 1.f},
            {-2.99609375f, 2.984375f, -0.9843748807907104f, -2.99609375f, 3.0f, -1.0f}, {},
            {8192.f, 0.f, 8192.f}, {1.f, 0.f, 0.f, 0.f},
            {1.f / 16384.f, 1.f / 16384.f, 1.f / 16384.f}, 0.01f,
            4095, 2047, 0.008f, false);

        // 1z2. ThinPrismFisheye valid ray whose tangential shift pushes |uv| (0.7056) above pure-radial
        // max_normalized_dist (0.6667): coupled 2D Newton fallback must converge to theta=0.9 at (1906, 1024).
        run_single_splat_vs_brute(
            "ThinPrismFisheyeCoupledFallbackAboveRadialMax", ::THIN_PRISM_FISHEYE, 2048, 2048,
            {1250.f, 0.f, 1024.5f, 0.f, 1250.f, 1024.5f, 0.f, 0.f, 1.f},
            {-1.f / 3.f, 0.f, 0.f, 0.f}, {0.f, 0.02f, 0.f, 0.f},
            {std::sin(0.9f), 0.f, std::cos(0.9f)}, {1.f, 0.f, 0.f, 0.f},
            {0.002f, 0.002f, 0.002f}, 0.9f,
            1906, 1024, 0.85f, false);
        // 1z3. ThinPrismFisheye near-inflection plateau at 0.5*max_angle (df(1.0) ~ 7.5e-4) with |uv| > max_norm_dist:
        // damped coupled 2D Newton must clamp the huge initial step and converge to theta=1.9585104 at (1541, 1024).
        run_single_splat_vs_brute(
            "ThinPrismFisheyeDampedCoupledAboveCeiling", ::THIN_PRISM_FISHEYE, 2048, 2048,
            {500.f, 0.f, 1024.5f, 0.f, 500.f, 1024.5f, 0.f, 0.f, 1.f},
            {-0.749666690826416f, 0.2999500036239624f, -0.0357142873108387f, 0.f},
            {0.f, 0.001f, 0.f, 0.f},
            {std::sin(1.9585104f), 0.f, std::cos(1.9585104f)}, {1.f, 0.f, 0.f, 0.f},
            {0.002f, 0.002f, 0.002f}, 0.9f,
            1541, 1024, 0.85f, false);
        // 1z4. ThinPrismFisheye steep radial polynomial (k4=0.015625, u=3.08203125 at pixel (1813, 1024)):
        // FP32 adjacent angles give residual^2 = 5.12e-13 > 2.5e-13; double-precision coupled Newton must accept.
        run_single_splat_vs_brute(
            "ThinPrismFisheyeSteepK4DoublePrecisionResidual", ::THIN_PRISM_FISHEYE, 2048, 2048,
            {256.f, 0.f, 1024.5f, 0.f, 256.f, 1024.5f, 0.f, 0.f, 1.f},
            {0.f, 0.f, 0.f, 0.015625f}, {0.f, 0.f, 0.f, 0.f},
            {std::sin(1.65178842f), 0.f, std::cos(1.65178842f)}, {1.f, 0.f, 0.f, 0.f},
            {0.002f, 0.002f, 0.002f}, 0.9f,
            1813, 1024, 0.85f, false);
        // 1z5. Equirectangular polar pixel (0, 0) in 16x16 crop at offset (8192, 0) of 16384x8192 under Rz(45 deg):
        // FP32 world-ray rotation rounding amplified by 1/cos(lat) must still be covered by footprint bounds.
        {
            constexpr uint32_t EW = 16, EH = 16;
            const float c45 = std::cos(3.14159265358979323846f * 0.25f);
            const float s45 = std::sin(3.14159265358979323846f * 0.25f);
            auto vm_rot = Tensor::from_vector({c45, -s45, 0.f, 0.f,
                                               s45, c45, 0.f, 0.f,
                                               0.f, 0.f, 1.f, 0.f,
                                               0.f, 0.f, 0.f, 1.f},
                                              {1, 4, 4}, Device::CUDA);
            auto K_p = Tensor::from_vector({16384.f, 0.f, 8192.f, 0.f, 8192.f, 0.f, 0.f, 0.f, 1.f}, {1, 3, 3}, Device::CUDA);
            // Query the exact GPU unprojected camera ray at local pixel (0, 0) and rotate to world space.
            auto rays_p = Tensor::empty({EH, EW, 3}, Device::CUDA);
            gsplat_lfs::geometry_camera_rays(rays_p.ptr<float>(), EW, EH, K_p.ptr<float>(),
                                             ::EQUIRECTANGULAR, nullptr, nullptr, nullptr, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto rays_h = rays_p.cpu().to_vector();
            const glm::fvec3 ray_c(rays_h[0], rays_h[1], rays_h[2]);
            const glm::fquat q_start = glm::quat_cast(glm::mat3(
                c45, s45, 0.f,
                -s45, c45, 0.f,
                0.f, 0.f, 1.f));
            const glm::fvec3 ray_w = glm::mat3_cast(glm::inverse(q_start)) * ray_c;
            auto m_p = Tensor::from_vector({4096.f * ray_w.x, 4096.f * ray_w.y, 4096.f * ray_w.z}, {1, 3}, Device::CUDA);
            auto q_p = Tensor::from_vector({0.9238795325f, 0.f, 0.f, 0.3826834324f}, {1, 4}, Device::CUDA);
            auto s_p = Tensor::from_vector({-11.f, -11.f, -11.f}, {1, 3}, Device::CUDA);
            auto o_p = Tensor::from_vector({std::log(0.9f / 0.1f)}, {1}, Device::CUDA);
            auto c_p = Tensor::from_vector({0.8f, 0.5f, 0.2f}, {1, 1, 3}, Device::CUDA);
            auto rad_p = Tensor::empty({1, 1, 2}, Device::CUDA, DataType::Int32);
            auto m2d_p = Tensor::empty({1, 1, 2}, Device::CUDA, DataType::Float32);
            auto dep_p = Tensor::empty({1, 1}, Device::CUDA, DataType::Float32);
            auto con_p = Tensor::empty({1, 1, 3}, Device::CUDA, DataType::Float32);
            auto tpg_p = Tensor::empty({1, 1}, Device::CUDA, DataType::Int32);
            auto off_p = Tensor::empty({2}, Device::CUDA, DataType::Int32);
            auto rc_p = Tensor::zeros({1, 3, EH, EW}, Device::CUDA);
            auto ra_p = Tensor::zeros({1, EH, EW, 1}, Device::CUDA);
            auto lid_p = Tensor::zeros({1, EH, EW}, Device::CUDA, DataType::Int32);
            auto brute_off_p = Tensor::from_vector(std::vector<int32_t>{0, 1}, {2}, Device::CUDA);
            auto brute_ids_p = Tensor::from_vector(std::vector<int32_t>{0}, {1}, Device::CUDA);
            auto rc_b = Tensor::zeros({1, 3, EH, EW}, Device::CUDA);
            auto ra_b = Tensor::zeros({1, EH, EW, 1}, Device::CUDA);
            auto lid_b = Tensor::zeros({1, EH, EW}, Device::CUDA, DataType::Int32);
            gsplat_lfs::launch_rasterize_fwd({.means = m_p.ptr<float>(), .quats = q_p.ptr<float>(), .scales = s_p.ptr<float>(), .colors = c_p.ptr<float>(), .opacities = o_p.ptr<float>(), .N = 1, .n_isects = 1, .image_width = EW, .image_height = EH, .tile_size = tile_size, .viewmats0 = vm_rot.ptr<float>(), .Ks = K_p.ptr<float>(), .camera_model = ::EQUIRECTANGULAR, .tile_offsets = brute_off_p.ptr<int32_t>(), .flatten_ids = brute_ids_p.ptr<int32_t>()}, 3, {rc_b.ptr<float>(), ra_b.ptr<float>(), lid_b.ptr<int32_t>()});
            gsplat_lfs::projection_ut_3dgs_fused(
                m_p.ptr<float>(), q_p.ptr<float>(), s_p.ptr<float>(), o_p.ptr<float>(),
                vm_rot.ptr<float>(), nullptr, K_p.ptr<float>(), 1, 1, EW, EH,
                0.3f, 0.01f, 10000.0f, 0.0f, false, ::EQUIRECTANGULAR, ut_params, ::ShutterType::GLOBAL,
                nullptr, nullptr, nullptr,
                rad_p.ptr<int32_t>(), m2d_p.ptr<float>(), dep_p.ptr<float>(), con_p.ptr<float>(),
                nullptr, nullptr, nullptr);
            const auto isect_p = gsplat_lfs::intersect_tile(m2d_p.ptr<float>(), rad_p.ptr<int32_t>(), dep_p.ptr<float>(), 1, tile_size, 1, 1, tpg_p.ptr<int32_t>(), off_p.ptr<int32_t>(), nullptr, {}, con_p.ptr<float>());
            ASSERT_GT(isect_p.n_isects, 0);
            gsplat_lfs::launch_rasterize_fwd({.means = m_p.ptr<float>(), .quats = q_p.ptr<float>(), .scales = s_p.ptr<float>(), .colors = c_p.ptr<float>(), .opacities = o_p.ptr<float>(), .N = 1, .n_isects = static_cast<uint32_t>(isect_p.n_isects), .image_width = EW, .image_height = EH, .tile_size = tile_size, .viewmats0 = vm_rot.ptr<float>(), .Ks = K_p.ptr<float>(), .camera_model = ::EQUIRECTANGULAR, .tile_offsets = off_p.ptr<int32_t>(), .flatten_ids = isect_p.flatten_ids}, 3, {rc_p.ptr<float>(), ra_p.ptr<float>(), lid_p.ptr<int32_t>()});
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto a_b = ra_b.cpu().to_vector();
            const auto a_p = ra_p.cpu().to_vector();
            EXPECT_GT(a_b[0], 0.85f);
            EXPECT_FLOAT_EQ(a_p[0], a_b[0]);
        }
        // 1z6. Fisheye & ThinPrismFisheye rear-axis rotation uncertainty (4096x16, f=1024, pp=(0.625, 0.125),
        // Rx(1.9 rad), pixel (3217, 0)): azimuth uncertainty amplified by 1/sin(theta) must cover pixel (3217, 0).
        for (const auto fmodel : {::FISHEYE, ::THIN_PRISM_FISHEYE}) {
            constexpr uint32_t FW = 4096, FH = 16;
            const uint32_t ftw = FW / tile_size;
            const float ca = std::cos(1.9f);
            const float sa = std::sin(1.9f);
            auto vm_rx = Tensor::from_vector({1.f, 0.f, 0.f, 0.f,
                                              0.f, ca, -sa, 0.f,
                                              0.f, sa, ca, 0.f,
                                              0.f, 0.f, 0.f, 1.f},
                                             {1, 4, 4}, Device::CUDA);
            auto K_f = Tensor::from_vector({1024.f, 0.f, 0.625f, 0.f, 1024.f, 0.125f, 0.f, 0.f, 1.f},
                                           {1, 3, 3}, Device::CUDA);
            auto z4 = Tensor::zeros({1, 4}, Device::CUDA);
            const float* tp_p = fmodel == ::THIN_PRISM_FISHEYE ? z4.ptr<float>() : nullptr;
            auto rays_f = Tensor::empty({FH, FW, 3}, Device::CUDA);
            gsplat_lfs::geometry_camera_rays(rays_f.ptr<float>(), FW, FH, K_f.ptr<float>(),
                                             fmodel, z4.ptr<float>(), nullptr, tp_p, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto rays_h = rays_f.cpu().to_vector();
            const glm::fvec3 ray_c(rays_h[3217 * 3 + 0], rays_h[3217 * 3 + 1], rays_h[3217 * 3 + 2]);
            const glm::fquat q_start = glm::quat_cast(glm::mat3(
                1.f, 0.f, 0.f,
                0.f, ca, sa,
                0.f, -sa, ca));
            const glm::fvec3 ray_w = glm::mat3_cast(glm::inverse(q_start)) * ray_c;
            auto m_f = Tensor::from_vector({4096.f * ray_w.x, 4096.f * ray_w.y, 4096.f * ray_w.z}, {1, 3}, Device::CUDA);
            auto q_f = Tensor::from_vector({std::cos(0.95f), -std::sin(0.95f), 0.f, 0.f}, {1, 4}, Device::CUDA);
            auto s_f = Tensor::from_vector({-12.f, -12.f, -12.f}, {1, 3}, Device::CUDA);
            auto o_f = Tensor::from_vector({std::log(0.9f / 0.1f)}, {1}, Device::CUDA);
            auto c_f = Tensor::from_vector({0.8f, 0.5f, 0.2f}, {1, 1, 3}, Device::CUDA);
            auto rad_f = Tensor::empty({1, 1, 2}, Device::CUDA, DataType::Int32);
            auto m2d_f = Tensor::empty({1, 1, 2}, Device::CUDA, DataType::Float32);
            auto dep_f = Tensor::empty({1, 1}, Device::CUDA, DataType::Float32);
            auto con_f = Tensor::empty({1, 1, 3}, Device::CUDA, DataType::Float32);
            auto tpg_f = Tensor::empty({1, 1}, Device::CUDA, DataType::Int32);
            auto off_f = Tensor::empty({ftw + 1}, Device::CUDA, DataType::Int32);
            auto rc_f = Tensor::zeros({1, 3, FH, FW}, Device::CUDA);
            auto ra_f = Tensor::zeros({1, FH, FW, 1}, Device::CUDA);
            auto lid_f = Tensor::zeros({1, FH, FW}, Device::CUDA, DataType::Int32);
            auto brute_off_f = Tensor::from_vector(std::vector<int32_t>(ftw + 1, 1), {ftw + 1}, Device::CUDA);
            {
                std::vector<int32_t> bo(ftw + 1, 0);
                for (uint32_t t = 202; t <= ftw; ++t)
                    bo[t] = 1;
                brute_off_f = Tensor::from_vector(bo, {ftw + 1}, Device::CUDA);
            }
            auto brute_ids_f = Tensor::from_vector(std::vector<int32_t>{0}, {1}, Device::CUDA);
            auto rc_fb = Tensor::zeros({1, 3, FH, FW}, Device::CUDA);
            auto ra_fb = Tensor::zeros({1, FH, FW, 1}, Device::CUDA);
            auto lid_fb = Tensor::zeros({1, FH, FW}, Device::CUDA, DataType::Int32);
            gsplat_lfs::launch_rasterize_fwd({.means = m_f.ptr<float>(), .quats = q_f.ptr<float>(), .scales = s_f.ptr<float>(), .colors = c_f.ptr<float>(), .opacities = o_f.ptr<float>(), .N = 1, .n_isects = 1, .image_width = FW, .image_height = FH, .tile_size = tile_size, .viewmats0 = vm_rx.ptr<float>(), .Ks = K_f.ptr<float>(), .camera_model = fmodel, .radial_coeffs = z4.ptr<float>(), .thin_prism_coeffs = tp_p, .tile_offsets = brute_off_f.ptr<int32_t>(), .flatten_ids = brute_ids_f.ptr<int32_t>()}, 3, {rc_fb.ptr<float>(), ra_fb.ptr<float>(), lid_fb.ptr<int32_t>()});
            gsplat_lfs::projection_ut_3dgs_fused(
                m_f.ptr<float>(), q_f.ptr<float>(), s_f.ptr<float>(), o_f.ptr<float>(),
                vm_rx.ptr<float>(), nullptr, K_f.ptr<float>(), 1, 1, FW, FH,
                0.3f, 0.01f, 10000.0f, 0.0f, false, fmodel, ut_params, ::ShutterType::GLOBAL,
                z4.ptr<float>(), nullptr, tp_p,
                rad_f.ptr<int32_t>(), m2d_f.ptr<float>(), dep_f.ptr<float>(), con_f.ptr<float>(),
                nullptr, nullptr, nullptr);
            const auto isect_f = gsplat_lfs::intersect_tile(m2d_f.ptr<float>(), rad_f.ptr<int32_t>(), dep_f.ptr<float>(), 1, tile_size, ftw, 1, tpg_f.ptr<int32_t>(), off_f.ptr<int32_t>(), nullptr, {}, con_f.ptr<float>());
            ASSERT_GT(isect_f.n_isects, 0);
            gsplat_lfs::launch_rasterize_fwd({.means = m_f.ptr<float>(), .quats = q_f.ptr<float>(), .scales = s_f.ptr<float>(), .colors = c_f.ptr<float>(), .opacities = o_f.ptr<float>(), .N = 1, .n_isects = static_cast<uint32_t>(isect_f.n_isects), .image_width = FW, .image_height = FH, .tile_size = tile_size, .viewmats0 = vm_rx.ptr<float>(), .Ks = K_f.ptr<float>(), .camera_model = fmodel, .radial_coeffs = z4.ptr<float>(), .thin_prism_coeffs = tp_p, .tile_offsets = off_f.ptr<int32_t>(), .flatten_ids = isect_f.flatten_ids}, 3, {rc_f.ptr<float>(), ra_f.ptr<float>(), lid_f.ptr<int32_t>()});
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto a_fb = ra_fb.cpu().to_vector();
            const auto a_f = ra_f.cpu().to_vector();
            EXPECT_GT(a_fb[3217], 0.85f);
            EXPECT_FLOAT_EQ(a_f[3217], a_fb[3217]);
        }
        // 1z7. Pre-fold boundary ray (k1=-1/3, pp=(1024.833374, 1024.5), pixel (1707, 1024)):
        // FP32 radial ceiling equals delta (0.666666627), while true double ceiling (0.666666657) admits theta=0.999827.
        for (const auto fmodel : {::FISHEYE, ::THIN_PRISM_FISHEYE}) {
            run_single_splat_vs_brute(
                fmodel == ::FISHEYE ? "FisheyePreFoldDoubleCeiling" : "ThinPrismPreFoldDoubleCeiling",
                fmodel, 2048, 2048,
                {1024.f, 0.f, 1024.8333740234375f, 0.f, 1024.f, 1024.5f, 0.f, 0.f, 1.f},
                {-1.f / 3.f, 0.f, 0.f, 0.f},
                fmodel == ::THIN_PRISM_FISHEYE ? std::vector<float>{0.f, 0.f, 0.f, 0.f} : std::vector<float>{},
                {std::sin(0.99982735f), 0.f, std::cos(0.99982735f)}, {1.f, 0.f, 0.f, 0.f},
                {0.002f, 0.002f, 0.002f}, 0.9f,
                1707, 1024, 0.85f, false);
        }
        // 1z8. Double-precision image normalization pre-fold ray (k1=-1/3, pp=(256.174957275390625, 1024.5),
        // pixel (800, 1436)): FP32 subtraction/division rounds delta past max_norm_d, while double normalization admits it.
        {
            const double ud = (800.5 - 256.174957275390625) / 1024.0;
            const double vd = (1436.5 - 1024.5) / 1024.0;
            const double delta = std::hypot(ud, vd);
            const double theta = 0.9999083021801882;
            const float sx = static_cast<float>(std::sin(theta) * (ud / delta));
            const float sy = static_cast<float>(std::sin(theta) * (vd / delta));
            const float sz = static_cast<float>(std::cos(theta));
            for (const auto fmodel : {::FISHEYE, ::THIN_PRISM_FISHEYE}) {
                run_single_splat_vs_brute(
                    fmodel == ::FISHEYE ? "FisheyeDoubleNormPreFold" : "ThinPrismDoubleNormPreFold",
                    fmodel, 2048, 2048,
                    {1024.f, 0.f, 256.174957275390625f, 0.f, 1024.f, 1024.5f, 0.f, 0.f, 1.f},
                    {-1.f / 3.f, 0.f, 0.f, 0.f},
                    fmodel == ::THIN_PRISM_FISHEYE ? std::vector<float>{0.f, 0.f, 0.f, 0.f} : std::vector<float>{},
                    {sx, sy, sz}, {1.f, 0.f, 0.f, 0.f},
                    {0.002f, 0.002f, 0.002f}, 0.9f,
                    800, 1436, 0.85f, false);
            }
        }
        // 1z9. Unreachable tangential fold boundary pixels (p2=-0.125 and tighter p2=-0.1248132586479187 where
        // u - u_max = 3.80e-12): Kantorovich certification strictly rejects both unreachable (1707, 1024) pixels
        // while accepting reachable (1706, 1024).
        for (const auto [cx_tf, p2_tf] : {std::pair{1024.833251953125f, -0.125f},
                                          std::pair{1023.81195068359375f, -0.1248132586479187f}}) {
            auto K_tf = Tensor::from_vector({1024.f, 0.f, cx_tf, 0.f, 1024.f, 1024.5f, 0.f, 0.f, 1.f},
                                            {1, 3, 3}, Device::CUDA);
            auto rad_tf = Tensor::zeros({1, 4}, Device::CUDA);
            auto tp_tf = Tensor::from_vector({0.f, p2_tf, 0.f, 0.f}, {1, 4}, Device::CUDA);
            auto rays_tf = Tensor::empty({2048, 2048, 3}, Device::CUDA);
            gsplat_lfs::geometry_camera_rays(rays_tf.ptr<float>(), 2048, 2048, K_tf.ptr<float>(),
                                             ::THIN_PRISM_FISHEYE, rad_tf.ptr<float>(), nullptr, tp_tf.ptr<float>(),
                                             nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto rays_h = rays_tf.cpu().to_vector();
            const size_t idx_unreach = (1024u * 2048u + 1707u) * 3u;
            const size_t idx_reach = (1024u * 2048u + 1706u) * 3u;
            EXPECT_TRUE(std::isnan(rays_h[idx_unreach]));
            EXPECT_TRUE(std::isfinite(rays_h[idx_reach]));
        }
        // 1z10. ThinPrismFisheye unfolded principal branch selection (k1=-0.15, k2=0.011, p2=-0.125, f=500):
        // (344, 1024) must select the unfolded hemisphere (-0.8872353, 0, 0.4613172) rather than a doubly-folded root,
        // and reachable (334, 1234) must be accepted with theta=1.172007.
        {
            auto K_ub = Tensor::from_vector({500.f, 0.f, 1024.5f, 0.f, 500.f, 1024.5f, 0.f, 0.f, 1.f},
                                            {1, 3, 3}, Device::CUDA);
            auto rad_ub = Tensor::from_vector({-0.15f, 0.011f, 0.f, 0.f}, {1, 4}, Device::CUDA);
            auto tp_ub = Tensor::from_vector({0.f, -0.125f, 0.f, 0.f}, {1, 4}, Device::CUDA);
            auto rays_ub = Tensor::empty({2048, 2048, 3}, Device::CUDA);
            gsplat_lfs::geometry_camera_rays(rays_ub.ptr<float>(), 2048, 2048, K_ub.ptr<float>(),
                                             ::THIN_PRISM_FISHEYE, rad_ub.ptr<float>(), nullptr, tp_ub.ptr<float>(),
                                             nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto rays_h = rays_ub.cpu().to_vector();
            const size_t idx_a = (1024u * 2048u + 344u) * 3u;
            EXPECT_NEAR(rays_h[idx_a + 0], -0.8872353f, 1e-4f);
            EXPECT_NEAR(rays_h[idx_a + 1], 0.0f, 1e-4f);
            EXPECT_NEAR(rays_h[idx_a + 2], 0.4613172f, 1e-4f);
            const size_t idx_b = (1234u * 2048u + 334u) * 3u;
            EXPECT_TRUE(std::isfinite(rays_h[idx_b + 0]) && std::isfinite(rays_h[idx_b + 2]));
            EXPECT_NEAR(std::acos(std::clamp(rays_h[idx_b + 2], -1.f, 1.f)), 1.172007f, 1e-4f);
        }
        // 1z11. Double-precision pi ceiling (2048x2048, f=302, pp=(1017.739013671875, 1024.5), zero distortion):
        // pixel (1966, 1024) has radius 3.141592670 > double pi and must be rejected without azimuth reversal.
        for (const auto fmodel : {::FISHEYE, ::THIN_PRISM_FISHEYE}) {
            auto K_pi = Tensor::from_vector({302.f, 0.f, 1017.739013671875f, 0.f, 302.f, 1024.5f, 0.f, 0.f, 1.f},
                                            {1, 3, 3}, Device::CUDA);
            auto z4 = Tensor::zeros({1, 4}, Device::CUDA);
            const float* tp_p = fmodel == ::THIN_PRISM_FISHEYE ? z4.ptr<float>() : nullptr;
            auto rays_pi = Tensor::empty({2048, 2048, 3}, Device::CUDA);
            gsplat_lfs::geometry_camera_rays(rays_pi.ptr<float>(), 2048, 2048, K_pi.ptr<float>(),
                                             fmodel, z4.ptr<float>(), nullptr, tp_p, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto rays_h = rays_pi.cpu().to_vector();
            const size_t idx_past = (1024u * 2048u + 1966u) * 3u;
            const size_t idx_in = (1024u * 2048u + 1965u) * 3u;
            EXPECT_TRUE(std::isnan(rays_h[idx_past]));
            EXPECT_TRUE(std::isfinite(rays_h[idx_in]) && rays_h[idx_in] > 0.f);
        }
        // 1z12. Polar-detour outer-ring unfolded rays past inner turning-point blister (k1=-0.15, k2=0.011, p2=-0.02, f=500):
        // (1498, 1024), (1499, 1024), and (1500, 1024) must all be accepted at their unfolded roots.
        {
            auto K_pd = Tensor::from_vector({500.f, 0.f, 1024.5f, 0.f, 500.f, 1024.5f, 0.f, 0.f, 1.f},
                                            {1, 3, 3}, Device::CUDA);
            auto rad_pd = Tensor::from_vector({-0.15f, 0.011f, 0.f, 0.f}, {1, 4}, Device::CUDA);
            auto tp_pd = Tensor::from_vector({0.f, -0.02f, 0.f, 0.f}, {1, 4}, Device::CUDA);
            auto rays_pd = Tensor::empty({2048, 2048, 3}, Device::CUDA);
            gsplat_lfs::geometry_camera_rays(rays_pd.ptr<float>(), 2048, 2048, K_pd.ptr<float>(),
                                             ::THIN_PRISM_FISHEYE, rad_pd.ptr<float>(), nullptr, tp_pd.ptr<float>(),
                                             nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto rays_h = rays_pd.cpu().to_vector();
            for (const auto [px_pd, exp_th] : {std::pair{1498u, 2.8326507f},
                                               std::pair{1499u, 2.8360159f},
                                               std::pair{1500u, 2.8393372f}}) {
                const size_t idx = (1024u * 2048u + px_pd) * 3u;
                EXPECT_TRUE(std::isfinite(rays_h[idx + 0]) && std::isfinite(rays_h[idx + 2]));
                EXPECT_NEAR(std::acos(std::clamp(rays_h[idx + 2], -1.f, 1.f)), exp_th, 1e-4f);
            }
        }
        // 1z13. Near-singular reachable tangential-fold pixel (p2=-0.11924339830875397f, pp=(1008.6492919921875, 1024.5),
        // f=1000, u_max - u = +2.54e-14): 106-bit secondary Kantorovich certificate admits (1707, 1024).
        {
            auto K_nf = Tensor::from_vector({1000.f, 0.f, 1008.6492919921875f, 0.f, 1000.f, 1024.5f, 0.f, 0.f, 1.f},
                                            {1, 3, 3}, Device::CUDA);
            auto rad_nf = Tensor::zeros({1, 4}, Device::CUDA);
            auto tp_nf = Tensor::from_vector({0.f, -0.11924339830875397f, 0.f, 0.f}, {1, 4}, Device::CUDA);
            auto rays_nf = Tensor::empty({2048, 2048, 3}, Device::CUDA);
            gsplat_lfs::geometry_camera_rays(rays_nf.ptr<float>(), 2048, 2048, K_nf.ptr<float>(),
                                             ::THIN_PRISM_FISHEYE, rad_nf.ptr<float>(), nullptr, tp_nf.ptr<float>(),
                                             nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto rays_h = rays_nf.cpu().to_vector();
            const size_t idx = (1024u * 2048u + 1707u) * 3u;
            EXPECT_TRUE(std::isfinite(rays_h[idx + 0]) && std::isfinite(rays_h[idx + 2]));
            EXPECT_NEAR(std::acos(std::clamp(rays_h[idx + 2], -1.f, 1.f)), 1.3977011f, 1e-4f);
        }
        // 1z14. Exact double-precision radial fold domain ceiling (k1=-1/3, p2=0.020277781412005424f, f=1000,
        // pp=(1024.0, 1024.5)): pixel (1751, 1024) has root 0.999999992 > fold 0.999999985 and must be rejected.
        {
            auto K_pf = Tensor::from_vector({1000.f, 0.f, 1024.0f, 0.f, 1000.f, 1024.5f, 0.f, 0.f, 1.f},
                                            {1, 3, 3}, Device::CUDA);
            auto rad_pf = Tensor::from_vector({-1.f / 3.f, 0.f, 0.f, 0.f}, {1, 4}, Device::CUDA);
            auto tp_pf = Tensor::from_vector({0.f, 0.020277781412005424f, 0.f, 0.f}, {1, 4}, Device::CUDA);
            auto rays_pf = Tensor::empty({2048, 2048, 3}, Device::CUDA);
            gsplat_lfs::geometry_camera_rays(rays_pf.ptr<float>(), 2048, 2048, K_pf.ptr<float>(),
                                             ::THIN_PRISM_FISHEYE, rad_pf.ptr<float>(), nullptr, tp_pf.ptr<float>(),
                                             nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto rays_h = rays_pf.cpu().to_vector();
            const size_t idx = (1024u * 2048u + 1751u) * 3u;
            EXPECT_TRUE(std::isnan(rays_h[idx]));
        }
        // 1z15 / 1z18. Exact 1D algebraic ThinPrismFisheye reduction (k=(-0.2133, 0.03304, -0.001883, 0),
        // p2=-0.02, f=500): recover both on-axis (1460, 1024) and off-axis tangential-shifted roots
        // (1454, 1100), (1454, 948), (1449, 1130), (1449, 918) missed by fixed azimuth spokes.
        {
            auto K_ab = Tensor::from_vector({500.f, 0.f, 1024.5f, 0.f, 500.f, 1024.5f, 0.f, 0.f, 1.f},
                                            {1, 3, 3}, Device::CUDA);
            auto rad_ab = Tensor::from_vector({-0.2133f, 0.03304f, -0.001883f, 0.f}, {1, 4}, Device::CUDA);
            auto tp_ab = Tensor::from_vector({0.f, -0.02f, 0.f, 0.f}, {1, 4}, Device::CUDA);
            auto rays_ab = Tensor::empty({2048, 2048, 3}, Device::CUDA);
            gsplat_lfs::geometry_camera_rays(rays_ab.ptr<float>(), 2048, 2048, K_ab.ptr<float>(),
                                             ::THIN_PRISM_FISHEYE, rad_ab.ptr<float>(), nullptr, tp_ab.ptr<float>(),
                                             nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto rays_h = rays_ab.cpu().to_vector();
            struct PolarCase {
                uint32_t px;
                uint32_t py;
                float expected_theta;
                float expected_phi;
            };
            const PolarCase cases[] = {
                {1460u, 1024u, 2.2375038f, 0.0f},
                {1454u, 1100u, 2.0587582f, 0.1595285f},
                {1454u, 948u, 2.0587582f, -0.1595285f},
                {1449u, 1130u, 1.9999229f, 0.2241422f},
                {1449u, 918u, 1.9999229f, -0.2241422f},
            };
            for (const auto& c : cases) {
                const size_t idx = (static_cast<size_t>(c.py) * 2048u + c.px) * 3u;
                EXPECT_TRUE(std::isfinite(rays_h[idx + 0]) && std::isfinite(rays_h[idx + 1]) &&
                            std::isfinite(rays_h[idx + 2]));
                EXPECT_NEAR(std::acos(std::clamp(rays_h[idx + 2], -1.f, 1.f)), c.expected_theta, 1e-4f);
                EXPECT_NEAR(std::atan2(rays_h[idx + 1], rays_h[idx + 0]), c.expected_phi, 1e-4f);
            }
        }
        // 1z19. Grazing extremum cancellation in 1D reduction: seeding both bisection endpoints (la, lb)
        // recovers the reachable root (h=+4.47e-17) while still rejecting the adjacent unreachable k4 (-1 ULP).
        {
            auto K_gx = Tensor::from_vector({500.f, 0.f, 1023.9078369140625f, 0.f, 500.f, 1024.5f, 0.f, 0.f, 1.f},
                                            {1, 3, 3}, Device::CUDA);
            const float k4_ok = 2.243021957407e-12f;
            const float k4_no = std::nextafter(k4_ok, -INFINITY);
            auto tp_gx = Tensor::from_vector({0.f, -0.03999934718013f, 0.059999018907547f, 0.f}, {1, 4}, Device::CUDA);
            auto rays_gx = Tensor::empty({2048, 2048, 3}, Device::CUDA);
            const size_t idx = (1024u * 2048u + 1460u) * 3u;

            auto rad_ok = Tensor::from_vector({-0.2133f, 0.03304f, -0.001883f, k4_ok}, {1, 4}, Device::CUDA);
            gsplat_lfs::geometry_camera_rays(rays_gx.ptr<float>(), 2048, 2048, K_gx.ptr<float>(),
                                             ::THIN_PRISM_FISHEYE, rad_ok.ptr<float>(), nullptr, tp_gx.ptr<float>(),
                                             nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto rays_ok_h = rays_gx.cpu().to_vector();
            EXPECT_TRUE(std::isfinite(rays_ok_h[idx + 0]) && std::isfinite(rays_ok_h[idx + 2]));
            EXPECT_NEAR(std::acos(std::clamp(rays_ok_h[idx + 2], -1.f, 1.f)), 2.3603835f, 1e-4f);

            auto rad_no = Tensor::from_vector({-0.2133f, 0.03304f, -0.001883f, k4_no}, {1, 4}, Device::CUDA);
            gsplat_lfs::geometry_camera_rays(rays_gx.ptr<float>(), 2048, 2048, K_gx.ptr<float>(),
                                             ::THIN_PRISM_FISHEYE, rad_no.ptr<float>(), nullptr, tp_gx.ptr<float>(),
                                             nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto rays_no_h = rays_gx.cpu().to_vector();
            EXPECT_TRUE(std::isnan(rays_no_h[idx]));
        }
        // 1z16. Convergence-aware DD polish preserving principal root (k=(-0.5, 0.1513671875, 0.0029296893626451492, 0),
        // p2=-0.046875, sx1=0.0019531231373548508, f=1024): pixel (1552, 1024) recovers principal root theta=1.0
        // instead of prematurely falling through to outer root theta=1.0545.
        {
            auto K_pr = Tensor::from_vector({1024.f, 0.f, 1024.5f, 0.f, 1024.f, 1024.5f, 0.f, 0.f, 1.f},
                                            {1, 3, 3}, Device::CUDA);
            auto rad_pr = Tensor::from_vector({-0.5f, 0.1513671875f, 0.0029296893626451492f, 0.f}, {1, 4}, Device::CUDA);
            auto tp_pr = Tensor::from_vector({0.f, -0.046875f, 0.0019531231373548508f, 0.f}, {1, 4}, Device::CUDA);
            auto rays_pr = Tensor::empty({2048, 2048, 3}, Device::CUDA);
            gsplat_lfs::geometry_camera_rays(rays_pr.ptr<float>(), 2048, 2048, K_pr.ptr<float>(),
                                             ::THIN_PRISM_FISHEYE, rad_pr.ptr<float>(), nullptr, tp_pr.ptr<float>(),
                                             nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto rays_h = rays_pr.cpu().to_vector();
            const size_t idx = (1024u * 2048u + 1552u) * 3u;
            EXPECT_TRUE(std::isfinite(rays_h[idx + 0]) && std::isfinite(rays_h[idx + 2]));
            EXPECT_NEAR(std::acos(std::clamp(rays_h[idx + 2], -1.f, 1.f)), 1.0f, 1e-4f);
        }
        // 1z17. Global-shutter mip Jacobian uses exact double lens_max_angle_d (k1=-0.25, p2=0.02, f=1000,
        // pp=(1024.69970703125, 1024.5), mean_c=(0.47522292, 0, 0.21), scale=1e-5): theta=1.154700528 lies
        // between FP32 ceiling (1.154700518) and exact double ceiling (1.154700538), so mip compensation must
        // stay active (< 0.01) and attenuate alpha below the visibility threshold.
        {
            constexpr uint32_t MW = 2048, MH = 2048;
            auto vm_id = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f,
                                              0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f},
                                             {1, 4, 4}, Device::CUDA);
            auto K_m = Tensor::from_vector({1000.f, 0.f, 1024.69970703125f, 0.f, 1000.f, 1024.5f, 0.f, 0.f, 1.f},
                                           {1, 3, 3}, Device::CUDA);
            auto rad_m = Tensor::from_vector({-0.25f, 0.f, 0.f, 0.f}, {1, 4}, Device::CUDA);
            auto tp_m = Tensor::from_vector({0.f, 0.02f, 0.f, 0.f}, {1, 4}, Device::CUDA);
            auto m_m = Tensor::from_vector({0.47522292f, 0.f, 0.21f}, {1, 3}, Device::CUDA);
            auto q_m = Tensor::from_vector({1.f, 0.f, 0.f, 0.f}, {1, 4}, Device::CUDA);
            auto s_m = Tensor::from_vector({std::log(1e-5f), std::log(1e-5f), std::log(1e-5f)}, {1, 3}, Device::CUDA);
            auto o_m = Tensor::from_vector({std::log(0.9f / 0.1f)}, {1}, Device::CUDA);
            auto rad_out = Tensor::empty({1, 1, 2}, Device::CUDA, DataType::Int32);
            auto m2d_out = Tensor::empty({1, 1, 2}, Device::CUDA, DataType::Float32);
            auto dep_out = Tensor::empty({1, 1}, Device::CUDA, DataType::Float32);
            auto con_out = Tensor::empty({1, 1, 3}, Device::CUDA, DataType::Float32);
            auto comp_out = Tensor::full({1, 1}, 1.f, Device::CUDA, DataType::Float32);
            auto dil_out = Tensor::zeros({1, 1}, Device::CUDA, DataType::Float32);
            gsplat_lfs::projection_ut_3dgs_fused(
                m_m.ptr<float>(), q_m.ptr<float>(), s_m.ptr<float>(), o_m.ptr<float>(),
                vm_id.ptr<float>(), nullptr, K_m.ptr<float>(), 1, 1, MW, MH,
                0.1f, 0.01f, 10000.0f, 0.0f, true, ::THIN_PRISM_FISHEYE, ut_params, ::ShutterType::GLOBAL,
                rad_m.ptr<float>(), nullptr, tp_m.ptr<float>(),
                rad_out.ptr<int32_t>(), m2d_out.ptr<float>(), dep_out.ptr<float>(), con_out.ptr<float>(),
                comp_out.ptr<float>(), dil_out.ptr<float>(), nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto comp_h = comp_out.cpu().to_vector();
            const auto dil_h = dil_out.cpu().to_vector();
            EXPECT_LT(comp_h[0], 0.01f);
            EXPECT_GT(dil_h[0], 1e-7f);
        }
    }

    // 1u. ThinPrismFisheye & Fisheye strictly monotonic near-inflection radial polynomial (-0.3, 0.041, 0, 0):
    // safeguarded bracketed Newton must converge at pixel (980, 640) where raw Newton diverges to -8.19.
    for (const auto fmodel : {::FISHEYE, ::THIN_PRISM_FISHEYE}) {
        double th = 0.84;
        const double target_r = (980.5 - 640.5) / 500.0;
        for (int it = 0; it < 30; ++it) {
            const double t2 = th * th, t4 = t2 * t2;
            const double f = th * (1.0 - 0.3 * t2 + 0.041 * t4) - target_r;
            const double df = 1.0 - 0.9 * t2 + 0.205 * t4;
            th -= f / df;
        }
        run_single_splat_vs_brute(
            fmodel == ::FISHEYE ? "FisheyeNearInflectionMonotonic" : "ThinPrismNearInflectionMonotonic",
            fmodel, 1280, 1280,
            {500.f, 0.f, 640.5f, 0.f, 500.f, 640.5f, 0.f, 0.f, 1.f}, {-0.3f, 0.041f, 0.f, 0.f},
            fmodel == ::THIN_PRISM_FISHEYE ? std::vector<float>{0.f, 0.f, 0.f, 0.f} : std::vector<float>{},
            {static_cast<float>(std::sin(th)), 0.f, static_cast<float>(std::cos(th))}, {1.f, 0.f, 0.f, 0.f},
            {0.002f, 0.002f, 0.002f}, 0.9f,
            980, 640, 0.85f, false);
    }

    // 1q. Fisheye & ThinPrismFisheye tiny nonzero k4=1e-21: Citardauq quadratic avoids root cancellation (fold = 1.5728).
    for (const auto fmodel : {::FISHEYE, ::THIN_PRISM_FISHEYE}) {
        // Solve theta * (1 - 0.05*theta^4 + 0.005*theta^6 + 1e-21*theta^8) = 1.0 (pixel (1624, 1024) at fx=600).
        double th = 1.0;
        for (int it = 0; it < 20; ++it) {
            const double t2 = th * th, t4 = t2 * t2, t6 = t4 * t2, t8 = t4 * t4;
            const double f = th * (1.0 - 0.05 * t4 + 0.005 * t6 + 1e-21 * t8) - 1.0;
            const double df = 1.0 - 0.25 * t4 + 0.035 * t6 + 9e-21 * t8;
            th -= f / df;
        }
        run_single_splat_vs_brute(
            fmodel == ::FISHEYE ? "FisheyeTinyK4FirstRoot" : "ThinPrismTinyK4FirstRoot",
            fmodel, 2048, 2048,
            {600.f, 0.f, 1024.5f, 0.f, 600.f, 1024.5f, 0.f, 0.f, 1.f}, {0.f, -0.05f, 0.005f, 1e-21f},
            fmodel == ::THIN_PRISM_FISHEYE ? std::vector<float>{0.f, 0.f, 0.f, 0.f} : std::vector<float>{},
            {static_cast<float>(std::sin(th)), 0.f, static_cast<float>(std::cos(th))}, {1.f, 0.f, 0.f, 0.f},
            {0.001f, 0.001f, 0.001f}, 0.9f,
            1624, 1024, 0.85f, false);
    }

    // 1e. High-res Equirectangular +-pi seam with nonzero offsets AND mip Jacobian seam continuity.
    {
        auto m_seam = Tensor::from_vector({0.f, 0.f, -2.f, 0.f, 0.f, 2.f}, {2, 3}, Device::CUDA);
        auto q_seam = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f}, {2, 4}, Device::CUDA);
        auto s_seam = Tensor::from_vector(std::vector<float>(6, std::log(0.05f)), {2, 3}, Device::CUDA);
        auto o_seam = Tensor::from_vector({2.2f, 2.2f}, {2}, Device::CUDA);
        auto K_seam = Tensor::from_vector({16384.f, 0.f, 16128.f, 0.f, 8192.f, 3968.f, 0.f, 0.f, 1.f},
                                          {1, 3, 3}, Device::CUDA);
        auto radii = Tensor::empty({1, 2, 2}, Device::CUDA, DataType::Int32);
        auto means2d = Tensor::empty({1, 2, 2}, Device::CUDA, DataType::Float32);
        auto depths = Tensor::empty({1, 2}, Device::CUDA, DataType::Float32);
        auto conics = Tensor::empty({1, 2, 3}, Device::CUDA, DataType::Float32);
        auto comps = Tensor::empty({1, 2}, Device::CUDA, DataType::Float32);
        auto dils = Tensor::empty({1, 2}, Device::CUDA, DataType::Float32);
        gsplat_lfs::projection_ut_3dgs_fused(
            m_seam.ptr<float>(), q_seam.ptr<float>(), s_seam.ptr<float>(), o_seam.ptr<float>(),
            id_vm.ptr<float>(), nullptr, K_seam.ptr<float>(), 2, 1, 256, 256,
            0.1f, 0.01f, 10000.0f, 0.0f, true, ::EQUIRECTANGULAR, ut_params, ::ShutterType::GLOBAL,
            nullptr, nullptr, nullptr,
            radii.ptr<int32_t>(), means2d.ptr<float>(), depths.ptr<float>(), conics.ptr<float>(),
            comps.ptr<float>(), dils.ptr<float>(), nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto d_h = dils.cpu().to_vector();
        EXPECT_TRUE(std::isfinite(d_h[0]) && std::isfinite(d_h[1]));
        EXPECT_GT(d_h[0], 0.f);
        // Splat on +-pi seam must get the exact same mip variance as the symmetric front splat (no wrap spike).
        EXPECT_NEAR(d_h[0], d_h[1], 1e-3f * d_h[1]);
        // Also verify both sides of the seam render cleanly against brute force.
        run_single_splat_vs_brute(
            "EquirectSeamRightTile", ::EQUIRECTANGULAR, 256, 256,
            {16384.f, 0.f, 16128.f, 0.f, 8192.f, 3968.f, 0.f, 0.f, 1.f}, {}, {},
            {0.f, 0.f, -2.f}, {1.f, 0.f, 0.f, 0.f}, {0.05f, 0.05f, 0.05f}, 0.9f,
            255, 128, 0.85f, true);
        run_single_splat_vs_brute(
            "EquirectSeamLeftTile", ::EQUIRECTANGULAR, 256, 256,
            {16384.f, 0.f, 0.f, 0.f, 8192.f, 3968.f, 0.f, 0.f, 1.f}, {}, {},
            {0.f, 0.f, -2.f}, {1.f, 0.f, 0.f, 0.f}, {0.05f, 0.05f, 0.05f}, 0.9f,
            0, 128, 0.85f, true);
    }

    // 2. Rolling shutter with identical start/end poses and nontrivial covariance must NOT treat conics as slabs.
    {
        constexpr uint32_t W = 256, H = 256;
        constexpr uint32_t tw = W / tile_size, th = H / tile_size;
        auto m = Tensor::from_vector({0.f, 0.f, 2.f}, {1, 3}, Device::CUDA);
        auto q = Tensor::from_vector({1.f, 0.f, 0.f, 0.f}, {1, 4}, Device::CUDA);
        auto s = Tensor::from_vector({std::log(0.156f), std::log(0.156f), std::log(0.156f)}, {1, 3}, Device::CUDA);
        auto o = Tensor::from_vector({2.2f}, {1}, Device::CUDA);
        auto sh0 = Tensor::from_vector({1.f, 0.5f, 0.25f}, {1, 1, 3}, Device::CUDA);
        auto K = Tensor::from_vector({128.f, 0.f, 128.f, 0.f, 128.f, 128.f, 0.f, 0.f, 1.f}, {1, 3, 3}, Device::CUDA);

        auto run_shutter = [&](::ShutterType shutter, const float* vm1, bool force_batches) {
            const auto prior = lfs::core::environment::value("LFS_GSPLAT_PAIR_BUDGET");
            struct Guard {
                std::optional<std::string> p;
                ~Guard() { (void)lfs::core::environment::set_value("LFS_GSPLAT_PAIR_BUDGET", p.value_or("")); }
            } guard{prior};
            EXPECT_TRUE(gsplat_lfs::release_intersect_thread_local_cache());
            EXPECT_TRUE(lfs::core::environment::set_value("LFS_GSPLAT_PAIR_BUDGET", force_batches ? "1" : ""));

            const auto view = lfs::test::render_gsplat_view({
                .means = m.ptr<float>(),
                .quats = q.ptr<float>(),
                .scales = s.ptr<float>(),
                .opacities = o.ptr<float>(),
                .sh0 = sh0.ptr<float>(),
                .viewmat = id_vm.ptr<float>(),
                .viewmat_end = vm1,
                .K = K.ptr<float>(),
                .shutter = shutter,
                .N = 1,
                .width = W,
                .height = H,
                .tile_size = tile_size,
            });
            EXPECT_EQ(view.batches.empty(), !force_batches);

            auto v_means = Tensor::zeros({1, 3}, Device::CUDA);
            auto v_quats = Tensor::zeros({1, 4}, Device::CUDA);
            auto v_scales = Tensor::zeros({1, 3}, Device::CUDA);
            auto v_opac = Tensor::zeros({1}, Device::CUDA);
            auto v_sh = Tensor::zeros({1, 1, 3}, Device::CUDA);
            auto v_rc = Tensor::full({1, 3, H, W}, 0.25f, Device::CUDA);
            auto v_ra = Tensor::full({1, H, W, 1}, 0.5f, Device::CUDA);
            gsplat_lfs::rasterize_from_world_with_sh_bwd({.view = {.means = m.ptr<float>(), .quats = q.ptr<float>(), .scales = s.ptr<float>(), .colors = view.colors.ptr<float>(), .opacities = o.ptr<float>(), .N = 1, .n_isects = static_cast<uint32_t>(view.n_sort), .image_width = W, .image_height = H, .tile_size = tile_size, .viewmats0 = id_vm.ptr<float>(), .viewmats1 = vm1, .Ks = K.ptr<float>(), .rs_type = shutter, .tile_offsets = view.tile_offsets.ptr<int32_t>(), .flatten_ids = view.flatten_ids, .means2d = view.means2d.ptr<float>(), .radii = view.radii.ptr<int32_t>()}, .grads = {.render_alphas = view.alpha.ptr<float>(), .last_ids = view.last_ids.ptr<int32_t>(), .v_render_colors = v_rc.ptr<float>(), .v_render_alphas = v_ra.ptr<float>(), .v_means = v_means.ptr<float>(), .v_quats = v_quats.ptr<float>(), .v_scales = v_scales.ptr<float>(), .v_opacities = v_opac.ptr<float>()}, .sh0 = sh0.ptr<float>(), .v_sh_coeffs = v_sh.ptr<float>(), .batches = view.batches, .tiles_per_gauss = const_cast<int32_t*>(view.tiles_per_gauss.ptr<int32_t>()), .depths = view.depths.ptr<float>(), .slabs = view.conics.ptr<float>()});
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return std::tuple{view.alpha.cpu().to_vector(), v_means.cpu().to_vector(), v_opac.cpu().to_vector()};
        };

        const auto [a_global, gm_global, go_global] = run_shutter(::ShutterType::GLOBAL, nullptr, false);
        const auto [a_rs, gm_rs, go_rs] = run_shutter(::ShutterType::ROLLING_TOP_TO_BOTTOM, id_vm.ptr<float>(), false);
        const auto [a_rs_batched, gm_rs_batched, go_rs_batched] =
            run_shutter(::ShutterType::ROLLING_TOP_TO_BOTTOM, id_vm.ptr<float>(), true);
        EXPECT_GT(a_rs[128 * W + 128], 0.85f);
        EXPECT_NEAR(a_rs[128 * W + 128], a_global[128 * W + 128], 1e-5f);
        EXPECT_GT(std::fabs(go_rs[0]), 1e-2f);
        EXPECT_NEAR(go_rs[0], go_global[0], 1e-2f * std::fabs(go_global[0]) + 1e-4f);
        EXPECT_EQ(a_rs, a_rs_batched);
        EXPECT_NEAR(go_rs[0], go_rs_batched[0], 1e-5f * std::max(1.f, std::fabs(go_rs[0])));
        for (int k = 0; k < 3; ++k) {
            EXPECT_TRUE(std::isfinite(gm_rs[k]) && std::isfinite(gm_rs_batched[k]));
            EXPECT_NEAR(gm_rs[k], gm_rs_batched[k], 5e-4f + 1e-4f * std::fabs(gm_rs[k]));
        }

        // Moving-camera rolling shutter (viewmats1 translated along X): verify valid render, gradients, and batch parity.
        auto moved_vm = Tensor::from_vector({1.f, 0.f, 0.f, 0.25f, 0.f, 1.f, 0.f, 0.f,
                                             0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f},
                                            {1, 4, 4}, Device::CUDA);
        const auto [a_mv, gm_mv, go_mv] = run_shutter(::ShutterType::ROLLING_TOP_TO_BOTTOM, moved_vm.ptr<float>(), false);
        const auto [a_mv_b, gm_mv_b, go_mv_b] = run_shutter(::ShutterType::ROLLING_TOP_TO_BOTTOM, moved_vm.ptr<float>(), true);
        EXPECT_GT(a_mv[128 * W + 136], 0.5f);
        EXPECT_EQ(a_mv, a_mv_b);
        EXPECT_GT(std::fabs(go_mv[0]), 1e-2f);
        EXPECT_NEAR(go_mv[0], go_mv_b[0], 1e-4f * std::fabs(go_mv[0]) + 1e-4f);
        for (int k = 0; k < 3; ++k) {
            EXPECT_TRUE(std::isfinite(gm_mv[k]) && std::isfinite(gm_mv_b[k]));
            EXPECT_NEAR(gm_mv[k], gm_mv_b[k], 5e-4f + 1e-4f * std::fabs(gm_mv[k]));
        }

        // 2b. Equirectangular ROLLING_BOTTOM_TO_TOP shutter direction parity between projection and rasterizer.
        {
            constexpr uint32_t EW = 512, EH = 256;
            constexpr uint32_t etw = EW / tile_size, eth = EH / tile_size;
            auto em = Tensor::from_vector({-0.22318728f, 1.49011557f, 1.33397473f}, {1, 3}, Device::CUDA);
            auto eq = Tensor::from_vector({1.f, 0.f, 0.f, 0.f}, {1, 4}, Device::CUDA);
            auto es = Tensor::from_vector({std::log(0.01f), std::log(0.01f), std::log(0.01f)}, {1, 3}, Device::CUDA);
            auto eo = Tensor::from_vector({std::log(0.9f / 0.1f)}, {1}, Device::CUDA);
            auto ec = Tensor::from_vector({0.8f, 0.4f, 0.2f}, {1, 1, 3}, Device::CUDA);
            auto eK = Tensor::from_vector({static_cast<float>(EW), 0.f, 0.f, 0.f, static_cast<float>(EH), 0.f,
                                           0.f, 0.f, 1.f},
                                          {1, 3, 3}, Device::CUDA);
            auto evm1 = Tensor::from_vector({1.f, 0.f, 0.f, 1.f, 0.f, 1.f, 0.f, 0.f,
                                             0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f},
                                            {1, 4, 4}, Device::CUDA);
            auto eradii = Tensor::empty({1, 1, 2}, Device::CUDA, DataType::Int32);
            auto em2d = Tensor::empty({1, 1, 2}, Device::CUDA, DataType::Float32);
            auto edep = Tensor::empty({1, 1}, Device::CUDA, DataType::Float32);
            auto econ = Tensor::empty({1, 1, 3}, Device::CUDA, DataType::Float32);
            auto etpg = Tensor::empty({1, 1}, Device::CUDA, DataType::Int32);
            auto eoff = Tensor::empty({etw * eth + 1}, Device::CUDA, DataType::Int32);
            auto erc = Tensor::zeros({1, 3, EH, EW}, Device::CUDA);
            auto era = Tensor::zeros({1, EH, EW, 1}, Device::CUDA);
            auto elid = Tensor::zeros({1, EH, EW}, Device::CUDA, DataType::Int32);
            gsplat_lfs::projection_ut_3dgs_fused(
                em.ptr<float>(), eq.ptr<float>(), es.ptr<float>(), eo.ptr<float>(),
                id_vm.ptr<float>(), evm1.ptr<float>(), eK.ptr<float>(), 1, 1, EW, EH,
                0.3f, 0.01f, 10000.0f, 0.0f, false, ::EQUIRECTANGULAR, ut_params,
                ::ShutterType::ROLLING_BOTTOM_TO_TOP, nullptr, nullptr, nullptr,
                eradii.ptr<int32_t>(), em2d.ptr<float>(), edep.ptr<float>(), econ.ptr<float>(),
                nullptr, nullptr, nullptr);
            const auto eisect = gsplat_lfs::intersect_tile(em2d.ptr<float>(), eradii.ptr<int32_t>(), edep.ptr<float>(), 1, tile_size, etw, eth, etpg.ptr<int32_t>(), eoff.ptr<int32_t>());
            gsplat_lfs::launch_rasterize_fwd({.means = em.ptr<float>(), .quats = eq.ptr<float>(), .scales = es.ptr<float>(), .colors = ec.ptr<float>(), .opacities = eo.ptr<float>(), .N = 1, .n_isects = static_cast<uint32_t>(eisect.n_isects), .image_width = EW, .image_height = EH, .tile_size = tile_size, .viewmats0 = id_vm.ptr<float>(), .viewmats1 = evm1.ptr<float>(), .Ks = eK.ptr<float>(), .camera_model = ::EQUIRECTANGULAR, .rs_type = ::ShutterType::ROLLING_BOTTOM_TO_TOP, .tile_offsets = eoff.ptr<int32_t>(), .flatten_ids = eisect.flatten_ids}, 3, {erc.ptr<float>(), era.ptr<float>(), elid.ptr<int32_t>()});
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto ea_h = era.cpu().to_vector();
            EXPECT_GT(ea_h[196 * EW + 256], 0.85f);
        }
    }

    // 3. Full-image vs cropped rendering with mip enabled must agree identically (pinhole AND fisheye).
    {
        auto render_mip = [&](::CameraModelType model, const std::vector<float>& rad_h,
                              const std::vector<float>& mean_h, const std::vector<float>& scale_h,
                              uint32_t W, uint32_t H, float f, float cx, float cy) {
            const uint32_t tw = (W + tile_size - 1) / tile_size;
            const uint32_t th = (H + tile_size - 1) / tile_size;
            auto m = Tensor::from_vector(mean_h, {1, 3}, Device::CUDA);
            auto q = Tensor::from_vector({1.f, 0.f, 0.f, 0.f}, {1, 4}, Device::CUDA);
            auto s = Tensor::from_vector({std::log(scale_h[0]), std::log(scale_h[1]), std::log(scale_h[2])}, {1, 3}, Device::CUDA);
            auto o = Tensor::from_vector({std::log(0.9f / 0.1f)}, {1}, Device::CUDA);
            auto c = Tensor::from_vector({0.9f, 0.6f, 0.3f}, {1, 1, 3}, Device::CUDA);
            auto K = Tensor::from_vector({f, 0.f, cx, 0.f, f, cy, 0.f, 0.f, 1.f}, {1, 3, 3}, Device::CUDA);
            Tensor rad_t;
            const float* rad_p = nullptr;
            if (!rad_h.empty()) {
                rad_t = Tensor::from_vector(rad_h, {1, rad_h.size()}, Device::CUDA);
                rad_p = rad_t.ptr<float>();
            }
            auto radii = Tensor::empty({1, 1, 2}, Device::CUDA, DataType::Int32);
            auto means2d = Tensor::empty({1, 1, 2}, Device::CUDA, DataType::Float32);
            auto depths = Tensor::empty({1, 1}, Device::CUDA, DataType::Float32);
            auto conics = Tensor::empty({1, 1, 3}, Device::CUDA, DataType::Float32);
            auto comps = Tensor::ones({1, 1}, Device::CUDA);
            auto dils = Tensor::zeros({1, 1}, Device::CUDA);
            auto tpg = Tensor::empty({1, 1}, Device::CUDA, DataType::Int32);
            auto offs = Tensor::empty({tw * th + 1}, Device::CUDA, DataType::Int32);
            auto renders = Tensor::zeros({1, 3, H, W}, Device::CUDA);
            auto alphas = Tensor::zeros({1, H, W, 1}, Device::CUDA);
            auto last_ids = Tensor::zeros({1, H, W}, Device::CUDA, DataType::Int32);
            gsplat_lfs::projection_ut_3dgs_fused(
                m.ptr<float>(), q.ptr<float>(), s.ptr<float>(), o.ptr<float>(),
                id_vm.ptr<float>(), nullptr, K.ptr<float>(), 1, 1, W, H,
                0.1f, 0.01f, 10000.0f, 0.0f, true, model, ut_params, ::ShutterType::GLOBAL,
                rad_p, nullptr, nullptr,
                radii.ptr<int32_t>(), means2d.ptr<float>(), depths.ptr<float>(), conics.ptr<float>(),
                comps.ptr<float>(), dils.ptr<float>(), nullptr);
            const auto isect = gsplat_lfs::intersect_tile(means2d.ptr<float>(), radii.ptr<int32_t>(), depths.ptr<float>(), 1, tile_size, tw, th, tpg.ptr<int32_t>(), offs.ptr<int32_t>(), nullptr, {}, conics.ptr<float>());
            gsplat_lfs::launch_rasterize_fwd({.means = m.ptr<float>(), .quats = q.ptr<float>(), .scales = s.ptr<float>(), .colors = c.ptr<float>(), .opacities = o.ptr<float>(), .compensations = comps.ptr<float>(), .dilations = dils.ptr<float>(), .N = 1, .n_isects = static_cast<uint32_t>(isect.n_isects), .image_width = W, .image_height = H, .tile_size = tile_size, .viewmats0 = id_vm.ptr<float>(), .Ks = K.ptr<float>(), .camera_model = model, .radial_coeffs = rad_p, .tile_offsets = offs.ptr<int32_t>(), .flatten_ids = isect.flatten_ids}, 3, {renders.ptr<float>(), alphas.ptr<float>(), last_ids.ptr<int32_t>()});
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return alphas.cpu().to_vector();
        };

        // 3a. Pinhole crop parity.
        const auto full_a = render_mip(::PINHOLE, {}, {0.f, 0.f, 1.f}, {0.25f, 0.001f, 0.001f}, 256, 128, 128.f, 128.5f, 64.5f);
        const auto crop_a = render_mip(::PINHOLE, {}, {0.f, 0.f, 1.f}, {0.25f, 0.001f, 0.001f}, 96, 128, 128.f, 128.5f - 160.f, 64.5f);
        EXPECT_NEAR(full_a[64 * 256 + 160], crop_a[64 * 96 + 0], 1e-5f);
        EXPECT_LT(crop_a[64 * 96 + 0], 0.35f);

        // 3b. Fisheye & ThinPrismFisheye mip-Jacobian crop parity within the GUT lens domain
        // (splat center at theta=1.455 > crop diagonal max_angle=1.4539 still gets identical mip dilation).
        for (const auto fmodel : {::FISHEYE, ::THIN_PRISM_FISHEYE}) {
            const float th_f = 1.455f;
            const auto fish_full = render_mip(fmodel, {-0.05f, 0.f, 0.f, 0.f},
                                              {std::sin(th_f), 0.f, std::cos(th_f)}, {0.002f, 0.002f, 0.002f},
                                              512, 512, 160.f, 256.5f, 256.5f);
            const auto fish_crop = render_mip(fmodel, {-0.05f, 0.f, 0.f, 0.f},
                                              {std::sin(th_f), 0.f, std::cos(th_f)}, {0.002f, 0.002f, 0.002f},
                                              224, 128, 160.f, 256.5f - 256.f, 256.5f - 192.f);
            EXPECT_NEAR(fish_full[256 * 512 + 464], fish_crop[64 * 224 + 208], 1e-4f);
            EXPECT_GT(fish_crop[64 * 224 + 208], 0.35f);
            EXPECT_LT(fish_crop[64 * 224 + 208], 0.50f);
        }
    }

    // 4. Forced 1-tile and 1-row batched replay with strongly diagonal splats matches unbatched identically.
    {
        constexpr uint32_t N = 32, W = 160, H = 128;
        constexpr uint32_t tw = W / tile_size, th = H / tile_size;
        std::vector<float> mh(N * 3), qh(N * 4), sh(N * 3), oh(N, 2.5f);
        const float half_a = 0.5f * (45.f * 3.14159265f / 180.f);
        for (uint32_t i = 0; i < N; ++i) {
            mh[3 * i + 0] = -0.3f + 0.6f * (static_cast<float>(i % 8) / 7.f);
            mh[3 * i + 1] = -0.25f + 0.5f * (static_cast<float>(i / 8) / 3.f);
            mh[3 * i + 2] = 2.0f + 0.05f * static_cast<float>(i);
            const float sign = (i % 2 == 0) ? 1.f : -1.f;
            qh[4 * i + 0] = std::cos(half_a);
            qh[4 * i + 1] = 0.f;
            qh[4 * i + 2] = 0.f;
            qh[4 * i + 3] = sign * std::sin(half_a);
            sh[3 * i + 0] = std::log(0.75f);
            sh[3 * i + 1] = std::log(0.025f);
            sh[3 * i + 2] = std::log(0.025f);
        }
        auto means = Tensor::from_vector(mh, {N, 3}, Device::CUDA);
        auto quats = Tensor::from_vector(qh, {N, 4}, Device::CUDA);
        auto scales = Tensor::from_vector(sh, {N, 3}, Device::CUDA);
        auto opac = Tensor::from_vector(oh, {N}, Device::CUDA);
        auto K = Tensor::from_vector({120.f, 0.f, W * 0.5f, 0.f, 120.f, H * 0.5f, 0.f, 0.f, 1.f},
                                     {1, 3, 3}, Device::CUDA);
        auto radii = Tensor::empty({1, N, 2}, Device::CUDA, DataType::Int32);
        auto means2d = Tensor::empty({1, N, 2}, Device::CUDA, DataType::Float32);
        auto depths = Tensor::empty({1, N}, Device::CUDA, DataType::Float32);
        auto conics = Tensor::empty({1, N, 3}, Device::CUDA, DataType::Float32);
        auto counts = Tensor::empty({N}, Device::CUDA, DataType::Int32);
        auto offsets = Tensor::empty({tw * th + 1}, Device::CUDA, DataType::Int32);

        gsplat_lfs::projection_ut_3dgs_fused(
            means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(), opac.ptr<float>(),
            id_vm.ptr<float>(), nullptr, K.ptr<float>(), N, 1, W, H,
            0.3f, 0.01f, 10000.0f, 0.0f, false, ::PINHOLE, ut_params, ::ShutterType::GLOBAL,
            nullptr, nullptr, nullptr,
            radii.ptr<int32_t>(), means2d.ptr<float>(), depths.ptr<float>(), conics.ptr<float>(),
            nullptr, nullptr, nullptr);

        const auto full_box = gsplat_lfs::intersect_tile(means2d.ptr<float>(), radii.ptr<int32_t>(), depths.ptr<float>(), N, tile_size, tw, th, counts.ptr<int32_t>(), offsets.ptr<int32_t>());
        const auto full_slab = gsplat_lfs::intersect_tile(means2d.ptr<float>(), radii.ptr<int32_t>(), depths.ptr<float>(), N, tile_size, tw, th, counts.ptr<int32_t>(), offsets.ptr<int32_t>(), nullptr, {}, conics.ptr<float>());
        ASSERT_LT(full_slab.n_isects, full_box.n_isects);

        const auto full_pairs = read_tile_pairs(full_slab, offsets);
        const auto depths_cpu = depths.cpu();
        const float* const depth_of = depths_cpu.ptr<float>();
        EXPECT_TRUE(std::is_sorted(full_pairs.begin(), full_pairs.end(), [&](const auto& a, const auto& b) {
            return std::tuple(a.first, depth_of[a.second], a.second) < std::tuple(b.first, depth_of[b.second], b.second);
        })) << "pairs must be ordered by tile, depth, primitive";
        std::vector<int32_t> full_counts(N);
        ASSERT_EQ(cudaMemcpy(full_counts.data(), counts.ptr<int32_t>(), N * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);

        // Verify both 1-row batches AND 1-tile batches produce identical candidates and per-splat counts.
        for (const uint32_t step : {tw, 1u}) {
            std::vector<int32_t> sum_counts(N, 0);
            int64_t sum_isects = 0;
            for (uint32_t begin = 0; begin < tw * th; begin += step) {
                const uint32_t end = std::min(tw * th, begin + step);
                const auto b = gsplat_lfs::intersect_tile(means2d.ptr<float>(), radii.ptr<int32_t>(), depths.ptr<float>(), N, tile_size, tw, th, counts.ptr<int32_t>(), offsets.ptr<int32_t>(), nullptr, {begin, end}, conics.ptr<float>());
                EXPECT_EQ(read_tile_pairs(b, offsets), pairs_in_tiles(full_pairs, begin, end))
                    << "step=" << step << " begin=" << begin;
                std::vector<int32_t> bcounts(N);
                ASSERT_EQ(cudaMemcpy(bcounts.data(), counts.ptr<int32_t>(), N * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
                for (uint32_t g = 0; g < N; ++g)
                    sum_counts[g] += bcounts[g];
                sum_isects += b.n_isects;
            }
            EXPECT_EQ(sum_counts, full_counts) << "step=" << step;
            EXPECT_EQ(sum_isects, full_slab.n_isects) << "step=" << step;
        }
    }

    // 5. Invisible rear-facing fisheye splats (tiny, large sphere scale=0.373, Z-cigar, and pancake) must cull with share == 0.
    {
        constexpr size_t W = 256, H = 256;
        auto R = Tensor::eye(3, Device::CUDA);
        auto T = Tensor::zeros({3}, Device::CUDA);
        const std::vector<std::array<float, 3>> rear_scales = {
            {0.01f, 0.01f, 0.01f},
            {0.373f, 0.373f, 0.373f},
            {0.01f, 0.01f, 0.5f},
            {0.45f, 0.45f, 0.01f},
        };
        for (const auto cam_type : {lfs::core::CameraModelType::FISHEYE, lfs::core::CameraModelType::THIN_PRISM_FISHEYE}) {
            Camera cam(R, T, 75.f, 75.f, W * 0.5f, H * 0.5f,
                       Tensor::zeros({4}, Device::CPU), Tensor::zeros({4}, Device::CPU),
                       cam_type, "rear_fisheye", "", {}, W, H, 0);
            for (const auto& sc : rear_scales) {
                auto means = Tensor::from_vector({0.f, 0.f, -2.f}, {1, 3}, Device::CUDA);
                auto sh0 = Tensor::full({1, 1, 3}, 0.5f, Device::CUDA);
                auto shN = Tensor::zeros({1, 0, 3}, Device::CUDA);
                auto scales = Tensor::from_vector({std::log(sc[0]), std::log(sc[1]), std::log(sc[2])}, {1, 3}, Device::CUDA);
                auto rots = Tensor::from_vector({1.f, 0.f, 0.f, 0.f}, {1, 4}, Device::CUDA);
                auto opac = Tensor::full({1}, std::log(0.9f / 0.1f), Device::CUDA);
                SplatData splat(0, means, sh0, shN, scales, rots, opac, 1.f);
                splat._max_screen_share = Tensor::zeros({1}, Device::CUDA);
                AdamConfig cfg;
                cfg.initial_capacity = 1;
                AdamOptimizer opt(splat, cfg);
                opt.allocate_gradients(1);
                opt.set_collect_projected_screen_share(true);
                opt.zero_grad(0);
                auto bg = Tensor::zeros({3}, Device::CUDA);
                auto fwd = gsplat_rasterize_forward(cam, splat, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
                ASSERT_TRUE(fwd.has_value());
                EXPECT_EQ(fwd->second.n_isects, 0);
                gsplat_rasterize_backward(fwd->second, Tensor::full({3, H, W}, 0.1f, Device::CUDA),
                                          Tensor::zeros({1, H, W}, Device::CUDA), splat, opt);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                EXPECT_FLOAT_EQ(splat._max_screen_share.cpu().to_vector()[0], 0.0f);
            }
        }
    }

    // 6. Extreme negative log-scales (uniform -45/-100 AND anisotropic (-45, log(0.2), log(0.2)) on principal ray)
    // and degenerate quats must produce zero NaNs in forward AND both backward kernels.
    {
        constexpr size_t W = 64, H = 64;
        auto R = Tensor::eye(3, Device::CUDA);
        auto T = Tensor::zeros({3}, Device::CUDA);
        // Half-integer principal point (32.5, 32.5) puts pixel (32, 32) exactly on the principal ray.
        Camera cam(R, T, 64.f, 64.f, 32.5f, 32.5f,
                   Tensor(), Tensor(), lfs::core::CameraModelType::PINHOLE, "nan_safety", "", {}, W, H, 0);
        auto means = Tensor::from_vector({
                                             0.f,
                                             0.f,
                                             2.f, // normal visible splat
                                             0.f,
                                             0.f,
                                             2.f, // uniform log_scale = -45
                                             0.f,
                                             0.f,
                                             2.f, // uniform log_scale = -100 (s underflows to 0)
                                             0.f,
                                             0.f,
                                             2.f, // anisotropic (-45, log(0.2), log(0.2)) hitting principal ray
                                             0.f,
                                             0.f,
                                             2.f, // zero quaternion
                                         },
                                         {5, 3}, Device::CUDA);
        auto scales = Tensor::from_vector({std::log(0.2f), std::log(0.2f), std::log(0.2f),
                                           -45.f, -45.f, -45.f,
                                           -100.f, -100.f, -100.f,
                                           -45.f, std::log(0.2f), std::log(0.2f),
                                           std::log(0.2f), std::log(0.2f), std::log(0.2f)},
                                          {5, 3}, Device::CUDA);
        auto rots = Tensor::from_vector({1.f, 0.f, 0.f, 0.f,
                                         1.f, 0.f, 0.f, 0.f,
                                         1.f, 0.f, 0.f, 0.f,
                                         1.f, 0.f, 0.f, 0.f,
                                         0.f, 0.f, 0.f, 0.f},
                                        {5, 4}, Device::CUDA);
        auto sh0 = Tensor::full({5, 1, 3}, 0.5f, Device::CUDA);
        auto shN = Tensor::zeros({5, 0, 3}, Device::CUDA);
        auto opac = Tensor::full({5}, 2.0f, Device::CUDA);
        SplatData splat(0, means, sh0, shN, scales, rots, opac, 1.f);
        auto bg = Tensor::zeros({3}, Device::CUDA);
        AdamConfig cfg;
        cfg.initial_capacity = 5;
        AdamOptimizer opt(splat, cfg);
        opt.allocate_gradients(5);

        for (const auto mode : {GsplatRenderMode::RGB, GsplatRenderMode::RGB_D}) {
            opt.zero_grad(0);
            auto fwd = gsplat_rasterize_forward(cam, splat, bg, 0, 0, 0, 0, 1.f, false, mode, true);
            ASSERT_TRUE(fwd.has_value());
            for (float v : fwd->first.image.cpu().to_vector())
                ASSERT_TRUE(std::isfinite(v));
            for (float v : fwd->first.alpha.cpu().to_vector())
                ASSERT_TRUE(std::isfinite(v));
            Tensor gd = (mode == GsplatRenderMode::RGB_D) ? Tensor::full({H, W}, 0.1f, Device::CUDA) : Tensor{};
            gsplat_rasterize_backward(fwd->second, Tensor::full({3, H, W}, 0.1f, Device::CUDA),
                                      Tensor::full({1, H, W}, 0.1f, Device::CUDA), splat, opt, {}, {}, {}, gd);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            for (auto param : {ParamType::Means, ParamType::Scaling, ParamType::Rotation, ParamType::Opacity, ParamType::Sh0}) {
                for (float v : opt.get_grad(param).cpu().to_vector())
                    ASSERT_TRUE(std::isfinite(v));
            }
        }

        // 6b. Isolated uniform log_scale = -45 on exact principal ray must remain visible (no safe_normalize overflow).
        {
            auto m1 = Tensor::from_vector({0.f, 0.f, 2.f}, {1, 3}, Device::CUDA);
            auto s1 = Tensor::from_vector({-45.f, -45.f, -45.f}, {1, 3}, Device::CUDA);
            auto q1 = Tensor::from_vector({1.f, 0.f, 0.f, 0.f}, {1, 4}, Device::CUDA);
            auto sh1 = Tensor::full({1, 1, 3}, 0.5f, Device::CUDA);
            auto shn1 = Tensor::zeros({1, 0, 3}, Device::CUDA);
            auto op1 = Tensor::full({1}, std::log(0.9f / 0.1f), Device::CUDA);
            SplatData sp1(0, m1, sh1, shn1, s1, q1, op1, 1.f);
            AdamConfig cfg1;
            cfg1.initial_capacity = 1;
            AdamOptimizer opt1(sp1, cfg1);
            opt1.allocate_gradients(1);
            opt1.zero_grad(0);
            auto fwd1 = gsplat_rasterize_forward(cam, sp1, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, false);
            ASSERT_TRUE(fwd1.has_value());
            const auto a1 = fwd1->first.alpha.cpu().to_vector();
            EXPECT_NEAR(a1[32 * W + 32], 0.9f, 1e-4f);
            gsplat_rasterize_backward(fwd1->second, Tensor::zeros({3, H, W}, Device::CUDA),
                                      Tensor::full({1, H, W}, 1.f, Device::CUDA), sp1, opt1);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            for (auto param : {ParamType::Means, ParamType::Scaling, ParamType::Rotation, ParamType::Opacity, ParamType::Sh0}) {
                for (float v : opt1.get_grad(param).cpu().to_vector())
                    ASSERT_TRUE(std::isfinite(v));
            }
        }

        // 6c. Isolated extreme anisotropic log_scale = (-87, log(10), log(0.2)) with |quat| = 2:
        // finite v_R (~2e38) must not overflow quat_to_rotmat_vjp into inf * 0 = NaN.
        {
            const float sx = std::exp(-87.f);
            auto m2 = Tensor::from_vector({sx, 10.f, 2.f}, {1, 3}, Device::CUDA);
            auto s2 = Tensor::from_vector({-87.f, std::log(10.f), std::log(0.2f)}, {1, 3}, Device::CUDA);
            auto q2 = Tensor::from_vector({2.f, 0.f, 0.f, 0.f}, {1, 4}, Device::CUDA);
            auto sh2 = Tensor::full({1, 1, 3}, 0.5f, Device::CUDA);
            auto shn2 = Tensor::zeros({1, 0, 3}, Device::CUDA);
            auto op2 = Tensor::full({1}, std::log(0.9f / 0.1f), Device::CUDA);
            SplatData sp2(0, m2, sh2, shn2, s2, q2, op2, 1.f);
            AdamConfig cfg2;
            cfg2.initial_capacity = 1;
            AdamOptimizer opt2(sp2, cfg2);
            opt2.allocate_gradients(1);
            std::vector<float> va_h(H * W, 0.0f);
            va_h[32 * W + 32] = 1.0f;
            auto va2 = Tensor::from_vector(va_h, {1, H, W}, Device::CUDA);
            for (const auto mode : {GsplatRenderMode::RGB, GsplatRenderMode::RGB_D}) {
                opt2.zero_grad(0);
                auto fwd2 = gsplat_rasterize_forward(cam, sp2, bg, 0, 0, 0, 0, 1.f, false, mode, false);
                ASSERT_TRUE(fwd2.has_value());
                const auto a2 = fwd2->first.alpha.cpu().to_vector();
                EXPECT_NEAR(a2[32 * W + 32], 0.331091f, 1e-3f);
                Tensor gd2 = (mode == GsplatRenderMode::RGB_D) ? Tensor::zeros({H, W}, Device::CUDA) : Tensor{};
                gsplat_rasterize_backward(fwd2->second, Tensor::zeros({3, H, W}, Device::CUDA),
                                          va2, sp2, opt2, {}, {}, {}, gd2);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                for (auto param : {ParamType::Means, ParamType::Scaling, ParamType::Rotation, ParamType::Opacity, ParamType::Sh0}) {
                    for (float v : opt2.get_grad(param).cpu().to_vector())
                        ASSERT_TRUE(std::isfinite(v));
                }
                const auto gq2 = opt2.get_grad(ParamType::Rotation).cpu().to_vector();
                EXPECT_GT(std::fabs(gq2[3]), 1e37f);
            }
        }

        // 6d. Extreme anisotropic log_scale = (-87, log(20), log(0.2)) with |quat| = 4:
        // unscaled v_R (~4.02e38) overflows fp32, but raw quaternion grad (~2.01e38) is finite and must be preserved.
        {
            const float sx = std::exp(-87.f);
            auto m3 = Tensor::from_vector({sx, 20.f, 2.f}, {1, 3}, Device::CUDA);
            auto s3 = Tensor::from_vector({-87.f, std::log(20.f), std::log(0.2f)}, {1, 3}, Device::CUDA);
            auto q3 = Tensor::from_vector({4.f, 0.f, 0.f, 0.f}, {1, 4}, Device::CUDA);
            auto sh3 = Tensor::full({1, 1, 3}, 0.5f, Device::CUDA);
            auto shn3 = Tensor::zeros({1, 0, 3}, Device::CUDA);
            auto op3 = Tensor::full({1}, std::log(0.9f / 0.1f), Device::CUDA);
            SplatData sp3(0, m3, sh3, shn3, s3, q3, op3, 1.f);
            AdamConfig cfg3;
            cfg3.initial_capacity = 1;
            AdamOptimizer opt3(sp3, cfg3);
            opt3.allocate_gradients(1);
            std::vector<float> va_h(H * W, 0.0f);
            va_h[32 * W + 32] = 1.0f;
            auto va3 = Tensor::from_vector(va_h, {1, H, W}, Device::CUDA);
            for (const auto mode : {GsplatRenderMode::RGB, GsplatRenderMode::RGB_D}) {
                opt3.zero_grad(0);
                auto fwd3 = gsplat_rasterize_forward(cam, sp3, bg, 0, 0, 0, 0, 1.f, false, mode, false);
                ASSERT_TRUE(fwd3.has_value());
                const auto a3 = fwd3->first.alpha.cpu().to_vector();
                EXPECT_NEAR(a3[32 * W + 32], 0.331091f, 1e-3f);
                Tensor gd3 = (mode == GsplatRenderMode::RGB_D) ? Tensor::zeros({H, W}, Device::CUDA) : Tensor{};
                gsplat_rasterize_backward(fwd3->second, Tensor::zeros({3, H, W}, Device::CUDA),
                                          va3, sp3, opt3, {}, {}, {}, gd3);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                for (auto param : {ParamType::Means, ParamType::Scaling, ParamType::Rotation, ParamType::Opacity, ParamType::Sh0}) {
                    for (float v : opt3.get_grad(param).cpu().to_vector())
                        ASSERT_TRUE(std::isfinite(v));
                }
                const auto gq3 = opt3.get_grad(ParamType::Rotation).cpu().to_vector();
                EXPECT_GT(std::fabs(gq3[3]), 1.5e38f);
            }

            // 6e. Off-axis impulse at (32, 48) with extreme scale ratio (-87, log(20), log(0.2)):
            // smaller Y/Z column gradient gq[1] (~-0.04032) must not flush to zero under FTZ alongside gq[3] (~-2.01e38).
            std::vector<float> va_off_h(H * W, 0.0f);
            va_off_h[48 * W + 32] = 1.0f;
            auto va_off = Tensor::from_vector(va_off_h, {1, H, W}, Device::CUDA);
            for (const auto mode : {GsplatRenderMode::RGB, GsplatRenderMode::RGB_D}) {
                opt3.zero_grad(0);
                auto fwd3 = gsplat_rasterize_forward(cam, sp3, bg, 0, 0, 0, 0, 1.f, false, mode, false);
                ASSERT_TRUE(fwd3.has_value());
                Tensor gd3 = (mode == GsplatRenderMode::RGB_D) ? Tensor::zeros({H, W}, Device::CUDA) : Tensor{};
                gsplat_rasterize_backward(fwd3->second, Tensor::zeros({3, H, W}, Device::CUDA),
                                          va_off, sp3, opt3, {}, {}, {}, gd3);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                for (auto param : {ParamType::Means, ParamType::Scaling, ParamType::Rotation, ParamType::Opacity, ParamType::Sh0}) {
                    for (float v : opt3.get_grad(param).cpu().to_vector())
                        ASSERT_TRUE(std::isfinite(v));
                }
                const auto gq3 = opt3.get_grad(ParamType::Rotation).cpu().to_vector();
                EXPECT_GT(std::fabs(gq3[3]), 1.5e38f);
                EXPECT_NEAR(gq3[1], -0.04032193f, 2e-3f);
            }

            // 6f. High-spread double-precision VJP branch (e_max_s - e_min_s > 32) with subnormal and
            // mixed normal+subnormal quaternions under --use_fast_math (must avoid cvt.ftz.f64.f32 flush).
            {
                const float sx_hi = std::exp(-24.f);
                auto m_hi = Tensor::from_vector({sx_hi, 20.f, 2.f}, {1, 3}, Device::CUDA);
                auto s_hi = Tensor::from_vector({-24.f, std::log(20.f), std::log(0.2f)}, {1, 3}, Device::CUDA);
                auto run_bwd_q = [&](const Tensor& mt, const std::vector<float>& qv, const float va_val) {
                    auto qt = Tensor::from_vector(qv, {1, 4}, Device::CUDA);
                    SplatData sp_q(0, mt, sh3, shn3, s_hi, qt, op3, 1.f);
                    AdamConfig cfg_q;
                    cfg_q.initial_capacity = 1;
                    AdamOptimizer opt_q(sp_q, cfg_q);
                    opt_q.allocate_gradients(1);
                    opt_q.zero_grad(0);
                    auto fwd_q = gsplat_rasterize_forward(cam, sp_q, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, false);
                    EXPECT_TRUE(fwd_q.has_value());
                    std::vector<float> vah(H * W, 0.0f);
                    vah[48 * W + 32] = va_val;
                    auto vat = Tensor::from_vector(vah, {1, H, W}, Device::CUDA);
                    gsplat_rasterize_backward(fwd_q->second, Tensor::zeros({3, H, W}, Device::CUDA),
                                              vat, sp_q, opt_q, {}, {}, {}, {});
                    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                    return opt_q.get_grad(ParamType::Rotation).cpu().to_vector();
                };
                // Pure subnormal quaternion (1e-40, 0, 0, 0): grad scales by va_val / 1e-40 = 1e10 vs unit ref.
                const auto gq_u = run_bwd_q(m_hi, {1.f, 0.f, 0.f, 0.f}, 1.f);
                ASSERT_GT(std::fabs(gq_u[1]), 1e-4f);
                const auto gq_sub = run_bwd_q(m_hi, {1e-40f, 0.f, 0.f, 0.f}, 1e-30f);
                for (float v : gq_sub)
                    ASSERT_TRUE(std::isfinite(v));
                EXPECT_NEAR(gq_sub[1], gq_u[1] * 1e10f, std::fabs(gq_u[1]) * 1e7f);

                // Mixed normal+subnormal quaternion (1.5e-38, 0.5e-38, 0, 0): grad scales by va_val / |q|.
                auto m_mix = Tensor::from_vector({sx_hi, 0.f, 2.f}, {1, 3}, Device::CUDA);
                const float qnorm_mix = std::hypot(1.5e-38f, 0.5e-38f);
                const auto gq_mix_ref = run_bwd_q(m_mix, {1.5e-38f / qnorm_mix, 0.5e-38f / qnorm_mix, 0.f, 0.f}, 1.f);
                ASSERT_GT(std::fabs(gq_mix_ref[1]), 1e-4f);
                const auto gq_mix = run_bwd_q(m_mix, {1.5e-38f, 0.5e-38f, 0.f, 0.f}, 1e-30f);
                for (float v : gq_mix)
                    ASSERT_TRUE(std::isfinite(v));
                const float mix_scale = 1e-30f / qnorm_mix;
                EXPECT_NEAR(gq_mix[1], gq_mix_ref[1] * mix_scale, std::fabs(gq_mix_ref[1] * mix_scale) * 1e-2f);
            }
        }

        // 7. PopScore replay must honor the forward-ray sign gate for camera-inside behind-camera splats.
        // Use a narrow-FOV fisheye camera so the camera-inside behind-camera splat emits nonzero tile
        // intersections and actually exercises PopScores.cu::pop_alpha().
        {
            Camera fisheye_cam(R, T, 200.f, 200.f, 32.5f, 32.5f,
                               Tensor::zeros({4}, Device::CPU), Tensor(),
                               lfs::core::CameraModelType::FISHEYE, "pop_back_gate", "", {}, W, H, 0);
            auto m_back = Tensor::from_vector({0.f, 0.f, -0.5f}, {1, 3}, Device::CUDA);
            auto s_back = Tensor::from_vector({std::log(1.5f), std::log(1.5f), std::log(1.5f)}, {1, 3}, Device::CUDA);
            auto q_back = Tensor::from_vector({1.f, 0.f, 0.f, 0.f}, {1, 4}, Device::CUDA);
            auto sh_back = Tensor::full({1, 1, 3}, 1.0f, Device::CUDA);
            auto shn_back = Tensor::zeros({1, 0, 3}, Device::CUDA);
            auto op_back = Tensor::full({1}, 2.0f, Device::CUDA);
            SplatData sp_back(0, m_back, sh_back, shn_back, s_back, q_back, op_back, 1.f);
            auto fwd_back = gsplat_rasterize_forward(fisheye_cam, sp_back, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, false);
            ASSERT_TRUE(fwd_back.has_value());
            ASSERT_GT(fwd_back->second.n_isects, 0);
            float max_a = 0.0f;
            for (float a : fwd_back->first.alpha.cpu().to_vector())
                max_a = std::max(max_a, a);
            EXPECT_FLOAT_EQ(max_a, 0.0f);
            auto scores = Tensor::zeros({1, sizeof(double)}, Device::CUDA, DataType::UInt8);
            const auto scored = gsplat_accumulate_pop_scores(fwd_back->second, scores);
            GlobalArenaManager::instance().get_arena().end_frame(
                fwd_back->second.frame_id, fwd_back->second.stream);
            ASSERT_TRUE(scored.has_value()) << scored.error().user_message();
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            double score_val = -1.0;
            const auto scores_cpu = scores.cpu();
            std::memcpy(&score_val, scores_cpu.data_ptr(), sizeof(double));
            EXPECT_DOUBLE_EQ(score_val, 0.0);
        }
    }
}

TEST_F(GsplatRasterizerTest, FisheyePrecompUnprojectionMatchesFullSolver) {
    constexpr uint32_t W = 96;
    constexpr uint32_t H = 96;
    std::vector<float> points;
    points.reserve(static_cast<size_t>(W) * H * 2u);
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            points.push_back(static_cast<float>(x) + 0.5f);
            points.push_back(static_cast<float>(y) + 0.5f);
        }
    }

    auto verify_rays = [&](const char* label,
                           const std::vector<float>& ref_rays,
                           const std::vector<float>& fast_rays,
                           const float tolerance = 1e-6f) {
        SCOPED_TRACE(label);
        ASSERT_EQ(ref_rays.size(), static_cast<size_t>(W) * H * 4u);
        ASSERT_EQ(fast_rays.size(), static_cast<size_t>(W) * H * 3u);
        size_t valid_count = 0;
        size_t invalid_count = 0;
        float max_diff = 0.0f;
        for (size_t i = 0; i < static_cast<size_t>(W) * H; ++i) {
            const bool ref_valid = ref_rays[4u * i + 3u] > 0.5f;
            const float fx = fast_rays[3u * i + 0u];
            const float fy = fast_rays[3u * i + 1u];
            const float fz = fast_rays[3u * i + 2u];
            const bool fast_valid = std::isfinite(fx) && std::isfinite(fy) && std::isfinite(fz);
            ASSERT_EQ(fast_valid, ref_valid) << "validity mismatch at pixel " << i;
            if (ref_valid) {
                ++valid_count;
                max_diff = std::max(max_diff, std::fabs(fx - ref_rays[4u * i + 0u]));
                max_diff = std::max(max_diff, std::fabs(fy - ref_rays[4u * i + 1u]));
                max_diff = std::max(max_diff, std::fabs(fz - ref_rays[4u * i + 2u]));
            } else {
                ++invalid_count;
            }
        }
        EXPECT_GT(valid_count, 0u);
        EXPECT_LE(max_diff, tolerance);
        (void)invalid_count;
    };

    // The encoded camera rays, decoded on the device by the code the raster kernels use.
    auto decoded_oct_rays = [&](const Tensor& K, const ::CameraModelType model, const float* radial,
                                const float* tangential, const float* thin_prism) {
        auto oct = Tensor::empty({H, W, 2}, Device::CUDA, DataType::Float32);
        auto rays = Tensor::empty({H, W, 3}, Device::CUDA, DataType::Float32);
        auto* const oct_ptr = reinterpret_cast<float2*>(oct.ptr<float>());
        gsplat_lfs::launch_precompute_camera_rays_oct(
            K.ptr<float>(), model, radial, tangential, thin_prism, W, H, oct_ptr, nullptr);
        gsplat_lfs::geometry_camera_rays(
            rays.ptr<float>(), W, H, K.ptr<float>(), model, radial, tangential, thin_prism, nullptr, oct_ptr);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return rays.cpu().to_vector();
    };

    auto run_opencv_fisheye = [&](const char* label,
                                  const float fx, const float fy, const float cx, const float cy,
                                  const std::array<float, 4>& radial) {
        gut_camera_model_test::OpenCvFisheyeCamera cam{
            .focal = {fx, fy},
            .principal = {cx, cy},
            .resolution = {static_cast<int>(W), static_cast<int>(H)},
            .radial = radial};
        const auto ref = gut_camera_model_test::unproject(cam, points);
        auto K_t = Tensor::from_vector({fx, 0.f, cx, 0.f, fy, cy, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
        auto rad_t = Tensor::from_vector(
            std::vector<float>(radial.begin(), radial.end()), {4}, Device::CUDA);
        auto fast_t = Tensor::empty({H, W, 3}, Device::CUDA, DataType::Float32);
        gsplat_lfs::geometry_camera_rays(
            fast_t.ptr<float>(), W, H, K_t.ptr<float>(), ::FISHEYE,
            rad_t.ptr<float>(), nullptr, nullptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        verify_rays(label, ref, fast_t.cpu().to_vector());
        SCOPED_TRACE("octahedral");
        verify_rays(label, ref, decoded_oct_rays(K_t, ::FISHEYE, rad_t.ptr<float>(), nullptr, nullptr));
    };

    auto run_thin_prism = [&](const char* label,
                              const float fx, const float fy, const float cx, const float cy,
                              const std::array<float, 4>& radial,
                              const std::array<float, 4>& thin_prism) {
        gut_camera_model_test::ThinPrismCamera cam{
            .focal = {fx, fy},
            .principal = {cx, cy},
            .resolution = {static_cast<int>(W), static_cast<int>(H)},
            .radial = radial,
            .thin_prism = thin_prism};
        const auto ref = gut_camera_model_test::unproject(cam, points);
        auto K_t = Tensor::from_vector({fx, 0.f, cx, 0.f, fy, cy, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
        auto rad_t = Tensor::from_vector(
            std::vector<float>(radial.begin(), radial.end()), {4}, Device::CUDA);
        auto tp_t = Tensor::from_vector(
            std::vector<float>(thin_prism.begin(), thin_prism.end()), {4}, Device::CUDA);
        auto fast_t = Tensor::empty({H, W, 3}, Device::CUDA, DataType::Float32);
        gsplat_lfs::geometry_camera_rays(
            fast_t.ptr<float>(), W, H, K_t.ptr<float>(), ::THIN_PRISM_FISHEYE,
            rad_t.ptr<float>(), nullptr, tp_t.ptr<float>(), nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        verify_rays(label, ref, fast_t.cpu().to_vector());
        SCOPED_TRACE("octahedral");
        verify_rays(label, ref,
                    decoded_oct_rays(K_t, ::THIN_PRISM_FISHEYE, rad_t.ptr<float>(), nullptr, tp_t.ptr<float>()));
    };

    // Certified smooth OpenCVFisheye and folding OpenCVFisheye (exercises out-of-FOV corners + fold).
    run_opencv_fisheye("OpenCvSmooth", 26.f, 26.f, 48.f, 48.f, {0.044f, 0.027f, -0.0014f, 0.00086f});
    run_opencv_fisheye("OpenCvFoldAndCorners", 24.f, 24.f, 48.f, 48.f, {-0.4f, 0.06f, 0.f, 0.0001f});

    // ThinPrismFisheye: certified smooth lens, strong prism straddling r_cert_disk, and fold + corners.
    run_thin_prism(
        "ThinPrismCertifiedFullFov", 26.1f, 26.1f, 48.f, 48.f,
        {0.044038f, 0.027440f, -0.001409f, 0.000862f},
        {-0.018084f, 0.002008f, -5.0e-7f, 4.96e-7f});
    run_thin_prism(
        "ThinPrismStrongPrismStraddlesCertDisk", 24.f, 24.f, 48.f, 48.f,
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.09f, 0.f, 0.f});
    run_thin_prism(
        "ThinPrismFoldAndOutOfReachCorners", 24.f, 24.f, 48.f, 48.f,
        {-0.4f, 0.06f, 0.f, 0.0001f}, {-0.015f, 0.01f, 0.002f, -0.002f});
    // The two physical ds_lut cameras (3840x3840), scaled to this resolution. They see more
    // than 180 degrees, and the certified disk reaches the lens model's angle limit.
    constexpr float kLutScale = static_cast<float>(W) / 3840.f;
    run_thin_prism(
        "ThinPrismDsLutCam1", 1045.7448f * kLutScale, 1045.6156f * kLutScale,
        1919.1635f * kLutScale, 1916.5112f * kLutScale,
        {0.044038f, 0.027440f, -0.018084f, 0.002008f},
        {-0.001409f, 0.000862f, -5.008e-7f, 4.959e-7f});
    run_thin_prism(
        "ThinPrismDsLutCam2", 1051.2715f * kLutScale, 1051.0340f * kLutScale,
        1918.5087f * kLutScale, 1918.1993f * kLutScale,
        {0.046231f, 0.024220f, -0.016520f, 0.001766f},
        {-0.000170f, 0.000543f, -2.606e-7f, 2.606e-7f});

    // Distorted pinhole: every pixel takes the fallback kernel. The rays without a cache come
    // straight from the camera model's solver; both are scaled to z = 1.
    {
        auto K_t = Tensor::from_vector({80.f, 0.f, 47.f, 0.f, 82.f, 49.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
        auto rad_t = Tensor::from_vector({0.03f, -0.01f, 0.002f, 0.004f, -0.001f, 0.0002f}, {6}, Device::CUDA);
        auto tan_t = Tensor::from_vector({0.001f, -0.002f}, {2}, Device::CUDA);
        auto direct_t = Tensor::empty({H, W, 3}, Device::CUDA, DataType::Float32);
        gsplat_lfs::geometry_camera_rays(
            direct_t.ptr<float>(), W, H, K_t.ptr<float>(), ::PINHOLE,
            rad_t.ptr<float>(), tan_t.ptr<float>(), nullptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto direct = direct_t.cpu().to_vector();
        std::vector<float> ref;
        ref.reserve(static_cast<size_t>(W) * H * 4u);
        for (size_t i = 0; i < static_cast<size_t>(W) * H; ++i) {
            ref.insert(ref.end(), direct.begin() + static_cast<std::ptrdiff_t>(3u * i),
                       direct.begin() + static_cast<std::ptrdiff_t>(3u * i + 3u));
            ref.push_back(std::isfinite(direct[3u * i]) ? 1.f : 0.f);
        }
        verify_rays("DistortedPinhole", ref,
                    decoded_oct_rays(K_t, ::PINHOLE, rad_t.ptr<float>(), tan_t.ptr<float>(), nullptr), 2e-6f);
    }

    // Equirectangular region of a larger panorama, covering directions behind the camera.
    {
        constexpr float kFullWidth = 128.f, kFullHeight = 128.f, kOffsetX = 16.f;
        auto K_t = Tensor::from_vector(
            {kFullWidth, 0.f, kOffsetX, 0.f, kFullHeight, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
        constexpr double kPi = 3.14159265358979323846;
        std::vector<float> ref;
        ref.reserve(static_cast<size_t>(W) * H * 4u);
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const double azimuth = 2.0 * kPi * ((x + 0.5 + kOffsetX) / kFullWidth - 0.5);
                const double elevation = kPi * ((y + 0.5) / kFullHeight - 0.5);
                ref.push_back(static_cast<float>(std::cos(elevation) * std::sin(azimuth)));
                ref.push_back(static_cast<float>(std::sin(elevation)));
                ref.push_back(static_cast<float>(std::cos(elevation) * std::cos(azimuth)));
                ref.push_back(1.f);
            }
        }
        verify_rays("Equirectangular", ref, decoded_oct_rays(K_t, ::EQUIRECTANGULAR, nullptr, nullptr, nullptr));
    }
}

TEST_F(GsplatRasterizerTest, CameraRayOctCacheParityAndLifetime) {
    constexpr int kW = 256;
    constexpr int kH = 128;
    constexpr size_t kN = 2000;
    auto splat = make_parity_splat(static_cast<int>(kN), 0xC0FFEE01u);
    auto bg = Tensor::from_vector({0.1f, 0.2f, 0.3f}, {3}, Device::CUDA);
    AdamConfig cfg;
    cfg.lr = 1e-3f;
    cfg.initial_capacity = kN;
    AdamOptimizer opt(*splat, cfg);
    opt.allocate_gradients(kN);

    // Smooth loss gradient with a block of zero-gradient pixels.
    std::vector<float> grad_values(size_t{3} * kH * kW);
    for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const bool ignored = x >= 120 && x < 136 && y >= 48 && y < 64;
                grad_values[(static_cast<size_t>(c) * kH + y) * kW + x] =
                    ignored ? 0.f : 1.f + 0.5f * std::sin(0.11f * x + 0.07f * y + c);
            }
        }
    }
    const auto grad_image = Tensor::from_vector(
        grad_values, {3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA);

    enum class Rays { Cached,
                      ReleasedBeforeBackward,
                      Uncached };
    struct Pass {
        std::vector<std::pair<const char*, std::vector<double>>> values;
    };
    const auto to_doubles = [](const Tensor& t) {
        const auto v = t.cpu().to_vector();
        return std::vector<double>(v.begin(), v.end());
    };

    auto run = [&](Camera& camera, const Rays mode, Pass& pass) {
        opt.zero_grad(1);
        auto result = gsplat_rasterize_forward(
            camera, *splat, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(result.has_value()) << result.error();
        auto& [output, ctx] = *result;
        ASSERT_GT(ctx.n_isects, 0);
        ASSERT_TRUE(ctx.batches.empty());
        ASSERT_NE(ctx.camera_rays_oct_ref, nullptr) << "the camera ray cache needs free device memory";

        if (mode == Rays::Uncached) {
            // Repeat the raster pass over its own output, this time computing the rays.
            gsplat_lfs::launch_rasterize_fwd({.means = ctx.means.ptr<float>(), .quats = ctx.quats.ptr<float>(), .scales = ctx.scales.ptr<float>(), .colors = ctx.colors_ptr, .opacities = ctx.opacities.ptr<float>(), .backgrounds = ctx.bg_color.ptr<float>(), .N = ctx.N, .n_isects = static_cast<uint32_t>(ctx.n_sort), .image_width = ctx.image_width, .image_height = ctx.image_height, .tile_size = ctx.tile_size, .viewmats0 = ctx.viewmat_ptr, .Ks = ctx.K_ptr, .camera_model = ctx.camera_model, .radial_coeffs = ctx.radial_ptr, .tangential_coeffs = ctx.tangential_ptr, .thin_prism_coeffs = ctx.thin_prism_ptr, .tile_offsets = ctx.tile_offsets_ptr, .flatten_ids = ctx.flatten_ids_ptr}, 3, {ctx.render_colors_ptr, ctx.render_alphas_ptr, ctx.last_ids_ptr}, ctx.stream);
            ctx.camera_rays_oct_ref.reset();
        } else if (mode == Rays::ReleasedBeforeBackward) {
            EXPECT_TRUE(gsplat_lfs::release_gsplat_camera_ray_cache());
            EXPECT_EQ(gsplat_lfs::gsplat_camera_ray_cache_entries(), 0u);
            EXPECT_EQ(ctx.camera_rays_oct_ref.use_count(), 1);
        }
        const auto image = output.image.clone();
        const auto alpha = output.alpha.clone();

        auto scores = Tensor::zeros({kN, sizeof(double)}, Device::CUDA, DataType::UInt8);
        const auto scored = gsplat_accumulate_pop_scores(ctx, scores);
        EXPECT_TRUE(scored.has_value()) << scored.error().detail();
        gsplat_rasterize_backward(ctx, grad_image, Tensor::zeros_like(output.alpha), *splat, opt, Tensor{});
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto scores_cpu = scores.cpu();
        std::vector<double> score_values(kN);
        std::memcpy(score_values.data(), scores_cpu.data_ptr(), kN * sizeof(double));
        pass.values = {{"image", to_doubles(image)},
                       {"alpha", to_doubles(alpha)},
                       {"v_means", to_doubles(opt.get_grad(ParamType::Means))},
                       {"v_quats", to_doubles(opt.get_grad(ParamType::Rotation))},
                       {"v_scales", to_doubles(opt.get_grad(ParamType::Scaling))},
                       {"v_opacities", to_doubles(opt.get_grad(ParamType::Opacity))},
                       {"v_sh0", to_doubles(opt.get_grad(ParamType::Sh0))},
                       {"pop_scores", std::move(score_values)}};
    };

    // Rays that differ in the last bits can move single pixels across the 1/255 opacity cutoff, so
    // the sums of the absolute values are compared, not the largest difference.
    auto expect_close = [](const Pass& a, const Pass& b, const double tolerance) {
        ASSERT_EQ(a.values.size(), b.values.size());
        for (size_t k = 0; k < a.values.size(); ++k) {
            SCOPED_TRACE(a.values[k].first);
            const auto& va = a.values[k].second;
            const auto& vb = b.values[k].second;
            ASSERT_EQ(va.size(), vb.size());
            double difference = 0.0;
            double magnitude = 0.0;
            for (size_t i = 0; i < va.size(); ++i) {
                difference += std::abs(va[i] - vb[i]);
                magnitude += std::abs(va[i]);
            }
            EXPECT_GT(magnitude, 0.0);
            EXPECT_LE(difference, tolerance * magnitude);
        }
    };

    auto fisheye = make_fisheye_camera(kW, kH);
    auto thin_prism = make_extra_parity_camera(lfs::core::CameraModelType::THIN_PRISM_FISHEYE, kW, kH);
    auto panorama = make_extra_parity_camera(lfs::core::CameraModelType::EQUIRECTANGULAR, kW, kH);
    for (auto& [label, camera] : {std::pair<const char*, Camera*>{"OpenCVFisheye", &fisheye},
                                  std::pair<const char*, Camera*>{"ThinPrismFisheye", &thin_prism},
                                  std::pair<const char*, Camera*>{"Equirectangular", &panorama}}) {
        SCOPED_TRACE(label);
        Pass cached, released, uncached;
        ASSERT_NO_FATAL_FAILURE(run(*camera, Rays::Cached, cached));
        ASSERT_NO_FATAL_FAILURE(run(*camera, Rays::ReleasedBeforeBackward, released));
        ASSERT_NO_FATAL_FAILURE(run(*camera, Rays::Uncached, uncached));
        expect_close(cached, released, 1e-4);
        expect_close(cached, uncached, 1e-3);
    }

    // One entry per set of intrinsics, whatever the pose.
    ASSERT_TRUE(gsplat_lfs::release_gsplat_camera_ray_cache());
    auto make_view = [&](const float shift_x, const float focal) {
        auto R = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
        auto T = Tensor::from_vector({shift_x, 0.f, 3.f}, {3}, Device::CUDA);
        auto radial = Tensor::from_vector({0.035f, 0.007f, 0.0006f, -0.0003f}, {4}, Device::CPU);
        return Camera(R, T, focal, focal, kW * 0.5f, kH * 0.5f, radial, Tensor(),
                      lfs::core::CameraModelType::FISHEYE, "view", "", std::filesystem::path{}, kW, kH, 0);
    };
    auto forward_rays = [&](Camera camera, const int tile_x = 0, const int tile_width = 0) {
        auto result = gsplat_rasterize_forward(
            camera, *splat, bg, tile_x, 0, tile_width, tile_width > 0 ? kH : 0, 1.f, false,
            GsplatRenderMode::RGB, true);
        EXPECT_TRUE(result.has_value());
        if (!result.has_value())
            return std::shared_ptr<const gsplat_lfs::CameraRayOctEntry>{};
        release_ctx_arena(result->second);
        return result->second.camera_rays_oct_ref;
    };
    const auto first = forward_rays(make_view(0.f, 40.f));
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(gsplat_lfs::gsplat_camera_ray_cache_entries(), 1u);
    EXPECT_EQ(forward_rays(make_view(0.25f, 40.f)), first);
    EXPECT_EQ(gsplat_lfs::gsplat_camera_ray_cache_entries(), 1u);

    const auto left = forward_rays(make_view(0.f, 40.f), 0, kW / 2);
    EXPECT_EQ(gsplat_lfs::gsplat_camera_ray_cache_entries(), 2u);
    const auto right = forward_rays(make_view(0.f, 40.f), kW / 2, kW / 2);
    EXPECT_EQ(gsplat_lfs::gsplat_camera_ray_cache_entries(), 3u);
    EXPECT_NE(left, right);

    // A perfect pinhole computes its rays inline.
    EXPECT_EQ(forward_rays(make_camera(kW, kH)), nullptr);
    EXPECT_EQ(gsplat_lfs::gsplat_camera_ray_cache_entries(), 3u);

    // Releasing TLS caches on a fresh thread must not bind a CUDA context or evict the shared
    // process-wide camera ray cache populated by this thread.
    {
        using CuCtxGetCurrentFn = CUresult(CUDAAPI*)(CUcontext*);
        void* fn_ptr = nullptr;
        cudaDriverEntryPointQueryResult driver_status{};
        const cudaError_t query_err = cudaGetDriverEntryPoint(
            "cuCtxGetCurrent", &fn_ptr, cudaEnableDefault, &driver_status);
        ASSERT_EQ(query_err, cudaSuccess);
        ASSERT_EQ(driver_status, cudaDriverEntryPointSuccess);
        const auto get_current_ctx = reinterpret_cast<CuCtxGetCurrentFn>(fn_ptr);

        CUresult before_res = CUDA_ERROR_UNKNOWN;
        CUresult after_res = CUDA_ERROR_UNKNOWN;
        CUcontext ctx_before = reinterpret_cast<CUcontext>(0x1);
        CUcontext ctx_after = reinterpret_cast<CUcontext>(0x1);
        bool intersect_ok = false;
        bool ray_ws_ok = false;
        bool rast_tls_ok = false;
        std::thread unused_thread([&] {
            before_res = get_current_ctx(&ctx_before);
            intersect_ok = gsplat_lfs::release_intersect_thread_local_cache();
            ray_ws_ok = gsplat_lfs::release_gsplat_ray_workspace();
            rast_tls_ok = release_gsplat_rasterizer_thread_local_caches();
            after_res = get_current_ctx(&ctx_after);
        });
        unused_thread.join();
        EXPECT_EQ(before_res, CUDA_SUCCESS);
        EXPECT_EQ(ctx_before, nullptr);
        EXPECT_TRUE(intersect_ok);
        EXPECT_TRUE(ray_ws_ok);
        EXPECT_TRUE(rast_tls_ok);
        EXPECT_EQ(after_res, CUDA_SUCCESS);
        EXPECT_EQ(ctx_after, nullptr);
        EXPECT_EQ(gsplat_lfs::gsplat_camera_ray_cache_entries(), 3u);
    }

    // The cache stays bounded, drops the oldest entry first, and an evicted entry stays usable.
    for (int i = 0; i < 10; ++i)
        ASSERT_NE(forward_rays(make_view(0.f, 41.f + static_cast<float>(i))), nullptr);
    EXPECT_LE(gsplat_lfs::gsplat_camera_ray_cache_entries(), 8u);
    EXPECT_EQ(first.use_count(), 1);
    EXPECT_NE(first->data(), nullptr);
    EXPECT_NE(forward_rays(make_view(0.f, 40.f)), first);

    EXPECT_TRUE(gsplat_lfs::release_gsplat_camera_ray_cache());
    EXPECT_EQ(gsplat_lfs::gsplat_camera_ray_cache_entries(), 0u);
}

TEST_F(GsplatRasterizerTest, RgbdWithRgbBackgroundImageSupportsPopScores) {
    constexpr int W = 32;
    constexpr int H = 32;
    auto cam = make_camera(W, H);
    auto splat = make_visible_splat(16);
    auto bg = Tensor::from_vector({0.1f, 0.2f, 0.3f}, {3}, Device::CUDA);
    auto bg_img = Tensor::full({3, H, W}, 0.4f, Device::CUDA);
    auto scores = Tensor::zeros({16, sizeof(double)}, Device::CUDA, DataType::UInt8);

    auto fwd = gsplat_rasterize_forward(
        cam, *splat, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB_D, true, bg_img);
    ASSERT_TRUE(fwd.has_value()) << fwd.error();
    const auto status = gsplat_accumulate_pop_scores(fwd->second, scores);
    GlobalArenaManager::instance().get_arena().end_frame(fwd->second.frame_id, fwd->second.stream);
    ASSERT_TRUE(status.has_value()) << status.error().detail();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

TEST_F(GsplatRasterizerTest, RollingShutterForwardAndBackwardUsesPerBandRaysAndShiftsRows) {
    constexpr int W = 32;
    constexpr int H = 32;
    auto splat = make_visible_splat(24);
    auto bg = Tensor::zeros({3}, Device::CUDA);

    // Baseline global-shutter render on a distorted fisheye camera (which caches camera_rays_oct_ref).
    // make_visible_splat places splats on z=0, so T=(0,0,3) puts all 24 splats in front of the camera.
    auto make_fisheye_cam = [&]() {
        auto R = Tensor::eye(3, Device::CPU);
        auto T = Tensor::from_vector({0.f, 0.f, 3.f}, {3}, Device::CPU);
        auto radial = Tensor::from_vector({-0.02f, 0.005f, 0.0f, 0.0f}, {4}, Device::CPU);
        return lfs::core::Camera(R, T, 28.f, 28.f, W * 0.5f, H * 0.5f, radial, Tensor{},
                                 lfs::core::CameraModelType::FISHEYE, "rs_test.png", "", "", W, H, 0);
    };

    auto cam_global = make_fisheye_cam();
    auto fwd_global = gsplat_rasterize_forward(
        cam_global, *splat, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
    ASSERT_TRUE(fwd_global.has_value()) << fwd_global.error();
    ASSERT_GT(fwd_global->second.n_isects, 0);
    const auto img_global = fwd_global->first.image.cpu().to_vector();
    EXPECT_NE(fwd_global->second.camera_rays_oct_ref, nullptr);
    release_ctx_arena(fwd_global->second);

    // Rolling-shutter render with strong yaw sweep: disables camera_rays_oct_ref, shifts rendered pixels,
    // and completes backward with finite non-zero gradients.
    auto cam_rs = make_fisheye_cam();
    cam_rs.set_rolling_shutter(lfs::core::ShutterType::ROLLING_TOP_TO_BOTTOM,
                               {0.0f, 0.35f, 0.0f}, {0.0f, 0.0f, 0.0f}, 0.0121f);
    ASSERT_TRUE(cam_rs.has_rolling_shutter());

    auto fwd_rs = gsplat_rasterize_forward(
        cam_rs, *splat, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
    ASSERT_TRUE(fwd_rs.has_value()) << fwd_rs.error();
    ASSERT_GT(fwd_rs->second.n_isects, 0);
    EXPECT_EQ(fwd_rs->second.camera_rays_oct_ref, nullptr);
    const auto img_rs = fwd_rs->first.image.cpu().to_vector();
    ASSERT_EQ(img_rs.size(), img_global.size());

    double max_global = 0.0;
    double max_rs = 0.0;
    double max_diff = 0.0;
    for (size_t i = 0; i < img_rs.size(); ++i) {
        ASSERT_TRUE(std::isfinite(img_rs[i]));
        max_global = std::max(max_global, static_cast<double>(img_global[i]));
        max_rs = std::max(max_rs, static_cast<double>(img_rs[i]));
        max_diff = std::max(max_diff, std::abs(static_cast<double>(img_rs[i]) - static_cast<double>(img_global[i])));
    }
    EXPECT_GT(max_global, 1e-2);
    EXPECT_GT(max_rs, 1e-2);
    EXPECT_GT(max_diff, 1e-3);

    AdamConfig opt_cfg;
    opt_cfg.lr = 1e-3f;
    opt_cfg.initial_capacity = 64;
    AdamOptimizer optimizer(*splat, opt_cfg);
    optimizer.allocate_gradients(64);
    std::vector<float> grad_host(static_cast<size_t>(3 * H * W), 0.0f);
    for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                grad_host[static_cast<size_t>((c * H + y) * W + x)] =
                    0.5f + static_cast<float>(x) / static_cast<float>(W) +
                    0.25f * static_cast<float>(y) / static_cast<float>(H);
            }
        }
    }
    auto grad_img = Tensor::from_vector(
        grad_host, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
    auto grad_alpha = Tensor::zeros_like(fwd_rs->first.alpha);
    (void)gsplat_rasterize_backward(fwd_rs->second, grad_img, grad_alpha, *splat, optimizer);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto means_grad = optimizer.get_grad(ParamType::Means).cpu().to_vector();
    double grad_norm = 0.0;
    for (const float g : means_grad) {
        ASSERT_TRUE(std::isfinite(g));
        grad_norm += static_cast<double>(g) * static_cast<double>(g);
    }
    EXPECT_GT(grad_norm, 0.0);
}
