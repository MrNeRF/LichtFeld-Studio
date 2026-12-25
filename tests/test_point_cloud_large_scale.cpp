/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda/initial_scales.hpp"
#include "core/logger.hpp"
#include "core/parameters.hpp"
#include "core/point_cloud.hpp"
#include "core/scene.hpp"
#include "core/splat_data.hpp"
#include "core/splat_data_transform.hpp"
#include "core/tensor.hpp"
#include "cuda_backend_test.hpp"
#include "io/formats/colmap.hpp"
#include "io/formats/ply.hpp"
#include "io/loaders/ply_loader.hpp"
#include "rendering/rasterizer/cuda/point_cloud_raster.cuh"
#include "rendering/rendering.hpp"
#include "visualizer/rendering/point_cloud_vulkan_renderer.hpp"
#include "visualizer/scene/scene_manager.hpp"

#include <SDL3/SDL.h>
#include <cuda_runtime.h>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

    constexpr lfs::vis::RenderTargetId kTarget{1};

    using Clock = std::chrono::steady_clock;
    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::PointCloud;
    using lfs::core::Scene;
    using lfs::core::SplatData;
    using lfs::core::Tensor;

    double elapsedMs(Clock::time_point t0, Clock::time_point t1) {
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    size_t queryUsedVramMiB() {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess)
            return 0;
        return (total_b - free_b) >> 20;
    }

    // Generates a realistic multi-surface 3D scene cloud spanning [-50, 50] x [-50, 50] x [0, 20]:
    // ground plane + 16 textured building blocks distributed across the extent.
    PointCloud makeSyntheticLargeCloud(size_t n_points, bool u8_colors = true, Device device = Device::CPU) {
        Tensor means = Tensor::empty({n_points, size_t{3}}, Device::CPU, DataType::Float32);
        Tensor colors = Tensor::empty({n_points, size_t{3}}, Device::CPU,
                                      u8_colors ? DataType::UInt8 : DataType::Float32);
        float* pos = means.ptr<float>();
        uint8_t* col_u8 = u8_colors ? colors.ptr<uint8_t>() : nullptr;
        float* col_f32 = u8_colors ? nullptr : colors.ptr<float>();

        // Deterministic fast LCG/xorshift per point so cloud generation is quick and reproducible.
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(n_points); ++i) {
            uint64_t s = static_cast<uint64_t>(i + 1) * 6364136223846793005ULL + 1442695040888963407ULL;
            auto next_u32 = [&]() -> uint32_t {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                return static_cast<uint32_t>((s * 2685821657736338717ULL) >> 32);
            };
            auto next_f = [&]() -> float {
                return static_cast<float>(next_u32() & 0xFFFFFFu) * (1.0f / 16777216.0f);
            };

            const uint32_t bucket = next_u32() & 15u;
            float x, y, z;
            uint8_t r, g, b;
            if (bucket < 6u) {
                // Ground terrain with gentle elevation ripples.
                x = (next_f() - 0.5f) * 100.0f;
                z = (next_f() - 0.5f) * 100.0f;
                y = 0.5f * std::sin(x * 0.08f) * std::cos(z * 0.08f);
                r = static_cast<uint8_t>(90 + (x + 50.0f));
                g = static_cast<uint8_t>(120 + (z + 50.0f) * 0.8f);
                b = 85;
            } else {
                // 10 building shells spread across a 4x4 grid.
                const int bx = static_cast<int>((bucket - 6u) % 4u);
                const int bz = static_cast<int>((bucket - 6u) / 4u);
                const float cx = -36.0f + bx * 24.0f;
                const float cz = -30.0f + bz * 28.0f;
                const float w = 10.0f;
                const float h = 8.0f + static_cast<float>(bucket) * 0.8f;
                const uint32_t face = next_u32() % 5u;
                const float u = next_f() - 0.5f;
                const float v = next_f();
                if (face == 0) {
                    x = cx + u * w;
                    z = cz - 0.5f * w;
                    y = v * h;
                } else if (face == 1) {
                    x = cx + u * w;
                    z = cz + 0.5f * w;
                    y = v * h;
                } else if (face == 2) {
                    x = cx - 0.5f * w;
                    z = cz + u * w;
                    y = v * h;
                } else if (face == 3) {
                    x = cx + 0.5f * w;
                    z = cz + u * w;
                    y = v * h;
                } else {
                    x = cx + u * w;
                    z = cz + (v - 0.5f) * w;
                    y = h;
                }
                r = static_cast<uint8_t>(140 + (bx * 25));
                g = static_cast<uint8_t>(110 + (bz * 30));
                b = static_cast<uint8_t>(160 + (face * 15));
            }

            pos[3 * i + 0] = x;
            pos[3 * i + 1] = y;
            pos[3 * i + 2] = z;
            if (u8_colors) {
                col_u8[3 * i + 0] = r;
                col_u8[3 * i + 1] = g;
                col_u8[3 * i + 2] = b;
            } else {
                col_f32[3 * i + 0] = r * (1.0f / 255.0f);
                col_f32[3 * i + 1] = g * (1.0f / 255.0f);
                col_f32[3 * i + 2] = b * (1.0f / 255.0f);
            }
        }

        PointCloud cloud(std::move(means), std::move(colors));
        cloud.render_cache_revision = 1;
        if (device == Device::CUDA) {
            return cloud.to(Device::CUDA);
        }
        return cloud;
    }

    void writeBinaryPly(const std::filesystem::path& path, const PointCloud& cloud) {
        const size_t n = static_cast<size_t>(cloud.size());
        std::ofstream out(path, std::ios::binary);
        ASSERT_TRUE(out.is_open());
        const std::string header =
            "ply\n"
            "format binary_little_endian 1.0\n"
            "element vertex " +
            std::to_string(n) +
            "\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n";
        out.write(header.data(), static_cast<std::streamsize>(header.size()));

        const float* pos = cloud.means.ptr<float>();
        const uint8_t* col = cloud.colors.ptr<uint8_t>();
        constexpr size_t kChunk = 1 << 18;
        std::vector<uint8_t> buf(kChunk * 15);
        for (size_t base = 0; base < n; base += kChunk) {
            const size_t count = std::min(kChunk, n - base);
            for (size_t i = 0; i < count; ++i) {
                const size_t idx = base + i;
                std::memcpy(buf.data() + i * 15, pos + idx * 3, 12);
                std::memcpy(buf.data() + i * 15 + 12, col + idx * 3, 3);
            }
            out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(count * 15));
        }
        ASSERT_TRUE(out.good());
    }

} // namespace

TEST(PointCloudLargeScale, DISABLED_BenchmarkPlyLoad10M) {
    constexpr size_t kN = 10'000'000;
    const auto tmp_path = std::filesystem::temp_directory_path() / "lfs_bench_10m_pc.ply";
    {
        auto cloud = makeSyntheticLargeCloud(kN, true, Device::CPU);
        writeBinaryPly(tmp_path, cloud);
    }

    const auto t0 = Clock::now();
    auto loaded = lfs::io::load_ply_point_cloud(tmp_path);
    const auto t1 = Clock::now();
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);

    ASSERT_TRUE(loaded.has_value()) << loaded.error();
    ASSERT_EQ(static_cast<size_t>(loaded->size()), kN);
    const double ms = elapsedMs(t0, t1);
    std::cout << std::fixed << std::setprecision(2)
              << "[BENCH] load_ply_point_cloud 10M (u8 rgb): " << ms << " ms ("
              << (static_cast<double>(kN) / (ms * 1000.0)) << " M pts/s)\n";
}

TEST(PointCloudLargeScale, DISABLED_BenchmarkSceneBoundsAndAdd10M) {
    LFS_CUDA_CASE_OR_SKIP();
    constexpr size_t kN = 10'000'000;
    for (const Device dev : {Device::CPU, Device::CUDA}) {
        const char* label = dev == Device::CPU ? "CPU" : "CUDA";
        auto cloud = std::make_shared<PointCloud>(makeSyntheticLargeCloud(kN, true, dev));
        Scene scene;

        const auto t_add0 = Clock::now();
        const auto id = scene.addPointCloud("LargeCloud", cloud);
        const auto t_add1 = Clock::now();
        ASSERT_NE(id, lfs::core::NULL_NODE);

        glm::vec3 bmin{}, bmax{};
        const auto t_b0 = Clock::now();
        ASSERT_TRUE(scene.getNodeBounds(id, bmin, bmax));
        const auto t_b1 = Clock::now();

        constexpr int kIters = 50;
        const auto t_loop0 = Clock::now();
        for (int i = 0; i < kIters; ++i) {
            ASSERT_TRUE(scene.getNodeBounds(id, bmin, bmax));
        }
        const auto t_loop1 = Clock::now();

        glm::vec3 pmin{}, pmax{};
        const auto t_pct0 = Clock::now();
        ASSERT_TRUE(lfs::core::compute_bounds(*cloud, pmin, pmax, 0.0f, true));
        const auto t_pct1 = Clock::now();

        std::cout << std::fixed << std::setprecision(2)
                  << "[BENCH] Scene (" << label << " 10M): addPointCloud=" << elapsedMs(t_add0, t_add1)
                  << " ms | getNodeBounds_first=" << elapsedMs(t_b0, t_b1)
                  << " ms | getNodeBounds_avg50=" << (elapsedMs(t_loop0, t_loop1) / kIters)
                  << " ms | compute_bounds_pct=" << elapsedMs(t_pct0, t_pct1) << " ms\n";
    }
}

TEST(PointCloudLargeScale, DISABLED_BenchmarkVulkanRender) {
    if (!SDL_InitSubSystem(SDL_INIT_VIDEO))
        GTEST_SKIP() << SDL_GetError();
    SDL_Window* window = SDL_CreateWindow("PC Perf Bench", 1920, 1080, SDL_WINDOW_VULKAN | SDL_WINDOW_HIDDEN);
    if (!window) {
        SDL_QuitSubSystem(SDL_INIT_VIDEO);
        GTEST_SKIP() << SDL_GetError();
    }
    auto context = std::make_unique<lfs::vis::VulkanContext>();
    if (!context->init(window, 1920, 1080)) {
        SDL_DestroyWindow(window);
        SDL_QuitSubSystem(SDL_INIT_VIDEO);
        GTEST_SKIP() << context->lastError();
    }

    constexpr int kWidth = 1920;
    constexpr int kHeight = 1080;
    constexpr float kFovDeg = 60.0f;
    const float focal_y = 0.5f * kHeight / std::tan(glm::radians(kFovDeg) * 0.5f);
    glm::mat4 proj = glm::perspective(glm::radians(kFovDeg), float(kWidth) / float(kHeight), 0.1f, 500.0f);
    proj[1][1] *= -1.0f;

    auto make_view = [](float angle, float radius, float height, glm::vec3 target) {
        glm::vec3 eye(target.x + radius * std::cos(angle), height, target.z + radius * std::sin(angle));
        return glm::lookAt(eye, target, glm::vec3(0.0f, 1.0f, 0.0f));
    };

    for (const size_t n_points : {size_t{10'000'000}, size_t{25'000'000}, size_t{50'000'000}}) {
        Tensor::trim_memory_pool();
        const size_t vram_before = queryUsedVramMiB();
        auto cloud = makeSyntheticLargeCloud(n_points, true, Device::CPU);
        auto renderer = std::make_unique<lfs::vis::PointCloudVulkanRenderer>();

        lfs::vis::PointCloudVulkanRenderer::RenderRequest req{};
        req.positions = &cloud.means;
        req.colors = &cloud.colors;
        req.positions_revision = 1;
        req.colors_revision = 1;
        req.size = {kWidth, kHeight};
        req.focal_y = focal_y;
        req.voxel_size = 0.05f;
        req.scaling_modifier = 1.0f;
        req.view = make_view(0.0f, 90.0f, 45.0f, {0.0f, 4.0f, 0.0f});
        req.view_projection = proj * req.view;

        // First-frame upload + render
        const auto t_up0 = Clock::now();
        auto first = renderer->render(*context, req, kTarget);
        ASSERT_TRUE(first.has_value()) << first.error();
        ASSERT_TRUE(context->deviceWaitIdle());
        const auto t_up1 = Clock::now();
        const size_t vram_after = queryUsedVramMiB();

        auto bench_camera = [&](const char* view_name, float radius, float height, glm::vec3 target) {
            constexpr int kWarmup = 3;
            constexpr int kFrames = 25;
            for (int f = 0; f < kWarmup; ++f) {
                req.view = make_view(f * 0.05f, radius, height, target);
                req.view_projection = proj * req.view;
                ASSERT_TRUE(renderer->render(*context, req, kTarget).has_value());
            }
            ASSERT_TRUE(context->deviceWaitIdle());

            const auto t0 = Clock::now();
            for (int f = 0; f < kFrames; ++f) {
                req.view = make_view(0.2f + f * 0.05f, radius, height, target);
                req.view_projection = proj * req.view;
                ASSERT_TRUE(renderer->render(*context, req, kTarget).has_value());
            }
            ASSERT_TRUE(context->deviceWaitIdle());
            const auto t1 = Clock::now();
            const double avg_ms = elapsedMs(t0, t1) / kFrames;
            std::cout << std::fixed << std::setprecision(2)
                      << "  [" << (n_points / 1'000'000) << "M " << view_name << "] "
                      << avg_ms << " ms/frame (" << (1000.0 / avg_ms) << " FPS)\n";
        };

        std::cout << std::fixed << std::setprecision(2)
                  << "[BENCH] Vulkan 1920x1080 " << (n_points / 1'000'000) << "M pts: first_upload+render="
                  << elapsedMs(t_up0, t_up1) << " ms | vram_delta="
                  << (vram_after >= vram_before ? (vram_after - vram_before) : 0) << " MiB\n";
        bench_camera("overview", 95.0f, 45.0f, {0.0f, 4.0f, 0.0f});
        bench_camera("mid_view", 35.0f, 12.0f, {15.0f, 4.0f, 15.0f});
        bench_camera("closeup ", 10.0f, 4.0f, {-12.0f, 4.0f, -2.0f});
        req.voxel_size = 0.25f;
        bench_camera("ov_v0.25", 95.0f, 45.0f, {0.0f, 4.0f, 0.0f});
        bench_camera("cu_v0.25", 10.0f, 4.0f, {-12.0f, 4.0f, -2.0f});
        req.voxel_size = 0.05f;

        renderer.reset();
        ASSERT_TRUE(context->deviceWaitIdle());
    }

    // Multi-cloud SceneManager::buildRenderState() + Vulkan render benchmark (2 x 5M = 10M points)
    {
        auto c1 = std::make_shared<PointCloud>(makeSyntheticLargeCloud(5'000'000, true, Device::CPU));
        auto c2 = std::make_shared<PointCloud>(makeSyntheticLargeCloud(5'000'000, true, Device::CPU));
        lfs::vis::SceneManager mgr;
        mgr.getScene().addPointCloud("CloudA", c1);
        mgr.getScene().addPointCloud("CloudB", c2);
        auto renderer = std::make_unique<lfs::vis::PointCloudVulkanRenderer>();
        auto render_state = [&](int f) {
            auto s = mgr.buildRenderState();
            ASSERT_NE(s.point_cloud, nullptr);
            lfs::vis::PointCloudVulkanRenderer::RenderRequest req{};
            req.positions = &s.point_cloud->means;
            req.colors = &s.point_cloud->colors;
            req.positions_revision = s.point_cloud_revision;
            req.colors_revision = s.point_cloud_revision;
            req.dirty_ranges = &s.point_cloud_dirty_ranges;
            req.force_full_upload = s.point_cloud_force_full_upload;
            req.model_transforms = &s.point_cloud_model_transforms;
            req.transform_indices = s.point_cloud_transform_indices.get();
            req.node_visibility_mask = &s.point_cloud_visibility_mask;
            req.size = {kWidth, kHeight};
            req.focal_y = focal_y;
            req.voxel_size = 0.05f;
            req.view = make_view(f * 0.05f, 95.0f, 45.0f, {0.0f, 4.0f, 0.0f});
            req.view_projection = proj * req.view;
            ASSERT_TRUE(renderer->render(*context, req, kTarget).has_value());
        };
        render_state(0);
        ASSERT_TRUE(context->deviceWaitIdle());
        constexpr int kFrames = 10;
        const auto t0 = Clock::now();
        for (int i = 1; i <= kFrames; ++i) {
            render_state(i);
        }
        ASSERT_TRUE(context->deviceWaitIdle());
        const auto t1 = Clock::now();
        const double avg_ms = elapsedMs(t0, t1) / kFrames;
        std::cout << std::fixed << std::setprecision(2)
                  << "[BENCH] MultiCloud 2x5M buildRenderState+Vulkan steady: "
                  << avg_ms << " ms/frame (" << (1000.0 / avg_ms) << " FPS)\n";
        renderer.reset();
        ASSERT_TRUE(context->deviceWaitIdle());
    }

    context.reset();
    SDL_DestroyWindow(window);
    SDL_QuitSubSystem(SDL_INIT_VIDEO);
}

TEST(PointCloudLargeScale, DISABLED_BenchmarkCudaSoftwareRaster10M) {
    LFS_CUDA_CASE_OR_SKIP();
    constexpr size_t kN = 10'000'000;
    auto cloud = makeSyntheticLargeCloud(kN, true, Device::CPU);
    auto engine = lfs::rendering::RenderingEngine::create();
    ASSERT_NE(engine, nullptr);

    lfs::rendering::PointCloudRenderRequest req{};
    req.frame_view.size = {1920, 1080};
    req.frame_view.focal_length_mm = 35.0f;
    req.frame_view.near_plane = 0.1f;
    req.frame_view.far_plane = 500.0f;
    req.frame_view.translation = {0.0f, 45.0f, 95.0f};
    req.frame_view.rotation = glm::mat3(glm::lookAt(req.frame_view.translation, glm::vec3(0.0f, 4.0f, 0.0f), glm::vec3(0, 1, 0)));
    req.render.voxel_size = 0.05f;
    req.render.scaling_modifier = 1.0f;

    const auto t0 = Clock::now();
    auto r0 = engine->renderPointCloudImage(cloud, req);
    ASSERT_TRUE(r0.has_value()) << r0.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto t1 = Clock::now();

    constexpr int kFrames = 10;
    const auto t2 = Clock::now();
    for (int f = 0; f < kFrames; ++f) {
        req.frame_view.translation.x = static_cast<float>(f) * 1.5f;
        auto r = engine->renderPointCloudImage(cloud, req);
        ASSERT_TRUE(r.has_value()) << r.error();
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto t3 = Clock::now();

    // Near-camera point stress test (one point 1 cm in front of camera)
    auto near_cloud = makeSyntheticLargeCloud(1'000'000, true, Device::CUDA);
    std::vector<float> near_pt{0.0f, 0.0f, -0.005f};
    Tensor near_t = Tensor::from_vector(near_pt, {1, 3}, Device::CUDA);
    near_cloud.means.slice(0, 0, 1).copy_from(near_t);
    req.frame_view.translation = {0.0f, 0.0f, 0.0f};
    req.frame_view.rotation = glm::mat3(1.0f);
    req.render.voxel_size = 0.1f;
    const auto t_near0 = Clock::now();
    auto r_near = engine->renderPointCloudImage(near_cloud, req);
    ASSERT_TRUE(r_near.has_value()) << r_near.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto t_near1 = Clock::now();

    std::cout << std::fixed << std::setprecision(2)
              << "[BENCH] CUDA pcraster 10M CPU cloud 1920x1080: first=" << elapsedMs(t0, t1)
              << " ms | steady=" << (elapsedMs(t2, t3) / kFrames) << " ms/frame ("
              << (1000.0 / (elapsedMs(t2, t3) / kFrames)) << " FPS) | near_point_1M="
              << elapsedMs(t_near0, t_near1) << " ms\n";
}

TEST(PointCloudLargeScale, DISABLED_BenchmarkTrainingInit) {
    LFS_CUDA_CASE_OR_SKIP();
    constexpr size_t kN = 1'000'000;
    auto cloud = makeSyntheticLargeCloud(kN, true, Device::CPU);
    Tensor center = Tensor::zeros({3}, Device::CPU, DataType::Float32);

    auto run_init = [&](const char* name, const std::string& strategy, int capacity) {
        lfs::core::param::TrainingParameters params;
        params.optimization.strategy = strategy;
        params.optimization.sh_degree = 3;
        params.optimization.max_cap = capacity;

        const auto t0 = Clock::now();
        auto splat = lfs::core::init_model_from_pointcloud(params, center, cloud, capacity);
        ASSERT_TRUE(splat.has_value()) << splat.error();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto t1 = Clock::now();
        std::cout << std::fixed << std::setprecision(2)
                  << "[BENCH] init_model_from_pointcloud 1M (" << name << "): "
                  << elapsedMs(t0, t1) << " ms\n";
    };

    run_init("mrnf cap=1M", "mrnf", static_cast<int>(kN));
    run_init("mcmc cap=1M", "mcmc", static_cast<int>(kN));
    run_init("mrnf cap=0 ", "mrnf", 0);

    // Also 5M MRNF and 5M MCMC
    auto cloud5m = makeSyntheticLargeCloud(5'000'000, true, Device::CPU);
    for (const std::string& strat : {std::string("mrnf"), std::string("mcmc")}) {
        lfs::core::param::TrainingParameters params;
        params.optimization.strategy = strat;
        params.optimization.sh_degree = 3;
        params.optimization.max_cap = 5'000'000;
        const auto t0 = Clock::now();
        auto splat = lfs::core::init_model_from_pointcloud(params, center, cloud5m, 5'000'000);
        ASSERT_TRUE(splat.has_value()) << splat.error();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto t1 = Clock::now();
        std::cout << std::fixed << std::setprecision(2)
                  << "[BENCH] init_model_from_pointcloud 5M (" << strat << " cap=5M): "
                  << elapsedMs(t0, t1) << " ms\n";
    }
}

TEST(PointCloudLargeScale, DISABLED_BenchmarkPlyLoaderAndColmapBin) {
    LFS_CUDA_CASE_OR_SKIP();
    // 1) Standalone PLYLoader::load (10M points)
    constexpr size_t kN = 10'000'000;
    const auto ply_path = std::filesystem::temp_directory_path() / "lfs_bench_10m_standalone.ply";
    {
        auto cloud = makeSyntheticLargeCloud(kN, true, Device::CPU);
        writeBinaryPly(ply_path, cloud);
    }
    {
        lfs::io::PLYLoader loader;
        const auto t0 = Clock::now();
        auto loaded = loader.load(ply_path, {});
        ASSERT_TRUE(loaded.has_value()) << loaded.error().format();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto t1 = Clock::now();
        std::cout << std::fixed << std::setprecision(2)
                  << "[BENCH] PLYLoader::load 10M standalone PLY -> SplatData: "
                  << elapsedMs(t0, t1) << " ms\n";
    }
    std::error_code ec;
    std::filesystem::remove(ply_path, ec);

    // 2) COLMAP points3D.bin (5M points, 0 track elements)
    constexpr size_t kColmapN = 5'000'000;
    const auto colmap_dir = std::filesystem::temp_directory_path() / "lfs_bench_colmap_5m";
    std::filesystem::create_directories(colmap_dir / "sparse" / "0", ec);
    const auto pts_path = colmap_dir / "sparse" / "0" / "points3D.bin";
    {
        auto cloud = makeSyntheticLargeCloud(kColmapN, true, Device::CPU);
        const float* pos = cloud.means.ptr<float>();
        const uint8_t* col = cloud.colors.ptr<uint8_t>();
        std::ofstream out(pts_path, std::ios::binary);
        ASSERT_TRUE(out.is_open());
        const uint64_t count = kColmapN;
        out.write(reinterpret_cast<const char*>(&count), sizeof(count));
        constexpr size_t kChunk = 1 << 16;
        constexpr size_t kRecBytes = 8 + 24 + 3 + 8 + 8; // 51 bytes (track_len = 0)
        std::vector<uint8_t> buf(kChunk * kRecBytes);
        for (size_t base = 0; base < kColmapN; base += kChunk) {
            const size_t cnt = std::min(kChunk, kColmapN - base);
            for (size_t i = 0; i < cnt; ++i) {
                const size_t idx = base + i;
                uint8_t* dst = buf.data() + i * kRecBytes;
                const uint64_t pid = idx + 1;
                const double xyz[3] = {pos[3 * idx], pos[3 * idx + 1], pos[3 * idx + 2]};
                const double err = 0.5;
                const uint64_t track_len = 0;
                std::memcpy(dst + 0, &pid, 8);
                std::memcpy(dst + 8, xyz, 24);
                std::memcpy(dst + 32, col + 3 * idx, 3);
                std::memcpy(dst + 35, &err, 8);
                std::memcpy(dst + 43, &track_len, 8);
            }
            out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(cnt * kRecBytes));
        }
        ASSERT_TRUE(out.good());
    }
    {
        const auto t0 = Clock::now();
        auto pc = lfs::io::read_colmap_point_cloud(colmap_dir / "sparse" / "0");
        const auto t1 = Clock::now();
        ASSERT_TRUE(pc.has_value()) << pc.error().format();
        ASSERT_EQ(static_cast<size_t>(pc->value.size()), kColmapN);
        std::cout << std::fixed << std::setprecision(2)
                  << "[BENCH] read_colmap_point_cloud (points3D.bin) 5M: "
                  << elapsedMs(t0, t1) << " ms ("
                  << (static_cast<double>(kColmapN) / (elapsedMs(t0, t1) * 1000.0)) << " M pts/s)\n";
    }
    std::filesystem::remove_all(colmap_dir, ec);
}

TEST(PointCloudLargeScale, ScenePointCloudBoundsCacheInvalidation) {
    LFS_CUDA_CASE_OR_SKIP();
    for (const Device dev : {Device::CPU, Device::CUDA}) {
        Tensor means = Tensor::from_vector(
            {-2.0f, -3.0f, -4.0f, 5.0f, 6.0f, 7.0f, 0.0f, 1.0f, 2.0f}, {3, 3}, dev);
        Tensor colors = Tensor::full({3, 3}, uint8_t{200}, dev, DataType::UInt8);
        auto pc = std::make_shared<PointCloud>(means, colors);
        EXPECT_EQ(pc->render_cache_revision, 0u);
        pc->render_cache_revision = 1;

        lfs::core::Scene scene;
        const auto id = scene.addPointCloud("cloud", pc);
        ASSERT_NE(id, lfs::core::NULL_NODE);

        glm::vec3 lo(0.0f), hi(0.0f);
        ASSERT_TRUE(scene.getNodeBounds(id, lo, hi));
        EXPECT_FLOAT_EQ(lo.x, -2.0f);
        EXPECT_FLOAT_EQ(lo.y, -3.0f);
        EXPECT_FLOAT_EQ(lo.z, -4.0f);
        EXPECT_FLOAT_EQ(hi.x, 5.0f);
        EXPECT_FLOAT_EQ(hi.y, 6.0f);
        EXPECT_FLOAT_EQ(hi.z, 7.0f);

        // Mutate means in place and bump render_cache_revision -> cache must invalidate.
        Tensor updated = Tensor::from_vector(
            {-10.0f, 0.0f, 0.0f, 12.0f, 8.0f, 9.0f, 1.0f, 2.0f, 3.0f}, {3, 3}, dev);
        pc->means.copy_from(updated);
        ++pc->render_cache_revision;
        ASSERT_TRUE(scene.getNodeBounds(id, lo, hi));
        EXPECT_FLOAT_EQ(lo.x, -10.0f);
        EXPECT_FLOAT_EQ(hi.x, 12.0f);
        EXPECT_FLOAT_EQ(hi.z, 9.0f);

        // Mutable revision == 0 must never serve stale bounds.
        pc->render_cache_revision = 0;
        Tensor updated2 = Tensor::from_vector(
            {-20.0f, -1.0f, -2.0f, 3.0f, 4.0f, 5.0f, 0.0f, 0.0f, 0.0f}, {3, 3}, dev);
        pc->means.copy_from(updated2);
        ASSERT_TRUE(scene.getNodeBounds(id, lo, hi));
        EXPECT_FLOAT_EQ(lo.x, -20.0f);
        EXPECT_FLOAT_EQ(hi.x, 3.0f);
    }
}

TEST(PointCloudLargeScale, BinaryPlyFastPathParityAndErrors) {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "lfs_test_ply_fast_path";
    std::error_code ec;
    std::filesystem::create_directories(tmp_dir, ec);

    // 1) Reversed f64 positions + f32 colors + f64 normals + extra dummy scalar column
    {
        const auto p = tmp_dir / "exotic_layout.ply";
        std::ofstream out(p, std::ios::binary);
        ASSERT_TRUE(out.is_open());
        const std::string hdr =
            "ply\n"
            "format binary_little_endian 1.0\n"
            "element vertex 4\n"
            "property float intensity\n"
            "property double z\n"
            "property double y\n"
            "property double x\n"
            "property float blue\n"
            "property float green\n"
            "property float red\n"
            "property double nz\n"
            "property double ny\n"
            "property double nx\n"
            "end_header\n";
        out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        for (int i = 0; i < 4; ++i) {
            const float intensity = 42.0f;
            const double z = 3.0 + i, y = 2.0 + i, x = 1.0 + i;
            const float b = 1.0f, g = 0.5f, r = 0.0f;
            const double nz = 0.0, ny = 1.0, nx = -1.0;
            out.write(reinterpret_cast<const char*>(&intensity), 4);
            out.write(reinterpret_cast<const char*>(&z), 8);
            out.write(reinterpret_cast<const char*>(&y), 8);
            out.write(reinterpret_cast<const char*>(&x), 8);
            out.write(reinterpret_cast<const char*>(&b), 4);
            out.write(reinterpret_cast<const char*>(&g), 4);
            out.write(reinterpret_cast<const char*>(&r), 4);
            out.write(reinterpret_cast<const char*>(&nz), 8);
            out.write(reinterpret_cast<const char*>(&ny), 8);
            out.write(reinterpret_cast<const char*>(&nx), 8);
        }
        out.close();

        auto loaded = lfs::io::load_ply_point_cloud(p);
        ASSERT_TRUE(loaded.has_value()) << loaded.error();
        EXPECT_EQ(loaded->size(), 4);
        EXPECT_EQ(loaded->render_cache_revision, 1u);
        const float* pos = loaded->means.ptr<float>();
        const uint8_t* col = loaded->colors.ptr<uint8_t>();
        const float* nrm = loaded->normals.ptr<float>();
        ASSERT_TRUE(loaded->normals.is_valid());
        for (int i = 0; i < 4; ++i) {
            EXPECT_FLOAT_EQ(pos[i * 3 + 0], 1.0f + i);
            EXPECT_FLOAT_EQ(pos[i * 3 + 1], 2.0f + i);
            EXPECT_FLOAT_EQ(pos[i * 3 + 2], 3.0f + i);
            EXPECT_EQ(col[i * 3 + 0], 0u);
            EXPECT_EQ(col[i * 3 + 1], 127u);
            EXPECT_EQ(col[i * 3 + 2], 255u);
            EXPECT_FLOAT_EQ(nrm[i * 3 + 0], -1.0f);
            EXPECT_FLOAT_EQ(nrm[i * 3 + 1], 1.0f);
            EXPECT_FLOAT_EQ(nrm[i * 3 + 2], 0.0f);
        }
    }

    // 2) Truncated body error
    {
        const auto p = tmp_dir / "truncated.ply";
        std::ofstream out(p, std::ios::binary);
        const std::string hdr =
            "ply\nformat binary_little_endian 1.0\nelement vertex 10\n"
            "property float x\nproperty float y\nproperty float z\nend_header\n";
        out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        const float pt[3] = {1.0f, 2.0f, 3.0f};
        out.write(reinterpret_cast<const char*>(pt), sizeof(pt));
        out.close();
        auto loaded = lfs::io::load_ply_point_cloud(p);
        ASSERT_FALSE(loaded.has_value());
        EXPECT_NE(loaded.error().find("truncated"), std::string::npos);
    }

    // 3) Non-finite position rejected with flat_index=0
    {
        const auto p = tmp_dir / "nan_pos.ply";
        std::ofstream out(p, std::ios::binary);
        const std::string hdr =
            "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
            "property float x\nproperty float y\nproperty float z\nend_header\n";
        out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        const float pt[3] = {std::numeric_limits<float>::quiet_NaN(), 2.0f, 3.0f};
        out.write(reinterpret_cast<const char*>(pt), sizeof(pt));
        out.close();
        auto loaded = lfs::io::load_ply_point_cloud(p);
        ASSERT_FALSE(loaded.has_value());
        EXPECT_NE(loaded.error().find("flat_index=0"), std::string::npos);
    }

    std::filesystem::remove_all(tmp_dir, ec);
}

TEST(PointCloudLargeScale, ColmapBinaryDirectReaderParityAndErrors) {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "lfs_test_colmap_direct";
    std::error_code ec;
    std::filesystem::create_directories(tmp_dir, ec);

    auto write_points = [&](const std::filesystem::path& dir,
                            const std::vector<std::tuple<uint64_t, double, uint8_t>>& recs,
                            bool trailing_byte = false) {
        std::filesystem::create_directories(dir, ec);
        std::ofstream out(dir / "points3D.bin", std::ios::binary);
        const uint64_t n = recs.size();
        out.write(reinterpret_cast<const char*>(&n), 8);
        for (const auto& [pid, x, r] : recs) {
            const double xyz[3] = {x, x + 1.0, x + 2.0};
            const uint8_t rgb[3] = {r, static_cast<uint8_t>(r + 1), static_cast<uint8_t>(r + 2)};
            const double err = 0.25;
            const uint64_t track_len = 0;
            out.write(reinterpret_cast<const char*>(&pid), 8);
            out.write(reinterpret_cast<const char*>(xyz), 24);
            out.write(reinterpret_cast<const char*>(rgb), 3);
            out.write(reinterpret_cast<const char*>(&err), 8);
            out.write(reinterpret_cast<const char*>(&track_len), 8);
        }
        if (trailing_byte) {
            const char junk = 0x55;
            out.write(&junk, 1);
        }
    };

    // Unsorted unique IDs + one NaN skipped
    write_points(tmp_dir / "unsorted",
                 {{10, 1.0, 50}, {3, std::numeric_limits<double>::quiet_NaN(), 0}, {5, 2.0, 80}});
    {
        auto r = lfs::io::read_colmap_point_cloud(tmp_dir / "unsorted");
        ASSERT_TRUE(r.has_value()) << r.error().format();
        EXPECT_EQ(r->value.size(), 2);
        EXPECT_EQ(r->warnings.size(), 1u);
        const float* p = r->value.means.ptr<float>();
        EXPECT_FLOAT_EQ(p[0], 1.0f);
        EXPECT_FLOAT_EQ(p[3], 2.0f);
    }

    // Duplicate IDs rejected
    write_points(tmp_dir / "dup", {{7, 1.0, 10}, {7, 2.0, 20}});
    {
        auto r = lfs::io::read_colmap_point_cloud(tmp_dir / "dup");
        EXPECT_FALSE(r.has_value());
    }

    // Trailing bytes rejected
    write_points(tmp_dir / "trailing", {{1, 1.0, 10}}, true);
    {
        auto r = lfs::io::read_colmap_point_cloud(tmp_dir / "trailing");
        EXPECT_FALSE(r.has_value());
    }

    std::filesystem::remove_all(tmp_dir, ec);
}

TEST(PointCloudLargeScale, GpuMeanKnnDistancesMatchesCpuReference) {
    LFS_CUDA_CASE_OR_SKIP();
    constexpr size_t kN = 2048;
    std::vector<float> coords(kN * 3);
    uint64_t s = 0x123456789ABCDEFULL;
    auto next_f = [&]() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return static_cast<float>((s * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f) * 20.0f - 10.0f;
    };
    for (size_t i = 0; i < kN * 3; ++i) {
        coords[i] = next_f();
    }
    // Inject exact duplicate points to test coincident-point handling.
    coords[3 * 10 + 0] = coords[3 * 5 + 0];
    coords[3 * 10 + 1] = coords[3 * 5 + 1];
    coords[3 * 10 + 2] = coords[3 * 5 + 2];

    Tensor means_gpu = Tensor::from_vector(coords, {kN, 3}, Device::CUDA);
    Tensor out_gpu = Tensor::empty({kN}, Device::CUDA, DataType::Float32);
    lfs::core::cuda::mean_knn_distances(means_gpu, out_gpu);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got = out_gpu.cpu().to_vector();

    for (size_t i = 0; i < kN; ++i) {
        float best[4] = {INFINITY, INFINITY, INFINITY, INFINITY};
        const float px = coords[3 * i + 0], py = coords[3 * i + 1], pz = coords[3 * i + 2];
        for (size_t j = 0; j < kN; ++j) {
            const float dx = px - coords[3 * j + 0];
            const float dy = py - coords[3 * j + 1];
            const float dz = pz - coords[3 * j + 2];
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best[3]) {
                best[3] = d2;
                std::sort(best, best + 4);
            }
        }
        float sum = 0.0f;
        int cnt = 0;
        for (int k = 0; k < 4 && cnt < 3; ++k) {
            if (best[k] > 1e-8f) {
                sum += std::sqrt(best[k]);
                ++cnt;
            }
        }
        const float expected = cnt > 0 ? sum / cnt : 0.01f;
        ASSERT_NEAR(got[i], expected, 1e-4f) << "mismatch at point " << i;
    }
}

TEST(PointCloudLargeScale, CudaPointCloudRasterU8ParityAndNearClamp) {
    LFS_CUDA_CASE_OR_SKIP();
    constexpr int kW = 128;
    constexpr int kH = 64;
    std::vector<float> pos = {0.0f, 0.0f, -3.0f, 0.5f, 0.25f, -4.0f, -0.5f, -0.25f, -5.0f};
    std::vector<uint8_t> col_u8 = {255, 64, 12, 10, 200, 150, 128, 128, 255};
    std::vector<float> col_f32(col_u8.size());
    for (size_t i = 0; i < col_u8.size(); ++i) {
        col_f32[i] = static_cast<float>(col_u8[i]) / 255.0f;
    }

    Tensor pos_gpu = Tensor::from_vector(pos, {3, 3}, Device::CUDA);
    Tensor u8_gpu = Tensor::empty({3, 3}, Device::CPU, DataType::UInt8);
    std::memcpy(u8_gpu.ptr<uint8_t>(), col_u8.data(), col_u8.size());
    u8_gpu = u8_gpu.cuda();
    Tensor f32_gpu = Tensor::from_vector(col_f32, {3, 3}, Device::CUDA);

    const glm::mat4 view(1.0f);
    const glm::mat4 proj = lfs::rendering::createProjectionMatrix({kW, kH}, 60.0f, false, 1.0f, 0.1f, 100.0f);

    auto run = [&](bool use_u8) {
        Tensor img = Tensor::empty({3, kH, kW}, Device::CUDA, DataType::Float32);
        Tensor dep = Tensor::empty({1, kH, kW}, Device::CUDA, DataType::Float32);
        lfs::rendering::pcraster::LaunchParams p{};
        p.positions = pos_gpu.ptr<float>();
        p.colors = use_u8 ? nullptr : f32_gpu.ptr<float>();
        p.colors_u8 = use_u8 ? u8_gpu.ptr<uint8_t>() : nullptr;
        p.n_points = 3;
        std::copy_n(glm::value_ptr(view), 16, p.view);
        std::copy_n(glm::value_ptr(proj), 16, p.view_proj);
        p.width = kW;
        p.height = kH;
        p.channels = 3;
        p.focal_y = 55.0f;
        p.voxel_size = 0.08f;
        p.scaling_modifier = 1.0f;
        p.far_plane = 100.0f;
        p.bg_a = 1.0f;
        p.image = img.ptr<float>();
        p.depth = dep.ptr<float>();
        p.stream = img.stream();
        EXPECT_EQ(lfs::rendering::pcraster::launchPointCloudRaster(p), cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(p.stream), cudaSuccess);
        return img.cpu().to_vector();
    };

    const auto img_u8 = run(true);
    const auto img_f32 = run(false);
    ASSERT_EQ(img_u8.size(), img_f32.size());
    for (size_t i = 0; i < img_u8.size(); ++i) {
        ASSERT_FLOAT_EQ(img_u8[i], img_f32[i]) << "pixel index " << i;
    }

    // Near-camera point stress: radius must be clamped and complete quickly.
    Tensor near_pos = Tensor::from_vector({0.0f, 0.0f, -0.002f}, {1, 3}, Device::CUDA);
    Tensor near_col = Tensor::from_vector({1.0f, 0.0f, 0.0f}, {1, 3}, Device::CUDA);
    Tensor img = Tensor::empty({3, 256, 256}, Device::CUDA, DataType::Float32);
    Tensor dep = Tensor::empty({1, 256, 256}, Device::CUDA, DataType::Float32);
    const glm::mat4 proj_near = lfs::rendering::createProjectionMatrix({256, 256}, 60.0f, false, 1.0f, 0.001f, 100.0f);
    lfs::rendering::pcraster::LaunchParams p{};
    p.positions = near_pos.ptr<float>();
    p.colors = near_col.ptr<float>();
    p.n_points = 1;
    std::copy_n(glm::value_ptr(view), 16, p.view);
    std::copy_n(glm::value_ptr(proj_near), 16, p.view_proj);
    p.width = 256;
    p.height = 256;
    p.channels = 3;
    p.focal_y = 221.0f;
    p.voxel_size = 0.5f;
    p.scaling_modifier = 1.0f;
    p.far_plane = 100.0f;
    p.bg_a = 1.0f;
    p.image = img.ptr<float>();
    p.depth = dep.ptr<float>();
    p.stream = img.stream();
    ASSERT_EQ(lfs::rendering::pcraster::launchPointCloudRaster(p), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(p.stream), cudaSuccess);
    const auto out = img.cpu().to_vector();
    // Center pixel is red; corner (0, 0) is background because disk radius is clamped to 32 px.
    EXPECT_FLOAT_EQ(out[128 * 256 + 128], 1.0f);
    EXPECT_FLOAT_EQ(out[0], 0.0f);
}

TEST(PointCloudLargeScale, InitModelFromPointCloudCapacityZeroAndMcmc) {
    constexpr size_t kN = 1024;
    auto cloud = makeSyntheticLargeCloud(kN, true, Device::CPU);
    Tensor center = Tensor::zeros({3}, Device::CPU, DataType::Float32);

    for (const std::pair<std::string, int>& cfg :
         std::vector<std::pair<std::string, int>>{{"mcmc", 0}, {"mrnf", 0}, {"mcmc", 1024}}) {
        lfs::core::param::TrainingParameters params;
        params.optimization.strategy = cfg.first;
        params.optimization.sh_degree = 3;
        params.optimization.max_cap = cfg.second;

        auto splat = lfs::core::init_model_from_pointcloud(params, center, cloud, cfg.second);
        ASSERT_TRUE(splat.has_value()) << splat.error();
        EXPECT_EQ(splat->size(), kN);
        const auto sh0 = splat->sh0().cpu();
        const auto rot = splat->rotation_raw().cpu();
        const auto scales = splat->scaling_raw().cpu();
        const float* s0 = sh0.ptr<float>();
        const float* r = rot.ptr<float>();
        const float* sc = scales.ptr<float>();
        const uint8_t* c = cloud.colors.ptr<uint8_t>();
        constexpr float kSH0 = 0.28209479177387814f;
        for (size_t i = 0; i < 16; ++i) {
            EXPECT_NEAR(s0[i * 3 + 0], (static_cast<float>(c[i * 3 + 0]) / 255.0f - 0.5f) / kSH0, 1e-4f);
            EXPECT_FLOAT_EQ(r[i * 4 + 0], 1.0f);
            EXPECT_FLOAT_EQ(r[i * 4 + 1], 0.0f);
            EXPECT_TRUE(std::isfinite(sc[i * 3 + 0]));
        }
    }
}

TEST(PointCloudLargeScale, VulkanSpatialChunksCorrectnessAndLodCoverage) {
    if (!SDL_InitSubSystem(SDL_INIT_VIDEO)) {
        GTEST_SKIP() << SDL_GetError();
    }
    SDL_Window* window = SDL_CreateWindow("PC spatial test", 512, 256, SDL_WINDOW_VULKAN | SDL_WINDOW_HIDDEN);
    if (!window) {
        SDL_QuitSubSystem(SDL_INIT_VIDEO);
        GTEST_SKIP() << SDL_GetError();
    }
    auto context = std::make_unique<lfs::vis::VulkanContext>();
    if (!context->init(window, 512, 256)) {
        SDL_DestroyWindow(window);
        SDL_QuitSubSystem(SDL_INIT_VIDEO);
        GTEST_SKIP() << context->lastError();
    }

    // Build 200,000 points (> kPointCloudChunkThreshold = 131,072) across two disjoint slabs:
    // Node 0 (first 100k): dense red wall at x in [-4, -0.5], y in [-2, 2], z = -8.
    // Node 1 (last 100k): dense blue wall at x in [0.5, 4], y in [-2, 2], z = -8.
    constexpr size_t kHalf = 100'000;
    constexpr size_t kN = kHalf * 2;
    Tensor pos = Tensor::empty({kN, 3}, Device::CPU, DataType::Float32);
    Tensor col_u8 = Tensor::empty({kN, 3}, Device::CPU, DataType::UInt8);
    Tensor col_f32 = Tensor::empty({kN, 3}, Device::CPU, DataType::Float32);
    Tensor idx = Tensor::empty({kN}, Device::CPU, DataType::Int32);
    float* pp = pos.ptr<float>();
    uint8_t* cu = col_u8.ptr<uint8_t>();
    float* cf = col_f32.ptr<float>();
    int32_t* ti = idx.ptr<int32_t>();

    constexpr int kGridX = 400;
    constexpr int kGridY = 250;
    for (size_t i = 0; i < kHalf; ++i) {
        const float u = static_cast<float>(i % kGridX) / static_cast<float>(kGridX - 1);
        const float v = static_cast<float>(i / kGridX) / static_cast<float>(kGridY - 1);
        // Node 0 (left red slab)
        pp[i * 3 + 0] = -4.0f + u * 3.5f;
        pp[i * 3 + 1] = -2.0f + v * 4.0f;
        pp[i * 3 + 2] = -8.0f;
        cu[i * 3 + 0] = 220;
        cu[i * 3 + 1] = 30;
        cu[i * 3 + 2] = 20;
        cf[i * 3 + 0] = 220.0f / 255.0f;
        cf[i * 3 + 1] = 30.0f / 255.0f;
        cf[i * 3 + 2] = 20.0f / 255.0f;
        ti[i] = 0;

        // Node 1 (right blue slab)
        const size_t j = kHalf + i;
        pp[j * 3 + 0] = 0.5f + u * 3.5f;
        pp[j * 3 + 1] = -2.0f + v * 4.0f;
        pp[j * 3 + 2] = -8.0f;
        cu[j * 3 + 0] = 20;
        cu[j * 3 + 1] = 40;
        cu[j * 3 + 2] = 230;
        cf[j * 3 + 0] = 20.0f / 255.0f;
        cf[j * 3 + 1] = 40.0f / 255.0f;
        cf[j * 3 + 2] = 230.0f / 255.0f;
        ti[j] = 1;
    }

    constexpr int kW = 512;
    constexpr int kH = 256;
    glm::mat4 proj = glm::perspective(glm::radians(60.0f), float(kW) / float(kH), 0.1f, 100.0f);
    proj[1][1] *= -1.0f;
    const glm::mat4 view(1.0f);
    const std::vector<glm::mat4> transforms = {glm::mat4(1.0f), glm::mat4(1.0f)};
    const std::vector<bool> vis_both = {true, true};
    const std::vector<bool> vis_left_only = {true, false};

    auto renderer = std::make_unique<lfs::vis::PointCloudVulkanRenderer>();
    lfs::vis::PointCloudVulkanRenderer::RenderRequest req{};
    req.positions = &pos;
    req.colors = &col_u8;
    req.positions_revision = 1;
    req.colors_revision = 1;
    req.model_transforms = &transforms;
    req.transform_indices = &idx;
    req.node_visibility_mask = &vis_both;
    req.size = {kW, kH};
    req.focal_y = 0.5f * kH / std::tan(glm::radians(30.0f));
    req.voxel_size = 0.04f;
    req.view = view;
    req.view_projection = proj * view;

    auto count_rgb = [&](const Tensor& img) {
        const float* p = img.ptr<float>();
        int red_px = 0, blue_px = 0;
        for (int i = 0; i < kW * kH; ++i) {
            const float r = p[3 * i + 0], g = p[3 * i + 1], b = p[3 * i + 2];
            if (r > 0.7f && b < 0.25f)
                ++red_px;
            if (b > 0.7f && r < 0.25f)
                ++blue_px;
        }
        return std::pair<int, int>{red_px, blue_px};
    };

    // 1) Exact (disable_lod = true) vs LOD ON coverage parity
    req.disable_lod = true;
    ASSERT_TRUE(renderer->render(*context, req, kTarget).has_value());
    auto exact_img = renderer->readOutputImage(*context, kTarget);
    ASSERT_TRUE(exact_img.has_value());
    const auto [exact_red, exact_blue] = count_rgb(**exact_img);
    EXPECT_GT(exact_red, 5000);
    EXPECT_GT(exact_blue, 5000);

    req.disable_lod = false;
    ASSERT_TRUE(renderer->render(*context, req, kTarget).has_value());
    auto lod_img = renderer->readOutputImage(*context, kTarget);
    ASSERT_TRUE(lod_img.has_value());
    const auto [lod_red, lod_blue] = count_rgb(**lod_img);
    const double red_cov = 100.0 * static_cast<double>(lod_red) / static_cast<double>(exact_red);
    const double blue_cov = 100.0 * static_cast<double>(lod_blue) / static_cast<double>(exact_blue);
    std::cout << std::fixed << std::setprecision(2)
              << "[CHECK] Spatial LOD coverage vs exact: red=" << red_cov
              << "% (" << lod_red << "/" << exact_red << "), blue=" << blue_cov
              << "% (" << lod_blue << "/" << exact_blue << ")\n";
    EXPECT_GT(red_cov, 99.0);
    EXPECT_GT(blue_cov, 99.0);

    // 2) UInt8 vs Float32 packed color parity
    req.disable_lod = true;
    req.colors = &col_f32;
    req.colors_revision = 2;
    ASSERT_TRUE(renderer->render(*context, req, kTarget).has_value());
    auto f32_img = renderer->readOutputImage(*context, kTarget);
    ASSERT_TRUE(f32_img.has_value());
    const float* a = (*exact_img)->ptr<float>();
    const float* b = (*f32_img)->ptr<float>();
    for (int i = 0; i < kW * kH * 3; ++i) {
        ASSERT_NEAR(a[i], b[i], 1.5f / 255.0f) << "color parity mismatch at " << i;
    }

    // 3) Per-node visibility mask hides right blue slab cleanly
    req.node_visibility_mask = &vis_left_only;
    ASSERT_TRUE(renderer->render(*context, req, kTarget).has_value());
    auto left_img = renderer->readOutputImage(*context, kTarget);
    ASSERT_TRUE(left_img.has_value());
    const auto [vis_red, vis_blue] = count_rgb(**left_img);
    EXPECT_GT(vis_red, 5000);
    EXPECT_EQ(vis_blue, 0);
    req.node_visibility_mask = &vis_both;

    // 4) Deleted mask removes node 0 via PointOrder indirection after Morton reordering
    Tensor del_mask = Tensor::zeros({kN}, Device::CPU, DataType::UInt8);
    std::memset(del_mask.ptr<uint8_t>(), 1, kHalf);
    req.deleted_mask = &del_mask;
    req.deleted_mask_revision = 1;
    ASSERT_TRUE(renderer->render(*context, req, kTarget).has_value());
    auto del_img = renderer->readOutputImage(*context, kTarget);
    ASSERT_TRUE(del_img.has_value());
    const auto [del_red, del_blue] = count_rgb(**del_img);
    EXPECT_EQ(del_red, 0);
    EXPECT_GT(del_blue, 5000);
    req.deleted_mask = nullptr;
    req.deleted_mask_revision = 0;

    // 5) Cropbox culling keeps only right slab
    lfs::vis::PointCloudVulkanRenderer::CropBox crop{};
    crop.min = {0.0f, -3.0f, -9.0f};
    crop.max = {5.0f, 3.0f, -7.0f};
    req.crop = crop;
    ASSERT_TRUE(renderer->render(*context, req, kTarget).has_value());
    auto crop_img = renderer->readOutputImage(*context, kTarget);
    ASSERT_TRUE(crop_img.has_value());
    const auto [crop_red, crop_blue] = count_rgb(**crop_img);
    EXPECT_EQ(crop_red, 0);
    EXPECT_GT(crop_blue, 5000);

    renderer.reset();
    ASSERT_TRUE(context->deviceWaitIdle());
    context.reset();
    SDL_DestroyWindow(window);
    SDL_QuitSubSystem(SDL_INIT_VIDEO);
}

TEST(PointCloudLargeScale, VulkanSpatialLinearTransitionsAndDescriptorReuse) {
    if (!SDL_InitSubSystem(SDL_INIT_VIDEO)) {
        GTEST_SKIP() << SDL_GetError();
    }
    SDL_Window* window = SDL_CreateWindow("PC descriptor ABA test", 512, 256, SDL_WINDOW_VULKAN | SDL_WINDOW_HIDDEN);
    if (!window) {
        SDL_QuitSubSystem(SDL_INIT_VIDEO);
        GTEST_SKIP() << SDL_GetError();
    }
    auto context = std::make_unique<lfs::vis::VulkanContext>();
    if (!context->init(window, 512, 256)) {
        SDL_DestroyWindow(window);
        SDL_QuitSubSystem(SDL_INIT_VIDEO);
        GTEST_SKIP() << context->lastError();
    }

    // Simulate live SLAM 2-node cloud (> kPointCloudChunkThreshold) alternating between
    // full rebuilds, partial-dirty linear updates, transform/visibility updates, and async
    // depth sampling while orbiting.
    constexpr size_t kHalf = 80'000;
    constexpr size_t kN = kHalf * 2;
    Tensor pos = Tensor::empty({kN, 3}, Device::CPU, DataType::Float32);
    Tensor col = Tensor::empty({kN, 3}, Device::CPU, DataType::UInt8);
    Tensor idx = Tensor::empty({kN}, Device::CPU, DataType::Int32);
    float* pp = pos.ptr<float>();
    uint8_t* cu = col.ptr<uint8_t>();
    int32_t* ti = idx.ptr<int32_t>();

    constexpr int kGridX = 400;
    constexpr int kGridY = 200;
    for (size_t i = 0; i < kHalf; ++i) {
        const float u = static_cast<float>(i % kGridX) / static_cast<float>(kGridX - 1);
        const float v = static_cast<float>(i / kGridX) / static_cast<float>(kGridY - 1);
        pp[i * 3 + 0] = -3.5f + u * 3.0f;
        pp[i * 3 + 1] = -1.8f + v * 3.6f;
        pp[i * 3 + 2] = -7.0f;
        cu[i * 3 + 0] = 225;
        cu[i * 3 + 1] = 35;
        cu[i * 3 + 2] = 25;
        ti[i] = 0;

        const size_t j = kHalf + i;
        pp[j * 3 + 0] = 0.5f + u * 3.0f;
        pp[j * 3 + 1] = -1.8f + v * 3.6f;
        pp[j * 3 + 2] = -7.0f;
        cu[j * 3 + 0] = 25;
        cu[j * 3 + 1] = 45;
        cu[j * 3 + 2] = 230;
        ti[j] = 1;
    }

    constexpr int kW = 512;
    constexpr int kH = 256;
    glm::mat4 proj = glm::perspective(glm::radians(60.0f), float(kW) / float(kH), 0.1f, 100.0f);
    proj[1][1] *= -1.0f;

    std::vector<glm::mat4> transforms = {glm::mat4(1.0f), glm::mat4(1.0f)};
    std::vector<bool> vis = {true, true};
    std::vector<std::pair<size_t, size_t>> dirty_ranges;

    auto renderer = std::make_unique<lfs::vis::PointCloudVulkanRenderer>();
    lfs::vis::PointCloudVulkanRenderer::RenderRequest req{};
    req.positions = &pos;
    req.colors = &col;
    req.positions_revision = 1;
    req.colors_revision = 1;
    req.model_transforms = &transforms;
    req.transform_indices = &idx;
    req.node_visibility_mask = &vis;
    req.size = {kW, kH};
    req.focal_y = 0.5f * kH / std::tan(glm::radians(30.0f));
    req.voxel_size = 0.045f;
    req.view = glm::mat4(1.0f);
    req.view_projection = proj * req.view;

    // 1) Initial spatial-chunked build
    ASSERT_TRUE(renderer->render(*context, req, kTarget).has_value());

    // 2) Rapid partial-dirty updates + transform tweaks + orbit frames + async depth sampling
    for (int step = 0; step < 12; ++step) {
        const float yaw = 0.04f * static_cast<float>(step - 6);
        req.view = glm::rotate(glm::mat4(1.0f), yaw, glm::vec3(0.0f, 1.0f, 0.0f));
        req.view_projection = proj * req.view;
        transforms[1] = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.01f * step, 0.0f));
        if ((step % 2) == 0) {
            dirty_ranges = {{0, 1024}};
            req.dirty_ranges = &dirty_ranges;
            req.force_full_upload = false;
            req.positions_revision = static_cast<uint64_t>(step + 2);
            req.colors_revision = static_cast<uint64_t>(step + 2);
        } else {
            dirty_ranges.clear();
            req.dirty_ranges = &dirty_ranges;
        }
        ASSERT_TRUE(renderer->render(*context, req, kTarget).has_value());

        // Exercise async depth snapshot interleaved with continuous rendering.
        lfs::vis::PointCloudVulkanRenderer::DepthSampleRequest dreq(
            {kW / 4, kH / 2}, {kW, kH});
        dreq.target = kTarget;
        dreq.nonblocking = true;
        auto sample = renderer->sampleDepthAtPixel(*context, dreq);
        ASSERT_TRUE(sample.has_value()) << sample.error().detail();
    }

    // 3) Return to static spatial chunking (dirty_ranges = nullptr) and verify pixels cleanly.
    req.dirty_ranges = nullptr;
    req.view = glm::mat4(1.0f);
    req.view_projection = proj * req.view;
    transforms[1] = glm::mat4(1.0f);
    req.positions_revision = 99;
    req.colors_revision = 99;
    ASSERT_TRUE(renderer->render(*context, req, kTarget).has_value());
    auto img = renderer->readOutputImage(*context, kTarget);
    ASSERT_TRUE(img.has_value()) << img.error();
    const float* p = (*img)->ptr<float>();
    int red_px = 0, blue_px = 0;
    for (int i = 0; i < kW * kH; ++i) {
        if (p[3 * i + 0] > 0.7f && p[3 * i + 2] < 0.25f)
            ++red_px;
        if (p[3 * i + 2] > 0.7f && p[3 * i + 0] < 0.25f)
            ++blue_px;
    }
    EXPECT_GT(red_px, 4000);
    EXPECT_GT(blue_px, 4000);

    renderer.reset();
    ASSERT_TRUE(context->deviceWaitIdle());
    context.reset();
    SDL_DestroyWindow(window);
    SDL_QuitSubSystem(SDL_INIT_VIDEO);
}
