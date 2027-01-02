/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "components/depth_seed_init.hpp"
#include "core/camera.hpp"
#include "core/image_io.hpp"
#include "core/image_loader.hpp"
#include "core/scene.hpp"
#include "core/tensor.hpp"
#include "io/loader.hpp"
#include "kernels/depth_loss.hpp"
#include "kernels/depth_seed_init.hpp"
#include "kernels/tsdf_fusion.hpp"
#include "training/trainer.hpp"
#include "training/training_setup.hpp"

#include <cmath>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <vector>

namespace {

    using namespace lfs::training;
    using namespace lfs::training::tsdf_cam;

    void rotate_z_by_quat_wxyz(const float q[4], float (&out)[3]) {
        const float qw = q[0], qx = q[1], qy = q[2], qz = q[3];
        out[0] = 2.0f * (qx * qz + qw * qy);
        out[1] = 2.0f * (qy * qz - qw * qx);
        out[2] = 1.0f - 2.0f * (qx * qx + qy * qy);
    }

    TEST(DepthSeedInitTest, SfmSampleSpacingScaleInvariant) {
        std::vector<float> pts;
        const float spacing = 0.25f;
        for (int ix = 0; ix < 10; ++ix) {
            for (int iz = 0; iz < 10; ++iz) {
                pts.push_back(ix * spacing);
                pts.push_back(0.0f);
                pts.push_back(iz * spacing);
            }
        }
        const uint32_t n = 100u;

        auto run_scale = [&](const float scale) -> float {
            std::vector<float> scaled = pts;
            for (float& v : scaled)
                v *= scale;
            auto d_means = lfs::core::Tensor::from_vector(scaled, {n, 3}, lfs::core::Device::CUDA);
            auto d_out = lfs::core::Tensor::zeros({n}, lfs::core::Device::CUDA, lfs::core::DataType::Float32);
            EXPECT_TRUE(depth_seed_kernels::launch_sfm_sample_spacing(
                d_means.ptr<float>(), n, n, d_out.ptr<float>(), nullptr));
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            auto h_out = d_out.to(lfs::core::Device::CPU).contiguous();
            const float* p = h_out.ptr<float>();
            std::vector<float> vals(p, p + n);
            std::sort(vals.begin(), vals.end());
            return vals[n / 2u];
        };

        const float h1 = run_scale(1.0f);
        const float h100 = run_scale(100.0f);
        EXPECT_NEAR(h1, spacing, 1e-4f);
        EXPECT_NEAR(h100, spacing * 100.0f, 1e-2f);
        EXPECT_NEAR(h100 / h1, 100.0f, 1e-3f);
    }

    TEST(DepthSeedInitTest, MaterializeSeedsExactDiskGeometryAndQuaternions) {
        std::vector<DepthSeedCandidate> seeds;
        const std::vector<std::array<float, 3>> normals = {
            {0.0f, 0.0f, 1.0f},  // identity +Z
            {0.0f, 0.0f, -1.0f}, // antiparallel -Z
            {0.0f, 1.0f, 0.0f},  // +Y
            {0.57735027f, -0.57735027f, 0.57735027f},
        };
        for (size_t i = 0; i < normals.size(); ++i) {
            DepthSeedCandidate c{};
            c.x = static_cast<float>(i);
            c.y = -2.0f;
            c.z = 3.0f;
            c.nx = normals[i][0];
            c.ny = normals[i][1];
            c.nz = normals[i][2];
            c.r = 0.25f;
            c.g = 0.50f;
            c.b = 0.75f;
            seeds.push_back(c);
        }

        const uint32_t k = static_cast<uint32_t>(seeds.size());
        DepthSeedCandidate* d_seeds = nullptr;
        ASSERT_EQ(cudaMalloc(&d_seeds, k * sizeof(DepthSeedCandidate)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_seeds, seeds.data(), k * sizeof(DepthSeedCandidate), cudaMemcpyHostToDevice), cudaSuccess);

        auto means = lfs::core::Tensor::empty({k, 3}, lfs::core::Device::CUDA, lfs::core::DataType::Float32);
        auto sh0 = lfs::core::Tensor::empty({k, 1, 3}, lfs::core::Device::CUDA, lfs::core::DataType::Float32);
        auto sc = lfs::core::Tensor::empty({k, 3}, lfs::core::Device::CUDA, lfs::core::DataType::Float32);
        auto rot = lfs::core::Tensor::empty({k, 4}, lfs::core::Device::CUDA, lfs::core::DataType::Float32);
        auto op = lfs::core::Tensor::empty({k, 1}, lfs::core::Device::CUDA, lfs::core::DataType::Float32);

        const float sigma_t = 0.1125f;
        const float sigma_n = 0.05f * sigma_t;
        ASSERT_TRUE(depth_seed_kernels::launch_materialize_seeds(
            d_seeds, k, std::log(sigma_t), std::log(sigma_n), 0.0f,
            means.ptr<float>(), sh0.ptr<float>(), sc.ptr<float>(), rot.ptr<float>(), op.ptr<float>(), nullptr));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        cudaFree(d_seeds);

        auto h_sh0 = sh0.to(lfs::core::Device::CPU).contiguous();
        auto h_sc = sc.to(lfs::core::Device::CPU).contiguous();
        auto h_rot = rot.to(lfs::core::Device::CPU).contiguous();
        auto h_op = op.to(lfs::core::Device::CPU).contiguous();

        constexpr float kShC0 = 0.28209479177387814f;
        for (uint32_t i = 0; i < k; ++i) {
            EXPECT_NEAR(std::exp(h_sc.ptr<float>()[i * 3u + 0u]), sigma_t, 1e-5f);
            EXPECT_NEAR(std::exp(h_sc.ptr<float>()[i * 3u + 1u]), sigma_t, 1e-5f);
            EXPECT_NEAR(std::exp(h_sc.ptr<float>()[i * 3u + 2u]), sigma_n, 1e-6f);
            EXPECT_NEAR(h_op.ptr<float>()[i], 0.0f, 1e-6f);
            EXPECT_NEAR(h_sh0.ptr<float>()[i * 3u + 0u] * kShC0 + 0.5f, 0.25f, 1e-5f);
            EXPECT_NEAR(h_sh0.ptr<float>()[i * 3u + 1u] * kShC0 + 0.5f, 0.50f, 1e-5f);
            EXPECT_NEAR(h_sh0.ptr<float>()[i * 3u + 2u] * kShC0 + 0.5f, 0.75f, 1e-5f);

            const float* q = h_rot.ptr<float>() + i * 4u;
            const float qn = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
            EXPECT_NEAR(qn, 1.0f, 1e-5f);
            float rz[3];
            rotate_z_by_quat_wxyz(q, rz);
            EXPECT_NEAR(rz[0], normals[i][0], 1e-4f);
            EXPECT_NEAR(rz[1], normals[i][1], 1e-4f);
            EXPECT_NEAR(rz[2], normals[i][2], 1e-4f);
        }
    }

    TEST(DepthSeedInitTest, TsdfVolumetricGrazingRoadAndAlleyCurtainEndToEnd) {
        // Exercises the complete GPU Volumetric TSDF pipeline end-to-end on a grazing-road
        // geometry (height 1.5m, forward road out to 16m, f=400px, v=0.20m) + false alley curtain.
        constexpr int W = 160, H = 120;
        constexpr float F = 400.0f;
        constexpr float V = 0.20f;
        constexpr float TRUNC = 2.0f * V;
        constexpr uint32_t kTableSize = 16384u;
        constexpr uint32_t kBlockCap = 4096u;
        constexpr uint32_t kMaxCrossings = 262144u;

        auto make_forward_cam = [](const float cx_w, const float cy_w, const float cz_w) {
            TsdfCameraModel c{};
            c.width = W;
            c.height = H;
            c.fx = F;
            c.fy = F;
            c.cx = 0.5f * W;
            c.cy = 0.5f * H;
            c.valid = true;
            c.calib_residual_zero = true;
            c.cam_center[0] = cx_w;
            c.cam_center[1] = cy_w;
            c.cam_center[2] = cz_w;
            // Identity rotation (camera +X = world +X, +Y = world +Y down, +Z = world +Z forward)
            c.w2c[0] = 1.0f;
            c.w2c[3] = -cx_w;
            c.w2c[5] = 1.0f;
            c.w2c[7] = -cy_w;
            c.w2c[10] = 1.0f;
            c.w2c[11] = -cz_w;
            c.w2c[15] = 1.0f;
            return c;
        };

        auto render_synthetic_view = [&](const TsdfCameraModel& cam, const bool include_curtain,
                                         std::vector<float>& depth_h, std::vector<float>& nrm_h, std::vector<float>& rgb_h) {
            const size_t npix = static_cast<size_t>(W) * static_cast<size_t>(H);
            depth_h.assign(npix, 0.0f);
            nrm_h.assign(3u * npix, 0.0f);
            rgb_h.assign(3u * npix, 0.5f);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const float ux = (static_cast<float>(x) + 0.5f - cam.cx) / cam.fx;
                    const float uy = (static_cast<float>(y) + 0.5f - cam.cy) / cam.fy;
                    const float inv = 1.0f / std::sqrt(ux * ux + uy * uy + 1.0f);
                    const float dx = ux * inv, dy = uy * inv, dz = inv;
                    const size_t idx = static_cast<size_t>(y) * W + x;

                    float best_d = 1e9f;
                    float nx = 0.0f, ny = 0.0f, nz = 0.0f;
                    // Ground plane y = +1.5m (world normal (0, -1, 0), grazing out to z=18m).
                    if (dy > 1e-4f) {
                        const float t = (1.5f - cam.cam_center[1]) / dy;
                        const float zw = cam.cam_center[2] + t * dz;
                        if (t > 0.5f && zw >= 2.0f && zw <= 18.0f) {
                            best_d = t;
                            nx = 0.0f;
                            ny = -1.0f;
                            nz = 0.0f;
                        }
                    }
                    // Upper half: either a false alley curtain at z=8m (in integration views) OR
                    // far open alley background at z=22m (in disjoint validation views).
                    if (dy <= 0.0f && dz > 0.1f) {
                        const float z_wall = include_curtain ? 8.0f : 22.0f;
                        const float t = (z_wall - cam.cam_center[2]) / dz;
                        if (t > 0.5f && t < best_d) {
                            best_d = t;
                            nx = 0.0f;
                            ny = 0.0f;
                            nz = -1.0f;
                        }
                    }
                    if (best_d < 1e8f) {
                        depth_h[idx] = best_d; // radial depth (use_optical_axis_depth = false)
                        nrm_h[idx] = nx;
                        nrm_h[npix + idx] = ny;
                        nrm_h[2u * npix + idx] = nz;
                    }
                }
            }
        };

        auto d_table = lfs::core::Tensor::empty({kTableSize * sizeof(tsdf_kernels::TsdfHashEntry)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        auto d_blocks = lfs::core::Tensor::empty({kBlockCap * sizeof(tsdf_kernels::TsdfBlock)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        auto d_coords = lfs::core::Tensor::empty({kBlockCap * sizeof(tsdf_kernels::TsdfBlockCoord)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        auto d_bcount = lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA, lfs::core::DataType::Int32);
        auto d_ovf = lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA, lfs::core::DataType::Int32);
        auto d_active = lfs::core::Tensor::empty({kBlockCap}, lfs::core::Device::CUDA, lfs::core::DataType::Int32);
        auto d_acount = lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA, lfs::core::DataType::Int32);

        tsdf_kernels::TsdfGridDevice grid{};
        grid.table = reinterpret_cast<tsdf_kernels::TsdfHashEntry*>(d_table.ptr<uint8_t>());
        grid.blocks = reinterpret_cast<tsdf_kernels::TsdfBlock*>(d_blocks.ptr<uint8_t>());
        grid.block_coords = reinterpret_cast<tsdf_kernels::TsdfBlockCoord*>(d_coords.ptr<uint8_t>());
        grid.block_count = reinterpret_cast<uint32_t*>(d_bcount.ptr<int32_t>());
        grid.overflow = reinterpret_cast<uint32_t*>(d_ovf.ptr<int32_t>());
        grid.table_mask = kTableSize - 1u;
        grid.block_capacity = kBlockCap;
        grid.voxel_size = V;
        grid.inv_voxel_size = 1.0f / V;
        grid.trunc_dist = TRUNC;
        grid.has_hull = false;

        ASSERT_TRUE(tsdf_kernels::launch_tsdf_init_grid(grid, kTableSize, nullptr));

        // Pass 1: 4 integration views with road + false curtain at z=8m.
        const float int_xs[4] = {-0.6f, -0.2f, 0.2f, 0.6f};
        uint32_t stamp = 1u;
        for (int i = 0; i < 4; ++i) {
            auto cam = make_forward_cam(int_xs[i], 0.0f, 0.0f);
            std::vector<float> dh, nh, rh;
            render_synthetic_view(cam, /*include_curtain=*/true, dh, nh, rh);
            auto dd = lfs::core::Tensor::from_vector(dh, {H, W}, lfs::core::Device::CUDA);
            auto dn = lfs::core::Tensor::from_vector(nh, {3, H, W}, lfs::core::Device::CUDA);
            auto dr = lfs::core::Tensor::from_vector(rh, {3, H, W}, lfs::core::Device::CUDA);
            DepthSeedViewGpu vgpu{};
            vgpu.cam = cam;
            vgpu.depth = dd.ptr<float>();
            vgpu.normal = dn.ptr<float>();
            vgpu.rgb = dr.ptr<float>();
            vgpu.width = W;
            vgpu.height = H;
            vgpu.anchor_model = 1;
            vgpu.anchor_scale = 1.0f;
            vgpu.use_optical_axis_depth = false;
            ASSERT_EQ(cudaMemset(d_acount.ptr<int32_t>(), 0, sizeof(uint32_t)), cudaSuccess);
            ASSERT_TRUE(tsdf_kernels::launch_tsdf_allocate_view(
                grid, vgpu, 0.5f, 0.1f, stamp++,
                reinterpret_cast<uint32_t*>(d_active.ptr<int32_t>()),
                reinterpret_cast<uint32_t*>(d_acount.ptr<int32_t>()), kBlockCap, nullptr));
            uint32_t h_act = 0;
            ASSERT_EQ(cudaMemcpy(&h_act, d_acount.ptr<int32_t>(), sizeof(uint32_t), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_GT(h_act, 0u);
            ASSERT_TRUE(tsdf_kernels::launch_tsdf_integrate_view(
                grid, vgpu, 0.5f, 0.1f,
                reinterpret_cast<uint32_t*>(d_active.ptr<int32_t>()), h_act, nullptr));
        }

        uint32_t h_blocks = 0, h_ovf = 0;
        ASSERT_EQ(cudaMemcpy(&h_blocks, d_bcount.ptr<int32_t>(), sizeof(uint32_t), cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(&h_ovf, d_ovf.ptr<int32_t>(), sizeof(uint32_t), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(h_ovf, 0u);
        ASSERT_GT(h_blocks, 0u);

        // Pass 2: Extract crossings.
        auto d_cross = lfs::core::Tensor::empty({kMaxCrossings * sizeof(tsdf_kernels::TsdfCrossing)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        auto d_stats = lfs::core::Tensor::zeros({sizeof(tsdf_kernels::TsdfExtractStats)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        ASSERT_TRUE(tsdf_kernels::launch_tsdf_extract_crossings(
            grid, h_blocks,
            reinterpret_cast<tsdf_kernels::TsdfCrossing*>(d_cross.ptr<uint8_t>()),
            kMaxCrossings,
            reinterpret_cast<tsdf_kernels::TsdfExtractStats*>(d_stats.ptr<uint8_t>()),
            nullptr));
        tsdf_kernels::TsdfExtractStats h_stats{};
        ASSERT_EQ(cudaMemcpy(&h_stats, d_stats.ptr<uint8_t>(), sizeof(h_stats), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(h_stats.crossing_overflow, 0u);
        ASSERT_GT(h_stats.provisional_crossings, 100u);

        // Pass 3: 4 disjoint validation views see the SAME grazing road AND open alley space (z=22m, no curtain!).
        auto d_vis = lfs::core::Tensor::zeros({h_stats.provisional_crossings * sizeof(tsdf_kernels::TsdfVisibility)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        const float val_xs[4] = {-0.45f, -0.10f, 0.10f, 0.45f};
        for (int i = 0; i < 4; ++i) {
            auto cam = make_forward_cam(val_xs[i], 0.0f, 0.0f);
            std::vector<float> dh, nh, rh;
            render_synthetic_view(cam, /*include_curtain=*/false, dh, nh, rh);
            auto dd = lfs::core::Tensor::from_vector(dh, {H, W}, lfs::core::Device::CUDA);
            auto dn = lfs::core::Tensor::from_vector(nh, {3, H, W}, lfs::core::Device::CUDA);
            auto dr = lfs::core::Tensor::from_vector(rh, {3, H, W}, lfs::core::Device::CUDA);
            DepthSeedViewGpu vgpu{};
            vgpu.cam = cam;
            vgpu.depth = dd.ptr<float>();
            vgpu.normal = dn.ptr<float>();
            vgpu.rgb = dr.ptr<float>();
            vgpu.width = W;
            vgpu.height = H;
            vgpu.anchor_model = 1;
            vgpu.anchor_scale = 1.0f;
            vgpu.use_optical_axis_depth = false;
            ASSERT_TRUE(tsdf_kernels::launch_tsdf_validate_view(
                grid, vgpu, 0.5f, 0.1f,
                reinterpret_cast<tsdf_kernels::TsdfCrossing*>(d_cross.ptr<uint8_t>()),
                h_stats.provisional_crossings,
                reinterpret_cast<tsdf_kernels::TsdfVisibility*>(d_vis.ptr<uint8_t>()),
                nullptr));
        }

        auto d_out = lfs::core::Tensor::empty({h_stats.provisional_crossings * sizeof(tsdf_kernels::TsdfSurfelOut)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        ASSERT_TRUE(tsdf_kernels::launch_tsdf_finalize_surfels(
            grid,
            reinterpret_cast<tsdf_kernels::TsdfCrossing*>(d_cross.ptr<uint8_t>()),
            reinterpret_cast<tsdf_kernels::TsdfVisibility*>(d_vis.ptr<uint8_t>()),
            h_stats.provisional_crossings,
            reinterpret_cast<tsdf_kernels::TsdfSurfelOut*>(d_out.ptr<uint8_t>()),
            reinterpret_cast<tsdf_kernels::TsdfExtractStats*>(d_stats.ptr<uint8_t>()),
            nullptr));
        ASSERT_EQ(cudaMemcpy(&h_stats, d_stats.ptr<uint8_t>(), sizeof(h_stats), cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_GT(h_stats.accepted_surfels, 100u);
        EXPECT_GT(h_stats.photo_validated_surfels, 100u);

        std::vector<tsdf_kernels::TsdfSurfelOut> surfels(h_stats.accepted_surfels);
        ASSERT_EQ(cudaMemcpy(surfels.data(), d_out.ptr<uint8_t>(),
                             surfels.size() * sizeof(tsdf_kernels::TsdfSurfelOut), cudaMemcpyDeviceToHost),
                  cudaSuccess);

        int far_grazing_road = 0;
        int curtain_survivors = 0;
        for (const auto& s : surfels) {
            if (std::fabs(s.y - 1.5f) < 0.06f && std::fabs(s.ny) > 0.95f && s.z >= 14.0f)
                ++far_grazing_road;
            if (s.y < 1.0f && std::fabs(s.z - 8.0f) < 0.5f)
                ++curtain_survivors;
        }
        EXPECT_GT(far_grazing_road, 15)
            << "Grazing road beyond 14m (Astra counterexample) must be reconstructed cleanly!";
        EXPECT_EQ(curtain_survivors, 0)
            << "Disjoint open-alley validation views must carve 100% of false curtain surfels!";
    }

    TEST(DepthSeedInitTest, TsdfSampleSfmResidualsFrontVisibleZbufRejectsOccludedBackWall) {
        using namespace lfs::training;
        constexpr int W = 64, H = 64;
        tsdf_cam::TsdfCameraModel cam{};
        cam.valid = true;
        cam.calib_residual_zero = true;
        cam.width = W;
        cam.height = H;
        cam.fx = 50.0f;
        cam.fy = 50.0f;
        cam.cx = 32.0f;
        cam.cy = 32.0f;
        cam.lens.kind = fast_lfs::rasterization::ProjectionKind::Pinhole;
        cam.w2c[0] = 1.0f;
        cam.w2c[5] = 1.0f;
        cam.w2c[10] = 1.0f;
        cam.w2c[15] = 1.0f;

        // Depth map sees front wall at z=5m (with +10% monocular bias => d_aff = 5.5m).
        std::vector<float> depth_h(W * H, 5.5f);
        auto d_depth = lfs::core::Tensor::from_vector(depth_h, {H, W}, lfs::core::Device::CUDA);
        DepthSeedViewGpu vgpu{};
        vgpu.cam = cam;
        vgpu.depth = d_depth.ptr<float>();
        vgpu.width = W;
        vgpu.height = H;
        vgpu.anchor_model = 1;
        vgpu.anchor_scale = 1.0f;
        vgpu.use_optical_axis_depth = true;

        // Place 100 front-wall SfM points at z=5m and 100 occluded back-wall SfM points at z=9m behind them!
        std::vector<float> pos_h, nrm_h;
        for (int gy = 0; gy < 10; ++gy) {
            for (int gx = 0; gx < 10; ++gx) {
                const float x = -1.5f + 0.33f * static_cast<float>(gx);
                const float y = -1.5f + 0.33f * static_cast<float>(gy);
                // Front wall at z=5m
                pos_h.insert(pos_h.end(), {x, y, 5.0f});
                nrm_h.insert(nrm_h.end(), {0.0f, 0.0f, -1.0f});
                // Occluded back wall along exact same ray at z=9m (1.8x deeper -> within 2.2x ratio unless zbuf rejects!)
                pos_h.insert(pos_h.end(), {x * 1.8f, y * 1.8f, 9.0f});
                nrm_h.insert(nrm_h.end(), {0.0f, 0.0f, -1.0f});
            }
        }
        auto d_pos = lfs::core::Tensor::from_vector(pos_h, {200, 3}, lfs::core::Device::CUDA);
        auto d_nrm = lfs::core::Tensor::from_vector(nrm_h, {200, 3}, lfs::core::Device::CUDA);
        auto d_zbuf = lfs::core::Tensor::empty({512 * 512}, lfs::core::Device::CUDA, lfs::core::DataType::Int32);
        auto d_vflags = lfs::core::Tensor::empty({200}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        auto d_bcounts = lfs::core::Tensor::empty({4}, lfs::core::Device::CUDA, lfs::core::DataType::Int32);
        auto d_samples = lfs::core::Tensor::empty(
            {512 * sizeof(tsdf_kernels::TsdfDepthCalSample)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        auto d_cnt = lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA, lfs::core::DataType::Int32);

        ASSERT_TRUE(tsdf_kernels::launch_tsdf_sample_sfm_residuals(
            vgpu, d_pos.ptr<float>(), d_nrm.ptr<float>(), 200u, /*camera_uid=*/7u, 0.5f, 0.1f,
            reinterpret_cast<uint32_t*>(d_zbuf.ptr<int32_t>()),
            d_vflags.ptr<uint8_t>(),
            reinterpret_cast<uint32_t*>(d_bcounts.ptr<int32_t>()),
            reinterpret_cast<tsdf_kernels::TsdfDepthCalSample*>(d_samples.ptr<uint8_t>()),
            reinterpret_cast<uint32_t*>(d_cnt.ptr<int32_t>()), 512u, nullptr));
        uint32_t h_cnt = 0;
        ASSERT_EQ(cudaMemcpy(&h_cnt, d_cnt.ptr<int32_t>(), sizeof(uint32_t), cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_GT(h_cnt, 50u);
        std::vector<tsdf_kernels::TsdfDepthCalSample> hs(h_cnt);
        ASSERT_EQ(cudaMemcpy(hs.data(), d_samples.ptr<uint8_t>(),
                             h_cnt * sizeof(tsdf_kernels::TsdfDepthCalSample), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        for (const auto& s : hs) {
            EXPECT_LT(s.d_sfm, 6.0f) << "Occluded back-wall SfM point at z=9m leaked past coarse z-buffer!";
            EXPECT_LT(s.point_id, 200u);
        }
        // Determinism check: repeated invocation produces bit-identical ordered samples.
        ASSERT_TRUE(tsdf_kernels::launch_tsdf_sample_sfm_residuals(
            vgpu, d_pos.ptr<float>(), d_nrm.ptr<float>(), 200u, /*camera_uid=*/7u, 0.5f, 0.1f,
            reinterpret_cast<uint32_t*>(d_zbuf.ptr<int32_t>()),
            d_vflags.ptr<uint8_t>(),
            reinterpret_cast<uint32_t*>(d_bcounts.ptr<int32_t>()),
            reinterpret_cast<tsdf_kernels::TsdfDepthCalSample*>(d_samples.ptr<uint8_t>()),
            reinterpret_cast<uint32_t*>(d_cnt.ptr<int32_t>()), 512u, nullptr));
        uint32_t h_cnt2 = 0;
        ASSERT_EQ(cudaMemcpy(&h_cnt2, d_cnt.ptr<int32_t>(), sizeof(uint32_t), cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(h_cnt2, h_cnt);
        std::vector<tsdf_kernels::TsdfDepthCalSample> hs2(h_cnt2);
        ASSERT_EQ(cudaMemcpy(hs2.data(), d_samples.ptr<uint8_t>(),
                             h_cnt2 * sizeof(tsdf_kernels::TsdfDepthCalSample), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        for (size_t i = 0; i < hs.size(); ++i) {
            EXPECT_EQ(hs[i].point_id, hs2[i].point_id);
            EXPECT_FLOAT_EQ(hs[i].d_sfm, hs2[i].d_sfm);
            EXPECT_FLOAT_EQ(hs[i].d_aff, hs2[i].d_aff);
        }
    }

    TEST(DepthSeedInitTest, Stage3CSymmetricVisibilityAndIntegrationProvenance) {
        using namespace lfs::training;
        tsdf_kernels::TsdfGridDevice grid{};
        grid.has_hull = false;
        grid.voxel_size = 0.05f;
        grid.trunc_dist = 0.10f;

        // 4 crossings covering: (0) 3 sup vs 8 free -> reject; (1) 8 sup vs 3 free -> accept;
        // (2) 4 sup vs 4 free (tie) -> abstain/reject; (3) anchored but 0 Pass-1 integration -> reject!
        std::vector<tsdf_kernels::TsdfCrossing> cr(4);
        std::vector<tsdf_kernels::TsdfVisibility> vi(4);
        for (int k = 0; k < 4; ++k) {
            cr[k].x = static_cast<float>(k);
            cr[k].nx = 0.0f;
            cr[k].ny = 0.0f;
            cr[k].nz = -1.0f;
            cr[k].spacing = 0.05f;
            cr[k].sigma_perp = 0.02f;
            cr[k].integration_views = 5u;
            vi[k].rgb_w = 1.0f;
            vi[k].rgb_r = 0.5f;
            vi[k].rgb_g = 0.5f;
            vi[k].rgb_b = 0.5f;
        }
        vi[0].support_views = 3u;
        vi[0].free_views = 8u;
        vi[0].support_w = 1000.0f;
        vi[1].support_views = 8u;
        vi[1].free_views = 3u;
        vi[1].support_w = 1.0f;
        vi[2].support_views = 4u;
        vi[2].free_views = 4u;
        cr[3].integration_views = 0u;
        cr[3].flags = 1u;
        vi[3].support_views = 10u;
        vi[3].free_views = 0u;

        auto d_cr = lfs::core::Tensor::empty({4 * sizeof(tsdf_kernels::TsdfCrossing)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        auto d_vi = lfs::core::Tensor::empty({4 * sizeof(tsdf_kernels::TsdfVisibility)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        auto d_out = lfs::core::Tensor::empty({4 * sizeof(tsdf_kernels::TsdfSurfelOut)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        auto d_st = lfs::core::Tensor::zeros({sizeof(tsdf_kernels::TsdfExtractStats)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(d_cr.ptr<uint8_t>(), cr.data(), 4 * sizeof(tsdf_kernels::TsdfCrossing), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_vi.ptr<uint8_t>(), vi.data(), 4 * sizeof(tsdf_kernels::TsdfVisibility), cudaMemcpyHostToDevice), cudaSuccess);

        ASSERT_TRUE(tsdf_kernels::launch_tsdf_finalize_surfels(
            grid,
            reinterpret_cast<tsdf_kernels::TsdfCrossing*>(d_cr.ptr<uint8_t>()),
            reinterpret_cast<tsdf_kernels::TsdfVisibility*>(d_vi.ptr<uint8_t>()),
            4u,
            reinterpret_cast<tsdf_kernels::TsdfSurfelOut*>(d_out.ptr<uint8_t>()),
            reinterpret_cast<tsdf_kernels::TsdfExtractStats*>(d_st.ptr<uint8_t>()),
            nullptr));

        tsdf_kernels::TsdfExtractStats st{};
        ASSERT_EQ(cudaMemcpy(&st, d_st.ptr<uint8_t>(), sizeof(st), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(st.accepted_surfels, 1u);
        EXPECT_EQ(st.photo_validated_surfels, 1u);
        EXPECT_EQ(st.rejected_freespace, 2u);    // crossing 0 (3 vs 8) and crossing 2 (4 vs 4 tie)
        EXPECT_EQ(st.rejected_unintegrated, 1u); // crossing 3 (anchored with 0 Pass-1 observations)

        tsdf_kernels::TsdfSurfelOut kept{};
        ASSERT_EQ(cudaMemcpy(&kept, d_out.ptr<uint8_t>(), sizeof(kept), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_FLOAT_EQ(kept.x, 1.0f); // Only crossing 1 (8 support vs 3 free) survives!
    }

    TEST(DepthSeedInitTest, Stage3CVerifiedInfinityAndFrontSurfaceOcclusion) {
        using namespace lfs::training;
        constexpr int W = 32, H = 32;
        tsdf_cam::TsdfCameraModel cam{};
        cam.valid = true;
        cam.calib_residual_zero = true;
        cam.width = W;
        cam.height = H;
        cam.fx = 40.0f;
        cam.fy = 40.0f;
        cam.cx = 16.0f;
        cam.cy = 16.0f;
        cam.lens.kind = fast_lfs::rasterization::ProjectionKind::Pinhole;
        cam.w2c[0] = 1.0f;
        cam.w2c[5] = 1.0f;
        cam.w2c[10] = 1.0f;
        cam.w2c[15] = 1.0f;

        // 1) Classify RayStates across all BackgroundSH seal_depth states:
        //   - Left-top (x<16, y<16): seal=-2.0f, fg_bwd=0, raw_d=0 -> Infinity (except masked y=2 -> Unknown, NaN at (4,4) -> Unknown!)
        //   - Left-bottom (x<16, y>=16): seal=-0.25f (bare-tree gap!), fg_bwd=255, raw_d=5.0 (DA3 leak) -> Unknown!
        //   - Upper-right (x>=16, y<16): seal=-0.05f (dome match) for y<8 / seal=-2.0f (open leak) for y>=8, raw_d=5.0 -> Unknown!
        //   - Lower-right (x>=16, y>=16): seal=-1.0f (confirmed FG), fg_bwd=255, raw_d=6.0 -> Finite!
        std::vector<float> depth_h(W * H, 0.0f), mask_h(W * H, 1.0f), seal_h(W * H, 0.0f);
        std::vector<float> nrm_h(3 * W * H, 0.0f), rgb_h(3 * W * H, 0.5f);
        std::vector<uint8_t> fg_bwd_h(W * H, 0u);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t idx = static_cast<size_t>(y) * W + x;
                nrm_h[2 * W * H + idx] = -1.0f;
                if (x < 16 && y < 16) {
                    fg_bwd_h[idx] = 0u;
                    seal_h[idx] = -2.0f;
                    depth_h[idx] = 0.0f;
                    if (y == 2)
                        mask_h[idx] = 0.0f;
                    if (x == 4 && y == 4)
                        depth_h[idx] = std::numeric_limits<float>::quiet_NaN();
                } else if (x < 16) {
                    fg_bwd_h[idx] = 255u;
                    seal_h[idx] = -0.25f; // Bare-tree sky gap with leaked DA3 canopy depth!
                    depth_h[idx] = 5.0f;
                } else if (y < 16) {
                    fg_bwd_h[idx] = (y < 8) ? 255u : 0u;
                    seal_h[idx] = (y < 8) ? -0.05f : -2.0f; // Sky-dome match / open-sky leak
                    depth_h[idx] = 5.0f;
                } else {
                    fg_bwd_h[idx] = 255u;
                    seal_h[idx] = -1.0f; // Confirmed FG
                    depth_h[idx] = 6.0f;
                }
            }
        }
        auto d_depth = lfs::core::Tensor::from_vector(depth_h, {H, W}, lfs::core::Device::CUDA);
        auto d_mask = lfs::core::Tensor::from_vector(mask_h, {H, W}, lfs::core::Device::CUDA);
        auto d_seal = lfs::core::Tensor::from_vector(seal_h, {H, W}, lfs::core::Device::CUDA);
        auto d_nrm = lfs::core::Tensor::from_vector(nrm_h, {3, H, W}, lfs::core::Device::CUDA);
        auto d_rgb = lfs::core::Tensor::from_vector(rgb_h, {3, H, W}, lfs::core::Device::CUDA);
        auto d_fgbwd = lfs::core::Tensor::empty({H, W}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(d_fgbwd.ptr<uint8_t>(), fg_bwd_h.data(), fg_bwd_h.size(), cudaMemcpyHostToDevice), cudaSuccess);
        auto d_rs = lfs::core::Tensor::empty({H, W}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        auto d_rc = lfs::core::Tensor::zeros({sizeof(tsdf_kernels::TsdfRayStateCounts)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);

        DepthSeedViewGpu vgpu{};
        vgpu.cam = cam;
        vgpu.depth = d_depth.ptr<float>();
        vgpu.normal = d_nrm.ptr<float>();
        vgpu.rgb = d_rgb.ptr<float>();
        vgpu.mask = d_mask.ptr<float>();
        vgpu.width = W;
        vgpu.height = H;
        vgpu.anchor_model = 1;
        vgpu.anchor_scale = 1.0f;
        vgpu.use_optical_axis_depth = true;

        // Place a trusted front SfM patch at z=4.0m covering lower-right quadrant (x>=16, y>=16).
        std::vector<float> sfm_pos, sfm_nrm, sfm_sp, sfm_pl;
        for (int gy = 0; gy < 8; ++gy) {
            for (int gx = 0; gx < 8; ++gx) {
                sfm_pos.insert(sfm_pos.end(), {0.2f + 0.2f * gx, 0.2f + 0.2f * gy, 4.0f});
                sfm_nrm.insert(sfm_nrm.end(), {0.0f, 0.0f, -1.0f});
                sfm_sp.push_back(0.25f);
                sfm_pl.push_back(0.95f);
            }
        }
        const uint32_t n_sfm = static_cast<uint32_t>(sfm_sp.size());
        auto d_sfm_p = lfs::core::Tensor::from_vector(sfm_pos, {n_sfm, 3}, lfs::core::Device::CUDA);
        auto d_sfm_n = lfs::core::Tensor::from_vector(sfm_nrm, {n_sfm, 3}, lfs::core::Device::CUDA);
        auto d_sfm_s = lfs::core::Tensor::from_vector(sfm_sp, {n_sfm}, lfs::core::Device::CUDA);
        auto d_sfm_pl = lfs::core::Tensor::from_vector(sfm_pl, {n_sfm}, lfs::core::Device::CUDA);
        auto d_fhits = lfs::core::Tensor::empty({W * H * sizeof(uint64_t)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);

        ASSERT_TRUE(tsdf_kernels::launch_tsdf_render_front_surface(
            vgpu, d_sfm_p.ptr<float>(), d_sfm_n.ptr<float>(), d_sfm_s.ptr<float>(), d_sfm_pl.ptr<float>(),
            n_sfm, 0.35f, 0.1f, reinterpret_cast<uint64_t*>(d_fhits.ptr<uint8_t>()), nullptr));

        // Fail closed when sky_path_active=true but seal_depth missing!
        EXPECT_FALSE(tsdf_kernels::launch_tsdf_classify_ray_states(
            vgpu, d_fgbwd.ptr<uint8_t>(), reinterpret_cast<uint64_t*>(d_fhits.ptr<uint8_t>()),
            0.5f, 0.1f, d_rs.ptr<uint8_t>(), nullptr, nullptr, /*sky_path_active=*/true));

        ASSERT_TRUE(tsdf_kernels::launch_tsdf_classify_ray_states(
            vgpu, d_fgbwd.ptr<uint8_t>(), reinterpret_cast<uint64_t*>(d_fhits.ptr<uint8_t>()),
            0.5f, 0.1f, d_rs.ptr<uint8_t>(), nullptr, d_seal.ptr<float>(), /*sky_path_active=*/true,
            reinterpret_cast<tsdf_kernels::TsdfRayStateCounts*>(d_rc.ptr<uint8_t>())));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        auto rs_cpu = d_rs.to(lfs::core::Device::CPU).contiguous();
        const uint8_t* rsp = rs_cpu.ptr<uint8_t>();
        EXPECT_EQ(rsp[10 * W + 8], static_cast<uint8_t>(DepthSeedRayState::Infinity)); // verified open sky (-2.0f & raw=0)
        EXPECT_EQ(rsp[2 * W + 8], static_cast<uint8_t>(DepthSeedRayState::Unknown));   // masked zero-depth
        EXPECT_EQ(rsp[4 * W + 4], static_cast<uint8_t>(DepthSeedRayState::Unknown));   // NaN raw depth MUST NOT be Infinity!
        EXPECT_EQ(rsp[24 * W + 8], static_cast<uint8_t>(DepthSeedRayState::Unknown));  // bare-tree gap (-0.25f) leak -> Unknown!
        EXPECT_EQ(rsp[4 * W + 24], static_cast<uint8_t>(DepthSeedRayState::Unknown));  // dome match (-0.05f) leak -> Unknown!
        EXPECT_EQ(rsp[10 * W + 24], static_cast<uint8_t>(DepthSeedRayState::Unknown)); // open-sky (-2.0f) finite leak -> Unknown!
        EXPECT_EQ(rsp[24 * W + 24], static_cast<uint8_t>(DepthSeedRayState::Finite));  // confirmed FG (-1.0f)

        tsdf_kernels::TsdfRayStateCounts h_rc{};
        ASSERT_EQ(cudaMemcpy(&h_rc, d_rc.ptr<uint8_t>(), sizeof(h_rc), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_GT(h_rc.excl_gap_leak, 0ull);
        EXPECT_GT(h_rc.excl_dome_leak, 0ull);
        EXPECT_GT(h_rc.excl_open_leak, 0ull);

        // Closed scene (sky_path_active=false): zero Infinity rays and sky labels completely ignored!
        auto d_rs_closed = lfs::core::Tensor::empty({H, W}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        ASSERT_TRUE(tsdf_kernels::launch_tsdf_classify_ray_states(
            vgpu, d_fgbwd.ptr<uint8_t>(), nullptr, 0.5f, 0.1f, d_rs_closed.ptr<uint8_t>(), nullptr,
            d_seal.ptr<float>(), /*sky_path_active=*/false));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        auto rsc = d_rs_closed.to(lfs::core::Device::CPU).contiguous();
        for (int i = 0; i < W * H; ++i)
            EXPECT_NE(rsc.ptr<uint8_t>()[i], static_cast<uint8_t>(DepthSeedRayState::Infinity));
        EXPECT_EQ(rsc.ptr<uint8_t>()[24 * W + 8], static_cast<uint8_t>(DepthSeedRayState::Finite));

        // 2) Pass 3a validation on 3 crossings:
        //   c0: in left verified-sky region at z=5m -> sky_free_views == 1, free_views == 1
        //   c1: in upper-right leaked-sky region at z=5m -> Unknown (support == 0, free == 0)
        //   c2: underground rear layer at z=6.0m behind z=4.0m front SfM surface -> blocked_support_views == 1, support == 0, free == 0!
        vgpu.ray_state = d_rs.ptr<uint8_t>();
        std::vector<tsdf_kernels::TsdfCrossing> cr(3);
        cr[0] = tsdf_kernels::TsdfCrossing{0ull, -1.0f, -0.75f, 5.0f, 0.0f, 0.0f, -1.0f, 0.05f, 0.02f, 1.0f, 4u, 0u};
        cr[1] = tsdf_kernels::TsdfCrossing{1ull, 1.0f, -1.0f, 5.0f, 0.0f, 0.0f, -1.0f, 0.05f, 0.02f, 1.0f, 4u, 0u};
        cr[2] = tsdf_kernels::TsdfCrossing{2ull, 1.2f, 1.2f, 6.0f, 0.0f, 0.0f, -1.0f, 0.05f, 0.02f, 1.0f, 4u, 0u};
        auto d_cr = lfs::core::Tensor::empty({3 * sizeof(tsdf_kernels::TsdfCrossing)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        auto d_vi = lfs::core::Tensor::zeros({3 * sizeof(tsdf_kernels::TsdfVisibility)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(d_cr.ptr<uint8_t>(), cr.data(), 3 * sizeof(tsdf_kernels::TsdfCrossing), cudaMemcpyHostToDevice), cudaSuccess);

        tsdf_kernels::TsdfGridDevice grid{};
        grid.voxel_size = 0.05f;
        grid.trunc_dist = 0.10f;
        ASSERT_TRUE(tsdf_kernels::launch_tsdf_validate_view(
            grid, vgpu, 0.5f, 0.1f,
            reinterpret_cast<tsdf_kernels::TsdfCrossing*>(d_cr.ptr<uint8_t>()), 3u,
            reinterpret_cast<tsdf_kernels::TsdfVisibility*>(d_vi.ptr<uint8_t>()),
            nullptr,
            reinterpret_cast<uint64_t*>(d_fhits.ptr<uint8_t>()),
            d_sfm_n.ptr<float>(), d_sfm_s.ptr<float>(), n_sfm));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<tsdf_kernels::TsdfVisibility> hvi(3);
        ASSERT_EQ(cudaMemcpy(hvi.data(), d_vi.ptr<uint8_t>(), 3 * sizeof(tsdf_kernels::TsdfVisibility), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(hvi[0].sky_free_views, 1u);
        EXPECT_EQ(hvi[0].free_views, 1u);
        EXPECT_EQ(hvi[0].support_views, 0u);
        EXPECT_EQ(hvi[1].support_views, 0u); // Leaked DA3 sky never supports!
        EXPECT_EQ(hvi[1].free_views, 0u);    // Leaked DA3 sky never falsely carves!
        EXPECT_EQ(hvi[2].support_views, 0u); // Front SfM surface at z=4m blocks rear z=6m support!
        EXPECT_EQ(hvi[2].free_views, 0u);    // Abstains cleanly (never carves real occluded objects!)
        EXPECT_EQ(hvi[2].blocked_support_views, 1u);
    }

    TEST(DepthSeedInitTest, Stage3CSimilarityScaleInvarianceOfAnchorFixedPointAndCalBasis) {
        using namespace lfs::training;
        // Verify that scaling world coordinates and voxel_size by alpha=10.0 yields identically
        // scaled crossings and identical normalized log-depth calibration residuals.
        constexpr int W = 32, H = 32;
        auto run_scale = [&](const float scale) {
            tsdf_cam::TsdfCameraModel cam{};
            cam.valid = true;
            cam.calib_residual_zero = true;
            cam.width = W;
            cam.height = H;
            cam.fx = 40.0f;
            cam.fy = 40.0f;
            cam.cx = 16.0f;
            cam.cy = 16.0f;
            cam.lens.kind = fast_lfs::rasterization::ProjectionKind::Pinhole;
            cam.w2c[0] = 1.0f;
            cam.w2c[5] = 1.0f;
            cam.w2c[10] = 1.0f;
            cam.w2c[15] = 1.0f;

            std::vector<float> depth_h(W * H, 4.0f * scale), mask_h(W * H, 1.0f);
            std::vector<float> nrm_h(3 * W * H, 0.0f), rgb_h(3 * W * H, 0.6f);
            for (int i = 0; i < W * H; ++i)
                nrm_h[2 * W * H + i] = -1.0f;
            auto d_depth = lfs::core::Tensor::from_vector(depth_h, {H, W}, lfs::core::Device::CUDA);
            auto d_mask = lfs::core::Tensor::from_vector(mask_h, {H, W}, lfs::core::Device::CUDA);
            auto d_nrm = lfs::core::Tensor::from_vector(nrm_h, {3, H, W}, lfs::core::Device::CUDA);
            auto d_rgb = lfs::core::Tensor::from_vector(rgb_h, {3, H, W}, lfs::core::Device::CUDA);

            DepthSeedViewGpu vgpu{};
            vgpu.cam = cam;
            vgpu.depth = d_depth.ptr<float>();
            vgpu.normal = d_nrm.ptr<float>();
            vgpu.rgb = d_rgb.ptr<float>();
            vgpu.mask = d_mask.ptr<float>();
            vgpu.width = W;
            vgpu.height = H;
            vgpu.anchor_model = 1;
            vgpu.anchor_scale = 1.0f;
            vgpu.use_optical_axis_depth = true;
            vgpu.depth_cal_ref_length = 4.0f * scale;
            vgpu.has_depth_cal = true;
            vgpu.depth_cal_beta[0] = 0.02f;
            vgpu.depth_cal_beta[10] = 0.05f;
            vgpu.depth_cal_beta[12] = 0.01f;

            // Sample calibration against an SfM point at (0, 0, 4*scale) -> point_id deterministic & scale-equivariant!
            const std::vector<float> p_h = {0.0f, 0.0f, 4.0f * scale};
            const std::vector<float> pn_h = {0.0f, 0.0f, -1.0f};
            auto d_p = lfs::core::Tensor::from_vector(p_h, {1, 3}, lfs::core::Device::CUDA);
            auto d_pn = lfs::core::Tensor::from_vector(pn_h, {1, 3}, lfs::core::Device::CUDA);
            auto d_zbuf = lfs::core::Tensor::empty({512 * 512}, lfs::core::Device::CUDA, lfs::core::DataType::Int32);
            auto d_flags = lfs::core::Tensor::empty({1}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
            auto d_bcnt = lfs::core::Tensor::empty({1}, lfs::core::Device::CUDA, lfs::core::DataType::Int32);
            auto d_smp = lfs::core::Tensor::empty({sizeof(tsdf_kernels::TsdfDepthCalSample)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
            auto d_cnt = lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA, lfs::core::DataType::Int32);
            EXPECT_TRUE(tsdf_kernels::launch_tsdf_sample_sfm_residuals(
                vgpu, d_p.ptr<float>(), d_pn.ptr<float>(), 1u, 0u, 0.5f, 0.1f * scale,
                reinterpret_cast<uint32_t*>(d_zbuf.ptr<int32_t>()),
                d_flags.ptr<uint8_t>(),
                reinterpret_cast<uint32_t*>(d_bcnt.ptr<int32_t>()),
                reinterpret_cast<tsdf_kernels::TsdfDepthCalSample*>(d_smp.ptr<uint8_t>()),
                reinterpret_cast<uint32_t*>(d_cnt.ptr<int32_t>()), 1u, nullptr));
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            tsdf_kernels::TsdfDepthCalSample s{};
            EXPECT_EQ(cudaMemcpy(&s, d_smp.ptr<uint8_t>(), sizeof(s), cudaMemcpyDeviceToHost), cudaSuccess);

            // Also verify calibrated decode via Pass-3a validate on crossing scaled by exp(c0):
            // at (0,0,4*scale) on optical axis: r_norm=0, log(d/L_ref)=0 => d_cal = d * exp(c0) = 4*scale*exp(0.02)!
            const float z_cal = 4.0f * scale * std::exp(0.02f);
            tsdf_kernels::TsdfCrossing cr{0ull, 0.0f, 0.0f, z_cal, 0.0f, 0.0f, -1.0f, 0.05f * scale, 0.02f * scale, 1.0f, 4u, 0u};
            auto d_cr = lfs::core::Tensor::empty({sizeof(cr)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
            auto d_vi = lfs::core::Tensor::zeros({sizeof(tsdf_kernels::TsdfVisibility)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
            EXPECT_EQ(cudaMemcpy(d_cr.ptr<uint8_t>(), &cr, sizeof(cr), cudaMemcpyHostToDevice), cudaSuccess);
            tsdf_kernels::TsdfGridDevice grid{};
            grid.voxel_size = 0.05f * scale;
            grid.trunc_dist = 0.10f * scale;
            EXPECT_TRUE(tsdf_kernels::launch_tsdf_validate_view(
                grid, vgpu, 0.5f, 0.1f * scale,
                reinterpret_cast<tsdf_kernels::TsdfCrossing*>(d_cr.ptr<uint8_t>()), 1u,
                reinterpret_cast<tsdf_kernels::TsdfVisibility*>(d_vi.ptr<uint8_t>()), nullptr));
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            tsdf_kernels::TsdfVisibility vi{};
            EXPECT_EQ(cudaMemcpy(&vi, d_vi.ptr<uint8_t>(), sizeof(vi), cudaMemcpyDeviceToHost), cudaSuccess);
            EXPECT_EQ(vi.support_views, 1u);
            return s;
        };
        const auto s1 = run_scale(1.0f);
        const auto s10 = run_scale(10.0f);
        EXPECT_EQ(s1.point_id, 0u);
        EXPECT_EQ(s10.point_id, 0u);
        EXPECT_NEAR(s1.d_sfm * 10.0f, s10.d_sfm, 1.0e-4f);
        EXPECT_NEAR(s1.d_aff * 10.0f, s10.d_aff, 1.0e-4f);
        EXPECT_NEAR(s1.dz, s10.dz, 1.0e-6f);
    }

    TEST(DepthSeedInitTest, Stage3C5JointCompetingSurfaceResolvesMoundDoubleLayer) {
        using namespace lfs::training;
        // Synthetic double-layer mound: view directly observes the true lower road at z=10.23m
        // (separated by 23cm < 0.025*10m Pass-3a margin from an erroneous upper ghost at z=10.00m).
        // Pass 3c MUST contradict the upper ghost (extra_free==1) while NEVER contradicting the lower
        // road OR an occluded rear wall behind a foreground object!
        constexpr int W = 32, H = 32;
        tsdf_cam::TsdfCameraModel cam{};
        cam.valid = true;
        cam.calib_residual_zero = true;
        cam.width = W;
        cam.height = H;
        cam.fx = 80.0f;
        cam.fy = 80.0f;
        cam.cx = 16.0f;
        cam.cy = 16.0f;
        cam.lens.kind = fast_lfs::rasterization::ProjectionKind::Pinhole;
        cam.w2c[0] = 1.0f;
        cam.w2c[5] = 1.0f;
        cam.w2c[10] = 1.0f;
        cam.w2c[15] = 1.0f;

        std::vector<float> depth_h(W * H, 10.23f), mask_h(W * H, 1.0f);
        std::vector<float> nrm_h(3 * W * H, 0.0f), rgb_h(3 * W * H, 0.5f);
        for (int i = 0; i < W * H; ++i)
            nrm_h[2 * W * H + i] = -1.0f;
        auto d_depth = lfs::core::Tensor::from_vector(depth_h, {H, W}, lfs::core::Device::CUDA);
        auto d_mask = lfs::core::Tensor::from_vector(mask_h, {H, W}, lfs::core::Device::CUDA);
        auto d_nrm = lfs::core::Tensor::from_vector(nrm_h, {3, H, W}, lfs::core::Device::CUDA);
        auto d_rgb = lfs::core::Tensor::from_vector(rgb_h, {3, H, W}, lfs::core::Device::CUDA);

        DepthSeedViewGpu vgpu{};
        vgpu.cam = cam;
        vgpu.depth = d_depth.ptr<float>();
        vgpu.normal = d_nrm.ptr<float>();
        vgpu.rgb = d_rgb.ptr<float>();
        vgpu.mask = d_mask.ptr<float>();
        vgpu.width = W;
        vgpu.height = H;
        vgpu.anchor_model = 1;
        vgpu.anchor_scale = 1.0f;
        vgpu.use_optical_axis_depth = true;

        std::vector<tsdf_kernels::TsdfSurfelOut> surfels(3);
        // 0: erroneous upper ghost at z=10.00m (23cm in front of true road at 10.23m, sigma=0.02m)
        surfels[0] = tsdf_kernels::TsdfSurfelOut{0.0f, 0.0f, 10.00f, 0.0f, 0.0f, -1.0f, 0.5f, 0.5f, 0.5f,
                                                 0.04f, 0.02f, 1.0f, 1.0f, 1.0f, 1.0f, 5u, 7u, 1u, 0u, 0u, 0u};
        // 1: true lower road directly observed at z=10.23m
        surfels[1] = tsdf_kernels::TsdfSurfelOut{0.0f, 0.0f, 10.23f, 0.0f, 0.0f, -1.0f, 0.5f, 0.5f, 0.5f,
                                                 0.04f, 0.02f, 1.0f, 1.0f, 1.0f, 1.0f, 6u, 9u, 0u, 0u, 0u, 0u};
        // 2: occluded rear wall at z=12.00m behind observed road -> MUST ABSTAIN (extra_free==0)!
        surfels[2] = tsdf_kernels::TsdfSurfelOut{0.0f, 0.0f, 12.00f, 0.0f, 0.0f, -1.0f, 0.5f, 0.5f, 0.5f,
                                                 0.04f, 0.02f, 1.0f, 1.0f, 1.0f, 1.0f, 4u, 6u, 0u, 0u, 0u, 0u};
        auto d_surf = lfs::core::Tensor::empty({3 * sizeof(tsdf_kernels::TsdfSurfelOut)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        auto d_back = lfs::core::Tensor::zeros({W * H * sizeof(uint64_t)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        auto d_ef = lfs::core::Tensor::zeros({3}, lfs::core::Device::CUDA, lfs::core::DataType::Int32);
        ASSERT_EQ(cudaMemcpy(d_surf.ptr<uint8_t>(), surfels.data(), 3 * sizeof(tsdf_kernels::TsdfSurfelOut), cudaMemcpyHostToDevice), cudaSuccess);

        tsdf_kernels::TsdfGridDevice grid{};
        grid.voxel_size = 0.04f;
        grid.trunc_dist = 0.08f;
        ASSERT_TRUE(tsdf_kernels::launch_tsdf_joint_competing_visibility(
            grid, vgpu, 0.5f, 0.1f,
            reinterpret_cast<tsdf_kernels::TsdfSurfelOut*>(d_surf.ptr<uint8_t>()), 3u,
            reinterpret_cast<uint64_t*>(d_back.ptr<uint8_t>()),
            reinterpret_cast<uint32_t*>(d_ef.ptr<int32_t>()), nullptr));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        uint32_t ef_h[3] = {};
        ASSERT_EQ(cudaMemcpy(ef_h, d_ef.ptr<int32_t>(), sizeof(ef_h), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(ef_h[0], 1u); // Upper ghost contradicted by observed lower road!
        EXPECT_EQ(ef_h[1], 0u); // Observed true road untouched!
        EXPECT_EQ(ef_h[2], 0u); // Occluded rear wall strictly abstains!
    }

    TEST(DepthSeedInitTest, ColmapAttachesDepthAndNormalWithoutDepthLossAndTrainerGapFillsOutOfTheBox) {
        namespace fs = std::filesystem;
        struct ScopedImageLoader {
            ScopedImageLoader() {
                lfs::core::set_image_loader([](const lfs::core::ImageLoadParams& p) {
                    auto [data, w, h, c] = lfs::core::load_image(p.path, p.resize_factor, p.max_width);
                    if (!data)
                        throw std::runtime_error("failed to load synthetic image");
                    std::vector<float> buf(static_cast<size_t>(c) * static_cast<size_t>(h) * static_cast<size_t>(w));
                    for (int y = 0; y < h; ++y) {
                        for (int x = 0; x < w; ++x) {
                            for (int ch = 0; ch < c; ++ch) {
                                buf[(static_cast<size_t>(ch) * h + y) * w + x] =
                                    static_cast<float>(data[(static_cast<size_t>(y) * w + x) * c + ch]) / 255.0f;
                            }
                        }
                    }
                    lfs::core::free_image(data);
                    return lfs::core::Tensor::from_vector(
                        buf,
                        lfs::core::TensorShape({static_cast<size_t>(c), static_cast<size_t>(h), static_cast<size_t>(w)}),
                        lfs::core::Device::CPU);
                });
            }
            ~ScopedImageLoader() { lfs::core::set_image_loader({}); }
        } loader_guard;

        const fs::path root = fs::temp_directory_path() / "lfs_tsdf_autoseed_e2e_test";
        std::error_code ec;
        fs::remove_all(root, ec);
        fs::create_directories(root / "images");
        fs::create_directories(root / "depth");
        fs::create_directories(root / "normals");
        fs::create_directories(root / "sparse" / "0");

        constexpr int W = 96, H = 96;
        constexpr float F = 96.0f;
        // 8 pinhole cameras looking along +Z at a flat sloped wall z = 3.5 + 0.4 * x + 0.4 * y
        // (4 disjoint integration + 4 disjoint validation views). Sparse SfM points exist ONLY
        // on the outer ring, leaving a genuine central void for volumetric TSDF gap-fill.
        const std::vector<float> cam_xs = {-0.7f, -0.5f, -0.3f, -0.1f, 0.1f, 0.3f, 0.5f, 0.7f};
        std::vector<uint8_t> rgb_img(static_cast<size_t>(W) * H * 3, 140);
        // Plane normal for z - 0.4*x - 0.4*y = 3.5 facing -Z: normalize((0.4, 0.4, -1.0))
        const float n_len = std::sqrt(0.4f * 0.4f + 0.4f * 0.4f + 1.0f);
        const uint8_t nx_u8 = static_cast<uint8_t>(std::lround((0.5f * (0.4f / n_len) + 0.5f) * 255.0f));
        const uint8_t ny_u8 = static_cast<uint8_t>(std::lround((0.5f * (0.4f / n_len) + 0.5f) * 255.0f));
        const uint8_t nz_u8 = static_cast<uint8_t>(std::lround((0.5f * (-1.0f / n_len) + 0.5f) * 255.0f));
        std::vector<uint8_t> nrm_img(static_cast<size_t>(W) * H * 3, 128);
        for (size_t i = 0; i < static_cast<size_t>(W) * H; ++i) {
            nrm_img[i * 3 + 0] = nx_u8;
            nrm_img[i * 3 + 1] = ny_u8;
            nrm_img[i * 3 + 2] = nz_u8;
        }
        for (size_t ci = 0; ci < cam_xs.size(); ++ci) {
            const std::string stem = std::format("frame_{:03d}", ci);
            std::vector<uint16_t> depth_img(static_cast<size_t>(W) * H);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const float rx = (static_cast<float>(x) + 0.5f - 0.5f * W) / F;
                    const float ry = (static_cast<float>(y) + 0.5f - 0.5f * H) / F;
                    const float z = (3.5f + 0.4f * cam_xs[ci]) / (1.0f - 0.4f * rx - 0.4f * ry);
                    depth_img[static_cast<size_t>(y) * W + x] =
                        static_cast<uint16_t>(std::lround((z / 10.0f) * 65535.0f));
                }
            }
            ASSERT_TRUE(lfs::core::save_png(root / "images" / (stem + ".png"), rgb_img.data(), W, H, 3, 8, 1));
            ASSERT_TRUE(lfs::core::save_png(root / "depth" / (stem + ".png"), depth_img.data(), W, H, 1, 16, 1));
            ASSERT_TRUE(lfs::core::save_png(root / "normals" / (stem + ".png"), nrm_img.data(), W, H, 3, 8, 1));
        }

        {
            std::ofstream f(root / "sparse" / "0" / "cameras.txt");
            f << "# Camera list\n1 PINHOLE " << W << " " << H << " " << F << " " << F << " " << (0.5f * W) << " " << (0.5f * H) << "\n";
        }
        // Build sparse outer-ring points on the plane z = 3.5 + 0.4 * x + 0.4 * y so the center is a genuine void.
        struct Pt {
            int id;
            float x, y, z;
        };
        std::vector<Pt> pts;
        int pid = 1;
        for (int iy = -24; iy <= 24; ++iy) {
            for (int ix = -24; ix <= 24; ++ix) {
                const float x = static_cast<float>(ix) * 0.06f;
                const float y = static_cast<float>(iy) * 0.06f;
                if (std::abs(x) < 0.55f && std::abs(y) < 0.55f)
                    continue; // central gap for TSDF gap-fill
                const float z = 3.5f + 0.4f * x + 0.4f * y;
                pts.push_back({pid++, x, y, z});
            }
        }
        {
            std::ofstream f(root / "sparse" / "0" / "points3D.txt");
            f << "# 3D point list\n";
            for (const auto& p : pts)
                f << p.id << " " << p.x << " " << p.y << " " << p.z << " 140 140 140 0.1 1 0 2 0\n";
        }
        {
            std::ofstream f(root / "sparse" / "0" / "images.txt");
            f << "# Image list\n";
            for (size_t ci = 0; ci < cam_xs.size(); ++ci) {
                // Identity rotation, camera at (cam_xs[ci], 0, 0) => T = (-cam_xs[ci], 0, 0).
                f << (ci + 1) << " 1 0 0 0 " << (-cam_xs[ci]) << " 0 0 1 " << std::format("frame_{:03d}.png", ci) << "\n";
                for (const auto& p : pts) {
                    const float u = F * ((p.x - cam_xs[ci]) / p.z) + 0.5f * W;
                    const float v = F * (p.y / p.z) + 0.5f * H;
                    if (u >= 0.5f && u < W - 0.5f && v >= 0.5f && v < H - 0.5f)
                        f << u << " " << v << " " << p.id << " ";
                }
                f << "\n";
            }
        }

        // 1) Verify COLMAP loader attaches depth_path and normal_path even when load_depths=false & load_normals=false.
        {
            auto loader = lfs::io::Loader::create();
            lfs::io::LoadOptions opts{};
            opts.load_depths = false;
            opts.load_normals = false;
            opts.load_masks = false;
            auto loaded = loader->load(root, opts);
            ASSERT_TRUE(loaded.has_value()) << loaded.error().message;
            const auto& loaded_scene = std::get<lfs::io::LoadedScene>(loaded->data);
            ASSERT_EQ(loaded_scene.cameras.size(), cam_xs.size());
            for (const auto& cam : loaded_scene.cameras) {
                EXPECT_TRUE(cam->has_depth()) << cam->image_name();
                EXPECT_TRUE(cam->has_normal()) << cam->image_name();
            }
        }

        // 2) Verify Trainer executes Step-0 TSDF gap-fill out-of-the-box with use_depth_loss=false,
        //    normal_loss_weight=0, and NO env vars, while skipping cleanly when has_surface_seeds=true
        //    or when --profile lidar is active!
        const auto run_trainer_once = [&](const bool lidar_profile, const bool pre_seeded) -> size_t {
            lfs::core::param::TrainingParameters params{};
            params.dataset.data_path = root;
            params.dataset.output_path = root / (lidar_profile ? "out_lidar" : (pre_seeded ? "out_pre" : "out_sfm"));
            params.optimization = lfs::core::param::OptimizationParameters::mrnf_defaults();
            if (lidar_profile) {
                params.optimization.apply_training_profile(lfs::core::param::kTrainingProfileLidar);
            }
            params.optimization.iterations = 1;
            params.optimization.stop_refine = 0;
            params.optimization.use_depth_loss = false;
            params.optimization.use_normal_loss = false;
            params.optimization.normal_loss_weight = 0.0f;
            params.optimization.normal_consistency_weight = 0.0f;
            params.optimization.enable_eval = false;
            params.optimization.headless = true;
            params.optimization.max_cap = 50000;

            lfs::core::Scene scene;
            auto load_res = lfs::training::loadTrainingDataIntoScene(params, scene);
            EXPECT_TRUE(load_res.has_value());
            if (pre_seeded && scene.getInitialPointCloud())
                scene.getInitialPointCloud()->has_surface_seeds = true;
            auto init_res = lfs::training::initializeTrainingModel(params, scene);
            EXPECT_TRUE(init_res.has_value());

            lfs::training::Trainer trainer(scene);
            auto t_init = trainer.initialize(params);
            EXPECT_TRUE(t_init.has_value());
            auto t_run = trainer.train();
            EXPECT_TRUE(t_run.has_value());
            return trainer.get_strategy().get_model().size();
        };

        const size_t n_base = pts.size();
        const size_t n_sfm = run_trainer_once(/*lidar_profile=*/false, /*pre_seeded=*/false);
        const size_t n_preseeded = run_trainer_once(/*lidar_profile=*/false, /*pre_seeded=*/true);
        const size_t n_lidar = run_trainer_once(/*lidar_profile=*/true, /*pre_seeded=*/false);
        EXPECT_GT(n_sfm, n_base) << "SfM run with depth+normal on disk must auto-run Step-0 TSDF gap-fill";
        EXPECT_EQ(n_preseeded, n_base) << "Pre-seeded surface_seeds cloud must skip redundant TSDF gap-fill";
        EXPECT_EQ(n_lidar, n_base) << "LiDAR profile must remain 100% isolated from TSDF gap-fill";

        // 3) Mixed tracked + floating untracked COLMAP cloud (e.g. Studio SLAM dense+sparse hybrid export):
        //    COLMAP loader always preserves the full points3D.ply in point_cloud (zero resume/centralization
        //    drift) while attaching tracked_sfm_cloud for mixed clouds; Trainer transactionally replaces the
        //    model with tracked_sfm_cloud + TSDF ONLY when Step-0 TSDF is eligible (>= 6 paired views,
        //    non-LiDAR) and succeeds, preserving the original dense model intact on < 6 views or LiDAR.
        {
            constexpr size_t kUntrackedCount = 40;
            // Append 40 untracked floating points (track_len == 0) plus 1 single-view point
            // (track_len == 1) at z = 2.0 well in front of the z~3.5 plane; tracked_sfm_cloud
            // must retain only multi-view (track_len >= 2) landmarks.
            {
                std::ofstream f(root / "sparse" / "0" / "points3D.txt", std::ios::app);
                for (size_t i = 0; i < kUntrackedCount; ++i) {
                    const int id = pid + static_cast<int>(i);
                    if (i == 0)
                        f << id << " " << (-0.2f + 0.01f * static_cast<float>(i)) << " 0.0 2.0 128 128 128 0.0 1 0\n";
                    else
                        f << id << " " << (-0.2f + 0.01f * static_cast<float>(i)) << " 0.0 2.0 128 128 128 0.0\n";
                }
            }
            {
                std::ofstream ply(root / "sparse" / "0" / "points3D.ply");
                ply << "ply\nformat ascii 1.0\n"
                    << "element vertex " << (n_base + kUntrackedCount) << "\n"
                    << "property float x\nproperty float y\nproperty float z\n"
                    << "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                    << "end_header\n";
                for (const auto& p : pts)
                    ply << p.x << " " << p.y << " " << p.z << " 140 140 140\n";
                for (size_t i = 0; i < kUntrackedCount; ++i)
                    ply << (-0.2f + 0.01f * static_cast<float>(i)) << " 0.0 2.0 128 128 128\n";
            }

            // (a) Loader preserves full points3D.ply and attaches tracked_sfm_cloud with exact n_base points.
            {
                auto loader = lfs::io::Loader::create();
                lfs::io::LoadOptions opts{};
                opts.load_depths = false;
                opts.load_normals = false;
                opts.load_masks = false;
                auto res = loader->load(root, opts);
                ASSERT_TRUE(res.has_value()) << res.error().message;
                const auto& sc = std::get<lfs::io::LoadedScene>(res->data);
                ASSERT_TRUE(sc.point_cloud != nullptr);
                EXPECT_EQ(static_cast<size_t>(sc.point_cloud->size()), n_base + kUntrackedCount);
                ASSERT_TRUE(sc.point_cloud->tracked_sfm_cloud != nullptr);
                EXPECT_EQ(static_cast<size_t>(sc.point_cloud->tracked_sfm_cloud->size()), n_base);
            }

            // (b) Non-LiDAR Trainer with 8 paired views: Step-0 TSDF transactionally replaces the floating
            //     z=2.0 untracked points with tracked_sfm_cloud + clean TSDF surfels on z~3.5!
            {
                lfs::core::param::TrainingParameters params{};
                params.dataset.data_path = root;
                params.dataset.output_path = root / "out_mixed_sfm";
                params.optimization = lfs::core::param::OptimizationParameters::mrnf_defaults();
                params.optimization.iterations = 1;
                params.optimization.stop_refine = 0;
                params.optimization.use_depth_loss = false;
                params.optimization.use_normal_loss = false;
                params.optimization.normal_loss_weight = 0.0f;
                params.optimization.normal_consistency_weight = 0.0f;
                params.optimization.enable_eval = false;
                params.optimization.headless = true;
                params.optimization.max_cap = 50000;

                lfs::core::Scene scene;
                ASSERT_TRUE(lfs::training::loadTrainingDataIntoScene(params, scene).has_value());
                ASSERT_TRUE(lfs::training::initializeTrainingModel(params, scene).has_value());
                lfs::training::Trainer trainer(scene);
                ASSERT_TRUE(trainer.initialize(params).has_value());
                ASSERT_TRUE(trainer.train().has_value());
                const auto& model = trainer.get_strategy().get_model();
                EXPECT_GT(model.size(), n_base);
                auto means_cpu = model.means().cpu().contiguous();
                const float* mp = means_cpu.ptr<float>();
                size_t floating_near_2 = 0;
                for (size_t i = 0; i < model.size(); ++i) {
                    const float mx = mp[i * 3 + 0];
                    const float my = mp[i * 3 + 1];
                    const float mz = mp[i * 3 + 2];
                    if (std::abs(mx) < 0.35f && std::abs(my) < 0.35f && mz < 2.5f)
                        ++floating_near_2;
                }
                EXPECT_EQ(floating_near_2, 0u)
                    << "Transactional TSDF mixed-cloud replacement must drop floating untracked points at z=2.0";
            }

            // (c) LiDAR profile with mixed cloud: MUST skip TSDF and keep all n_base + kUntrackedCount points.
            EXPECT_EQ(run_trainer_once(/*lidar_profile=*/true, /*pre_seeded=*/false), n_base + kUntrackedCount);

            // (d) Fewer than 6 paired views (move 3 of 8 depth maps out of depth/ -> 5 paired): transactional skip
            //     MUST preserve the full original n_base + kUntrackedCount dense model untouched!
            fs::create_directories(root / "depth_hidden");
            for (size_t ci = 5; ci < 8; ++ci)
                fs::rename(root / "depth" / std::format("frame_{:03d}.png", ci),
                           root / "depth_hidden" / std::format("frame_{:03d}.png", ci));
            EXPECT_EQ(run_trainer_once(/*lidar_profile=*/false, /*pre_seeded=*/false), n_base + kUntrackedCount)
                << "Mixed-cloud TSDF must remain transactional and preserve dense init when < 6 paired views exist";
            for (size_t ci = 5; ci < 8; ++ci)
                fs::rename(root / "depth_hidden" / std::format("frame_{:03d}.png", ci),
                           root / "depth" / std::format("frame_{:03d}.png", ci));

            // (e) Pure untracked points3D.txt (0 tracked points, e.g. pure LiDAR): tracked_sfm_cloud is null.
            {
                {
                    std::ofstream f(root / "sparse" / "0" / "points3D.txt", std::ios::trunc);
                    f << "# 3D point list\n";
                    for (size_t i = 0; i < kUntrackedCount; ++i)
                        f << (i + 1) << " " << (-0.2f + 0.01f * static_cast<float>(i)) << " 0.0 2.0 128 128 128 0.0\n";
                }
                auto loader = lfs::io::Loader::create();
                lfs::io::LoadOptions opts{};
                opts.load_depths = false;
                opts.load_normals = false;
                opts.load_masks = false;
                auto res = loader->load(root, opts);
                ASSERT_TRUE(res.has_value()) << res.error().message;
                const auto& sc = std::get<lfs::io::LoadedScene>(res->data);
                ASSERT_TRUE(sc.point_cloud != nullptr);
                EXPECT_EQ(static_cast<size_t>(sc.point_cloud->size()), n_base + kUntrackedCount);
                EXPECT_EQ(sc.point_cloud->tracked_sfm_cloud, nullptr);
            }
        }

        fs::remove_all(root, ec);
    }

} // namespace
