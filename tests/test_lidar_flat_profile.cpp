/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "components/ppisp.hpp"
#include "core/camera.hpp"
#include "core/cuda/initial_scales.hpp"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "lfs/kernels/regularization.cuh"
#include "lfs/training/joint_adam_codec.hpp"
#include "losses/mask_loss.hpp"
#include "training/kernels/densification_kernels.hpp"
#include "training/kernels/grad_alpha.hpp"
#include "training/kernels/mrnf_kernels.hpp"
#include "training/lidar/lidar_mono_fusion.hpp"
#include "training/lidar_prior_projector.hpp"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/rasterization/fast_rasterizer.hpp"

#include <cmath>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <random>
#include <sstream>
#include <vector>

namespace {

    using namespace lfs::core;
    using namespace lfs::training;

    Camera make_pinhole_camera(const int width, const int height,
                               const float fx, const float fy,
                               const float cx, const float cy,
                               const int uid = 0) {
        const std::vector<float> R_data = {
            1.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 1.0f};
        const std::vector<float> T_data = {0.0f, 0.0f, 0.0f};
        Tensor R = Tensor::from_vector(R_data, {3, 3}, Device::CPU);
        Tensor T = Tensor::from_vector(T_data, {3}, Device::CPU);
        Camera cam(R, T, fx, fy, cx, cy,
                   Tensor(), Tensor(),
                   CameraModelType::PINHOLE,
                   "test_cam.png", {}, {},
                   width, height, uid, /*camera_id=*/1);
        (void)cam.world_view_transform();
        return cam;
    }

    void quat_wxyz_z_axis(const float w, const float x, const float y, const float z,
                          float& zx, float& zy, float& zz) {
        const float n = std::sqrt(w * w + x * x + y * y + z * z);
        const float qw = w / n;
        const float qx = x / n;
        const float qy = y / n;
        const float qz = z / n;
        zx = 2.0f * (qx * qz + qw * qy);
        zy = 2.0f * (qy * qz - qw * qx);
        zz = 1.0f - 2.0f * (qx * qx + qy * qy);
    }

    Tensor make_u8_cuda_tensor(const std::vector<uint8_t>& values, const TensorShape& shape) {
        Tensor cpu = Tensor::empty(shape, Device::CPU, DataType::UInt8);
        std::copy(values.begin(), values.end(), cpu.ptr<uint8_t>());
        return cpu.cuda();
    }

    TEST(LidarFlatProfileTest, EstimateKnnNormalsPlaneAndPlanarity) {
        // 1) Planar grid on z = 2.0 -> normal aligned with +/-Z and planarity near 1.0.
        std::vector<float> plane_pts;
        for (int iy = -5; iy <= 5; ++iy) {
            for (int ix = -5; ix <= 5; ++ix) {
                plane_pts.push_back(static_cast<float>(ix) * 0.05f);
                plane_pts.push_back(static_cast<float>(iy) * 0.05f);
                plane_pts.push_back(2.0f);
            }
        }
        const size_t n_plane = plane_pts.size() / 3;
        Tensor means_plane = Tensor::from_vector(plane_pts, {n_plane, 3}, Device::CUDA);
        Tensor normals_plane = Tensor::empty({n_plane, 3}, Device::CUDA);
        Tensor planarity_plane = Tensor::empty({n_plane}, Device::CUDA);
        cuda::estimate_knn_normals(means_plane, normals_plane, &planarity_plane);
        cudaDeviceSynchronize();

        const auto n_cpu = normals_plane.cpu();
        const auto p_cpu = planarity_plane.cpu();
        const float* np = n_cpu.ptr<float>();
        const float* pp = p_cpu.ptr<float>();
        for (size_t i = 0; i < n_plane; ++i) {
            const float len = std::sqrt(np[i * 3] * np[i * 3] + np[i * 3 + 1] * np[i * 3 + 1] + np[i * 3 + 2] * np[i * 3 + 2]);
            EXPECT_NEAR(len, 1.0f, 1e-4f);
            EXPECT_GT(std::fabs(np[i * 3 + 2]), 0.99f);
            EXPECT_GT(pp[i], 0.95f);
        }

        // 2) Isotropic 3D point cloud -> low mean planarity (< 0.5).
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        constexpr size_t n_vol = 256;
        std::vector<float> vol_pts(n_vol * 3);
        for (float& v : vol_pts)
            v = dist(rng);
        Tensor means_vol = Tensor::from_vector(vol_pts, {n_vol, 3}, Device::CUDA);
        Tensor normals_vol = Tensor::empty({n_vol, 3}, Device::CUDA);
        Tensor planarity_vol = Tensor::empty({n_vol}, Device::CUDA);
        cuda::estimate_knn_normals(means_vol, normals_vol, &planarity_vol);
        cudaDeviceSynchronize();

        const auto pv_cpu = planarity_vol.cpu();
        double pv_sum = 0.0;
        for (size_t i = 0; i < n_vol; ++i)
            pv_sum += pv_cpu.ptr<float>()[i];
        // Finite-sample 9-NN PCA on isotropic 3D points has E[1 - lam0/lam1] ~ 0.60 (well below planar ~1.0).
        EXPECT_LT(pv_sum / static_cast<double>(n_vol), 0.70);

        // 3) Degenerate < 3 points edge case -> safe fallback (0, 1, 0), planarity 0.
        Tensor means_small = Tensor::from_vector({0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f}, {2, 3}, Device::CUDA);
        Tensor normals_small = Tensor::empty({2, 3}, Device::CUDA);
        Tensor planarity_small = Tensor::empty({2}, Device::CUDA);
        cuda::estimate_knn_normals(means_small, normals_small, &planarity_small);
        cudaDeviceSynchronize();
        const auto ns_cpu = normals_small.cpu();
        const auto ps_cpu = planarity_small.cpu();
        EXPECT_FLOAT_EQ(ns_cpu.ptr<float>()[1], 1.0f);
        EXPECT_FLOAT_EQ(ps_cpu.ptr<float>()[0], 0.0f);
    }

    TEST(LidarFlatProfileTest, InitFlatSurfelRotationsAndScales) {
        const std::vector<float> means_vec = {
            0.0f, 0.0f, 1.0f,
            1.0f, 0.0f, 1.0f,
            0.0f, 1.0f, 1.0f,
            1.0f, 1.0f, 1.0f};
        const float inv_sqrt3 = 1.0f / std::sqrt(3.0f);
        const std::vector<float> normals_vec = {
            0.0f, 0.0f, 1.0f,                // +Z
            0.0f, 0.0f, -1.0f,               // -Z antiparallel singularity
            1.0f, 0.0f, 0.0f,                // +X
            inv_sqrt3, -inv_sqrt3, inv_sqrt3 // diagonal
        };
        const float init_s = 0.04f;
        const std::vector<float> log_s_vec(12, std::log(init_s));

        Tensor means = Tensor::from_vector(means_vec, {4, 3}, Device::CUDA);
        Tensor normals = Tensor::from_vector(normals_vec, {4, 3}, Device::CUDA);
        Tensor scaling = Tensor::from_vector(log_s_vec, {4, 3}, Device::CUDA);
        Tensor rotation = Tensor::zeros({4, 4}, Device::CUDA);

        constexpr float flat_ratio = 0.05f;
        constexpr float tangent_mult = 1.25f;
        cuda::init_flat_surfel_rotations_and_scales(means, normals, scaling, rotation, flat_ratio, tangent_mult, 1e-4f);
        cudaDeviceSynchronize();

        const auto s_cpu = scaling.cpu();
        const auto r_cpu = rotation.cpu();
        const float* sp = s_cpu.ptr<float>();
        const float* rp = r_cpu.ptr<float>();
        const float expected_tan = init_s * tangent_mult;
        const float expected_nrm = expected_tan * flat_ratio;

        for (size_t i = 0; i < 4; ++i) {
            EXPECT_NEAR(std::exp(sp[i * 3 + 0]), expected_tan, 1e-5f);
            EXPECT_NEAR(std::exp(sp[i * 3 + 1]), expected_tan, 1e-5f);
            EXPECT_NEAR(std::exp(sp[i * 3 + 2]), expected_nrm, 1e-5f);

            float zx, zy, zz;
            quat_wxyz_z_axis(rp[i * 4 + 0], rp[i * 4 + 1], rp[i * 4 + 2], rp[i * 4 + 3], zx, zy, zz);
            const float dot = zx * normals_vec[i * 3 + 0] +
                              zy * normals_vec[i * 3 + 1] +
                              zz * normals_vec[i * 3 + 2];
            EXPECT_NEAR(dot, 1.0f, 1e-4f) << "row " << i;
        }
    }

    TEST(LidarFlatProfileTest, InitFlatSurfelsMixedSuppliedAndZeroNormalsFallbackToKnnPca) {
        // 8x8 planar grid lying on y = 0 (true plane normal is +/-Y, orthogonal to default +Z).
        // First half carries zero normals (sparse SfM points), second half carries explicit +Y
        // normals (photometric surface seeds). Both halves must align to the plane normal rather
        // than falling back to world +Z.
        constexpr size_t kSide = 8;
        constexpr size_t kCount = kSide * kSide;
        std::vector<float> means_vec;
        std::vector<float> normals_vec;
        means_vec.reserve(kCount * 3);
        normals_vec.reserve(kCount * 3);
        for (size_t iz = 0; iz < kSide; ++iz) {
            for (size_t ix = 0; ix < kSide; ++ix) {
                means_vec.push_back(static_cast<float>(ix) * 0.1f);
                means_vec.push_back(0.0f);
                means_vec.push_back(static_cast<float>(iz) * 0.1f);
                const size_t idx = iz * kSide + ix;
                if (idx < kCount / 2) {
                    normals_vec.push_back(0.0f);
                    normals_vec.push_back(0.0f);
                    normals_vec.push_back(0.0f);
                } else {
                    normals_vec.push_back(0.0f);
                    normals_vec.push_back(1.0f);
                    normals_vec.push_back(0.0f);
                }
            }
        }
        const std::vector<float> log_s_vec(kCount * 3, std::log(0.05f));

        for (const bool adaptive : {false, true}) {
            Tensor means = Tensor::from_vector(means_vec, {kCount, 3}, Device::CUDA);
            Tensor normals = Tensor::from_vector(normals_vec, {kCount, 3}, Device::CUDA);
            Tensor scaling = Tensor::from_vector(log_s_vec, {kCount, 3}, Device::CUDA);
            Tensor rotation = Tensor::zeros({kCount, 4}, Device::CUDA);

            cuda::init_flat_surfel_rotations_and_scales(
                means, normals, scaling, rotation, 0.12f, 1.0f, 1e-4f, adaptive,
                /*prefer_planar_over_rod=*/true);
            cudaDeviceSynchronize();

            const auto r_cpu = rotation.cpu();
            const float* rp = r_cpu.ptr<float>();
            for (size_t iz = 0; iz < kSide; ++iz) {
                for (size_t ix = 0; ix < kSide; ++ix) {
                    const size_t i = iz * kSide + ix;
                    if (adaptive && (ix == 0 || ix + 1 == kSide || iz == 0 || iz + 1 == kSide))
                        continue; // grid boundary points have asymmetric 1D-biased KNN under adaptive classification
                    float zx, zy, zz;
                    quat_wxyz_z_axis(rp[i * 4 + 0], rp[i * 4 + 1], rp[i * 4 + 2], rp[i * 4 + 3], zx, zy, zz);
                    if (i < kCount / 2) {
                        EXPECT_GT(std::abs(zy), 0.99f) << "sparse row " << i << " adaptive=" << adaptive;
                    } else {
                        EXPECT_NEAR(zy, 1.0f, 1e-4f) << "seed row " << i << " adaptive=" << adaptive;
                    }
                }
            }
        }
    }

    TEST(LidarFlatProfileTest, SplatDataFlatInitPreservesNonAdaptiveLidarIsolationAcrossAllFourFlags) {
        // 1D line of 80 points with supplied +Y normals: under geometry_adaptive=true, points are
        // classified as 1D rods (normal axis = major +X); under geometry_adaptive=false (legacy
        // LiDAR without use_lidar_priors), supplied +Y normals are preserved verbatim!
        constexpr size_t kCount = 80;
        std::vector<float> pts(kCount * 3);
        std::vector<float> colors(kCount * 3, 0.5f);
        std::vector<float> normals(kCount * 3, 0.0f);
        for (size_t i = 0; i < kCount; ++i) {
            pts[i * 3 + 0] = static_cast<float>(i) * 0.05f;
            pts[i * 3 + 1] = 0.0f;
            pts[i * 3 + 2] = 0.0f;
            normals[i * 3 + 1] = 1.0f;
        }
        PointCloud pcd;
        pcd.means = Tensor::from_vector(pts, {kCount, 3}, Device::CPU);
        pcd.colors = Tensor::from_vector(colors, {kCount, 3}, Device::CPU);
        pcd.normals = Tensor::from_vector(normals, {kCount, 3}, Device::CPU);

        for (int mode = 0; mode < 3; ++mode) {
            param::TrainingParameters params{};
            params.optimization = param::OptimizationParameters::mrnf_defaults();
            params.optimization.flat_init = true;
            params.optimization.flat_init_ratio = 0.10f;
            params.optimization.use_lidar_priors = false;
            if (mode == 0)
                params.optimization.lidar_solid_field = true;
            else if (mode == 1)
                params.optimization.lidar_depth_weight = 0.01f;
            else
                params.optimization.training_profile = std::string(param::kTrainingProfileLidar);

            auto model_res = init_model_from_pointcloud(
                params, Tensor::from_vector({2.0f, 0.0f, 0.0f}, {3}, Device::CPU), pcd);
            ASSERT_TRUE(model_res.has_value()) << "mode=" << mode;
            const auto r_cpu = model_res->rotation_raw().cpu();
            const float* rp = r_cpu.ptr<float>();
            // Interior point on the 1D line must keep its supplied +Y normal (NOT become a +X rod).
            float zx, zy, zz;
            quat_wxyz_z_axis(rp[40 * 4 + 0], rp[40 * 4 + 1], rp[40 * 4 + 2], rp[40 * 4 + 3], zx, zy, zz);
            EXPECT_NEAR(std::abs(zy), 1.0f, 1e-4f) << "mode=" << mode;
            EXPECT_NEAR(std::abs(zx), 0.0f, 1e-4f) << "mode=" << mode;
        }
    }

    TEST(LidarFlatProfileTest, EnforceFlatScalesClampsAndRespectsFrozen) {
        const std::vector<float> log_s = {
            std::log(0.10f), std::log(0.08f), std::log(0.05f),  // puffy (0.05 / 0.08 = 0.625 > 0.1)
            std::log(0.10f), std::log(0.08f), std::log(0.002f), // already flat (0.002 / 0.08 = 0.025 < 0.1)
            std::log(0.10f), std::log(0.08f), std::log(0.06f),  // puffy, but frozen
        };
        Tensor scaling = Tensor::from_vector(log_s, {3, 3}, Device::CUDA);
        Tensor frozen = Tensor::from_vector(std::vector<bool>{false, false, true}, {3}, Device::CUDA);

        cuda::enforce_flat_scales(scaling, frozen, /*max_flatness_ratio=*/0.10f);
        cudaDeviceSynchronize();

        const auto s_cpu = scaling.cpu();
        const float* sp = s_cpu.ptr<float>();
        // Row 0 clamped to 0.08 * 0.10 = 0.008.
        EXPECT_NEAR(std::exp(sp[0]), 0.10f, 1e-5f);
        EXPECT_NEAR(std::exp(sp[1]), 0.08f, 1e-5f);
        EXPECT_NEAR(std::exp(sp[2]), 0.008f, 1e-5f);
        // Row 1 already flat -> untouched.
        EXPECT_NEAR(std::exp(sp[5]), 0.002f, 1e-6f);
        // Row 2 frozen -> untouched.
        EXPECT_NEAR(std::exp(sp[8]), 0.06f, 1e-5f);

        // Edge ratios (0.0, 1.0) and empty tensor must be safe no-ops.
        cuda::enforce_flat_scales(scaling, frozen, 0.0f);
        cuda::enforce_flat_scales(scaling, frozen, 1.0f);
        Tensor empty_s = Tensor::empty({0, 3}, Device::CUDA);
        cuda::enforce_flat_scales(empty_s, Tensor(), 0.10f);
        cudaDeviceSynchronize();
        EXPECT_NEAR(std::exp(scaling.cpu().ptr<float>()[8]), 0.06f, 1e-5f);
    }

    TEST(LidarFlatProfileTest, NativeTiltedPlaneSharesFastGSDepthAndNormals) {
        std::vector<float> points, normals;
        for (int y = -16; y <= 16; ++y)
            for (int x = -16; x <= 16; ++x) {
                points.insert(points.end(), {3 + .04f * x, .04f * y, 4 + .01f * x});
                normals.insert(normals.end(), {.2425356f, 0, -.9701425f});
            }
        LidarPriorProjector projector;
        const size_t n = points.size() / 3;
        ASSERT_TRUE(projector.initialize(Tensor::from_vector(points, {n, 3}, Device::CUDA),
                                         Tensor::from_vector(normals, {n, 3}, Device::CUDA), {.min_radius = .12f, .native_lens_domain = true}));
        auto bg = Tensor::zeros({3}, Device::CUDA);
        constexpr int side = 160, idx = 80 * side + 110;
        for (auto type : {CameraModelType::PINHOLE, CameraModelType::FISHEYE, CameraModelType::THIN_PRISM_FISHEYE}) {
            SCOPED_TRACE(int(type));
            const bool pinhole = type == CameraModelType::PINHOLE;
            const auto radial = pinhole ? Tensor::from_vector({.03f, -.01f, .002f, .01f, -.002f, .001f}, {6}, Device::CPU)
                                        : Tensor::from_vector({-.2f, .01f, 0.f, 0.f}, {4}, Device::CPU);
            const auto prism = type == CameraModelType::THIN_PRISM_FISHEYE ? Tensor::from_vector({.001f, -.002f, .003f, -.001f, .04f, -.03f}, {6}, Device::CPU) : Tensor{};
            auto camera_at = [&](float cx, float cy) {
                return Camera(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 120, 120, cx, cy,
                              radial, prism, type, "tilt.png", {}, {}, side, side, 0);
            };
            const auto lens = resolve_fastgs_lens(camera_at(80, 80)).value();
            const auto p = fast_lfs::rasterization::native::project(lens, 120.f, 120.f, 0.f, 0.f, 3.f, 0.f, 4.f);
            ASSERT_TRUE(p.valid);
            auto camera = camera_at(110.5f - p.mean_x, 80.5f - p.mean_y);
            Tensor depth, normal;
            ASSERT_TRUE(projector.project(camera, side, side, depth, normal));
            auto model = SplatData(0, Tensor::from_vector({3.f, 0.f, 4.f}, {1, 3}, Device::CUDA), Tensor::zeros({1, 1, 3}, Device::CUDA),
                                   Tensor::zeros({1, 0, 3}, Device::CUDA), Tensor::from_vector({-2.f, -2.f, -7.f}, {1, 3}, Device::CUDA),
                                   Tensor::from_vector({.9925076f, 0.f, -.1221833f, 0.f}, {1, 4}, Device::CUDA), Tensor::full({1}, 1.f, Device::CUDA), 1.f);
            auto f = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, false, {}, true, true, 0.f, false, nullptr, true);
            ASSERT_TRUE(f);
            const auto d = depth.cpu().to_vector(), a = f->first.alpha.cpu().to_vector(), z = f->first.depth.cpu().to_vector();
            const auto lidar_n = normal.cpu().to_vector(), splat_n = f->first.normal.cpu().to_vector();
            EXPECT_NEAR(d[idx], pinhole ? 4.f : 5.f, 1e-3f);
            EXPECT_NEAR(lidar_n[idx + 2 * side * side], -.9701425f, 1e-3f);
            for (int k = 0; k < 3; ++k)
                EXPECT_NEAR(lidar_n[idx + k * side * side], splat_n[idx + k * side * side] / a[idx], 1e-3f);
            for (int i : {idx - 1, idx, idx + 1}) {
                ASSERT_GT(a[i], .1f);
                EXPECT_NEAR(z[i] / a[i], d[i], .002f);
            }
            const auto valid = native_lens_validity(camera, lens, depth.stream()).cpu();
            ASSERT_TRUE(valid.ptr<uint8_t>()[idx]);
            for (int i = 0; i < side * side; ++i)
                if (!valid.ptr<uint8_t>()[i])
                    ASSERT_EQ(d[i], 0.f);
        }
    }

    TEST(LidarFlatProfileTest, LidarPriorProjectorPinholeOcclusionAndSky) {
        // Front wall at z=2.0 covering left half (x in [-0.6, 0.0]), back wall at z=4.0 covering full width.
        std::vector<float> pts;
        std::vector<float> nrms;
        for (int iy = -20; iy <= 20; ++iy) {
            for (int ix = -20; ix <= 0; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.03f);
                pts.push_back(static_cast<float>(iy) * 0.03f);
                pts.push_back(2.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        for (int iy = -20; iy <= 20; ++iy) {
            for (int ix = -20; ix <= 20; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.06f);
                pts.push_back(static_cast<float>(iy) * 0.06f);
                pts.push_back(4.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        const size_t n = pts.size() / 3;
        Tensor means = Tensor::from_vector(pts, {n, 3}, Device::CUDA);
        Tensor normals = Tensor::from_vector(nrms, {n, 3}, Device::CUDA);

        LidarPriorProjector projector;
        LidarPriorProjector::Config cfg{};
        cfg.radius_scale = 2.0f;
        cfg.min_radius = 0.04f;
        ASSERT_TRUE(projector.initialize(means, normals, cfg));
        EXPECT_EQ(projector.point_count(), n);
        EXPECT_TRUE(projector.has_oriented_normals());

        Camera cam = make_pinhole_camera(128, 128, 120.0f, 120.0f, 64.0f, 64.0f);
        Tensor depth_out, normal_out;
        ASSERT_TRUE(projector.project(cam, 128, 128, depth_out, normal_out));
        cudaDeviceSynchronize();

        ASSERT_EQ(depth_out.shape(), TensorShape({128, 128}));
        ASSERT_EQ(normal_out.shape(), TensorShape({3, 128, 128}));

        const auto d_cpu = depth_out.cpu();
        const auto n_cpu = normal_out.cpu();
        const float* dp = d_cpu.ptr<float>();
        const float* np = n_cpu.ptr<float>();

        // Left-center pixel (x=48, y=64): front wall at z=2.0 occludes back wall at z=4.0.
        const int idx_front = 64 * 128 + 48;
        EXPECT_NEAR(dp[idx_front], 2.0f, 0.05f);
        EXPECT_NEAR(np[0 * 128 * 128 + idx_front], 0.0f, 0.05f);
        EXPECT_NEAR(np[1 * 128 * 128 + idx_front], 0.0f, 0.05f);
        EXPECT_NEAR(np[2 * 128 * 128 + idx_front], -1.0f, 0.05f);

        // Right-center pixel (x=82, y=64): only back wall at z=4.0 is visible.
        const int idx_back = 64 * 128 + 82;
        EXPECT_NEAR(dp[idx_back], 4.0f, 0.08f);
        EXPECT_NEAR(np[2 * 128 * 128 + idx_back], -1.0f, 0.05f);

        // Top-left corner (x=2, y=2): sky (uncovered -> depth == 0, normal == 0).
        const int idx_sky = 2 * 128 + 2;
        EXPECT_FLOAT_EQ(dp[idx_sky], 0.0f);
        EXPECT_FLOAT_EQ(np[2 * 128 * 128 + idx_sky], 0.0f);
    }

    TEST(LidarFlatProfileTest, LidarPriorProjectorPlanarityGating) {
        // Volumetric isotropic bush cluster at (0, 0, 2.5) -> depth stays valid while gated normal drops to 0.
        std::mt19937 rng(123);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        constexpr size_t n = 400;
        std::vector<float> pts(n * 3);
        std::vector<float> nrms(n * 3);
        for (size_t i = 0; i < n; ++i) {
            pts[i * 3 + 0] = dist(rng);
            pts[i * 3 + 1] = dist(rng);
            pts[i * 3 + 2] = 2.5f + dist(rng);
            nrms[i * 3 + 0] = 0.0f;
            nrms[i * 3 + 1] = 0.0f;
            nrms[i * 3 + 2] = -1.0f;
        }
        Tensor means = Tensor::from_vector(pts, {n, 3}, Device::CUDA);
        Tensor normals = Tensor::from_vector(nrms, {n, 3}, Device::CUDA);
        Camera cam = make_pinhole_camera(64, 64, 120.0f, 120.0f, 32.0f, 32.0f);

        LidarPriorProjector gated;
        LidarPriorProjector::Config cfg_gated{};
        cfg_gated.min_planarity = 0.70f;
        cfg_gated.full_planarity = 0.90f;
        cfg_gated.radius_scale = 2.5f;
        cfg_gated.min_radius = 0.05f;
        ASSERT_TRUE(gated.initialize(means, normals, cfg_gated));

        Tensor d_gated, n_gated;
        ASSERT_TRUE(gated.project(cam, 64, 64, d_gated, n_gated));
        cudaDeviceSynchronize();

        LidarPriorProjector ungated;
        LidarPriorProjector::Config cfg_ungated = cfg_gated;
        cfg_ungated.min_planarity = 0.0f;
        ASSERT_TRUE(ungated.initialize(means, normals, cfg_ungated));
        Tensor d_ungated, n_ungated;
        ASSERT_TRUE(ungated.project(cam, 64, 64, d_ungated, n_ungated));
        cudaDeviceSynchronize();

        const auto dg_cpu = d_gated.cpu();
        const auto ng_cpu = n_gated.cpu();
        const auto nu_cpu = n_ungated.cpu();
        int depth_valid = 0;
        int normal_valid_gated = 0;
        int normal_valid_ungated = 0;
        for (int p = 0; p < 64 * 64; ++p) {
            if (dg_cpu.ptr<float>()[p] > 0.0f)
                ++depth_valid;
            const float nx = ng_cpu.ptr<float>()[p];
            const float ny = ng_cpu.ptr<float>()[64 * 64 + p];
            const float nz = ng_cpu.ptr<float>()[2 * 64 * 64 + p];
            if (nx * nx + ny * ny + nz * nz > 0.25f)
                ++normal_valid_gated;
            const float ux = nu_cpu.ptr<float>()[p];
            const float uy = nu_cpu.ptr<float>()[64 * 64 + p];
            const float uz = nu_cpu.ptr<float>()[2 * 64 * 64 + p];
            if (ux * ux + uy * uy + uz * uz > 0.25f)
                ++normal_valid_ungated;
        }
        EXPECT_GT(depth_valid, 200);
        EXPECT_EQ(normal_valid_ungated, depth_valid);
        // Planarity gating suppresses normal supervision on volumetric points while preserving metric depth.
        EXPECT_LT(normal_valid_gated, normal_valid_ungated * 2 / 3);
    }

    TEST(LidarFlatProfileTest, LidarPriorProjectorSupportShellAndCameraCorridorCarving) {
        // Near wall at z=3.0m (dense) + far building patch at z=20.0m (sparse).
        std::vector<float> pts;
        for (int iy = -15; iy <= 15; ++iy) {
            for (int ix = -15; ix <= 15; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.05f);
                pts.push_back(static_cast<float>(iy) * 0.05f);
                pts.push_back(3.0f);
            }
        }
        // Mid-field building anchor at (0, 0, 8.5) (in 6-11m Zone 1)
        pts.push_back(0.0f);
        pts.push_back(0.0f);
        pts.push_back(8.5f);
        const size_t n_pts = pts.size() / 3;

        LidarPriorProjector projector;
        ASSERT_TRUE(projector.initialize(Tensor::from_vector(pts, {n_pts, 3}, Device::CUDA), Tensor()));
        ASSERT_TRUE(projector.has_support_shell());

        auto cam = std::make_shared<Camera>(make_pinhole_camera(128, 128, 120.0f, 120.0f, 64.0f, 64.0f));
        std::vector<std::shared_ptr<Camera>> cams = {cam};
        // Camera at origin (0,0,0), nearest LiDAR is at z=3.0m -> clear corridor bubble r = 0.80m.
        const size_t n_bubbles = projector.set_camera_corridor(cams, 0.70f, 0.80f, 0.25f, 0.10f);
        EXPECT_EQ(n_bubbles, 1u);

        // 7 test Gaussians:
        // 0: On near LiDAR wall (0, 0, 3.0) with giant protruding scale (0.8m along Z into empty air) ->
        //    center survives AND Z scale MUST BE CLAMPED back inside fine shell (<= 0.04m)!
        // 1: Floating black archway curtain in empty air (0, 0, 1.5), op=0.98 -> MUST BE HARD-KILLED
        // 2: Camera-blinding floater (0, 0, 0.20) inside corridor bubble -> MUST BE HARD-KILLED
        // 3: Mid-field facade splat (0.20, 0, 8.5) (6-11m from cam, within 25-35cm mid shell) -> MUST SURVIVE
        // 4: Near-field empty-air blob (2.5, 0, 4.5) (5.15m from cam, outside fine shell) -> MUST BE HARD-KILLED
        // 5: Frozen out-of-shell splat (0, 0, 1.5) -> MUST SURVIVE
        // 6: Near-field splat offset 0.25m from near wall (0, 0, 2.75) (outside tight fine shell) -> MUST BE HARD-KILLED
        const auto logit = [](float p) { return std::log(p / (1.0f - p)); };
        const std::vector<float> gs_means = {
            0.0f, 0.0f, 3.0f,
            0.0f, 0.0f, 1.5f,
            0.0f, 0.0f, 0.20f,
            0.20f, 0.0f, 8.5f,
            2.5f, 0.0f, 4.5f,
            0.0f, 0.0f, 1.5f,
            0.0f, 0.0f, 2.75f};
        const std::vector<float> init_logits = {
            logit(0.95f), logit(0.98f), logit(0.95f), logit(0.90f), logit(0.90f), logit(0.95f), logit(0.95f)};
        std::vector<float> init_scales(7 * 3, std::log(0.02f));
        init_scales[0 * 3 + 0] = std::log(0.25f); // along wall X (stays on wall -> clamped to wall_cap <= 0.10m)
        init_scales[0 * 3 + 2] = std::log(0.80f); // along Z into empty air -> clamped to edge_cap <= 0.035m!
        std::vector<float> init_rots(7 * 4, 0.0f);
        for (int k = 0; k < 7; ++k)
            init_rots[k * 4 + 0] = 1.0f; // identity quaternion
        Tensor means = Tensor::from_vector(gs_means, {7, 3}, Device::CUDA);
        Tensor raw_op = Tensor::from_vector(init_logits, {7, 1}, Device::CUDA);
        Tensor scales = Tensor::from_vector(init_scales, {7, 3}, Device::CUDA);
        Tensor rots = Tensor::from_vector(init_rots, {7, 4}, Device::CUDA);
        Tensor frozen = Tensor::from_vector(
            std::vector<bool>{false, false, false, false, false, true, false}, {7}, Device::CUDA);
        Tensor deleted = Tensor::zeros_bool({7}, Device::CUDA);

        const size_t killed = projector.enforce_support_shell(
            means, raw_op, scales, rots, frozen, deleted, /*allow_distant_sky=*/false, nullptr,
            /*project_surface=*/true, /*readback_count=*/true);
        cudaDeviceSynchronize();

        EXPECT_EQ(killed, 4u);
        const auto op_cpu = raw_op.cpu();
        const float* op = op_cpu.ptr<float>();
        EXPECT_NEAR(op[0], init_logits[0], 1e-5f);
        EXPECT_LE(op[1], -9.5f);
        EXPECT_LE(op[2], -9.5f);
        EXPECT_NEAR(op[3], init_logits[3], 1e-5f);
        EXPECT_LE(op[4], -9.5f);
        EXPECT_NEAR(op[5], init_logits[5], 1e-5f);
        EXPECT_LE(op[6], -9.5f);

        // Splat 0's protruding Z-axis scale (0.80m) MUST have been clamped tight!
        const auto sc_cpu = scales.cpu();
        const float s0_z = std::exp(sc_cpu.ptr<float>()[0 * 3 + 2]);
        EXPECT_LE(s0_z, 0.04f);
        const float s0_x = std::exp(sc_cpu.ptr<float>()[0 * 3 + 0]);
        EXPECT_LE(s0_x, 0.11f);
    }

    TEST(LidarFlatProfileTest, LidarPriorProjectorSweepKillsOpaqueArchwayCurtain) {
        // Mural wall at z=5.0m; empty air archway in front at z=2.0m.
        std::vector<float> pts;
        for (int iy = -30; iy <= 30; ++iy) {
            for (int ix = -30; ix <= 30; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.05f);
                pts.push_back(static_cast<float>(iy) * 0.05f);
                pts.push_back(5.0f);
            }
        }
        const size_t n_pts = pts.size() / 3;
        LidarPriorProjector projector;
        LidarPriorProjector::Config cfg{};
        cfg.radius_scale = 2.0f;
        cfg.min_radius = 0.05f;
        ASSERT_TRUE(projector.initialize(Tensor::from_vector(pts, {n_pts, 3}, Device::CUDA), Tensor(), cfg));

        std::vector<std::shared_ptr<Camera>> cams;
        for (int k = 0; k < 6; ++k) {
            cams.push_back(std::make_shared<Camera>(make_pinhole_camera(128, 128, 120.0f, 120.0f, 64.0f, 64.0f)));
        }

        // 0: Opaque black archway curtain (op=0.98) at z=2.0 in front of z=5.0 mural -> MUST BE HARD-KILLED
        // 1: Translucent floater (op=0.35) at z=2.2 -> MUST BE HARD-KILLED
        // 2: Solid mural wall splat (op=0.98) at z=5.0 -> MUST SURVIVE
        // 3: Behind-wall splat at z=6.0 -> MUST SURVIVE
        // 4: Sky splat outside wall projection (-8, -8, 2.0) -> MUST SURVIVE
        const auto logit = [](float p) { return std::log(p / (1.0f - p)); };
        const std::vector<float> gs_means = {
            0.0f, 0.0f, 2.0f,
            0.15f, 0.0f, 2.2f,
            -0.1f, 0.0f, 5.0f,
            0.0f, 0.1f, 6.0f,
            -8.0f, -8.0f, 2.0f};
        const std::vector<float> init_logits = {
            logit(0.98f), logit(0.35f), logit(0.98f), logit(0.90f), logit(0.50f)};
        Tensor means = Tensor::from_vector(gs_means, {5, 3}, Device::CUDA);
        Tensor raw_op = Tensor::from_vector(init_logits, {5, 1}, Device::CUDA);
        Tensor frozen = Tensor::zeros_bool({5}, Device::CUDA);
        Tensor deleted = Tensor::zeros_bool({5}, Device::CUDA);

        const size_t killed = projector.sweep_freespace_floaters(
            cams, means, raw_op, frozen, deleted,
            /*max_views=*/6, /*max_sweep_dim=*/128, /*min_violations=*/3, /*logit_penalty=*/16.0f);
        cudaDeviceSynchronize();

        EXPECT_EQ(killed, 2u);
        const auto op_cpu = raw_op.cpu();
        const float* op = op_cpu.ptr<float>();
        EXPECT_LE(op[0], -9.5f);
        EXPECT_LE(op[1], -9.5f);
        EXPECT_NEAR(op[2], init_logits[2], 1e-5f);
        EXPECT_NEAR(op[3], init_logits[3], 1e-5f);
        EXPECT_NEAR(op[4], init_logits[4], 1e-5f);
    }

    TEST(LidarFlatProfileTest, PpispDisableVignettingKeepsVignettingZero) {
        PPISP::Config cfg{};
        cfg.lr = 1e-2;
        cfg.warmup_steps = 0;
        PPISP ppisp(100, cfg);
        ppisp.register_frame(0, 1);
        ppisp.finalize();
        ppisp.set_train_vignetting(false);
        EXPECT_FALSE(ppisp.train_vignetting());

        Tensor rgb = Tensor::full({3, 32, 32}, 0.4f, Device::CUDA);
        Tensor grad_out = Tensor::full({3, 32, 32}, 0.1f, Device::CUDA);
        for (int step = 0; step < 5; ++step) {
            ppisp.zero_grad();
            (void)ppisp.apply(rgb, 1, 0);
            (void)ppisp.backward(rgb, grad_out, 1, 0);
            ppisp.optimizer_step();
            ppisp.scheduler_step();
        }
        cudaDeviceSynchronize();

        const auto vig = ppisp.vignetting_params().cpu();
        for (size_t i = 0; i < vig.numel(); ++i) {
            EXPECT_FLOAT_EQ(vig.ptr<float>()[i], 0.0f) << "vignetting param " << i << " moved despite disabled";
        }
        const auto exp_p = ppisp.exposure_params().cpu();
        EXPECT_GT(std::fabs(exp_p.ptr<float>()[0]), 1e-4f);
    }

    TEST(LidarFlatProfileTest, FastRasterizerValueOnlyGeometryGradProducesZeroOpacityGrad) {
        // Single flat splat facing camera at (0, 0, 2.0) with mid opacity 0.5.
        // With grad_image = 0 and nonzero grad_depth & grad_normal:
        // - value_only_geometry_grad = true MUST leave opacity grad == 0 (fog-safe!) while updating means/rotation.
        // - value_only_geometry_grad = false produces nonzero opacity grad from depth/normal backward.
        auto make_model = []() {
            Tensor means = Tensor::from_vector({0.0f, 0.0f, 2.0f}, {1, 3}, Device::CUDA);
            Tensor sh0 = Tensor::zeros({1, 1, 3}, Device::CUDA);
            Tensor shN = Tensor::zeros({1, 0, 3}, Device::CUDA);
            Tensor scaling = Tensor::from_vector({std::log(0.20f), std::log(0.20f), std::log(0.01f)}, {1, 3}, Device::CUDA);
            Tensor rotation = Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA);
            Tensor opacity = Tensor::from_vector({0.0f}, {1, 1}, Device::CUDA); // sigmoid(0) = 0.5
            return SplatData(0, std::move(means), std::move(sh0), std::move(shN),
                             std::move(scaling), std::move(rotation), std::move(opacity), 1.0f);
        };

        auto run_case = [&](const bool value_only) {
            auto model = make_model();
            AdamConfig adam_cfg{};
            adam_cfg.lr = 1e-2;
            AdamOptimizer opt(model, adam_cfg);
            opt.allocate_gradients();
            opt.zero_grad(1);

            Camera cam = make_pinhole_camera(64, 64, 120.0f, 120.0f, 32.0f, 32.0f);
            Tensor bg = Tensor::zeros({3}, Device::CUDA);
            auto fwd = fast_rasterize_forward(
                cam, model, bg, 0, 0, 0, 0, false, Tensor(),
                /*render_normal=*/true, /*render_depth=*/true, 1.0f, false);
            EXPECT_TRUE(fwd.has_value());

            Tensor grad_img = Tensor::zeros({3, 64, 64}, Device::CUDA);
            Tensor grad_depth = Tensor::full({64, 64}, 1.0f, Device::CUDA);
            Tensor grad_normal = Tensor::zeros({3, 64, 64}, Device::CUDA);
            grad_normal.slice(0, 0, 1).fill_(1.0f); // dL/dn_x = 1 -> torque on rotation

            FastGSFusedExtraGradients extra{};
            extra.value_only_geometry_grad = value_only;
            fast_rasterize_backward(
                fwd->second, grad_img, model, opt,
                Tensor(), Tensor(), DensificationType::None, 1, extra,
                grad_depth, grad_normal, /*defer_optimizer_step=*/true);
            cudaDeviceSynchronize();

            const float g_op = std::fabs(opt.get_grad(ParamType::Opacity).cpu().ptr<float>()[0]);
            const auto g_mean_cpu = opt.get_grad(ParamType::Means).cpu();
            const float g_mean_z = std::fabs(g_mean_cpu.ptr<float>()[2]);
            const auto g_rot_cpu = opt.get_grad(ParamType::Rotation).cpu();
            float g_rot_norm = 0.0f;
            for (int k = 0; k < 4; ++k)
                g_rot_norm += std::fabs(g_rot_cpu.ptr<float>()[k]);
            return std::tuple{g_op, g_mean_z, g_rot_norm};
        };

        const auto [op_vo, mean_z_vo, rot_vo] = run_case(true);
        const auto [op_full, mean_z_full, rot_full] = run_case(false);

        EXPECT_FLOAT_EQ(op_vo, 0.0f);
        EXPECT_GT(mean_z_vo, 1e-4f);
        EXPECT_GT(rot_vo, 1e-4f);
        EXPECT_GT(op_full, 1e-4f);
        EXPECT_GT(mean_z_full, 1e-4f);
        EXPECT_GT(rot_full, 1e-4f);
    }

    TEST(LidarFlatProfileTest, ParametersAliasesValidationAndRoundtrip) {
        EXPECT_EQ(param::canonical_training_profile_name("lidar"), "lidar");
        EXPECT_EQ(param::canonical_training_profile_name("tersus"), "lidar");
        EXPECT_EQ(param::canonical_training_profile_name("lidar-flat"), "lidar");
        EXPECT_EQ(param::canonical_training_profile_name("sfm"), "sfm");
        EXPECT_EQ(param::canonical_training_profile_name("default"), "sfm");
        EXPECT_EQ(param::canonical_training_profile_name("standard"), "sfm");
        EXPECT_FALSE(param::is_valid_training_profile_name("unknown_profile"));

        const auto base_defaults = param::OptimizationParameters::mrnf_defaults();
        const auto lidar = param::OptimizationParameters::lidar_defaults();
        EXPECT_EQ(lidar.training_profile, "lidar");
        EXPECT_FALSE(lidar.gut);
        EXPECT_FALSE(lidar.undistort);
        EXPECT_TRUE(lidar.flat_init);
        EXPECT_GT(lidar.max_flatness_ratio, 0.0f);
        EXPECT_LT(lidar.max_flatness_ratio, 1.0f);
        EXPECT_FLOAT_EQ(lidar.max_elongation_ratio, 5.0f);
        EXPECT_FLOAT_EQ(base_defaults.max_elongation_ratio, 25.0f);
        EXPECT_FLOAT_EQ(lidar.means_noise_weight, 6.0f);
        EXPECT_FLOAT_EQ(lidar.means_lr, base_defaults.means_lr);
        EXPECT_FLOAT_EQ(lidar.rotation_lr, base_defaults.rotation_lr);
        EXPECT_FLOAT_EQ(lidar.scale_reg, base_defaults.scale_reg);
        EXPECT_FLOAT_EQ(lidar.opacity_decay, base_defaults.opacity_decay);
        EXPECT_FLOAT_EQ(lidar.scale_decay, base_defaults.scale_decay);
        EXPECT_EQ(lidar.sh_degree, 3);
        EXPECT_EQ(lidar.sh_degree_interval, 1u);
        EXPECT_FLOAT_EQ(lidar.sh_rest_reg, 0.375f);
        EXPECT_FLOAT_EQ(lidar.vis_opacity_entropy_reg, 0.95f);
        EXPECT_FLOAT_EQ(lidar.depth_coherence_reg, 0.06f);
        EXPECT_FLOAT_EQ(lidar.grow_fraction, -1.0f);
        EXPECT_FLOAT_EQ(lidar.thin_structure_weight, base_defaults.thin_structure_weight);
        EXPECT_TRUE(lidar.use_lidar_priors);
        EXPECT_TRUE(lidar.lidar_solid_field);
        EXPECT_FLOAT_EQ(lidar.lidar_solid_opacity, 0.35f);
        EXPECT_TRUE(lidar.use_depth_loss);
        EXPECT_EQ(lidar.depth_loss_mode, "metric");
        EXPECT_TRUE(lidar.use_normal_loss);
        EXPECT_FLOAT_EQ(lidar.normal_end_fraction, 0.45f);
        EXPECT_EQ(lidar.bg_mode, param::BackgroundMode::Skysphere);
        EXPECT_FLOAT_EQ(lidar.sky_nullspace_reg, 0.03f);
        EXPECT_TRUE(lidar.validate().empty()) << lidar.validate();

        const auto json = lidar.to_json();
        EXPECT_EQ(json.at("depth_loss_mode"), "ssi-depth");
        EXPECT_EQ(json.at("depth_loss_mode_v2"), "metric");
        EXPECT_EQ(json.at("lidar_solid_field"), true);
        EXPECT_NEAR(json.at("lidar_solid_opacity").get<float>(), 0.35f, 1e-6f);
        const auto restored = param::OptimizationParameters::from_json(json);
        EXPECT_EQ(restored.training_profile, "lidar");
        EXPECT_EQ(restored.flat_init, lidar.flat_init);
        EXPECT_FLOAT_EQ(restored.flat_init_ratio, lidar.flat_init_ratio);
        EXPECT_FLOAT_EQ(restored.max_flatness_ratio, lidar.max_flatness_ratio);
        EXPECT_FLOAT_EQ(restored.max_elongation_ratio, 5.0f);
        EXPECT_FLOAT_EQ(restored.means_noise_weight, 6.0f);
        EXPECT_FLOAT_EQ(restored.means_lr, lidar.means_lr);
        EXPECT_EQ(restored.use_lidar_priors, lidar.use_lidar_priors);
        EXPECT_TRUE(restored.lidar_solid_field);
        EXPECT_FLOAT_EQ(restored.lidar_solid_opacity, 0.35f);
        EXPECT_FLOAT_EQ(restored.thin_structure_weight, base_defaults.thin_structure_weight);
        EXPECT_EQ(restored.depth_loss_mode, "metric");
        EXPECT_EQ(restored.bg_mode, param::BackgroundMode::Skysphere);
        EXPECT_FLOAT_EQ(restored.sky_nullspace_reg, 0.03f);

        // If an older build resaves depth_loss_mode as "ssi" while retaining stale depth_loss_mode_v2,
        // from_json must honor "ssi" instead of overriding it back to "metric".
        auto resaved = json;
        resaved["depth_loss_mode"] = "ssi";
        const auto resaved_restored = param::OptimizationParameters::from_json(resaved);
        EXPECT_EQ(resaved_restored.depth_loss_mode, "ssi");

        // Switching back to sfm/default restores defaults cleanly.
        auto toggled = lidar;
        toggled.apply_training_profile("default");
        EXPECT_EQ(toggled.training_profile, "sfm");
        EXPECT_EQ(toggled.undistort, base_defaults.undistort);
        EXPECT_FALSE(toggled.flat_init);
        EXPECT_FALSE(toggled.use_lidar_priors);
        EXPECT_EQ(toggled.bg_mode, base_defaults.bg_mode);
        EXPECT_FLOAT_EQ(toggled.sky_nullspace_reg, base_defaults.sky_nullspace_reg);
        EXPECT_FLOAT_EQ(toggled.max_flatness_ratio, 0.0f);
        EXPECT_FLOAT_EQ(toggled.max_elongation_ratio, base_defaults.max_elongation_ratio);
        EXPECT_FLOAT_EQ(toggled.means_noise_weight, base_defaults.means_noise_weight);
        EXPECT_FLOAT_EQ(toggled.means_lr, base_defaults.means_lr);
        EXPECT_FLOAT_EQ(toggled.rotation_lr, base_defaults.rotation_lr);
        EXPECT_EQ(toggled.sh_degree, base_defaults.sh_degree);
        EXPECT_EQ(toggled.sh_degree_interval, base_defaults.sh_degree_interval);
        EXPECT_FLOAT_EQ(toggled.sh_rest_reg, base_defaults.sh_rest_reg);
        EXPECT_FLOAT_EQ(toggled.vis_opacity_entropy_reg, base_defaults.vis_opacity_entropy_reg);
        EXPECT_FLOAT_EQ(toggled.depth_coherence_reg, base_defaults.depth_coherence_reg);
        EXPECT_FLOAT_EQ(toggled.grow_fraction, base_defaults.grow_fraction);
        EXPECT_FLOAT_EQ(toggled.thin_structure_weight, base_defaults.thin_structure_weight);
        EXPECT_FALSE(toggled.lidar_solid_field);
        EXPECT_FLOAT_EQ(toggled.lidar_solid_opacity, 0.0f);

        // Invalid edge values fail validation.
        auto bad = lidar;
        bad.flat_init_ratio = 0.0f;
        EXPECT_FALSE(bad.validate().empty());
        bad = lidar;
        bad.max_flatness_ratio = 1.0f;
        EXPECT_FALSE(bad.validate().empty());
        bad = lidar;
        bad.training_profile = "bogus";
        EXPECT_FALSE(bad.validate().empty());

        // LiDAR profile must produce valid settings for EVERY strategy (MRNF, MCMC, IGS+).
        for (const std::string_view strat : {param::kStrategyMRNF, param::kStrategyMCMC, param::kStrategyIGSPlus}) {
            const auto strat_lidar = param::OptimizationParameters::lidar_defaults(strat);
            EXPECT_TRUE(strat_lidar.validate().empty()) << strat << ": " << strat_lidar.validate();
            EXPECT_EQ(strat_lidar.training_profile, "lidar");
            if (strat != param::kStrategyMRNF) {
                EXPECT_GE(strat_lidar.grow_fraction, 0.0f) << strat;
            }
            auto reverted = strat_lidar;
            reverted.apply_training_profile("sfm");
            EXPECT_TRUE(reverted.validate().empty()) << strat << " sfm: " << reverted.validate();
            EXPECT_EQ(reverted.training_profile, "sfm");
        }

        // Disabled lidar_solid_field / lidar_solid_opacity under LiDAR profile must survive JSON round-trip.
        auto disabled_solid = lidar;
        disabled_solid.lidar_solid_field = false;
        disabled_solid.lidar_solid_opacity = 0.0f;
        const auto disabled_restored = param::OptimizationParameters::from_json(disabled_solid.to_json());
        EXPECT_EQ(disabled_restored.training_profile, "lidar");
        EXPECT_FALSE(disabled_restored.lidar_solid_field);
        EXPECT_FLOAT_EQ(disabled_restored.lidar_solid_opacity, 0.0f);

        // Explicit training overrides with training_profile="lidar" apply full profile while preserving
        // explicit per-field overrides (e.g. --resume ckpt --profile lidar --iterations 12345).
        param::TrainingParameters resume_target;
        resume_target.optimization = param::OptimizationParameters::mrnf_defaults();
        param::ExplicitTrainingOverrides resume_ov;
        resume_ov.optimization_json = R"({"training_profile":"lidar","iterations":12345,"lidar_solid_field":false})";
        param::apply_explicit_training_overrides(resume_target, resume_ov);
        EXPECT_EQ(resume_target.optimization.training_profile, "lidar");
        EXPECT_TRUE(resume_target.optimization.use_lidar_priors);
        EXPECT_TRUE(resume_target.optimization.flat_init);
        EXPECT_EQ(resume_target.optimization.iterations, 12345u);
        EXPECT_FALSE(resume_target.optimization.lidar_solid_field);

        // Switching profile while steps_scaler != 1.0 preserves scaled sh_degree_interval / start_refine.
        auto scaled_opt = param::OptimizationParameters::mcmc_defaults();
        scaled_opt.steps_scaler = 2.0f;
        scaled_opt.apply_training_profile("lidar");
        EXPECT_EQ(scaled_opt.sh_degree_interval, 2000u);
        scaled_opt.apply_training_profile("sfm");
        EXPECT_EQ(scaled_opt.start_refine, param::OptimizationParameters::mcmc_defaults().start_refine * 2u);
        EXPECT_EQ(scaled_opt.sh_degree_interval, param::OptimizationParameters::mcmc_defaults().sh_degree_interval * 2u);
    }

    TEST(LidarFlatProfileTest, MrnfOpaquePreservingDecayProtectsSolidAndDecaysFloaters) {
        const auto logit = [](float p) { return std::log(p / (1.0f - p)); };
        const auto sigmoid = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
        // Row 0: solid opaque surfel (0.96), Row 1: translucent floater (0.20), Row 2: frozen translucent (0.20)
        const std::vector<float> init_logits = {logit(0.96f), logit(0.20f), logit(0.20f)};
        Tensor raw_op = Tensor::from_vector(init_logits, {3, 1}, Device::CUDA);
        Tensor log_s = Tensor::zeros({3, 3}, Device::CUDA);
        Tensor frozen = Tensor::from_vector(std::vector<bool>{false, false, true}, {3}, Device::CUDA);

        mrnf_strategy::launch_mrnf_decay(
            raw_op.ptr<float>(), log_s.ptr<float>(),
            frozen.ptr<bool>(), 3,
            /*opacity_decay=*/0.05f, /*scale_decay=*/0.0f, /*train_t=*/0.0f,
            3, nullptr, nullptr, nullptr, /*opaque_preserving=*/true);
        cudaDeviceSynchronize();

        const auto op_cpu = raw_op.cpu();
        const float op0 = sigmoid(op_cpu.ptr<float>()[0]);
        const float op1 = sigmoid(op_cpu.ptr<float>()[1]);
        const float op2 = sigmoid(op_cpu.ptr<float>()[2]);
        // Solid 0.96 loses only 0.05 * 0.04^2 = 0.00008.
        EXPECT_NEAR(op0, 0.96f - 0.05f * 0.04f * 0.04f, 1e-4f);
        // Translucent 0.20 loses 0.05 * 0.80^2 = 0.032 -> 0.168.
        EXPECT_NEAR(op1, 0.20f - 0.05f * 0.80f * 0.80f, 1e-4f);
        // Frozen stays exact.
        EXPECT_NEAR(op2, 0.20f, 1e-6f);
    }

    TEST(LidarFlatProfileTest, PpispSparseFrameAdamConvergesAcrossThousandFrames) {
        // Simulate 1,000 registered frames over 5,000 steps where frame 0 is drawn 5 times
        // (every 1,000 steps starting at step 500, matching a large capture with 1,000 photos)
        // with a +1.5 EV target offset, while frames 1..999 receive zero gradient.
        auto run = [](const bool sparse, const double exp_scale, const double final_factor) {
            PPISP::Config cfg{};
            cfg.lr = 2e-3;
            cfg.warmup_steps = 100;
            cfg.final_lr_factor = final_factor;
            cfg.train_crf = false;
            cfg.exposure_mean = 0.0f;
            cfg.color_mean = 0.0f;
            cfg.sparse_frame_adam = sparse;
            cfg.exposure_lr_scale = exp_scale;
            PPISP ppisp(5000, cfg);
            for (int f = 0; f < 1000; ++f) {
                ppisp.register_frame(f, 1);
            }
            ppisp.finalize();
            ppisp.set_train_vignetting(false);

            Tensor raw = Tensor::full({3, 16, 16}, 0.2f, Device::CUDA);
            Tensor target = Tensor::full({3, 16, 16}, 0.2f * std::exp2(1.5f), Device::CUDA);
            for (int step = 0; step < 5000; ++step) {
                ppisp.zero_grad();
                if (step >= 500 && (step - 500) % 1000 == 0) {
                    Tensor pred = ppisp.apply(raw, 1, 0);
                    Tensor grad = (pred - target) * (2.0f / static_cast<float>(pred.numel()));
                    (void)ppisp.backward(raw, grad, 1, 0);
                }
                ppisp.optimizer_step();
                ppisp.scheduler_step();
            }
            cudaDeviceSynchronize();
            const auto exp_cpu = ppisp.exposure_params().cpu();
            const float e0 = exp_cpu.ptr<float>()[0];
            float max_other = 0.0f;
            for (int f = 1; f < 1000; ++f) {
                max_other = std::max(max_other, std::fabs(exp_cpu.ptr<float>()[f]));
            }
            return std::pair{e0, max_other};
        };

        const auto [dense_e0, dense_other] = run(false, 1.0, 0.01);
        const auto [sparse_e0, sparse_other] = run(true, 40.0, 0.10);

        // Analytical 5-draw sparse-Adam sum for lr=2e-3*40=0.08 with 100-step warmup and 0.10 final_lr_factor:
        double expected_sparse = 0.0;
        const double gamma = std::pow(0.10, 1.0 / 4900.0);
        for (int step = 500; step < 5000; step += 1000) {
            expected_sparse += 2e-3 * 40.0 * std::pow(gamma, static_cast<double>(step - 100));
        }

        EXPECT_LT(dense_e0, 0.06f);
        EXPECT_NEAR(sparse_e0, static_cast<float>(expected_sparse), 0.01f);
        EXPECT_GT(sparse_e0, dense_e0 * 3.0f);
        EXPECT_FLOAT_EQ(sparse_other, 0.0f);
    }

    TEST(LidarFlatProfileTest, PpispWarmStartExposureHandlesFloatAndUint8AndRespectsMasks) {
        PPISP::Config cfg{};
        cfg.train_crf = false;
        cfg.exposure_mean = 0.0f;
        cfg.color_mean = 0.0f;
        PPISP ppisp(100, cfg);
        ppisp.register_frame(10, 1);
        ppisp.register_frame(20, 1);
        ppisp.register_frame(30, 1);
        ppisp.finalize();

        // Pre-seed frame 30 (like EXIF) so warm-start MUST leave it untouched.
        ppisp.seed_exposure({{30, 2.0f}, {20, 0.0f}});
        const float pre_seeded_30 = ppisp.exposure_params().cpu().ptr<float>()[2];

        // Frame 10: Float32 GT is 2^(+1.5) brighter than raw on valid opaque half,
        // while the other half is masked out with wild values (0.99).
        constexpr int H = 32, W = 32, N = H * W;
        std::vector<float> raw_h(3 * N, 0.20f);
        std::vector<float> gt_f32_h(3 * N, 0.20f * std::exp2(1.5f));
        std::vector<uint8_t> mask_h(N, 255);
        for (int p = 0; p < N / 2; ++p) {
            mask_h[p] = 0;
            gt_f32_h[p] = 0.01f;
            gt_f32_h[N + p] = 0.01f;
            gt_f32_h[2 * N + p] = 0.01f;
        }
        Tensor raw = Tensor::from_vector(raw_h, {3, H, W}, Device::CUDA);
        Tensor gt_f32 = Tensor::from_vector(gt_f32_h, {3, H, W}, Device::CUDA);
        Tensor alpha = Tensor::full({1, H, W}, 0.99f, Device::CUDA);
        Tensor mask = make_u8_cuda_tensor(mask_h, {H, W});

        ppisp.warm_start_exposure_from_render(10, raw, gt_f32, alpha, mask, {}, false, {}, /*damping=*/0.80f);
        // Second call with different GT MUST be a no-op because warm_started[frame] is now 1.
        Tensor gt_different = Tensor::full({3, H, W}, 0.08f, Device::CUDA);
        ppisp.warm_start_exposure_from_render(10, raw, gt_different, alpha, mask, {}, false, {}, /*damping=*/0.80f);

        // Frame 30: already EXIF-seeded, warm-start must be a no-op.
        ppisp.warm_start_exposure_from_render(30, raw, gt_f32, alpha, mask, {}, false, {}, /*damping=*/0.80f);

        // Frame 20: test UInt8 GT path on a fresh unseeded instance.
        PPISP ppisp_u8(100, cfg);
        ppisp_u8.register_frame(20, 1);
        ppisp_u8.finalize();
        const uint8_t dark_val = static_cast<uint8_t>(std::lround(0.20f * std::exp2(-1.0f) * 255.0f));
        std::vector<uint8_t> gt_u8_h(3 * N, dark_val);
        Tensor gt_u8 = make_u8_cuda_tensor(gt_u8_h, {3, H, W});
        ppisp_u8.warm_start_exposure_from_render(20, raw, gt_u8, alpha, {}, {}, false, {}, /*damping=*/0.80f);
        cudaDeviceSynchronize();

        const auto exp10 = ppisp.exposure_params().cpu();
        EXPECT_NEAR(exp10.ptr<float>()[0], 0.80f * 1.5f, 0.02f);
        EXPECT_NEAR(exp10.ptr<float>()[2], pre_seeded_30, 1e-6f);

        const auto exp20 = ppisp_u8.exposure_params().cpu();
        EXPECT_NEAR(exp20.ptr<float>()[0], 0.80f * (-1.0f), 0.05f);
    }

    // Fails if the warm-start ignores the seal gate (frame 10 reads the ungated mean of frame 11), ignores the
    // full-image tile offsets (the sealed band shifts by three columns and two rows), drops sealed pixels the render
    // already saturates (column 0 stops pulling the estimate up), or the u8 launcher drops the gate (frame 12).
    TEST(LidarFlatProfileTest, PpispWarmStartExposureSkipsSealedTranslucentPixels) {
        PPISP::Config cfg{};
        cfg.train_crf = false;
        cfg.exposure_mean = 0.0f;
        cfg.color_mean = 0.0f;
        PPISP ppisp(100, cfg);
        ppisp.register_frame(10, 1);
        ppisp.register_frame(11, 1);
        ppisp.register_frame(12, 1);
        ppisp.finalize();

        constexpr int H = 32, W = 32, N = H * W;
        constexpr int kFullWidth = W + 5, kFullHeight = H + 4, kTileX = 3, kTileY = 2;
        constexpr float kRaw = 0.20f;
        const float bright = kRaw * std::exp2(1.5f);
        const float dark = kRaw * std::exp2(-1.0f);
        const auto bright_u8 = static_cast<uint8_t>(std::lround(bright * 255.0f));
        const auto dark_u8 = static_cast<uint8_t>(std::lround(dark * 255.0f));
        std::vector<float> raw_h(3 * N, kRaw);
        std::vector<float> gt_h(3 * N);
        std::vector<uint8_t> gt_u8_h(3 * N);
        std::vector<float> alpha_h(N, 0.90f);
        std::vector<uint8_t> seal_h(kFullWidth * kFullHeight, 0);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int p = y * W + x;
                const bool sealed = x < W / 2;
                seal_h[(y + kTileY) * kFullWidth + x + kTileX] = sealed ? 1 : 0;
                if (x == 0)
                    alpha_h[p] = 1.0f;
                for (int c = 0; c < 3; ++c) {
                    gt_h[c * N + p] = sealed ? bright : dark;
                    gt_u8_h[c * N + p] = sealed ? bright_u8 : dark_u8;
                }
            }
        }
        Tensor raw = Tensor::from_vector(raw_h, {3, H, W}, Device::CUDA);
        Tensor gt = Tensor::from_vector(gt_h, {3, H, W}, Device::CUDA);
        Tensor gt_u8 = make_u8_cuda_tensor(gt_u8_h, {3, H, W});
        Tensor alpha = Tensor::from_vector(alpha_h, {1, H, W}, Device::CUDA);
        Tensor seal = make_u8_cuda_tensor(seal_h, {kFullHeight, kFullWidth});
        const kernels::AppearanceGradientGate gate{.seal = seal.ptr<uint8_t>(),
                                                   .alpha = alpha.ptr<float>(),
                                                   .full_width = kFullWidth,
                                                   .full_height = kFullHeight,
                                                   .tile_x_offset = kTileX,
                                                   .tile_y_offset = kTileY};

        ppisp.warm_start_exposure_from_render(10, raw, gt, alpha, {}, {}, false, gate);
        ppisp.warm_start_exposure_from_render(11, raw, gt, alpha, {}, {}, false);
        ppisp.warm_start_exposure_from_render(12, raw, gt_u8, alpha, {}, {}, false, gate);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto damped_mean_ev = [&](const float sealed_gt, const float unsealed_gt, const int sealed_count) {
            constexpr int unsealed_count = N / 2;
            const double sum = sealed_count * std::log2(sealed_gt / kRaw) + unsealed_count * std::log2(unsealed_gt / kRaw);
            return static_cast<float>(0.80 * sum / (sealed_count + unsealed_count));
        };
        const auto exposure = ppisp.exposure_params().cpu();
        EXPECT_NEAR(exposure.ptr<float>()[0], damped_mean_ev(bright, dark, H), 0.01f);
        EXPECT_NEAR(exposure.ptr<float>()[1], damped_mean_ev(bright, dark, N / 2), 0.01f);
        EXPECT_NEAR(exposure.ptr<float>()[2], damped_mean_ev(bright_u8 / 255.0f, dark_u8 / 255.0f, H), 0.01f);

        const kernels::AppearanceGradientGate vertical_oob_gate{
            .seal = seal.ptr<uint8_t>(),
            .alpha = alpha.ptr<float>(),
            .full_width = kFullWidth,
            .full_height = kFullHeight,
            .tile_x_offset = kTileX,
            .tile_y_offset = kFullHeight - H + 1};
        EXPECT_THROW(ppisp.warm_start_exposure_from_render(10, raw, gt, alpha, {}, {}, false, vertical_oob_gate),
                     std::runtime_error);
        EXPECT_THROW(ppisp.warm_start_exposure_from_render(12, raw, gt_u8, alpha, {}, {}, false, vertical_oob_gate),
                     std::runtime_error);
    }

    TEST(LidarFlatProfileTest, CensoredClippingWeightAndHingeProtectSaturatedColorsAndShadows) {
        // 4 pixels in a 1x4 image:
        // p0: crushed black (2, 3, 2)        -> weight 0, soft shadow hinge active (+0.12*grad when y_hat > gt_c)
        // p1: blown white   (254, 253, 255)  -> weight 0 (stops decoupled raw D-SSIM white fog),
        //                                       soft highlight hinge active (-0.15*grad when y_hat < gt_c)
        // p2: mid-tone gray (128, 128, 128)  -> weight 1, zero hinge grad
        // p3: saturated red (255, 0, 0)      -> weight 1, zero hinge grad (MUST NOT corrupt saturated colors!)
        constexpr int H = 1, W = 4, N = H * W;
        const std::vector<uint8_t> gt_u8_h = {
            2, 254, 128, 255,
            3, 253, 128, 0,
            2, 255, 128, 0};
        std::vector<float> gt_f32_h(3 * N);
        for (size_t i = 0; i < gt_u8_h.size(); ++i)
            gt_f32_h[i] = static_cast<float>(gt_u8_h[i]) / 255.0f;

        // Corrected predictions:
        // p0 = (0.30, 0.005, 0.03): R (0.30 > 2/255) & B (0.03 > 2/255) get +shadow hinge grad;
        //                           G (0.005 <= 3/255) remains free (grad == 0).
        // p1 = (0.50, 0.999, 0.50): R & B (< gt_c) get -highlight hinge grad; G (>= 253/255) gets 0.
        // p2 = (0.50, 0.50, 0.50): unclipped (grad == 0)
        // p3 = (0.90, 0.10, 0.10): saturated red, unclipped (grad == 0)
        const std::vector<float> corr_h = {
            0.30f, 0.50f, 0.50f, 0.90f,
            0.005f, 0.999f, 0.50f, 0.10f,
            0.03f, 0.50f, 0.50f, 0.10f};

        Tensor corr = Tensor::from_vector(corr_h, {3, H, W}, Device::CUDA);
        Tensor gt_u8 = make_u8_cuda_tensor(gt_u8_h, {3, H, W});
        Tensor gt_f32 = Tensor::from_vector(gt_f32_h, {3, H, W}, Device::CUDA);

        auto verify_target = [&](const Tensor& gt) {
            losses::MaskPreprocessWorkspace ws;
            Tensor w = losses::apply_censored_clipping_weight(ws, {}, gt);
            Tensor grad = Tensor::zeros({3, H, W}, Device::CUDA);
            Tensor loss = losses::add_censored_clipping_hinge(ws, corr, gt, {}, grad, /*weight=*/0.6f);
            cudaDeviceSynchronize();

            const auto w_cpu = w.cpu();
            const float* wp = w_cpu.ptr<float>();
            EXPECT_FLOAT_EQ(wp[0], 0.0f);
            EXPECT_FLOAT_EQ(wp[1], 0.0f);
            EXPECT_FLOAT_EQ(wp[2], 1.0f);
            EXPECT_FLOAT_EQ(wp[3], 1.0f);

            const auto g_cpu = grad.cpu();
            const float* gp = g_cpu.ptr<float>();
            const float expected_shadow_step = (0.6f * 0.12f) / static_cast<float>(3 * N);
            const float expected_hi_step = (0.6f * 0.15f) / static_cast<float>(3 * N);
            // p0: per-channel soft shadow hinge at gt_c
            EXPECT_NEAR(gp[0 * N + 0], +expected_shadow_step, 1e-6f);
            EXPECT_FLOAT_EQ(gp[1 * N + 0], 0.0f);
            EXPECT_NEAR(gp[2 * N + 0], +expected_shadow_step, 1e-6f);
            // p1: per-channel soft highlight hinge at gt_c (G already >= gt_c -> 0)
            EXPECT_NEAR(gp[0 * N + 1], -expected_hi_step, 1e-6f);
            EXPECT_FLOAT_EQ(gp[1 * N + 1], 0.0f);
            EXPECT_NEAR(gp[2 * N + 1], -expected_hi_step, 1e-6f);
            // p2 & p3: zero hinge grad
            for (int c = 0; c < 3; ++c) {
                EXPECT_FLOAT_EQ(gp[c * N + 2], 0.0f);
                EXPECT_FLOAT_EQ(gp[c * N + 3], 0.0f);
            }
            EXPECT_GT(loss.cpu().ptr<float>()[0], 0.0f);
        };

        verify_target(gt_f32);
        verify_target(gt_u8);
    }

    TEST(LidarFlatProfileTest, SurfelModeSplitPreservesOpacityAndMiddleAxis) {
        const auto logit = [](float p) { return std::log(p / (1.0f - p)); };
        const auto sigmoid = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
        const float high_logit = logit(0.95f);
        const float mid_logit = logit(0.75f);
        const float faint_logit = logit(1e-4f);

        // Three flat surfels:
        // row 0: op=0.95 -> child capped at 0.96 (center composite ~0.924, healthy sigmoid gradient)
        // row 1: op=0.75 -> exact center composite conservation: 1 - (1 - g * o_child)^2 == 0.75
        // row 2: op=1e-4 -> numerically stable at low logit (no float32 cancellation)
        Tensor pos = Tensor::from_vector({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f}, {3, 3}, Device::CUDA);
        Tensor rot = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f},
            {3, 4}, Device::CUDA);
        Tensor log_s = Tensor::from_vector(
            {std::log(0.20f), std::log(0.10f), std::log(0.004f),
             std::log(0.20f), std::log(0.10f), std::log(0.004f),
             std::log(0.20f), std::log(0.10f), std::log(0.004f)},
            {3, 3}, Device::CUDA);
        Tensor sh0 = Tensor::full({3, 3}, 0.5f, Device::CUDA);
        Tensor op = Tensor::from_vector({high_logit, mid_logit, faint_logit}, {3, 1}, Device::CUDA);

        Tensor pos2 = Tensor::empty({3, 3}, Device::CUDA);
        Tensor rot2 = Tensor::empty({3, 4}, Device::CUDA);
        Tensor log_s2 = Tensor::empty({3, 3}, Device::CUDA);
        Tensor sh0_2 = Tensor::empty({3, 3}, Device::CUDA);
        Tensor op2 = Tensor::empty({3, 1}, Device::CUDA);
        Tensor idx = Tensor::from_vector(std::vector<int>{0, 1, 2}, {3}, Device::CUDA).to(DataType::Int64);

        kernels::launch_long_axis_split_gaussians_inplace(
            pos.ptr<float>(), rot.ptr<float>(), log_s.ptr<float>(), sh0.ptr<float>(), nullptr, op.ptr<float>(),
            pos2.ptr<float>(), rot2.ptr<float>(), log_s2.ptr<float>(), sh0_2.ptr<float>(), nullptr, op2.ptr<float>(),
            idx.ptr<int64_t>(), /*num_split=*/3, /*shN_dim=*/0, nullptr, /*conserve_axis_scale=*/0.7f,
            /*preserve_opacity=*/true);
        cudaDeviceSynchronize();

        const auto p1 = pos.cpu();
        const auto p2 = pos2.cpu();
        const auto s1 = log_s.cpu();
        const auto s2 = log_s2.cpu();
        const auto o1 = op.cpu();
        const auto o2 = op2.cpu();

        constexpr float kCenterG = 0.75483960f;
        // Row 0: capped cleanly at 0.85 (composite center alpha = 0.8712, 3.3x healthier sigmoid gradient)
        const float o0_child = sigmoid(o1.ptr<float>()[0]);
        EXPECT_NEAR(o0_child, kernels::SURFEL_SPLIT_MAX_OPACITY, 1e-4f);
        EXPECT_NEAR(sigmoid(o2.ptr<float>()[0]), kernels::SURFEL_SPLIT_MAX_OPACITY, 1e-4f);
        const float comp0 = 1.0f - (1.0f - kCenterG * o0_child) * (1.0f - kCenterG * o0_child);
        EXPECT_NEAR(comp0, 0.8712f, 2e-3f);

        // Row 1: exact center opacity conservation for 0.75
        const float o1_child = sigmoid(o1.ptr<float>()[1]);
        EXPECT_NEAR(o1.ptr<float>()[1], o2.ptr<float>()[1], 1e-6f);
        const float comp1 = 1.0f - (1.0f - kCenterG * o1_child) * (1.0f - kCenterG * o1_child);
        EXPECT_NEAR(comp1, 0.75f, 1e-4f);

        // Row 2: faint opacity stays finite and matches exact conservation (no underflow)
        const float o2_child = sigmoid(o1.ptr<float>()[2]);
        EXPECT_TRUE(std::isfinite(o1.ptr<float>()[2]));
        const float comp2 = 1.0f - (1.0f - kCenterG * o2_child) * (1.0f - kCenterG * o2_child);
        EXPECT_NEAR(comp2, 1e-4f, 1e-5f);

        // Scales: longest * 0.60, middle * 0.85, thin normal axis UNCHANGED; pair area == 1.02x parent!
        const float l1 = std::exp(s1.ptr<float>()[0]);
        const float m1 = std::exp(s1.ptr<float>()[1]);
        const float n1 = std::exp(s1.ptr<float>()[2]);
        EXPECT_NEAR(l1, 0.20f * kernels::SURFEL_SPLIT_LONG_SCALE, 1e-5f);
        EXPECT_NEAR(m1, 0.10f * kernels::SURFEL_SPLIT_MID_SCALE, 1e-5f);
        EXPECT_NEAR(n1, 0.004f, 1e-6f);
        EXPECT_NEAR(std::exp(s2.ptr<float>()[0]), 0.20f * kernels::SURFEL_SPLIT_LONG_SCALE, 1e-5f);
        EXPECT_NEAR(std::exp(s2.ptr<float>()[1]), 0.10f * kernels::SURFEL_SPLIT_MID_SCALE, 1e-5f);
        EXPECT_NEAR(std::exp(s2.ptr<float>()[2]), 0.004f, 1e-6f);
        EXPECT_NEAR((2.0f * l1 * m1) / (0.20f * 0.10f), 1.02f, 1e-4f);

        // Centers shifted +/- 0.45 * s_long along X (longest axis)
        EXPECT_NEAR(p1.ptr<float>()[0], 1.0f + 0.20f * kernels::SURFEL_SPLIT_OFFSET_SCALE, 1e-5f);
        EXPECT_NEAR(p2.ptr<float>()[0], 1.0f - 0.20f * kernels::SURFEL_SPLIT_OFFSET_SCALE, 1e-5f);
        EXPECT_NEAR(p1.ptr<float>()[1], 2.0f, 1e-5f);
        EXPECT_NEAR(p2.ptr<float>()[2], 3.0f, 1e-5f);
    }

    TEST(LidarFlatProfileTest, LidarSurfelFieldProjectsPlanarOffsetAndClampsNormalCone) {
        // Dense planar LiDAR wall at z = 2.0m (spacing 0.03m, planarity ~ 1.0, normal +/-Z).
        std::vector<float> pts;
        for (int iy = -15; iy <= 15; ++iy) {
            for (int ix = -15; ix <= 15; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.03f);
                pts.push_back(static_cast<float>(iy) * 0.03f);
                pts.push_back(2.0f);
            }
        }
        const size_t n_pts = pts.size() / 3;
        LidarPriorProjector projector;
        ASSERT_TRUE(projector.initialize(Tensor::from_vector(pts, {n_pts, 3}, Device::CUDA), Tensor()));
        ASSERT_GT(projector.fine_surfel_count(), 50u);

        // Gaussian displaced +0.045m off the wall (inside 3x3x3 fine shell) with normal tilted 45 deg around X.
        const float half45 = 0.5f * (45.0f * 3.14159265f / 180.0f);
        Tensor means = Tensor::from_vector({0.07f, -0.05f, 2.045f}, {1, 3}, Device::CUDA);
        Tensor raw_op = Tensor::from_vector({2.0f}, {1, 1}, Device::CUDA);
        Tensor scales = Tensor::from_vector(
            {std::log(0.02f), std::log(0.02f), std::log(0.001f)}, {1, 3}, Device::CUDA);
        Tensor rots = Tensor::from_vector(
            {std::cos(half45), std::sin(half45), 0.0f, 0.0f}, {1, 4}, Device::CUDA);
        Tensor frozen = Tensor::zeros_bool({1}, Device::CUDA);
        Tensor deleted = Tensor::zeros_bool({1}, Device::CUDA);

        const size_t killed = projector.enforce_support_shell(
            means, raw_op, scales, rots, frozen, deleted, /*allow_distant_sky=*/false, nullptr,
            /*project_surface=*/true, /*readback_count=*/true);
        cudaDeviceSynchronize();
        EXPECT_EQ(killed, 0u);

        const auto m_cpu = means.cpu();
        // Tangential (x, y) MUST be preserved exact; Z MUST be clamped within tau (~0.015-0.025m) of 2.0m.
        EXPECT_NEAR(m_cpu.ptr<float>()[0], 0.07f, 1e-5f);
        EXPECT_NEAR(m_cpu.ptr<float>()[1], -0.05f, 1e-5f);
        EXPECT_LE(std::fabs(m_cpu.ptr<float>()[2] - 2.0f), 0.025f);

        // Normal (local Z axis) MUST have rotated from 45 deg cleanly into the <= 12 deg planar cone!
        const auto r_cpu = rots.cpu();
        float zx = 0.0f, zy = 0.0f, zz = 0.0f;
        quat_wxyz_z_axis(r_cpu.ptr<float>()[0], r_cpu.ptr<float>()[1], r_cpu.ptr<float>()[2], r_cpu.ptr<float>()[3],
                         zx, zy, zz);
        const float ang_deg = std::acos(std::clamp(std::fabs(zz), 0.0f, 1.0f)) * (180.0f / 3.14159265f);
        EXPECT_LE(ang_deg, 12.5f);
        EXPECT_GT(ang_deg, 11.0f); // Clamped right onto cone boundary, not over-rotated past 0!
    }

    TEST(LidarFlatProfileTest, LidarPriorProjectorErodesDepthDiscontinuitySilhouette) {
        // Foreground wall on left half (x <= 0, z = 2.0m) overlapping background wall (z = 6.0m).
        std::vector<float> pts;
        for (int iy = -20; iy <= 20; ++iy) {
            for (int ix = -25; ix <= 0; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.04f);
                pts.push_back(static_cast<float>(iy) * 0.04f);
                pts.push_back(2.0f);
            }
            for (int ix = -20; ix <= 40; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.08f);
                pts.push_back(static_cast<float>(iy) * 0.08f);
                pts.push_back(6.0f);
            }
        }
        const size_t n_pts = pts.size() / 3;
        LidarPriorProjector projector;
        LidarPriorProjector::Config cfg{};
        cfg.radius_scale = 1.6f;
        cfg.min_radius = 0.04f;
        ASSERT_TRUE(projector.initialize(Tensor::from_vector(pts, {n_pts, 3}, Device::CUDA), Tensor(), cfg));

        Camera cam = make_pinhole_camera(128, 128, 120.0f, 120.0f, 64.0f, 64.0f);
        Tensor depth_out, normal_out;
        ASSERT_TRUE(projector.project(cam, 128, 128, depth_out, normal_out));
        cudaDeviceSynchronize();

        const auto d_cpu = depth_out.cpu();
        const float* dp = d_cpu.ptr<float>();
        const int mid_row = 64;
        // Interior foreground pixel (x=40) keeps z=2.0m; interior background pixel (x=90) keeps z=6.0m.
        EXPECT_NEAR(dp[mid_row * 128 + 40], 2.0f, 0.08f);
        EXPECT_NEAR(dp[mid_row * 128 + 90], 6.0f, 0.15f);
        // At least one silhouette boundary pixel between x=60..68 MUST be eroded to 0.0!
        int eroded = 0;
        for (int x = 58; x <= 70; ++x) {
            if (dp[mid_row * 128 + x] == 0.0f) {
                ++eroded;
            }
        }
        EXPECT_GE(eroded, 1);
    }

    TEST(LidarFlatProfileTest, DemantkePlanarityRejectsThickFoliageBranchesAndBadStoredNormals) {
        std::mt19937 rng(20261205);
        std::normal_distribution<float> n01(0.0f, 1.0f);

        // 1) Flat masonry plane (z = 0, sigma_z = 0.002m) -> high Demantke planarity (~0.98)
        std::vector<float> flat_pts;
        for (int iy = -10; iy <= 10; ++iy) {
            for (int ix = -10; ix <= 10; ++ix) {
                flat_pts.push_back(static_cast<float>(ix) * 0.03f);
                flat_pts.push_back(static_cast<float>(iy) * 0.03f);
                flat_pts.push_back(0.001f * n01(rng));
            }
        }
        const size_t n_flat = flat_pts.size() / 3;
        Tensor flat_nrm = Tensor::empty({n_flat, 3}, Device::CUDA);
        Tensor flat_plan = Tensor::empty({n_flat}, Device::CUDA);
        cuda::estimate_knn_normals(Tensor::from_vector(flat_pts, {n_flat, 3}, Device::CUDA), flat_nrm, &flat_plan);
        cudaDeviceSynchronize();
        EXPECT_GT(flat_plan.mean().item(), 0.90f);

        // 2) 30%-thick bush cluster (sigma = (0.18, 0.20, 0.06)): old 1-lam0/lam1 gave ~0.89 (false planar!),
        //    Demantke surface variation lam0/sum(lam) = 0.047 > 0.02 MUST reject cleanly!
        std::vector<float> bush_pts;
        for (int i = 0; i < 600; ++i) {
            bush_pts.push_back(0.18f * n01(rng));
            bush_pts.push_back(0.20f * n01(rng));
            bush_pts.push_back(0.06f * n01(rng));
        }
        Tensor bush_nrm = Tensor::empty({600, 3}, Device::CUDA);
        Tensor bush_plan = Tensor::empty({600}, Device::CUDA);
        cuda::estimate_knn_normals(Tensor::from_vector(bush_pts, {600, 3}, Device::CUDA), bush_nrm, &bush_plan);
        cudaDeviceSynchronize();
        EXPECT_LT(bush_plan.mean().item(), 0.15f);

        // 3) 1D linear branch/pole (sigma = (0.01, 0.01, 0.30)) -> a1D > a2D -> rejected!
        std::vector<float> pole_pts;
        for (int i = 0; i < 400; ++i) {
            pole_pts.push_back(0.01f * n01(rng));
            pole_pts.push_back(0.01f * n01(rng));
            pole_pts.push_back(0.30f * n01(rng));
        }
        Tensor pole_nrm = Tensor::empty({400, 3}, Device::CUDA);
        Tensor pole_plan = Tensor::empty({400}, Device::CUDA);
        cuda::estimate_knn_normals(Tensor::from_vector(pole_pts, {400, 3}, Device::CUDA), pole_nrm, &pole_plan);
        cudaDeviceSynchronize();
        EXPECT_LT(pole_plan.mean().item(), 0.10f);

        // 4) Real Livox Mid-360 noisy masonry wall (sigma_z = 0.012m on 0.04m grid, sv ~ 0.012 < 0.035)
        //    MUST still pass Demantke planarity cleanly even with an oblique viewing-ray stored normal!
        std::vector<float> noisy_wall;
        std::vector<float> oblique_ray;
        const float s45 = std::sqrt(0.5f);
        for (int iy = -10; iy <= 10; ++iy) {
            for (int ix = -10; ix <= 10; ++ix) {
                noisy_wall.push_back(static_cast<float>(ix) * 0.04f);
                noisy_wall.push_back(static_cast<float>(iy) * 0.04f);
                noisy_wall.push_back(2.0f + 0.012f * n01(rng));
                oblique_ray.push_back(s45);
                oblique_ray.push_back(0.0f);
                oblique_ray.push_back(-s45);
            }
        }
        const size_t n_wall = noisy_wall.size() / 3;
        LidarPriorProjector proj_wall;
        ASSERT_TRUE(proj_wall.initialize(
            Tensor::from_vector(noisy_wall, {n_wall, 3}, Device::CUDA),
            Tensor::from_vector(oblique_ray, {n_wall, 3}, Device::CUDA)));
        Camera cam = make_pinhole_camera(64, 64, 60.0f, 60.0f, 32.0f, 32.0f);
        Tensor d_out, n_out;
        ASSERT_TRUE(proj_wall.project(cam, 64, 64, d_out, n_out));
        cudaDeviceSynchronize();
        EXPECT_GT(d_out.gt(0.0f).to(DataType::Float32).sum().item(), 100.0f);
        EXPECT_GT(n_out.abs().sum().item(), 100.0f);
    }

    TEST(LidarFlatProfileTest, SurfelFieldVerticalWallUnorientedCoherenceAndProjection) {
        // Vertical wall at x = 2.0m (normals along +/-X, nz ~ 0) WITHOUT oriented stored normals.
        // Old nz < 0 canonicalization suffered +/- cancelation on vertical walls; RP^2 outer-product
        // averaging must preserve full coherence and clamp an off-plane Gaussian onto x = 2.0m!
        std::vector<float> pts;
        for (int iz = -15; iz <= 15; ++iz) {
            for (int iy = -15; iy <= 15; ++iy) {
                pts.push_back(2.0f);
                pts.push_back(static_cast<float>(iy) * 0.03f);
                pts.push_back(static_cast<float>(iz) * 0.03f);
            }
        }
        const size_t n_pts = pts.size() / 3;
        LidarPriorProjector projector;
        ASSERT_TRUE(projector.initialize(Tensor::from_vector(pts, {n_pts, 3}, Device::CUDA), Tensor()));
        EXPECT_FALSE(projector.has_oriented_normals());
        EXPECT_EQ(projector.voxel_hash_overflow_count(), 0u);

        // Gaussian displaced +0.045m off the vertical wall in X, with thin axis = X rotated 45 deg around Z.
        const float half45 = 0.5f * (45.0f * 3.14159265f / 180.0f);
        Tensor means = Tensor::from_vector({2.045f, 0.05f, -0.04f}, {1, 3}, Device::CUDA);
        Tensor raw_op = Tensor::from_vector({2.0f}, {1, 1}, Device::CUDA);
        Tensor scales = Tensor::from_vector(
            {std::log(0.001f), std::log(0.02f), std::log(0.02f)}, {1, 3}, Device::CUDA);
        Tensor rots = Tensor::from_vector(
            {std::cos(half45), 0.0f, 0.0f, std::sin(half45)}, {1, 4}, Device::CUDA);
        Tensor frozen = Tensor::zeros_bool({1}, Device::CUDA);
        Tensor deleted = Tensor::zeros_bool({1}, Device::CUDA);

        const size_t killed = projector.enforce_support_shell(
            means, raw_op, scales, rots, frozen, deleted, /*allow_distant_sky=*/false, nullptr,
            /*project_surface=*/true, /*readback_count=*/true);
        cudaDeviceSynchronize();
        EXPECT_EQ(killed, 0u);

        const auto m_cpu = means.cpu();
        EXPECT_LE(std::fabs(m_cpu.ptr<float>()[0] - 2.0f), 0.025f);
        EXPECT_NEAR(m_cpu.ptr<float>()[1], 0.05f, 1e-5f);
        EXPECT_NEAR(m_cpu.ptr<float>()[2], -0.04f, 1e-5f);
    }

    TEST(LidarFlatProfileTest, EnforceSupportShellProjectsJoint16AdamMoments) {
        // Dense planar LiDAR wall at z = 2.0m (normal +/-Z).
        std::vector<float> pts;
        for (int iy = -15; iy <= 15; ++iy) {
            for (int ix = -15; ix <= 15; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.03f);
                pts.push_back(static_cast<float>(iy) * 0.03f);
                pts.push_back(2.0f);
            }
        }
        const size_t n_pts = pts.size() / 3;
        LidarPriorProjector projector;
        ASSERT_TRUE(projector.initialize(Tensor::from_vector(pts, {n_pts, 3}, Device::CUDA), Tensor()));

        // 2 splats:
        // Row 0: on-wall displaced +0.045m in Z, tilted 45 deg around X, oversized X scale (0.20m -> clamped!)
        // Row 1: far outside shell (z = 10.0m -> killed, all moments zeroed!)
        constexpr size_t N = 2;
        const float half45 = 0.5f * (45.0f * 3.14159265f / 180.0f);
        const float q0_w = std::cos(half45), q0_x = std::sin(half45);
        Tensor means = Tensor::from_vector({0.02f, 0.03f, 2.045f, 0.0f, 0.0f, 10.0f}, {N, 3}, Device::CUDA);
        Tensor raw_op = Tensor::from_vector({2.0f, 2.0f}, {N, 1}, Device::CUDA);
        Tensor scales = Tensor::from_vector(
            {std::log(0.20f), std::log(0.015f), std::log(0.001f),
             std::log(0.02f), std::log(0.02f), std::log(0.001f)},
            {N, 3}, Device::CUDA);
        Tensor rots = Tensor::from_vector(
            {q0_w, q0_x, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f},
            {N, 4}, Device::CUDA);
        Tensor frozen = Tensor::zeros_bool({N}, Device::CUDA);
        Tensor deleted = Tensor::zeros_bool({N}, Device::CUDA);

        using C16 = joint_adam::Codec<16>;
        auto pack_j16 = [&](const std::vector<float>& m_vals, const std::vector<float>& v_vals,
                            Tensor& packed_out, Tensor& bounds_out) {
            const size_t cells = m_vals.size();
            std::vector<float> u(cells), ls(cells);
            float umin = 1e30f, umax = -1e30f, smin = 1e30f, smax = -1e30f;
            for (size_t c = 0; c < cells; ++c) {
                C16::g1g2_to_us(m_vals[c], v_vals[c], u[c], ls[c]);
                umin = std::min(umin, u[c]);
                umax = std::max(umax, u[c]);
                smin = std::min(smin, ls[c]);
                smax = std::max(smax, ls[c]);
            }
            std::vector<uint8_t> packed_h(joint_adam::packed_bytes(cells, 16), 0);
            for (size_t c = 0; c < cells; ++c) {
                C16::encode_us(packed_h.data(), c, u[c], ls[c], umin, umax, smin, smax);
            }
            packed_out = make_u8_cuda_tensor(packed_h, {packed_h.size()});
            bounds_out = Tensor::from_vector({umin, umax, smin, smax}, {1, 4}, Device::CUDA);
        };

        auto decode_j16 = [&](const Tensor& packed_d, const Tensor& bounds_d, size_t cells,
                              std::vector<float>& m_out, std::vector<float>& v_out) {
            const auto pb = packed_d.cpu();
            const auto bb = bounds_d.cpu();
            const float* bp = bb.ptr<float>();
            m_out.resize(cells);
            v_out.resize(cells);
            for (size_t c = 0; c < cells; ++c) {
                C16::decode_g1g2(pb.ptr<uint8_t>(), c, bp[0], bp[1], bp[2], bp[3], m_out[c], v_out[c]);
            }
        };

        Tensor m_pack, m_bnd, s_pack, s_bnd, r_pack, r_bnd, o_pack, o_bnd;
        pack_j16({1.0f, -2.0f, 5.0f, 3.0f, 4.0f, 5.0f},
                 {1.0f, 4.0f, 25.0f, 9.0f, 16.0f, 25.0f}, m_pack, m_bnd);
        pack_j16({-3.0f, 2.0f, -1.0f, -4.0f, -5.0f, -6.0f},
                 {9.0f, 4.0f, 1.0f, 16.0f, 25.0f, 36.0f}, s_pack, s_bnd);
        const std::vector<float> r_m0 = {0.2f, 0.5f, -0.3f, 0.4f, 0.7f, 0.8f, 0.9f, 1.0f};
        pack_j16(r_m0, {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f}, r_pack, r_bnd);
        pack_j16({1.5f, 2.5f}, {2.25f, 6.25f}, o_pack, o_bnd);

        ShellAdamState adam{};
        adam.means = {m_pack.ptr<uint8_t>(), m_bnd.ptr<float>(), 16, N};
        adam.scaling = {s_pack.ptr<uint8_t>(), s_bnd.ptr<float>(), 16, N};
        adam.rotation = {r_pack.ptr<uint8_t>(), r_bnd.ptr<float>(), 16, N};
        adam.opacity = {o_pack.ptr<uint8_t>(), o_bnd.ptr<float>(), 16, N};

        const size_t killed = projector.enforce_support_shell(
            means, raw_op, scales, rots, frozen, deleted, /*allow_distant_sky=*/false, nullptr,
            /*project_surface=*/true, /*readback_count=*/true, adam);
        cudaDeviceSynchronize();
        EXPECT_EQ(killed, 1u);

        std::vector<float> mm, mv, sm, sv, rm, rv, om, ov;
        decode_j16(m_pack, m_bnd, N * 3, mm, mv);
        decode_j16(s_pack, s_bnd, N * 3, sm, sv);
        decode_j16(r_pack, r_bnd, N * 4, rm, rv);
        decode_j16(o_pack, o_bnd, N * 1, om, ov);

        // Row 0 means: tangential (x, y) preserved, normal (z) projected to 0, v preserved!
        EXPECT_NEAR(mm[0], 1.0f, 5e-3f);
        EXPECT_NEAR(mm[1], -2.0f, 5e-3f);
        EXPECT_NEAR(mm[2], 0.0f, 5e-3f);
        EXPECT_NEAR(mv[2], 25.0f, 0.1f);
        // Row 1 means (killed): zeroed!
        EXPECT_NEAR(mm[3], 0.0f, 1e-5f);
        EXPECT_NEAR(mm[4], 0.0f, 1e-5f);
        EXPECT_NEAR(mm[5], 0.0f, 1e-5f);
        EXPECT_NEAR(mv[5], 0.0f, 1e-5f);

        // Row 0 scaling: axis 0 clamped (0.20m -> wall_cap), negative m_s[0] = -3.0 clamped to 0;
        // axis 1 unclamped (+2.0 preserved), axis 2 unclamped (-1.0 preserved)!
        EXPECT_NEAR(sm[0], 0.0f, 5e-3f);
        EXPECT_NEAR(sm[1], 2.0f, 5e-3f);
        EXPECT_NEAR(sm[2], -1.0f, 5e-3f);
        EXPECT_NEAR(sv[0], 9.0f, 0.1f);
        // Row 1 scaling (killed): zeroed!
        EXPECT_NEAR(sm[3], 0.0f, 1e-5f);
        EXPECT_NEAR(sv[3], 0.0f, 1e-5f);

        // Row 0 rotation: rot_clamped zeroes first moment m_q while preserving diagonal second moment v_q,
        // preventing cross-axis m/sqrt(v) blowup in joint-16 Adam, and writes a unit quaternion.
        const auto r_cpu = rots.cpu();
        const float* qr = r_cpu.ptr<float>();
        const float q_norm2 = qr[0] * qr[0] + qr[1] * qr[1] + qr[2] * qr[2] + qr[3] * qr[3];
        EXPECT_NEAR(q_norm2, 1.0f, 1e-4f);
        for (int a = 0; a < 4; ++a) {
            EXPECT_NEAR(rm[a], 0.0f, 5e-3f);
            EXPECT_NEAR(rv[a], 1.0f, 0.05f);
        }
        // Row 1 rotation (killed): zeroed!
        EXPECT_NEAR(rm[4], 0.0f, 1e-5f);
        EXPECT_NEAR(rv[4], 0.0f, 1e-5f);

        // Zero-exact joint-16 bounds invariants must be preserved (s_min == 0, u_min <= 0 <= u_max).
        for (const Tensor* bnd : {&m_bnd, &s_bnd, &r_bnd, &o_bnd}) {
            const auto b_cpu = bnd->cpu();
            const float* bp = b_cpu.ptr<float>();
            EXPECT_LE(bp[0], 0.0f);
            EXPECT_GE(bp[1], 0.0f);
            EXPECT_FLOAT_EQ(bp[2], 0.0f);
            EXPECT_GT(bp[3], 0.0f);
        }

        // Row 0 opacity: preserved; Row 1 opacity (killed): zeroed!
        EXPECT_NEAR(om[0], 1.5f, 5e-3f);
        EXPECT_NEAR(om[1], 0.0f, 1e-5f);
        EXPECT_NEAR(ov[1], 0.0f, 1e-5f);
    }

    TEST(LidarFlatProfileTest, VoxelHashNoOverflowAndFullResSplatScaling) {
        // Resolution-scaled max_splat_px and silhouette erosion radius:
        EXPECT_EQ(LidarPriorProjector::scaled_max_splat_px(14, 444.0f), 14);
        EXPECT_EQ(LidarPriorProjector::scaled_max_splat_px(14, 888.0f), 28);
        EXPECT_EQ(LidarPriorProjector::scaled_max_splat_px(14, 2000.0f), 32);
        EXPECT_EQ(LidarPriorProjector::scaled_max_splat_px(14, 200.0f), 14);
        EXPECT_EQ(LidarPriorProjector::scaled_erosion_px(444.0f), 1);
        EXPECT_EQ(LidarPriorProjector::scaled_erosion_px(888.0f), 2);
    }

    TEST(LidarFlatProfileTest, DefaultPPISPConfigAndWorkspaceNonRegression) {
        const PPISPConfig cfg{};
        EXPECT_FALSE(cfg.sparse_frame_adam);
        EXPECT_DOUBLE_EQ(cfg.exposure_lr_scale, 1.0);
        EXPECT_DOUBLE_EQ(cfg.color_lr_scale, 1.0);
        EXPECT_EQ(cfg.warmup_steps, 500);
        EXPECT_DOUBLE_EQ(cfg.final_lr_factor, 0.01);

        const auto mrnf = param::OptimizationParameters::mrnf_defaults();
        EXPECT_FALSE(mrnf.use_lidar_priors);
        EXPECT_EQ(mrnf.training_profile, "sfm");

        // Default masked runs must not eagerly allocate censored_weight / censored_loss_scalar.
        losses::MaskPreprocessWorkspace ws;
        ws.ensure_size(32, 32);
        EXPECT_TRUE(ws.photometric_weight.is_valid());
        EXPECT_FALSE(ws.censored_weight.is_valid());
        EXPECT_FALSE(ws.censored_loss_scalar.is_valid());
    }

    TEST(LidarFlatProfileTest, SparsePPISPCheckpointRoundTripPreservesPerFrameSteps) {
        PPISPConfig cfg{};
        cfg.lr = 1e-2;
        cfg.warmup_steps = 10;
        cfg.final_lr_factor = 0.10;
        cfg.train_crf = false;
        cfg.sparse_frame_adam = true;
        cfg.exposure_lr_scale = 20.0;
        cfg.color_lr_scale = 4.0;

        PPISP ppisp(1000, cfg);
        ppisp.register_frame(100, 0);
        ppisp.register_frame(101, 0);
        ppisp.finalize();

        const auto rgb = Tensor::full({3, 16, 16}, 0.4f, Device::CUDA, DataType::Float32);
        const auto grad = Tensor::full({3, 16, 16}, -0.05f, Device::CUDA, DataType::Float32);

        // Take 3 optimizer steps on frame 100 and 1 step on frame 101.
        for (int i = 0; i < 3; ++i) {
            ppisp.zero_grad();
            (void)ppisp.backward(rgb, grad, 0, 100);
            ppisp.optimizer_step();
            ppisp.scheduler_step();
        }
        ppisp.zero_grad();
        (void)ppisp.backward(rgb, grad, 0, 101);
        ppisp.optimizer_step();
        ppisp.scheduler_step();
        cudaDeviceSynchronize();

        std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
        ppisp.serialize(ss);

        // Verify strict v4 header so older builds (supported range 2..4) read PPISP directly.
        uint32_t magic = 0, version = 0;
        ss.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        ss.read(reinterpret_cast<char*>(&version), sizeof(version));
        EXPECT_EQ(magic, 0x4C465050u);
        EXPECT_EQ(version, 4u);
        ss.seekg(0);

        PPISP restored(1000, PPISPConfig{});
        restored.deserialize(ss);
        EXPECT_EQ(ss.peek(), std::char_traits<char>::eof());
        EXPECT_TRUE(ppisp.has_sparse_step_state());

        // Trailing sparse-steps block restores exact per-frame Adam step counts cleanly.
        std::stringstream trailing(std::ios::in | std::ios::out | std::ios::binary);
        ppisp.serialize_sparse_steps(trailing);
        restored.deserialize_sparse_steps(trailing);
        cudaDeviceSynchronize();

        EXPECT_TRUE(restored.sparse_frame_adam());
        EXPECT_DOUBLE_EQ(restored.exposure_lr_scale(), 20.0);
        EXPECT_DOUBLE_EQ(restored.color_lr_scale(), 4.0);

        const auto steps_before = ppisp.exposure_steps().cpu();
        const auto steps_after = restored.exposure_steps().cpu();
        ASSERT_EQ(steps_after.numel(), 2u);
        EXPECT_EQ(steps_after.ptr<int32_t>()[0], 3);
        EXPECT_EQ(steps_after.ptr<int32_t>()[1], 1);
        EXPECT_EQ(steps_after.ptr<int32_t>()[0], steps_before.ptr<int32_t>()[0]);
        EXPECT_EQ(steps_after.ptr<int32_t>()[1], steps_before.ptr<int32_t>()[1]);

        const auto csteps_after = restored.color_steps().cpu();
        ASSERT_EQ(csteps_after.numel(), 16u);
        for (int k = 0; k < 8; ++k) {
            EXPECT_EQ(csteps_after.ptr<int32_t>()[k], 3);
            EXPECT_EQ(csteps_after.ptr<int32_t>()[8 + k], 1);
        }
    }

    TEST(LidarFlatProfileTest, WarmStartDoesNotOverwriteAlreadySteppedFrame) {
        PPISPConfig cfg{};
        cfg.lr = 1e-2;
        cfg.warmup_steps = 1;
        cfg.train_crf = false;
        cfg.sparse_frame_adam = true;
        cfg.exposure_lr_scale = 10.0;

        PPISP ppisp(1000, cfg);
        ppisp.register_frame(200, 0);
        ppisp.register_frame(201, 0);
        ppisp.finalize();

        // Step frame 200 once via Adam (leaving frame 201 unstepped).
        const auto raw = Tensor::full({3, 32, 32}, 0.25f, Device::CUDA, DataType::Float32);
        const auto gt = Tensor::full({3, 32, 32}, 0.75f, Device::CUDA, DataType::Float32);
        const auto grad = Tensor::full({3, 32, 32}, -0.02f, Device::CUDA, DataType::Float32);
        ppisp.zero_grad();
        (void)ppisp.backward(raw, grad, 0, 200);
        ppisp.optimizer_step();
        cudaDeviceSynchronize();

        const auto ev_before = ppisp.exposure_params().cpu();
        const float ev200_before = ev_before.ptr<float>()[0];
        EXPECT_NE(ev200_before, 0.0f);

        // Warm-start both frames: stepped frame 200 must stay untouched; unstepped frame 201 gets seeded.
        ppisp.warm_start_exposure_from_render(200, raw, gt);
        ppisp.warm_start_exposure_from_render(201, raw, gt);
        cudaDeviceSynchronize();

        const auto ev_after = ppisp.exposure_params().cpu();
        EXPECT_FLOAT_EQ(ev_after.ptr<float>()[0], ev200_before);
        EXPECT_GT(ev_after.ptr<float>()[1], 0.8f);
    }

    TEST(LidarFlatProfileTest, SupportShellStrictFarFieldCullingCoarseSurvivalAndPlanarityGatedFlatness) {
        std::mt19937 rng(4242);
        std::normal_distribution<float> n01(0.0f, 1.0f);

        // Build scene:
        // 1) Dense planar wall at z = 2.0m (near-field, planar)
        // 2) Volumetric bush at (2.0, 0.0, 2.0) (near-field, non-planar)
        // 3) Far rooftop/tree anchor at (0.0, 0.0, 22.0) (far-field > 15m)
        std::vector<float> pts;
        for (int iy = -12; iy <= 12; ++iy) {
            for (int ix = -12; ix <= 12; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.03f);
                pts.push_back(static_cast<float>(iy) * 0.03f);
                pts.push_back(2.0f);
            }
        }
        for (int i = 0; i < 400; ++i) {
            pts.push_back(2.0f + 0.16f * n01(rng));
            pts.push_back(0.16f * n01(rng));
            pts.push_back(2.0f + 0.16f * n01(rng));
        }
        pts.push_back(0.0f);
        pts.push_back(0.0f);
        pts.push_back(22.0f);
        const size_t n_pts = pts.size() / 3;

        LidarPriorProjector projector;
        ASSERT_TRUE(projector.initialize(Tensor::from_vector(pts, {n_pts, 3}, Device::CUDA), Tensor()));
        ASSERT_GT(projector.coarse_surfel_count(), 0u);

        auto cam = std::make_shared<Camera>(make_pinhole_camera(128, 128, 120.0f, 120.0f, 64.0f, 64.0f));
        std::vector<std::shared_ptr<Camera>> cams = {cam};
        ASSERT_EQ(projector.set_camera_corridor(cams, 0.70f, 0.80f, 0.25f, 0.10f), 1u);

        // 5 test Gaussians:
        // 0: Zone-B distant 3D building at (5.0, 5.0, 22.0) (>12m, outside coarse 3x3x3) with 0.50m scale ->
        //    SURVIVES as Zone B (lidar_core_mask=false) AND angularly clamped <= 0.16m (no 0.5m haze bubble!)
        // 1: Far-field rooftop splat at (0.18, 0.0, 22.0) with giant 2.5m protruding scale -> SURVIVES & scale clamped!
        // 2: Near-field column-edge halo at (0.0, 0.0, 2.09) (9cm off wall, inside old 15.6cm 3x3x3 box) -> HARD-KILLED!
        // 3: Near-field planar wall splat at (0.0, 0.0, 2.0) with isotropic 0.02m scale -> flattened to <= 0.08 * 0.02!
        // 4: Near-field non-planar bush splat at (2.0, 0.0, 2.0) with 0.02, 0.02, 0.015 -> relaxed ratio ~0.28 (NOT 0.08)!
        const std::vector<float> gs_means = {
            5.0f, 5.0f, 22.0f,
            0.18f, 0.0f, 22.0f,
            0.0f, 0.0f, 2.09f,
            0.0f, 0.0f, 2.0f,
            2.0f, 0.0f, 2.0f};
        const std::vector<float> init_logits(5, 2.0f);
        const std::vector<float> init_scales = {
            std::log(0.50f), std::log(0.50f), std::log(0.50f),
            std::log(2.50f), std::log(0.05f), std::log(0.02f),
            std::log(0.02f), std::log(0.02f), std::log(0.002f),
            std::log(0.02f), std::log(0.02f), std::log(0.015f),
            std::log(0.02f), std::log(0.02f), std::log(0.015f)};
        std::vector<float> init_rots(5 * 4, 0.0f);
        for (int k = 0; k < 5; ++k)
            init_rots[k * 4 + 0] = 1.0f;

        Tensor means = Tensor::from_vector(gs_means, {5, 3}, Device::CUDA);
        Tensor raw_op = Tensor::from_vector(init_logits, {5, 1}, Device::CUDA);
        Tensor scales = Tensor::from_vector(init_scales, {5, 3}, Device::CUDA);
        Tensor rots = Tensor::from_vector(init_rots, {5, 4}, Device::CUDA);
        Tensor frozen = Tensor::zeros_bool({5}, Device::CUDA);
        Tensor deleted = Tensor::zeros_bool({5}, Device::CUDA);

        const size_t killed = projector.enforce_support_shell(
            means, raw_op, scales, rots, frozen, deleted, /*allow_distant_sky=*/false, nullptr,
            /*project_surface=*/true, /*readback_count=*/true, {}, /*max_flatness_ratio=*/0.08f);
        cudaDeviceSynchronize();

        EXPECT_EQ(killed, 1u);
        const auto op = raw_op.cpu();
        const float* opp = op.ptr<float>();
        EXPECT_NEAR(opp[0], 2.0f, 1e-5f); // Zone-B distant 3D building survives!
        EXPECT_NEAR(opp[1], 2.0f, 1e-5f); // far rooftop survives
        EXPECT_LE(opp[2], -9.5f);         // 9cm near-field halo killed
        EXPECT_NEAR(opp[3], 2.0f, 1e-5f); // planar wall survives
        EXPECT_NEAR(opp[4], 2.0f, 1e-5f); // bush survives

        const auto core_cpu = projector.lidar_core_mask().cpu();
        ASSERT_EQ(core_cpu.numel(), 5u);
        EXPECT_FALSE(core_cpu.ptr<bool>()[0]); // Zone B is NOT in LiDAR core (eligible for sky_nullspace_reg!)
        EXPECT_TRUE(core_cpu.ptr<bool>()[1]);  // Far coarse rooftop IS in LiDAR core
        EXPECT_FALSE(core_cpu.ptr<bool>()[2]); // Killed halo is NOT in LiDAR core
        EXPECT_TRUE(core_cpu.ptr<bool>()[3]);  // Planar wall IS in LiDAR core
        EXPECT_TRUE(core_cpu.ptr<bool>()[4]);  // Bush IS in LiDAR core

        const auto sc = scales.cpu();
        const float* scp = sc.ptr<float>();
        // Zone-B 0.50m blob at ~23.1m distance: transverse axes (X, Y) angularly clamped <= 0.22m,
        // while ray-aligned axis (Z) allows up to 2.5x depth elongation (<= 0.52m) for grazing roads/walls.
        EXPECT_LE(std::exp(scp[0 * 3 + 0]), 0.22f);
        EXPECT_LE(std::exp(scp[0 * 3 + 1]), 0.22f);
        EXPECT_LE(std::exp(scp[0 * 3 + 2]), 0.52f);
        // Far rooftop protruding X scale (2.5m) clamped cleanly <= 0.17m!
        EXPECT_LE(std::exp(scp[1 * 3 + 0]), 0.17f);
        // Planar wall splat strictly flattened to 0.08 * 0.02 = 0.0016m!
        EXPECT_LE(std::exp(scp[3 * 3 + 2]), 0.02f * 0.081f);
        // Q4: Non-planar bush splat is NOT flattened at all (keeps original 0.015m thickness)!
        EXPECT_NEAR(std::exp(scp[4 * 3 + 2]), 0.015f, 1e-5f);
        const auto fc_cpu = projector.flat_class_mask().cpu();
        ASSERT_EQ(fc_cpu.numel(), 5u);
        EXPECT_FALSE(fc_cpu.ptr<bool>()[0]); // Zone B is NOT flat_class
        EXPECT_TRUE(fc_cpu.ptr<bool>()[3]);  // Planar wall IS flat_class
        EXPECT_FALSE(fc_cpu.ptr<bool>()[4]); // Non-planar bush is NOT flat_class

        // Edge case: max_flatness_ratio > 0.32 (e.g. 0.50) must NOT invert non-planar below 0.50,
        // and a 6.5cm near-field halo off the dense wall (inside old 15.6cm 3x3x3 box) must die!
        Tensor m2 = Tensor::from_vector({0.0f, 0.0f, 2.065f, 2.0f, 0.0f, 2.0f}, {2, 3}, Device::CUDA);
        Tensor op2 = Tensor::from_vector({2.0f, 2.0f}, {2, 1}, Device::CUDA);
        Tensor sc2 = Tensor::from_vector(
            {std::log(0.02f), std::log(0.02f), std::log(0.002f),
             std::log(0.02f), std::log(0.02f), std::log(0.009f)},
            {2, 3}, Device::CUDA);
        Tensor rt2 = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 4}, Device::CUDA);
        Tensor f2 = Tensor::zeros_bool({2}, Device::CUDA);
        Tensor d2 = Tensor::zeros_bool({2}, Device::CUDA);
        EXPECT_EQ(projector.enforce_support_shell(
                      m2, op2, sc2, rt2, f2, d2, false, nullptr, true, true, {}, /*max_flatness_ratio=*/0.50f),
                  1u);
        cudaDeviceSynchronize();
        EXPECT_LE(m2.cpu().ptr<float>()[2], 2.10f);
        EXPECT_LE(op2.cpu().ptr<float>()[0], -9.5f);                             // 6.5cm halo killed
        EXPECT_NEAR(std::exp(sc2.cpu().ptr<float>()[1 * 3 + 2]), 0.009f, 1e-5f); // 0.45 ratio untouched (< 0.50)
    }

    TEST(LidarFlatProfileTest, SurfelFieldSmoothingPreservesThinTwoSidedWallAndCurbStep) {
        // 1) Thin two-sided 10cm wall: front face at z = 2.00m (normal (0,0,-1)),
        //    back face at z = 2.10m (normal (0,0,+1)). Bilateral smoothing MUST NOT merge
        //    opposite faces onto the midplane z = 2.05m!
        std::vector<float> pts;
        std::vector<float> nrms;
        for (int iy = -12; iy <= 12; ++iy) {
            for (int ix = -12; ix <= 12; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.03f);
                pts.push_back(static_cast<float>(iy) * 0.03f);
                pts.push_back(2.00f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);

                pts.push_back(static_cast<float>(ix) * 0.03f);
                pts.push_back(static_cast<float>(iy) * 0.03f);
                pts.push_back(2.10f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(+1.0f);
            }
        }
        const size_t n_wall = pts.size() / 3;
        LidarPriorProjector wall_proj;
        ASSERT_TRUE(wall_proj.initialize(
            Tensor::from_vector(pts, {n_wall, 3}, Device::CUDA),
            Tensor::from_vector(nrms, {n_wall, 3}, Device::CUDA)));

        // Displace a front-face Gaussian +3.8cm in front of z=2.00 (at 1.962) and a back-face
        // Gaussian +3.8cm behind z=2.10 (at 2.138). Both must project back to their OWN face
        // (<= 2.005 and >= 2.095), NOT get pulled toward z=2.05!
        Tensor m_wall = Tensor::from_vector({0.0f, 0.0f, 1.962f, 0.0f, 0.0f, 2.138f}, {2, 3}, Device::CUDA);
        Tensor op_wall = Tensor::from_vector({2.0f, 2.0f}, {2, 1}, Device::CUDA);
        Tensor sc_wall = Tensor::from_vector(
            {std::log(0.02f), std::log(0.02f), std::log(0.001f),
             std::log(0.02f), std::log(0.02f), std::log(0.001f)},
            {2, 3}, Device::CUDA);
        Tensor rot_wall = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 4}, Device::CUDA);
        Tensor frz = Tensor::zeros_bool({2}, Device::CUDA);
        Tensor del = Tensor::zeros_bool({2}, Device::CUDA);
        EXPECT_EQ(wall_proj.enforce_support_shell(
                      m_wall, op_wall, sc_wall, rot_wall, frz, del, false, nullptr, true, true),
                  0u);
        cudaDeviceSynchronize();
        const auto mw = m_wall.cpu();
        EXPECT_LT(mw.ptr<float>()[2], 2.005f); // front face stayed near z=2.00, NOT pulled to 2.05
        EXPECT_GT(mw.ptr<float>()[5], 2.095f); // back face stayed near z=2.10, NOT pulled to 2.05

        // 2) 12cm curb step (same normal (0,0,-1)): road at z=2.00 (x <= -0.03),
        //    sidewalk at z=2.12 (x >= +0.03). Bilateral plane-offset gate MUST keep road surfels
        //    near z=2.00 and sidewalk surfels near z=2.12 right beside the curb step!
        std::vector<float> curb_pts;
        std::vector<float> curb_nrms;
        for (int iy = -12; iy <= 12; ++iy) {
            for (int ix = -12; ix <= -1; ++ix) {
                curb_pts.push_back(static_cast<float>(ix) * 0.03f);
                curb_pts.push_back(static_cast<float>(iy) * 0.03f);
                curb_pts.push_back(2.00f);
                curb_nrms.push_back(0.0f);
                curb_nrms.push_back(0.0f);
                curb_nrms.push_back(-1.0f);
            }
            for (int ix = 1; ix <= 12; ++ix) {
                curb_pts.push_back(static_cast<float>(ix) * 0.03f);
                curb_pts.push_back(static_cast<float>(iy) * 0.03f);
                curb_pts.push_back(2.12f);
                curb_nrms.push_back(0.0f);
                curb_nrms.push_back(0.0f);
                curb_nrms.push_back(-1.0f);
            }
        }
        const size_t n_curb = curb_pts.size() / 3;
        LidarPriorProjector curb_proj;
        ASSERT_TRUE(curb_proj.initialize(
            Tensor::from_vector(curb_pts, {n_curb, 3}, Device::CUDA),
            Tensor::from_vector(curb_nrms, {n_curb, 3}, Device::CUDA)));

        // Road Gaussian at (-0.045, 0, 1.96) and sidewalk Gaussian at (+0.045, 0, 2.16) right next to curb.
        Tensor m_curb = Tensor::from_vector({-0.045f, 0.0f, 1.96f, 0.045f, 0.0f, 2.16f}, {2, 3}, Device::CUDA);
        Tensor op_curb = Tensor::from_vector({2.0f, 2.0f}, {2, 1}, Device::CUDA);
        Tensor sc_curb = Tensor::from_vector(
            {std::log(0.02f), std::log(0.02f), std::log(0.001f),
             std::log(0.02f), std::log(0.02f), std::log(0.001f)},
            {2, 3}, Device::CUDA);
        Tensor rot_curb = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 4}, Device::CUDA);
        EXPECT_EQ(curb_proj.enforce_support_shell(
                      m_curb, op_curb, sc_curb, rot_curb, frz, del, false, nullptr, true, true),
                  0u);
        cudaDeviceSynchronize();
        const auto mc = m_curb.cpu();
        EXPECT_LT(mc.ptr<float>()[2], 2.005f); // road NOT lifted toward sidewalk
        EXPECT_GT(mc.ptr<float>()[5], 2.115f); // sidewalk NOT lowered toward road
    }

    TEST(LidarFlatProfileTest, ForegroundSkyMaskSeparatesLiDARAndBelowHorizonFromOpenSky) {
        // Horizontal camera at origin looking +Z, with world up = (0, -1, 0) (OpenCV camera Y-down -> top half is sky).
        // Place a LiDAR wall covering the left half (x in [-2.0, -0.2], y in [-1.5, +1.5], z = 4.0).
        std::vector<float> pts;
        for (int iy = -20; iy <= 20; ++iy) {
            for (int ix = -25; ix <= -3; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.08f);
                pts.push_back(static_cast<float>(iy) * 0.08f);
                pts.push_back(4.0f);
            }
        }
        const size_t n = pts.size() / 3;
        LidarPriorProjector proj;
        ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA), Tensor()));

        Camera cam = make_pinhole_camera(128, 128, 120.0f, 120.0f, 64.0f, 64.0f);
        Tensor fg_mask;
        ASSERT_TRUE(proj.build_foreground_sky_mask(cam, 128, 128, {0.0f, -1.0f, 0.0f}, fg_mask));
        cudaDeviceSynchronize();
        ASSERT_TRUE(fg_mask.is_valid());
        ASSERT_EQ(fg_mask.shape()[0], 128u);
        ASSERT_EQ(fg_mask.shape()[1], 128u);

        const auto h = fg_mask.cpu().contiguous();
        const uint8_t* mp = h.ptr<uint8_t>();
        EXPECT_EQ(mp[32 * 128 + 32], 255u); // upper-left wall: LiDAR covered -> foreground
        EXPECT_EQ(mp[96 * 128 + 96], 255u); // lower-right: below horizon (elev_sin <= -0.02) -> foreground
        EXPECT_EQ(mp[24 * 128 + 104], 0u);  // upper-right: above horizon, no LiDAR -> open sky
    }

    TEST(LidarFlatProfileTest, SubvoxelImmunityAndOffSurfaceSmokeCap) {
        // Dense planar wall at z = 2.0m (normal (0, 0, -1)).
        std::vector<float> pts;
        std::vector<float> nrms;
        for (int iy = -20; iy <= 20; ++iy) {
            for (int ix = -20; ix <= 20; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.03f);
                pts.push_back(static_cast<float>(iy) * 0.03f);
                pts.push_back(2.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        const size_t n = pts.size() / 3;
        LidarPriorProjector proj;
        ASSERT_TRUE(proj.initialize(
            Tensor::from_vector(pts, {n, 3}, Device::CUDA),
            Tensor::from_vector(nrms, {n, 3}, Device::CUDA)));

        auto cam = std::make_shared<Camera>(make_pinhole_camera(128, 128, 120.0f, 120.0f, 64.0f, 64.0f));
        std::vector<std::shared_ptr<Camera>> cams = {cam};
        ASSERT_EQ(proj.set_camera_corridor(cams, 0.70f, 0.80f, 0.25f, 0.10f), 1u);

        // 0: On-surface wall splat (raw_ok=true) at (0, 0, 2.0) with 0.08m scale -> keeps full 0.08m scale!
        // 1: Front-of-wall floater at (0.30, 0, 1.92) (+8cm in front of wall) -> HARD-KILLED!
        // 2: Outer free-edge floater at (0.72, 0, 2.0) (+12cm past outer edge x=0.60) -> HARD-KILLED!
        // 3: Off-surface smoke puff at (0.30, 0, 1.965) (+3.5cm in front, raw_ok=false, 0.08m scale) ->
        //    pulled tightly inward (<= 1.8cm) AND scale capped tightly <= 2.5cm!
        Tensor means = Tensor::from_vector(
            {0.0f, 0.0f, 2.0f,
             0.30f, 0.0f, 1.92f,
             0.72f, 0.0f, 2.0f,
             0.30f, 0.0f, 1.965f},
            {4, 3}, Device::CUDA);
        Tensor raw_op = Tensor::from_vector({2.0f, 2.0f, 2.0f, 2.0f}, {4, 1}, Device::CUDA);
        Tensor scales = Tensor::from_vector(
            {std::log(0.08f), std::log(0.08f), std::log(0.002f),
             std::log(0.02f), std::log(0.02f), std::log(0.002f),
             std::log(0.02f), std::log(0.02f), std::log(0.002f),
             std::log(0.08f), std::log(0.08f), std::log(0.002f)},
            {4, 3}, Device::CUDA);
        Tensor rots = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f},
            {4, 4}, Device::CUDA);
        Tensor frozen = Tensor::zeros_bool({4}, Device::CUDA);
        Tensor deleted = Tensor::zeros_bool({4}, Device::CUDA);

        const size_t killed = proj.enforce_support_shell(
            means, raw_op, scales, rots, frozen, deleted, false, nullptr, true, true);
        cudaDeviceSynchronize();

        EXPECT_EQ(killed, 2u);
        const auto op = raw_op.cpu();
        const float* opp = op.ptr<float>();
        EXPECT_NEAR(opp[0], 2.0f, 1e-5f); // on-surface wall survives
        EXPECT_LE(opp[1], -9.5f);         // front-of-wall floater killed
        EXPECT_LE(opp[2], -9.5f);         // outer free-edge floater killed
        EXPECT_NEAR(opp[3], 2.0f, 1e-5f); // 3.5cm off-surface smoke pulled back and shrunk

        const auto sc = scales.cpu();
        EXPECT_NEAR(std::exp(sc.ptr<float>()[0]), 0.08f, 1e-4f); // on-surface keeps 8cm scale
        EXPECT_LE(std::exp(sc.ptr<float>()[3 * 3 + 0]), 0.026f); // off-surface smoke capped <= 2.5cm!
        const auto m_cpu = means.cpu();
        EXPECT_GE(m_cpu.ptr<float>()[3 * 3 + 2], 1.981f); // outward clamped within <= 1.8cm of z=2.0!
    }

    TEST(LidarFlatProfileTest, EnforceSupportShellRotationStabilityZeroExactBoundsAndTombstoneSafety) {
        // Dense planar LiDAR wall at z = 2.0m (normal +/-Z).
        std::vector<float> pts;
        for (int iy = -15; iy <= 15; ++iy) {
            for (int ix = -15; ix <= 15; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.03f);
                pts.push_back(static_cast<float>(iy) * 0.03f);
                pts.push_back(2.0f);
            }
        }
        const size_t n_pts = pts.size() / 3;
        LidarPriorProjector projector;
        ASSERT_TRUE(projector.initialize(Tensor::from_vector(pts, {n_pts, 3}, Device::CUDA), Tensor()));

        // 6 splats covering all adversarial conditions:
        // 0: live, tilted 45 deg off wall, anisotropic/zero v_q and v_means
        // 1: soft-deleted MRNF tombstone with q=(0,0,0,0) -> MUST STAY (0,0,0,0)!
        // 2: frozen row with q=(0,0,0,0) -> MUST STAY (0,0,0,0)!
        // 3: live zero quaternion q=(0,0,0,0) -> MUST become (1,0,0,0)!
        // 4: live overflowed quaternion q=(3e20, 4e20, 0, 0) -> MUST normalize to (0.6, 0.8, 0, 0)!
        // 5: live NaN quaternion -> MUST become (1,0,0,0)!
        constexpr size_t N = 6;
        const float half45 = 0.5f * (45.0f * 3.14159265f / 180.0f);
        const float q0_w = std::cos(half45), q0_x = std::sin(half45);
        Tensor means = Tensor::from_vector(
            {0.02f, 0.03f, 2.045f,
             0.00f, 0.00f, 2.00f,
             0.00f, 0.00f, 2.00f,
             0.00f, 0.00f, 2.00f,
             0.00f, 0.00f, 2.00f,
             0.00f, 0.00f, 2.00f},
            {N, 3}, Device::CUDA);
        Tensor raw_op = Tensor::from_vector({2.0f, -10.0f, 2.0f, 2.0f, 2.0f, 2.0f}, {N, 1}, Device::CUDA);
        Tensor scales = Tensor::from_vector(
            {std::log(0.02f), std::log(0.02f), std::log(0.001f),
             std::log(0.02f), std::log(0.02f), std::log(0.001f),
             std::log(0.02f), std::log(0.02f), std::log(0.001f),
             std::log(0.02f), std::log(0.02f), std::log(0.001f),
             std::log(0.02f), std::log(0.02f), std::log(0.001f),
             std::log(0.02f), std::log(0.02f), std::log(0.001f)},
            {N, 3}, Device::CUDA);
        const float nan_val = std::numeric_limits<float>::quiet_NaN();
        Tensor rots = Tensor::from_vector(
            {q0_w, q0_x, 0.0f, 0.0f,
             0.0f, 0.0f, 0.0f, 0.0f,
             0.0f, 0.0f, 0.0f, 0.0f,
             0.0f, 0.0f, 0.0f, 0.0f,
             3.0e20f, 0.0f, 0.0f, 4.0e20f,
             nan_val, 0.0f, 0.0f, 0.0f},
            {N, 4}, Device::CUDA);
        Tensor frozen = Tensor::from_vector(std::vector<bool>{false, false, true, false, false, false}, {N}, Device::CUDA);
        Tensor deleted = Tensor::from_vector(std::vector<bool>{false, true, false, false, false, false}, {N}, Device::CUDA);

        // Pack anisotropic/zero second moments in joint-16 with fastgs zero-exact bounds:
        using C16 = joint_adam::Codec<16>;
        auto pack_j16_zero_exact = [&](const std::vector<float>& m_vals, const std::vector<float>& v_vals,
                                       Tensor& packed_out, Tensor& bounds_out) {
            const size_t cells = m_vals.size();
            std::vector<float> u(cells), ls(cells);
            float u_abs = 1e-6f, smax = 1e-6f;
            for (size_t c = 0; c < cells; ++c) {
                C16::g1g2_to_us(m_vals[c], v_vals[c], u[c], ls[c]);
                u_abs = std::max(u_abs, std::fabs(u[c]));
                smax = std::max(smax, ls[c]);
            }
            const float umin = -u_abs;
            const float umax = u_abs * (32767.0f / 32768.0f);
            std::vector<uint8_t> packed_h(joint_adam::packed_bytes(cells, 16), 0);
            for (size_t c = 0; c < cells; ++c) {
                C16::encode_us(packed_h.data(), c, u[c], ls[c], umin, umax, 0.0f, smax);
            }
            packed_out = make_u8_cuda_tensor(packed_h, {packed_h.size()});
            bounds_out = Tensor::from_vector({umin, umax, 0.0f, smax}, {1, 4}, Device::CUDA);
        };

        std::vector<float> mm0(N * 3, 0.0f), mv0(N * 3, 0.0f);
        mm0[0] = 0.0f;
        mm0[1] = 0.0f;
        mm0[2] = 5.0f;
        mv0[0] = 1e-28f; // tiny v on X, zero v on Y, large v on Z
        mv0[1] = 0.0f;
        mv0[2] = 25.0f;
        std::vector<float> rm0(N * 4, 0.0f), rv0(N * 4, 0.0f);
        rm0[0] = 1e-2f;
        rm0[1] = 0.0f;
        rm0[2] = 0.0f;
        rm0[3] = 0.0f;
        rv0[0] = 1e-4f;
        rv0[1] = 0.0f;   // zero v on qx!
        rv0[2] = 1e-28f; // tiny v on qy!
        rv0[3] = 0.0f;   // zero v on qz!

        Tensor m_pack, m_bnd, r_pack, r_bnd;
        pack_j16_zero_exact(mm0, mv0, m_pack, m_bnd);
        pack_j16_zero_exact(rm0, rv0, r_pack, r_bnd);

        ShellAdamState adam{};
        adam.means = {m_pack.ptr<uint8_t>(), m_bnd.ptr<float>(), 16, N};
        adam.rotation = {r_pack.ptr<uint8_t>(), r_bnd.ptr<float>(), 16, N};

        // Run 50 repeated shell projections (re-tilting row 0 each step to force repeated rot_clamped):
        for (int step = 0; step < 50; ++step) {
            if (step > 0) {
                auto r_h = rots.cpu();
                float* rp = r_h.ptr<float>();
                rp[0] = q0_w;
                rp[1] = q0_x;
                rp[2] = 0.0f;
                rp[3] = 0.0f;
                rots = r_h.cuda();
                auto m_h = means.cpu();
                m_h.ptr<float>()[2] = 2.045f;
                means = m_h.cuda();
            }
            (void)projector.enforce_support_shell(
                means, raw_op, scales, rots, frozen, deleted, /*allow_distant_sky=*/false, nullptr,
                /*project_surface=*/true, /*readback_count=*/false, adam);
        }
        cudaDeviceSynchronize();

        // Bounds MUST stay tiny and zero-exact (no u = 1e31 explosion, s_min == 0):
        const auto rb_cpu = r_bnd.cpu();
        const float* rbp = rb_cpu.ptr<float>();
        EXPECT_GT(rbp[0], -10.0f);
        EXPECT_LT(rbp[1], 10.0f);
        EXPECT_FLOAT_EQ(rbp[2], 0.0f);
        EXPECT_NEAR(rbp[1], -rbp[0] * (32767.0f / 32768.0f), 1e-5f);

        const auto mb_cpu = m_bnd.cpu();
        const float* mbp = mb_cpu.ptr<float>();
        EXPECT_GT(mbp[0], -10.0f);
        EXPECT_LT(mbp[1], 10.0f);
        EXPECT_FLOAT_EQ(mbp[2], 0.0f);

        // Verify tombstone safety and live sanitization after enforce_support_shell:
        const auto r_cpu = rots.cpu();
        const float* qr = r_cpu.ptr<float>();
        // Row 0: unit quaternion
        EXPECT_NEAR(qr[0] * qr[0] + qr[1] * qr[1] + qr[2] * qr[2] + qr[3] * qr[3], 1.0f, 1e-4f);
        // Row 1 (deleted tombstone): strictly untouched (0,0,0,0)
        for (int a = 0; a < 4; ++a)
            EXPECT_FLOAT_EQ(qr[1 * 4 + a], 0.0f);
        // Row 2 (frozen): strictly untouched (0,0,0,0)
        for (int a = 0; a < 4; ++a)
            EXPECT_FLOAT_EQ(qr[2 * 4 + a], 0.0f);
        // Row 3 (live zero): sanitized to identity (1,0,0,0)
        EXPECT_FLOAT_EQ(qr[3 * 4 + 0], 1.0f);
        EXPECT_FLOAT_EQ(qr[3 * 4 + 1], 0.0f);
        // Row 4 (live 3e20, 0, 0, 4e20): overflow-safe normalization preserves (0.6, 0, 0, 0.8)
        EXPECT_NEAR(qr[4 * 4 + 0], 0.6f, 1e-4f);
        EXPECT_NEAR(qr[4 * 4 + 1], 0.0f, 1e-4f);
        EXPECT_NEAR(qr[4 * 4 + 2], 0.0f, 1e-4f);
        EXPECT_NEAR(qr[4 * 4 + 3], 0.8f, 1e-4f);
        // Row 5 (live NaN): sanitized to identity (1,0,0,0)
        EXPECT_FLOAT_EQ(qr[5 * 4 + 0], 1.0f);
        EXPECT_FLOAT_EQ(qr[5 * 4 + 1], 0.0f);

        // Also verify standalone sanitize_live_rotations kernel directly:
        Tensor rots2 = Tensor::from_vector(
            {0.5f, 0.5f, 0.5f, 0.5f,
             0.0f, 0.0f, 0.0f, 0.0f,
             0.0f, 0.0f, 0.0f, 0.0f,
             0.0f, 0.0f, 0.0f, 0.0f,
             -6.0e25f, 8.0e25f, 0.0f, 0.0f,
             1.0e-20f, 0.0f, 0.0f, 0.0f},
            {N, 4}, Device::CUDA);
        lfs::core::cuda::sanitize_live_rotations(rots2, frozen, deleted);
        cudaDeviceSynchronize();
        const auto r2_cpu = rots2.cpu();
        const float* qr2 = r2_cpu.ptr<float>();
        EXPECT_FLOAT_EQ(qr2[0], 0.5f); // already in [0.25, 4.0], untouched
        for (int a = 0; a < 4; ++a)
            EXPECT_FLOAT_EQ(qr2[1 * 4 + a], 0.0f); // deleted untouched
        for (int a = 0; a < 4; ++a)
            EXPECT_FLOAT_EQ(qr2[2 * 4 + a], 0.0f); // frozen untouched
        EXPECT_FLOAT_EQ(qr2[3 * 4 + 0], 1.0f);     // live zero -> identity
        EXPECT_NEAR(qr2[4 * 4 + 0], -0.6f, 1e-4f); // overflow-safe direction preserved
        EXPECT_NEAR(qr2[4 * 4 + 1], 0.8f, 1e-4f);
        EXPECT_FLOAT_EQ(qr2[5 * 4 + 0], 1.0f); // underflowed live -> identity
    }

    TEST(LidarFlatProfileTest, ThreeZoneSweepHiddenKillZoneBHazePruneAndLobeHalving) {
        std::vector<float> pts;
        for (int iy = -20; iy <= 20; ++iy) {
            for (int ix = -20; ix <= 20; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.05f);
                pts.push_back(static_cast<float>(iy) * 0.05f);
                pts.push_back(4.0f);
            }
        }
        const size_t n_pts = pts.size() / 3;
        LidarPriorProjector projector;
        LidarPriorProjector::Config cfg{};
        cfg.radius_scale = 2.0f;
        cfg.min_radius = 0.05f;
        ASSERT_TRUE(projector.initialize(Tensor::from_vector(pts, {n_pts, 3}, Device::CUDA), Tensor(), cfg));

        std::vector<std::shared_ptr<Camera>> cams;
        for (int k = 0; k < 5; ++k) {
            cams.push_back(std::make_shared<Camera>(make_pinhole_camera(128, 128, 120.0f, 120.0f, 64.0f, 64.0f)));
        }
        ASSERT_EQ(projector.set_camera_corridor(cams, 0.70f, 0.80f, 0.25f, 0.10f), 1u);

        const auto logit = [](float p) { return std::log(p / (1.0f - p)); };
        // 0: Zone-B solid distant building at (6.0, -2.0, 20.0) (open rays, op=0.85) -> MUST SURVIVE!
        // 1: Zone-B freshly grown low-opacity splat at (6.0, -3.0, 20.0) (open rays, op=0.08) -> SURVIVES open-ray sweep!
        // 2: Hidden-behind-LiDAR junk at (0.0, 0.0, 18.0) (behind z=4m wall in all 5 views, 0 open views) -> MUST DIE!
        // 3: On-wall splat at (0.0, 0.0, 4.0) with giant Z-axis 0.50m lobe protruding into free space -> HALVED!
        Tensor means = Tensor::from_vector(
            {6.0f, -2.0f, 20.0f,
             6.0f, -3.0f, 20.0f,
             0.0f, 0.0f, 18.0f,
             0.0f, 0.0f, 4.0f},
            {4, 3}, Device::CUDA);
        Tensor raw_op = Tensor::from_vector(
            {logit(0.85f), logit(0.08f), logit(0.85f), logit(0.95f)}, {4, 1}, Device::CUDA);
        Tensor scales = Tensor::from_vector(
            {std::log(0.08f), std::log(0.08f), std::log(0.08f),
             std::log(0.08f), std::log(0.08f), std::log(0.08f),
             std::log(0.08f), std::log(0.08f), std::log(0.08f),
             std::log(0.02f), std::log(0.02f), std::log(0.50f)},
            {4, 3}, Device::CUDA);
        Tensor rots = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f},
            {4, 4}, Device::CUDA);
        Tensor frozen = Tensor::zeros_bool({4}, Device::CUDA);
        Tensor deleted = Tensor::zeros_bool({4}, Device::CUDA);

        (void)projector.enforce_support_shell(
            means, raw_op, scales, rots, frozen, deleted, false, nullptr, false, false);
        const auto core_cpu = projector.lidar_core_mask().cpu();
        EXPECT_FALSE(core_cpu.ptr<bool>()[0]);
        EXPECT_FALSE(core_cpu.ptr<bool>()[1]);
        EXPECT_FALSE(core_cpu.ptr<bool>()[2]);
        EXPECT_TRUE(core_cpu.ptr<bool>()[3]);

        // Re-inject a protruding Z lobe on row 3 to isolate sweep lobe-halving specifically.
        {
            auto s_h = scales.cpu();
            s_h.ptr<float>()[3 * 3 + 2] = std::log(0.50f);
            scales = s_h.cuda();
        }

        const size_t killed = projector.sweep_freespace_floaters(
            cams, means, raw_op, frozen, deleted,
            /*max_views=*/5, /*max_sweep_dim=*/128, /*min_violations=*/3, /*logit_penalty=*/16.0f,
            nullptr, &scales, &rots, {0.0f, -1.0f, 0.0f}, /*enable_virtual_raised=*/true);
        cudaDeviceSynchronize();

        EXPECT_EQ(killed, 1u);
        const auto op_cpu = raw_op.cpu();
        EXPECT_NEAR(op_cpu.ptr<float>()[0], logit(0.85f), 1e-4f);
        EXPECT_NEAR(op_cpu.ptr<float>()[1], logit(0.08f), 1e-4f);
        EXPECT_LE(op_cpu.ptr<float>()[2], -9.5f);
        EXPECT_NEAR(op_cpu.ptr<float>()[3], logit(0.95f), 1e-4f);

        const auto sc_cpu = scales.cpu();
        EXPECT_NEAR(std::exp(sc_cpu.ptr<float>()[3 * 3 + 2]), 0.375f, 1e-3f);
    }

    TEST(LidarFlatProfileTest, ZoneBOverheadSkyAndUndergroundRejectedWhileHorizonSurvives) {
        std::vector<float> pts;
        for (int iy = -10; iy <= 10; ++iy) {
            for (int ix = -10; ix <= 10; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.05f);
                pts.push_back(static_cast<float>(iy) * 0.05f);
                pts.push_back(3.0f);
            }
        }
        const size_t n_pts = pts.size() / 3;
        LidarPriorProjector projector;
        LidarPriorProjector::Config cfg{};
        ASSERT_TRUE(projector.initialize(Tensor::from_vector(pts, {n_pts, 3}, Device::CUDA), Tensor(), cfg));

        std::vector<std::shared_ptr<Camera>> cams;
        cams.push_back(std::make_shared<Camera>(make_pinhole_camera(128, 128, 120.0f, 120.0f, 64.0f, 64.0f)));
        ASSERT_EQ(projector.set_camera_corridor(cams, 0.70f, 0.80f, 0.25f, 0.10f), 1u);

        // COLMAP up_axis = (0, -1, 0): negative y is UP, positive y is DOWN.
        // 0: Horizon Zone-B building at (0, -3.5, 20) -> sin(el) ~ +0.17 -> SURVIVES
        // 1: Overhead sky cloud at (0, -22, 5) -> sin(el) ~ +0.975 > 0.72 -> KILLED
        // 2: Deep underground ghost at (0, +18, 8) -> sin(el) ~ -0.91 < -0.42 -> KILLED
        Tensor means = Tensor::from_vector(
            {0.0f, -3.5f, 20.0f,
             0.0f, -22.0f, 5.0f,
             0.0f, 18.0f, 8.0f},
            {3, 3}, Device::CUDA);
        Tensor raw_op = Tensor::from_vector({2.0f, 2.0f, 2.0f}, {3, 1}, Device::CUDA);
        Tensor scales = Tensor::from_vector(
            {std::log(0.10f), std::log(0.10f), std::log(0.10f),
             std::log(0.10f), std::log(0.10f), std::log(0.10f),
             std::log(0.10f), std::log(0.10f), std::log(0.10f)},
            {3, 3}, Device::CUDA);
        Tensor rots = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f},
            {3, 4}, Device::CUDA);
        Tensor frozen = Tensor::zeros_bool({3}, Device::CUDA);
        Tensor deleted = Tensor::zeros_bool({3}, Device::CUDA);

        const size_t killed = projector.enforce_support_shell(
            means, raw_op, scales, rots, frozen, deleted,
            /*allow_distant_sky=*/false, nullptr, /*project_surface=*/false, /*readback_count=*/true,
            {}, 0.0f, {0.0f, -1.0f, 0.0f});
        cudaDeviceSynchronize();

        EXPECT_EQ(killed, 2u);
        const auto op_cpu = raw_op.cpu();
        EXPECT_NEAR(op_cpu.ptr<float>()[0], 2.0f, 1e-4f);
        EXPECT_LE(op_cpu.ptr<float>()[1], -9.5f);
        EXPECT_LE(op_cpu.ptr<float>()[2], -9.5f);
    }

    TEST(LidarFlatProfileTest, SolidFieldClassifiesDenseSparseCornerGateAndFoliage) {
        // 1. Dense 5cm flat wall (z = 4.0) + 90-deg floor corner (y = 0.5, z in [3.0, 4.0]):
        {
            std::vector<float> pts;
            std::vector<float> nrms;
            for (int iy = -10; iy <= 10; ++iy) {
                for (int ix = -10; ix <= 10; ++ix) {
                    pts.push_back(static_cast<float>(ix) * 0.05f);
                    pts.push_back(static_cast<float>(iy) * 0.05f);
                    pts.push_back(4.0f);
                    nrms.push_back(0.0f);
                    nrms.push_back(0.0f);
                    nrms.push_back(-1.0f);
                }
            }
            for (int iz = 0; iz <= 18; ++iz) {
                for (int ix = -10; ix <= 10; ++ix) {
                    pts.push_back(static_cast<float>(ix) * 0.05f);
                    pts.push_back(0.50f);
                    pts.push_back(3.05f + static_cast<float>(iz) * 0.05f);
                    nrms.push_back(0.0f);
                    nrms.push_back(-1.0f);
                    nrms.push_back(0.0f);
                }
            }
            const size_t n = pts.size() / 3;
            LidarPriorProjector proj;
            ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA),
                                        Tensor::from_vector(nrms, {n, 3}, Device::CUDA)));
            const size_t n_solid = proj.build_solid_field({});
            EXPECT_GT(n_solid, 0u);
            const double solid_ratio = static_cast<double>(n_solid) / static_cast<double>(proj.fine_surfel_count());
            EXPECT_GE(solid_ratio, 0.95);

            // Analytic phi(x) exactness on flat face & sharp 90-deg corner.
            Tensor q = Tensor::from_vector(
                {0.0f, 0.0f, 3.98f,   // +2cm in front of z=4.0 wall (normal -z) -> phi = +0.02
                 0.0f, 0.0f, 4.02f,   // -2cm behind z=4.0 wall -> phi = -0.02
                 0.0f, 0.48f, 3.50f,  // +2cm above y=0.5 floor (normal -y) -> phi = +0.02
                 0.0f, 0.49f, 3.95f}, // near 90-deg corner: 1cm above floor, 5cm from wall -> phi = +0.01
                {4, 3}, Device::CUDA);
            Tensor phi_out, valid_out;
            ASSERT_TRUE(proj.query_solid_phi(q, phi_out, valid_out));
            cudaDeviceSynchronize();
            const auto phi_cpu = phi_out.cpu();
            const auto val_cpu = valid_out.cpu();
            for (int i = 0; i < 4; ++i)
                EXPECT_EQ(val_cpu.ptr<uint8_t>()[i], 1u);
            EXPECT_NEAR(phi_cpu.ptr<float>()[0], 0.02f, 2e-3f);
            EXPECT_NEAR(phi_cpu.ptr<float>()[1], -0.02f, 2e-3f);
            EXPECT_NEAR(phi_cpu.ptr<float>()[2], 0.02f, 2e-3f);
            EXPECT_NEAR(phi_cpu.ptr<float>()[3], 0.01f, 2e-3f);
        }

        // 2. Sparse 10cm flat plane -> >= 95% SOLID.
        {
            std::vector<float> pts;
            std::vector<float> nrms;
            for (int iy = -10; iy <= 10; ++iy) {
                for (int ix = -10; ix <= 10; ++ix) {
                    pts.push_back(static_cast<float>(ix) * 0.10f);
                    pts.push_back(static_cast<float>(iy) * 0.10f);
                    pts.push_back(5.0f);
                    nrms.push_back(0.0f);
                    nrms.push_back(0.0f);
                    nrms.push_back(-1.0f);
                }
            }
            const size_t n = pts.size() / 3;
            LidarPriorProjector proj;
            ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA),
                                        Tensor::from_vector(nrms, {n, 3}, Device::CUDA)));
            const size_t n_solid = proj.build_solid_field({});
            const double ratio = static_cast<double>(n_solid) / static_cast<double>(proj.fine_surfel_count());
            EXPECT_GE(ratio, 0.95);
        }

        // 3. Synthetic vertical wrought-iron gate bars (2cm wide spaced 20cm apart) -> 0% SOLID.
        {
            std::vector<float> pts;
            for (int bar = -3; bar <= 3; ++bar) {
                const float bx = static_cast<float>(bar) * 0.22f;
                for (int iy = -20; iy <= 20; ++iy) {
                    const float py = static_cast<float>(iy) * 0.025f;
                    pts.push_back(bx);
                    pts.push_back(py);
                    pts.push_back(3.0f);
                    pts.push_back(bx + 0.01f);
                    pts.push_back(py);
                    pts.push_back(3.01f);
                }
            }
            const size_t n = pts.size() / 3;
            LidarPriorProjector proj;
            ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA), Tensor()));
            const size_t n_solid = proj.build_solid_field({});
            EXPECT_EQ(n_solid, 0u);
        }

        // 4. 3D isotropic random foliage ball -> <= 2% SOLID.
        {
            std::vector<float> pts;
            uint32_t rng = 123456789u;
            auto randf = [&]() {
                rng = rng * 1664525u + 1013904223u;
                return static_cast<float>(rng & 0xffffu) / 65535.0f;
            };
            for (int i = 0; i < 1500; ++i) {
                const float x = (randf() * 2.0f - 1.0f) * 1.2f;
                const float y = (randf() * 2.0f - 1.0f) * 1.2f;
                const float z = 4.0f + (randf() * 2.0f - 1.0f) * 1.2f;
                pts.push_back(x);
                pts.push_back(y);
                pts.push_back(z);
            }
            const size_t n = pts.size() / 3;
            LidarPriorProjector proj;
            ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA), Tensor()));
            const size_t n_solid = proj.build_solid_field({});
            const double ratio = static_cast<double>(n_solid) / std::max<size_t>(1, proj.fine_surfel_count());
            EXPECT_LE(ratio, 0.02);
        }
    }

    TEST(LidarFlatProfileTest, SolidFieldPerViewFourClassLabels) {
        // Scene:
        // - SOLID wall on lower/left-to-mid region (x in [-1.5, 1.5], y in [-1.2, 1.2], z = 5.0m)
        // - POROUS vertical iron bar in front of left half of wall (x = -0.5, y in [-0.6, 0.6], z = 2.5m)
        // - POROUS foliage cluster above the wall against sky (x in [-1.4, -0.8], y in [-2.6, -2.0], z = 4.0m)
        // - OPEN sky above the wall on the right (x > 0.5, y < -1.8)
        std::vector<float> pts;
        std::vector<float> nrms;
        for (int iy = -24; iy <= 24; ++iy) {
            for (int ix = -30; ix <= 30; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.05f);
                pts.push_back(static_cast<float>(iy) * 0.05f);
                pts.push_back(5.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        for (int iy = -24; iy <= 24; ++iy) {
            pts.push_back(-0.50f);
            pts.push_back(static_cast<float>(iy) * 0.025f);
            pts.push_back(2.5f);
            nrms.push_back(0.0f);
            nrms.push_back(0.0f);
            nrms.push_back(-1.0f);
        }
        uint32_t rng = 42u;
        auto randf = [&]() {
            rng = rng * 1664525u + 1013904223u;
            return static_cast<float>(rng & 0xffffu) / 65535.0f;
        };
        for (int i = 0; i < 400; ++i) {
            pts.push_back(-1.1f + (randf() * 2.0f - 1.0f) * 0.35f);
            pts.push_back(-2.3f + (randf() * 2.0f - 1.0f) * 0.35f);
            pts.push_back(4.0f + (randf() * 2.0f - 1.0f) * 0.35f);
            nrms.push_back(0.0f);
            nrms.push_back(0.0f);
            nrms.push_back(0.0f);
        }

        const size_t n = pts.size() / 3;
        LidarPriorProjector proj;
        LidarPriorProjector::Config cfg{};
        cfg.radius_scale = 1.8f;
        cfg.min_radius = 0.045f;
        ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA),
                                    Tensor::from_vector(nrms, {n, 3}, Device::CUDA), cfg));
        auto cam = std::make_shared<Camera>(make_pinhole_camera(128, 128, 90.0f, 90.0f, 64.0f, 64.0f));
        const std::vector<std::shared_ptr<Camera>> one_cam{cam};
        ASSERT_GT(proj.build_solid_field(one_cam), 100u);

        Tensor fg_render, fg_bwd, behind_porous, solid_depth;
        ASSERT_TRUE(proj.project_solid_labels(
            *cam, 128, 128, {0.0f, -1.0f, 0.0f}, fg_render, fg_bwd, behind_porous, solid_depth));
        cudaDeviceSynchronize();

        const auto r_cpu = fg_render.cpu();
        const auto b_cpu = fg_bwd.cpu();
        const auto p_cpu = behind_porous.cpu();
        const auto d_cpu = solid_depth.cpu();

        // project_solid_depth_only must match project_solid_labels' solid_depth bit-for-bit across
        // SOLID_CLEAN, SOLID_BEHIND_POROUS, POROUS foliage, and OPEN sky pixels.
        Tensor solid_depth_only;
        ASSERT_TRUE(proj.project_solid_depth_only(*cam, 128, 128, solid_depth_only));
        cudaDeviceSynchronize();
        const auto d_only_cpu = solid_depth_only.cpu();
        ASSERT_EQ(d_only_cpu.numel(), d_cpu.numel());
        EXPECT_EQ(std::memcmp(d_only_cpu.ptr<float>(), d_cpu.ptr<float>(),
                              d_cpu.numel() * sizeof(float)),
                  0);

        auto at_u8 = [](const Tensor& t, int x, int y) { return t.ptr<uint8_t>()[y * 128 + x]; };
        auto at_f32 = [](const Tensor& t, int x, int y) { return t.ptr<float>()[y * 128 + x]; };

        // 1. SOLID_CLEAN on right half of wall: x=+0.5, y=0, z=5 -> px=73, py=64.
        EXPECT_EQ(at_u8(r_cpu, 73, 64), 255u);
        EXPECT_EQ(at_u8(b_cpu, 73, 64), 255u);
        EXPECT_EQ(at_u8(p_cpu, 73, 64), 0u);
        EXPECT_NEAR(at_f32(d_cpu, 73, 64), 5.0f, 0.08f);

        // 2. SOLID_BEHIND_POROUS behind iron bar: x=-0.5, y=0, z=2.5 -> px=46, py=64.
        EXPECT_EQ(at_u8(r_cpu, 46, 64), 255u);
        EXPECT_EQ(at_u8(b_cpu, 46, 64), 255u);
        EXPECT_EQ(at_u8(p_cpu, 46, 64), 255u);
        EXPECT_NEAR(at_f32(d_cpu, 46, 64), 5.0f, 0.08f);

        // 3. POROUS foliage against open sky: x=-1.1, y=-2.3, z=4.0 -> px=39, py=12.
        EXPECT_EQ(at_u8(r_cpu, 39, 12), 0u);
        EXPECT_EQ(at_u8(b_cpu, 39, 12), 255u);
        EXPECT_EQ(at_u8(p_cpu, 39, 12), 0u);
        EXPECT_EQ(at_f32(d_cpu, 39, 12), 0.0f);

        // 4. OPEN sky on upper-right: px=110, py=10.
        EXPECT_EQ(at_u8(r_cpu, 110, 10), 0u);
        EXPECT_EQ(at_u8(b_cpu, 110, 10), 0u);
        EXPECT_EQ(at_u8(p_cpu, 110, 10), 0u);
        EXPECT_EQ(at_f32(d_cpu, 110, 10), 0.0f);
    }

    TEST(LidarFlatProfileTest, SolidFieldPlanarGapBridgingAndSweepValidation) {
        // Build a flat vertical SOLID wall at z = 3.0m with a 0.80m x 0.80m central LiDAR dropout
        // hole (|x| < 0.40, |y| < 0.40), PLUS a back wall at z = 5.5m behind an adjacent open arch
        // region (x in [1.6, 2.4]).
        std::vector<float> pts;
        std::vector<float> nrms;
        for (int iy = -24; iy <= 24; ++iy) {
            const float y = static_cast<float>(iy) * 0.05f;
            for (int ix = -24; ix <= 24; ++ix) {
                const float x = static_cast<float>(ix) * 0.05f;
                if (std::abs(x) < 0.40f && std::abs(y) < 0.40f)
                    continue; // LiDAR shadow dropout on dark mural
                pts.push_back(x);
                pts.push_back(y);
                pts.push_back(3.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        // Adjacent open archway at z = 3.0m (opening for x in (2.0, 2.8)) with a full courtyard
        // back wall at z = 5.5m behind it (x in [1.4, 3.6]).
        for (int iy = -20; iy <= 20; ++iy) {
            const float y = static_cast<float>(iy) * 0.05f;
            for (int ix = 28; ix <= 64; ++ix) {
                const float x = static_cast<float>(ix) * 0.05f;
                if (x <= 2.0f || x >= 2.8f) {
                    pts.push_back(x);
                    pts.push_back(y);
                    pts.push_back(3.0f);
                    nrms.push_back(0.0f);
                    nrms.push_back(0.0f);
                    nrms.push_back(-1.0f);
                }
            }
            for (int ix = 28; ix <= 72; ++ix) {
                const float x = static_cast<float>(ix) * 0.05f;
                pts.push_back(x);
                pts.push_back(y);
                pts.push_back(5.5f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        const size_t n = pts.size() / 3;
        LidarPriorProjector proj;
        LidarPriorProjector::Config cfg{};
        cfg.radius_scale = 1.8f;
        cfg.min_radius = 0.045f;
        ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA),
                                    Tensor::from_vector(nrms, {n, 3}, Device::CUDA), cfg));

        std::vector<std::shared_ptr<Camera>> cams;
        const float cam_xs[6] = {-0.3f, 0.1f, 0.5f, 1.8f, 2.2f, 2.6f};
        for (int k = 0; k < 6; ++k) {
            const float tx = cam_xs[k];
            Tensor R = Tensor::eye(3, Device::CUDA);
            Tensor T = Tensor::from_vector({-tx, 0.0f, 0.0f}, {3}, Device::CUDA);
            cams.push_back(std::make_shared<Camera>(R, T, 110.0f, 110.0f, 80.0f, 80.0f, Tensor{}, Tensor{},
                                                    CameraModelType::PINHOLE, "bridge_cam_" + std::to_string(k),
                                                    std::filesystem::path{}, std::filesystem::path{}, 160, 160, k));
        }
        ASSERT_GT(proj.set_camera_corridor(cams), 0u);
        ASSERT_GT(proj.build_solid_field(cams), 100u);
        ASSERT_GT(proj.bridge_surfel_count(), 0u);

        // Splat 0: inside dark mural dropout (0, 0, 3.0) -> bridged & survives sweep (v=0, open>=2)!
        // Splat 1: inside open archway plane (2.4, 0, 3.0) in front of z=5.5m back wall -> bridged initially,
        //          then KILLED by sweep (v>=2)!
        // Splat 2: off-plane floater at (0, 0, 2.75) (25cm off wall) -> KILLED by enforce_support_shell!
        Tensor means = Tensor::from_vector(
            {0.0f, 0.0f, 3.0f,
             2.4f, 0.0f, 3.0f,
             0.0f, 0.0f, 2.75f},
            {3, 3}, Device::CUDA);
        Tensor raw_op = Tensor::from_vector({2.0f, 2.0f, 2.0f}, {3, 1}, Device::CUDA);
        Tensor scales = Tensor::from_vector(
            {std::log(0.09f), std::log(0.09f), std::log(0.01f),
             std::log(0.09f), std::log(0.09f), std::log(0.01f),
             std::log(0.09f), std::log(0.09f), std::log(0.01f)},
            {3, 3}, Device::CUDA);
        Tensor rots = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f},
            {3, 4}, Device::CUDA);
        Tensor frozen = Tensor::zeros_bool({3}, Device::CUDA);
        Tensor deleted = Tensor::zeros_bool({3}, Device::CUDA);

        const size_t shell_killed = proj.enforce_support_shell(
            means, raw_op, scales, rots, frozen, deleted,
            false, nullptr, true, true, {}, 0.08f, {0.0f, -1.0f, 0.0f});
        cudaDeviceSynchronize();

        EXPECT_EQ(shell_killed, 1u);
        const auto bc_cpu = proj.bridge_candidate_mask().cpu();
        EXPECT_TRUE(bc_cpu.ptr<bool>()[0]);
        EXPECT_TRUE(bc_cpu.ptr<bool>()[1]);
        EXPECT_FALSE(bc_cpu.ptr<bool>()[2]);
        const auto op_mid = raw_op.cpu();
        EXPECT_GT(op_mid.ptr<float>()[0], 1.5f);
        EXPECT_GT(op_mid.ptr<float>()[1], 1.5f);
        EXPECT_LE(op_mid.ptr<float>()[2], -9.5f);
        // Dark mural bridge splat must NOT be crushed to 2.5cm polka-dot!
        const auto sc_cpu = scales.cpu();
        EXPECT_GE(std::exp(sc_cpu.ptr<float>()[0]), 0.085f);

        const size_t sweep_killed = proj.sweep_freespace_floaters(
            cams, means, raw_op, frozen, deleted, 6, 160, 3, 16.0f, nullptr,
            &scales, &rots, {0.0f, -1.0f, 0.0f}, false);
        cudaDeviceSynchronize();
        EXPECT_EQ(sweep_killed, 1u);
        const auto op_end = raw_op.cpu();
        EXPECT_GT(op_end.ptr<float>()[0], 1.5f);  // dark mural bridge SURVIVES
        EXPECT_LE(op_end.ptr<float>()[1], -9.5f); // open archway fake bridge KILLED
    }

    TEST(LidarFlatProfileTest, SolidFieldProfileDefaultsAndDefaultProfileIsolation) {
        using namespace lfs::core::param;
        const auto def = OptimizationParameters::mrnf_defaults();
        EXPECT_FALSE(def.lidar_solid_field);
        EXPECT_EQ(def.lidar_solid_opacity, 0.0f);

        const auto lidar = OptimizationParameters::lidar_defaults(kStrategyMRNF);
        EXPECT_TRUE(lidar.lidar_solid_field);
        EXPECT_NEAR(lidar.lidar_solid_opacity, 0.35f, 1e-6f);

        auto reverted = lidar;
        reverted.apply_training_profile(kTrainingProfileDefault);
        EXPECT_FALSE(reverted.lidar_solid_field);
        EXPECT_EQ(reverted.lidar_solid_opacity, 0.0f);
    }

    TEST(LidarFlatProfileTest, V6LinearBarPorousDiscCapAndLineEnvelope) {
        // Vertical 1D wrought-iron bar at x=0, z=2.5m (y in [-1.0, 1.0]) + SOLID back wall at z=5.0m.
        // Verify:
        // - W2: Bar voxels are forced POROUS (linearity >= 0.60 + pass-through r_own+1).
        // - W1: Porous depth discs are capped <= 1.1cm so empty air 3cm beside the bar keeps back-wall depth!
        // - W2: Line envelope rejects a lateral wisp 4cm off the bar while keeping an on-bar splat & capping perp scale.
        std::vector<float> pts;
        std::vector<float> nrms;
        for (int iy = -100; iy <= 100; ++iy) {
            pts.push_back(0.0f);
            pts.push_back(static_cast<float>(iy) * 0.01f);
            pts.push_back(2.5f);
            nrms.push_back(0.0f);
            nrms.push_back(0.0f);
            nrms.push_back(-1.0f);
        }
        for (int iy = -24; iy <= 24; ++iy) {
            for (int ix = -24; ix <= 24; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.05f);
                pts.push_back(static_cast<float>(iy) * 0.05f);
                pts.push_back(5.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        const size_t n = pts.size() / 3;
        LidarPriorProjector proj;
        LidarPriorProjector::Config cfg{};
        cfg.radius_scale = 2.0f;
        cfg.min_radius = 0.045f;
        ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA),
                                    Tensor::from_vector(nrms, {n, 3}, Device::CUDA), cfg));

        std::vector<std::shared_ptr<Camera>> cams;
        for (int k = 0; k < 5; ++k) {
            const float tx = (static_cast<float>(k) - 2.0f) * 0.12f;
            Tensor R = Tensor::eye(3, Device::CUDA);
            Tensor T = Tensor::from_vector({-tx, 0.0f, 0.0f}, {3}, Device::CUDA);
            cams.push_back(std::make_shared<Camera>(R, T, 250.0f, 250.0f, 128.0f, 128.0f, Tensor{}, Tensor{},
                                                    CameraModelType::PINHOLE, "bar_cam_" + std::to_string(k),
                                                    std::filesystem::path{}, std::filesystem::path{}, 256, 256, k));
        }
        ASSERT_GT(proj.set_camera_corridor(cams), 0u);
        ASSERT_GT(proj.build_solid_field(cams), 100u);

        // Bar points (first 201 points) must be POROUS (0), NOT SOLID!
        const auto ps_cpu = proj.point_solid_mask().cpu();
        int bar_porous = 0;
        for (int i = 0; i < 201; ++i) {
            if (ps_cpu.ptr<uint8_t>()[i] == 0u)
                ++bar_porous;
        }
        EXPECT_GE(bar_porous, 195);

        // W1: Project depth from center cam (tx=0): at x=+0.03m, z=2.5 -> u=128 + 250*(0.03/2.5)=131.
        // Because porous disc is capped at 1.1cm (1.1px), pixel 131 must see back wall (~5.0m), not bar (2.5m)!
        Tensor depth_out, normal_out;
        ASSERT_TRUE(proj.project(*cams[2], 256, 256, depth_out, normal_out));
        cudaDeviceSynchronize();
        const auto d_cpu = depth_out.cpu();
        EXPECT_GT(d_cpu.ptr<float>()[128 * 256 + 131], 4.5f);

        // W2 + Q4: Splat 0 on bar (0, 0, 2.5) with wide perp scale 0.06m -> kept, NOT flattened (flat_class=false),
        //          and X/Z perpendicular scales clamped inside bar envelope!
        //          Splat 1 lateral wisp at (0.04, 0, 2.5) (4cm beside bar) -> KILLED by line envelope!
        //          Splat 2 on solid back wall (0.5, 0, 5.0) -> kept, flat_class=true!
        Tensor means = Tensor::from_vector(
            {0.0f, 0.0f, 2.5f,
             0.04f, 0.0f, 2.5f,
             0.5f, 0.0f, 5.0f},
            {3, 3}, Device::CUDA);
        Tensor raw_op = Tensor::from_vector({2.0f, 2.0f, 2.0f}, {3, 1}, Device::CUDA);
        Tensor scales = Tensor::from_vector(
            {std::log(0.06f), std::log(0.05f), std::log(0.06f),
             std::log(0.02f), std::log(0.02f), std::log(0.02f),
             std::log(0.05f), std::log(0.05f), std::log(0.05f)},
            {3, 3}, Device::CUDA);
        Tensor rots = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f},
            {3, 4}, Device::CUDA);
        Tensor frozen = Tensor::zeros_bool({3}, Device::CUDA);
        Tensor deleted = Tensor::zeros_bool({3}, Device::CUDA);

        const size_t killed = proj.enforce_support_shell(
            means, raw_op, scales, rots, frozen, deleted,
            false, nullptr, true, true, {}, 0.08f, {0.0f, -1.0f, 0.0f});
        cudaDeviceSynchronize();
        EXPECT_EQ(killed, 1u);
        const auto op_cpu = raw_op.cpu();
        const auto sc_cpu = scales.cpu();
        const auto fc_cpu = proj.flat_class_mask().cpu();
        EXPECT_GT(op_cpu.ptr<float>()[0], 1.5f);  // bar splat survives
        EXPECT_LE(op_cpu.ptr<float>()[1], -9.5f); // 4cm lateral wisp killed!
        EXPECT_GT(op_cpu.ptr<float>()[2], 1.5f);  // wall splat survives
        EXPECT_FALSE(fc_cpu.ptr<bool>()[0]);      // bar is NOT flat_class
        EXPECT_TRUE(fc_cpu.ptr<bool>()[2]);       // solid planar wall IS flat_class
        // Perpendicular X scale of bar splat clamped tightly, while Y (along bar) stays larger:
        EXPECT_LT(std::exp(sc_cpu.ptr<float>()[0]), 0.015f);
        EXPECT_GT(std::exp(sc_cpu.ptr<float>()[1]), 0.040f);
        // Wall splat was flattened to 0.08 * 0.05 = 0.004:
        const float w_min = std::min({std::exp(sc_cpu.ptr<float>()[6]),
                                      std::exp(sc_cpu.ptr<float>()[7]),
                                      std::exp(sc_cpu.ptr<float>()[8])});
        EXPECT_LE(w_min, 0.005f);
    }

    TEST(LidarFlatProfileTest, V6CoarsePlanarSlabKillsOffPlanePuff) {
        // Planar coarse wall at z = 9.0m (mid-zone > 6m from camera at origin).
        std::vector<float> pts;
        std::vector<float> nrms;
        for (int iy = -20; iy <= 20; ++iy) {
            for (int ix = -20; ix <= 20; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.10f);
                pts.push_back(static_cast<float>(iy) * 0.10f);
                pts.push_back(9.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        const size_t n = pts.size() / 3;
        LidarPriorProjector proj;
        ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA),
                                    Tensor::from_vector(nrms, {n, 3}, Device::CUDA)));
        auto cam = std::make_shared<Camera>(make_pinhole_camera(128, 128, 90.0f, 90.0f, 64.0f, 64.0f));
        const std::vector<std::shared_ptr<Camera>> cams{cam};
        ASSERT_GT(proj.set_camera_corridor(cams), 0u);

        // Splat 0: on-plane at (0.0, 0.0, 8.95) (5cm off coarse wall) -> survives!
        // Splat 1: mid-air puff at (0.0, 0.0, 8.65) (35cm in front of planar coarse wall) -> KILLED by P1!
        Tensor means = Tensor::from_vector({0.0f, 0.0f, 8.95f, 0.0f, 0.0f, 8.65f}, {2, 3}, Device::CUDA);
        Tensor raw_op = Tensor::from_vector({1.0f, 1.0f}, {2, 1}, Device::CUDA);
        Tensor scales = Tensor::from_vector(
            {std::log(0.06f), std::log(0.06f), std::log(0.005f),
             std::log(0.10f), std::log(0.10f), std::log(0.10f)},
            {2, 3}, Device::CUDA);
        Tensor rots = Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 4}, Device::CUDA);
        Tensor frozen = Tensor::zeros_bool({2}, Device::CUDA);
        Tensor deleted = Tensor::zeros_bool({2}, Device::CUDA);

        const size_t killed = proj.enforce_support_shell(
            means, raw_op, scales, rots, frozen, deleted,
            false, nullptr, true, true, {}, 0.08f, {0.0f, -1.0f, 0.0f});
        cudaDeviceSynchronize();
        EXPECT_EQ(killed, 1u);
        const auto op_cpu = raw_op.cpu();
        EXPECT_GT(op_cpu.ptr<float>()[0], 0.5f);
        EXPECT_LE(op_cpu.ptr<float>()[1], -9.5f);
    }

    TEST(LidarFlatProfileTest, V6GeometryAdaptiveInitAndMaskedFlatnessAndSplit) {
        // 3 classes (>=32 pts each):
        // 0..39: 1D vertical bar along Y at x=-5, z=0 (linearity ~ 1.0 -> needle aligned with Y)
        // 40..120: 2D flat wall at z=5 (planarity ~ 1.0 -> disc aligned with Z)
        // 121..180: 3D isotropic cloud around x=+5, z=0 (isotropic -> MRNF native)
        std::vector<float> pts;
        std::vector<float> nrms;
        for (int i = 0; i < 40; ++i) {
            pts.push_back(-5.0f);
            pts.push_back(static_cast<float>(i) * 0.02f);
            pts.push_back(0.0f);
            nrms.push_back(0.0f);
            nrms.push_back(0.0f);
            nrms.push_back(1.0f);
        }
        for (int iy = -4; iy <= 4; ++iy) {
            for (int ix = -4; ix <= 4; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.05f);
                pts.push_back(static_cast<float>(iy) * 0.05f);
                pts.push_back(5.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(1.0f);
            }
        }
        uint32_t rng = 123u;
        auto randf = [&]() {
            rng = rng * 1664525u + 1013904223u;
            return static_cast<float>(rng & 0xffffu) / 65535.0f;
        };
        for (int i = 0; i < 60; ++i) {
            pts.push_back(5.0f + (randf() * 2.0f - 1.0f) * 0.30f);
            pts.push_back((randf() * 2.0f - 1.0f) * 0.30f);
            pts.push_back((randf() * 2.0f - 1.0f) * 0.30f);
            nrms.push_back(0.0f);
            nrms.push_back(0.0f);
            nrms.push_back(1.0f);
        }
        const size_t n = pts.size() / 3;
        Tensor means = Tensor::from_vector(pts, {n, 3}, Device::CUDA);
        Tensor normals = Tensor::from_vector(nrms, {n, 3}, Device::CUDA);
        Tensor scaling = Tensor::full({n, 3}, std::log(0.04f), Device::CUDA);
        Tensor rotation = Tensor::zeros({n, 4}, Device::CUDA);

        cuda::init_flat_surfel_rotations_and_scales(
            means, normals, scaling, rotation, /*flat_ratio=*/0.04f, /*tangent_scale_mult=*/1.0f,
            1e-4f, /*geometry_adaptive=*/true);
        cudaDeviceSynchronize();
        const auto s_cpu = scaling.cpu();
        const auto r_cpu = rotation.cpu();
        const float* sp = s_cpu.ptr<float>();
        const float* rp = r_cpu.ptr<float>();

        // Bar center (row 20): needle with s_perp = 0.01, s_along = 0.04, local +Z aligned with +-Y!
        EXPECT_NEAR(std::exp(sp[20 * 3 + 0]), 0.01f, 1e-4f);
        EXPECT_NEAR(std::exp(sp[20 * 3 + 1]), 0.01f, 1e-4f);
        EXPECT_NEAR(std::exp(sp[20 * 3 + 2]), 0.04f, 1e-4f);
        float zx, zy, zz;
        quat_wxyz_z_axis(rp[20 * 4 + 0], rp[20 * 4 + 1], rp[20 * 4 + 2], rp[20 * 4 + 3], zx, zy, zz);
        EXPECT_GT(std::abs(zy), 0.99f);

        // Wall center (row 80): flat disc with s_tan = 0.04, s_nrm = 0.0016!
        EXPECT_NEAR(std::exp(sp[80 * 3 + 0]), 0.04f, 1e-4f);
        EXPECT_NEAR(std::exp(sp[80 * 3 + 1]), 0.04f, 1e-4f);
        EXPECT_NEAR(std::exp(sp[80 * 3 + 2]), 0.0016f, 1e-4f);

        // Foliage center (row 150): isotropic (0.04, 0.04, 0.04)!
        EXPECT_NEAR(std::exp(sp[150 * 3 + 0]), 0.04f, 1e-4f);
        EXPECT_NEAR(std::exp(sp[150 * 3 + 1]), 0.04f, 1e-4f);
        EXPECT_NEAR(std::exp(sp[150 * 3 + 2]), 0.04f, 1e-4f);

        // Q4 masked enforce_flat_scales + masked long_axis_split:
        // Row 0 (flat_class=true): clamped to 0.08 & surfel split (long*0.60, mid*0.85, thin*1.0).
        // Row 1 (flat_class=false): untouched by flatness clamp & native 3D split (long*0.50, others*0.85).
        Tensor split_pos = Tensor::from_vector({0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f}, {2, 3}, Device::CUDA);
        Tensor split_rot = Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 4}, Device::CUDA);
        Tensor split_scl = Tensor::from_vector(
            {std::log(0.10f), std::log(0.08f), std::log(0.05f),
             std::log(0.10f), std::log(0.08f), std::log(0.05f)},
            {2, 3}, Device::CUDA);
        Tensor split_sh0 = Tensor::zeros({2, 3}, Device::CUDA);
        Tensor split_op = Tensor::from_vector({2.0f, 2.0f}, {2, 1}, Device::CUDA);
        Tensor active_mask = Tensor::from_vector(std::vector<bool>{true, false}, {2}, Device::CUDA);

        cuda::enforce_flat_scales(split_scl, Tensor(), 0.08f, -11.512925f, active_mask);
        cudaDeviceSynchronize();
        const auto s_clamped = split_scl.cpu();
        EXPECT_NEAR(std::exp(s_clamped.ptr<float>()[2]), 0.08f * 0.08f, 1e-4f); // planar row clamped
        EXPECT_NEAR(std::exp(s_clamped.ptr<float>()[5]), 0.05f, 1e-5f);         // porous row untouched!

        Tensor c_pos = Tensor::empty({2, 3}, Device::CUDA);
        Tensor c_rot = Tensor::empty({2, 4}, Device::CUDA);
        Tensor c_scl = Tensor::empty({2, 3}, Device::CUDA);
        Tensor c_sh0 = Tensor::empty({2, 3}, Device::CUDA);
        Tensor c_op = Tensor::empty({2, 1}, Device::CUDA);
        Tensor idx = Tensor::from_vector(std::vector<int>{0, 1}, {2}, Device::CUDA).to(DataType::Int64);
        kernels::launch_long_axis_split_gaussians_inplace(
            split_pos.ptr<float>(), split_rot.ptr<float>(), split_scl.ptr<float>(),
            split_sh0.ptr<float>(), nullptr, split_op.ptr<float>(),
            c_pos.ptr<float>(), c_rot.ptr<float>(), c_scl.ptr<float>(),
            c_sh0.ptr<float>(), nullptr, c_op.ptr<float>(),
            idx.ptr<int64_t>(), 2, 0, nullptr, 0.0f, /*preserve_opacity=*/true,
            active_mask.ptr<bool>(), active_mask.numel());
        cudaDeviceSynchronize();
        const auto c_scl_cpu = c_scl.cpu();
        EXPECT_NEAR(std::exp(c_scl_cpu.ptr<float>()[0]), 0.10f * 0.60f, 1e-4f); // planar -> surfel split (0.60x)
        EXPECT_NEAR(std::exp(c_scl_cpu.ptr<float>()[3]), 0.10f * 0.50f, 1e-4f); // porous -> MRNF native 3D split (0.50x)!
    }

    TEST(LidarFlatProfileTest, V6CenterRaySweepF1AndZoneBPruneF2) {
        // Scene: vertical thin bar at x = -0.05m, z = 2.0m; solid back wall at z = 6.0m.
        std::vector<float> pts;
        std::vector<float> nrms;
        for (int iy = -60; iy <= 60; ++iy) {
            pts.push_back(-0.05f);
            pts.push_back(static_cast<float>(iy) * 0.015f);
            pts.push_back(2.0f);
            nrms.push_back(0.0f);
            nrms.push_back(0.0f);
            nrms.push_back(-1.0f);
        }
        for (int iy = -30; iy <= 30; ++iy) {
            for (int ix = -30; ix <= 30; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.05f);
                pts.push_back(static_cast<float>(iy) * 0.05f);
                pts.push_back(6.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        const size_t n = pts.size() / 3;
        LidarPriorProjector proj;
        LidarPriorProjector::Config cfg{};
        cfg.radius_scale = 1.8f;
        cfg.min_radius = 0.045f;
        ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA),
                                    Tensor::from_vector(nrms, {n, 3}, Device::CUDA), cfg));

        std::vector<std::shared_ptr<Camera>> cams;
        for (int k = 0; k < 5; ++k) {
            const float tx = (static_cast<float>(k) - 2.0f) * 0.08f;
            Tensor R = Tensor::eye(3, Device::CUDA);
            Tensor T = Tensor::from_vector({-tx, 0.0f, 0.0f}, {3}, Device::CUDA);
            cams.push_back(std::make_shared<Camera>(R, T, 250.0f, 250.0f, 128.0f, 128.0f, Tensor{}, Tensor{},
                                                    CameraModelType::PINHOLE, "f1_cam_" + std::to_string(k),
                                                    std::filesystem::path{}, std::filesystem::path{}, 256, 256, k));
        }
        ASSERT_GT(proj.set_camera_corridor(cams), 0u);
        ASSERT_GT(proj.build_solid_field(cams), 100u);

        // Splat 0: real bar splat at (-0.05, 0, 2.0) -> survives!
        // Splat 1: puff between bar and wall at (0.0, 0, 4.0) (adjacent to bar in screen space, center ray hits 6.0m wall)
        //          -> carved by F1 center-ray sweep!
        // Splat 2: distant Zone-B splat at (0, -7.0, 20.0) with op = 0.18 (logit = -1.516) seen through open ray
        //          (cleanly above 6m wall top y=-1.5 -> v=65.5 vs v=40.5) -> SURVIVES open-ray sweep!
        // Splat 3: distant Zone-B low-opacity newborn at (0.2, -7.0, 20.0) with op = 0.05 (logit = -2.944) -> SURVIVES open-ray sweep!
        Tensor means = Tensor::from_vector(
            {-0.05f, 0.0f, 2.0f,
             0.0f, 0.0f, 4.0f,
             0.0f, -7.0f, 20.0f,
             0.2f, -7.0f, 20.0f},
            {4, 3}, Device::CUDA);
        Tensor raw_op = Tensor::from_vector({2.0f, 1.0f, -1.516f, -2.944f}, {4, 1}, Device::CUDA);
        Tensor scales = Tensor::from_vector(
            {std::log(0.01f), std::log(0.03f), std::log(0.01f),
             std::log(0.03f), std::log(0.03f), std::log(0.03f),
             std::log(0.05f), std::log(0.05f), std::log(0.05f),
             std::log(0.05f), std::log(0.05f), std::log(0.05f)},
            {4, 3}, Device::CUDA);
        Tensor rots = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f},
            {4, 4}, Device::CUDA);
        Tensor frozen = Tensor::zeros_bool({4}, Device::CUDA);
        Tensor deleted = Tensor::zeros_bool({4}, Device::CUDA);

        // Populate lidar_core_mask via shell first (splat 1 would be killed by shell, so re-enable it to test F1 sweep directly).
        (void)proj.enforce_support_shell(
            means, raw_op, scales, rots, frozen, deleted,
            false, nullptr, false, false, {}, 0.08f, {0.0f, -1.0f, 0.0f});
        // Restore splat 1 opacity to test F1 sweep specifically:
        raw_op = Tensor::from_vector({2.0f, 1.0f, -1.516f, -2.944f}, {4, 1}, Device::CUDA);
        const size_t sweep_killed = proj.sweep_freespace_floaters(
            cams, means, raw_op, frozen, deleted, 5, 256, 3, 16.0f, nullptr,
            &scales, &rots, {0.0f, -1.0f, 0.0f}, /*enable_virtual_raised=*/true);
        cudaDeviceSynchronize();
        EXPECT_GE(sweep_killed, 1u);
        const auto op_end = raw_op.cpu();
        EXPECT_GT(op_end.ptr<float>()[0], 1.5f);  // bar splat SURVIVES
        EXPECT_LE(op_end.ptr<float>()[1], -9.5f); // puff behind bar CARVED by F1
        EXPECT_GT(op_end.ptr<float>()[2], -2.0f); // Zone-B op=0.18 SURVIVES open-ray sweep
        EXPECT_GT(op_end.ptr<float>()[3], -3.5f); // Zone-B op=0.05 SURVIVES open-ray sweep without geometric violation
    }

    TEST(LidarFlatProfileTest, V6bTransientSkySeeThroughAndStaticWallPreservation) {
        // Scene:
        // 1) Sparse transient mid-air truck panel at z = 2.5m, x in [-0.30, 0.30], y in [-0.85, -0.35],
        //    0.085m spacing (modeling a single-pass moving vehicle) above horizon with front-facing 6m wall behind.
        // 2) Dense SOLID cream tower wall at z = 3.0m, x in [0.60, 1.20], y in [-0.85, -0.35],
        //    0.035m spacing, with a BACK-FACING opposite building wall behind it at z = 4.5m (normal +Z).
        // 3) Static SOLID building wall at z = 6.0m behind the transient panel, x in [-1.5, 1.5], y in [-2.5, 1.0].
        std::vector<float> pts;
        std::vector<float> nrms;
        for (int iy = 0; iy < 7; ++iy) {
            for (int ix = 0; ix < 7; ++ix) {
                pts.push_back(-0.255f + static_cast<float>(ix) * 0.085f);
                pts.push_back(-0.85f + static_cast<float>(iy) * 0.085f);
                pts.push_back(2.5f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        const size_t n_trans_pts = pts.size() / 3;
        const size_t tower_begin = n_trans_pts;
        for (int iy = 0; iy < 16; ++iy) {
            for (int ix = 0; ix < 18; ++ix) {
                pts.push_back(0.60f + static_cast<float>(ix) * 0.035f);
                pts.push_back(-0.85f + static_cast<float>(iy) * 0.035f);
                pts.push_back(3.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        const size_t tower_end = pts.size() / 3;
        // Back-facing opposite tower wall at z = 4.5m (normal = +Z, away from camera)
        for (int iy = 0; iy < 16; ++iy) {
            for (int ix = 0; ix < 18; ++ix) {
                pts.push_back(0.60f + static_cast<float>(ix) * 0.035f);
                pts.push_back(-0.85f + static_cast<float>(iy) * 0.035f);
                pts.push_back(4.5f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(1.0f);
            }
        }
        const size_t wall_begin = pts.size() / 3;
        for (int iy = -50; iy <= 20; ++iy) {
            for (int ix = -30; ix <= 30; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.05f);
                pts.push_back(static_cast<float>(iy) * 0.05f);
                pts.push_back(6.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        const size_t n = pts.size() / 3;
        LidarPriorProjector proj;
        ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA),
                                    Tensor::from_vector(nrms, {n, 3}, Device::CUDA)));

        // 5 horizontal cameras at y = 0 looking +Z: transient panel is at y in [-0.85, -0.34] (elev > +7 deg)
        // with front-facing static solid back wall directly behind it at z = 6.0m.
        std::vector<std::shared_ptr<Camera>> cams;
        for (int k = 0; k < 5; ++k) {
            const float tx = (static_cast<float>(k) - 2.0f) * 0.12f;
            Tensor R = Tensor::eye(3, Device::CUDA);
            Tensor T = Tensor::from_vector({-tx, 0.0f, 0.0f}, {3}, Device::CUDA);
            cams.push_back(std::make_shared<Camera>(R, T, 140.0f, 140.0f, 64.0f, 64.0f, Tensor{}, Tensor{},
                                                    CameraModelType::PINHOLE, "trans_cam_" + std::to_string(k),
                                                    std::filesystem::path{}, std::filesystem::path{}, 128, 128, k));
        }
        ASSERT_GT(proj.set_camera_corridor(cams), 0u);
        ASSERT_GT(proj.build_solid_field(cams), 100u);

        // SH0 skybox evaluating to overcast sky (0.86, 0.86, 0.90) + matching uniform bright sky photo
        // (even if the photo matched sky over the dense tower wall, Locks 1 & 2 MUST still protect it!).
        constexpr float kInvC0 = 1.0f / 0.28209479177387814f;
        Tensor sky_sh = Tensor::from_vector(
            {(0.86f - 0.5f) * kInvC0, (0.86f - 0.5f) * kInvC0, (0.90f - 0.5f) * kInvC0},
            {1, 3}, Device::CUDA);
        std::vector<float> photo_h(3 * 128 * 128, 0.0f);
        for (size_t i = 0; i < 128 * 128; ++i) {
            photo_h[i] = 0.86f;
            photo_h[128 * 128 + i] = 0.86f;
            photo_h[2 * 128 * 128 + i] = 0.90f;
        }
        Tensor photo = Tensor::from_vector(photo_h, {3, 128, 128}, Device::CUDA);
        Tensor depth_tmp, nrm_tmp;
        for (const auto& cam : cams) {
            ASSERT_TRUE(proj.project(*cam, 128, 128, depth_tmp, nrm_tmp));
            proj.accumulate_transient_sky_evidence(
                *cam, 128, 128, {0.0f, -1.0f, 0.0f}, photo, sky_sh, 0, nullptr,
                Tensor{}, depth_tmp);
        }

        const size_t n_trans_vox = proj.finalize_transient_voxels();
        EXPECT_GT(n_trans_vox, 10u);

        // Transient panel points must be marked kSolidTransient (4); BOTH the dense tower wall AND the
        // static back wall must have ZERO transient points!
        const auto ps_cpu = proj.point_solid_mask().cpu();
        int trans_marked = 0;
        for (size_t i = 0; i < n_trans_pts; ++i) {
            if (ps_cpu.ptr<uint8_t>()[i] == 4u)
                ++trans_marked;
        }
        int tower_marked = 0;
        for (size_t i = tower_begin; i < tower_end; ++i) {
            if (ps_cpu.ptr<uint8_t>()[i] == 4u)
                ++tower_marked;
        }
        int wall_marked = 0;
        for (size_t i = wall_begin; i < n; ++i) {
            if (ps_cpu.ptr<uint8_t>()[i] == 4u)
                ++wall_marked;
        }
        EXPECT_GE(trans_marked, static_cast<int>(n_trans_pts * 7 / 10));
        EXPECT_EQ(tower_marked, 0);
        EXPECT_EQ(wall_marked, 0);

        // After finalization, projecting depth at center of where transient panel was (x=0, y=-0.55, z=2.5 -> u=64, v=33)
        // must see the 6.0m static back wall straight through!
        ASSERT_TRUE(proj.project(*cams[2], 128, 128, depth_tmp, nrm_tmp));
        cudaDeviceSynchronize();
        const auto d_cpu = depth_tmp.cpu();
        const int v_panel = static_cast<int>(std::floor(64.0f + 140.0f * (-0.55f / 2.5f)));
        EXPECT_GT(d_cpu.ptr<float>()[v_panel * 128 + 64], 5.5f);

        // enforce_support_shell must KILL a splat sitting on the transient panel (raw_own_ok revoked!)
        // while keeping a splat on the 6.0m static wall alive!
        Tensor means = Tensor::from_vector(
            {0.0f, -0.55f, 2.5f,
             0.0f, 0.0f, 6.0f},
            {2, 3}, Device::CUDA);
        Tensor raw_op = Tensor::from_vector({2.5f, 2.5f}, {2, 1}, Device::CUDA);
        Tensor scales = Tensor::from_vector(
            {std::log(0.03f), std::log(0.03f), std::log(0.003f),
             std::log(0.04f), std::log(0.04f), std::log(0.004f)},
            {2, 3}, Device::CUDA);
        Tensor rots = Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 4}, Device::CUDA);
        Tensor frozen = Tensor::zeros_bool({2}, Device::CUDA);
        Tensor deleted = Tensor::zeros_bool({2}, Device::CUDA);
        const size_t killed = proj.enforce_support_shell(
            means, raw_op, scales, rots, frozen, deleted,
            false, nullptr, true, true, {}, 0.08f, {0.0f, -1.0f, 0.0f});
        cudaDeviceSynchronize();
        EXPECT_EQ(killed, 1u);
        const auto op_end = raw_op.cpu();
        EXPECT_LE(op_end.ptr<float>()[0], -9.5f); // transient puff KILLED!
        EXPECT_GT(op_end.ptr<float>()[1], 2.0f);  // static back wall SURVIVES!
    }

    TEST(LidarFlatProfileTest, V7aVisualSupportHashOpensMoatAndSteepRoofsAndExemptsSweepHazePrune) {
        // Near planar wall at z = 2.0m; camera at origin; up = {0, -1, 0}.
        std::vector<float> pts;
        std::vector<float> nrms;
        for (int iy = -10; iy <= 10; ++iy) {
            for (int ix = -10; ix <= 10; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.04f);
                pts.push_back(static_cast<float>(iy) * 0.04f);
                pts.push_back(2.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        const size_t n = pts.size() / 3;
        LidarPriorProjector proj;
        ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA),
                                    Tensor::from_vector(nrms, {n, 3}, Device::CUDA)));

        auto cam = std::make_shared<Camera>(make_pinhole_camera(128, 128, 120.0f, 120.0f, 64.0f, 64.0f));
        std::vector<std::shared_ptr<Camera>> cams = {cam};
        ASSERT_EQ(proj.set_camera_corridor(cams, 0.70f, 0.80f, 0.25f, 0.10f), 1u);

        // Register 2 multi-view visual support anchors:
        // - Moat anchor at (0, 0, 9.0) inside (6, 12]m
        // - Steep roof anchor at (0, -15.0, 15.0) with elev_sin = 0.707 > 0.58
        Tensor vis_pts = Tensor::from_vector(
            {0.0f, 0.0f, 9.0f,
             0.0f, -15.0f, 15.0f},
            {2, 3}, Device::CUDA);
        ASSERT_EQ(proj.add_visual_support_points(vis_pts), 2u);
        EXPECT_EQ(proj.visual_support_point_count(), 2u);

        // 5 test Gaussians:
        // 0: visually supported Zone-B splat (0, 0, 9.0) -> SURVIVES shell, zone_b_supported=true, cls=2
        // 1: unsupported near-zone empty-air splat (2.0, 0, 4.0) -> KILLED by near-field shell
        // 2: visually supported steep roof (0, -15.0, 15.0) -> SURVIVES shell despite elev > 35 deg
        // 3: unsupported steep sky (5.0, -15.0, 15.0) -> KILLED by shell
        // 4: unsupported far Zone-B splat (5.0, 0.0, 20.0) with low op=0.05 -> survives shell, KILLED by sweep haze prune
        Tensor means = Tensor::from_vector(
            {0.0f, 0.0f, 9.0f,
             2.0f, 0.0f, 4.0f,
             0.0f, -15.0f, 15.0f,
             5.0f, -15.0f, 15.0f,
             5.0f, 0.0f, 20.0f},
            {5, 3}, Device::CUDA);
        Tensor raw_op = Tensor::from_vector({-2.944f, 2.0f, 2.0f, 2.0f, -2.944f}, {5, 1}, Device::CUDA);
        Tensor scales = Tensor::from_vector(
            {std::log(0.08f), std::log(0.08f), std::log(0.08f),
             std::log(0.08f), std::log(0.08f), std::log(0.08f),
             std::log(0.15f), std::log(0.15f), std::log(0.15f),
             std::log(0.15f), std::log(0.15f), std::log(0.15f),
             std::log(0.15f), std::log(0.15f), std::log(0.15f)},
            {5, 3}, Device::CUDA);
        Tensor rots = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f},
            {5, 4}, Device::CUDA);
        Tensor frozen = Tensor::zeros_bool({5}, Device::CUDA);
        Tensor deleted = Tensor::zeros_bool({5}, Device::CUDA);

        const size_t killed = proj.enforce_support_shell(
            means, raw_op, scales, rots, frozen, deleted,
            /*allow_distant_sky=*/false, nullptr, /*project_surface=*/true,
            /*readback_count=*/true, {}, 0.08f, {0.0f, -1.0f, 0.0f});
        cudaDeviceSynchronize();

        EXPECT_EQ(killed, 2u);
        const auto op_shell = raw_op.cpu();
        EXPECT_NEAR(op_shell.ptr<float>()[0], -2.944f, 1e-4f); // supported moat survives
        EXPECT_LE(op_shell.ptr<float>()[1], -9.5f);            // unsupported moat killed
        EXPECT_NEAR(op_shell.ptr<float>()[2], 2.0f, 1e-4f);    // supported steep roof survives
        EXPECT_LE(op_shell.ptr<float>()[3], -9.5f);            // unsupported steep sky killed
        EXPECT_NEAR(op_shell.ptr<float>()[4], -2.944f, 1e-4f); // unsupported far Zone-B survives shell

        const auto zb_cpu = proj.zone_b_supported_mask().cpu();
        const auto flags_cpu = proj.splat_zone_flags().cpu();
        ASSERT_EQ(zb_cpu.numel(), 5u);
        ASSERT_EQ(flags_cpu.numel(), 5u);
        EXPECT_TRUE(zb_cpu.ptr<bool>()[0]);
        EXPECT_FALSE(zb_cpu.ptr<bool>()[1]);
        EXPECT_TRUE(zb_cpu.ptr<bool>()[2]);
        EXPECT_FALSE(zb_cpu.ptr<bool>()[4]);
        EXPECT_EQ(flags_cpu.ptr<uint8_t>()[0] & 3u, 2u);  // Zone B supported
        EXPECT_GT(flags_cpu.ptr<uint8_t>()[0] >> 2u, 0u); // Zone B step mult > 1x
        EXPECT_EQ(flags_cpu.ptr<uint8_t>()[2] & 3u, 2u);
        EXPECT_EQ(flags_cpu.ptr<uint8_t>()[4] & 3u, 3u); // Zone B unsupported

        // Sweep free-space floaters:
        // 1) Open-ray side view: neither splat has a geometric violation, so both splat 0 (supported)
        //    and splat 4 (unsupported low-op Zone-B) survive open-ray sweep cleanly.
        Tensor R_side = Tensor::eye(3, Device::CUDA);
        Tensor T_side = Tensor::from_vector({-8.0f, 0.0f, 0.0f}, {3}, Device::CUDA);
        auto cam_side = std::make_shared<Camera>(
            R_side, T_side, 120.0f, 120.0f, 64.0f, 64.0f, Tensor{}, Tensor{},
            CameraModelType::PINHOLE, "side_cam", std::filesystem::path{}, std::filesystem::path{}, 128, 128, 1);
        std::vector<std::shared_ptr<Camera>> sweep_cams = {cam_side};
        (void)proj.sweep_freespace_floaters(
            sweep_cams, means, raw_op, frozen, deleted, 1, 128, 1, 16.0f, nullptr,
            &scales, &rots, {0.0f, -1.0f, 0.0f}, /*enable_virtual_raised=*/true);
        cudaDeviceSynchronize();

        const auto op_sweep = raw_op.cpu();
        EXPECT_NEAR(op_sweep.ptr<float>()[0], -2.944f, 1e-4f); // visually supported low-op seed SURVIVES!
        EXPECT_NEAR(op_sweep.ptr<float>()[4], -2.944f, 1e-4f); // open-ray low-op Zone-B seed SURVIVES!

        // 2) Hidden behind solid wall at z = 2.0m: visually supported splat 0 MUST survive hidden-behind-wall
        //    occlusion, whereas an unsupported splat moved behind the same solid wall MUST be killed!
        {
            auto m_h = means.cpu();
            m_h.ptr<float>()[4 * 3 + 0] = 0.05f;
            m_h.ptr<float>()[4 * 3 + 1] = 0.0f;
            m_h.ptr<float>()[4 * 3 + 2] = 20.0f;
            means = m_h.cuda();
        }
        std::vector<std::shared_ptr<Camera>> occ_cams = {cam, cam, cam};
        (void)proj.sweep_freespace_floaters(
            occ_cams, means, raw_op, frozen, deleted, 3, 128, 2, 16.0f, nullptr,
            &scales, &rots, {0.0f, -1.0f, 0.0f}, /*enable_virtual_raised=*/true);
        cudaDeviceSynchronize();
        const auto op_occ = raw_op.cpu();
        EXPECT_NEAR(op_occ.ptr<float>()[0], -2.944f, 1e-4f); // visually supported behind wall SURVIVES!
        EXPECT_LE(op_occ.ptr<float>()[4], -9.5f);            // unsupported hidden behind solid wall KILLED!
    }

    TEST(LidarFlatProfileTest, V7aTransientFilterProtectsLinearLampPole) {
        // Scene:
        // 1) Thin vertical 1D lamp pole at x = 0, z = 3.0m, y in [-1.2, 0.0] (linear 1D structure!)
        // 2) Static SOLID building wall behind at z = 6.0m.
        std::vector<float> pts;
        std::vector<float> nrms;
        for (int iy = 0; iy <= 40; ++iy) {
            const float y = -1.2f + static_cast<float>(iy) * 0.03f;
            for (int dx = -1; dx <= 1; ++dx) {
                pts.push_back(static_cast<float>(dx) * 0.008f);
                pts.push_back(y);
                pts.push_back(3.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        const size_t n_pole = pts.size() / 3;
        for (int iy = -40; iy <= 15; ++iy) {
            for (int ix = -25; ix <= 25; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.05f);
                pts.push_back(static_cast<float>(iy) * 0.05f);
                pts.push_back(6.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        const size_t n = pts.size() / 3;
        LidarPriorProjector proj;
        ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA),
                                    Tensor::from_vector(nrms, {n, 3}, Device::CUDA)));

        std::vector<std::shared_ptr<Camera>> cams;
        for (int k = 0; k < 6; ++k) {
            const float tx = (static_cast<float>(k) - 2.5f) * 0.12f;
            Tensor R = Tensor::eye(3, Device::CUDA);
            Tensor T = Tensor::from_vector({-tx, 0.0f, 0.0f}, {3}, Device::CUDA);
            cams.push_back(std::make_shared<Camera>(R, T, 140.0f, 140.0f, 64.0f, 64.0f, Tensor{}, Tensor{},
                                                    CameraModelType::PINHOLE, "pole_cam_" + std::to_string(k),
                                                    std::filesystem::path{}, std::filesystem::path{}, 128, 128, k));
        }
        ASSERT_GT(proj.set_camera_corridor(cams), 0u);
        ASSERT_GT(proj.build_solid_field(cams), 50u);

        constexpr float kInvC0 = 1.0f / 0.28209479177387814f;
        Tensor sky_sh = Tensor::from_vector(
            {(0.82f - 0.5f) * kInvC0, (0.86f - 0.5f) * kInvC0, (0.94f - 0.5f) * kInvC0},
            {1, 3}, Device::CUDA);
        std::vector<float> photo_h(3 * 128 * 128, 0.0f);
        for (size_t i = 0; i < 128 * 128; ++i) {
            photo_h[i] = 0.82f;
            photo_h[128 * 128 + i] = 0.86f;
            photo_h[2 * 128 * 128 + i] = 0.94f;
        }
        Tensor photo = Tensor::from_vector(photo_h, {3, 128, 128}, Device::CUDA);
        Tensor depth_tmp, nrm_tmp;
        for (const auto& cam : cams) {
            ASSERT_TRUE(proj.project(*cam, 128, 128, depth_tmp, nrm_tmp));
            proj.accumulate_transient_sky_evidence(
                *cam, 128, 128, {0.0f, -1.0f, 0.0f}, photo, sky_sh, 0, nullptr,
                Tensor{}, depth_tmp);
        }
        (void)proj.finalize_transient_voxels();
        const auto ps_cpu = proj.point_solid_mask().cpu();
        int pole_transient = 0;
        for (size_t i = 0; i < n_pole; ++i) {
            if (ps_cpu.ptr<uint8_t>()[i] == 4u)
                ++pole_transient;
        }
        EXPECT_EQ(pole_transient, 0);
    }

    TEST(LidarFlatProfileTest, V7bLinearBarPerpCapFiresBelowNearFloorAndInMidZone) {
        // Build two thin vertical iron bars:
        // 1) Near-zone bar at x = 0, z = 3.0m, y in [-1.5, 0.5]
        // 2) Mid-zone bar at x = 0, z = 8.0m, y in [-1.5, 0.5] (matches cloister gate distance)
        // Plus a background solid wall at z = 11.0m so camera corridor & surfels initialize cleanly.
        std::vector<float> pts;
        std::vector<float> nrms;
        for (const float z_bar : {3.0f, 8.0f}) {
            for (int iy = 0; iy <= 80; ++iy) {
                const float y = -1.5f + static_cast<float>(iy) * 0.025f;
                for (int dx = -1; dx <= 1; ++dx) {
                    pts.push_back(static_cast<float>(dx) * 0.006f);
                    pts.push_back(y);
                    pts.push_back(z_bar);
                    nrms.push_back(0.0f);
                    nrms.push_back(0.0f);
                    nrms.push_back(-1.0f);
                }
            }
        }
        for (int iy = -30; iy <= 15; ++iy) {
            for (int ix = -25; ix <= 25; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.12f);
                pts.push_back(static_cast<float>(iy) * 0.12f);
                pts.push_back(11.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        const size_t n_pts = pts.size() / 3;
        LidarPriorProjector proj;
        ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n_pts, 3}, Device::CUDA),
                                    Tensor::from_vector(nrms, {n_pts, 3}, Device::CUDA)));

        std::vector<std::shared_ptr<Camera>> cams;
        for (int k = 0; k < 4; ++k) {
            const float tx = (static_cast<float>(k) - 1.5f) * 0.25f;
            Tensor R = Tensor::eye(3, Device::CUDA);
            Tensor T = Tensor::from_vector({-tx, 0.0f, 0.0f}, {3}, Device::CUDA);
            cams.push_back(std::make_shared<Camera>(
                R, T, 160.0f, 160.0f, 64.0f, 64.0f, Tensor{}, Tensor{},
                CameraModelType::PINHOLE, "bar_cam_" + std::to_string(k),
                std::filesystem::path{}, std::filesystem::path{}, 128, 128, k));
        }
        ASSERT_GT(proj.set_camera_corridor(cams), 0u);
        ASSERT_GT(proj.build_solid_field(cams), 50u);

        // 3 test splats:
        // 0: Near bar splat (z=3.0m) with perp scale 0.015m (< near s_floor ~ 0.025m!) and bar scale 0.05m
        // 1: Near bar splat (z=3.0m) tilted 8 deg off vertical (u_perp ~ 0.139 < old 0.15 leak!) with long scale 0.09m
        // 2: Mid-zone bar splat (z=8.0m) with perp scale 0.05m and bar scale 0.08m
        const float half_8deg = 0.5f * (8.0f * 3.14159265f / 180.0f);
        const float qw8 = std::cos(half_8deg);
        const float qz8 = std::sin(half_8deg); // rotates X/Y in XY plane by 8 deg
        Tensor means = Tensor::from_vector(
            {0.0f, -0.5f, 3.0f,
             0.0f, -0.2f, 3.0f,
             0.0f, -0.5f, 8.0f},
            {3, 3}, Device::CUDA);
        Tensor raw_op = Tensor::from_vector({2.0f, 2.0f, 2.0f}, {3, 1}, Device::CUDA);
        Tensor scales = Tensor::from_vector(
            {std::log(0.015f), std::log(0.050f), std::log(0.015f),
             std::log(0.005f), std::log(0.090f), std::log(0.005f),
             std::log(0.050f), std::log(0.080f), std::log(0.050f)},
            {3, 3}, Device::CUDA);
        Tensor rots = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.0f,
             qw8, 0.0f, 0.0f, qz8,
             1.0f, 0.0f, 0.0f, 0.0f},
            {3, 4}, Device::CUDA);
        Tensor frozen = Tensor::zeros_bool({3}, Device::CUDA);
        Tensor deleted = Tensor::zeros_bool({3}, Device::CUDA);

        (void)proj.enforce_support_shell(
            means, raw_op, scales, rots, frozen, deleted,
            /*allow_distant_sky=*/false, nullptr, /*project_surface=*/true,
            /*readback_count=*/true, {}, 0.08f, {0.0f, -1.0f, 0.0f});
        cudaDeviceSynchronize();

        const auto op_h = raw_op.cpu();
        const auto sc_h = scales.cpu();
        ASSERT_GT(op_h.ptr<float>()[0], 0.0f);
        ASSERT_GT(op_h.ptr<float>()[1], 0.0f);
        ASSERT_GT(op_h.ptr<float>()[2], 0.0f);

        // Splat 0 (near bar, s_x = 0.015 < s_floor): X/Z clamped below 0.010m, Y along bar kept > 0.04m!
        EXPECT_LT(std::exp(sc_h.ptr<float>()[0]), 0.010f);
        EXPECT_GT(std::exp(sc_h.ptr<float>()[1]), 0.040f);
        EXPECT_LT(std::exp(sc_h.ptr<float>()[2]), 0.010f);

        // Splat 1 (near bar, 8 deg tilted): long axis shrunk from 0.09m so sideways wisp is bounded!
        EXPECT_LT(std::exp(sc_h.ptr<float>()[4]), 0.060f);

        // Splat 2 (mid-zone bar at 8m): X/Z tightly clamped below 0.012m, Y along bar preserved > 0.05m!
        EXPECT_LT(std::exp(sc_h.ptr<float>()[6]), 0.012f);
        EXPECT_GT(std::exp(sc_h.ptr<float>()[7]), 0.050f);
        EXPECT_LT(std::exp(sc_h.ptr<float>()[8]), 0.012f);
    }

    TEST(LidarFlatProfileTest, V8kPorousCap3DSplitAndSolidOnlySkyMaskAndBeyondLockdown) {
        // 1) Profile isolation: --profile lidar has v8k defaults; --profile default stays untouched.
        lfs::core::param::OptimizationParameters lidar_p;
        lidar_p.apply_training_profile("lidar");
        const auto mrnf_p = lfs::core::param::OptimizationParameters::mrnf_defaults();
        EXPECT_FLOAT_EQ(lidar_p.init_opacity, mrnf_p.init_opacity);
        EXPECT_FLOAT_EQ(lidar_p.opacity_decay, mrnf_p.opacity_decay);
        EXPECT_FLOAT_EQ(lidar_p.scale_decay, mrnf_p.scale_decay);
        EXPECT_FLOAT_EQ(lidar_p.scale_reg, mrnf_p.scale_reg);
        EXPECT_FLOAT_EQ(lidar_p.depth_loss_weight, 0.08f);
        EXPECT_FLOAT_EQ(lidar_p.normal_loss_weight, 0.012f);
        EXPECT_FLOAT_EQ(lidar_p.normal_consistency_weight, 0.002f);
        EXPECT_FLOAT_EQ(lidar_p.normal_end_fraction, 0.45f);
        EXPECT_FLOAT_EQ(lidar_p.depth_coherence_reg, 0.06f);
        EXPECT_EQ(lidar_p.start_refine, 0);
        EXPECT_EQ(lidar_p.sh_degree, 3);
        EXPECT_EQ(lidar_p.sh_degree_interval, 1u);

        lfs::core::param::OptimizationParameters def_p;
        def_p.apply_training_profile("default");
        EXPECT_FALSE(def_p.use_lidar_priors);
        EXPECT_FALSE(def_p.flat_init);
        EXPECT_FLOAT_EQ(def_p.max_flatness_ratio, 0.0f);

        // 2) At splat cap (conserve_axis_scale > 0), non-planar/porous rows perform true 3D split
        //    (0.60, 0.85, 0.85) with equal coverage-conserving opacity while planar rows keep thin axis * 1.00.
        Tensor split_pos = Tensor::from_vector({0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f}, {2, 3}, Device::CUDA);
        Tensor split_rot = Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 4}, Device::CUDA);
        Tensor split_scl = Tensor::from_vector(
            {std::log(0.10f), std::log(0.08f), std::log(0.01f),
             std::log(0.10f), std::log(0.08f), std::log(0.05f)},
            {2, 3}, Device::CUDA);
        Tensor split_sh0 = Tensor::zeros({2, 3}, Device::CUDA);
        Tensor split_op = Tensor::from_vector({2.0f, 2.0f}, {2, 1}, Device::CUDA);
        Tensor flat_mask = Tensor::from_vector(std::vector<bool>{true, false}, {2}, Device::CUDA);
        Tensor c_pos = Tensor::empty({2, 3}, Device::CUDA);
        Tensor c_rot = Tensor::empty({2, 4}, Device::CUDA);
        Tensor c_scl = Tensor::empty({2, 3}, Device::CUDA);
        Tensor c_sh0 = Tensor::empty({2, 3}, Device::CUDA);
        Tensor c_op = Tensor::empty({2, 1}, Device::CUDA);
        Tensor idx = Tensor::from_vector(std::vector<int>{0, 1}, {2}, Device::CUDA).to(DataType::Int64);
        kernels::launch_long_axis_split_gaussians_inplace(
            split_pos.ptr<float>(), split_rot.ptr<float>(), split_scl.ptr<float>(),
            split_sh0.ptr<float>(), nullptr, split_op.ptr<float>(),
            c_pos.ptr<float>(), c_rot.ptr<float>(), c_scl.ptr<float>(),
            c_sh0.ptr<float>(), nullptr, c_op.ptr<float>(),
            idx.ptr<int64_t>(), 2, 0, nullptr, /*conserve_axis_scale=*/0.5f,
            /*preserve_opacity=*/true, flat_mask.ptr<bool>(), flat_mask.numel());
        cudaDeviceSynchronize();
        const auto cs = c_scl.cpu();
        const auto co = c_op.cpu();
        EXPECT_NEAR(std::exp(cs.ptr<float>()[0]), 0.10f * 0.60f, 1e-4f);
        EXPECT_NEAR(std::exp(cs.ptr<float>()[1]), 0.08f * 0.85f, 1e-4f);
        EXPECT_NEAR(std::exp(cs.ptr<float>()[2]), 0.01f * 1.00f, 1e-4f);
        EXPECT_NEAR(std::exp(cs.ptr<float>()[3]), 0.10f * 0.60f, 1e-4f);
        EXPECT_NEAR(std::exp(cs.ptr<float>()[4]), 0.08f * 0.85f, 1e-4f);
        EXPECT_NEAR(std::exp(cs.ptr<float>()[5]), 0.05f * 0.85f, 1e-4f);
        EXPECT_NEAR(co.ptr<float>()[0], co.ptr<float>()[1], 1e-4f);

        // 3) build_solid_only_sky_mask: 255 ONLY for clean solid interior or enclosed solid hole (254),
        //    0 for behind-porous, below-horizon non-solid, porous foliage, and open sky.
        Tensor sd = Tensor::from_vector({5.0f, 5.0f, 0.0f, 0.0f, 0.0f}, {1, 5}, Device::CUDA);
        Tensor fg = Tensor::from_vector(std::vector<int>{255, 255, 254, 255, 0}, {1, 5}, Device::CUDA).to(DataType::UInt8);
        Tensor bp = Tensor::from_vector(std::vector<int>{0, 255, 0, 0, 0}, {1, 5}, Device::CUDA).to(DataType::UInt8);
        Tensor solid_only;
        LidarPriorProjector::build_solid_only_sky_mask(sd, fg, bp, solid_only);
        cudaDeviceSynchronize();
        ASSERT_TRUE(solid_only.is_valid());
        const auto so_h = solid_only.cpu();
        EXPECT_EQ(so_h.ptr<uint8_t>()[0], 255u); // clean solid interior
        EXPECT_EQ(so_h.ptr<uint8_t>()[1], 255u); // solid wall behind porous ivy/leaves -> random-bg sealing
        EXPECT_EQ(so_h.ptr<uint8_t>()[2], 255u); // enclosed solid dropout hole (dark fresco)
        EXPECT_EQ(so_h.ptr<uint8_t>()[3], 0u);   // below-horizon / non-solid hedge/road -> smooth skybox
        EXPECT_EQ(so_h.ptr<uint8_t>()[4], 0u);   // open sky

        // 4) Unanchored Zone-B lockdown & anchored coarse-shell protection:
        //    - Unanchored beyond splat with op >= 0.40 is strictly capped <= 0.50m and NOT raw_support_mask protected!
        //    - Anchored coarse-shell splat beyond near-zone (>6m) IS raw_support_mask protected and keeps scale <= 0.48m!
        std::vector<float> pts;
        std::vector<float> nrms;
        for (int iy = -15; iy <= 15; ++iy) {
            for (int ix = -15; ix <= 15; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.08f);
                pts.push_back(static_cast<float>(iy) * 0.08f);
                pts.push_back(12.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        const size_t n_pts = pts.size() / 3;
        LidarPriorProjector proj;
        ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n_pts, 3}, Device::CUDA),
                                    Tensor::from_vector(nrms, {n_pts, 3}, Device::CUDA)));
        auto cam = std::make_shared<Camera>(make_pinhole_camera(128, 128, 120.0f, 120.0f, 64.0f, 64.0f));
        ASSERT_GT(proj.set_camera_corridor(std::vector<std::shared_ptr<Camera>>{cam}), 0u);
        ASSERT_GT(proj.build_solid_field(std::vector<std::shared_ptr<Camera>>{cam}), 10u);

        // Splat 0: anchored wall at z=12.0m (far-zone, in_coarse) with oversized 0.90m tangent scale.
        // Splat 1: unanchored Zone-B splat at z=24.0m (beyond max_d, below horizon y=+2.0m, op=0.88) with 1.20m scale.
        Tensor means = Tensor::from_vector({0.0f, 0.0f, 12.0f, 0.0f, 2.0f, 24.0f}, {2, 3}, Device::CUDA);
        Tensor raw_op = Tensor::from_vector({2.0f, 2.0f}, {2, 1}, Device::CUDA);
        Tensor scales = Tensor::from_vector(
            {std::log(0.90f), std::log(0.90f), std::log(0.02f),
             std::log(1.20f), std::log(1.20f), std::log(1.20f)},
            {2, 3}, Device::CUDA);
        Tensor rots = Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 4}, Device::CUDA);
        Tensor frozen = Tensor::zeros_bool({2}, Device::CUDA);
        Tensor deleted = Tensor::zeros_bool({2}, Device::CUDA);

        (void)proj.enforce_support_shell(
            means, raw_op, scales, rots, frozen, deleted,
            /*allow_distant_sky=*/false, nullptr, /*project_surface=*/true,
            /*readback_count=*/true, {}, 0.08f, {0.0f, -1.0f, 0.0f});
        cudaDeviceSynchronize();

        const auto sc_h = scales.cpu();
        const auto raw_sup_h = proj.raw_support_mask().cpu();
        ASSERT_EQ(raw_sup_h.numel(), 2u);
        // Splat 0 (anchored coarse wall at 12m): protected in raw_support_mask and tangent scale in (0.15, 0.49]m!
        EXPECT_TRUE(raw_sup_h.ptr<bool>()[0]);
        EXPECT_GT(std::exp(sc_h.ptr<float>()[0]), 0.15f);
        EXPECT_LE(std::exp(sc_h.ptr<float>()[0]), 0.49f);
        // Splat 1 (unanchored beyond at 24m): NOT raw_support_mask protected, and angularly capped <= 0.55m!
        EXPECT_FALSE(raw_sup_h.ptr<bool>()[1]);
        EXPECT_LE(std::exp(sc_h.ptr<float>()[3]), 0.55f);
        EXPECT_LE(std::exp(sc_h.ptr<float>()[4]), 0.55f);
        EXPECT_LE(std::exp(sc_h.ptr<float>()[5]), 0.55f);
    }

    TEST(LidarFlatProfileTest, V8kSunlitWhitePlasterFacadeProtectedFromTransientHole) {
        // Reproduces sunlit white plaster facade (spacing ~0.065m, with interior back wall behind it)
        // photographed under direct sun (0.94, 0.94, 0.92) against bright blue-tinted horizon sky
        // (0.80, 0.84, 0.92): MUST NOT be marked kSolidTransient!
        std::vector<float> pts;
        std::vector<float> nrms;
        // Front white plaster facade at z = 6.0m with 0.065m spacing (previously > 0.055m lock!).
        for (int iy = -20; iy <= 5; ++iy) {
            for (int ix = -15; ix <= 15; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.065f);
                pts.push_back(static_cast<float>(iy) * 0.065f);
                pts.push_back(6.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        const size_t n_facade = pts.size() / 3;
        // Interior room back wall at z = 9.0m so behind_cnt >= 3 triggers on the facade.
        for (int iy = -20; iy <= 5; ++iy) {
            for (int ix = -15; ix <= 15; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.08f);
                pts.push_back(static_cast<float>(iy) * 0.08f);
                pts.push_back(9.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        const size_t n = pts.size() / 3;
        LidarPriorProjector proj;
        ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA),
                                    Tensor::from_vector(nrms, {n, 3}, Device::CUDA)));
        std::vector<std::shared_ptr<Camera>> cams;
        for (int k = 0; k < 6; ++k) {
            const float tx = (static_cast<float>(k) - 2.5f) * 0.20f;
            Tensor R = Tensor::eye(3, Device::CUDA);
            Tensor T = Tensor::from_vector({-tx, 0.0f, 0.0f}, {3}, Device::CUDA);
            cams.push_back(std::make_shared<Camera>(R, T, 140.0f, 140.0f, 64.0f, 64.0f, Tensor{}, Tensor{},
                                                    CameraModelType::PINHOLE, "sunwall_cam_" + std::to_string(k),
                                                    std::filesystem::path{}, std::filesystem::path{}, 128, 128, k));
        }
        ASSERT_GT(proj.set_camera_corridor(cams), 0u);
        ASSERT_GT(proj.build_solid_field(cams), 100u);

        constexpr float kInvC0 = 1.0f / 0.28209479177387814f;
        Tensor sky_sh = Tensor::from_vector(
            {(0.80f - 0.5f) * kInvC0, (0.84f - 0.5f) * kInvC0, (0.92f - 0.5f) * kInvC0},
            {1, 3}, Device::CUDA);
        std::vector<float> photo_h(3 * 128 * 128, 0.0f);
        for (size_t i = 0; i < 128 * 128; ++i) {
            photo_h[i] = 0.94f;
            photo_h[128 * 128 + i] = 0.94f;
            photo_h[2 * 128 * 128 + i] = 0.92f;
        }
        Tensor photo = Tensor::from_vector(photo_h, {3, 128, 128}, Device::CUDA);
        Tensor depth_tmp, nrm_tmp;
        for (const auto& cam : cams) {
            ASSERT_TRUE(proj.project(*cam, 128, 128, depth_tmp, nrm_tmp));
            proj.accumulate_transient_sky_evidence(
                *cam, 128, 128, {0.0f, -1.0f, 0.0f}, photo, sky_sh, 0, nullptr,
                Tensor{}, depth_tmp);
        }
        const size_t n_trans = proj.finalize_transient_voxels();
        EXPECT_EQ(n_trans, 0u);
        const auto ps_cpu = proj.point_solid_mask().cpu();
        int facade_trans = 0;
        for (size_t i = 0; i < n_facade; ++i) {
            if (ps_cpu.ptr<uint8_t>()[i] == 4u)
                ++facade_trans;
        }
        EXPECT_EQ(facade_trans, 0);
    }

    TEST(LidarFlatProfileTest, ZoneBGroundBelowMinus22DegSurvivesWhenSkysphereActive) {
        // Minimal dense LiDAR wall patch at z = 2.0m to initialize projector.
        std::vector<float> pts, nrms;
        for (int iy = -6; iy <= 6; ++iy) {
            for (int ix = -6; ix <= 6; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.05f);
                pts.push_back(static_cast<float>(iy) * 0.05f);
                pts.push_back(2.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        const size_t n = pts.size() / 3;
        LidarPriorProjector proj;
        ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA),
                                    Tensor::from_vector(nrms, {n, 3}, Device::CUDA)));

        auto cam = std::make_shared<Camera>(make_pinhole_camera(128, 128, 120.0f, 120.0f, 64.0f, 64.0f));
        ASSERT_EQ(proj.set_camera_corridor(std::vector<std::shared_ptr<Camera>>{cam}), 1u);

        // Two splats beyond the 6m near-field zone (dist = 10m), with up_axis = (0, -1, 0):
        // 0: Downward sloped ground/embankment at -45 deg (el_sin = -0.707 < -0.38) -> MUST SURVIVE!
        // 1: High-sky outer dome floater at +60 deg (el_sin = +0.866 > +0.62) -> MUST BE KILLED!
        Tensor means = Tensor::from_vector(
            {0.0f, 7.071f, 7.071f,
             0.0f, -8.660f, 5.000f},
            {2, 3}, Device::CUDA);
        Tensor raw_op = Tensor::from_vector({2.0f, 2.0f}, {2, 1}, Device::CUDA);
        Tensor scales = Tensor::from_vector(
            {std::log(0.05f), std::log(0.05f), std::log(0.01f),
             std::log(0.05f), std::log(0.05f), std::log(0.01f)},
            {2, 3}, Device::CUDA);
        Tensor rots = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f},
            {2, 4}, Device::CUDA);
        Tensor frozen = Tensor::zeros_bool({2}, Device::CUDA);
        Tensor deleted = Tensor::zeros_bool({2}, Device::CUDA);

        // allow_distant_sky = false mirrors active Skysphere training.
        const size_t killed = proj.enforce_support_shell(
            means, raw_op, scales, rots, frozen, deleted, /*allow_distant_sky=*/false, nullptr,
            /*project_surface=*/true, /*readback_count=*/true, {}, 0.08f, {0.0f, -1.0f, 0.0f});
        cudaDeviceSynchronize();

        EXPECT_EQ(killed, 1u);
        const auto op = raw_op.cpu();
        EXPECT_NEAR(op.ptr<float>()[0], 2.0f, 1e-5f); // downward ground below -22 deg survives
        EXPECT_LE(op.ptr<float>()[1], -9.5f);         // high-sky dome floater killed
    }

    TEST(LidarFlatProfileTest, PhotoSkyGateSeparatesTexturedFarBuildingFromSmoothSky) {
        // Minimal near-field wall to the far left (x = -10m) so center pixels have NO LiDAR hits (OPEN class).
        std::vector<float> pts, nrms;
        for (int iy = -6; iy <= 6; ++iy) {
            for (int ix = -6; ix <= 6; ++ix) {
                pts.push_back(-10.0f + static_cast<float>(ix) * 0.05f);
                pts.push_back(static_cast<float>(iy) * 0.05f);
                pts.push_back(3.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        const size_t n = pts.size() / 3;
        LidarPriorProjector proj;
        ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA),
                                    Tensor::from_vector(nrms, {n, 3}, Device::CUDA)));

        auto cam = std::make_shared<Camera>(make_pinhole_camera(128, 128, 120.0f, 120.0f, 64.0f, 64.0f));
        ASSERT_GT(proj.set_camera_corridor(std::vector<std::shared_ptr<Camera>>{cam}), 0u);
        ASSERT_GT(proj.build_solid_field(std::vector<std::shared_ptr<Camera>>{cam}), 10u);

        // Synthetic photo [3, 128, 128] above horizon (y < 64 has el_sin > 0 since up_axis = (0, -1, 0)):
        // - Top half (y in [0, 32)): smooth bright overcast sky (0.84, 0.86, 0.90) -> fg_render=0, fg_bwd=0.
        // - Horizon band (y in [32, 62)): textured distant apartment facade (warm dark/light window grid)
        //   at the SAME above-horizon elevation -> fg_render=255, fg_bwd=255 (blocked from Skysphere!).
        std::vector<float> photo_h(3 * 128 * 128, 0.0f);
        for (int y = 0; y < 128; ++y) {
            for (int x = 0; x < 128; ++x) {
                const size_t idx = static_cast<size_t>(y) * 128u + static_cast<size_t>(x);
                if (y < 32) {
                    photo_h[0 * 128 * 128 + idx] = 0.84f;
                    photo_h[1 * 128 * 128 + idx] = 0.86f;
                    photo_h[2 * 128 * 128 + idx] = 0.90f;
                } else {
                    const bool dark = ((x / 2 + y / 2) % 2) == 0;
                    photo_h[0 * 128 * 128 + idx] = dark ? 0.28f : 0.56f;
                    photo_h[1 * 128 * 128 + idx] = dark ? 0.26f : 0.52f;
                    photo_h[2 * 128 * 128 + idx] = dark ? 0.22f : 0.44f;
                }
            }
        }
        Tensor photo = Tensor::from_vector(photo_h, {3, 128, 128}, Device::CUDA);

        Tensor fg_render, fg_bwd, behind_porous, solid_depth;
        ASSERT_TRUE(proj.project_solid_labels(
            *cam, 128, 128, {0.0f, -1.0f, 0.0f}, fg_render, fg_bwd, behind_porous, solid_depth, nullptr, 0, 0, photo));
        cudaDeviceSynchronize();

        const auto r_cpu = fg_render.cpu();
        const auto b_cpu = fg_bwd.cpu();
        const auto bytes = photo.mul(255.f).to(DataType::UInt8);
        auto labels = [&](const Tensor& rgb) {
            EXPECT_TRUE(proj.project_solid_labels(*cam, 128, 128, {0.f, -1.f, 0.f}, fg_render, fg_bwd,
                                                  behind_porous, solid_depth, nullptr, 0, 0, rgb));
            return std::pair{fg_render.cpu().to_vector_uint8(), fg_bwd.cpu().to_vector_uint8()};
        };
        EXPECT_EQ(labels(bytes), labels(bytes.to(DataType::Float32).mul_(1.f / 255.f)));
        // Smooth sky pixel at (64, 16) -> sky (0, 0).
        EXPECT_EQ(r_cpu.ptr<uint8_t>()[16 * 128 + 64], 0u);
        EXPECT_EQ(b_cpu.ptr<uint8_t>()[16 * 128 + 64], 0u);
        // Textured far apartment pixel above horizon at (64, 48) -> foreground (255, 255).
        EXPECT_EQ(r_cpu.ptr<uint8_t>()[48 * 128 + 64], 255u);
        EXPECT_EQ(b_cpu.ptr<uint8_t>()[48 * 128 + 64], 255u);
    }

    TEST(LidarFlatProfileTest, PorousCanopyDoesNotHiddenKillFarSplatBehindTrees) {
        // Build two structures at z = 3.0m:
        // - Left (x in [-1.0, -0.2]): dense planar SOLID wall (normal -Z).
        // - Right (x in [+0.2, +1.0]): 3D isotropic POROUS winter tree canopy (random normals, multi-depth volume).
        std::vector<float> pts, nrms;
        for (int iy = -12; iy <= 12; ++iy) {
            for (int ix = -10; ix <= 10; ++ix) {
                pts.push_back(-0.60f + static_cast<float>(ix) * 0.04f);
                pts.push_back(static_cast<float>(iy) * 0.04f);
                pts.push_back(3.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        for (int iz = 0; iz <= 6; ++iz) {
            for (int iy = -8; iy <= 8; ++iy) {
                for (int ix = -6; ix <= 6; ++ix) {
                    const float jx = static_cast<float>(((ix * 73 + iy * 19 + iz * 37) & 7) - 3) * 0.008f;
                    const float jy = static_cast<float>(((ix * 29 + iy * 83 + iz * 11) & 7) - 3) * 0.008f;
                    pts.push_back(0.60f + static_cast<float>(ix) * 0.07f + jx);
                    pts.push_back(static_cast<float>(iy) * 0.07f + jy);
                    pts.push_back(2.85f + static_cast<float>(iz) * 0.07f);
                    // Isotropic normals so solid field classifies the 3D volume as POROUS (not SOLID).
                    const float a = static_cast<float>((ix * 31 + iy * 17 + iz * 53) & 15) * 0.4f;
                    nrms.push_back(std::cos(a));
                    nrms.push_back(std::sin(a));
                    nrms.push_back(0.0f);
                }
            }
        }
        const size_t n = pts.size() / 3;
        LidarPriorProjector proj;
        ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA),
                                    Tensor::from_vector(nrms, {n, 3}, Device::CUDA)));

        std::vector<std::shared_ptr<Camera>> cams;
        for (int k = 0; k < 5; ++k) {
            cams.push_back(std::make_shared<Camera>(make_pinhole_camera(128, 128, 120.0f, 120.0f, 64.0f, 64.0f)));
        }
        ASSERT_GT(proj.set_camera_corridor(cams), 0u);
        ASSERT_GT(proj.build_solid_field(cams), 50u);

        // Two distant Zone-B splats at z = 25.0m:
        // 0: Behind SOLID wall at x = -5.0, z = 25.0 (projects onto x = -0.6 at z = 3.0) -> KILLED as hidden!
        // 1: Behind POROUS canopy at x = +5.0, z = 25.0 (projects onto x = +0.6 at z = 3.0) -> MUST SURVIVE!
        Tensor means = Tensor::from_vector({-5.0f, 0.0f, 25.0f, 5.0f, 0.0f, 25.0f}, {2, 3}, Device::CUDA);
        Tensor raw_op = Tensor::from_vector({2.0f, 2.0f}, {2, 1}, Device::CUDA);
        Tensor scales = Tensor::from_vector(
            {std::log(0.10f), std::log(0.10f), std::log(0.10f),
             std::log(0.10f), std::log(0.10f), std::log(0.10f)},
            {2, 3}, Device::CUDA);
        Tensor rots = Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 4}, Device::CUDA);
        Tensor frozen = Tensor::zeros_bool({2}, Device::CUDA);
        Tensor deleted = Tensor::zeros_bool({2}, Device::CUDA);

        (void)proj.enforce_support_shell(
            means, raw_op, scales, rots, frozen, deleted, false, nullptr, false, false, {}, 0.08f, {0.0f, -1.0f, 0.0f});
        (void)proj.sweep_freespace_floaters(
            cams, means, raw_op, frozen, deleted, 5, 128, 3, 16.0f, nullptr,
            &scales, &rots, {0.0f, -1.0f, 0.0f}, /*enable_virtual_raised=*/true);
        cudaDeviceSynchronize();

        const auto op = raw_op.cpu();
        EXPECT_LE(op.ptr<float>()[0], -9.5f);         // hidden behind solid wall -> killed
        EXPECT_NEAR(op.ptr<float>()[1], 2.0f, 1e-4f); // visible through bare porous trees -> survives!
    }

    TEST(LidarFlatProfileTest, IvyShadowNearZoneAdmitsWallBehindVolumetricFoliage) {
        // Volumetric porous ivy patch centered at (0, 0, 3.0) + thin 1D vertical iron bar at (1.5, 0, 3.0).
        std::vector<float> pts, nrms;
        for (int iz = 0; iz <= 4; ++iz) {
            for (int iy = -6; iy <= 6; ++iy) {
                for (int ix = -6; ix <= 6; ++ix) {
                    pts.push_back(static_cast<float>(ix) * 0.06f);
                    pts.push_back(static_cast<float>(iy) * 0.06f);
                    pts.push_back(2.85f + static_cast<float>(iz) * 0.06f);
                    const float a = static_cast<float>((ix * 31 + iy * 17 + iz * 53) & 15) * 0.4f;
                    nrms.push_back(std::cos(a));
                    nrms.push_back(std::sin(a));
                    nrms.push_back(0.0f);
                }
            }
        }
        // Thin 1D vertical iron bar at x = 1.5, z = 3.0 (should NOT trigger ivy-shadow admission).
        for (int iy = -20; iy <= 20; ++iy) {
            pts.push_back(1.5f);
            pts.push_back(static_cast<float>(iy) * 0.03f);
            pts.push_back(3.0f);
            nrms.push_back(0.0f);
            nrms.push_back(0.0f);
            nrms.push_back(-1.0f);
        }
        const size_t n = pts.size() / 3;
        LidarPriorProjector proj;
        ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA),
                                    Tensor::from_vector(nrms, {n, 3}, Device::CUDA)));

        auto cam = std::make_shared<Camera>(make_pinhole_camera(128, 128, 120.0f, 120.0f, 64.0f, 64.0f));
        ASSERT_GT(proj.set_camera_corridor(std::vector<std::shared_ptr<Camera>>{cam}), 0u);
        (void)proj.build_solid_field(std::vector<std::shared_ptr<Camera>>{cam});

        // 3 near-zone splats at z = 3.35m (26cm behind ivy front, outside 18cm fine shell):
        // 0: Behind volumetric ivy at (0.0, 0.0, 3.35) -> SURVIVES with tight scale cap, not lidar_core!
        // 1: Behind 1D iron bar at (1.5, 0.0, 3.35) -> KILLED (linear bars excluded)!
        // 2: Open air at (-1.5, 0.0, 3.35) -> KILLED!
        Tensor means = Tensor::from_vector(
            {0.0f, 0.0f, 3.35f,
             1.5f, 0.0f, 3.35f,
             -1.5f, 0.0f, 3.35f},
            {3, 3}, Device::CUDA);
        Tensor raw_op = Tensor::from_vector({2.0f, 2.0f, 2.0f}, {3, 1}, Device::CUDA);
        Tensor scales = Tensor::from_vector(
            {std::log(0.20f), std::log(0.20f), std::log(0.20f),
             std::log(0.05f), std::log(0.05f), std::log(0.05f),
             std::log(0.05f), std::log(0.05f), std::log(0.05f)},
            {3, 3}, Device::CUDA);
        Tensor rots = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f},
            {3, 4}, Device::CUDA);
        Tensor frozen = Tensor::zeros_bool({3}, Device::CUDA);
        Tensor deleted = Tensor::zeros_bool({3}, Device::CUDA);

        const size_t killed = proj.enforce_support_shell(
            means, raw_op, scales, rots, frozen, deleted, /*allow_distant_sky=*/false, nullptr,
            /*project_surface=*/true, /*readback_count=*/true, {}, 0.08f, {0.0f, -1.0f, 0.0f});
        cudaDeviceSynchronize();

        EXPECT_EQ(killed, 2u);
        const auto op = raw_op.cpu();
        const auto sc = scales.cpu();
        const auto core = proj.lidar_core_mask().cpu();
        EXPECT_NEAR(op.ptr<float>()[0], 2.0f, 1e-4f);    // ivy-shadowed stone wall survives!
        EXPECT_FALSE(core.ptr<bool>()[0]);               // NOT promoted to lidar_core
        EXPECT_LE(std::exp(sc.ptr<float>()[0]), 0.065f); // tightly scale-capped
        EXPECT_LE(op.ptr<float>()[1], -9.5f);            // behind 1D bar -> killed
        EXPECT_LE(op.ptr<float>()[2], -9.5f);            // open air -> killed
    }

    TEST(LidarFlatProfileTest, ForegroundSealMaskClassifiesSolidDepthSealedFgOpenSkyAndSilhouettes) {
        constexpr int W = 32, H = 32;
        // Partition the 32x32 image into 4 regions:
        // - Top-left (y<16, x<16): verified OPEN_SKY (fg_render=0, fg_bwd=0, solid_depth=0)
        // - Top-right (y<16, x>=16): porous-against-sky (fg_render=0, fg_bwd=255, solid_depth=0)
        // - Bottom-left (y>=16, x<16): measured SOLID interior (fg_render=255, fg_bwd=255, solid_depth=4.5m)
        // - Bottom-right (y>=16, x>=16): depth-less foreground (fg_render=255, fg_bwd=255, solid_depth=0)
        std::vector<float> sd_h(static_cast<size_t>(H * W), 0.0f);
        std::vector<uint8_t> fgr_h(static_cast<size_t>(H * W), 0u);
        std::vector<uint8_t> fgb_h(static_cast<size_t>(H * W), 0u);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t idx = static_cast<size_t>(y * W + x);
                if (y < 16 && x >= 16) {
                    fgb_h[idx] = 255u;
                } else if (y >= 16 && x < 16) {
                    sd_h[idx] = 4.5f;
                    fgr_h[idx] = 255u;
                    fgb_h[idx] = 255u;
                } else if (y >= 16 && x >= 16) {
                    fgr_h[idx] = 255u;
                    fgb_h[idx] = 255u;
                }
            }
        }
        const Tensor sd = Tensor::from_vector(sd_h, {static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
        const Tensor fgr = make_u8_cuda_tensor(fgr_h, {static_cast<size_t>(H), static_cast<size_t>(W)});
        const Tensor fgb = make_u8_cuda_tensor(fgb_h, {static_cast<size_t>(H), static_cast<size_t>(W)});

        Tensor out_seal, out_depth;
        LidarPriorProjector::build_foreground_seal_mask(sd, fgr, fgb, out_seal, out_depth);
        cudaDeviceSynchronize();

        const auto seal_h = out_seal.cpu();
        const auto depth_h = out_depth.cpu().to_vector();

        // 1) Interior OPEN_SKY (6, 6): unsealed (0) and tagged -2.0f for OPEN_SKY carving.
        EXPECT_EQ(seal_h.ptr<uint8_t>()[6 * W + 6], 0u);
        EXPECT_FLOAT_EQ(depth_h[6 * W + 6], -2.0f);

        // 2) Sky silhouette boundary (15, 6): adjacent to FG -> neutral (0, 0.0f), never carved!
        EXPECT_EQ(seal_h.ptr<uint8_t>()[15 * W + 6], 0u);
        EXPECT_FLOAT_EQ(depth_h[15 * W + 6], 0.0f);

        // 3) Porous-against-sky interior (6, 24): unsealed (0) and neutral (0.0f).
        EXPECT_EQ(seal_h.ptr<uint8_t>()[6 * W + 24], 0u);
        EXPECT_FLOAT_EQ(depth_h[6 * W + 24], 0.0f);

        // 4) Measured SOLID interior (24, 6): sealed (255) and keeps positive depth 4.5m.
        EXPECT_EQ(seal_h.ptr<uint8_t>()[24 * W + 6], 255u);
        EXPECT_FLOAT_EQ(depth_h[24 * W + 6], 4.5f);

        // 5) Eroded depth-less FG interior (24, 24): sealed (255) and tagged -1.0f.
        EXPECT_EQ(seal_h.ptr<uint8_t>()[24 * W + 24], 255u);
        EXPECT_FLOAT_EQ(depth_h[24 * W + 24], -1.0f);
    }

    TEST(LidarFlatProfileTest, LidarMonoDepthFusionPreservesLidarFillsBlindSpotsAndGatesEdgesAndSky) {
        constexpr int H = 64;
        constexpr int W = 64;
        std::vector<float> lidar_h(H * W, 0.0f);
        std::vector<float> mono_h(H * W, 0.0f);

        for (int y = 16; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const float t = 0.15f + 0.70f * static_cast<float>(y - 16) / static_cast<float>(H - 16);
                mono_h[y * W + x] = t;
                if (x < 32) {
                    // LiDAR-covered left half: exact linear mapping d = 2.0 + 18.0 * t
                    lidar_h[y * W + x] = 2.0f + 18.0f * t;
                }
            }
        }
        // Inject a sharp depth discontinuity step inside the right blind-spot half around x = 48.
        for (int y = 24; y < 56; ++y) {
            for (int x = 48; x < 56; ++x) {
                mono_h[y * W + x] = 0.90f;
            }
        }

        const Tensor lidar_d = Tensor::from_vector(lidar_h, {static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
        const Tensor mono_d = Tensor::from_vector(mono_h, {static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);

        const LidarMonoDepthFusionConfig cfg{};
        const auto anchor = fit_lidar_mono_depth_anchor(lidar_d, mono_d, cfg);
        ASSERT_TRUE(anchor.valid);
        EXPECT_GT(std::fabs(anchor.corr), 0.99f);
        EXPECT_GE(anchor.samples, cfg.min_anchor_inliers);

        Tensor fused_d, fused_w;
        fuse_lidar_mono_depth(lidar_d, mono_d, nullptr, anchor, fused_d, fused_w, cfg);
        cudaDeviceSynchronize();

        const auto fd = fused_d.cpu().to_vector();
        const auto fw = fused_w.cpu().to_vector();

        // 1) Sky stays unsupervised (0, 0).
        EXPECT_FLOAT_EQ(fd[8 * W + 40], 0.0f);
        EXPECT_FLOAT_EQ(fw[8 * W + 40], 0.0f);

        // 2) LiDAR-covered pixel keeps exact LiDAR depth at full weight 1.0.
        EXPECT_FLOAT_EQ(fd[40 * W + 16], lidar_h[40 * W + 16]);
        EXPECT_FLOAT_EQ(fw[40 * W + 16], 1.0f);

        // 3) Smooth interior blind-spot pixel (40, 40) gets calibrated metric depth & downweighted confidence.
        const float expected_d = 2.0f + 18.0f * mono_h[40 * W + 40];
        EXPECT_NEAR(fd[40 * W + 40], expected_d, 0.05f);
        EXPECT_GT(fw[40 * W + 40], 0.05f);
        EXPECT_LE(fw[40 * W + 40], cfg.mono_weight_scale + 1e-5f);

        // 4) Sky-border pixel within sky_erode_radius=2 (y=17, x=40) is rejected.
        EXPECT_FLOAT_EQ(fd[17 * W + 40], 0.0f);
        EXPECT_FLOAT_EQ(fw[17 * W + 40], 0.0f);

        // 5) Depth-discontinuity edge pixel (y=40, x=48) is rejected.
        EXPECT_FLOAT_EQ(fd[40 * W + 48], 0.0f);
        EXPECT_FLOAT_EQ(fw[40 * W + 48], 0.0f);
    }

    TEST(LidarFlatProfileTest, LidarMonoNormalFusionPreservesLidarFillsBlindSpotsAndChecksAlignment) {
        constexpr int H = 32;
        constexpr int W = 32;
        constexpr size_t N = H * W;
        std::vector<float> lidar_n(3 * N, 0.0f);
        std::vector<float> mono_n(3 * N, 0.0f);
        std::vector<float> flipped_n(3 * N, 0.0f);
        std::vector<float> mono_d(N, 0.5f);

        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t idx = static_cast<size_t>(y) * W + x;
                if (y < 6) {
                    mono_d[idx] = 0.0f; // sky
                    continue;
                }
                if (x < 16) {
                    // LiDAR planar normal = (0, 0, -1), mono normal slightly tilted.
                    lidar_n[2 * N + idx] = -1.0f;
                    mono_n[0 * N + idx] = 0.1f;
                    mono_n[2 * N + idx] = -0.995f;
                    flipped_n[2 * N + idx] = 1.0f;
                } else {
                    // LiDAR non-planar (0,0,0), mono normal = (0.6, 0, -0.8).
                    mono_n[0 * N + idx] = 0.6f;
                    mono_n[2 * N + idx] = -0.8f;
                }
            }
        }
        // Depth edge at x = 24.
        for (int y = 10; y < 28; ++y) {
            mono_d[y * W + 24] = 0.9f;
        }

        const Tensor ln = Tensor::from_vector(lidar_n, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
        const Tensor mn = Tensor::from_vector(mono_n, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
        const Tensor fn = Tensor::from_vector(flipped_n, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
        const Tensor md = Tensor::from_vector(mono_d, {static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);

        const auto [cos_ok, count_ok] = measure_lidar_mono_normal_alignment(ln, mn);
        EXPECT_GT(count_ok, 100);
        EXPECT_GT(cos_ok, 0.95f);

        const auto [cos_bad, count_bad] = measure_lidar_mono_normal_alignment(ln, fn);
        EXPECT_GT(count_bad, 100);
        EXPECT_LT(cos_bad, -0.95f);

        const LidarMonoNormalFusionConfig cfg{};
        Tensor fused_n, fused_w;
        fuse_lidar_mono_normals(ln, mn, md, nullptr, fused_n, fused_w, cfg);
        cudaDeviceSynchronize();

        const auto out_n = fused_n.cpu().to_vector();
        const auto out_w = fused_w.cpu().to_vector();

        // LiDAR pixel keeps exact LiDAR normal (0, 0, -1) at weight 1.0.
        const size_t idx_lidar = 16 * W + 8;
        EXPECT_FLOAT_EQ(out_n[0 * N + idx_lidar], 0.0f);
        EXPECT_FLOAT_EQ(out_n[2 * N + idx_lidar], -1.0f);
        EXPECT_FLOAT_EQ(out_w[idx_lidar], 1.0f);

        // Smooth blind-spot pixel (16, 20) gets unit mono normal at mono_weight_scale.
        const size_t idx_blind = 16 * W + 20;
        EXPECT_NEAR(out_n[0 * N + idx_blind], 0.6f, 1e-4f);
        EXPECT_NEAR(out_n[2 * N + idx_blind], -0.8f, 1e-4f);
        EXPECT_FLOAT_EQ(out_w[idx_blind], cfg.mono_weight_scale);

        // Depth-edge pixel (16, 24) and sky pixel (2, 20) are masked out.
        EXPECT_FLOAT_EQ(out_w[16 * W + 24], 0.0f);
        EXPECT_FLOAT_EQ(out_w[2 * W + 20], 0.0f);
    }

    TEST(LidarFlatProfileTest, LidarMonoFusionMasksIgnoreRegionsAndErodesMonoHalosWhileKeepingLidar) {
        constexpr int H = 96;
        constexpr int W = 96;
        constexpr size_t N = H * W;
        std::vector<float> lidar_h(N, 0.0f);
        std::vector<float> mono_h(N, 0.0f);
        std::vector<float> weight_h(N, 1.0f);

        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t idx = static_cast<size_t>(y) * W + x;
                const float t = 0.20f + 0.60f * static_cast<float>(y) / static_cast<float>(H);
                mono_h[idx] = t;
                if (x < 48) {
                    lidar_h[idx] = 2.0f + 15.0f * t;
                }
            }
        }
        // Simulate a masked close foreground distractor (e.g. operator hand) in [64..95, 64..95]
        // plus corrupt near-depth monocular bleed inside the masked region AND on a LiDAR-overlapping
        // masked strip [20..44, 64..95].
        for (int y = 64; y < H; ++y) {
            for (int x = 20; x < W; ++x) {
                weight_h[y * W + x] = 0.0f;
                mono_h[y * W + x] = 0.02f; // severe near-depth outlier if unmasked!
            }
        }

        const Tensor lidar_d = Tensor::from_vector(lidar_h, {static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
        const Tensor mono_d = Tensor::from_vector(mono_h, {static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
        const Tensor base_w = Tensor::from_vector(weight_h, {static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);

        LidarMonoDepthFusionConfig cfg{};
        cfg.mask_erode_radius = 12;
        const auto anchor = fit_lidar_mono_depth_anchor(lidar_d, mono_d, cfg, nullptr, base_w.ptr<float>());
        ASSERT_TRUE(anchor.valid);
        EXPECT_GT(std::fabs(anchor.corr), 0.99f);

        Tensor fused_d, fused_w;
        fuse_lidar_mono_depth(lidar_d, mono_d, base_w.ptr<float>(), anchor, fused_d, fused_w, cfg);
        cudaDeviceSynchronize();
        const auto fd = fused_d.cpu().to_vector();
        const auto fw = fused_w.cpu().to_vector();

        // 1) Masked pixels get zero weight (even where LiDAR is present!).
        EXPECT_FLOAT_EQ(fw[80 * W + 30], 0.0f);
        EXPECT_FLOAT_EQ(fw[80 * W + 80], 0.0f);

        // 2) Unmasked monocular blind-spot pixel inside the 12px halo band (y=58, x=75, 6px above mask)
        //    is suppressed so receptive-field halos cannot bleed into adjacent ground.
        EXPECT_FLOAT_EQ(fw[58 * W + 75], 0.0f);

        // 3) Unmasked LiDAR pixel right next to the mask (y=62, x=30, 2px above mask) KEEPS exact
        //    LiDAR depth at full weight 1.0 (only monocular fallback is eroded!).
        EXPECT_FLOAT_EQ(fd[62 * W + 30], lidar_h[62 * W + 30]);
        EXPECT_FLOAT_EQ(fw[62 * W + 30], 1.0f);

        // 4) Unmasked monocular blind-spot pixel far from mask (y=20, x=75) keeps calibrated depth.
        EXPECT_GT(fw[20 * W + 75], 0.05f);
        EXPECT_NEAR(fd[20 * W + 75], 2.0f + 15.0f * mono_h[20 * W + 75], 0.08f);
    }

    TEST(LidarFlatProfileTest, RefineSkyBwdMaskWithMonoDepthMarksInteriorDistantWallNotSkyBorder) {
        constexpr int H = 32;
        constexpr int W = 32;
        std::vector<float> mono_d(H * W, 0.0f);
        std::vector<uint8_t> fg_bwd(H * W, 0u);
        // Bottom half (y >= 16) is a distant building with valid mono_depth > 0.
        for (int y = 16; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                mono_d[y * W + x] = 0.8f;
            }
        }
        const Tensor md = Tensor::from_vector(mono_d, {static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
        Tensor mask = make_u8_cuda_tensor(fg_bwd, {static_cast<size_t>(H), static_cast<size_t>(W)});

        refine_sky_bwd_mask_with_mono_depth(md, mask, /*erode_radius=*/2);
        cudaDeviceSynchronize();

        const auto out = mask.cpu();
        const uint8_t* p = out.ptr<uint8_t>();
        EXPECT_EQ(p[8 * W + 16], 0u);    // true open sky stays 0
        EXPECT_EQ(p[16 * W + 16], 0u);   // border row within erode_radius=2 stays 0
        EXPECT_EQ(p[17 * W + 16], 0u);   // border row within erode_radius=2 stays 0
        EXPECT_EQ(p[20 * W + 16], 255u); // interior distant wall becomes foreground (255)
    }

    TEST(LidarFlatProfileTest, WaterDropoutSurvivesAndFloaterOnlyModePreservesMrnfFreedomWhileKillingFloaters) {
        // Planar vertical wall at z = 4.0m (facing camera at origin, normal (0, 0, -1), up = (0, -1, 0)).
        // Open canal water sits at (x = 0, y = +1.5m [below camera], z = 2.5m) with ZERO LiDAR hits.
        std::vector<float> pts;
        std::vector<float> nrms;
        for (int iy = -20; iy <= 20; ++iy) {
            for (int ix = -20; ix <= 20; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.08f);
                pts.push_back(static_cast<float>(iy) * 0.08f);
                pts.push_back(4.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        const size_t n_pts = pts.size() / 3;
        const Tensor pc = Tensor::from_vector(pts, {n_pts, 3}, Device::CUDA);
        const Tensor pn = Tensor::from_vector(nrms, {n_pts, 3}, Device::CUDA);

        LidarPriorProjector proj;
        ASSERT_TRUE(proj.initialize(pc, pn));
        auto cam = std::make_shared<Camera>(make_pinhole_camera(128, 128, 120.0f, 120.0f, 64.0f, 64.0f));
        std::vector<std::shared_ptr<Camera>> cams = {cam};
        ASSERT_EQ(proj.set_camera_corridor(cams, 0.70f, 0.80f, 0.25f, 0.10f), 1u);

        // 5 test splats:
        // 0: Open-water splat below camera (0, +1.5, 2.5) -> el_sin = -0.51, d = 2.91m, NO LiDAR voxels!
        // 1: Camera-corridor floater (0, 0, 0.25) -> inside camera bubble!
        // 2: Front-of-wall puff (0, 0, 3.70) -> 30cm strictly in front of planar wall at z=4.0!
        // 3: Wall splat shifted 2.5cm by SLAM drift (0, 0, 3.975) with 3D isotropic scale (0.04, 0.04, 0.04)
        // 4: Unmeasured glass/overhang at eye level (2.5, 0.0, 3.0) -> outside wall voxels
        const std::vector<float> init_means = {
            0.0f, 1.5f, 2.5f,
            0.0f, 0.0f, 0.25f,
            0.0f, 0.0f, 3.70f,
            0.0f, 0.0f, 3.975f,
            2.5f, 0.0f, 3.0f};
        const std::vector<float> init_op(5, 2.0f);
        const std::vector<float> init_sc = {
            std::log(0.06f), std::log(0.06f), std::log(0.02f),
            std::log(0.03f), std::log(0.03f), std::log(0.03f),
            std::log(0.04f), std::log(0.04f), std::log(0.04f),
            std::log(0.04f), std::log(0.04f), std::log(0.04f),
            std::log(0.05f), std::log(0.05f), std::log(0.03f)};
        std::vector<float> init_rot(5 * 4, 0.0f);
        for (int k = 0; k < 5; ++k)
            init_rot[k * 4 + 0] = 1.0f;

        // Phase 1 (floater_only_mode = false): open water MUST survive even with zero LiDAR voxels!
        {
            Tensor m = Tensor::from_vector(init_means, {5, 3}, Device::CUDA);
            Tensor op = Tensor::from_vector(init_op, {5, 1}, Device::CUDA);
            Tensor sc = Tensor::from_vector(init_sc, {5, 3}, Device::CUDA);
            Tensor rt = Tensor::from_vector(init_rot, {5, 4}, Device::CUDA);
            Tensor fr = Tensor::zeros_bool({5}, Device::CUDA);
            Tensor dl = Tensor::zeros_bool({5}, Device::CUDA);
            (void)proj.enforce_support_shell(
                m, op, sc, rt, fr, dl, false, nullptr, true, true, {}, 0.08f, {0.0f, -1.0f, 0.0f}, false);
            cudaDeviceSynchronize();
            const auto op_h = op.cpu().to_vector();
            EXPECT_GT(op_h[0], 1.5f);  // Open canal water SURVIVES Phase 1!
            EXPECT_LE(op_h[1], -9.5f); // Camera-corridor floater KILLED
            EXPECT_LE(op_h[2], -9.5f); // Front-of-wall puff KILLED
            EXPECT_GT(op_h[3], 1.5f);  // Wall splat survives
        }

        // Phase 2 (floater_only_mode = true): water, unmeasured glass, and 3D wall splat keep FULL freedom
        // (zero position/scale/flatness clamping), while camera-corridor & front-of-wall puffs are STILL KILLED!
        {
            Tensor m = Tensor::from_vector(init_means, {5, 3}, Device::CUDA);
            Tensor op = Tensor::from_vector(init_op, {5, 1}, Device::CUDA);
            Tensor sc = Tensor::from_vector(init_sc, {5, 3}, Device::CUDA);
            Tensor rt = Tensor::from_vector(init_rot, {5, 4}, Device::CUDA);
            Tensor fr = Tensor::zeros_bool({5}, Device::CUDA);
            Tensor dl = Tensor::zeros_bool({5}, Device::CUDA);
            const size_t killed = proj.enforce_support_shell(
                m, op, sc, rt, fr, dl, false, nullptr, false, true, {}, 0.0f, {0.0f, -1.0f, 0.0f}, true);
            cudaDeviceSynchronize();
            EXPECT_EQ(killed, 2u);
            const auto op_h = op.cpu().to_vector();
            const auto m_h = m.cpu().to_vector();
            const auto sc_h = sc.cpu().to_vector();
            const auto flat_h = proj.flat_class_mask().cpu();
            EXPECT_GT(op_h[0], 1.5f);  // Open canal water survives
            EXPECT_LE(op_h[1], -9.5f); // Camera-corridor floater KILLED
            EXPECT_LE(op_h[2], -9.5f); // 30cm front-of-wall puff KILLED
            EXPECT_GT(op_h[3], 1.5f);  // Wall splat survives
            EXPECT_GT(op_h[4], 1.5f);  // Unmeasured glass/overhang survives in Phase 2!
            // Wall splat position & 3D scale are NOT clamped in Phase 2, and flat_class_mask is released,
            // while planar_surfel_mask stays TRUE on verified planar LiDAR surfels (row 3) and FALSE on
            // non-planar / unmeasured rows (rows 0, 4) so the wafer floor keeps skipping planar walls.
            EXPECT_NEAR(m_h[3 * 3 + 2], 3.975f, 1e-6f);
            EXPECT_NEAR(std::exp(sc_h[3 * 3 + 2]), 0.04f, 1e-5f);
            EXPECT_FALSE(flat_h.ptr<bool>()[3]);
            const auto planar_h = proj.planar_surfel_mask().cpu();
            ASSERT_EQ(planar_h.numel(), 5u);
            EXPECT_FALSE(planar_h.ptr<bool>()[0]);
            EXPECT_FALSE(planar_h.ptr<bool>()[1]);
            EXPECT_FALSE(planar_h.ptr<bool>()[2]);
            EXPECT_TRUE(planar_h.ptr<bool>()[3]);
            EXPECT_FALSE(planar_h.ptr<bool>()[4]);

            // Applying the 0.08 wafer floor with planar_surfel_mask in Phase 2 floors non-planar
            // rows (0, 4) while keeping the flat planar LiDAR wall surfel (row 3 at 0.03) untouched.
            const std::vector<float> wafer_sc = {
                std::log(0.10f), std::log(0.10f), std::log(1e-10f), // 0: non-planar water wafer -> floored to 0.008
                std::log(0.10f), std::log(0.10f), std::log(1e-10f), // 1: killed
                std::log(0.10f), std::log(0.10f), std::log(1e-10f), // 2: killed
                std::log(0.10f), std::log(0.10f), std::log(0.003f), // 3: planar wall surfel (0.03) -> preserved!
                std::log(0.10f), std::log(0.10f), std::log(1e-10f), // 4: unmeasured overhang wafer -> floored to 0.008
            };
            Tensor wsc = Tensor::from_vector(wafer_sc, {5, 3}, Device::CUDA);
            kernels::launch_enforce_elongation_scales(
                wsc.ptr<float>(), fr.ptr<bool>(), 5, dl.ptr<bool>(), 5, 5, 5.0f,
                nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                0.08f, proj.planar_surfel_mask().ptr<bool>(), proj.planar_surfel_mask().numel());
            cudaDeviceSynchronize();
            const auto wsc_h = wsc.cpu().to_vector();
            EXPECT_NEAR(std::exp(wsc_h[0 * 3 + 2]), 0.008f, 1e-6f);
            EXPECT_FLOAT_EQ(wsc_h[3 * 3 + 2], wafer_sc[3 * 3 + 2]);
            EXPECT_NEAR(std::exp(wsc_h[4 * 3 + 2]), 0.008f, 1e-6f);

            // Verify for_each_splat_mask visits planar_surfel_mask_ when row count matches and skips otherwise.
            size_t visited_match = 0;
            bool saw_planar = false;
            proj.for_each_splat_mask(
                [&](Tensor& mask) {
                    ++visited_match;
                    if (mask.data_ptr() == proj.planar_surfel_mask().data_ptr()) {
                        saw_planar = true;
                    }
                },
                5u);
            EXPECT_GE(visited_match, 6u);
            EXPECT_TRUE(saw_planar);
            size_t visited_mismatch = 0;
            proj.for_each_splat_mask([&](Tensor&) { ++visited_mismatch; }, 4u);
            EXPECT_EQ(visited_mismatch, 0u);
        }
    }

    TEST(ElongationCapTest, ClampsOnlyLongestAxisPreservesMidAndMinAndCommutesWithFlatness) {
        // 8 rows covering: all 3 max_ax permutations, normal splat, pancake surfel,
        // frozen needle, deleted needle, and NaN row.
        const float R = 4.5f;
        const float logR = std::log(R);
        const std::vector<float> init_sc = {
            std::log(0.20f), std::log(0.02f), std::log(0.002f),                        // 0: max_ax=0 (10:1 -> clamp to 4.5:1)
            std::log(0.01f), std::log(0.30f), std::log(0.02f),                         // 1: max_ax=1 (15:1 -> clamp to 4.5:1)
            std::log(0.005f), std::log(0.02f), std::log(0.40f),                        // 2: max_ax=2 (20:1 -> clamp to 4.5:1)
            std::log(0.06f), std::log(0.02f), std::log(0.005f),                        // 3: normal 3:1 -> untouched
            std::log(0.10f), std::log(0.10f), std::log(0.005f),                        // 4: flat disc 1:1 -> untouched
            std::log(0.50f), std::log(0.02f), std::log(0.02f),                         // 5: frozen 25:1 -> untouched
            std::log(0.50f), std::log(0.02f), std::log(0.02f),                         // 6: deleted 25:1 -> untouched
            std::numeric_limits<float>::quiet_NaN(), std::log(0.02f), std::log(0.02f), // 7: non-finite -> skipped
        };
        const std::vector<uint8_t> frozen_u8 = {0, 0, 0, 0, 0, 1, 0, 0};
        const std::vector<uint8_t> deleted_u8 = {0, 0, 0, 0, 0, 0, 1, 0};
        Tensor frozen = Tensor::empty({8}, Device::CPU, DataType::Bool);
        Tensor deleted = Tensor::empty({8}, Device::CPU, DataType::Bool);
        for (size_t i = 0; i < 8; ++i) {
            frozen.ptr<bool>()[i] = (frozen_u8[i] != 0);
            deleted.ptr<bool>()[i] = (deleted_u8[i] != 0);
        }
        frozen = frozen.cuda();
        deleted = deleted.cuda();

        Tensor sc = Tensor::from_vector(init_sc, {8, 3}, Device::CUDA);
        kernels::launch_enforce_elongation_scales(
            sc.ptr<float>(), frozen.ptr<bool>(), 8, deleted.ptr<bool>(), 8, 8, R);
        cudaDeviceSynchronize();

        const auto out = sc.cpu().to_vector();
        // Row 0: only axis 0 clamped; mid (axis 1) and min (axis 2) bit-exact untouched.
        EXPECT_NEAR(out[0], std::log(0.02f) + logR, 1e-6f);
        EXPECT_FLOAT_EQ(out[1], init_sc[1]);
        EXPECT_FLOAT_EQ(out[2], init_sc[2]);
        // Row 1: only axis 1 clamped; min (axis 0) and mid (axis 2) bit-exact untouched.
        EXPECT_FLOAT_EQ(out[3], init_sc[3]);
        EXPECT_NEAR(out[4], std::log(0.02f) + logR, 1e-6f);
        EXPECT_FLOAT_EQ(out[5], init_sc[5]);
        // Row 2: only axis 2 clamped; min (axis 0) and mid (axis 1) bit-exact untouched.
        EXPECT_FLOAT_EQ(out[6], init_sc[6]);
        EXPECT_FLOAT_EQ(out[7], init_sc[7]);
        EXPECT_NEAR(out[8], std::log(0.02f) + logR, 1e-6f);
        // Row 3 (normal 3:1), Row 4 (flat disc), Row 5 (frozen), Row 6 (deleted): bit-exact untouched.
        for (size_t k = 9; k < 21; ++k) {
            EXPECT_FLOAT_EQ(out[k], init_sc[k]) << "index " << k;
        }
        // Row 7: NaN preserved safely without corrupting neighbors.
        EXPECT_TRUE(std::isnan(out[21]));
        EXPECT_FLOAT_EQ(out[22], init_sc[22]);
        EXPECT_FLOAT_EQ(out[23], init_sc[23]);

        // Disabled / invalid ratio values must be exact no-ops.
        for (const float invalid_r : {0.0f, 1.0f, -3.0f, std::numeric_limits<float>::quiet_NaN()}) {
            Tensor sc_noop = Tensor::from_vector(init_sc, {8, 3}, Device::CUDA);
            kernels::launch_enforce_elongation_scales(sc_noop.ptr<float>(), nullptr, 0, nullptr, 0, 8, invalid_r);
            cudaDeviceSynchronize();
            const auto noop_out = sc_noop.cpu().to_vector();
            for (size_t k = 0; k < 21; ++k) {
                EXPECT_FLOAT_EQ(noop_out[k], init_sc[k]);
            }
        }

        // Orthogonality / commutativity with enforce_flat_scales:
        // flat -> elong and elong -> flat must produce identical scales.
        const std::vector<float> flat_and_needle = {
            std::log(0.30f), std::log(0.05f), std::log(0.04f), // needle + thick normal
            std::log(0.04f), std::log(0.40f), std::log(0.05f), // permuted axes
        };
        Tensor sc_fe = Tensor::from_vector(flat_and_needle, {2, 3}, Device::CUDA);
        Tensor sc_ef = Tensor::from_vector(flat_and_needle, {2, 3}, Device::CUDA);
        constexpr float kFlat = 0.08f;
        constexpr float kMinLog = -6.5022902f;
        cuda::enforce_flat_scales(sc_fe, {}, kFlat, kMinLog);
        kernels::launch_enforce_elongation_scales(
            sc_fe.ptr<float>(), nullptr, 0, nullptr, 0, 2, R, nullptr, nullptr, nullptr, sc_fe.stream());
        kernels::launch_enforce_elongation_scales(
            sc_ef.ptr<float>(), nullptr, 0, nullptr, 0, 2, R, nullptr, nullptr, nullptr, sc_ef.stream());
        cuda::enforce_flat_scales(sc_ef, {}, kFlat, kMinLog);
        cudaDeviceSynchronize();
        const auto v_fe = sc_fe.cpu().to_vector();
        const auto v_ef = sc_ef.cpu().to_vector();
        for (size_t k = 0; k < 6; ++k) {
            EXPECT_NEAR(v_fe[k], v_ef[k], 1e-6f) << "commutativity mismatch at " << k;
        }
    }

    TEST(ElongationCapTest, ClampsOutwardAdamMomentsJoint16ZeroExactReboundAndFp32) {
        // Test 300 rows (spans block 0 [0..255] and partial tail block 1 [256..299]):
        // - Row 0 (block 0): needle on axis 0 with negative m[0] (outward) -> clamped to m[0]=0, v[0] kept, m[1..2] kept.
        // - Row 1 (block 0): needle on axis 1 with positive m[1] (inward)  -> m[1] preserved (>0).
        // - Row 2 (block 0): normal 2:1 splat with negative m              -> completely untouched.
        // - Row 3 (block 0): frozen needle on axis 0 with negative m[0]    -> scale & moments untouched.
        // - Row 4 (block 0): deleted needle on axis 0 with negative m[0]   -> scale & moments untouched.
        // - Row 5 (block 0): crop-frozen skip_mask needle with negative m  -> scale & moments untouched.
        // - Row 299 (tail block 1): needle on axis 2 with negative m[2]    -> clamped to m[2]>=0 safely without OOB.
        constexpr size_t N = 300;
        constexpr size_t kBlocks = (N + joint_adam::kBlockSize - 1) / joint_adam::kBlockSize;
        constexpr float R = 4.0f;

        std::vector<float> init_sc(N * 3, std::log(0.02f));
        init_sc[0 * 3 + 0] = std::log(0.30f);   // row 0: max_ax = 0
        init_sc[1 * 3 + 1] = std::log(0.30f);   // row 1: max_ax = 1
        init_sc[2 * 3 + 0] = std::log(0.04f);   // row 2: 2:1 normal
        init_sc[3 * 3 + 0] = std::log(0.30f);   // row 3: frozen needle
        init_sc[4 * 3 + 0] = std::log(0.30f);   // row 4: deleted needle
        init_sc[5 * 3 + 0] = std::log(0.30f);   // row 5: skip_mask needle (cropbox_lr_scale == 0)
        init_sc[299 * 3 + 2] = std::log(0.30f); // row 299 (tail): max_ax = 2

        Tensor frozen = Tensor::empty({N}, Device::CPU, DataType::Bool);
        Tensor deleted = Tensor::empty({N}, Device::CPU, DataType::Bool);
        Tensor skip = Tensor::empty({N}, Device::CPU, DataType::Bool);
        for (size_t i = 0; i < N; ++i) {
            frozen.ptr<bool>()[i] = (i == 3);
            deleted.ptr<bool>()[i] = (i == 4);
            skip.ptr<bool>()[i] = (i == 5);
        }
        frozen = frozen.cuda();
        deleted = deleted.cuda();
        skip = skip.cuda();

        std::vector<float> m_init(N * 3, 0.0f);
        std::vector<float> v_init(N * 3, 1e-4f);
        m_init[0 * 3 + 0] = -0.05f;
        m_init[0 * 3 + 1] = -0.03f;
        m_init[0 * 3 + 2] = 0.02f;
        m_init[1 * 3 + 1] = 0.04f; // positive (inward) -> must survive
        m_init[2 * 3 + 0] = -0.06f;
        m_init[3 * 3 + 0] = -0.08f;  // frozen -> must survive
        m_init[4 * 3 + 0] = -0.09f;  // deleted -> must survive
        m_init[5 * 3 + 0] = -0.085f; // skip_mask -> must survive
        m_init[299 * 3 + 2] = -0.07f;
        m_init[299 * 3 + 0] = -0.02f;

        // 1) Legacy FP32 exp_avg path
        {
            Tensor sc = Tensor::from_vector(init_sc, {N, 3}, Device::CUDA);
            Tensor fp32_m = Tensor::from_vector(m_init, {N, 3}, Device::CUDA);
            kernels::launch_enforce_elongation_scales(
                sc.ptr<float>(), frozen.ptr<bool>(), N, deleted.ptr<bool>(), N, N, R,
                nullptr, nullptr, fp32_m.ptr<float>(), nullptr, skip.ptr<bool>(), N);
            cudaDeviceSynchronize();
            const auto sc_out = sc.cpu().to_vector();
            const auto m_out = fp32_m.cpu().to_vector();
            EXPECT_FLOAT_EQ(m_out[0 * 3 + 0], 0.0f);
            EXPECT_FLOAT_EQ(m_out[0 * 3 + 1], -0.03f);
            EXPECT_FLOAT_EQ(m_out[0 * 3 + 2], 0.02f);
            EXPECT_FLOAT_EQ(m_out[1 * 3 + 1], 0.04f);
            EXPECT_FLOAT_EQ(m_out[2 * 3 + 0], -0.06f);
            EXPECT_FLOAT_EQ(m_out[3 * 3 + 0], -0.08f);
            EXPECT_FLOAT_EQ(m_out[4 * 3 + 0], -0.09f);
            EXPECT_FLOAT_EQ(m_out[5 * 3 + 0], -0.085f);
            EXPECT_FLOAT_EQ(sc_out[5 * 3 + 0], init_sc[5 * 3 + 0]);
            EXPECT_FLOAT_EQ(m_out[299 * 3 + 2], 0.0f);
            EXPECT_FLOAT_EQ(m_out[299 * 3 + 0], -0.02f);
        }

        // 2) Joint-16 path: test all 3 bound regimes:
        //    0 = FastGS zero-exact bounds (fast path, bit-exact untouched neighbors/axes/variance)
        //    1 = GUT tight bounds bracketing 0 with s_min > 0 (fast path, bit-exact untouched neighbors/axes/variance)
        //    2 = All-negative tight bounds excluding 0 (u_max < 0 -> zero-exact rebound path)
        for (const int mode : {0, 1, 2}) {
            SCOPED_TRACE("joint16_mode=" + std::to_string(mode));
            std::vector<float> m_case = m_init;
            if (mode == 2) {
                std::fill(m_case.begin(), m_case.end(), -0.02f);
                m_case[0 * 3 + 0] = -0.05f;
                m_case[0 * 3 + 1] = -0.03f;
                m_case[0 * 3 + 2] = -0.01f;
                m_case[1 * 3 + 1] = -0.015f; // clamped in all-negative mode too
                m_case[2 * 3 + 0] = -0.06f;
                m_case[3 * 3 + 0] = -0.08f;  // frozen -> survives
                m_case[4 * 3 + 0] = -0.09f;  // deleted -> survives
                m_case[5 * 3 + 0] = -0.085f; // skip_mask -> survives
                m_case[299 * 3 + 2] = -0.07f;
                m_case[299 * 3 + 0] = -0.025f;
            }
            std::vector<uint8_t> packed_h(N * 3 * 4, 0);
            std::vector<float> bounds_h(kBlocks * 4, 0.0f);
            for (size_t b = 0; b < kBlocks; ++b) {
                const size_t lo = b * joint_adam::kBlockSize;
                const size_t hi = std::min(N, lo + joint_adam::kBlockSize);
                using C16 = joint_adam::Codec<16>;
                float u_min = 1e30f, u_max = -1e30f, s_min = 1e30f, s_max = -1e30f;
                for (size_t i = lo; i < hi; ++i) {
                    for (int a = 0; a < 3; ++a) {
                        float u = 0.0f, ls = 0.0f;
                        C16::g1g2_to_us(m_case[i * 3 + a], v_init[i * 3 + a], u, ls);
                        u_min = std::min(u_min, u);
                        u_max = std::max(u_max, u);
                        s_min = std::min(s_min, ls);
                        s_max = std::max(s_max, ls);
                    }
                }
                if (mode == 0) {
                    const float max_u = std::max(std::max(std::fabs(u_min), std::fabs(u_max)), 1.0f);
                    const float u_lim = max_u * (32768.0f / 32767.0f);
                    bounds_h[b * 4 + 0] = -u_lim;
                    bounds_h[b * 4 + 1] = u_lim * (32767.0f / 32768.0f);
                    bounds_h[b * 4 + 2] = 0.0f;
                    bounds_h[b * 4 + 3] = std::max(s_max, 1.0f);
                } else {
                    bounds_h[b * 4 + 0] = u_min;
                    bounds_h[b * 4 + 1] = u_max;
                    bounds_h[b * 4 + 2] = s_min;
                    bounds_h[b * 4 + 3] = s_max;
                }
                const float inv_u = 1.0f / std::max(bounds_h[b * 4 + 1] - bounds_h[b * 4 + 0], joint_adam::kEps);
                const float inv_s = 1.0f / std::max(bounds_h[b * 4 + 3] - bounds_h[b * 4 + 2], joint_adam::kEps);
                auto* p16 = reinterpret_cast<uint16_t*>(packed_h.data());
                for (size_t i = lo; i < hi; ++i) {
                    for (int a = 0; a < 3; ++a) {
                        float u = 0.0f, ls = 0.0f;
                        C16::g1g2_to_us(m_case[i * 3 + a], v_init[i * 3 + a], u, ls);
                        const float uq = std::clamp(std::round(65535.0f * (u - bounds_h[b * 4 + 0]) * inv_u), 0.0f, 65535.0f);
                        const float sq = std::clamp(std::round(65535.0f * (ls - bounds_h[b * 4 + 2]) * inv_s), 0.0f, 65535.0f);
                        const size_t cell = i * 3 + a;
                        p16[cell * 2 + 0] = static_cast<uint16_t>(uq);
                        p16[cell * 2 + 1] = static_cast<uint16_t>(sq);
                    }
                }
            }
            if (mode == 1) {
                ASSERT_GT(bounds_h[2], 0.0f); // Tight s_min > 0 (not zero-exact), yet u_min <= 0 <= u_max!
            } else if (mode == 2) {
                ASSERT_LT(bounds_h[1], 0.0f); // Strictly negative u_max -> must rebound!
            }

            Tensor sc = Tensor::from_vector(init_sc, {N, 3}, Device::CUDA);
            Tensor packed = make_u8_cuda_tensor(packed_h, {packed_h.size()});
            Tensor bounds = Tensor::from_vector(bounds_h, {kBlocks, 4}, Device::CUDA);
            kernels::launch_enforce_elongation_scales(
                sc.ptr<float>(), frozen.ptr<bool>(), N, deleted.ptr<bool>(), N, N, R,
                packed.ptr<uint8_t>(), bounds.ptr<float>(), nullptr, nullptr, skip.ptr<bool>(), N);
            cudaDeviceSynchronize();

            const auto packed_out = packed.cpu();
            const auto bounds_out = bounds.cpu().to_vector();
            const auto* p16_in = reinterpret_cast<const uint16_t*>(packed_h.data());
            const auto* p16_out = reinterpret_cast<const uint16_t*>(packed_out.ptr<uint8_t>());

            // Repeating the clamp on already-clamped scales/moments must be bit-exact idempotent.
            Tensor sc_repeat = Tensor::from_vector(init_sc, {N, 3}, Device::CUDA);
            kernels::launch_enforce_elongation_scales(
                sc_repeat.ptr<float>(), frozen.ptr<bool>(), N, deleted.ptr<bool>(), N, N, R,
                packed.ptr<uint8_t>(), bounds.ptr<float>(), nullptr, nullptr, skip.ptr<bool>(), N);
            cudaDeviceSynchronize();
            const auto packed_repeat = packed.cpu();
            const auto bounds_repeat = bounds.cpu().to_vector();
            EXPECT_EQ(std::memcmp(packed_out.ptr<uint8_t>(), packed_repeat.ptr<uint8_t>(), packed_h.size()), 0);
            for (size_t k = 0; k < bounds_out.size(); ++k) {
                EXPECT_FLOAT_EQ(bounds_repeat[k], bounds_out[k]);
            }

            if (mode == 0 || mode == 1) {
                // Fast path MUST preserve block bounds and EVERY untouched 16-bit lane bit-for-bit!
                for (size_t k = 0; k < bounds_h.size(); ++k) {
                    EXPECT_FLOAT_EQ(bounds_out[k], bounds_h[k]) << "bounds drift at " << k;
                }
                for (size_t row = 0; row < N; ++row) {
                    for (int a = 0; a < 3; ++a) {
                        const size_t cell = row * 3 + a;
                        EXPECT_EQ(p16_out[cell * 2 + 1], p16_in[cell * 2 + 1]) << "variance drift at " << row << ":" << a;
                        const bool is_clamped_lane = (row == 0 && a == 0) || (row == 299 && a == 2);
                        if (!is_clamped_lane) {
                            EXPECT_EQ(p16_out[cell * 2 + 0], p16_in[cell * 2 + 0]) << "neighbor u drift at " << row << ":" << a;
                        }
                    }
                }
            } else {
                // Rebound path MUST expand bounds to include u=0 (zero-exact).
                EXPECT_GE(bounds_out[1], 0.0f);
                EXPECT_LE(bounds_out[0], 0.0f);
            }

            const auto decode_mv = [&](const size_t row, const int a) {
                const size_t b = row / joint_adam::kBlockSize;
                const float umin = bounds_out[b * 4 + 0];
                const float umax = bounds_out[b * 4 + 1];
                const float smin = bounds_out[b * 4 + 2];
                const float smax = bounds_out[b * 4 + 3];
                const size_t cell = row * 3 + a;
                const float u = umin + (umax - umin) * (static_cast<float>(p16_out[cell * 2 + 0]) / 65535.0f);
                const float ls = smin + (smax - smin) * (static_cast<float>(p16_out[cell * 2 + 1]) / 65535.0f);
                const float sg = joint_adam::kEps * std::expm1(ls);
                const float v = sg * sg;
                const float m = (v == 0.0f) ? 0.0f : u * (sg + joint_adam::kEps);
                return std::pair<float, float>{m, v};
            };

            const auto [m00, v00] = decode_mv(0, 0);
            const auto [m01, v01] = decode_mv(0, 1);
            const auto [m02, v02] = decode_mv(0, 2);
            const auto [m11, v11] = decode_mv(1, 1);
            const auto [m20, v20] = decode_mv(2, 0);
            const auto [m30, v30] = decode_mv(3, 0);
            const auto [m40, v40] = decode_mv(4, 0);
            const auto [m50, v50] = decode_mv(5, 0);
            const auto [m299_2, v299_2] = decode_mv(299, 2);
            const auto [m299_0, v299_0] = decode_mv(299, 0);

            // Clamped outward momentum must be strictly non-negative (>= 0) across all modes (including GUT tight bounds).
            EXPECT_GE(m00, 0.0f);
            EXPECT_NEAR(m00, 0.0f, 1e-4f);
            EXPECT_NEAR(v00, 1e-4f, 1e-6f);
            EXPECT_NEAR(m01, m_case[0 * 3 + 1], 2e-4f);
            EXPECT_NEAR(m02, m_case[0 * 3 + 2], 2e-4f);
            if (mode == 2) {
                EXPECT_GE(m11, 0.0f);
            }
            EXPECT_NEAR(m11, mode == 2 ? 0.0f : 0.04f, 2e-4f);
            EXPECT_NEAR(m20, -0.06f, 2e-4f);
            EXPECT_NEAR(m30, -0.08f, 2e-4f);
            EXPECT_NEAR(m40, -0.09f, 2e-4f);
            EXPECT_NEAR(m50, -0.085f, 2e-4f);
            EXPECT_GE(m299_2, 0.0f);
            EXPECT_NEAR(m299_2, 0.0f, 1e-4f);
            EXPECT_NEAR(v299_2, 1e-4f, 1e-6f);
            EXPECT_NEAR(m299_0, m_case[299 * 3 + 0], 2e-4f);
        }

        // 3) All-zero-bounds block with a clamped needle: must remain all-zero safely.
        {
            Tensor sc = Tensor::from_vector(init_sc, {N, 3}, Device::CUDA);
            Tensor packed = make_u8_cuda_tensor(std::vector<uint8_t>(N * 3 * 4, 0), {N * 3 * 4});
            Tensor bounds = Tensor::zeros({kBlocks, 4}, Device::CUDA);
            kernels::launch_enforce_elongation_scales(
                sc.ptr<float>(), nullptr, 0, nullptr, 0, N, R,
                packed.ptr<uint8_t>(), bounds.ptr<float>(), nullptr);
            cudaDeviceSynchronize();
            for (const float b : bounds.cpu().to_vector()) {
                EXPECT_FLOAT_EQ(b, 0.0f);
            }
        }

        // 4) Sub-kEpsDevice span bracketing zero (-1e-16, +1e-16): must rebound safely to non-negative u.
        {
            constexpr size_t M = 4;
            std::vector<float> sc_h = {
                std::log(0.30f),
                std::log(0.02f),
                std::log(0.02f),
                std::log(0.02f),
                std::log(0.02f),
                std::log(0.02f),
                std::log(0.02f),
                std::log(0.02f),
                std::log(0.02f),
                std::log(0.02f),
                std::log(0.02f),
                std::log(0.02f),
            };
            std::vector<uint8_t> pk_h(M * 3 * 4, 0);
            auto* p16 = reinterpret_cast<uint16_t*>(pk_h.data());
            // Set row 0 axis 0 to u_q = 0 (u = -1e-16 < 0) and non-zero variance (s_q = 65535 -> s_max = 10.0).
            p16[0 * 2 + 0] = 0;
            p16[0 * 2 + 1] = 65535;
            std::vector<float> bd_h = {-1e-16f, 1e-16f, 0.0f, 10.0f};
            Tensor sc = Tensor::from_vector(sc_h, {M, 3}, Device::CUDA);
            Tensor pk = make_u8_cuda_tensor(pk_h, {pk_h.size()});
            Tensor bd = Tensor::from_vector(bd_h, {1, 4}, Device::CUDA);
            kernels::launch_enforce_elongation_scales(
                sc.ptr<float>(), nullptr, 0, nullptr, 0, M, R,
                pk.ptr<uint8_t>(), bd.ptr<float>(), nullptr);
            cudaDeviceSynchronize();
            const auto pk_out = pk.cpu();
            const auto bd_out = bd.cpu().to_vector();
            const auto* q_out = reinterpret_cast<const uint16_t*>(pk_out.ptr<uint8_t>());
            const float u_dec = bd_out[0] + (bd_out[1] - bd_out[0]) * (static_cast<float>(q_out[0]) / 65535.0f);
            EXPECT_TRUE(std::isfinite(u_dec));
            EXPECT_GE(u_dec, 0.0f);
        }

        // 5) Non-finite bounds must return safely without crashing or producing NaN scales.
        {
            constexpr size_t M = 4;
            std::vector<float> sc_h = {
                std::log(0.30f),
                std::log(0.02f),
                std::log(0.02f),
                std::log(0.02f),
                std::log(0.02f),
                std::log(0.02f),
                std::log(0.02f),
                std::log(0.02f),
                std::log(0.02f),
                std::log(0.02f),
                std::log(0.02f),
                std::log(0.02f),
            };
            std::vector<uint8_t> pk_h(M * 3 * 4, 0);
            std::vector<float> bd_h = {std::numeric_limits<float>::quiet_NaN(), 1.0f, 0.0f, 1.0f};
            Tensor sc = Tensor::from_vector(sc_h, {M, 3}, Device::CUDA);
            Tensor pk = make_u8_cuda_tensor(pk_h, {pk_h.size()});
            Tensor bd = Tensor::from_vector(bd_h, {1, 4}, Device::CUDA);
            kernels::launch_enforce_elongation_scales(
                sc.ptr<float>(), nullptr, 0, nullptr, 0, M, R,
                pk.ptr<uint8_t>(), bd.ptr<float>(), nullptr);
            cudaDeviceSynchronize();
            const auto sc_out = sc.cpu().to_vector();
            EXPECT_NEAR(sc_out[0], std::log(0.02f) + std::log(R), 1e-6f);
        }
    }

    TEST(ElongationCapTest, MrnfDecayAppliesSoftAnisotropicPullWithoutInflatingMid) {
        // Verify R = 2.0 (R_soft = 1.5), R = 5.0 (R_soft = 3.0), and R = 15.0 (R_soft = 8.0, no hidden 3.0 cap):
        // mrnf_decay applies ONLY the 12% soft pull (leaving s_max > R for extreme needles),
        // so the subsequent enforce_elongation_scales still detects s_max > cap and zeroes outward momentum.
        for (const float R : {2.0f, 5.0f, 15.0f}) {
            SCOPED_TRACE("R=" + std::to_string(R));
            const float soft_ratio = 1.0f + 0.5f * (R - 1.0f);
            constexpr size_t N = 4;
            const std::vector<float> init_op(N, 1.0f);
            const std::vector<float> init_sc = {
                std::log(0.02f * (soft_ratio * 0.8f)), std::log(0.02f), std::log(0.01f), // 0: below R_soft
                std::log(0.02f * (soft_ratio * 1.2f)), std::log(0.02f), std::log(0.01f), // 1: between R_soft and R
                std::log(0.02f * (R * 3.0f)), std::log(0.02f), std::log(0.01f),          // 2: severe 3*R needle
                std::log(0.02f * (R * 3.0f)), std::log(0.02f), std::log(0.01f),          // 3: frozen 3*R needle
            };
            Tensor op = Tensor::from_vector(init_op, {N}, Device::CUDA);
            Tensor sc = Tensor::from_vector(init_sc, {N, 3}, Device::CUDA);
            Tensor frozen = Tensor::empty({N}, Device::CPU, DataType::Bool);
            for (size_t i = 0; i < N; ++i)
                frozen.ptr<bool>()[i] = (i == 3);
            frozen = frozen.cuda();

            mrnf_strategy::launch_mrnf_decay(
                op.ptr<float>(), sc.ptr<float>(), frozen.ptr<bool>(), N,
                /*opacity_decay=*/0.0f, /*scale_decay=*/0.002f, /*train_t=*/0.5f, N,
                nullptr, nullptr, nullptr, false, false, R);
            cudaDeviceSynchronize();

            const auto out = sc.cpu().to_vector();
            const float iso_factor = 1.0f - 0.002f * 0.5f;
            const float exp_mid = std::log(0.02f * iso_factor);
            const float exp_min = std::log(0.01f * iso_factor);

            // Row 0: below R_soft -> exact isotropic decay, ratio unchanged (e.g. 6.4:1 stays untouched at R=15).
            EXPECT_NEAR(out[0 * 3 + 0], std::log(std::exp(init_sc[0]) * iso_factor), 1e-6f);
            EXPECT_NEAR(out[0 * 3 + 1], exp_mid, 1e-6f);
            EXPECT_NEAR(out[0 * 3 + 2], exp_min, 1e-6f);

            // Row 1: between R_soft and R -> s_mid and s_min follow exact isotropic decay (NEVER inflated!),
            // while s_max is gently pulled 12% of excess toward R_soft.
            EXPECT_NEAR(out[1 * 3 + 1], exp_mid, 1e-6f);
            EXPECT_NEAR(out[1 * 3 + 2], exp_min, 1e-6f);
            const float iso_smax1 = std::log(std::exp(init_sc[3]) * iso_factor);
            const float soft_cap = exp_mid + std::log(soft_ratio);
            EXPECT_NEAR(out[1 * 3 + 0], iso_smax1 - 0.12f * (iso_smax1 - soft_cap), 1e-5f);

            // Row 2: 3*R -> soft pull ONLY (NOT hard-clamped by decay!), so s_max stays > exp_mid + log(R).
            const float iso_smax2 = std::log(0.02f * (R * 3.0f) * iso_factor);
            const float expected_smax2 = iso_smax2 - 0.12f * (iso_smax2 - soft_cap);
            EXPECT_NEAR(out[2 * 3 + 0], expected_smax2, 1e-5f);
            EXPECT_GT(out[2 * 3 + 0], exp_mid + std::log(R));
            EXPECT_NEAR(out[2 * 3 + 1], exp_mid, 1e-6f);
            EXPECT_NEAR(out[2 * 3 + 2], exp_min, 1e-6f);

            // Row 3: frozen -> bit-exact untouched.
            EXPECT_FLOAT_EQ(out[3 * 3 + 0], init_sc[3 * 3 + 0]);
            EXPECT_FLOAT_EQ(out[3 * 3 + 1], init_sc[3 * 3 + 1]);
            EXPECT_FLOAT_EQ(out[3 * 3 + 2], init_sc[3 * 3 + 2]);

            // Immediately enforcing elongation after decay MUST hard-clamp row 2 AND zero its outward Adam momentum.
            std::vector<float> fp32_m_h(N * 3, -0.05f);
            Tensor fp32_m = Tensor::from_vector(fp32_m_h, {N, 3}, Device::CUDA);
            kernels::launch_enforce_elongation_scales(
                sc.ptr<float>(), frozen.ptr<bool>(), N, nullptr, 0, N, R,
                nullptr, nullptr, fp32_m.ptr<float>());
            cudaDeviceSynchronize();
            const auto capped_sc = sc.cpu().to_vector();
            const auto capped_m = fp32_m.cpu().to_vector();
            EXPECT_NEAR(capped_sc[2 * 3 + 0], exp_mid + std::log(R), 1e-5f);
            EXPECT_FLOAT_EQ(capped_m[2 * 3 + 0], 0.0f);
            EXPECT_FLOAT_EQ(capped_m[3 * 3 + 0], -0.05f);
        }
    }

    TEST(ElongationCapTest, WaferThicknessFloorClampsNonPlanarSkipsFlatMaskAndClampsOutwardMomentum) {
        // 10 rows spanning all min_ax permutations, combined needle+wafer, cylindrical wire,
        // planar LiDAR surfel (flat_skip_mask=true), frozen, deleted, crop-skip, and NaN.
        constexpr float R = 5.0f;
        constexpr float kMinThick = 0.10f;
        const float logR = std::log(R);
        const float logMin = std::log(kMinThick);

        const std::vector<float> init_sc = {
            std::log(1e-12f), std::log(0.10f), std::log(0.10f),                         // 0: min_ax=0 paper wafer -> floor to 0.01
            std::log(0.10f), std::log(1e-8f), std::log(0.10f),                          // 1: min_ax=1 paper wafer -> floor to 0.01
            std::log(0.10f), std::log(0.10f), std::log(0.002f),                         // 2: min_ax=2 thin wafer (0.02) -> floor to 0.01
            std::log(0.80f), std::log(0.10f), std::log(1e-10f),                         // 3: BOTH needle (8:1) AND wafer -> cap max & floor min
            std::log(0.08f), std::log(0.02f), std::log(0.02f),                          // 4: cylindrical wire (4:1, s_min/s_mid=1) -> untouched
            std::log(0.80f), std::log(0.10f), std::log(0.005f),                         // 5: flat_skip_mask=true (planar surfel + needle): cap max, keep flat 0.05!
            std::log(0.10f), std::log(0.10f), std::log(1e-10f),                         // 6: frozen wafer -> untouched
            std::log(0.10f), std::log(0.10f), std::log(1e-10f),                         // 7: deleted wafer -> untouched
            std::log(0.10f), std::log(0.10f), std::log(1e-10f),                         // 8: skip_mask (crop-damped) wafer -> untouched
            std::log(0.10f), std::numeric_limits<float>::quiet_NaN(), std::log(1e-10f), // 9: NaN -> skipped
        };
        constexpr size_t M = 10;
        Tensor frozen = Tensor::empty({M}, Device::CPU, DataType::Bool);
        Tensor deleted = Tensor::empty({M}, Device::CPU, DataType::Bool);
        Tensor skip = Tensor::empty({M}, Device::CPU, DataType::Bool);
        Tensor flat_skip = Tensor::empty({M}, Device::CPU, DataType::Bool);
        for (size_t i = 0; i < M; ++i) {
            frozen.ptr<bool>()[i] = (i == 6);
            deleted.ptr<bool>()[i] = (i == 7);
            skip.ptr<bool>()[i] = (i == 8);
            flat_skip.ptr<bool>()[i] = (i == 5);
        }
        frozen = frozen.cuda();
        deleted = deleted.cuda();
        skip = skip.cuda();
        flat_skip = flat_skip.cuda();

        Tensor sc = Tensor::from_vector(init_sc, {M, 3}, Device::CUDA);
        kernels::launch_enforce_elongation_scales(
            sc.ptr<float>(), frozen.ptr<bool>(), M, deleted.ptr<bool>(), M, M, R,
            nullptr, nullptr, nullptr, nullptr, skip.ptr<bool>(), M,
            kMinThick, flat_skip.ptr<bool>(), M);
        cudaDeviceSynchronize();

        const auto out = sc.cpu().to_vector();
        // Row 0: min_ax=0 floored, others bit-exact.
        EXPECT_NEAR(out[0 * 3 + 0], std::log(0.10f) + logMin, 1e-6f);
        EXPECT_FLOAT_EQ(out[0 * 3 + 1], init_sc[0 * 3 + 1]);
        EXPECT_FLOAT_EQ(out[0 * 3 + 2], init_sc[0 * 3 + 2]);
        // Row 1: min_ax=1 floored.
        EXPECT_FLOAT_EQ(out[1 * 3 + 0], init_sc[1 * 3 + 0]);
        EXPECT_NEAR(out[1 * 3 + 1], std::log(0.10f) + logMin, 1e-6f);
        EXPECT_FLOAT_EQ(out[1 * 3 + 2], init_sc[1 * 3 + 2]);
        // Row 2: min_ax=2 floored.
        EXPECT_FLOAT_EQ(out[2 * 3 + 0], init_sc[2 * 3 + 0]);
        EXPECT_FLOAT_EQ(out[2 * 3 + 1], init_sc[2 * 3 + 1]);
        EXPECT_NEAR(out[2 * 3 + 2], std::log(0.10f) + logMin, 1e-6f);
        // Row 3: BOTH s_max capped and s_min floored, s_mid bit-exact.
        EXPECT_NEAR(out[3 * 3 + 0], std::log(0.10f) + logR, 1e-6f);
        EXPECT_FLOAT_EQ(out[3 * 3 + 1], init_sc[3 * 3 + 1]);
        EXPECT_NEAR(out[3 * 3 + 2], std::log(0.10f) + logMin, 1e-6f);
        // Row 4: cylindrical wire bit-exact untouched.
        for (int a = 0; a < 3; ++a)
            EXPECT_FLOAT_EQ(out[4 * 3 + a], init_sc[4 * 3 + a]);
        // Row 5: planar LiDAR surfel -> elongation capped to R, flat s_min (0.05) bit-exact preserved!
        EXPECT_NEAR(out[5 * 3 + 0], std::log(0.10f) + logR, 1e-6f);
        EXPECT_FLOAT_EQ(out[5 * 3 + 1], init_sc[5 * 3 + 1]);
        EXPECT_FLOAT_EQ(out[5 * 3 + 2], init_sc[5 * 3 + 2]);
        // Rows 6, 7, 8 (frozen, deleted, crop-skip): bit-exact untouched.
        for (size_t k = 18; k < 27; ++k)
            EXPECT_FLOAT_EQ(out[k], init_sc[k]) << "index " << k;
        // Row 9: NaN preserved safely.
        EXPECT_FLOAT_EQ(out[27], init_sc[27]);
        EXPECT_TRUE(std::isnan(out[28]));
        EXPECT_FLOAT_EQ(out[29], init_sc[29]);

        // Commutativity with planarity-gated enforce_flat_scales:
        // flat_mask[0]=true (planar surfel stays <= 0.08), flat_mask[1]=false (non-planar wafer floored >= 0.10).
        {
            const std::vector<float> mix_sc = {
                std::log(0.80f), std::log(0.10f), std::log(0.05f), // 0: planar surfel (flat to 0.08, elong to 5)
                std::log(0.80f), std::log(0.10f), std::log(1e-8f), // 1: non-planar wafer+needle (floor to 0.10, elong to 5)
            };
            Tensor fmask = Tensor::empty({2}, Device::CPU, DataType::Bool);
            fmask.ptr<bool>()[0] = true;
            fmask.ptr<bool>()[1] = false;
            fmask = fmask.cuda();
            Tensor sc_fe = Tensor::from_vector(mix_sc, {2, 3}, Device::CUDA);
            Tensor sc_ef = Tensor::from_vector(mix_sc, {2, 3}, Device::CUDA);
            constexpr float kFlat = 0.08f;
            constexpr float kMinLog = -6.5022902f;
            cuda::enforce_flat_scales(sc_fe, {}, kFlat, kMinLog, fmask);
            kernels::launch_enforce_elongation_scales(
                sc_fe.ptr<float>(), nullptr, 0, nullptr, 0, 2, R,
                nullptr, nullptr, nullptr, sc_fe.stream(), nullptr, 0,
                kMinThick, fmask.ptr<bool>(), 2);
            kernels::launch_enforce_elongation_scales(
                sc_ef.ptr<float>(), nullptr, 0, nullptr, 0, 2, R,
                nullptr, nullptr, nullptr, sc_ef.stream(), nullptr, 0,
                kMinThick, fmask.ptr<bool>(), 2);
            cuda::enforce_flat_scales(sc_ef, {}, kFlat, kMinLog, fmask);
            cudaDeviceSynchronize();
            const auto v_fe = sc_fe.cpu().to_vector();
            const auto v_ef = sc_ef.cpu().to_vector();
            for (size_t k = 0; k < 6; ++k)
                EXPECT_NEAR(v_fe[k], v_ef[k], 1e-6f);
            EXPECT_NEAR(v_fe[0 * 3 + 2], std::log(0.10f) + std::log(kFlat), 1e-6f);
            EXPECT_NEAR(v_fe[1 * 3 + 2], std::log(0.10f) + logMin, 1e-6f);
        }

        // Outward Adam momentum clamping on lower floor (m > 0 pushes log-scale DOWN under param -= step):
        // Test 300 rows across FP32 and Joint-16 (mode 0 zero-exact, mode 1 tight bracketing 0, mode 2 all-positive rebound).
        constexpr size_t N = 300;
        constexpr size_t kBlocks = (N + joint_adam::kBlockSize - 1) / joint_adam::kBlockSize;
        std::vector<float> w_sc(N * 3, std::log(0.10f));
        w_sc[0 * 3 + 2] = std::log(1e-9f); // row 0: wafer on axis 2, positive m[2] (outward) -> clamped to <= 0
        w_sc[1 * 3 + 1] = std::log(1e-9f); // row 1: wafer on axis 1, negative m[1] (inward)  -> preserved (< 0)
        w_sc[2 * 3 + 0] = std::log(0.80f); // row 2: BOTH needle (ax 0, m<0) AND wafer (ax 2, m>0)
        w_sc[2 * 3 + 2] = std::log(1e-9f);
        w_sc[3 * 3 + 2] = std::log(1e-9f);   // row 3: flat_skip_mask=true -> scale & moment untouched
        w_sc[299 * 3 + 0] = std::log(1e-9f); // row 299 (tail block): wafer on axis 0, positive m[0] -> clamped to <= 0

        Tensor fskip_n = Tensor::empty({N}, Device::CPU, DataType::Bool);
        for (size_t i = 0; i < N; ++i)
            fskip_n.ptr<bool>()[i] = (i == 3);
        fskip_n = fskip_n.cuda();

        std::vector<float> m_init(N * 3, 0.0f);
        std::vector<float> v_init(N * 3, 1e-4f);
        m_init[0 * 3 + 2] = 0.05f;
        m_init[0 * 3 + 0] = 0.03f;
        m_init[1 * 3 + 1] = -0.04f; // inward -> must survive
        m_init[2 * 3 + 0] = -0.06f; // upper outward -> clamped to >= 0
        m_init[2 * 3 + 1] = 0.02f;  // mid -> preserved
        m_init[2 * 3 + 2] = 0.07f;  // lower outward -> clamped to <= 0
        m_init[3 * 3 + 2] = 0.08f;  // flat_skip -> preserved
        m_init[299 * 3 + 0] = 0.06f;

        // FP32 path
        {
            Tensor sc_t = Tensor::from_vector(w_sc, {N, 3}, Device::CUDA);
            Tensor fp32_m = Tensor::from_vector(m_init, {N, 3}, Device::CUDA);
            kernels::launch_enforce_elongation_scales(
                sc_t.ptr<float>(), nullptr, 0, nullptr, 0, N, R,
                nullptr, nullptr, fp32_m.ptr<float>(), nullptr, nullptr, 0,
                kMinThick, fskip_n.ptr<bool>(), N);
            cudaDeviceSynchronize();
            const auto m_out = fp32_m.cpu().to_vector();
            EXPECT_FLOAT_EQ(m_out[0 * 3 + 2], 0.0f);
            EXPECT_FLOAT_EQ(m_out[0 * 3 + 0], 0.03f);
            EXPECT_FLOAT_EQ(m_out[1 * 3 + 1], -0.04f);
            EXPECT_FLOAT_EQ(m_out[2 * 3 + 0], 0.0f);
            EXPECT_FLOAT_EQ(m_out[2 * 3 + 1], 0.02f);
            EXPECT_FLOAT_EQ(m_out[2 * 3 + 2], 0.0f);
            EXPECT_FLOAT_EQ(m_out[3 * 3 + 2], 0.08f);
            EXPECT_FLOAT_EQ(m_out[299 * 3 + 0], 0.0f);
        }

        // Joint-16 path across all 3 bound regimes (including mode 2: all-positive tight bounds rebound)
        for (const int mode : {0, 1, 2}) {
            SCOPED_TRACE("wafer_joint16_mode=" + std::to_string(mode));
            std::vector<float> m_case = m_init;
            if (mode == 2) {
                std::fill(m_case.begin(), m_case.end(), 0.02f);
                m_case[0 * 3 + 2] = 0.05f;
                m_case[0 * 3 + 0] = 0.03f;
                m_case[1 * 3 + 1] = 0.015f; // all-positive mode -> clamped too
                m_case[2 * 3 + 0] = 0.04f;  // positive on upper-clamped axis -> inward for upper cap, preserved!
                m_case[2 * 3 + 2] = 0.07f;  // positive on lower-floored axis -> outward, clamped!
                m_case[3 * 3 + 2] = 0.08f;  // flat_skip -> preserved
                m_case[299 * 3 + 0] = 0.06f;
            }
            std::vector<uint8_t> packed_h(N * 3 * 4, 0);
            std::vector<float> bounds_h(kBlocks * 4, 0.0f);
            for (size_t b = 0; b < kBlocks; ++b) {
                const size_t lo = b * joint_adam::kBlockSize;
                const size_t hi = std::min(N, lo + joint_adam::kBlockSize);
                using C16 = joint_adam::Codec<16>;
                float u_min = 1e30f, u_max = -1e30f, s_min = 1e30f, s_max = -1e30f;
                for (size_t i = lo; i < hi; ++i) {
                    for (int a = 0; a < 3; ++a) {
                        float u = 0.0f, ls = 0.0f;
                        C16::g1g2_to_us(m_case[i * 3 + a], v_init[i * 3 + a], u, ls);
                        u_min = std::min(u_min, u);
                        u_max = std::max(u_max, u);
                        s_min = std::min(s_min, ls);
                        s_max = std::max(s_max, ls);
                    }
                }
                if (mode == 0) {
                    const float max_u = std::max(std::max(std::fabs(u_min), std::fabs(u_max)), 1.0f);
                    const float u_lim = max_u * (32768.0f / 32767.0f);
                    bounds_h[b * 4 + 0] = -u_lim;
                    bounds_h[b * 4 + 1] = u_lim * (32767.0f / 32768.0f);
                    bounds_h[b * 4 + 2] = 0.0f;
                    bounds_h[b * 4 + 3] = std::max(s_max, 1.0f);
                } else {
                    bounds_h[b * 4 + 0] = u_min;
                    bounds_h[b * 4 + 1] = u_max;
                    bounds_h[b * 4 + 2] = s_min;
                    bounds_h[b * 4 + 3] = s_max;
                }
                const float inv_u = 1.0f / std::max(bounds_h[b * 4 + 1] - bounds_h[b * 4 + 0], joint_adam::kEps);
                const float inv_s = 1.0f / std::max(bounds_h[b * 4 + 3] - bounds_h[b * 4 + 2], joint_adam::kEps);
                auto* p16 = reinterpret_cast<uint16_t*>(packed_h.data());
                for (size_t i = lo; i < hi; ++i) {
                    for (int a = 0; a < 3; ++a) {
                        float u = 0.0f, ls = 0.0f;
                        C16::g1g2_to_us(m_case[i * 3 + a], v_init[i * 3 + a], u, ls);
                        const float uq = std::clamp(std::round(65535.0f * (u - bounds_h[b * 4 + 0]) * inv_u), 0.0f, 65535.0f);
                        const float sq = std::clamp(std::round(65535.0f * (ls - bounds_h[b * 4 + 2]) * inv_s), 0.0f, 65535.0f);
                        const size_t cell = i * 3 + a;
                        p16[cell * 2 + 0] = static_cast<uint16_t>(uq);
                        p16[cell * 2 + 1] = static_cast<uint16_t>(sq);
                    }
                }
            }
            if (mode == 2) {
                ASSERT_GT(bounds_h[0], 0.0f); // Strictly positive u_min -> must rebound!
            }

            Tensor sc_t = Tensor::from_vector(w_sc, {N, 3}, Device::CUDA);
            Tensor packed = make_u8_cuda_tensor(packed_h, {packed_h.size()});
            Tensor bounds = Tensor::from_vector(bounds_h, {kBlocks, 4}, Device::CUDA);
            kernels::launch_enforce_elongation_scales(
                sc_t.ptr<float>(), nullptr, 0, nullptr, 0, N, R,
                packed.ptr<uint8_t>(), bounds.ptr<float>(), nullptr, nullptr, nullptr, 0,
                kMinThick, fskip_n.ptr<bool>(), N);
            cudaDeviceSynchronize();

            const auto packed_out = packed.cpu();
            const auto bounds_out = bounds.cpu().to_vector();

            // Repeating on clamped scales/moments must be bit-exact idempotent.
            Tensor sc_rep = Tensor::from_vector(w_sc, {N, 3}, Device::CUDA);
            kernels::launch_enforce_elongation_scales(
                sc_rep.ptr<float>(), nullptr, 0, nullptr, 0, N, R,
                packed.ptr<uint8_t>(), bounds.ptr<float>(), nullptr, nullptr, nullptr, 0,
                kMinThick, fskip_n.ptr<bool>(), N);
            cudaDeviceSynchronize();
            const auto packed_rep = packed.cpu();
            EXPECT_EQ(std::memcmp(packed_out.ptr<uint8_t>(), packed_rep.ptr<uint8_t>(), packed_h.size()), 0);

            const auto* p16_out = reinterpret_cast<const uint16_t*>(packed_out.ptr<uint8_t>());
            const auto decode_mv = [&](const size_t row, const int a) {
                const size_t b = row / joint_adam::kBlockSize;
                const float umin = bounds_out[b * 4 + 0];
                const float umax = bounds_out[b * 4 + 1];
                const float smin = bounds_out[b * 4 + 2];
                const float smax = bounds_out[b * 4 + 3];
                const size_t cell = row * 3 + a;
                const float u = umin + (umax - umin) * (static_cast<float>(p16_out[cell * 2 + 0]) / 65535.0f);
                const float ls = smin + (smax - smin) * (static_cast<float>(p16_out[cell * 2 + 1]) / 65535.0f);
                const float sg = joint_adam::kEps * std::expm1(ls);
                const float v = sg * sg;
                const float m = (v == 0.0f) ? 0.0f : u * (sg + joint_adam::kEps);
                return std::pair<float, float>{m, v};
            };

            const auto [m02, v02] = decode_mv(0, 2);
            const auto [m00, v00] = decode_mv(0, 0);
            const auto [m11, v11] = decode_mv(1, 1);
            const auto [m20, v20] = decode_mv(2, 0);
            const auto [m22, v22] = decode_mv(2, 2);
            const auto [m32, v32] = decode_mv(3, 2);
            const auto [m299_0, v299_0] = decode_mv(299, 0);

            EXPECT_LE(m02, 0.0f);
            EXPECT_NEAR(m02, 0.0f, 1e-4f);
            EXPECT_NEAR(v02, 1e-4f, 1e-6f);
            EXPECT_NEAR(m00, 0.03f, 2e-4f);
            if (mode != 2) {
                EXPECT_NEAR(m11, -0.04f, 2e-4f);
                EXPECT_GE(m20, 0.0f);
                EXPECT_NEAR(m20, 0.0f, 1e-4f);
            } else {
                EXPECT_LE(m11, 0.0f);
                EXPECT_NEAR(m20, 0.04f, 2e-4f);
            }
            EXPECT_LE(m22, 0.0f);
            EXPECT_NEAR(m22, 0.0f, 1e-4f);
            EXPECT_NEAR(m32, 0.08f, 2e-4f);
            EXPECT_LE(m299_0, 0.0f);
            EXPECT_NEAR(m299_0, 0.0f, 1e-4f);
            EXPECT_NEAR(v299_0, 1e-4f, 1e-6f);
        }
    }

    TEST(ElongationCapTest, NonPlanarMinThicknessRatioPinsLidarAndSfmValues) {
        using lfs::training::kernels::nonplanar_min_thickness_ratio;

        // Disabled when elongation cap is off or invalid.
        EXPECT_FLOAT_EQ(nonplanar_min_thickness_ratio(0.0f, 0.0f, false), 0.0f);
        EXPECT_FLOAT_EQ(nonplanar_min_thickness_ratio(1.0f, 0.08f, true), 0.0f);
        EXPECT_FLOAT_EQ(nonplanar_min_thickness_ratio(std::numeric_limits<float>::quiet_NaN(), 0.08f, true), 0.0f);

        // Global (non-planarity-gated) max_flatness_ratio disables the lower floor to avoid conflicting bounds.
        EXPECT_FLOAT_EQ(nonplanar_min_thickness_ratio(5.0f, 0.08f, false), 0.0f);
        EXPECT_FLOAT_EQ(nonplanar_min_thickness_ratio(25.0f, 0.08f, false), 0.0f);

        // Planarity-gated LiDAR profile pins the non-planar floor to max_flatness_ratio (0.08),
        // decoupled from max_elongation_ratio.
        EXPECT_NEAR(nonplanar_min_thickness_ratio(5.0f, 0.08f, true), 0.08f, 1e-6f);
        EXPECT_NEAR(nonplanar_min_thickness_ratio(25.0f, 0.08f, true), 0.08f, 1e-6f);

        // Un-gated SfM uses the gentle 1 / (2.5 * R) non-degenerate wafer floor:
        // 0.016 at the SfM MRNF default R = 25.0, 0.08 at R = 5.0.
        EXPECT_NEAR(nonplanar_min_thickness_ratio(25.0f, 0.0f, false), 0.016f, 1e-6f);
        EXPECT_NEAR(nonplanar_min_thickness_ratio(5.0f, 0.0f, false), 0.08f, 1e-6f);
    }

    TEST(LidarFlatProfileTest, IgnoreMaskGatesSkyAndSealMapsAcrossDtypes) {
        constexpr size_t H = 4, W = 4;
        constexpr size_t N = H * W;
        auto check_case = [&](const Tensor& mask, const bool seg_and_ignore) {
            Tensor fg_bwd = Tensor::zeros({H, W}, Device::CUDA, DataType::UInt8);
            Tensor seal = Tensor::full({H, W}, -2.0f, Device::CUDA, DataType::Float32);
            Tensor solid = Tensor::full({H, W}, 5.0f, Device::CUDA, DataType::Float32);

            LidarPriorProjector::apply_ignore_mask_to_sky_and_seal_maps(
                mask, seg_and_ignore, &fg_bwd, &seal, &solid, nullptr);
            cudaDeviceSynchronize();

            const auto fg_cpu = fg_bwd.cpu();
            const auto seal_cpu = seal.cpu();
            const auto solid_cpu = solid.cpu();
            for (size_t i = 0; i < N; ++i) {
                if (i < 8) {
                    EXPECT_EQ(fg_cpu.ptr<uint8_t>()[i], 255u) << "i=" << i;
                    EXPECT_FLOAT_EQ(seal_cpu.ptr<float>()[i], 0.0f) << "i=" << i;
                    EXPECT_FLOAT_EQ(solid_cpu.ptr<float>()[i], 0.0f) << "i=" << i;
                } else {
                    EXPECT_EQ(fg_cpu.ptr<uint8_t>()[i], 0u) << "i=" << i;
                    EXPECT_FLOAT_EQ(seal_cpu.ptr<float>()[i], -2.0f) << "i=" << i;
                    EXPECT_FLOAT_EQ(solid_cpu.ptr<float>()[i], 5.0f) << "i=" << i;
                }
            }
        };

        std::vector<float> mf(N, 1.0f);
        for (size_t i = 0; i < 8; ++i)
            mf[i] = (i == 0) ? std::numeric_limits<float>::quiet_NaN() : 0.0f;
        check_case(Tensor::from_vector(mf, {H, W}, Device::CUDA), false);

        std::vector<uint8_t> mu(N, 255u);
        for (size_t i = 0; i < 8; ++i)
            mu[i] = 0u;
        check_case(make_u8_cuda_tensor(mu, {H, W}), false);

        std::vector<uint8_t> ms(N, 255u);
        for (size_t i = 0; i < 4; ++i)
            ms[i] = 0u;
        for (size_t i = 4; i < 8; ++i)
            ms[i] = 128u;
        check_case(make_u8_cuda_tensor(ms, {H, W}), true);

        Tensor mb = Tensor::empty({H, W}, Device::CPU, DataType::Bool);
        for (size_t i = 0; i < N; ++i)
            mb.ptr<bool>()[i] = (i >= 8);
        check_case(mb.cuda(), false);
    }

    TEST(LidarFlatProfileTest, MrnfPlanarSurfelMaskGrantsDecayReliefOnlyOnPlanarWalls) {
        const auto logit = [](float p) { return std::log(p / (1.0f - p)); };
        const auto sigmoid = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
        constexpr size_t N = 4;
        const std::vector<float> init_op = {logit(0.999f), logit(0.20f), logit(0.999f), logit(0.50f)};
        const std::vector<float> init_sc(N * 3, std::log(0.10f));
        Tensor raw_op = Tensor::from_vector(init_op, {N, 1}, Device::CUDA);
        Tensor log_s = Tensor::from_vector(init_sc, {N, 3}, Device::CUDA);
        Tensor rendered = Tensor::full({N}, 1.0f, Device::CUDA);
        Tensor frozen = Tensor::empty({N}, Device::CPU, DataType::Bool);
        Tensor planar = Tensor::empty({N}, Device::CPU, DataType::Bool);
        for (size_t i = 0; i < N; ++i) {
            frozen.ptr<bool>()[i] = (i == 3);
            planar.ptr<bool>()[i] = (i == 0 || i == 1 || i == 3);
        }
        frozen = frozen.cuda();
        planar = planar.cuda();

        constexpr float kOpDecay = 0.04f;
        constexpr float kScDecay = 0.10f;
        mrnf_strategy::launch_mrnf_decay(
            raw_op.ptr<float>(), log_s.ptr<float>(),
            frozen.ptr<bool>(), N,
            kOpDecay, kScDecay, /*train_t=*/0.0f, N,
            nullptr, rendered.ptr<float>(), nullptr,
            /*opaque_preserving=*/false, /*scale_decay_rendered_only=*/true,
            /*max_elongation_ratio=*/0.0f,
            planar.ptr<bool>(), N);
        cudaDeviceSynchronize();

        const auto op_out = raw_op.cpu().to_vector();
        const auto sc_out = log_s.cpu().to_vector();

        const float op0 = sigmoid(op_out[0]);
        EXPECT_NEAR(op0, 0.999f, 1e-5f);
        const float expected_sc0 = 0.10f * (1.0f - kScDecay * (0.35f + 0.65f * (1.0f - op0 * op0)));
        EXPECT_NEAR(std::exp(sc_out[0 * 3 + 0]), expected_sc0, 1e-5f);

        const float op1 = sigmoid(op_out[1]);
        EXPECT_NEAR(op1, 0.20f - kOpDecay * 0.80f * 0.80f, 1e-4f);
        const float expected_sc1 = 0.10f * (1.0f - kScDecay * (0.35f + 0.65f * (1.0f - op1 * op1)));
        EXPECT_NEAR(std::exp(sc_out[1 * 3 + 0]), expected_sc1, 1e-5f);

        EXPECT_NEAR(sigmoid(op_out[2]), 0.999f - kOpDecay, 1e-4f);
        EXPECT_NEAR(std::exp(sc_out[2 * 3 + 0]), 0.10f * (1.0f - kScDecay), 1e-5f);

        EXPECT_FLOAT_EQ(op_out[3], init_op[3]);
        EXPECT_FLOAT_EQ(sc_out[3 * 3 + 0], init_sc[3 * 3 + 0]);
    }

    TEST(LidarFlatProfileTest, Phase2NearFieldBloatGuardKillsOffSurfaceBlobsAndCapsPancakes) {
        std::vector<float> pts;
        std::vector<float> nrms;
        for (int ix = -25; ix <= 25; ++ix) {
            for (int iz = 0; iz <= 50; ++iz) {
                pts.push_back(ix * 0.10f);
                pts.push_back(0.0f);
                pts.push_back(iz * 0.10f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
                nrms.push_back(0.0f);
            }
        }
        // Far-field LiDAR wall cluster at z = 14m (d_cam = 12m > 6m near_zone) so row 4 is anchored
        // on a distant building surface and must stay completely untouched by the near-field guard.
        for (int ix = -2; ix <= 2; ++ix) {
            for (int iy = -2; iy <= 2; ++iy) {
                pts.push_back(ix * 0.25f);
                pts.push_back(-2.0f + iy * 0.25f);
                pts.push_back(14.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        const size_t n_pts = pts.size() / 3;
        LidarPriorProjector proj;
        ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n_pts, 3}, Device::CUDA),
                                    Tensor::from_vector(nrms, {n_pts, 3}, Device::CUDA)));
        std::vector<std::shared_ptr<Camera>> cams;
        Tensor T_cam = Tensor::from_vector({0.0f, 1.5f, -2.0f}, {3}, Device::CUDA); // C = (0, -1.5, 2.0)
        cams.push_back(std::make_shared<Camera>(
            Tensor::eye(3, Device::CUDA), T_cam, 400.0f, 400.0f, 320.0f, 240.0f,
            Tensor{}, Tensor{}, CameraModelType::PINHOLE, "c0", "", std::filesystem::path{}, 640, 480, 0));
        ASSERT_EQ(proj.set_camera_corridor(cams, 0.70f, 0.80f, 0.25f, 0.10f), 1u);

        const std::vector<float> init_means = {
            0.0f, 0.80f, 2.0f,  // row 0: directly below cam (el_sin=-1.0 < -0.98, !near_shadow_kept), off-surface, 45cm -> KILLED
            0.3f, 0.80f, 2.0f,  // row 1: off-surface 22cm -> survives, capped to 0.08m
            0.0f, 0.00f, 2.0f,  // row 2: on-surface 43cm -> survives, capped to 0.10m
            0.2f, 0.00f, 2.0f,  // row 3: on-surface 4cm -> untouched
            0.0f, -2.0f, 14.0f, // row 4: far-field (>6m) anchored surface -> untouched
            1.5f, 0.80f, 2.0f,  // row 5: near_shadow_kept (el_sin=-0.838 in [-0.98,-0.18], d_cam=2.75m), 50cm -> CAPPED (not killed!)
        };
        const std::vector<float> init_op(6, 3.0f);
        const std::vector<float> init_sc = {
            std::log(0.45f),
            std::log(0.30f),
            std::log(0.03f),
            std::log(0.22f),
            std::log(0.15f),
            std::log(0.03f),
            std::log(0.43f),
            std::log(0.28f),
            std::log(0.02f),
            std::log(0.04f),
            std::log(0.02f),
            std::log(0.01f),
            std::log(0.60f),
            std::log(0.40f),
            std::log(0.10f),
            std::log(0.50f),
            std::log(0.35f),
            std::log(0.02f),
        };
        std::vector<float> init_rot(6 * 4, 0.0f);
        for (int k = 0; k < 6; ++k)
            init_rot[k * 4 + 0] = 1.0f;

        Tensor m = Tensor::from_vector(init_means, {6, 3}, Device::CUDA);
        Tensor op = Tensor::from_vector(init_op, {6, 1}, Device::CUDA);
        Tensor sc = Tensor::from_vector(init_sc, {6, 3}, Device::CUDA);
        Tensor rt = Tensor::from_vector(init_rot, {6, 4}, Device::CUDA);
        Tensor fr = Tensor::zeros_bool({6}, Device::CUDA);
        Tensor dl = Tensor::zeros_bool({6}, Device::CUDA);

        const size_t killed = proj.enforce_support_shell(
            m, op, sc, rt, fr, dl, false, nullptr, /*project_surface=*/false,
            /*readback_count=*/true, {}, 0.0f, {0.0f, -1.0f, 0.0f}, /*floater_only_mode=*/true);
        cudaDeviceSynchronize();

        EXPECT_EQ(killed, 1u);
        const auto op_h = op.cpu().to_vector();
        const auto sc_h = sc.cpu().to_vector();
        EXPECT_LE(op_h[0], -9.5f);
        EXPECT_GT(op_h[1], 2.0f);
        EXPECT_NEAR(std::exp(sc_h[1 * 3 + 0]), 0.08f, 1e-4f);
        EXPECT_NEAR(std::exp(sc_h[1 * 3 + 1]), 0.08f, 1e-4f);
        EXPECT_NEAR(std::exp(sc_h[1 * 3 + 2]), 0.03f, 1e-5f);
        EXPECT_GT(op_h[2], 2.0f);
        EXPECT_NEAR(std::exp(sc_h[2 * 3 + 0]), 0.10f, 1e-4f);
        EXPECT_NEAR(std::exp(sc_h[2 * 3 + 1]), 0.10f, 1e-4f);
        EXPECT_NEAR(std::exp(sc_h[2 * 3 + 2]), 0.02f, 1e-5f);
        EXPECT_GT(op_h[3], 2.0f);
        EXPECT_FLOAT_EQ(sc_h[3 * 3 + 0], init_sc[3 * 3 + 0]);
        EXPECT_FLOAT_EQ(sc_h[3 * 3 + 1], init_sc[3 * 3 + 1]);
        EXPECT_FLOAT_EQ(sc_h[3 * 3 + 2], init_sc[3 * 3 + 2]);
        EXPECT_GT(op_h[4], 2.0f);
        EXPECT_FLOAT_EQ(sc_h[4 * 3 + 0], init_sc[4 * 3 + 0]);
        EXPECT_FLOAT_EQ(sc_h[4 * 3 + 1], init_sc[4 * 3 + 1]);
        EXPECT_FLOAT_EQ(sc_h[4 * 3 + 2], init_sc[4 * 3 + 2]);
        // Row 5 (near_shadow_kept below-camera dropout): must NOT be killed, only capped to 0.030 * d_cam.
        const float d_cam5 = std::sqrt(1.5f * 1.5f + 2.3f * 2.3f);
        const float expected_cap5 = std::clamp(0.030f * d_cam5, 0.08f, 0.14f);
        EXPECT_GT(op_h[5], 2.0f);
        EXPECT_NEAR(std::exp(sc_h[5 * 3 + 0]), expected_cap5, 1e-4f);
        EXPECT_NEAR(std::exp(sc_h[5 * 3 + 1]), expected_cap5, 1e-4f);
        EXPECT_NEAR(std::exp(sc_h[5 * 3 + 2]), 0.02f, 1e-5f);

        // Without any camera anchors (num_near_cams == 0), the near-field bloat guard must not
        // misclassify distant/off-surface splats as near-zone or kill/cap them.
        LidarPriorProjector proj_no_cams;
        ASSERT_TRUE(proj_no_cams.initialize(Tensor::from_vector(pts, {n_pts, 3}, Device::CUDA),
                                            Tensor::from_vector(nrms, {n_pts, 3}, Device::CUDA)));
        Tensor m0 = Tensor::from_vector({0.0f, 0.80f, 2.0f}, {1, 3}, Device::CUDA);
        Tensor op0 = Tensor::from_vector({3.0f}, {1, 1}, Device::CUDA);
        Tensor sc0 = Tensor::from_vector({std::log(0.45f), std::log(0.30f), std::log(0.03f)}, {1, 3}, Device::CUDA);
        Tensor rt0 = Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA);
        Tensor fr0 = Tensor::zeros_bool({1}, Device::CUDA);
        Tensor dl0 = Tensor::zeros_bool({1}, Device::CUDA);
        const size_t killed_no_cams = proj_no_cams.enforce_support_shell(
            m0, op0, sc0, rt0, fr0, dl0, false, nullptr, /*project_surface=*/false,
            /*readback_count=*/true, {}, 0.0f, {0.0f, -1.0f, 0.0f}, /*floater_only_mode=*/true);
        cudaDeviceSynchronize();
        EXPECT_EQ(killed_no_cams, 0u);
        EXPECT_GT(op0.cpu().to_vector()[0], 2.0f);
        EXPECT_NEAR(std::exp(sc0.cpu().to_vector()[0]), 0.45f, 1e-4f);
    }

    TEST(LidarFlatProfileTest, SolidHoleErrorBoostWeightsOnlyIncrementWithoutSquaring) {
        constexpr size_t H = 2, W = 2;
        // Pre-weighted error_map values (already multiplied by valid_mask * roi_weight).
        const std::vector<float> init_err = {0.0f, 0.40f, 0.80f, 0.20f};
        const std::vector<float> alpha_h = {0.20f, 0.25f, 0.50f, 0.10f};
        const std::vector<float> solid_h = {3.0f, 3.0f, 3.0f, 3.0f};
        const std::vector<float> vmask_h = {0.0f, 0.50f, 1.0f, std::numeric_limits<float>::quiet_NaN()};
        const std::vector<float> roi_h = {0.25f, 0.25f, 0.25f, 0.25f};

        Tensor err = Tensor::from_vector(init_err, {H, W}, Device::CUDA);
        Tensor alpha = Tensor::from_vector(alpha_h, {1, H, W}, Device::CUDA);
        Tensor solid = Tensor::from_vector(solid_h, {H, W}, Device::CUDA);
        Tensor fg = Tensor::zeros({H, W}, Device::CUDA, DataType::UInt8);
        Tensor vmask = Tensor::from_vector(vmask_h, {H, W}, Device::CUDA);
        Tensor roi = Tensor::from_vector(roi_h, {H, W}, Device::CUDA);

        constexpr float kGamma = 0.60f;
        LidarPriorProjector::add_solid_hole_error_boost(
            alpha, solid, fg, err, kGamma, nullptr, &vmask, &roi);
        cudaDeviceSynchronize();

        const auto out = err.cpu().to_vector();
        // Pixel 0 (valid_mask = 0): zero boost, existing error untouched.
        EXPECT_FLOAT_EQ(out[0], 0.0f);
        // Pixel 1 (valid_mask = 0.5, roi = 0.25): init_err NOT squared, boost scaled by 0.5 * 0.25.
        EXPECT_NEAR(out[1], 0.40f + 0.50f * 0.25f * kGamma * (1.0f - 0.25f), 1e-6f);
        // Pixel 2 (valid_mask = 1.0, roi = 0.25): init_err NOT squared, boost scaled by 1.0 * 0.25.
        EXPECT_NEAR(out[2], 0.80f + 1.00f * 0.25f * kGamma * (1.0f - 0.50f), 1e-6f);
        // Pixel 3 (valid_mask = NaN): zero boost, existing error untouched.
        EXPECT_FLOAT_EQ(out[3], 0.20f);
    }

    TEST(LidarFlatProfileTest, TiledProjectionMatchesFullFrameSlicesAndResizedStillScales) {
        std::vector<float> pts;
        std::vector<float> nrms;
        for (int iy = -24; iy <= 24; ++iy) {
            for (int ix = -24; ix <= 24; ++ix) {
                const float x = static_cast<float>(ix) * 0.12f;
                const float y = static_cast<float>(iy) * 0.12f;
                // Slanted plane so depth varies across all four quadrants.
                const float z = 4.0f + 0.15f * x - 0.10f * y;
                pts.push_back(x);
                pts.push_back(y);
                pts.push_back(z);
                nrms.push_back(-0.147f);
                nrms.push_back(0.098f);
                nrms.push_back(-0.984f);
            }
        }
        const size_t n = pts.size() / 3;
        LidarPriorProjector proj;
        ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA),
                                    Tensor::from_vector(nrms, {n, 3}, Device::CUDA)));

        Camera cam = make_pinhole_camera(128, 128, 100.0f, 100.0f, 64.0f, 64.0f);
        Tensor full_depth, full_normal;
        ASSERT_TRUE(proj.project(cam, 128, 128, full_depth, full_normal));
        cudaDeviceSynchronize();
        const auto fd = full_depth.cpu().to_vector();
        const auto fn = full_normal.cpu().to_vector();

        int valid_pixels = 0;
        for (int ty = 0; ty < 2; ++ty) {
            for (int tx = 0; tx < 2; ++tx) {
                const int x0 = tx * 64;
                const int y0 = ty * 64;
                Tensor tile_depth, tile_normal;
                ASSERT_TRUE(proj.project(cam, 64, 64, tile_depth, tile_normal, nullptr, x0, y0, 128, 128));
                cudaDeviceSynchronize();
                const auto td = tile_depth.cpu().to_vector();
                const auto tn = tile_normal.cpu().to_vector();
                for (int y = 0; y < 64; ++y) {
                    for (int x = 0; x < 64; ++x) {
                        const size_t ti = static_cast<size_t>(y) * 64 + x;
                        const size_t fi = static_cast<size_t>(y0 + y) * 128 + (x0 + x);
                        EXPECT_NEAR(td[ti], fd[fi], 1e-4f) << "tile(" << tx << "," << ty << ") px(" << x << "," << y << ")";
                        if (fd[fi] > 0.0f)
                            ++valid_pixels;
                        for (int c = 0; c < 3; ++c) {
                            EXPECT_NEAR(tn[static_cast<size_t>(c) * 64 * 64 + ti],
                                        fn[static_cast<size_t>(c) * 128 * 128 + fi], 1e-4f);
                        }
                    }
                }
            }
        }
        EXPECT_GT(valid_pixels, 1000);

        // Resized full-frame render (full_width=0, full_height=0) must still scale the full 128x128 FOV down to 64x64.
        Tensor half_depth, half_normal;
        ASSERT_TRUE(proj.project(cam, 64, 64, half_depth, half_normal));
        cudaDeviceSynchronize();
        const auto hd = half_depth.cpu().to_vector();
        // Bottom-right quadrant of resized full frame should see the bottom-right slanted depth (~4 + 0.15*x - 0.10*y),
        // matching pixel (96, 96) of the 128x128 full frame (whereas tile(0,0) only saw top-left!).
        EXPECT_GT(hd[48 * 64 + 48], 0.0f);
        EXPECT_NEAR(hd[48 * 64 + 48], fd[96 * 128 + 96], 0.15f);
    }

    TEST(LidarFlatProfileTest, PinholeSolidDepthWritesCameraZOffAxis) {
        // Dense planar wall at Z = 10.0m spanning wide FOV so corners have radial distance >> 10.0m.
        std::vector<float> pts;
        std::vector<float> nrms;
        for (int iy = -60; iy <= 60; ++iy) {
            for (int ix = -60; ix <= 60; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.12f);
                pts.push_back(static_cast<float>(iy) * 0.12f);
                pts.push_back(10.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(-1.0f);
            }
        }
        const size_t n = pts.size() / 3;
        LidarPriorProjector proj;
        ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA),
                                    Tensor::from_vector(nrms, {n, 3}, Device::CUDA)));

        auto cam = std::make_shared<Camera>(make_pinhole_camera(128, 128, 100.0f, 100.0f, 64.0f, 64.0f));
        const std::vector<std::shared_ptr<Camera>> cams{cam};
        ASSERT_GT(proj.set_camera_corridor(cams), 0u);
        ASSERT_GT(proj.build_solid_field(cams), 100u);

        Tensor solid_depth;
        ASSERT_TRUE(proj.project_solid_depth_only(*cam, 128, 128, solid_depth));
        cudaDeviceSynchronize();
        const auto sd = solid_depth.cpu().to_vector();

        // Off-axis corner at (114, 114): rx = ry = (114.5 - 64)/100 = 0.505 -> radial distance = 10 * sqrt(1 + 2*0.505^2) = 12.29m.
        // Pinhole solid depth MUST record camera Z = 10.0m, NOT radial 12.29m.
        const float corner_depth = sd[114 * 128 + 114];
        EXPECT_NEAR(corner_depth, 10.0f, 0.15f);
        EXPECT_LT(corner_depth, 11.0f);
    }

    TEST(LidarFlatProfileTest, SkyBwdRefinementBeforeSealPreventsContradiction) {
        constexpr int h = 32, w = 32;
        const size_t px = static_cast<size_t>(h) * w;
        // Bottom half has solid LiDAR wall at 5m; top half is empty (0).
        std::vector<float> solid_vals(px, 0.0f);
        std::vector<uint8_t> fg_render_vals(px, 0);
        std::vector<uint8_t> fg_bwd_vals(px, 0);
        // Mono depth marks top-left quadrant as finite foreground (3m), top-right as sky (0).
        std::vector<float> mono_vals(px, 0.0f);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = static_cast<size_t>(y) * w + x;
                if (y >= h / 2) {
                    solid_vals[i] = 5.0f;
                    fg_render_vals[i] = 255;
                    fg_bwd_vals[i] = 255;
                } else if (x < w / 2) {
                    mono_vals[i] = 3.0f;
                }
            }
        }
        auto solid = Tensor::from_vector(solid_vals, {size_t{h}, size_t{w}}, Device::CUDA);
        auto fg_render = make_u8_cuda_tensor(fg_render_vals, {size_t{h}, size_t{w}});
        auto fg_bwd = make_u8_cuda_tensor(fg_bwd_vals, {size_t{h}, size_t{w}});
        auto mono = Tensor::from_vector(mono_vals, {size_t{h}, size_t{w}}, Device::CUDA);

        // Refining fg_bwd BEFORE building the foreground seal mask ensures no pixel
        // can end up with bwd == 255 (protected) AND seal_depth == -2.0f (sky carve).
        refine_sky_bwd_mask_with_mono_depth(mono, fg_bwd, /*erode_radius=*/2, nullptr);
        Tensor seal_mask, seal_depth;
        LidarPriorProjector::build_foreground_seal_mask(solid, fg_render, fg_bwd, seal_mask, seal_depth);
        cudaDeviceSynchronize();

        const auto bwd_cpu = fg_bwd.cpu();
        const auto* bwd_ptr = bwd_cpu.ptr<uint8_t>();
        const auto seal_cpu = seal_depth.cpu().to_vector();
        int contradictions = 0;
        int sky_carve_pixels = 0;
        for (size_t i = 0; i < px; ++i) {
            if (seal_cpu[i] < -1.5f) {
                ++sky_carve_pixels;
                if (bwd_ptr[i] != 0u) {
                    ++contradictions;
                }
            }
        }
        EXPECT_EQ(contradictions, 0);
        EXPECT_GT(sky_carve_pixels, 0);
    }

    TEST(LidarFlatProfileTest, OrientedNormalsExportConfidenceAndRejectBackFacingOnly) {
        // Planar wall at Z = 4.0m:
        // - Left half: explicitly BACK-FACING oriented normals (0, 0, +1) -> must be back-face culled.
        // - Center strip: explicitly FRONT-FACING oriented normals (0, 0, -1) -> must splat with high confidence.
        // - Right half: UNORIENTED (0, 0, 0) normals -> per-surfel surfel_oriented_[i]==0 must prevent
        //   false back-face culling (PCA normal flips toward camera and produces valid depth/normal/confidence).
        std::vector<float> pts;
        std::vector<float> nrms;
        for (int iy = -20; iy <= 20; ++iy) {
            for (int ix = -24; ix <= 24; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.08f);
                pts.push_back(static_cast<float>(iy) * 0.08f);
                pts.push_back(4.0f);
                if (ix < -8) {
                    nrms.push_back(0.0f);
                    nrms.push_back(0.0f);
                    nrms.push_back(1.0f); // back-facing (away from camera at origin)
                } else if (ix <= 8) {
                    nrms.push_back(0.0f);
                    nrms.push_back(0.0f);
                    nrms.push_back(-1.0f); // front-facing
                } else {
                    nrms.push_back(0.0f);
                    nrms.push_back(0.0f);
                    nrms.push_back(0.0f); // unoriented
                }
            }
        }
        const size_t n = pts.size() / 3;
        LidarPriorProjector proj;
        ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA),
                                    Tensor::from_vector(nrms, {n, 3}, Device::CUDA)));
        auto cam = make_pinhole_camera(64, 64, 60.0f, 60.0f, 32.0f, 32.0f);
        Tensor depth_out, normal_out, conf_out;
        ASSERT_TRUE(proj.project(cam, 64, 64, depth_out, normal_out, nullptr, 0, 0, 0, 0, &conf_out));
        cudaDeviceSynchronize();
        ASSERT_TRUE(conf_out.is_valid());
        const auto depth = depth_out.cpu().to_vector();
        const auto conf = conf_out.cpu().to_vector();
        const auto nrm = normal_out.cpu().to_vector();
        // Left (back-facing oriented): culled (depth == 0, conf == 0).
        const size_t left_i = 32 * 64 + 10;
        EXPECT_EQ(depth[left_i], 0.0f);
        EXPECT_EQ(conf[left_i], 0.0f);
        // Center (front-facing oriented): valid depth ~ 4m, high confidence, normal (0, 0, -1).
        const size_t mid_i = 32 * 64 + 32;
        EXPECT_NEAR(depth[mid_i], 4.0f, 0.1f);
        EXPECT_GT(conf[mid_i], 0.5f);
        EXPECT_LE(conf[mid_i], 1.0f);
        EXPECT_NEAR(nrm[2 * 64 * 64 + mid_i], -1.0f, 0.1f);
        // Right (unoriented): NOT culled despite oriented_normals_ being globally true; normal faces camera.
        const size_t right_i = 32 * 64 + 54;
        EXPECT_NEAR(depth[right_i], 4.0f, 0.1f);
        EXPECT_GT(conf[right_i], 0.5f);
        EXPECT_NEAR(nrm[2 * 64 * 64 + right_i], -1.0f, 0.1f);
    }

    TEST(LidarFlatProfileTest, EquirectangularLidarSplatWrapsAcrossSeam) {
        // Dense vertical patch straddling the equirectangular wrap seam at -Z (yaw = +/- pi).
        std::vector<float> pts;
        std::vector<float> nrms;
        for (int iy = -10; iy <= 10; ++iy) {
            for (int ix = -10; ix <= 10; ++ix) {
                pts.push_back(static_cast<float>(ix) * 0.04f);
                pts.push_back(static_cast<float>(iy) * 0.04f);
                pts.push_back(-3.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(1.0f);
            }
        }
        const size_t n = pts.size() / 3;
        LidarPriorProjector proj;
        ASSERT_TRUE(proj.initialize(Tensor::from_vector(pts, {n, 3}, Device::CUDA),
                                    Tensor::from_vector(nrms, {n, 3}, Device::CUDA)));
        Tensor R = Tensor::eye(3, Device::CPU);
        Tensor T = Tensor::zeros({3}, Device::CPU);
        Camera equirect(R, T, 0.0f, 0.0f, 0.0f, 0.0f, Tensor(), Tensor(),
                        CameraModelType::EQUIRECTANGULAR, "eq.png", {}, {}, 128, 64, 0, 1);
        (void)equirect.world_view_transform();
        Tensor depth_out, normal_out;
        ASSERT_TRUE(proj.project(equirect, 128, 64, depth_out, normal_out));
        cudaDeviceSynchronize();
        const auto d = depth_out.cpu().to_vector();
        // Both sides of the seam (x = 0 and x = 127 at equator y = 32) must receive depth ~ 3.0m.
        EXPECT_NEAR(d[32 * 128 + 0], 3.0f, 0.2f);
        EXPECT_NEAR(d[32 * 128 + 127], 3.0f, 0.2f);
    }

    TEST(LidarFlatProfileTest, GeometryFrozenTracksFreezeAllButColors) {
        param::OptimizationParameters opt;
        EXPECT_FALSE(opt.geometry_frozen());
        opt.freeze_all_but_colors();
        EXPECT_TRUE(opt.geometry_frozen());
    }

    TEST(LidarFlatProfileTest, EnclosureNoReturnFractionDistinguishesClosedBoxFromOpenBox) {
        auto build_box = [](const bool include_ceiling) {
            std::vector<float> pts;
            constexpr float step = 0.04f;
            auto add_face = [&](int fixed_axis, float fixed_val) {
                for (int a = -35; a <= 35; ++a) {
                    for (int b = -35; b <= 35; ++b) {
                        float p[3] = {0.0f, 0.0f, 0.0f};
                        p[fixed_axis] = fixed_val;
                        p[(fixed_axis + 1) % 3] = static_cast<float>(a) * step;
                        p[(fixed_axis + 2) % 3] = static_cast<float>(b) * step;
                        pts.push_back(p[0]);
                        pts.push_back(p[1]);
                        pts.push_back(p[2]);
                    }
                }
            };
            add_face(0, -1.4f);
            add_face(0, +1.4f);
            add_face(2, -1.4f);
            add_face(2, +1.4f);
            add_face(1, +1.4f); // floor (+Y down)
            if (include_ceiling) {
                add_face(1, -1.4f); // ceiling (-Y up)
            }
            return pts;
        };

        // Cameras inside the box looking horizontally & slightly upward.
        std::vector<std::shared_ptr<Camera>> cams;
        const std::vector<std::array<float, 9>> rots = {
            {1, 0, 0, 0, 1, 0, 0, 0, 1},
            {-1, 0, 0, 0, 1, 0, 0, 0, -1},
            {1, 0, 0, 0, 0, 1, 0, -1, 0}, // looking straight up at ceiling (-Y)
            {0, 0, 1, 0, 1, 0, -1, 0, 0},
        };
        for (size_t i = 0; i < rots.size(); ++i) {
            Tensor R = Tensor::from_vector(std::vector<float>(rots[i].begin(), rots[i].end()), {3, 3}, Device::CPU);
            Tensor T = Tensor::zeros({3}, Device::CPU);
            auto cam = std::make_shared<Camera>(
                R, T, 90.0f, 90.0f, 64.0f, 64.0f,
                Tensor(), Tensor(), CameraModelType::PINHOLE,
                "cam.png", "", "", 128, 128, static_cast<int>(i), 1);
            (void)cam->world_view_transform();
            cams.push_back(std::move(cam));
        }

        const auto closed_pts = build_box(true);
        LidarPriorProjector closed_proj;
        ASSERT_TRUE(closed_proj.initialize(
            Tensor::from_vector(closed_pts, {closed_pts.size() / 3, 3}, Device::CUDA), Tensor()));
        const auto closed_stats = closed_proj.measure_no_return_fraction(cams, false, 1, 128, false, 0.5f, nullptr, 16, 128);
        EXPECT_EQ(closed_stats.views_sampled, 4u);
        EXPECT_EQ(closed_stats.total_valid_pixels, 4u * 128u * 128u);
        EXPECT_LT(closed_stats.no_return_fraction, 0.01f);
        EXPECT_LT(closed_stats.max_view_no_return_fraction, 0.01f);

        const auto open_pts = build_box(false);
        LidarPriorProjector open_proj;
        ASSERT_TRUE(open_proj.initialize(
            Tensor::from_vector(open_pts, {open_pts.size() / 3, 3}, Device::CUDA), Tensor()));
        const auto open_stats = open_proj.measure_no_return_fraction(cams, false, 1, 128, false, 0.5f, nullptr, 16, 128);
        EXPECT_EQ(open_stats.views_sampled, 4u);
        EXPECT_GT(open_stats.no_return_fraction, 0.15f);
        EXPECT_GT(open_stats.max_view_no_return_fraction, 0.50f);

        // 1 open view diluted among 120 views (max_views=128): pooled no-return falls below 0.01,
        // proving max_view_no_return_fraction (> 0.50) independently catches the aperture.
        std::vector<std::shared_ptr<Camera>> diluted_cams;
        for (int i = 0; i < 119; ++i)
            diluted_cams.push_back(cams[0]); // looking horizontally at closed wall
        diluted_cams.push_back(cams[2]);     // looking straight up through open ceiling
        const auto diluted_stats = open_proj.measure_no_return_fraction(diluted_cams, false, 1, 128, false, 0.5f, nullptr, 128, 128);
        EXPECT_EQ(diluted_stats.views_sampled, 120u);
        EXPECT_LT(diluted_stats.no_return_fraction, 0.01f);
        EXPECT_GT(diluted_stats.max_view_no_return_fraction, 0.50f);

        // Alternating 96-camera multi-camera rig (even=wall, odd=sky) with max_views=48:
        // fixed stride would select only even views; golden-ratio sampling must catch odd sky views.
        std::vector<std::shared_ptr<Camera>> rig_cams;
        rig_cams.reserve(96);
        for (int i = 0; i < 96; ++i)
            rig_cams.push_back((i % 2 == 0) ? cams[0] : cams[2]);
        const std::array<float, 3> up_neg_y = {0.0f, -1.0f, 0.0f};
        const auto rig_stats = open_proj.measure_no_return_fraction(
            rig_cams, false, 1, 128, false, 0.5f, nullptr, 48, 128, &up_neg_y);
        EXPECT_EQ(rig_stats.views_sampled, 48u);
        EXPECT_GT(rig_stats.no_return_fraction, 0.15f);
        EXPECT_GT(rig_stats.max_view_no_return_fraction, 0.50f);

        // Masked cameras (binarized UInt8 {0, 1} ignore mask): must count exact retained pixels
        // (4 * 96 * 128 = 49152), exclude fully masked cameras from views_sampled, and not leak cache.
        std::vector<uint8_t> mask_h(128 * 128, 255u);
        for (int y = 0; y < 32; ++y) {
            for (int x = 0; x < 128; ++x)
                mask_h[y * 128 + x] = 0u;
        }
        for (auto& c : cams) {
            c->set_mask_tensor(make_u8_cuda_tensor(mask_h, {128, 128}).cpu());
        }
        const auto masked_closed = closed_proj.measure_no_return_fraction(
            cams, /*apply_ignore_masks=*/true, 1, 128, false, 0.5f, nullptr, 16, 128);
        EXPECT_EQ(masked_closed.views_sampled, 4u);
        EXPECT_EQ(masked_closed.total_valid_pixels, 4u * 96u * 128u);
        EXPECT_LT(masked_closed.no_return_fraction, 0.01f);
        for (const auto& c : cams) {
            EXPECT_FALSE(c->has_cached_mask());
        }

        // 1 informative camera + 3 fully ignored cameras must report views_sampled == 1 (< 4).
        std::vector<uint8_t> zero_mask_h(128 * 128, 0u);
        for (size_t i = 1; i < cams.size(); ++i) {
            cams[i]->set_mask_tensor(make_u8_cuda_tensor(zero_mask_h, {128, 128}).cpu());
        }
        const auto sparse_masked = closed_proj.measure_no_return_fraction(
            cams, /*apply_ignore_masks=*/true, 1, 128, false, 0.5f, nullptr, 16, 128);
        EXPECT_EQ(sparse_masked.views_sampled, 1u);
        EXPECT_EQ(sparse_masked.total_valid_pixels, 96u * 128u);
    }

    TEST(LidarFlatProfileTest, MatchedTransmittancePenalty) {
        // 5 pixels:
        //   0: near-black (d=0.04 -> s=1.0), T=0.03 (alpha=0.97) -> zero penalty
        //   1: near-black (d=0.04 -> s=1.0), T=0.125 (alpha=0.875 -> u=0.5, g_t=0.5) -> -0.5*w*sup
        //   2: transition (d=0.11 -> s=0.5), T=0.35 (alpha=0.65 -> g_t=1.0) -> -0.5*w*sup
        //   3: mid-gray   (d=0.50 -> s=0.0), T=0.80 (alpha=0.20 -> g_t=1.0) -> zero penalty
        //   4: NaN channel (r=NaN, g=0, b=0), T=0.80 -> must NOT pass < 0.14 gate -> zero penalty
        constexpr size_t kN = 5;
        std::vector<float> gt_f(3 * kN, 0.50f);
        auto set_rgb = [&](size_t i, float r, float g, float b) {
            gt_f[0 * kN + i] = r;
            gt_f[1 * kN + i] = g;
            gt_f[2 * kN + i] = b;
        };
        set_rgb(0, 0.03f, 0.02f, 0.04f);
        set_rgb(1, 0.01f, 0.03f, 0.02f);
        set_rgb(2, 0.11f, 0.05f, 0.05f);
        set_rgb(3, 0.50f, 0.40f, 0.30f);
        set_rgb(4, std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f);

        const std::vector<float> alpha_v = {0.97f, 0.875f, 0.65f, 0.20f, 0.20f};
        const std::vector<float> support_v = {1.0f, 0.5f, 0.8f, 1.0f, 1.0f};
        const std::vector<float> base_grad = {0.10f, 0.20f, -0.30f, 0.40f, 0.50f};
        constexpr float kWeight = 0.25f;

        Tensor gt = Tensor::from_vector(gt_f, {3, 1, kN}, Device::CUDA);
        Tensor alpha = Tensor::from_vector(alpha_v, {1, kN}, Device::CUDA);
        Tensor support = Tensor::from_vector(support_v, {1, kN}, Device::CUDA);
        Tensor grad_alpha = Tensor::from_vector(base_grad, {1, kN}, Device::CUDA);

        kernels::launch_solid_color_transmittance_penalty(
            gt.data_ptr(), /*gt_is_u8=*/false, alpha.ptr<float>(), support.ptr<float>(),
            grad_alpha.ptr<float>(), kN, 0.0f, 0.0f, 0.0f, kWeight);
        cudaDeviceSynchronize();
        auto ga = grad_alpha.cpu().to_vector();
        EXPECT_NEAR(ga[0], base_grad[0], 1e-6f);                                // T=0.03 <= 0.05 -> untouched
        EXPECT_NEAR(ga[1], base_grad[1] - kWeight * 0.5f * 1.0f * 0.5f, 1e-5f); // T=0.125, s=1, sup=0.5
        EXPECT_NEAR(ga[2], base_grad[2] - kWeight * 0.8f * 0.5f * 1.0f, 1e-4f); // T=0.35, s=0.5, sup=0.8
        EXPECT_NEAR(ga[3], base_grad[3], 1e-6f);                                // unmatched color -> untouched
        EXPECT_NEAR(ga[4], base_grad[4], 1e-6f);                                // NaN channel -> untouched

        // UInt8 path over white background (bg=[1,1,1]), null support, overwrite mode (accumulate=false)
        // starting from non-zero garbage values to verify every pixel is written cleanly:
        std::vector<uint8_t> gt_u8_v(3 * 4, 0u);
        auto set_u8 = [&](int x, uint8_t r, uint8_t g, uint8_t b) {
            gt_u8_v[0 * 4 + x] = r;
            gt_u8_v[1 * 4 + x] = g;
            gt_u8_v[2 * 4 + x] = b;
        };
        set_u8(0, 250, 248, 252);
        set_u8(1, 250, 248, 252);
        set_u8(2, 10, 12, 8);
        set_u8(3, 255, 255, 255);
        Tensor gt_u8 = make_u8_cuda_tensor(gt_u8_v, {3, 1, 4});
        Tensor alpha_u8 = Tensor::from_vector({0.97f, 0.75f, 0.20f, 0.80f}, {1, 4}, Device::CUDA);
        Tensor grad_u8 = Tensor::full({1, 4}, 99.0f, Device::CUDA);

        kernels::launch_solid_color_transmittance_penalty(
            gt_u8.data_ptr(), /*gt_is_u8=*/true, alpha_u8.ptr<float>(), /*support=*/nullptr,
            grad_u8.ptr<float>(), 4u, 1.0f, 1.0f, 1.0f, kWeight, /*accumulate=*/false);
        cudaDeviceSynchronize();
        auto gu = grad_u8.cpu().to_vector();
        EXPECT_NEAR(gu[0], 0.0f, 1e-6f);     // T=0.03 <= 0.05 -> overwritten to 0
        EXPECT_NEAR(gu[1], -kWeight, 1e-5f); // T=0.25, full weight
        EXPECT_NEAR(gu[2], 0.0f, 1e-6f);     // unmatched dark pixel on white bg -> overwritten to 0
        EXPECT_NEAR(gu[3], -kWeight, 1e-5f); // T=0.20 boundary -> u=1, full weight
    }

    TEST(LidarFlatProfileTest, LidarProjectorCompactionOptionalNormalAndScratchBorrow) {
        // Mixed-depth geometry: slanted background wall (z = 3.2 + 0.35*x - 0.25*y) partially
        // occluded by a closer tilted foreground plane (z = 1.5 + 0.15*x). ~90k points populate
        // compact voxel shells so compaction shrinks fine/coarse hash tables while preserving
        // voxel counts, support-shell decisions, solid-field classification, and projected depth.
        std::vector<float> pts;
        pts.reserve(100000 * 3);
        for (int iy = -140; iy < 140; ++iy) {
            for (int ix = -140; ix < 140; ++ix) {
                const float x = static_cast<float>(ix) * 0.012f;
                const float y = static_cast<float>(iy) * 0.012f;
                const float z = 3.2f + 0.35f * x - 0.25f * y;
                pts.push_back(x);
                pts.push_back(y);
                pts.push_back(z);
            }
        }
        for (int iy = -55; iy < 55; ++iy) {
            for (int ix = -55; ix < 55; ++ix) {
                const float x = static_cast<float>(ix) * 0.008f - 0.25f;
                const float y = static_cast<float>(iy) * 0.008f + 0.10f;
                const float z = 1.5f + 0.15f * x;
                pts.push_back(x);
                pts.push_back(y);
                pts.push_back(z);
            }
        }
        const size_t n_pts = pts.size() / 3;
        ASSERT_EQ(n_pts, 280u * 280u + 110u * 110u);

        const Tensor pts_gpu = Tensor::from_vector(pts, {n_pts, 3}, Device::CUDA);

        LidarPriorProjector::Config cfg_compact{};
        cfg_compact.radius_scale = 1.4f;
        cfg_compact.min_radius = 0.03f;
        cfg_compact.compact_voxel_hash = true;

        LidarPriorProjector::Config cfg_orig = cfg_compact;
        cfg_orig.compact_voxel_hash = false;

        LidarPriorProjector projector;
        LidarPriorProjector projector_uncompacted;
        ASSERT_TRUE(projector.initialize(pts_gpu, Tensor(), cfg_compact));
        ASSERT_TRUE(projector_uncompacted.initialize(pts_gpu, Tensor(), cfg_orig));

        EXPECT_EQ(projector.voxel_hash_overflow_count(), 0u);
        EXPECT_EQ(projector_uncompacted.voxel_hash_overflow_count(), 0u);
        EXPECT_LT(projector.fine_hash_capacity(), projector_uncompacted.fine_hash_capacity());
        EXPECT_LT(projector.coarse_hash_capacity(), projector_uncompacted.coarse_hash_capacity());
        EXPECT_EQ(projector.fine_surfel_count(), projector_uncompacted.fine_surfel_count());
        EXPECT_EQ(projector.coarse_surfel_count(), projector_uncompacted.coarse_surfel_count());
        EXPECT_GT(projector.fine_surfel_count(), 1000u);
        EXPECT_GT(projector.coarse_surfel_count(), 100u);

        // Compare solid-field counts between compacted and uncompacted hash tables.
        std::vector<std::shared_ptr<Camera>> cams;
        cams.push_back(std::make_shared<Camera>(make_pinhole_camera(96, 96, 90.0f, 90.0f, 48.0f, 48.0f)));
        const size_t solid_compact = projector.build_solid_field(cams, nullptr, 4, 96);
        const size_t solid_orig = projector_uncompacted.build_solid_field(cams, nullptr, 4, 96);
        EXPECT_EQ(solid_compact, solid_orig);
        EXPECT_FALSE(projector.has_sweep_buffers());

        // Support shell must match between compacted and uncompacted: preserve on-plane splats
        // (both foreground and slanted background) and kill an off-surface floater.
        Tensor means_c = Tensor::from_vector(
            {-0.25f, 0.10f, 1.5f + 0.15f * (-0.25f) + 0.005f,
             0.60f, -0.40f, 3.2f + 0.35f * 0.60f - 0.25f * (-0.40f) + 0.005f,
             0.0f, 0.0f, 9.0f},
            {3, 3}, Device::CUDA);
        Tensor means_u = means_c.clone();
        Tensor raw_op_c = Tensor::from_vector({2.0f, 2.0f, 2.0f}, {3, 1}, Device::CUDA);
        Tensor raw_op_u = raw_op_c.clone();
        Tensor scales_c = Tensor::full({3, 3}, std::log(0.02f), Device::CUDA);
        Tensor scales_u = scales_c.clone();
        Tensor rots_c = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f},
            {3, 4}, Device::CUDA);
        Tensor rots_u = rots_c.clone();
        Tensor frozen = Tensor::zeros_bool({3}, Device::CUDA);
        Tensor deleted = Tensor::zeros_bool({3}, Device::CUDA);
        const size_t killed_c = projector.enforce_support_shell(
            means_c, raw_op_c, scales_c, rots_c, frozen, deleted, /*allow_distant_sky=*/false, nullptr,
            /*project_surface=*/true, /*readback_count=*/true);
        const size_t killed_u = projector_uncompacted.enforce_support_shell(
            means_u, raw_op_u, scales_u, rots_u, frozen, deleted, /*allow_distant_sky=*/false, nullptr,
            /*project_surface=*/true, /*readback_count=*/true);
        EXPECT_EQ(killed_c, 1u);
        EXPECT_EQ(killed_u, 1u);

        // Compare compacted vs uncompacted and full vs optional-normal projection on mixed-depth
        // geometry (atomicAdd reductions permit tiny FP reduction rounding, not strict bitwise equality).
        Camera cam = make_pinhole_camera(96, 96, 90.0f, 90.0f, 48.0f, 48.0f);
        Tensor depth_c_full, normal_c_full, conf_c_full, depth_c_only;
        Tensor depth_u_full, normal_u_full, conf_u_full;
        ASSERT_TRUE(projector.project(cam, 96, 96, depth_c_full, normal_c_full, nullptr, 0, 0, 0, 0, &conf_c_full));
        ASSERT_TRUE(projector.project(cam, 96, 96, depth_c_only, nullptr, nullptr, 0, 0, 0, 0, nullptr));
        ASSERT_TRUE(projector_uncompacted.project(
            cam, 96, 96, depth_u_full, normal_u_full, nullptr, 0, 0, 0, 0, &conf_u_full));
        cudaDeviceSynchronize();
        const auto d_c_full = depth_c_full.cpu().to_vector();
        const auto d_c_only = depth_c_only.cpu().to_vector();
        const auto d_u_full = depth_u_full.cpu().to_vector();
        ASSERT_EQ(d_c_full.size(), d_u_full.size());
        ASSERT_EQ(d_c_full.size(), d_c_only.size());
        size_t nonzero = 0;
        size_t near_count = 0;
        size_t far_count = 0;
        float min_d = 1e9f, max_d = 0.0f;
        for (size_t i = 0; i < d_c_full.size(); ++i) {
            EXPECT_EQ(d_c_full[i] == 0.0f, d_u_full[i] == 0.0f) << i;
            EXPECT_EQ(d_c_full[i] == 0.0f, d_c_only[i] == 0.0f) << i;
            EXPECT_NEAR(d_c_full[i], d_u_full[i], 1e-4f) << i;
            EXPECT_NEAR(d_c_full[i], d_c_only[i], 1e-4f) << i;
            if (d_c_only[i] > 0.0f) {
                ++nonzero;
                min_d = std::min(min_d, d_c_only[i]);
                max_d = std::max(max_d, d_c_only[i]);
                if (d_c_only[i] < 2.0f)
                    ++near_count;
                else if (d_c_only[i] > 2.8f)
                    ++far_count;
            }
        }
        EXPECT_GT(nonzero, 1000u);
        EXPECT_GT(near_count, 100u);
        EXPECT_GT(far_count, 500u);
        EXPECT_GT(max_d - min_d, 1.5f);

        // Early exit in sweep_freespace_floaters (swept_views < min_violations) must allocate
        // scratch and then release all temporary sweep and freespace buffers via scope-exit guard.
        const size_t swept_early = projector.sweep_freespace_floaters(
            cams, means_c, raw_op_c, frozen, deleted, /*max_views=*/1, /*max_sweep_dim=*/64,
            /*min_violations=*/3, /*logit_penalty=*/-2.0f);
        EXPECT_EQ(swept_early, 0u);
        EXPECT_FALSE(projector.has_sweep_buffers());
        EXPECT_FALSE(projector.has_freespace_buffers());

        // Scratch borrow must return non-overlapping zero-copy views and reject out-of-bounds slices.
        constexpr size_t kPix = 96u * 96u;
        auto slice_a = projector.borrow_projection_scratch(0, {3, 96, 96});
        auto slice_b = projector.borrow_projection_scratch(3 * kPix, {96, 96});
        auto slice_oob = projector.borrow_projection_scratch(6 * kPix, {2, 96, 96});
        ASSERT_TRUE(slice_a.is_valid());
        ASSERT_TRUE(slice_b.is_valid());
        EXPECT_FALSE(slice_oob.is_valid());
        EXPECT_EQ(slice_b.ptr<float>(), slice_a.ptr<float>() + 3 * kPix);
    }

} // namespace
