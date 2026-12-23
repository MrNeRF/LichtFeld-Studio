/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/environment.hpp"
#include "core/error.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "optimizer/adam_optimizer.hpp"
#include "training/rasterization/gsplat/Ops.h"
#include "training/rasterization/gsplat_rasterizer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cuda.h>
#include <cuda_runtime.h>
#include <filesystem>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace lfs::core;
using namespace lfs::training;

namespace {

    bool has_cuda_device() {
        int device_count = 0;
        const cudaError_t status = cudaGetDeviceCount(&device_count);
        if (status != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return device_count > 0;
    }

#define REQUIRE_CUDA_DEVICE()                 \
    do {                                      \
        if (!has_cuda_device()) {             \
            GTEST_SKIP() << "No CUDA device"; \
        }                                     \
    } while (false)

    struct ScopedEnv {
        std::string name;
        std::optional<std::string> prior;

        ScopedEnv(std::string key, const std::string& value)
            : name(std::move(key)),
              prior(environment::value(name.c_str())) {
            (void)environment::set_value(name.c_str(), value);
        }

        ~ScopedEnv() {
            (void)environment::set_value(name.c_str(), prior.value_or(""));
        }
    };

    struct ScopedCudaStream {
        cudaStream_t handle = nullptr;

        ScopedCudaStream() {
            EXPECT_EQ(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), cudaSuccess);
        }

        ~ScopedCudaStream() {
            if (handle) {
                (void)cudaStreamSynchronize(handle);
                CudaMemoryPool::instance().release_stream(handle);
                (void)cudaStreamDestroy(handle);
            }
        }
    };

    float max_abs_diff(const Tensor& a, const Tensor& b) {
        auto ac = a.to(Device::CPU).contiguous();
        auto bc = b.to(Device::CPU).contiguous();
        if (ac.numel() != bc.numel()) {
            ADD_FAILURE() << "Float tensor size mismatch: " << ac.numel() << " vs " << bc.numel();
            return std::numeric_limits<float>::infinity();
        }
        const float* pa = ac.ptr<float>();
        const float* pb = bc.ptr<float>();
        float m = 0.f;
        for (size_t i = 0; i < ac.numel(); ++i) {
            if (!std::isfinite(pa[i]) || !std::isfinite(pb[i])) {
                ADD_FAILURE() << "Non-finite float at index " << i
                              << " (a=" << pa[i] << ", b=" << pb[i] << ")";
                return std::numeric_limits<float>::infinity();
            }
            m = std::max(m, std::abs(pa[i] - pb[i]));
        }
        return m;
    }

    float max_rel_diff(const Tensor& a, const Tensor& b) {
        auto ac = a.to(Device::CPU).contiguous();
        auto bc = b.to(Device::CPU).contiguous();
        if (ac.numel() != bc.numel()) {
            ADD_FAILURE() << "Float tensor size mismatch: " << ac.numel() << " vs " << bc.numel();
            return std::numeric_limits<float>::infinity();
        }
        const float* pa = ac.ptr<float>();
        const float* pb = bc.ptr<float>();
        float max_abs = 0.f;
        float max_diff = 0.f;
        for (size_t i = 0; i < ac.numel(); ++i) {
            if (!std::isfinite(pa[i]) || !std::isfinite(pb[i])) {
                ADD_FAILURE() << "Non-finite float at index " << i
                              << " (a=" << pa[i] << ", b=" << pb[i] << ")";
                return std::numeric_limits<float>::infinity();
            }
            max_abs = std::max(max_abs, std::abs(pa[i]));
            max_diff = std::max(max_diff, std::abs(pa[i] - pb[i]));
        }
        return max_diff / std::max(max_abs, 1e-8f);
    }

    struct ScopedArenaFrame {
        uint64_t frame_id = 0;
        cudaStream_t stream = nullptr;
        bool active = false;

        explicit ScopedArenaFrame(const GsplatRasterizeContext& ctx)
            : frame_id(ctx.frame_id),
              stream(ctx.stream),
              active(true) {}

        void dismiss() noexcept { active = false; }

        ~ScopedArenaFrame() {
            if (active) {
                GlobalArenaManager::instance().get_arena().end_frame(frame_id, stream);
            }
        }
    };

    double max_rel_diff_fp64_bytes(const Tensor& a, const Tensor& b) {
        auto ac = a.to(Device::CPU).contiguous();
        auto bc = b.to(Device::CPU).contiguous();
        if (ac.numel() != bc.numel() || (ac.numel() % sizeof(double)) != 0u) {
            ADD_FAILURE() << "FP64 byte tensor size mismatch: " << ac.numel() << " vs " << bc.numel();
            return std::numeric_limits<double>::infinity();
        }
        const size_t n = ac.numel() / sizeof(double);
        const auto* pa = reinterpret_cast<const double*>(ac.data_ptr());
        const auto* pb = reinterpret_cast<const double*>(bc.data_ptr());
        double m = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(pa[i]) || !std::isfinite(pb[i])) {
                ADD_FAILURE() << "Non-finite FP64 score at index " << i
                              << " (a=" << pa[i] << ", b=" << pb[i] << ")";
                return std::numeric_limits<double>::infinity();
            }
            const double denom = std::max({1e-6, std::abs(pa[i]), std::abs(pb[i])});
            m = std::max(m, std::abs(pa[i] - pb[i]) / denom);
        }
        return m;
    }

    Camera make_model_camera(const lfs::core::CameraModelType model, const int w, const int h) {
        std::vector<float> R_data = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        std::vector<float> T_data = {0, 0, 3.0f};
        auto R = Tensor::from_blob(R_data.data(), {3, 3}, Device::CPU, DataType::Float32).to(Device::CUDA);
        auto T = Tensor::from_blob(T_data.data(), {3}, Device::CPU, DataType::Float32).to(Device::CUDA);
        Tensor radial;
        Tensor tangential;
        float fx = static_cast<float>(w) * 0.7f;
        float fy = static_cast<float>(h) * 0.7f;
        if (model == lfs::core::CameraModelType::FISHEYE) {
            fx = static_cast<float>(w) * 0.4f;
            fy = static_cast<float>(h) * 0.4f;
            radial = Tensor::from_vector({0.03f, -0.01f, 0.002f, -0.0005f}, {4}, Device::CPU);
        } else if (model == lfs::core::CameraModelType::THIN_PRISM_FISHEYE) {
            fx = static_cast<float>(w) * 0.4f;
            fy = static_cast<float>(h) * 0.4f;
            radial = Tensor::from_vector({0.02f, -0.008f, 0.001f, -0.0002f}, {4}, Device::CPU);
            tangential = Tensor::from_vector({0.001f, -0.001f, 0.0005f, -0.0005f}, {4}, Device::CPU);
        }
        return Camera(
            R, T,
            fx, fy,
            static_cast<float>(w) * 0.5f, static_cast<float>(h) * 0.5f,
            radial, tangential,
            model,
            "macro_bin_cam",
            "",
            std::filesystem::path{},
            w, h,
            0);
    }

    std::unique_ptr<SplatData> make_overlapping_splats(const int n,
                                                       const uint32_t seed,
                                                       const float log_scale_base = -2.2f,
                                                       const int sh_degree = 1) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> xy_dist(-1.4f, 1.4f);
        std::uniform_real_distribution<float> z_dist(-0.8f, 1.2f);
        std::uniform_real_distribution<float> scale_jitter(-0.4f, 0.6f);
        std::uniform_real_distribution<float> col_dist(-0.6f, 0.6f);
        std::uniform_real_distribution<float> opac_dist(-0.5f, 1.5f);
        std::normal_distribution<float> quat_dist(0.f, 1.f);

        const size_t rest_coeffs = (sh_degree > 0) ? static_cast<size_t>((sh_degree + 1) * (sh_degree + 1) - 1) : 0u;
        std::vector<float> means(static_cast<size_t>(n) * 3);
        std::vector<float> sh0(static_cast<size_t>(n) * 3);
        std::vector<float> shN(static_cast<size_t>(n) * rest_coeffs * 3);
        std::vector<float> scaling(static_cast<size_t>(n) * 3);
        std::vector<float> rotation(static_cast<size_t>(n) * 4);
        std::vector<float> opacity(static_cast<size_t>(n));

        for (int i = 0; i < n; ++i) {
            means[i * 3 + 0] = xy_dist(rng);
            means[i * 3 + 1] = xy_dist(rng);
            means[i * 3 + 2] = z_dist(rng);
            for (int c = 0; c < 3; ++c) {
                sh0[i * 3 + c] = col_dist(rng);
                scaling[i * 3 + c] = log_scale_base + scale_jitter(rng);
            }
            for (size_t k = 0; k < rest_coeffs * 3; ++k) {
                shN[static_cast<size_t>(i) * rest_coeffs * 3 + k] = col_dist(rng) * 0.25f;
            }
            float q0 = quat_dist(rng), q1 = quat_dist(rng), q2 = quat_dist(rng), q3 = quat_dist(rng);
            const float norm = std::sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            const float inv = (norm > 1e-6f) ? (1.f / norm) : 1.f;
            rotation[i * 4 + 0] = (norm > 1e-6f) ? q0 * inv : 1.f;
            rotation[i * 4 + 1] = q1 * inv;
            rotation[i * 4 + 2] = q2 * inv;
            rotation[i * 4 + 3] = q3 * inv;
            opacity[i] = opac_dist(rng);
        }

        auto means_t = Tensor::from_vector(means, {static_cast<size_t>(n), 3}, Device::CUDA);
        auto sh0_t = Tensor::from_vector(sh0, {static_cast<size_t>(n), 1, 3}, Device::CUDA);
        auto shN_t = (rest_coeffs > 0)
                         ? Tensor::from_vector(shN, {static_cast<size_t>(n), rest_coeffs, 3}, Device::CUDA)
                         : Tensor::zeros({static_cast<size_t>(n), 0, 3}, Device::CUDA);
        auto scaling_t = Tensor::from_vector(scaling, {static_cast<size_t>(n), 3}, Device::CUDA);
        auto rotation_t = Tensor::from_vector(rotation, {static_cast<size_t>(n), 4}, Device::CUDA);
        auto opacity_t = Tensor::from_vector(opacity, {static_cast<size_t>(n)}, Device::CUDA);
        auto splat = std::make_unique<SplatData>(sh_degree, means_t, sh0_t, shN_t, scaling_t, rotation_t, opacity_t, 1.0f);
        splat->set_active_sh_degree(sh_degree);
        return splat;
    }

    size_t total_vmm_bytes(const gsplat_lfs::IntersectScratchSnapshot& s) {
        return s.cum_tiles_bytes + s.isect_ids_bytes + s.isect_values_bytes +
               s.sort_ids_bytes + s.sort_values_bytes;
    }

} // namespace

TEST(GsplatMacroBinsTest, ReleasingUnusedCacheDoesNotBindCudaContext) {
    REQUIRE_CUDA_DEVICE();
    std::thread worker([] {
        CUcontext context = nullptr;
        ASSERT_EQ(cuCtxGetCurrent(&context), CUDA_SUCCESS);
        ASSERT_EQ(context, nullptr);
        EXPECT_TRUE(gsplat_lfs::release_intersect_thread_local_cache());
        ASSERT_EQ(cuCtxGetCurrent(&context), CUDA_SUCCESS);
        EXPECT_EQ(context, nullptr);
    });
    worker.join();
}

TEST(GsplatMacroBinsTest, ParityAcrossMacroBinsAndCameraModels) {
    REQUIRE_CUDA_DEVICE();
    constexpr int W = 137;
    constexpr int H = 99;
    constexpr int N = 600;

    auto splat = make_overlapping_splats(N, 42u, -2.0f, 1);
    AdamConfig cfg;
    cfg.lr = 1e-3f;
    cfg.initial_capacity = N;
    AdamOptimizer opt(*splat, cfg);
    opt.allocate_gradients(N);

    auto bg = Tensor::from_vector({0.15f, 0.25f, 0.35f}, {3}, Device::CUDA);
    auto grad_img = Tensor::full({3, H, W}, 0.6f, Device::CUDA);
    auto grad_alpha = Tensor::full({1, H, W}, 0.25f, Device::CUDA);
    auto err_map = Tensor::full({H, W}, 0.3f, Device::CUDA);
    auto edge_map = Tensor::full({H, W}, 0.4f, Device::CUDA);

    const std::array<lfs::core::CameraModelType, 4> models = {
        lfs::core::CameraModelType::PINHOLE,
        lfs::core::CameraModelType::FISHEYE,
        lfs::core::CameraModelType::THIN_PRISM_FISHEYE,
        lfs::core::CameraModelType::EQUIRECTANGULAR,
    };

    for (const auto cam_model : models) {
        auto cam = make_model_camera(cam_model, W, H);
        for (const bool mip_filter : {false, true}) {
            Tensor ref_img, ref_alpha, ref_pop, ref_edge, ref_dens;
            std::vector<Tensor> ref_grads;

            for (const uint32_t bin : {16u, 32u, 64u}) {
                ScopedEnv env_bin("LFS_GSPLAT_BIN_SIZE", std::to_string(bin));
                opt.zero_grad(1);
                splat->_densification_info = Tensor::zeros({2, N}, Device::CUDA);
                auto edge_scores = Tensor::zeros({N}, Device::CUDA);
                auto pop_scores = Tensor::zeros({N, sizeof(double)}, Device::CUDA, DataType::UInt8);

                auto fwd = gsplat_rasterize_forward(
                    cam, *splat, bg, 0, 0, 0, 0, 1.0f, mip_filter,
                    GsplatRenderMode::RGB, /*use_gut=*/true);
                ASSERT_TRUE(fwd.has_value()) << fwd.error();
                ScopedArenaFrame arena_guard(fwd->second);
                EXPECT_EQ(fwd->second.tile_size, bin);
                EXPECT_EQ(fwd->second.tile_width, (W + bin - 1u) / bin);
                EXPECT_EQ(fwd->second.tile_height, (H + bin - 1u) / bin);

                auto pop_status = gsplat_accumulate_pop_scores(fwd->second, pop_scores);
                ASSERT_TRUE(pop_status.has_value()) << pop_status.error().detail();

                arena_guard.dismiss();
                gsplat_rasterize_backward(
                    fwd->second, grad_img, grad_alpha, *splat, opt, err_map, edge_map, edge_scores);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

                if (bin == 16u) {
                    ref_img = fwd->first.image.clone();
                    ref_alpha = fwd->first.alpha.clone();
                    ref_pop = pop_scores.clone();
                    ref_edge = edge_scores.clone();
                    ref_dens = splat->_densification_info.clone();
                    ref_grads.clear();
                    for (auto p : AdamOptimizer::all_param_types()) {
                        ref_grads.push_back(opt.get_grad(p).clone());
                    }
                } else {
                    EXPECT_EQ(max_abs_diff(ref_img, fwd->first.image), 0.f)
                        << "cam=" << static_cast<int>(cam_model) << " mip=" << mip_filter << " bin=" << bin;
                    EXPECT_EQ(max_abs_diff(ref_alpha, fwd->first.alpha), 0.f)
                        << "cam=" << static_cast<int>(cam_model) << " mip=" << mip_filter << " bin=" << bin;
                    EXPECT_LT(max_rel_diff_fp64_bytes(ref_pop, pop_scores), 1e-10)
                        << "cam=" << static_cast<int>(cam_model) << " mip=" << mip_filter << " bin=" << bin;
                    EXPECT_LT(max_rel_diff(ref_edge, edge_scores), 1e-4f);
                    EXPECT_LT(max_rel_diff(ref_dens, splat->_densification_info), 1e-4f);
                    size_t idx = 0;
                    for (auto p : AdamOptimizer::all_param_types()) {
                        EXPECT_LT(max_rel_diff(ref_grads[idx++], opt.get_grad(p)), 1e-4f)
                            << "param=" << static_cast<int>(p) << " bin=" << bin;
                    }
                }
            }
        }
    }
}

TEST(GsplatMacroBinsTest, ParityAllChannelModesAndSurfaceDepth) {
    REQUIRE_CUDA_DEVICE();
    constexpr int W = 137;
    constexpr int H = 99;
    constexpr int N = 400;

    auto splat = make_overlapping_splats(N, 77u, -2.0f, 1);
    auto cam = make_model_camera(lfs::core::CameraModelType::FISHEYE, W, H);
    AdamConfig cfg;
    cfg.lr = 1e-3f;
    cfg.initial_capacity = N;
    AdamOptimizer opt(*splat, cfg);
    opt.allocate_gradients(N);

    auto bg = Tensor::from_vector({0.1f, 0.2f, 0.3f}, {3}, Device::CUDA);
    auto grad_img = Tensor::full({3, H, W}, 0.5f, Device::CUDA);
    auto grad_alpha = Tensor::full({1, H, W}, 0.2f, Device::CUDA);
    auto grad_depth = Tensor::full({1, H, W}, 0.1f, Device::CUDA);
    auto grad_normal = Tensor::full({3, H, W}, 0.15f, Device::CUDA);

    // Covers CDIM=1 (D, ED), CDIM=4 (RGB_D, RGB_ED), and CDIM=8 (RGB_D_N).
    const std::array<GsplatRenderMode, 5> modes = {
        GsplatRenderMode::D,
        GsplatRenderMode::ED,
        GsplatRenderMode::RGB_D,
        GsplatRenderMode::RGB_ED,
        GsplatRenderMode::RGB_D_N,
    };

    for (const auto mode : modes) {
        const bool has_rgb = (mode != GsplatRenderMode::D && mode != GsplatRenderMode::ED);
        const bool has_normal = (mode == GsplatRenderMode::RGB_D_N);
        const bool has_pop = (mode == GsplatRenderMode::RGB_D || mode == GsplatRenderMode::RGB_ED);
        const bool surface_depth = (mode == GsplatRenderMode::RGB_D_N || mode == GsplatRenderMode::D);

        Tensor ref_img, ref_alpha, ref_depth, ref_normal, ref_pop;
        std::vector<Tensor> ref_grads;

        for (const uint32_t bin : {16u, 32u, 64u}) {
            ScopedEnv env_bin("LFS_GSPLAT_BIN_SIZE", std::to_string(bin));
            opt.zero_grad(1);
            auto fwd = gsplat_rasterize_forward(
                cam, *splat, bg, 0, 0, 0, 0, 1.0f, false,
                mode, /*use_gut=*/true, {}, nullptr, surface_depth);
            ASSERT_TRUE(fwd.has_value()) << fwd.error();
            ScopedArenaFrame arena_guard(fwd->second);
            EXPECT_EQ(fwd->second.tile_size, bin);

            Tensor pop_scores;
            if (has_pop) {
                pop_scores = Tensor::zeros({N, sizeof(double)}, Device::CUDA, DataType::UInt8);
                auto pop_status = gsplat_accumulate_pop_scores(fwd->second, pop_scores);
                ASSERT_TRUE(pop_status.has_value()) << pop_status.error().detail();
            }

            arena_guard.dismiss();
            gsplat_rasterize_backward(
                fwd->second,
                has_rgb ? grad_img : Tensor{},
                grad_alpha,
                *splat, opt, {}, {}, {},
                grad_depth,
                has_normal ? grad_normal : Tensor{});
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            if (bin == 16u) {
                if (has_rgb)
                    ref_img = fwd->first.image.clone();
                ref_alpha = fwd->first.alpha.clone();
                ref_depth = fwd->first.depth.clone();
                if (has_normal)
                    ref_normal = fwd->first.normal.clone();
                if (has_pop)
                    ref_pop = pop_scores.clone();
                ref_grads.clear();
                for (auto p : AdamOptimizer::all_param_types()) {
                    ref_grads.push_back(opt.get_grad(p).clone());
                }
            } else {
                if (has_rgb)
                    EXPECT_EQ(max_abs_diff(ref_img, fwd->first.image), 0.f)
                        << "mode=" << static_cast<int>(mode) << " bin=" << bin;
                EXPECT_EQ(max_abs_diff(ref_alpha, fwd->first.alpha), 0.f)
                    << "mode=" << static_cast<int>(mode) << " bin=" << bin;
                EXPECT_EQ(max_abs_diff(ref_depth, fwd->first.depth), 0.f)
                    << "mode=" << static_cast<int>(mode) << " bin=" << bin;
                if (has_normal)
                    EXPECT_EQ(max_abs_diff(ref_normal, fwd->first.normal), 0.f)
                        << "mode=" << static_cast<int>(mode) << " bin=" << bin;
                if (has_pop)
                    EXPECT_LT(max_rel_diff_fp64_bytes(ref_pop, pop_scores), 1e-10)
                        << "mode=" << static_cast<int>(mode) << " bin=" << bin;
                size_t idx = 0;
                for (auto p : AdamOptimizer::all_param_types()) {
                    EXPECT_LT(max_rel_diff(ref_grads[idx++], opt.get_grad(p)), 1e-4f)
                        << "mode=" << static_cast<int>(mode) << " bin=" << bin;
                }
            }
        }
    }
}

TEST(GsplatMacroBinsTest, MaskedPartialEdgeTilesDoNotDeadlock) {
    REQUIRE_CUDA_DEVICE();
    constexpr uint32_t W = 137;
    constexpr uint32_t H = 99;
    constexpr uint32_t N = 200;

    auto splat = make_overlapping_splats(N, 123u, -1.8f, 0);
    auto vm = Tensor::from_vector(
        {1.f, 0.f, 0.f, 0.f,
         0.f, 1.f, 0.f, 0.f,
         0.f, 0.f, 1.f, 3.0f,
         0.f, 0.f, 0.f, 1.f},
        {1, 4, 4}, Device::CUDA);
    auto K = Tensor::from_vector(
        {100.f, 0.f, W * 0.5f,
         0.f, 100.f, H * 0.5f,
         0.f, 0.f, 1.f},
        {1, 3, 3}, Device::CUDA);
    auto bg = Tensor::from_vector({0.2f, 0.4f, 0.6f}, {1, 3}, Device::CUDA);
    UnscentedTransformParameters ut_params;

    for (const uint32_t ts : {16u, 32u, 64u}) {
        const uint32_t tw = (W + ts - 1u) / ts;
        const uint32_t th = (H + ts - 1u) / ts;
        // Mask out the right-most and bottom-most partial edge tiles (where
        // out-of-bounds threads coexist with in-bounds threads in the same CTA).
        std::vector<uint8_t> mask_host(tw * th, 1u);
        for (uint32_t y = 0; y < th; ++y) {
            mask_host[y * tw + (tw - 1u)] = 0u;
        }
        for (uint32_t x = 0; x < tw; ++x) {
            mask_host[(th - 1u) * tw + x] = 0u;
        }
        auto mask_t = Tensor::from_blob(mask_host.data(), {1, th, tw}, Device::CPU, DataType::Bool).to(Device::CUDA);

        auto radii = Tensor::empty({1, N, 2}, Device::CUDA, DataType::Int32);
        auto means2d = Tensor::empty({1, N, 2}, Device::CUDA, DataType::Float32);
        auto depths = Tensor::empty({1, N}, Device::CUDA, DataType::Float32);
        auto conics = Tensor::empty({1, N, 3}, Device::CUDA, DataType::Float32);
        auto colors = Tensor::empty({1, N, 3}, Device::CUDA, DataType::Float32);
        auto tiles_per_gauss = Tensor::empty({1, N}, Device::CUDA, DataType::Int32);
        auto tile_offsets = Tensor::empty({tw * th + 1u}, Device::CUDA, DataType::Int32);
        auto render_colors = Tensor::full({1, 3, H, W}, -99.f, Device::CUDA, DataType::Float32);
        auto render_alphas = Tensor::full({1, H, W, 1}, -99.f, Device::CUDA, DataType::Float32);
        auto last_ids = Tensor::full({1, H, W}, -1, Device::CUDA, DataType::Int32);

        gsplat_lfs::RasterizeWithSHResult res{};
        res.render_colors = render_colors.ptr<float>();
        res.render_alphas = render_alphas.ptr<float>();
        res.radii = radii.ptr<int32_t>();
        res.means2d = means2d.ptr<float>();
        res.depths = depths.ptr<float>();
        res.conics = conics.ptr<float>();
        res.colors = colors.ptr<float>();
        res.tiles_per_gauss = tiles_per_gauss.ptr<int32_t>();
        res.tile_offsets = tile_offsets.ptr<int32_t>();
        res.last_ids = last_ids.ptr<int32_t>();

        gsplat_lfs::rasterize_from_world_with_sh_fwd(
            splat->get_means().ptr<float>(),
            splat->rotation_raw().ptr<float>(),
            splat->scaling_raw().ptr<float>(),
            splat->opacity_raw().squeeze(-1).contiguous().ptr<float>(),
            splat->sh0().ptr<float>(),
            nullptr, 0, 0,
            bg.ptr<float>(), nullptr, reinterpret_cast<const bool*>(mask_t.data_ptr()),
            N, 1, 1, W, H, ts,
            vm.ptr<float>(), nullptr, K.ptr<float>(), ::PINHOLE,
            0.3f, 0.01f, 10000.f, 0.f, 1.f, false, 0, ut_params, ShutterType::GLOBAL,
            nullptr, nullptr, nullptr, res, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        auto col_cpu = render_colors.to(Device::CPU).contiguous();
        auto alp_cpu = render_alphas.to(Device::CPU).contiguous();
        auto lid_cpu = last_ids.to(Device::CPU).contiguous();
        const float* cp = col_cpu.ptr<float>();
        const float* ap = alp_cpu.ptr<float>();
        const int32_t* lp = lid_cpu.ptr<int32_t>();
        const uint32_t edge_x = (tw - 1u) * ts;
        const uint32_t edge_y = (th - 1u) * ts;
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                if (x >= edge_x || y >= edge_y) {
                    const size_t pid = static_cast<size_t>(y) * W + x;
                    EXPECT_FLOAT_EQ(ap[pid], 0.f);
                    EXPECT_EQ(lp[pid], 0);
                    EXPECT_FLOAT_EQ(cp[0 * H * W + pid], 0.2f);
                    EXPECT_FLOAT_EQ(cp[1 * H * W + pid], 0.4f);
                    EXPECT_FLOAT_EQ(cp[2 * H * W + pid], 0.6f);
                }
            }
        }
    }
}

TEST(GsplatMacroBinsTest, OverflowAutoCoarsensBeforeBatchingAndBatchedPopScoresParity) {
    REQUIRE_CUDA_DEVICE();
    constexpr int W = 256;
    constexpr int H = 256;
    constexpr int N = 1500;

    auto splat = make_overlapping_splats(N, 901u, -1.3f, 0);
    auto cam = make_model_camera(lfs::core::CameraModelType::PINHOLE, W, H);
    auto bg = Tensor::from_vector({0.1f, 0.1f, 0.1f}, {3}, Device::CUDA);

    AdamConfig cfg;
    cfg.lr = 1e-3f;
    cfg.initial_capacity = N;
    AdamOptimizer opt(*splat, cfg);
    opt.allocate_gradients(N);
    auto grad_img = Tensor::full({3, H, W}, 0.5f, Device::CUDA);

    int64_t pairs_16 = 0;
    int64_t pairs_32 = 0;
    Tensor ref_img, ref_alpha, ref_pop;
    std::vector<Tensor> ref_grads;

    {
        ScopedEnv env_bin("LFS_GSPLAT_BIN_SIZE", "16");
        opt.zero_grad(1);
        auto pop_scores = Tensor::zeros({N, sizeof(double)}, Device::CUDA, DataType::UInt8);
        auto fwd = gsplat_rasterize_forward(cam, *splat, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(fwd.has_value()) << fwd.error();
        ScopedArenaFrame arena_guard(fwd->second);
        pairs_16 = fwd->second.n_isects;
        auto pop_status = gsplat_accumulate_pop_scores(fwd->second, pop_scores);
        ASSERT_TRUE(pop_status.has_value()) << pop_status.error().detail();
        arena_guard.dismiss();
        gsplat_rasterize_backward(fwd->second, grad_img, {}, *splat, opt);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ref_img = fwd->first.image.clone();
        ref_alpha = fwd->first.alpha.clone();
        ref_pop = pop_scores.clone();
        for (auto p : AdamOptimizer::all_param_types()) {
            ref_grads.push_back(opt.get_grad(p).clone());
        }
    }
    {
        ScopedEnv env_bin("LFS_GSPLAT_BIN_SIZE", "32");
        auto fwd = gsplat_rasterize_forward(cam, *splat, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(fwd.has_value()) << fwd.error();
        pairs_32 = fwd->second.n_isects;
        GlobalArenaManager::instance().get_arena().end_frame(fwd->second.frame_id, fwd->second.stream);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }

    ASSERT_GT(pairs_16, pairs_32 + 10) << "Expected coarser 32px macro-bins to have strictly fewer pairs";

    // Set pair budget strictly between pairs_32 and pairs_16 in auto mode:
    // forward must auto-coarsen from 16 -> 32 without falling back to multi-batch replay.
    {
        gsplat_reset_macro_bin_tuner();
        ASSERT_TRUE(gsplat_lfs::release_intersect_thread_local_cache());
        ScopedEnv env_bin("LFS_GSPLAT_BIN_SIZE", "auto");
        ScopedEnv env_budget("LFS_GSPLAT_PAIR_BUDGET", std::to_string(pairs_32 + (pairs_16 - pairs_32) / 2));
        opt.zero_grad(1);
        auto pop_scores = Tensor::zeros({N, sizeof(double)}, Device::CUDA, DataType::UInt8);
        auto fwd = gsplat_rasterize_forward(cam, *splat, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(fwd.has_value()) << fwd.error();
        ScopedArenaFrame arena_guard(fwd->second);
        EXPECT_EQ(fwd->second.tile_size, 32u);
        EXPECT_TRUE(fwd->second.batches.empty());
        auto pop_status = gsplat_accumulate_pop_scores(fwd->second, pop_scores);
        ASSERT_TRUE(pop_status.has_value()) << pop_status.error().detail();
        arena_guard.dismiss();
        gsplat_rasterize_backward(fwd->second, grad_img, {}, *splat, opt);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(max_abs_diff(ref_img, fwd->first.image), 0.f);
        EXPECT_EQ(max_abs_diff(ref_alpha, fwd->first.alpha), 0.f);
        EXPECT_LT(max_rel_diff_fp64_bytes(ref_pop, pop_scores), 1e-10);
        size_t idx = 0;
        for (auto p : AdamOptimizer::all_param_types()) {
            EXPECT_LT(max_rel_diff(ref_grads[idx++], opt.get_grad(p)), 1e-4f);
        }
    }

    // Batched replay parity (including PopScores!) at pinned 16, 32, and 64 with LFS_GSPLAT_PAIR_BUDGET=1.
    for (const uint32_t bin : {16u, 32u, 64u}) {
        ASSERT_TRUE(gsplat_lfs::release_intersect_thread_local_cache());
        ScopedEnv env_bin("LFS_GSPLAT_BIN_SIZE", std::to_string(bin));
        ScopedEnv env_budget("LFS_GSPLAT_PAIR_BUDGET", "1");
        opt.zero_grad(1);
        auto pop_scores = Tensor::zeros({N, sizeof(double)}, Device::CUDA, DataType::UInt8);
        auto fwd = gsplat_rasterize_forward(cam, *splat, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(fwd.has_value()) << fwd.error();
        ScopedArenaFrame arena_guard(fwd->second);
        EXPECT_EQ(fwd->second.tile_size, bin);
        EXPECT_FALSE(fwd->second.batches.empty());
        auto pop_status = gsplat_accumulate_pop_scores(fwd->second, pop_scores);
        ASSERT_TRUE(pop_status.has_value()) << pop_status.error().detail();
        arena_guard.dismiss();
        gsplat_rasterize_backward(fwd->second, grad_img, {}, *splat, opt);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(max_abs_diff(ref_img, fwd->first.image), 0.f);
        EXPECT_EQ(max_abs_diff(ref_alpha, fwd->first.alpha), 0.f);
        EXPECT_LT(max_rel_diff_fp64_bytes(ref_pop, pop_scores), 1e-10) << "batched pop bin=" << bin;
        size_t idx = 0;
        for (auto p : AdamOptimizer::all_param_types()) {
            EXPECT_LT(max_rel_diff(ref_grads[idx++], opt.get_grad(p)), 1e-4f);
        }
    }
}

TEST(GsplatMacroBinsTest, ScratchSnapshotRollbackDecommitsEachVmmBufferAndCub) {
    REQUIRE_CUDA_DEVICE();
    constexpr int W = 1024;
    constexpr int H = 1024;
    constexpr int N = 25000;

    auto splat = make_overlapping_splats(N, 555u, -0.7f, 0);
    auto cam = make_model_camera(lfs::core::CameraModelType::PINHOLE, W, H);
    auto bg = Tensor::from_vector({0.f, 0.f, 0.f}, {3}, Device::CUDA);

    ASSERT_TRUE(gsplat_lfs::release_intersect_thread_local_cache());

    // Warm up on 64px macro-bins to establish coarse baseline VMM + CUB footprint.
    Tensor ref_img;
    {
        ScopedEnv env_bin("LFS_GSPLAT_BIN_SIZE", "64");
        ref_img = gsplat_rasterize(cam, *splat, bg, 1.f, false, GsplatRenderMode::RGB, true).image.clone();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }
    const auto snap_coarse = gsplat_lfs::snapshot_intersect_scratch();
    ASSERT_GT(total_vmm_bytes(snap_coarse), 0u);
    ASSERT_GT(snap_coarse.cub_workspace_bytes, 0u);

    // Run 16px bins: significantly more pairs must expand committed VMM and CUB scratch.
    {
        ScopedEnv env_bin("LFS_GSPLAT_BIN_SIZE", "16");
        auto img16 = gsplat_rasterize(cam, *splat, bg, 1.f, false, GsplatRenderMode::RGB, true).image.clone();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(max_abs_diff(ref_img, img16), 0.f);
    }
    const auto snap_fine = gsplat_lfs::snapshot_intersect_scratch();
    ASSERT_GT(snap_fine.isect_ids_bytes, snap_coarse.isect_ids_bytes);
    ASSERT_GT(snap_fine.isect_values_bytes, snap_coarse.isect_values_bytes);
    ASSERT_GT(snap_fine.sort_ids_bytes, snap_coarse.sort_ids_bytes);
    ASSERT_GT(snap_fine.sort_values_bytes, snap_coarse.sort_values_bytes);
    ASSERT_GT(snap_fine.cub_workspace_bytes, snap_coarse.cub_workspace_bytes);
    ASSERT_GT(snap_fine.growth_generation, snap_coarse.growth_generation);

    // Roll back to coarse snapshot and verify every VMM buffer and CUB workspace restore.
    gsplat_lfs::rollback_intersect_scratch(snap_coarse, nullptr);
    const auto snap_after = gsplat_lfs::snapshot_intersect_scratch();
    EXPECT_LE(snap_after.cum_tiles_bytes, snap_coarse.cum_tiles_bytes);
    EXPECT_LE(snap_after.isect_ids_bytes, snap_coarse.isect_ids_bytes);
    EXPECT_LE(snap_after.isect_values_bytes, snap_coarse.isect_values_bytes);
    EXPECT_LE(snap_after.sort_ids_bytes, snap_coarse.sort_ids_bytes);
    EXPECT_LE(snap_after.sort_values_bytes, snap_coarse.sort_values_bytes);
    EXPECT_LE(snap_after.cub_workspace_bytes, snap_coarse.cub_workspace_bytes);

    // Subsequent 64px render must remain valid and bit-exact.
    {
        ScopedEnv env_bin("LFS_GSPLAT_BIN_SIZE", "64");
        auto img64 = gsplat_rasterize(cam, *splat, bg, 1.f, false, GsplatRenderMode::RGB, true).image.clone();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(max_abs_diff(ref_img, img64), 0.f);
        ASSERT_TRUE(gsplat_lfs::release_intersect_thread_local_cache());
        auto reopened = gsplat_rasterize(cam, *splat, bg, 1.f, false, GsplatRenderMode::RGB, true);
        EXPECT_EQ(max_abs_diff(ref_img, reopened.image), 0.f);
    }

    // Verify trim_intersect_scratch_to_pairs reclaims oversized single-chunk (<128 MiB)
    // allocations and reduces subsequent steady-state n_sort.
    {
        auto splat_small = make_overlapping_splats(6000, 556u, -0.7f, 0);
        auto cam_small = make_model_camera(lfs::core::CameraModelType::PINHOLE, 512, 512);
        ASSERT_TRUE(gsplat_lfs::release_intersect_thread_local_cache());
        ScopedEnv env_bin_16("LFS_GSPLAT_BIN_SIZE", "16");
        auto fwd16 = gsplat_rasterize_forward(cam_small, *splat_small, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(fwd16.has_value()) << fwd16.error();
        const int32_t sort16 = fwd16->second.n_sort;
        GlobalArenaManager::instance().get_arena().end_frame(fwd16->second.frame_id, fwd16->second.stream);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto snap_big = gsplat_lfs::snapshot_intersect_scratch();
        constexpr size_t kMaxSingleChunkBytes = 128u * 1024u * 1024u;
        // Confirm each pair buffer fits inside a single 128 MiB VMM chunk so
        // ordinary tail-only decommit cannot shrink it without the ceiling fallback.
        ASSERT_GT(snap_big.isect_ids_bytes, 4u * 1024u * 1024u);
        ASSERT_LE(snap_big.isect_ids_bytes, kMaxSingleChunkBytes);
        ASSERT_LE(snap_big.isect_values_bytes, kMaxSingleChunkBytes);
        ASSERT_LE(snap_big.sort_ids_bytes, kMaxSingleChunkBytes);
        ASSERT_LE(snap_big.sort_values_bytes, kMaxSingleChunkBytes);

        ScopedEnv env_bin_64("LFS_GSPLAT_BIN_SIZE", "64");
        auto fwd64_before = gsplat_rasterize_forward(cam_small, *splat_small, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(fwd64_before.has_value()) << fwd64_before.error();
        const int64_t pairs64 = fwd64_before->second.n_isects;
        GlobalArenaManager::instance().get_arena().end_frame(
            fwd64_before->second.frame_id, fwd64_before->second.stream);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_GT(sort16, static_cast<int32_t>(pairs64 * 2));

        EXPECT_TRUE(gsplat_lfs::trim_intersect_scratch_to_pairs(
            static_cast<size_t>(pairs64 + pairs64 / 8), nullptr));
        const auto snap_trimmed = gsplat_lfs::snapshot_intersect_scratch();
        EXPECT_LT(snap_trimmed.isect_ids_bytes, snap_big.isect_ids_bytes);
        EXPECT_LT(snap_trimmed.isect_values_bytes, snap_big.isect_values_bytes);
        EXPECT_LT(snap_trimmed.sort_ids_bytes, snap_big.sort_ids_bytes);
        EXPECT_LT(snap_trimmed.sort_values_bytes, snap_big.sort_values_bytes);
        EXPECT_EQ(snap_trimmed.cub_workspace_bytes, 0u);

        auto fwd64_after = gsplat_rasterize_forward(cam_small, *splat_small, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(fwd64_after.has_value()) << fwd64_after.error();
        const int32_t sort64_after = fwd64_after->second.n_sort;
        GlobalArenaManager::instance().get_arena().end_frame(
            fwd64_after->second.frame_id, fwd64_after->second.stream);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_LT(sort64_after * 2, sort16);
        const auto snap_recommitted = gsplat_lfs::snapshot_intersect_scratch();
        EXPECT_LT(snap_recommitted.isect_ids_bytes, snap_big.isect_ids_bytes);
        EXPECT_LT(snap_recommitted.isect_values_bytes, snap_big.isect_values_bytes);
        EXPECT_LT(snap_recommitted.sort_ids_bytes, snap_big.sort_ids_bytes);
        EXPECT_LT(snap_recommitted.sort_values_bytes, snap_big.sort_values_bytes);
    }
}

TEST(GsplatMacroBinsTest, AdaptiveTunerProbesWithExactSortAndReleasesCleanly) {
    REQUIRE_CUDA_DEVICE();
    constexpr int W = 512;
    constexpr int H = 512;
    constexpr int N = 12000;

    auto splat = make_overlapping_splats(N, 777u, -0.9f, 0);
    auto cam = make_model_camera(lfs::core::CameraModelType::PINHOLE, W, H);
    auto bg = Tensor::from_vector({0.1f, 0.2f, 0.3f}, {3}, Device::CUDA);

    AdamConfig cfg;
    cfg.lr = 1e-3f;
    cfg.initial_capacity = N;
    AdamOptimizer opt(*splat, cfg);
    opt.allocate_gradients(N);
    auto grad_img = Tensor::full({3, H, W}, 0.1f, Device::CUDA);

    gsplat_reset_macro_bin_tuner();
    ASSERT_TRUE(gsplat_lfs::release_intersect_thread_local_cache());
    ScopedEnv env_bin("LFS_GSPLAT_BIN_SIZE", "auto");

    ScopedCudaStream stream;
    CUDAStreamGuard guard(stream.handle);

    Tensor ref_img;
    int64_t pairs_16 = 0;
    int64_t pairs_32 = 0;
    bool saw_exact_probe_sort = false;
    for (int step = 0; step < 36; ++step) {
        opt.zero_grad(1);
        auto fwd = gsplat_rasterize_forward(cam, *splat, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(fwd.has_value()) << fwd.error();
        ScopedArenaFrame arena_guard(fwd->second);
        if (step < 12) {
            EXPECT_EQ(fwd->second.tile_size, 16u);
            EXPECT_EQ(gsplat_active_macro_bin_size(), 16u);
            EXPECT_EQ(gsplat_macro_bin_tuner_stats().completed_probes, 0u);
            pairs_16 = fwd->second.n_isects;
        }
        if (fwd->second.tile_size == 32u) {
            pairs_32 = fwd->second.n_isects;
            // During probing, 32px must sort only its exact intersection count,
            // not the 16px high-water capacity.
            if (gsplat_macro_bin_tuner_stats().probe_active &&
                static_cast<int64_t>(fwd->second.n_sort) == fwd->second.n_isects) {
                saw_exact_probe_sort = true;
            }
        }
        if (step == 0) {
            ref_img = fwd->first.image.clone();
        } else {
            EXPECT_EQ(max_abs_diff(ref_img, fwd->first.image), 0.f);
        }
        arena_guard.dismiss();
        gsplat_rasterize_backward(fwd->second, grad_img, {}, *splat, opt);

        // Interleave inference-only forwards mid-probe; they must retire safely
        // without corrupting or exhausting the active training probe.
        if (step == 14 || step == 15) {
            auto infer = gsplat_rasterize(cam, *splat, bg, 1.f, false, GsplatRenderMode::RGB, true);
            EXPECT_EQ(max_abs_diff(ref_img, infer.image), 0.f);
        }
    }
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    const auto stats = gsplat_macro_bin_tuner_stats();
    EXPECT_GE(stats.completed_probes, 1u) << "Tuner must complete at least one probe after warmup";
    EXPECT_TRUE(saw_exact_probe_sort) << "Probe must measure exact candidate sort workload without high-water contamination";
    EXPECT_GT(pairs_16, 0);
    EXPECT_GT(pairs_32, 0);
    EXPECT_LT(pairs_32 * 2, pairs_16) << "Expected >=2x pair reduction from 16px to 32px on high-overlap scene";
    EXPECT_TRUE(stats.active_bin == 16u || stats.active_bin == 32u || stats.active_bin == 64u);

    // Explicit env override must immediately report pinned value.
    {
        ScopedEnv pinned("LFS_GSPLAT_BIN_SIZE", "64");
        EXPECT_EQ(gsplat_active_macro_bin_size(), 64u);
    }

    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
    EXPECT_TRUE(release_gsplat_rasterizer_thread_local_caches());
    EXPECT_TRUE(gsplat_lfs::release_intersect_thread_local_cache());
}

TEST(GsplatMacroBinsTest, RejectsUnsupportedCameraCountAndInvalidTileSize) {
    REQUIRE_CUDA_DEVICE();
    UnscentedTransformParameters ut_params;
    gsplat_lfs::RasterizeWithSHResult res{};

    auto dummy = Tensor::zeros({4}, Device::CUDA, DataType::Float32);
    auto dummy_i = Tensor::zeros({4}, Device::CUDA, DataType::Int32);
    const float* fp = dummy.ptr<float>();
    const int32_t* ip = dummy_i.ptr<int32_t>();

    EXPECT_THROW(
        gsplat_lfs::rasterize_from_world_with_sh_fwd(
            fp, fp, fp, fp, fp, nullptr, 0, 0, nullptr, nullptr, nullptr,
            1, /*C=*/2u, 1, 64, 64, 16, fp, nullptr, fp, ::PINHOLE,
            0.3f, 0.01f, 100.f, 0.f, 1.f, false, 0, ut_params, ShutterType::GLOBAL,
            nullptr, nullptr, nullptr, res, nullptr),
        lfs::Exception);

    EXPECT_THROW(
        gsplat_lfs::rasterize_to_pixels_from_world_3dgs_fwd(
            fp, fp, fp, fp, fp, nullptr, nullptr, nullptr, nullptr, nullptr,
            /*C=*/1u, 1, 0, 3, 64, 64, /*tile_size=*/24u,
            fp, nullptr, fp, ::PINHOLE, ut_params, ShutterType::GLOBAL,
            nullptr, nullptr, nullptr, ip, ip,
            dummy.ptr<float>(), dummy.ptr<float>(), dummy_i.ptr<int32_t>(), nullptr),
        lfs::Exception);
}
