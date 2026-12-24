/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "components/background_sh.hpp"
#include "components/bilateral_grid.hpp"
#include "components/calibration_correction.hpp"
#include "components/ppisp.hpp"
#include "core/camera.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "lfs/kernels/bilateral_grid.cuh"
#include "lfs/kernels/ppisp.cuh"
#include "lfs/kernels/ssim.cuh"
#include "training/kernels/background_sh_math.hpp"
#include "training/kernels/gradient_residual.hpp"
#include "training/losses/mask_loss.hpp"
#include "training/losses/photometric_loss.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <vector>

namespace {

    using namespace lfs::core;
    using namespace lfs::training;
    using namespace lfs::training::kernels;
    using namespace lfs::training::losses;
    namespace sky = lfs::training::background_sh;

    struct ScopedCudaStream {
        cudaStream_t handle = nullptr;

        ScopedCudaStream() = default;
        ScopedCudaStream(const ScopedCudaStream&) = delete;
        ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;

        cudaError_t create() {
            return cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking);
        }

        void destroy() {
            if (!handle)
                return;
            CudaMemoryPool::instance().release_stream(handle);
            (void)cudaStreamDestroy(handle);
            handle = nullptr;
        }

        ~ScopedCudaStream() { destroy(); }
    };

    class Fp16AppearanceIntermediatesTest : public ::testing::Test {
    protected:
        void SetUp() override {
            int count = 0;
            cudaGetDeviceCount(&count);
            if (count == 0)
                GTEST_SKIP() << "No CUDA device available";
        }
    };

    std::vector<float> to_host_f32(const Tensor& t) {
        return (t.dtype() == DataType::Float32 ? t : t.to(DataType::Float32)).cpu().contiguous().to_vector();
    }

    float max_abs_diff(const Tensor& a, const Tensor& b) {
        const auto ha = to_host_f32(a);
        const auto hb = to_host_f32(b);
        EXPECT_EQ(ha.size(), hb.size());
        float m = 0.0f;
        for (size_t i = 0; i < std::min(ha.size(), hb.size()); ++i) {
            EXPECT_TRUE(std::isfinite(ha[i])) << "non-finite a[" << i << "]";
            EXPECT_TRUE(std::isfinite(hb[i])) << "non-finite b[" << i << "]";
            m = std::max(m, std::abs(ha[i] - hb[i]));
        }
        return m;
    }

    Tensor make_rich_image_chw(const int h, const int w, const float phase = 0.0f) {
        std::vector<float> data(static_cast<size_t>(3 * h * w));
        for (int c = 0; c < 3; ++c) {
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t idx = static_cast<size_t>((c * h + y) * w + x);
                    float v = 0.5f + 0.35f * std::sin(0.23f * x + 0.17f * y + 1.3f * c + phase) +
                              0.14f * std::cos(0.41f * x - 0.29f * y + 0.7f * c);
                    // Cover dark shadows (0.004..0.05) and near-clipped highlights (>= 0.99).
                    if (y < 6) {
                        v = 0.004f + 0.046f * (static_cast<float>(x) / std::max(1, w - 1));
                    } else if (y >= h - 6) {
                        v = 0.97f + 0.04f * (static_cast<float>(x) / std::max(1, w - 1));
                    }
                    data[idx] = std::clamp(v, 0.0f, 1.05f);
                }
            }
        }
        return Tensor::from_vector(data, {3, static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA);
    }

    Tensor make_mask_hw(const int h, const int w) {
        std::vector<float> data(static_cast<size_t>(h * w));
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const bool keep = (x >= 3 && x < w - 3 && y >= 3 && y < h - 3) && (((x / 4 + y / 4) % 5) != 0);
                data[static_cast<size_t>(y * w + x)] = keep ? 1.0f : 0.0f;
            }
        }
        return Tensor::from_vector(data, {static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA);
    }

    std::unique_ptr<PPISP> make_test_ppisp() {
        auto ppisp = std::make_unique<PPISP>(10000);
        ppisp->register_frame(10, 1);
        ppisp->register_frame(11, 1);
        ppisp->register_frame(12, 2);
        ppisp->finalize();
        ppisp->exposure_params().copy_from(
            Tensor::from_vector(std::vector<float>{0.35f, -0.25f, 0.15f}, {3}, Device::CUDA));
        std::vector<float> color(3 * 8);
        for (size_t i = 0; i < color.size(); ++i)
            color[i] = 0.06f * std::sin(0.53f * static_cast<float>(i + 1));
        ppisp->color_params().copy_from(
            Tensor::from_vector(color, ppisp->color_params().shape(), Device::CUDA));
        return ppisp;
    }

    void fill_test_grid(BilateralGrid& grid) {
        auto host = to_host_f32(grid.grids());
        for (size_t i = 0; i < host.size(); ++i)
            host[i] += 0.12f * std::sin(0.29f * static_cast<float>(i + 1));
        grid.grids().copy_from(Tensor::from_vector(host, grid.grids().shape(), Device::CUDA));
    }

    TEST_F(Fp16AppearanceIntermediatesTest, PPISPFp16ForwardInPlaceAndBackwardParity) {
        constexpr int H = 48;
        constexpr int W = 64;
        auto ppisp = make_test_ppisp();
        const auto raw = make_rich_image_chw(H, W, 0.3f);
        const auto grad_out = make_rich_image_chw(H, W, 1.7f) - 0.5f;

        // Forward FP16 vs FP32 quantized reference (both clamp_01=false and clamp_01=true).
        for (const bool clamp_01 : {false, true}) {
            const auto out_f32 = ppisp->apply(raw, 1, 10, {}, DataType::Float32, clamp_01);
            const auto out_f16 = ppisp->apply(raw, 1, 10, {}, DataType::Float16, clamp_01);
            ASSERT_EQ(out_f16.dtype(), DataType::Float16);
            EXPECT_LE(max_abs_diff(out_f16, out_f32), 1.5e-3f);
            EXPECT_LE(max_abs_diff(out_f16, out_f32.to(DataType::Float16)), 1e-6f);

            // In-place FP32 and FP16 match out-of-place bit-exactly.
            auto inplace_f32 = raw.clone();
            ppisp->apply_in_place(inplace_f32, 1, 10, {}, clamp_01);
            EXPECT_EQ(max_abs_diff(inplace_f32, out_f32), 0.0f);

            const auto raw_f16 = raw.to(DataType::Float16);
            const auto out_from_f16 = ppisp->apply(raw_f16, 1, 10, {}, DataType::Float16, clamp_01);
            auto inplace_f16 = raw_f16.clone();
            ppisp->apply_in_place(inplace_f16, 1, 10, {}, clamp_01);
            EXPECT_EQ(inplace_f16.dtype(), DataType::Float16);
            EXPECT_EQ(max_abs_diff(inplace_f16, out_from_f16), 0.0f);
        }

        // Unclamped extreme radiance (camera_idx=-1 skips CRF): FP16 write must stay finite (<= 65504), not inf,
        // and fused clamp_01 must preserve NaN like Tensor::clamp_.
        const auto huge = Tensor::full({3, 8, 8}, 80000.0f, Device::CUDA, DataType::Float32);
        auto huge_f16 = Tensor::empty({3, 8, 8}, Device::CUDA, DataType::Float16);
        launch_ppisp_forward_chw(
            ppisp->exposure_params().ptr<float>(), ppisp->vignetting_params().ptr<float>(),
            ppisp->color_params().ptr<float>(), ppisp->crf_params().ptr<float>(),
            FloatImageView(huge), MutableFloatImageView(huge_f16),
            8, 8, ppisp->num_cameras(), ppisp->num_frames(), /*camera_idx=*/-1, /*frame_idx=*/0, nullptr,
            /*clamp_01=*/false);
        const auto huge_host = to_host_f32(huge_f16);
        for (const float v : huge_host) {
            EXPECT_TRUE(std::isfinite(v));
            EXPECT_LE(v, 65504.0f);
            EXPECT_GT(v, 60000.0f);
        }

        const auto nan_img = Tensor::full({3, 4, 4}, std::numeric_limits<float>::quiet_NaN(), Device::CUDA);
        auto nan_out = Tensor::empty({3, 4, 4}, Device::CUDA, DataType::Float16);
        launch_ppisp_forward_chw(
            ppisp->exposure_params().ptr<float>(), ppisp->vignetting_params().ptr<float>(),
            ppisp->color_params().ptr<float>(), ppisp->crf_params().ptr<float>(),
            FloatImageView(nan_img), MutableFloatImageView(nan_out),
            4, 4, ppisp->num_cameras(), ppisp->num_frames(), /*camera_idx=*/-1, /*frame_idx=*/-1, nullptr,
            /*clamp_01=*/true);
        for (const float v : to_host_f32(nan_out)) {
            EXPECT_TRUE(std::isnan(v));
        }

        // Mixed-width exact aliasing must be rejected at launch.
        auto alias_buf = Tensor::zeros({3, 4, 4}, Device::CUDA, DataType::Float32);
        EXPECT_ANY_THROW(launch_ppisp_forward_chw(
            ppisp->exposure_params().ptr<float>(), ppisp->vignetting_params().ptr<float>(),
            ppisp->color_params().ptr<float>(), ppisp->crf_params().ptr<float>(),
            FloatImageView(alias_buf.data_ptr(), /*is_fp16=*/false),
            MutableFloatImageView(alias_buf.data_ptr(), /*is_fp16=*/true),
            4, 4, ppisp->num_cameras(), ppisp->num_frames(), 0, 0, nullptr, false));

        // Backward: FP16 input matches FP32 input promoted from the same FP16 bits.
        const auto in_f16 = raw.to(DataType::Float16);
        const auto in_f32_q = in_f16.to(DataType::Float32);
        ppisp->zero_grad();
        const auto g_ref = ppisp->backward(in_f32_q, grad_out, 1, 10);
        ppisp->zero_grad();
        const auto g_f16 = ppisp->backward(in_f16, grad_out, 1, 10);
        EXPECT_EQ(g_f16.dtype(), DataType::Float32);
        EXPECT_LE(max_abs_diff(g_f16, g_ref), 1e-6f);

        auto g_inplace = grad_out.clone();
        ppisp->zero_grad();
        ppisp->backward_in_place(in_f16, g_inplace, 1, 10);
        EXPECT_LE(max_abs_diff(g_inplace, g_ref), 1e-6f);

        // Controller params forward (FP16) and backward (FP16 input). Clone reference because
        // backward_with_controller_params returns a view of internal scratch.
        const auto ctrl_params = Tensor::from_vector(
            std::vector<float>{0.2f, 0.02f, -0.01f, 0.03f, -0.02f, 0.01f, 0.02f, -0.03f, 0.01f},
            {1, 9}, Device::CUDA);
        const auto ctrl_f32 = ppisp->apply_with_controller_params(raw, ctrl_params, 0, {}, DataType::Float32);
        const auto ctrl_f16 = ppisp->apply_with_controller_params(raw, ctrl_params, 0, {}, DataType::Float16);
        ASSERT_EQ(ctrl_f16.dtype(), DataType::Float16);
        EXPECT_LE(max_abs_diff(ctrl_f16, ctrl_f32), 1.5e-3f);

        const auto cg_ref = ppisp->backward_with_controller_params(in_f32_q, grad_out, ctrl_params, 0).clone();
        const auto cg_f16 = ppisp->backward_with_controller_params(in_f16, grad_out, ctrl_params, 0);
        EXPECT_LE(max_abs_diff(cg_f16, cg_ref), 1e-5f);
    }

    TEST_F(Fp16AppearanceIntermediatesTest, BilateralGridFp16ForwardInPlaceAndBackwardParity) {
        constexpr int H = 40;
        constexpr int W = 52;
        for (const auto param : {BilateralGridParameterization::Affine,
                                 BilateralGridParameterization::ExposureChroma}) {
            BilateralGrid grid(2, 8, 4, 4, 1000, {}, param);
            fill_test_grid(grid);

            const auto img_chw = make_rich_image_chw(H, W, 0.5f);
            const auto img_hwc = img_chw.permute({1, 2, 0}).contiguous();
            const auto grad_chw = make_rich_image_chw(H, W, 2.1f) - 0.5f;
            const auto grad_hwc = grad_chw.permute({1, 2, 0}).contiguous();

            for (const bool is_chw : {true, false}) {
                const Tensor& img = is_chw ? img_chw : img_hwc;
                const Tensor& grad_out = is_chw ? grad_chw : grad_hwc;

                for (const bool clamp_01 : {false, true}) {
                    const auto out_f32 = grid.apply(img, 0, {}, DataType::Float32, clamp_01);
                    const auto out_f16 = grid.apply(img, 0, {}, DataType::Float16, clamp_01);
                    ASSERT_EQ(out_f16.dtype(), DataType::Float16);
                    EXPECT_LE(max_abs_diff(out_f16, out_f32), 2e-3f);
                    EXPECT_LE(max_abs_diff(out_f16, out_f32.to(DataType::Float16)), 1e-6f);

                    const auto img_f16 = img.to(DataType::Float16);
                    const auto out_from_f16 = grid.apply(img_f16, 0, {}, DataType::Float16, clamp_01);
                    auto inplace_f16 = img_f16.clone();
                    grid.apply_in_place(inplace_f16, 0, {}, clamp_01);
                    EXPECT_EQ(inplace_f16.dtype(), DataType::Float16);
                    EXPECT_EQ(max_abs_diff(inplace_f16, out_from_f16), 0.0f);
                }

                // Backward with FP16 input matches FP32 input promoted from the same FP16 bits.
                const auto in_f16 = img.to(DataType::Float16);
                const auto in_f32_q = in_f16.to(DataType::Float32);

                grid.zero_grad();
                const auto g_rgb_ref = grid.backward(in_f32_q, grad_out, 0);
                const auto g_grid_ref = grid.grad_slice().clone();

                grid.zero_grad();
                const auto g_rgb_f16 = grid.backward(in_f16, grad_out, 0);
                const auto g_grid_f16 = grid.grad_slice().clone();
                EXPECT_EQ(g_rgb_f16.dtype(), DataType::Float32);
                EXPECT_LE(max_abs_diff(g_rgb_f16, g_rgb_ref), 1e-6f);
                EXPECT_LE(max_abs_diff(g_grid_f16, g_grid_ref), 1e-4f);

                auto g_inplace = grad_out.clone();
                grid.zero_grad();
                grid.backward_in_place(in_f16, g_inplace, 0);
                EXPECT_LE(max_abs_diff(g_inplace, g_rgb_ref), 1e-6f);
                EXPECT_LE(max_abs_diff(grid.grad_slice(), g_grid_ref), 1e-4f);
            }
        }

        // Mixed-width exact aliasing and unsupported view storage must be rejected, and cross-stream
        // cache-miss/cache-hit/retired-stream transitions + FP16 loss reads must synchronize safely.
        {
            const auto u8_img = Tensor::zeros({3, 4, 4}, Device::CUDA, DataType::UInt8);
            auto u8_mut = u8_img.clone();
            const auto cpu_img = Tensor::zeros({3, 4, 4}, Device::CPU, DataType::Float32);
            const auto noncontig = make_rich_image_chw(8, 8, 0.1f).permute({1, 2, 0});
            EXPECT_ANY_THROW((void)FloatImageView(u8_img));
            EXPECT_ANY_THROW((void)MutableFloatImageView(u8_mut));
            EXPECT_ANY_THROW((void)FloatImageView(cpu_img));
            EXPECT_ANY_THROW((void)FloatImageView(noncontig));
        }

        ScopedCudaStream s1;
        ScopedCudaStream s2;
        ASSERT_EQ(s1.create(), cudaSuccess);
        ASSERT_EQ(s2.create(), cudaSuccess);

        const auto img_ref = make_rich_image_chw(H, W, 0.9f);
        const auto gt_ref = make_rich_image_chw(H, W, 1.5f);

        // Fresh unmaterialized grid created on s1, first used (cache miss + identity template) on s2,
        // then reused after s2 is released and destroyed.
        std::unique_ptr<BilateralGrid> fresh_grid;
        {
            CUDAStreamGuard g1(s1.handle);
            fresh_grid = std::make_unique<BilateralGrid>(
                1, 8, 4, 4, 1000, BilateralGrid::Config{}, BilateralGridParameterization::Affine);
        }
        Tensor fresh_out_s2;
        {
            Tensor img_s1;
            {
                CUDAStreamGuard g1(s1.handle);
                img_s1 = img_ref.clone();
            }
            {
                CUDAStreamGuard g2(s2.handle);
                fresh_out_s2 = fresh_grid->apply(img_s1, 0, {}, DataType::Float16, true);
            }
        }
        EXPECT_LE(max_abs_diff(fresh_out_s2, img_ref.clamp(0.0f, 1.0f).to(DataType::Float16)), 1e-6f);

        // Cross-stream PhotometricLoss (L1 + fused L1/SSIM) consuming an FP16 prediction produced on s1.
        PhotometricLoss photo_loss;
        const auto ref_f16 = img_ref.clamp(0.0f, 1.0f).to(DataType::Float16);
        auto ref_l1 = photo_loss.forward(ref_f16, gt_ref, {.lambda_dssim = 0.0f});
        ASSERT_TRUE(ref_l1.has_value());
        const auto ref_l1_grad = ref_l1->second.grad_image.clone();
        auto ref_fused = photo_loss.forward(ref_f16, gt_ref, {.lambda_dssim = 0.2f});
        ASSERT_TRUE(ref_fused.has_value());
        const auto ref_fused_grad = ref_fused->second.grad_image.clone();
        {
            Tensor pred_s1;
            {
                CUDAStreamGuard g1(s1.handle);
                pred_s1 = img_ref.clamp(0.0f, 1.0f).to(DataType::Float16);
            }
            {
                CUDAStreamGuard g2(s2.handle);
                auto cross_l1 = photo_loss.forward(pred_s1, gt_ref, {.lambda_dssim = 0.0f});
                ASSERT_TRUE(cross_l1.has_value());
                EXPECT_LE(max_abs_diff(cross_l1->second.grad_image, ref_l1_grad), 1e-6f);
                auto cross_fused = photo_loss.forward(pred_s1, gt_ref, {.lambda_dssim = 0.2f});
                ASSERT_TRUE(cross_fused.has_value());
                EXPECT_LE(max_abs_diff(cross_fused->second.grad_image, ref_fused_grad), 1e-6f);
            }
        }

        // Mixed-width alias check + cache-hit cross-stream check.
        {
            BilateralGrid grid(1, 8, 4, 4, 1000, {}, BilateralGridParameterization::Affine);
            fill_test_grid(grid);
            auto alias_buf = Tensor::zeros({3, 4, 4}, Device::CUDA, DataType::Float32);
            EXPECT_ANY_THROW(launch_bilateral_grid_slice_forward_chw(
                grid.grids().ptr<float>(), FloatImageView(alias_buf.data_ptr(), /*is_fp16=*/false),
                MutableFloatImageView(alias_buf.data_ptr(), /*is_fp16=*/true),
                4, 4, 8, 4, 4, nullptr, nullptr, {}, false));

            const auto out_ref = grid.apply(img_ref, 0, {}, DataType::Float16, true);
            Tensor out_cross;
            {
                Tensor img_s1;
                {
                    CUDAStreamGuard g1(s1.handle);
                    img_s1 = img_ref.clone();
                }
                {
                    CUDAStreamGuard g2(s2.handle);
                    out_cross = grid.apply(img_s1, 0, {}, DataType::Float16, true);
                }
            }
            EXPECT_EQ(max_abs_diff(out_cross, out_ref), 0.0f);
        }

        // Release and destroy s2 while fresh_grid still lives, then use fresh_grid on the default stream.
        fresh_out_s2 = {};
        s2.destroy();
        const auto post_retire = fresh_grid->apply(img_ref, 0, {}, DataType::Float16, true);
        EXPECT_LE(max_abs_diff(post_retire, img_ref.clamp(0.0f, 1.0f).to(DataType::Float16)), 1e-6f);
        fresh_grid.reset();
        s1.destroy();

        // Cross-stream SSIM backward with grad map, decoupled raw gradient with borrowed partials,
        // reused cross-stream ssim_error_map_forward, and undersized CalibrationCorrection rejection.
        ScopedCudaStream s3;
        ScopedCudaStream s4;
        ASSERT_EQ(s3.create(), cudaSuccess);
        ASSERT_EQ(s4.create(), cudaSuccess);
        {
            const auto dL_dmap = make_rich_image_chw(H, W, 0.3f).unsqueeze(0);
            SSIMContext ssim_ctx_ref;
            Tensor ssim_grad_ref;
            {
                auto [v, c] = ssim_forward(ref_f16, gt_ref, true);
                (void)v;
                ssim_ctx_ref = c;
                ssim_grad_ref = ssim_backward_with_grad_map(ssim_ctx_ref, dL_dmap);
            }
            // Workspace-backed SSIM forward on s3 -> ssim_backward_with_grad_map on s4 -> workspace reuse on s3.
            LossWorkspaceArena ssim_arena;
            SSIMContext ssim_ctx_s3;
            {
                CUDAStreamGuard g3(s3.handle);
                auto& sws = ssim_arena.ensure_pure_ssim({1, 3, static_cast<size_t>(H), static_cast<size_t>(W)});
                auto [v, c] = ssim_forward(ref_f16.clone(), gt_ref, sws, true);
                (void)v;
                ssim_ctx_s3 = c;
            }
            Tensor ssim_grad_s4;
            {
                CUDAStreamGuard g4(s4.handle);
                ssim_grad_s4 = ssim_backward_with_grad_map(ssim_ctx_s3, dL_dmap);
            }
            {
                CUDAStreamGuard g3(s3.handle);
                auto& sws = ssim_arena.ensure_pure_ssim({1, 3, static_cast<size_t>(H), static_cast<size_t>(W)});
                (void)ssim_forward(Tensor::zeros_like(ref_f16), gt_ref, sws, true);
            }
            EXPECT_LE(max_abs_diff(ssim_grad_s4, ssim_grad_ref), 1e-6f);

            // Reused error_map written on s3, reused on s4, then reused on s3 (fused zero-workspace path).
            SSIMMapWorkspace err_ws;
            Tensor err_map;
            {
                CUDAStreamGuard g3(s3.handle);
                ssim_error_map_forward(ref_f16, gt_ref, err_ws, err_map);
                EXPECT_EQ(err_map.stream(), s3.handle);
                EXPECT_FALSE(err_ws.cs_map.is_valid());
                EXPECT_FALSE(err_ws.ssim_map.is_valid());
            }
            const auto err_ref = err_map.clone();
            {
                CUDAStreamGuard g4(s4.handle);
                ssim_error_map_forward(ref_f16, gt_ref, err_ws, err_map);
                EXPECT_EQ(err_map.stream(), s4.handle);
            }
            EXPECT_LE(max_abs_diff(err_map, err_ref), 1e-6f);
            {
                CUDAStreamGuard g3(s3.handle);
                ssim_error_map_forward(ref_f16, gt_ref, err_ws, err_map);
                EXPECT_EQ(err_map.stream(), s3.handle);
            }
            EXPECT_LE(max_abs_diff(err_map, err_ref), 1e-6f);

            // Decoupled forward on s3 -> appearance backward on s4 (rehomes arena) -> raw backward on s3 ->
            // immediate arena reuse/overwrite on s4: verify numerical parity.
            LossWorkspaceArena raw_arena;
            const auto raw_f16 = img_ref.to(DataType::Float16);
            DecoupledFusedL1SSIMContext dec_ctx;
            {
                CUDAStreamGuard g3(s3.handle);
                auto& dws = raw_arena.ensure_decoupled({1, 3, static_cast<size_t>(H), static_cast<size_t>(W)});
                auto [l, c] = decoupled_fused_l1_ssim_forward(ref_f16, raw_f16, gt_ref, 0.2f, dws, true);
                (void)l;
                dec_ctx = c;
            }
            {
                CUDAStreamGuard g4(s4.handle);
                auto& dws = raw_arena.ensure_decoupled({1, 3, static_cast<size_t>(H), static_cast<size_t>(W)});
                (void)decoupled_fused_l1_ssim_backward(dec_ctx, dws);
            }
            Tensor raw_grad_s3 = Tensor::zeros({1, 3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
            {
                CUDAStreamGuard g3(s3.handle);
                accumulate_decoupled_raw_gradient(decoupled_raw_gradient(dec_ctx), raw_grad_s3);
            }
            {
                CUDAStreamGuard g4(s4.handle);
                auto& dws = raw_arena.ensure_decoupled({1, 3, static_cast<size_t>(H), static_cast<size_t>(W)});
                (void)decoupled_fused_l1_ssim_forward(Tensor::zeros_like(ref_f16), Tensor::zeros_like(raw_f16),
                                                      gt_ref, 0.2f, dws, true);
            }
            LossWorkspaceArena ref_arena;
            auto& ref_dws = ref_arena.ensure_decoupled({1, 3, static_cast<size_t>(H), static_cast<size_t>(W)});
            auto [rl, rc] = decoupled_fused_l1_ssim_forward(ref_f16, raw_f16, gt_ref, 0.2f, ref_dws, true);
            (void)rl;
            Tensor raw_grad_ref = Tensor::zeros({1, 3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
            accumulate_decoupled_raw_gradient(decoupled_raw_gradient(rc), raw_grad_ref);
            EXPECT_LE(max_abs_diff(raw_grad_s3, raw_grad_ref), 1e-6f);

            // CalibrationCorrection: reject undersized [1,H,W] FP16 render & FP16 weights,
            // and verify cross-stream warp(s4) + arena grad(s3) -> accumulate/clear_outside(s4) ->
            // actual grad_img overwrite(s3) + update(s3) with nonzero displacement matches reference.
            CalibrationCorrection calib_ref(1);
            CalibrationCorrection calib_cross(1);
            {
                std::vector<float> field(162, 0.0f);
                for (int i = 0; i < 81; ++i) {
                    field[2 * i] = 1.5f;
                    field[2 * i + 1] = -1.2f;
                }
                const auto init_field = Tensor::from_vector(field, calib_ref.field().shape(), Device::CUDA);
                calib_ref.field() = init_field.clone();
                calib_cross.field() = init_field.clone();
            }
            const auto bad_render = Tensor::zeros({1, static_cast<size_t>(H), static_cast<size_t>(W)},
                                                  Device::CUDA, DataType::Float16);
            Tensor empty_m, empty_s, empty_e;
            EXPECT_ANY_THROW(
                calib_cross.warp(0, 50.0f, 50.0f, 0, 0, gt_ref, bad_render, empty_m, empty_s, empty_e, true));

            const auto bad_weight = Tensor::ones({static_cast<size_t>(H), static_cast<size_t>(W)},
                                                 Device::CUDA, DataType::Float16);
            const auto good_weight = Tensor::ones({static_cast<size_t>(H), static_cast<size_t>(W)},
                                                  Device::CUDA, DataType::Float32);
            Tensor g_cleared_ref;
            {
                LossWorkspaceArena ref_grad_arena;
                auto& fws = ref_grad_arena.ensure_fused({1, 3, static_cast<size_t>(H), static_cast<size_t>(W)});
                auto [l, c] = fused_l1_ssim_forward(ref_f16, gt_ref, 0.2f, fws, true);
                (void)l;
                auto g = fused_l1_ssim_backward(c, fws).squeeze(0);
                const auto g_before = g.clone();
                Tensor mr, sr, er;
                (void)calib_ref.warp(0, 300.0f, 300.0f, 0, 0, gt_ref, ref_f16, mr, sr, er, true);
                calib_ref.accumulate(ref_f16, g, good_weight, static_cast<float>(3 * H * W), 0);
                calib_ref.clear_outside(g);
                g_cleared_ref = g.clone();
                EXPECT_GT(max_abs_diff(g_cleared_ref, g_before), 0.0f);
                calib_ref.update();
            }
            {
                LossWorkspaceArena cross_grad_arena;
                Tensor g_s3;
                {
                    CUDAStreamGuard g3(s3.handle);
                    auto& fws = cross_grad_arena.ensure_fused({1, 3, static_cast<size_t>(H), static_cast<size_t>(W)});
                    auto [l, c] = fused_l1_ssim_forward(ref_f16, gt_ref, 0.2f, fws, true);
                    (void)l;
                    g_s3 = fused_l1_ssim_backward(c, fws);
                }
                Tensor mc, sc, ec;
                Tensor g_cleared_s4;
                {
                    CUDAStreamGuard g4(s4.handle);
                    (void)calib_cross.warp(0, 300.0f, 300.0f, 0, 0, gt_ref, ref_f16, mc, sc, ec, true);
                    EXPECT_ANY_THROW(
                        calib_cross.accumulate(ref_f16, g_s3, bad_weight, static_cast<float>(3 * H * W), 0));
                    calib_cross.accumulate(ref_f16, g_s3, good_weight, static_cast<float>(3 * H * W), 0);
                    calib_cross.clear_outside(g_s3);
                    g_cleared_s4 = g_s3.clone();
                }
                {
                    CUDAStreamGuard g3(s3.handle);
                    auto& fws = cross_grad_arena.ensure_fused({1, 3, static_cast<size_t>(H), static_cast<size_t>(W)});
                    auto [l2, c2] = fused_l1_ssim_forward(Tensor::zeros_like(ref_f16), gt_ref, 0.2f, fws, true);
                    (void)l2;
                    const auto next_grad = fused_l1_ssim_backward(c2, fws);
                    // Workspace field stream metadata must reflect s3, not stale s4 from clear_outside.
                    EXPECT_EQ(next_grad.stream(), s3.handle);
                    calib_cross.update();
                }
                EXPECT_LE(max_abs_diff(g_cleared_s4, g_cleared_ref), 1e-6f);
                EXPECT_LE(max_abs_diff(calib_cross.field(), calib_ref.field()), 1e-6f);
            }

            // Auxiliary in-place gradient consumers (gradient_residual + censored clipping hinge)
            // on s4 mutating arena-backed grad_img from s3, followed by grad_img overwrite on s3.
            {
                GradientResidualWorkspace gr_ws;
                MaskPreprocessWorkspace mp_ws;
                const auto mask_hw = make_mask_hw(H, W);

                LossWorkspaceArena aux_ref_arena;
                auto& rfws = aux_ref_arena.ensure_fused({1, 3, static_cast<size_t>(H), static_cast<size_t>(W)});
                auto [rl, rc] = fused_l1_ssim_forward(ref_f16, gt_ref, 0.2f, rfws, true);
                (void)rl;
                auto g_aux_ref = fused_l1_ssim_backward(rc, rfws).squeeze(0);
                (void)gradient_residual_loss_gradient(ref_f16, gt_ref, mask_hw, g_aux_ref, 1.0f, gr_ws);
                (void)add_censored_clipping_hinge(mp_ws, ref_f16, gt_ref, mask_hw, g_aux_ref, 0.5f);
                const auto aux_expected = g_aux_ref.clone();

                LossWorkspaceArena aux_cross_arena;
                Tensor g_aux_s3;
                {
                    CUDAStreamGuard g3(s3.handle);
                    auto& fws = aux_cross_arena.ensure_fused({1, 3, static_cast<size_t>(H), static_cast<size_t>(W)});
                    auto [l, c] = fused_l1_ssim_forward(ref_f16, gt_ref, 0.2f, fws, true);
                    (void)l;
                    g_aux_s3 = fused_l1_ssim_backward(c, fws).squeeze(0);
                }
                Tensor aux_s4_copy;
                {
                    CUDAStreamGuard g4(s4.handle);
                    (void)gradient_residual_loss_gradient(ref_f16, gt_ref, mask_hw, g_aux_s3, 1.0f, gr_ws);
                    (void)add_censored_clipping_hinge(mp_ws, ref_f16, gt_ref, mask_hw, g_aux_s3, 0.5f);
                    aux_s4_copy = g_aux_s3.clone();
                }
                {
                    CUDAStreamGuard g3(s3.handle);
                    auto& fws = aux_cross_arena.ensure_fused({1, 3, static_cast<size_t>(H), static_cast<size_t>(W)});
                    auto [l2, c2] = fused_l1_ssim_forward(Tensor::zeros_like(ref_f16), gt_ref, 0.2f, fws, true);
                    (void)l2;
                    (void)fused_l1_ssim_backward(c2, fws);
                }
                EXPECT_LE(max_abs_diff(aux_s4_copy, aux_expected), 1e-6f);
            }

            // Independent workspace per-field rehoming when grad_img stream is mutated by clear_outside.
            {
                FusedL1SSIMWorkspace ind_ws;
                Tensor ind_grad_s3;
                {
                    CUDAStreamGuard g3(s3.handle);
                    auto [l, c] = fused_l1_ssim_forward(ref_f16, gt_ref, 0.2f, ind_ws, true);
                    (void)l;
                    ind_grad_s3 = fused_l1_ssim_backward(c, ind_ws);
                }
                {
                    CUDAStreamGuard g4(s4.handle);
                    calib_cross.clear_outside(ind_grad_s3);
                }
                {
                    CUDAStreamGuard g3(s3.handle);
                    auto [l2, c2] = fused_l1_ssim_forward(ref_f16, gt_ref, 0.2f, ind_ws, true);
                    (void)l2;
                    const auto next_ind_grad = fused_l1_ssim_backward(c2, ind_ws);
                    EXPECT_EQ(next_ind_grad.stream(), s3.handle);
                }
            }

            // Arena-backed single-channel SSIM map on s3 -> in-place launch_ssim_to_error_map on s4 ->
            // copy out on s4: verify destruction AND move-assignment independently with pool-allocation poison.
            {
                LossWorkspaceArena err_ref_arena;
                auto& ref_fws = err_ref_arena.ensure_fused({1, 3, static_cast<size_t>(H), static_cast<size_t>(W)});
                (void)fused_l1_ssim_forward(ref_f16, gt_ref, 0.2f, ref_fws, true);
                auto ref_alias_err = ref_fws.ssim_map.reshape({static_cast<int>(H), static_cast<int>(W)});
                launch_ssim_to_error_map(ref_fws.ssim_map, ref_alias_err);
                const auto err_expected = ref_alias_err.clone();
                const size_t arena_bytes = err_ref_arena.allocated_bytes();

                // Case A: destructor alone releases backing while s4 clone is in flight, then s3 allocates & poisons.
                Tensor err_destroy_copy;
                {
                    Tensor ssim_map_s3;
                    {
                        LossWorkspaceArena destroy_arena;
                        {
                            CUDAStreamGuard g3(s3.handle);
                            auto& fws =
                                destroy_arena.ensure_fused({1, 3, static_cast<size_t>(H), static_cast<size_t>(W)});
                            (void)fused_l1_ssim_forward(ref_f16, gt_ref, 0.2f, fws, true);
                            ssim_map_s3 = fws.ssim_map;
                        }
                        {
                            CUDAStreamGuard g4(s4.handle);
                            auto alias_err = ssim_map_s3.reshape({static_cast<int>(H), static_cast<int>(W)});
                            launch_ssim_to_error_map(ssim_map_s3, alias_err);
                            err_destroy_copy = alias_err.clone();
                        }
                        // Leave scope directly so ~LossWorkspaceArena() runs on a populated arena.
                    }
                    {
                        CUDAStreamGuard g3(s3.handle);
                        auto poison = Tensor::empty_exact({arena_bytes}, DataType::UInt8);
                        ASSERT_EQ(cudaMemsetAsync(poison.data_ptr(), 0xFF, arena_bytes, s3.handle), cudaSuccess);
                    }
                }
                EXPECT_LE(max_abs_diff(err_destroy_copy, err_expected), 1e-6f);

                // Case B: move-assignment replaces populated arena on s3, then s3 allocates & poisons.
                Tensor err_move_copy;
                {
                    LossWorkspaceArena move_arena;
                    Tensor ssim_map_s3;
                    {
                        CUDAStreamGuard g3(s3.handle);
                        auto& fws = move_arena.ensure_fused({1, 3, static_cast<size_t>(H), static_cast<size_t>(W)});
                        (void)fused_l1_ssim_forward(ref_f16, gt_ref, 0.2f, fws, true);
                        ssim_map_s3 = fws.ssim_map;
                    }
                    {
                        CUDAStreamGuard g4(s4.handle);
                        auto alias_err = ssim_map_s3.reshape({static_cast<int>(H), static_cast<int>(W)});
                        launch_ssim_to_error_map(ssim_map_s3, alias_err);
                        err_move_copy = alias_err.clone();
                    }
                    {
                        CUDAStreamGuard g3(s3.handle);
                        move_arena = LossWorkspaceArena{};
                        auto poison = Tensor::empty_exact({arena_bytes}, DataType::UInt8);
                        ASSERT_EQ(cudaMemsetAsync(poison.data_ptr(), 0xFF, arena_bytes, s3.handle), cudaSuccess);
                    }
                }
                EXPECT_LE(max_abs_diff(err_move_copy, err_expected), 1e-6f);
            }
        }
        s4.destroy();
        s3.destroy();
    }

    TEST_F(Fp16AppearanceIntermediatesTest, ChainedAppearanceReplayMatchesNonReplayAndFp32) {
        constexpr int H = 48;
        constexpr int W = 64;
        const auto raw = make_rich_image_chw(H, W, 0.2f);
        const auto loss_grad = make_rich_image_chw(H, W, 1.4f) - 0.5f;

        // Mode A (exposure_correction == true): PPISP(FP16, clamp=false) -> BilateralGrid::apply_in_place(clamp=true),
        // backward replays PPISP(FP16, clamp=false).
        {
            auto ppisp = make_test_ppisp();
            BilateralGrid grid(1, 8, 4, 4, 1000, {}, BilateralGridParameterization::ExposureChroma);
            fill_test_grid(grid);

            const auto fp32_mid = ppisp->apply(raw, 1, 10, {}, DataType::Float32, false);
            const auto fp32_out = grid.apply(fp32_mid, 0, {}, DataType::Float32, true);
            auto fp32_grad = loss_grad.clone();
            grid.zero_grad();
            grid.backward_in_place(fp32_mid, fp32_grad, 0);
            const auto fp32_grid_grad = grid.grad_slice().clone();
            ppisp->zero_grad();
            ppisp->backward_in_place(raw, fp32_grad, 1, 10);

            auto fp16_corr = ppisp->apply(raw, 1, 10, {}, DataType::Float16, false);
            const auto saved_mid = fp16_corr.clone();
            grid.apply_in_place(fp16_corr, 0, {}, true);
            EXPECT_LE(max_abs_diff(fp16_corr, fp32_out), 2.5e-3f);

            const auto replayed_mid = ppisp->apply(raw, 1, 10, {}, DataType::Float16, false);
            EXPECT_EQ(max_abs_diff(replayed_mid, saved_mid), 0.0f);

            auto fp16_grad = loss_grad.clone();
            grid.zero_grad();
            grid.backward_in_place(replayed_mid, fp16_grad, 0);
            const auto fp16_grid_grad = grid.grad_slice().clone();
            ppisp->zero_grad();
            ppisp->backward_in_place(raw, fp16_grad, 1, 10);

            EXPECT_LE(max_abs_diff(fp16_grad, fp32_grad), 3e-3f);
            EXPECT_LE(max_abs_diff(fp16_grid_grad, fp32_grid_grad), 5e-2f);
        }

        // Mode B (exposure_correction == false): BilateralGrid(FP16, clamp=false) -> PPISP::apply_in_place(),
        // backward replays BilateralGrid(FP16, clamp=false).
        {
            auto ppisp = make_test_ppisp();
            BilateralGrid grid(1, 8, 4, 4, 1000, {}, BilateralGridParameterization::Affine);
            fill_test_grid(grid);

            const auto fp32_mid = grid.apply(raw, 0, {}, DataType::Float32, false);
            const auto fp32_out = ppisp->apply(fp32_mid, 1, 10, {}, DataType::Float32, false);
            auto fp32_grad = loss_grad.clone();
            ppisp->zero_grad();
            ppisp->backward_in_place(fp32_mid, fp32_grad, 1, 10);
            grid.zero_grad();
            grid.backward_in_place(raw, fp32_grad, 0);

            auto fp16_corr = grid.apply(raw, 0, {}, DataType::Float16, false);
            const auto saved_mid = fp16_corr.clone();
            ppisp->apply_in_place(fp16_corr, 1, 10);
            EXPECT_LE(max_abs_diff(fp16_corr, fp32_out), 2.5e-3f);

            const auto replayed_mid = grid.apply(raw, 0, {}, DataType::Float16, false);
            EXPECT_EQ(max_abs_diff(replayed_mid, saved_mid), 0.0f);

            auto fp16_grad = loss_grad.clone();
            ppisp->zero_grad();
            ppisp->backward_in_place(replayed_mid, fp16_grad, 1, 10);
            grid.zero_grad();
            grid.backward_in_place(raw, fp16_grad, 0);

            EXPECT_LE(max_abs_diff(fp16_grad, fp32_grad), 3e-3f);
        }
    }

    TEST_F(Fp16AppearanceIntermediatesTest, AllPhotometricAndAuxiliaryConsumersMatchFp32PromotedInput) {
        constexpr int H = 48;
        constexpr int W = 64;
        const auto pred_f16 = make_rich_image_chw(H, W, 0.1f).clamp(0.0f, 1.0f).to(DataType::Float16);
        const auto pred_f32 = pred_f16.to(DataType::Float32);
        const auto raw_f32 = make_rich_image_chw(H, W, 0.6f).clamp(0.0f, 1.0f);
        const auto gt_f32 = make_rich_image_chw(H, W, 1.1f).clamp(0.0f, 1.0f);
        const auto gt_u8 = (gt_f32 * 255.0f).clamp(0.0f, 255.0f).to(DataType::UInt8);
        const auto mask = make_mask_hw(H, W);

        // 1) PhotometricLoss: pure L1, fused L1+SSIM, pure SSIM (FP32 and UInt8 GT).
        PhotometricLoss photo_loss;
        for (const float lambda_dssim : {0.0f, 0.2f, 1.0f}) {
            for (const bool u8_gt : {false, true}) {
                const Tensor& gt = u8_gt ? gt_u8 : gt_f32;
                auto r_ref = photo_loss.forward(pred_f32, gt, {.lambda_dssim = lambda_dssim});
                ASSERT_TRUE(r_ref.has_value()) << r_ref.error();
                const float loss_ref = r_ref->first.item<float>();
                const auto grad_ref = r_ref->second.grad_image.clone();

                auto r_f16 = photo_loss.forward(pred_f16, gt, {.lambda_dssim = lambda_dssim});
                ASSERT_TRUE(r_f16.has_value()) << r_f16.error();
                EXPECT_NEAR(r_f16->first.item<float>(), loss_ref, 1e-5f);
                EXPECT_LE(max_abs_diff(r_f16->second.grad_image, grad_ref), 1e-6f);
            }
        }

        // 2) Decoupled fused L1+SSIM.
        {
            LossWorkspaceArena arena;
            auto [l_ref, ctx_ref] = decoupled_fused_l1_ssim_forward(pred_f32, raw_f32, gt_u8, 0.2f, arena.decoupled(), true);
            auto g_ref = decoupled_fused_l1_ssim_backward(ctx_ref, arena.decoupled());
            const float loss_ref = l_ref.item<float>();
            const auto gc_ref = g_ref.grad_corrected.clone();

            auto [l_f16, ctx_f16] = decoupled_fused_l1_ssim_forward(pred_f16, raw_f32, gt_u8, 0.2f, arena.decoupled(), true);
            auto g_f16 = decoupled_fused_l1_ssim_backward(ctx_f16, arena.decoupled());
            EXPECT_NEAR(l_f16.item<float>(), loss_ref, 1e-5f);
            EXPECT_LE(max_abs_diff(g_f16.grad_corrected, gc_ref), 1e-6f);
        }

        // 3) Masked fused L1+SSIM (standard + decoupled) and masked value reporter.
        {
            LossWorkspaceArena arena;
            {
                auto [l_ref, ctx_ref] = masked_fused_l1_ssim_forward(
                    pred_f32, gt_u8, mask, 0.2f, arena.masked_fused(), 0.0f);
                const auto g_ref = masked_fused_l1_ssim_backward(ctx_ref, arena.masked_fused()).clone();
                const float loss_ref = l_ref.item<float>();

                auto [l_f16, ctx_f16] = masked_fused_l1_ssim_forward(
                    pred_f16, gt_u8, mask, 0.2f, arena.masked_fused(), 0.0f);
                const auto g_f16 = masked_fused_l1_ssim_backward(ctx_f16, arena.masked_fused());
                EXPECT_NEAR(l_f16.item<float>(), loss_ref, 1e-5f);
                EXPECT_LE(max_abs_diff(g_f16, g_ref), 1e-6f);
            }
            {
                auto [l_ref, ctx_ref] = masked_decoupled_fused_l1_ssim_forward(
                    pred_f32, raw_f32, gt_u8, mask, 0.2f, arena.masked_decoupled(), 0.0f);
                auto g_ref = masked_decoupled_fused_l1_ssim_backward(ctx_ref, arena.masked_decoupled());
                const float loss_ref = l_ref.item<float>();
                const auto gc_ref = g_ref.grad_corrected.clone();

                auto [l_f16, ctx_f16] = masked_decoupled_fused_l1_ssim_forward(
                    pred_f16, raw_f32, gt_u8, mask, 0.2f, arena.masked_decoupled(), 0.0f);
                auto g_f16 = masked_decoupled_fused_l1_ssim_backward(ctx_f16, arena.masked_decoupled());
                EXPECT_NEAR(l_f16.item<float>(), loss_ref, 1e-5f);
                EXPECT_LE(max_abs_diff(g_f16.grad_corrected, gc_ref), 1e-6f);
            }
            for (const bool decoupled : {false, true}) {
                const Tensor raw_in = decoupled ? raw_f32 : Tensor{};
                MaskedL1SSIMValueWorkspace val_ws;
                masked_fused_l1_ssim_value(pred_f32, raw_in, gt_u8, mask, 0.2f, val_ws);
                const float val_ref = val_ws.loss.item<float>();
                masked_fused_l1_ssim_value(pred_f16, raw_in, gt_u8, mask, 0.2f, val_ws);
                EXPECT_NEAR(val_ws.loss.item<float>(), val_ref, 1e-5f);
            }
        }

        // 4) Blur-tolerant loss (unmasked & masked, decoupled & non-decoupled).
        {
            LossWorkspaceArena arena;
            for (const bool use_mask : {false, true}) {
                for (const bool decoupled : {false, true}) {
                    const Tensor raw_in = decoupled ? raw_f32 : Tensor{};
                    const Tensor mask_in = use_mask ? mask : Tensor{};
                    auto r_ref = blur_tolerant_loss(
                        pred_f32, raw_in, gt_u8, mask_in, 0.2f, 1.5f, arena, 0.0f, Tensor{}, 0, DensifyMap::Ssim);
                    const float loss_ref = r_ref.loss.item<float>();
                    const auto gc_ref = r_ref.grad_corrected.clone();

                    auto r_f16 = blur_tolerant_loss(
                        pred_f16, raw_in, gt_u8, mask_in, 0.2f, 1.5f, arena, 0.0f, Tensor{}, 0, DensifyMap::Ssim);
                    EXPECT_NEAR(r_f16.loss.item<float>(), loss_ref, 1e-5f);
                    EXPECT_LE(max_abs_diff(r_f16.grad_corrected, gc_ref), 1e-6f);
                }
            }
        }

        // 5) SSIM error map forward (SSIM and CS).
        {
            SSIMMapWorkspace ws;
            Tensor em_ref, em_f16;
            for (const bool cs : {false, true}) {
                ssim_error_map_forward(pred_f32, gt_u8, ws, em_ref, cs);
                const auto expected = em_ref.clone();
                ssim_error_map_forward(pred_f16, gt_u8, ws, em_f16, cs);
                EXPECT_LE(max_abs_diff(em_f16, expected), 1e-6f);
            }
        }

        // 6) Censored clipping hinge (both Float32 and UInt8 GT).
        {
            MaskPreprocessWorkspace ws;
            for (const bool u8_gt : {false, true}) {
                const Tensor& gt = u8_gt ? gt_u8 : gt_f32;
                auto g_ref = Tensor::zeros_like(pred_f32);
                auto g_f16 = Tensor::zeros_like(pred_f32);
                const float l_ref = add_censored_clipping_hinge(ws, pred_f32, gt, mask, g_ref, 0.5f).item<float>();
                const float l_f16 = add_censored_clipping_hinge(ws, pred_f16, gt, mask, g_f16, 0.5f).item<float>();
                EXPECT_NEAR(l_f16, l_ref, 1e-6f);
                EXPECT_LE(max_abs_diff(g_f16, g_ref), 1e-6f);
            }
        }

        // 7) Gradient residual, Haar detail energy, and contrast-deficit error map.
        {
            GradientResidualWorkspace ws;
            const float l_ref = gradient_residual_loss(pred_f32, gt_u8, mask, 1.0f, ws).item<float>();
            const float l_f16 = gradient_residual_loss(pred_f16, gt_u8, mask, 1.0f, ws).item<float>();
            EXPECT_NEAR(l_f16, l_ref, 1e-6f);

            auto g_ref = Tensor::zeros_like(pred_f32);
            auto g_f16 = Tensor::zeros_like(pred_f32);
            const float lg_ref = gradient_residual_loss_gradient(pred_f32, gt_u8, mask, g_ref, 1.0f, ws).item<float>();
            const float lg_f16 = gradient_residual_loss_gradient(pred_f16, gt_u8, mask, g_f16, 1.0f, ws).item<float>();
            EXPECT_NEAR(lg_f16, lg_ref, 1e-6f);
            EXPECT_LE(max_abs_diff(g_f16, g_ref), 1e-6f);

            auto hg_ref = Tensor::zeros_like(pred_f32);
            auto hg_f16 = Tensor::zeros_like(pred_f32);
            const float hl_ref = haar_detail_loss_gradient(pred_f32, gt_u8, mask, hg_ref, 1.5f, ws).item<float>();
            const float hl_f16 = haar_detail_loss_gradient(pred_f16, gt_u8, mask, hg_f16, 1.5f, ws).item<float>();
            EXPECT_NEAR(hl_f16, hl_ref, 1e-6f);
            EXPECT_LE(max_abs_diff(hg_f16, hg_ref), 1e-6f);

            auto em_ref = Tensor::zeros({static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
            auto em_f16 = Tensor::zeros({static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
            add_contrast_deficit_error_map(pred_f32, gt_u8, &mask, em_ref, 0.5f);
            add_contrast_deficit_error_map(pred_f16, gt_u8, &mask, em_f16, 0.5f);
            EXPECT_LE(max_abs_diff(em_f16, em_ref), 1e-6f);
        }

        // 8) CalibrationCorrection warp and accumulate with FP16 render.
        {
            CalibrationCorrection fit_ref(1);
            CalibrationCorrection fit_f16(1);
            std::vector<float> field(162, 0.0f);
            for (int i = 0; i < 81; ++i) {
                field[2 * i] = 1.2f;
                field[2 * i + 1] = -0.8f;
            }
            fit_ref.field() = Tensor::from_vector(field, fit_ref.field().shape(), Device::CUDA);
            fit_f16.field() = Tensor::from_vector(field, fit_f16.field().shape(), Device::CUDA);

            Tensor m_ref, s_ref, e_ref;
            Tensor m_f16, s_f16, e_f16;
            const auto w_ref = fit_ref.warp(0, 300.0f, 300.0f, 0, 0, gt_u8, pred_f32, m_ref, s_ref, e_ref);
            const auto w_f16 = fit_f16.warp(0, 300.0f, 300.0f, 0, 0, gt_u8, pred_f16, m_f16, s_f16, e_f16);
            EXPECT_LE(max_abs_diff(w_f16, w_ref), 1e-6f);

            const auto loss_g = (pred_f32 - w_ref) * 1e-4f;
            fit_ref.accumulate(pred_f32, loss_g, mask, static_cast<float>(3 * H * W), 0);
            fit_f16.accumulate(pred_f16, loss_g, mask, static_cast<float>(3 * H * W), 0);
            fit_ref.update();
            fit_f16.update();
            EXPECT_LE(max_abs_diff(fit_f16.field(), fit_ref.field()), 1e-6f);
        }

        // 9) BackgroundSH::accumulate_sfm_sky_evidence with FP16 corrected render.
        {
            BackgroundSH sky(3);
            constexpr float kShC0 = 0.28209479177387814f;
            constexpr size_t kCoeffs = static_cast<size_t>(sky::num_coeffs(3));
            std::vector<float> c_init(3u * kCoeffs, 0.0f);
            c_init[0] = (0.31f - sky::kColorOffset) / kShC0;
            c_init[1] = (0.49f - sky::kColorOffset) / kShC0;
            c_init[2] = (0.66f - sky::kColorOffset) / kShC0;
            sky.set_prior_anchor(c_init, {0.0f, -1.0f, 0.0f});
            sky.set_coefficient_values(c_init);

            constexpr int SW = 32;
            constexpr int SH = 32;
            const auto rot_t = Tensor::eye(3, Device::CPU);
            const auto t_t = Tensor::zeros({3}, Device::CPU);
            const auto cam = std::make_unique<Camera>(
                rot_t, t_t, 40.0f, 40.0f, SW * 0.5f, SH * 0.5f, Tensor{}, Tensor{},
                CameraModelType::PINHOLE, "fp16_sky", std::filesystem::path{},
                std::filesystem::path{}, SW, SH, 0);
            const auto means = Tensor::from_vector(std::vector<float>{0.0f, 0.0f, 10.0f}, {1, 3}, Device::CUDA);
            const auto op = Tensor::from_vector(std::vector<float>{2.0f}, {1}, Device::CUDA);
            const auto raw_sky = Tensor::full({3, SH, SW}, 0.5f, Device::CUDA, DataType::Float32);
            const auto corr_f16 = raw_sky.to(DataType::Float16);
            const auto corr_f32 = corr_f16.to(DataType::Float32);
            const auto sd_sky = Tensor::full({SH, SW}, -2.0f, Device::CUDA, DataType::Float32);
            const auto alpha = Tensor::full({SH, SW}, 0.9f, Device::CUDA, DataType::Float32);
            const auto depth = Tensor::full({SH, SW}, 9.0f, Device::CUDA, DataType::Float32);

            auto vis_ref = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            auto sky_ref = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            auto fg_ref = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            ASSERT_TRUE(sky.accumulate_sfm_sky_evidence(
                means, op, *cam, raw_sky, corr_f32, corr_f32, sd_sky, Tensor{}, alpha, depth, vis_ref, sky_ref, fg_ref));

            auto vis_f16 = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            auto sky_f16 = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            auto fg_f16 = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            ASSERT_TRUE(sky.accumulate_sfm_sky_evidence(
                means, op, *cam, raw_sky, corr_f16, corr_f32, sd_sky, Tensor{}, alpha, depth, vis_f16, sky_f16, fg_f16));

            EXPECT_EQ(vis_f16.cpu().to_vector(), vis_ref.cpu().to_vector());
            EXPECT_EQ(sky_f16.cpu().to_vector(), sky_ref.cpu().to_vector());
            EXPECT_EQ(fg_f16.cpu().to_vector(), fg_ref.cpu().to_vector());
        }
    }

    TEST_F(Fp16AppearanceIntermediatesTest, HighResIntermediateFootprintReduction) {
        constexpr size_t H = 3072;
        constexpr size_t W = 4096;
        constexpr size_t kFp32ImageBytes = 3u * H * W * sizeof(float);    // 144 MiB
        constexpr size_t kFp16ImageBytes = 3u * H * W * sizeof(uint16_t); // 72 MiB

        auto ppisp = make_test_ppisp();
        BilateralGrid grid(1, 8, 4, 4, 1000, {}, BilateralGridParameterization::ExposureChroma);
        fill_test_grid(grid);

        const auto raw = Tensor::full({3, H, W}, 0.42f, Device::CUDA, DataType::Float32);
        ASSERT_EQ(raw.bytes(), kFp32ImageBytes);

        // Chained grid + PPISP now keeps a single FP16 corrected image live through the loss (72 MiB vs 288 MiB).
        auto corrected = grid.apply(raw, 0, {}, DataType::Float16, false);
        ppisp->apply_in_place(corrected, 1, 10);
        cudaDeviceSynchronize();

        EXPECT_EQ(corrected.dtype(), DataType::Float16);
        EXPECT_EQ(corrected.bytes(), kFp16ImageBytes);
        EXPECT_EQ(corrected.bytes() * 2u, kFp32ImageBytes);
        EXPECT_EQ(corrected.bytes() * 4u, 2u * kFp32ImageBytes);
    }

} // namespace
