/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/nn.hpp"
#include "core/nn/models/anycalib.hpp"
#include "core/nn/models/anycalib_default.hpp"
#include "core/nn/weight_file.hpp"
#include "core/tensor/internal/memory_pool.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numbers>
#include <vector>

namespace {
    using lfs::core::Device;
    using lfs::core::Tensor;
    using lfs::core::TensorShape;
    using lfs::core::nn::models::AnyCalib;
    using lfs::core::nn::models::AnyCalibCameraModel;
    using lfs::core::nn::models::AnyCalibFitOptions;

    bool has_cuda() {
        int devices = 0;
        return cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;
    }

    Tensor synthetic_pinhole_rays(int h, int w, double fx, double fy, double cx, double cy) {
        std::vector<float> rays(size_t(h) * w * 3);
        for (int y = 0; y < h; ++y) {
            const double my = (y + 0.5 - cy) / fy;
            for (int x = 0; x < w; ++x) {
                const double mx = (x + 0.5 - cx) / fx;
                const double inv_r = 1.0 / std::sqrt(mx * mx + my * my + 1.0);
                const size_t i = (size_t(y) * w + x) * 3;
                rays[i + 0] = static_cast<float>(mx * inv_r);
                rays[i + 1] = static_cast<float>(my * inv_r);
                rays[i + 2] = static_cast<float>(inv_r);
            }
        }
        return Tensor::from_vector(rays, TensorShape({1, size_t(h), size_t(w), 3}), Device::CPU);
    }

    Tensor synthetic_kb_rays(int h, int w, double f, double cx, double cy,
                             double k1, double k2, double k3, double k4) {
        std::vector<float> rays(size_t(h) * w * 3);
        for (int y = 0; y < h; ++y) {
            const double my = (y + 0.5 - cy) / f;
            for (int x = 0; x < w; ++x) {
                const double mx = (x + 0.5 - cx) / f;
                const double rd = std::hypot(mx, my);
                const size_t i = (size_t(y) * w + x) * 3;
                if (rd < 1e-12) {
                    rays[i + 0] = 0.0f;
                    rays[i + 1] = 0.0f;
                    rays[i + 2] = 1.0f;
                    continue;
                }
                double t = std::min(rd, std::numbers::pi * 0.45);
                for (int it = 0; it < 20; ++it) {
                    const double t2 = t * t;
                    const double p = 1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)));
                    const double dp = 1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + t2 * 9.0 * k4)));
                    t -= (t * p - rd) / dp;
                }
                const double s = std::sin(t) / rd;
                rays[i + 0] = static_cast<float>(mx * s);
                rays[i + 1] = static_cast<float>(my * s);
                rays[i + 2] = static_cast<float>(std::cos(t));
            }
        }
        return Tensor::from_vector(rays, TensorShape({1, size_t(h), size_t(w), 3}), Device::CPU);
    }
} // namespace

TEST(AnyCalibTest, FitCameraRecoversExactPinholeAndScaleShift) {
    constexpr int H = 84, W = 112;
    constexpr double kF = 95.0, kCx = 58.2, kCy = 40.7;
    auto rays = synthetic_pinhole_rays(H, W, kF, kF, kCx, kCy);

    // Reverse scale/shift test: pretend pred_size was scaled by 0.5 and shifted by (-10, -5).
    auto fit = AnyCalib::fit_camera(rays, 244, 178, 0.5, 0.5, -10.0, -5.0,
                                    {.model = AnyCalibCameraModel::SimplePinhole});
    ASSERT_TRUE(fit.has_value()) << std::string(fit.error().detail());
    EXPECT_TRUE(fit->valid);
    EXPECT_NEAR(fit->fx, kF / 0.5, 1e-2);
    EXPECT_NEAR(fit->fy, kF / 0.5, 1e-2);
    EXPECT_NEAR(fit->cx, (kCx + 10.0) / 0.5, 1e-2);
    EXPECT_NEAR(fit->cy, (kCy + 5.0) / 0.5, 1e-2);
    EXPECT_LT(fit->rms_angular_error_deg, 1e-3);

    // Anisotropic Pinhole
    auto rays_aniso = synthetic_pinhole_rays(H, W, 88.0, 104.0, 56.0, 42.0);
    auto fit_aniso = AnyCalib::fit_camera(rays_aniso, W, H, 1.0, 1.0, 0.0, 0.0,
                                          {.model = AnyCalibCameraModel::Pinhole});
    ASSERT_TRUE(fit_aniso.has_value());
    EXPECT_NEAR(fit_aniso->fx, 88.0, 1e-2);
    EXPECT_NEAR(fit_aniso->fy, 104.0, 1e-2);
    EXPECT_LT(fit_aniso->rms_angular_error_deg, 1e-3);
}

TEST(AnyCalibTest, FitCameraRecoversKannalaBrandtFisheye) {
    constexpr int H = 98, W = 98;
    constexpr double kF = 42.0, kCx = 49.0, kCy = 49.0;
    constexpr double k1 = -0.05, k2 = 0.01, k3 = -0.002, k4 = 0.0005;
    auto rays = synthetic_kb_rays(H, W, kF, kCx, kCy, k1, k2, k3, k4);
    auto fit = AnyCalib::fit_camera(rays, W, H, 1.0, 1.0, 0.0, 0.0,
                                    {.model = AnyCalibCameraModel::SimpleKannalaBrandt});
    ASSERT_TRUE(fit.has_value()) << std::string(fit.error().detail());
    EXPECT_TRUE(fit->valid);
    EXPECT_NEAR(fit->fx, kF, 0.25);
    EXPECT_NEAR(fit->cx, kCx, 0.1);
    EXPECT_NEAR(fit->cy, kCy, 0.1);
    EXPECT_NEAR(fit->distortion[0], k1, 5e-3);
    EXPECT_LT(fit->rms_angular_error_deg, 1e-2);
}

TEST(AnyCalibTest, EndToEndInferenceWhenWeightsAvailable) {
    if (!has_cuda())
        GTEST_SKIP() << "CUDA device unavailable";
    const auto weights = lfs::core::nn::models::defaultAnyCalibWeightsPath();
    if (weights.empty() || !std::filesystem::is_regular_file(weights))
        GTEST_SKIP() << "AnyCalib weights not cached locally";

    auto loaded = AnyCalib::load(weights, Device::CUDA);
    ASSERT_TRUE(loaded.has_value()) << std::string(loaded.error().detail());

    constexpr int H = 240, W = 320;
    std::vector<float> img_data(size_t(3) * H * W);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t p = size_t(y) * W + x;
            img_data[0 * H * W + p] = float((x + y) % 256) / 255.0f;
            img_data[1 * H * W + p] = float(x) / float(W);
            img_data[2 * H * W + p] = float(y) / float(H);
        }
    }
    auto rgb = Tensor::from_vector(img_data, TensorShape({1, 3, H, W}), Device::CUDA);
    auto out = loaded->forward(rgb, {.model = AnyCalibCameraModel::SimplePinhole});
    ASSERT_TRUE(out.has_value()) << std::string(out.error().detail());
    EXPECT_TRUE(out->intrinsics.valid);
    EXPECT_GT(out->intrinsics.fx, 30.0);
    EXPECT_GT(out->intrinsics.hfov_deg, 10.0);
    EXPECT_LT(out->intrinsics.hfov_deg, 175.0);
    EXPECT_EQ(out->rays.shape()[0], 1u);
    EXPECT_EQ(out->rays.shape()[3], 3u);
}

TEST(AnyCalibTest, FitCameraRecoversSimpleRadialCenterPixelAndAnisotropicScaleShift) {
    // Odd dimensions with principal point landing exactly on pixel (56, 42) so rd == 0 is hit.
    constexpr int H = 85, W = 113;
    constexpr double kF = 92.0, kCx = 56.5, kCy = 42.5;
    constexpr double k1 = -0.16, k2 = 0.04;

    auto make_radial_rays = [&](double c1, double c2) {
        std::vector<float> rays(size_t(H) * W * 3);
        for (int y = 0; y < H; ++y) {
            const double yd = (y + 0.5 - kCy) / kF;
            for (int x = 0; x < W; ++x) {
                const double xd = (x + 0.5 - kCx) / kF;
                const double rd = std::hypot(xd, yd);
                const size_t i = (size_t(y) * W + x) * 3;
                if (rd < 1e-12) {
                    rays[i + 0] = 0.0f;
                    rays[i + 1] = 0.0f;
                    rays[i + 2] = 1.0f;
                    continue;
                }
                double ru = rd;
                for (int it = 0; it < 25; ++it) {
                    const double r2 = ru * ru;
                    const double fval = ru * (1.0 + r2 * (c1 + c2 * r2)) - rd;
                    const double df = 1.0 + r2 * (3.0 * c1 + 5.0 * c2 * r2);
                    ru -= fval / df;
                }
                const double s = ru / rd;
                const double xu = xd * s;
                const double yu = yd * s;
                const double inv_n = 1.0 / std::sqrt(xu * xu + yu * yu + 1.0);
                rays[i + 0] = static_cast<float>(xu * inv_n);
                rays[i + 1] = static_cast<float>(yu * inv_n);
                rays[i + 2] = static_cast<float>(inv_n);
            }
        }
        return Tensor::from_vector(rays, TensorShape({1, size_t(H), size_t(W), 3}), Device::CPU);
    };

    // 1. 2-coefficient SimpleRadial with exact center pixel (rd == 0) + anisotropic scale/shift.
    auto rays2 = make_radial_rays(k1, k2);
    auto fit2 = AnyCalib::fit_camera(
        rays2, 226, 340, 0.5, 0.25, -4.0, -2.0,
        {.model = AnyCalibCameraModel::SimpleRadial, .fix_principal_point = false, .num_radial_coeffs = 2});
    ASSERT_TRUE(fit2.has_value()) << std::string(fit2.error().detail());
    EXPECT_TRUE(fit2->valid);
    EXPECT_TRUE(std::isfinite(fit2->fx) && std::isfinite(fit2->distortion[0]) && std::isfinite(fit2->distortion[1]));
    EXPECT_NEAR(fit2->distortion[0], k1, 5e-3);
    EXPECT_NEAR(fit2->distortion[1], k2, 1e-2);
    EXPECT_NEAR(fit2->cx, (kCx + 4.0) / 0.5, 0.2);
    EXPECT_NEAR(fit2->cy, (kCy + 2.0) / 0.25, 0.4);
    EXPECT_LT(fit2->rms_angular_error_deg, 1e-2);

    // 2. 1-coefficient SimpleRadial with fixed principal point.
    auto rays1 = make_radial_rays(-0.18, 0.0);
    auto fit1 = AnyCalib::fit_camera(
        rays1, W, H, 1.0, 1.0, 0.0, 0.0,
        {.model = AnyCalibCameraModel::SimpleRadial, .fix_principal_point = true, .num_radial_coeffs = 1});
    ASSERT_TRUE(fit1.has_value()) << std::string(fit1.error().detail());
    EXPECT_TRUE(fit1->valid);
    EXPECT_NEAR(fit1->fx, kF, 0.2);
    EXPECT_NEAR(fit1->distortion[0], -0.18, 3e-3);
    EXPECT_LT(fit1->rms_angular_error_deg, 1e-2);
}

TEST(AnyCalibTest, FitCameraRejectsInvalidInputsAndTruncatedWeights) {
    auto rays = synthetic_pinhole_rays(32, 32, 40.0, 40.0, 16.0, 16.0);
    EXPECT_FALSE(AnyCalib::fit_camera(rays, 0, 32, 1.0, 1.0, 0.0, 0.0).has_value());
    EXPECT_FALSE(AnyCalib::fit_camera(rays, 32, -5, 1.0, 1.0, 0.0, 0.0).has_value());
    EXPECT_FALSE(AnyCalib::fit_camera(rays, 32, 32, 0.0, 1.0, 0.0, 0.0).has_value());
    EXPECT_FALSE(AnyCalib::fit_camera(rays, 32, 32, 1.0, -1.0, 0.0, 0.0).has_value());
    EXPECT_FALSE(AnyCalib::fit_camera(rays, 32, 32, 1.0, 1.0, std::numeric_limits<double>::quiet_NaN(), 0.0).has_value());

    // Build a syntactically valid LFW1 archive with 0 tensors so WeightFile::open succeeds
    // and AnyCalib::load(*wf, ...) strictly rejects the missing weights with DataLoss.
    const auto tmp = std::filesystem::temp_directory_path() / "lfs_test_truncated_anycalib.lfw";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(f.good());
        const std::string header =
            R"({"format":"lfw","meta":{"architecture":"anycalib_gen","architecture_schema":1},"tensors":{},"version":1})";
        const uint32_t hdr_len = static_cast<uint32_t>(header.size());
        f.write("LFW1", 4);
        f.write(reinterpret_cast<const char*>(&hdr_len), 4);
        f.write(header.data(), static_cast<std::streamsize>(header.size()));
        const size_t pad = ((8 + header.size() + 63) & ~size_t(63)) - (8 + header.size());
        if (pad > 0) {
            std::vector<char> zeros(pad, 0);
            f.write(zeros.data(), static_cast<std::streamsize>(pad));
        }
    }
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } cleanup{tmp};

    auto wf = lfs::core::nn::WeightFile::open(tmp);
    ASSERT_TRUE(wf.has_value()) << std::string(wf.error().detail());
    auto bad_cpu = AnyCalib::load(*wf, Device::CPU);
    ASSERT_FALSE(bad_cpu.has_value());
    EXPECT_EQ(bad_cpu.error().code(), lfs::ErrorCode::InvalidArgument);
    if (has_cuda()) {
        auto bad_cuda = AnyCalib::load(*wf, Device::CUDA);
        ASSERT_FALSE(bad_cuda.has_value());
        EXPECT_EQ(bad_cuda.error().code(), lfs::ErrorCode::DataLoss);
    }
}

TEST(AnyCalibTest, WeightFileOverloadAndMultiStreamForward) {
    if (!has_cuda())
        GTEST_SKIP() << "CUDA device unavailable";
    const auto weights = lfs::core::nn::models::defaultAnyCalibWeightsPath();
    if (weights.empty() || !std::filesystem::is_regular_file(weights))
        GTEST_SKIP() << "AnyCalib weights not cached locally";

    auto wf = lfs::core::nn::WeightFile::open(weights);
    ASSERT_TRUE(wf.has_value()) << std::string(wf.error().detail());
    auto loaded = AnyCalib::load(*wf, Device::CUDA);
    ASSERT_TRUE(loaded.has_value()) << std::string(loaded.error().detail());

    constexpr int H = 240, W = 320;
    std::vector<float> img_data(size_t(3) * H * W);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t p = size_t(y) * W + x;
            img_data[0 * H * W + p] = float((x + y) % 256) / 255.0f;
            img_data[1 * H * W + p] = float(x) / float(W);
            img_data[2 * H * W + p] = float(y) / float(H);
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

    double f1 = 0.0, f2 = 0.0;
    {
        lfs::core::CUDAStreamGuard g(s1);
        auto rgb = Tensor::from_vector(img_data, TensorShape({1, 3, H, W}), Device::CUDA);
        auto out = loaded->forward(rgb, {.model = AnyCalibCameraModel::SimplePinhole});
        ASSERT_TRUE(out.has_value()) << std::string(out.error().detail());
        ASSERT_TRUE(out->intrinsics.valid);
        f1 = out->intrinsics.fx;
        ASSERT_EQ(cudaStreamSynchronize(s1), cudaSuccess);
    }
    {
        lfs::core::CUDAStreamGuard g(s2);
        auto rgb = Tensor::from_vector(img_data, TensorShape({1, 3, H, W}), Device::CUDA);
        auto out = loaded->forward(rgb, {.model = AnyCalibCameraModel::SimplePinhole});
        ASSERT_TRUE(out.has_value()) << std::string(out.error().detail());
        ASSERT_TRUE(out->intrinsics.valid);
        f2 = out->intrinsics.fx;
        ASSERT_EQ(cudaStreamSynchronize(s2), cudaSuccess);
    }
    EXPECT_NEAR(f1, f2, 1e-2);
}
