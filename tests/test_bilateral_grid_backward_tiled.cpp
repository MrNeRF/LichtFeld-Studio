/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "components/bilateral_grid.hpp"
#include "core/image_io.hpp"
#include "core/tensor.hpp"
#include "lfs/kernels/bilateral_grid.cuh"
#include "tensor_hardening_test_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <filesystem>
#include <gtest/gtest.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::Tensor;
    using lfs::training::bilateral_grid_parameterization_name;
    using lfs::training::BilateralGrid;
    using lfs::training::BilateralGridParameterization;
    using lfs::training::kernels::AppearanceGradientGate;
    using lfs::training::kernels::GridCoordinates;
    using lfs::training::kernels::kSealSolidAlpha;
    using lfs::training::kernels::launch_bilateral_grid_slice_backward;
    using lfs::training::kernels::launch_bilateral_grid_slice_backward_chw;
    using lfs::training::kernels::launch_bilateral_grid_slice_backward_chw_reference;
    using lfs::training::kernels::launch_bilateral_grid_slice_backward_exposure_chroma;
    using lfs::training::kernels::launch_bilateral_grid_slice_backward_exposure_chroma_chw;
    using lfs::training::kernels::launch_bilateral_grid_slice_backward_exposure_chroma_chw_reference;
    using lfs::training::kernels::launch_bilateral_grid_slice_backward_exposure_chroma_reference;
    using lfs::training::kernels::launch_bilateral_grid_slice_backward_reference;

    class BilateralGridBackwardTiledTest : public tensor_hardening::CudaTest {};

    std::vector<float> cpu_copy(const Tensor& tensor) {
        return tensor.cpu().contiguous().to_vector();
    }

    void fill_grid(BilateralGrid& grid, const float seed) {
        auto host = cpu_copy(grid.grids());
        for (size_t i = 0; i < host.size(); ++i) {
            host[i] += 0.08f * std::sin(seed * 0.17f * static_cast<float>(i + 1));
        }
        grid.grids().copy_from(Tensor::from_vector(host, grid.grids().shape(), Device::CUDA));
        grid.project_mean(grid.parameterization() == BilateralGridParameterization::ExposureChroma);
    }

    Tensor random_image(const lfs::core::TensorShape& shape, const float seed) {
        std::vector<float> values(shape.elements());
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = 0.12f + 0.76f * std::fmod(seed * 0.173f * static_cast<float>(i + 1), 1.0f);
        }
        return Tensor::from_vector(values, shape, Device::CUDA);
    }

    Tensor random_grad(const lfs::core::TensorShape& shape, const float seed) {
        std::vector<float> values(shape.elements());
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = 0.2f * std::sin(seed * 0.31f * static_cast<float>(i + 3));
        }
        return Tensor::from_vector(values, shape, Device::CUDA);
    }

    void expect_rel_near(const std::vector<float>& got,
                         const std::vector<float>& ref,
                         const float rel,
                         const std::string& ctx,
                         const float abs_floor = 1e-5f) {
        ASSERT_EQ(got.size(), ref.size()) << ctx;
        for (size_t i = 0; i < ref.size(); ++i) {
            const float abs_diff = std::abs(got[i] - ref[i]);
            const float scale = std::max({std::abs(ref[i]), std::abs(got[i]), 1.0e-6f});
            EXPECT_TRUE(abs_diff / scale <= rel || abs_diff <= abs_floor)
                << ctx << " index " << i << " got=" << got[i] << " ref=" << ref[i]
                << " abs=" << abs_diff << " rel=" << (abs_diff / scale);
        }
    }

    using ReferenceLauncher = decltype(&launch_bilateral_grid_slice_backward_reference);

    void compare_new_vs_reference(BilateralGrid& grid,
                                  const Tensor& image,
                                  const Tensor& grad_output,
                                  const bool chw,
                                  ReferenceLauncher reference,
                                  const std::string& ctx,
                                  const float grid_abs_floor = 1e-5f) {
        grid.zero_grad();
        const auto grad_rgb_new = grid.backward(image, grad_output, 0);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const std::vector<float> new_grid = cpu_copy(grid.grad_slice());
        const std::vector<float> new_rgb = cpu_copy(grad_rgb_new);

        auto grad_grid_ref = Tensor::zeros(grid.grad_slice().shape(), Device::CUDA);
        auto grad_rgb_ref = Tensor::empty(image.shape(), Device::CUDA);
        const auto rgb_cont = image.contiguous();
        const auto gout_cont = grad_output.contiguous();
        const int h = chw ? static_cast<int>(image.shape()[1]) : static_cast<int>(image.shape()[0]);
        const int w = chw ? static_cast<int>(image.shape()[2]) : static_cast<int>(image.shape()[1]);
        const auto grid_cuda = grid.grids().cuda().contiguous();
        reference(grid_cuda.ptr<float>(),
                  rgb_cont.ptr<float>(),
                  gout_cont.ptr<float>(),
                  grad_grid_ref.ptr<float>(),
                  grad_rgb_ref.ptr<float>(),
                  grid.grid_guidance(), grid.grid_height(), grid.grid_width(),
                  h, w, grid.shared_offset().ptr<float>(), nullptr, {});
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        expect_rel_near(new_grid, cpu_copy(grad_grid_ref), 1e-4f, ctx + " grad_grid", grid_abs_floor);
        expect_rel_near(new_rgb, cpu_copy(grad_rgb_ref), 1e-4f, ctx + " grad_rgb");
    }

    Tensor load_bicycle_hwc() {
        const std::filesystem::path path =
            std::filesystem::path(TEST_DATA_DIR) / "bicycle/images_4/_DSC8679.JPG";
        auto [pixels, width, height, channels] = lfs::core::load_image(path);
        if (pixels == nullptr || width <= 0 || height <= 0 || channels < 3) {
            if (pixels)
                lfs::core::free_image(pixels);
            return {};
        }
        std::vector<float> hwc(static_cast<size_t>(width) * static_cast<size_t>(height) * 3u);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const int src = (y * width + x) * channels;
                const int dst = (y * width + x) * 3;
                hwc[static_cast<size_t>(dst + 0)] = static_cast<float>(pixels[src + 0]) / 255.0f;
                hwc[static_cast<size_t>(dst + 1)] = static_cast<float>(pixels[src + 1]) / 255.0f;
                hwc[static_cast<size_t>(dst + 2)] = static_cast<float>(pixels[src + 2]) / 255.0f;
            }
        }
        lfs::core::free_image(pixels);
        return Tensor::from_vector(
            hwc,
            {static_cast<size_t>(height), static_cast<size_t>(width), size_t{3}},
            Device::CUDA);
    }

    Tensor hwc_to_chw(const Tensor& hwc) {
        const int h = static_cast<int>(hwc.shape()[0]);
        const int w = static_cast<int>(hwc.shape()[1]);
        const auto host = cpu_copy(hwc);
        std::vector<float> chw(static_cast<size_t>(3 * h * w));
        const int hw = h * w;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const int pix = y * w + x;
                chw[static_cast<size_t>(0 * hw + pix)] = host[static_cast<size_t>(pix * 3 + 0)];
                chw[static_cast<size_t>(1 * hw + pix)] = host[static_cast<size_t>(pix * 3 + 1)];
                chw[static_cast<size_t>(2 * hw + pix)] = host[static_cast<size_t>(pix * 3 + 2)];
            }
        }
        return Tensor::from_vector(
            chw, {size_t{3}, static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA);
    }

    TEST_F(BilateralGridBackwardTiledTest, RandomImageMatchesReferenceBothLayouts) {
        {
            BilateralGrid grid(1, 16, 16, 8, 20);
            fill_grid(grid, 1.3f);
            const auto image = random_image({256, 192, 3}, 2.0f);
            const auto gout = random_grad(image.shape(), 3.0f);
            compare_new_vs_reference(grid, image, gout, false,
                                     launch_bilateral_grid_slice_backward_reference,
                                     "affine HWC random");
        }
        {
            BilateralGrid grid(1, 16, 16, 8, 20);
            fill_grid(grid, 1.7f);
            const auto image = random_image({3, 256, 192}, 4.0f);
            const auto gout = random_grad(image.shape(), 5.0f);
            compare_new_vs_reference(grid, image, gout, true,
                                     launch_bilateral_grid_slice_backward_chw_reference,
                                     "affine CHW random");
        }
        {
            BilateralGrid grid(1, 16, 16, 8, 20, {}, BilateralGridParameterization::ExposureChroma);
            fill_grid(grid, 2.1f);
            const auto image = random_image({256, 192, 3}, 6.0f);
            const auto gout = random_grad(image.shape(), 7.0f);
            compare_new_vs_reference(grid, image, gout, false,
                                     launch_bilateral_grid_slice_backward_exposure_chroma_reference,
                                     "chroma HWC random");
        }
        {
            BilateralGrid grid(1, 16, 16, 8, 20, {}, BilateralGridParameterization::ExposureChroma);
            fill_grid(grid, 2.5f);
            const auto image = random_image({3, 256, 192}, 8.0f);
            const auto gout = random_grad(image.shape(), 9.0f);
            compare_new_vs_reference(grid, image, gout, true,
                                     launch_bilateral_grid_slice_backward_exposure_chroma_chw_reference,
                                     "chroma CHW random");
        }
    }

    TEST_F(BilateralGridBackwardTiledTest, BicycleImageMatchesReferenceBothParameterizations) {
        const auto hwc = load_bicycle_hwc();
        if (!hwc.is_valid() || hwc.numel() == 0) {
            GTEST_SKIP() << "missing data/bicycle/images_4/_DSC8679.JPG";
        }
        const auto chw = hwc_to_chw(hwc);
        const auto gout_hwc = random_grad(hwc.shape(), 11.0f);
        const auto gout_chw = hwc_to_chw(gout_hwc);

        // Large-image grid gradients sum thousands of signed float32 terms per
        // cell. Even repeated scatter-reference runs differ by up to 3e-5 due
        // to atomicAdd ordering. Allow 5e-5 only for these accumulated gradients;
        // keep the relative, per-pixel, and small-image bounds unchanged.
        constexpr float kGridAbsFloor = 5e-5f;

        {
            BilateralGrid grid(1, 16, 16, 8, 20);
            fill_grid(grid, 3.1f);
            compare_new_vs_reference(grid, hwc, gout_hwc, false,
                                     launch_bilateral_grid_slice_backward_reference,
                                     "affine HWC bicycle", kGridAbsFloor);
            compare_new_vs_reference(grid, chw, gout_chw, true,
                                     launch_bilateral_grid_slice_backward_chw_reference,
                                     "affine CHW bicycle", kGridAbsFloor);
        }
        {
            BilateralGrid grid(1, 16, 16, 8, 20, {}, BilateralGridParameterization::ExposureChroma);
            fill_grid(grid, 3.7f);
            compare_new_vs_reference(grid, hwc, gout_hwc, false,
                                     launch_bilateral_grid_slice_backward_exposure_chroma_reference,
                                     "chroma HWC bicycle", kGridAbsFloor);
            compare_new_vs_reference(grid, chw, gout_chw, true,
                                     launch_bilateral_grid_slice_backward_exposure_chroma_chw_reference,
                                     "chroma CHW bicycle", kGridAbsFloor);
        }
    }

    float hash_uniform(const uint32_t i, const uint32_t seed) {
        uint32_t x = i * 0x9E3779B1u ^ (seed * 0x85EBCA77u + 0x165667B1u);
        x ^= x >> 16;
        x *= 0x7FEB352Du;
        x ^= x >> 15;
        x *= 0x846CA68Bu;
        x ^= x >> 16;
        return static_cast<float>(x >> 8) * (1.0f / 16777216.0f);
    }

    // Noise puts every pixel into an unrelated luminance cell; Smooth is a photo-like pattern with fine texture,
    // so neighbouring pixels mostly share a grid cell.
    enum class Content { Noise,
                         Smooth };

    Tensor make_image(const int h, const int w, const bool chw, const Content content, const uint32_t seed) {
        const size_t hw = static_cast<size_t>(h) * static_cast<size_t>(w);
        std::vector<float> values(3 * hw);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t pix = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                const float u = static_cast<float>(x) / static_cast<float>(w);
                const float v = static_cast<float>(y) / static_cast<float>(h);
                const float base = 0.5f + 0.28f * std::sin(6.1f * u + 1.3f) * std::cos(4.7f * v) +
                                   0.1f * std::sin(0.11f * static_cast<float>(x) + 0.07f * static_cast<float>(y)) +
                                   0.04f * std::sin(0.7f * static_cast<float>(x)) * std::sin(0.9f * static_cast<float>(y));
                for (int c = 0; c < 3; ++c) {
                    const uint32_t index = static_cast<uint32_t>(pix * 3 + static_cast<size_t>(c));
                    const float value =
                        content == Content::Noise
                            ? 0.02f + 0.96f * hash_uniform(index, seed)
                            : base + 0.06f * static_cast<float>(c - 1) * std::sin(3.0f * u + 2.0f * v + static_cast<float>(c)) +
                                  0.03f * (hash_uniform(index, seed) - 0.5f);
                    values[chw ? static_cast<size_t>(c) * hw + pix : pix * 3 + static_cast<size_t>(c)] = value;
                }
            }
        }
        return Tensor::from_vector(values,
                                   chw ? lfs::core::TensorShape{size_t{3}, static_cast<size_t>(h), static_cast<size_t>(w)}
                                       : lfs::core::TensorShape{static_cast<size_t>(h), static_cast<size_t>(w), size_t{3}},
                                   Device::CUDA);
    }

    Tensor make_grad(const lfs::core::TensorShape& shape, const uint32_t seed) {
        std::vector<float> values(shape.elements());
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = 0.2f * (2.0f * hash_uniform(static_cast<uint32_t>(i), seed) - 1.0f);
        return Tensor::from_vector(values, shape, Device::CUDA);
    }

    using Launcher = void (*)(const float*, const float*, const float*, float*, float*,
                              int, int, int, int, int, const float*, cudaStream_t);

    void launch_affine_hwc(const float* g, const float* rgb, const float* gout, float* gg, float* gr,
                           int L, int H, int W, int h, int w, const float* off, cudaStream_t s) {
        launch_bilateral_grid_slice_backward(g, rgb, gout, gg, gr, L, H, W, h, w, off, s);
    }
    void launch_affine_chw(const float* g, const float* rgb, const float* gout, float* gg, float* gr,
                           int L, int H, int W, int h, int w, const float* off, cudaStream_t s) {
        launch_bilateral_grid_slice_backward_chw(g, rgb, gout, gg, gr, L, H, W, h, w, off, s);
    }
    void launch_chroma_hwc(const float* g, const float* rgb, const float* gout, float* gg, float* gr,
                           int L, int H, int W, int h, int w, const float* off, cudaStream_t s) {
        launch_bilateral_grid_slice_backward_exposure_chroma(g, rgb, gout, gg, gr, L, H, W, h, w, off, s);
    }
    void launch_chroma_chw(const float* g, const float* rgb, const float* gout, float* gg, float* gr,
                           int L, int H, int W, int h, int w, const float* off, cudaStream_t s) {
        launch_bilateral_grid_slice_backward_exposure_chroma_chw(g, rgb, gout, gg, gr, L, H, W, h, w, off, s);
    }

    struct BackwardVariant {
        const char* name;
        BilateralGridParameterization param;
        bool chw;
        Launcher launch;
        ReferenceLauncher reference;
    };

    const BackwardVariant kVariants[] = {
        {"affine HWC", BilateralGridParameterization::Affine, false, launch_affine_hwc,
         launch_bilateral_grid_slice_backward_reference},
        {"affine CHW", BilateralGridParameterization::Affine, true, launch_affine_chw,
         launch_bilateral_grid_slice_backward_chw_reference},
        {"chroma HWC", BilateralGridParameterization::ExposureChroma, false, launch_chroma_hwc,
         launch_bilateral_grid_slice_backward_exposure_chroma_reference},
        {"chroma CHW", BilateralGridParameterization::ExposureChroma, true, launch_chroma_chw,
         launch_bilateral_grid_slice_backward_exposure_chroma_chw_reference},
    };

    // Normwise: max |got - ref| over max |ref|. Elementwise: |got - ref| over |ref|, with |ref| floored at 1 % of
    // max |ref| so cells whose terms cancel to almost nothing do not divide by zero.
    struct RelError {
        double normwise = 0.0;
        double elementwise = 0.0;
    };

    RelError relative_error(const std::vector<float>& got, const std::vector<float>& ref) {
        double max_ref = 0.0;
        for (const float r : ref)
            max_ref = std::max(max_ref, static_cast<double>(std::abs(r)));
        RelError err;
        if (max_ref == 0.0)
            return err;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double diff = std::abs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
            err.normwise = std::max(err.normwise, diff / max_ref);
            err.elementwise =
                std::max(err.elementwise, diff / std::max(static_cast<double>(std::abs(ref[i])), 0.01 * max_ref));
        }
        return err;
    }

    TEST_F(BilateralGridBackwardTiledTest, GridGradientMatchesReferenceAcrossSizes) {
        struct Size {
            int w;
            int h;
        };
        // 640x480 and 4000x3000 as the small and the large per-cell footprint; the odd and tiny sizes cover
        // partial tiles and tiles wider than the grid.
        const Size sizes[] = {{640, 480}, {4000, 3000}, {333, 97}, {37, 23}};
        uint32_t seed = 101;
        for (const Size size : sizes) {
            for (const Content content : {Content::Noise, Content::Smooth}) {
                for (const BackwardVariant& variant : kVariants) {
                    ++seed;
                    const std::string ctx = std::string(variant.name) + " " + std::to_string(size.w) + "x" +
                                            std::to_string(size.h) +
                                            (content == Content::Noise ? " noise" : " smooth");
                    BilateralGrid grid(1, 16, 16, 8, 20, {}, variant.param);
                    fill_grid(grid, 0.37f * static_cast<float>(seed));
                    const auto image = make_image(size.h, size.w, variant.chw, content, seed);
                    const auto gout = make_grad(image.shape(), seed + 7);

                    grid.zero_grad();
                    const auto grad_rgb = grid.backward(image, gout, 0);
                    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << ctx;
                    const auto got_grid = cpu_copy(grid.grad_slice());
                    const auto got_rgb = cpu_copy(grad_rgb);

                    auto ref_grid = Tensor::zeros(grid.grad_slice().shape(), Device::CUDA);
                    auto ref_rgb = Tensor::empty(image.shape(), Device::CUDA);
                    const auto grid_cuda = grid.grids().cuda().contiguous();
                    variant.reference(grid_cuda.ptr<float>(), image.ptr<float>(), gout.ptr<float>(),
                                      ref_grid.ptr<float>(), ref_rgb.ptr<float>(),
                                      grid.grid_guidance(), grid.grid_height(), grid.grid_width(),
                                      size.h, size.w, grid.shared_offset().ptr<float>(), nullptr, {});
                    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << ctx;

                    const RelError grid_err = relative_error(got_grid, cpu_copy(ref_grid));
                    const RelError rgb_err = relative_error(got_rgb, cpu_copy(ref_rgb));
                    std::cout << "[GridGrad] " << ctx << " grad_grid rel normwise=" << grid_err.normwise
                              << " elementwise=" << grid_err.elementwise
                              << "  grad_rgb rel normwise=" << rgb_err.normwise << "\n";
                    // The reference adds each pixel to global memory with its own float atomic, so its rounding
                    // error grows with the pixels per cell: 1.3e-5 / 2.6e-4 at 640x480, 1.3e-4 / 2.6e-3 at
                    // 4000x3000, several times what two runs of the reference differ by.
                    const double pixels = static_cast<double>(size.w) * static_cast<double>(size.h);
                    EXPECT_LT(grid_err.normwise, 1e-5 + 1e-11 * pixels) << ctx;
                    EXPECT_LT(grid_err.elementwise, 2e-4 + 2e-10 * pixels) << ctx;
                    EXPECT_LT(rgb_err.normwise, 1e-5) << ctx;

                    // grad_rgb may overwrite grad_output: the grid gradient must read it first.
                    auto in_place = gout.clone();
                    grid.backward_in_place(image, in_place, 0);
                    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << ctx;
                    EXPECT_EQ(cpu_copy(in_place), got_rgb) << ctx;
                    EXPECT_LT(relative_error(cpu_copy(grid.grad_slice()), got_grid).normwise, 1e-5) << ctx;
                }
            }
        }
    }

    uint64_t fnv1a(const std::vector<float>& values) {
        uint64_t hash = 1469598103934665603ull;
        for (const float value : values) {
            uint32_t bits = 0;
            std::memcpy(&bits, &value, sizeof(bits));
            for (int b = 0; b < 4; ++b) {
                hash ^= (bits >> (8 * b)) & 0xFFu;
                hash *= 1099511628211ull;
            }
        }
        return hash;
    }

    // Median of 50 timed backward launches (grid gradient + grad_rgb) per variant, at 20 MP and 1 MP with a 16x16x8
    // grid. Prints a hash of grad_rgb so runs of two builds can be checked bit for bit. Run with
    // --gtest_also_run_disabled_tests.
    TEST_F(BilateralGridBackwardTiledTest, DISABLED_MicroBenchBackward) {
        struct Size {
            int w;
            int h;
        };
        const Size sizes[] = {{5262, 3927}, {1297, 840}};
        for (const Size size : sizes) {
            for (const Content content : {Content::Smooth, Content::Noise}) {
                for (const BackwardVariant& variant : kVariants) {
                    BilateralGrid grid(1, 16, 16, 8, 20, {}, variant.param);
                    fill_grid(grid, 4.1f);
                    const auto image = make_image(size.h, size.w, variant.chw, content, 21);
                    const auto gout = make_grad(image.shape(), 23);
                    auto grad_grid = Tensor::zeros(grid.grad_slice().shape(), Device::CUDA);
                    auto grad_rgb = Tensor::empty(image.shape(), Device::CUDA);
                    const auto grid_cuda = grid.grids().cuda().contiguous();
                    const auto launch = [&]() {
                        variant.launch(grid_cuda.ptr<float>(), image.ptr<float>(), gout.ptr<float>(),
                                       grad_grid.ptr<float>(), grad_rgb.ptr<float>(),
                                       grid.grid_guidance(), grid.grid_height(), grid.grid_width(),
                                       size.h, size.w, grid.shared_offset().ptr<float>(), nullptr);
                    };
                    for (int i = 0; i < 5; ++i)
                        launch();
                    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                    cudaEvent_t start = nullptr;
                    cudaEvent_t stop = nullptr;
                    ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
                    ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
                    std::vector<float> times;
                    for (int i = 0; i < 50; ++i) {
                        cudaEventRecord(start);
                        launch();
                        cudaEventRecord(stop);
                        ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, start, stop);
                        times.push_back(ms);
                    }
                    cudaEventDestroy(start);
                    cudaEventDestroy(stop);
                    std::sort(times.begin(), times.end());
                    const float median = 0.5f * (times[24] + times[25]);
                    std::cout << "[BwdMicroBench] " << variant.name << " " << size.w << "x" << size.h
                              << (content == Content::Noise ? " noise " : " smooth ") << "median_ms=" << median
                              << " grad_rgb_fnv=" << std::hex << fnv1a(cpu_copy(grad_rgb)) << std::dec << "\n";
                }
            }
        }
    }

    Tensor make_mapped_uv(const int h, const int w, const bool periodic) {
        std::vector<float> uv(static_cast<size_t>(h) * static_cast<size_t>(w) * 2u);
        for (int y = 0; y < h; ++y) {
            const float fy = static_cast<float>(y) / static_cast<float>(std::max(1, h - 1));
            for (int x = 0; x < w; ++x) {
                const float fx = static_cast<float>(x) / static_cast<float>(std::max(1, w - 1));
                float u = 0.0f;
                float v = 0.0f;
                if (periodic) {
                    // Crosses the 1.0 -> 0.0 panorama seam horizontally while curving vertically.
                    u = std::fmod(0.82f + 0.36f * fx + 0.04f * std::sin(3.14159f * fy), 1.0f);
                    if (u < 0.0f)
                        u += 1.0f;
                    v = std::clamp(0.15f + 0.70f * fy + 0.05f * std::cos(6.28318f * fx), 0.0f, 1.0f);
                } else {
                    // Fisheye-like curved sub-region spanning multiple parent grid cells.
                    const float dx = fx - 0.5f;
                    const float dy = fy - 0.5f;
                    const float r2 = dx * dx + dy * dy;
                    u = std::clamp(0.5f + 0.78f * dx * (1.0f - 0.25f * r2), 0.0f, 1.0f);
                    v = std::clamp(0.5f + 0.78f * dy * (1.0f - 0.25f * r2), 0.0f, 1.0f);
                }
                const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 2u;
                uv[idx + 0] = u;
                uv[idx + 1] = v;
            }
        }
        return Tensor::from_vector(uv, {static_cast<size_t>(h), static_cast<size_t>(w), size_t{2}}, Device::CUDA);
    }

    Tensor make_alternating_image(const int h, const int w, const bool chw) {
        const size_t hw = static_cast<size_t>(h) * static_cast<size_t>(w);
        std::vector<float> values(3 * hw);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t pix = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                const float lum = ((x + y) & 1) ? 0.92f : 0.08f;
                for (int c = 0; c < 3; ++c) {
                    const float v = std::clamp(lum + 0.03f * static_cast<float>(c - 1), 0.0f, 1.0f);
                    values[chw ? static_cast<size_t>(c) * hw + pix : pix * 3 + static_cast<size_t>(c)] = v;
                }
            }
        }
        return Tensor::from_vector(values,
                                   chw ? lfs::core::TensorShape{size_t{3}, static_cast<size_t>(h), static_cast<size_t>(w)}
                                       : lfs::core::TensorShape{static_cast<size_t>(h), static_cast<size_t>(w), size_t{3}},
                                   Device::CUDA);
    }

    TEST_F(BilateralGridBackwardTiledTest, MappedCoordinatesMatchReferenceAcrossLayoutsAndSeam) {
        struct Size {
            int w;
            int h;
        };
        const Size sizes[] = {{333, 97}, {256, 192}};
        uint32_t seed = 401;
        for (const Size size : sizes) {
            for (const bool periodic : {false, true}) {
                const auto uv = make_mapped_uv(size.h, size.w, periodic);
                const GridCoordinates coords{reinterpret_cast<const float2*>(uv.ptr<float>()), periodic};
                for (const int pattern : {0, 1, 2}) {
                    for (const BackwardVariant& variant : kVariants) {
                        ++seed;
                        const std::string ctx = std::string(variant.name) + " " + std::to_string(size.w) + "x" +
                                                std::to_string(size.h) + (periodic ? " periodic" : " clamped") +
                                                (pattern == 0 ? " smooth" : pattern == 1 ? " noise"
                                                                                         : " alternating");
                        BilateralGrid grid(1, 16, 16, 8, 20, {}, variant.param);
                        fill_grid(grid, 0.43f * static_cast<float>(seed));
                        const auto image = pattern == 2
                                               ? make_alternating_image(size.h, size.w, variant.chw)
                                               : make_image(size.h, size.w, variant.chw,
                                                            pattern == 0 ? Content::Smooth : Content::Noise, seed);
                        const auto gout = make_grad(image.shape(), seed + 13);

                        grid.zero_grad();
                        const auto grad_rgb = grid.backward(image, gout, 0, coords);
                        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << ctx;
                        const auto got_grid = cpu_copy(grid.grad_slice());
                        const auto got_rgb = cpu_copy(grad_rgb);

                        auto ref_grid = Tensor::zeros(grid.grad_slice().shape(), Device::CUDA);
                        auto ref_rgb = Tensor::empty(image.shape(), Device::CUDA);
                        const auto grid_cuda = grid.grids().cuda().contiguous();
                        variant.reference(grid_cuda.ptr<float>(), image.ptr<float>(), gout.ptr<float>(),
                                          ref_grid.ptr<float>(), ref_rgb.ptr<float>(),
                                          grid.grid_guidance(), grid.grid_height(), grid.grid_width(),
                                          size.h, size.w, grid.shared_offset().ptr<float>(), nullptr, coords);
                        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << ctx;

                        const RelError grid_err = relative_error(got_grid, cpu_copy(ref_grid));
                        const RelError rgb_err = relative_error(got_rgb, cpu_copy(ref_rgb));
                        EXPECT_LT(grid_err.normwise, 2e-5) << ctx;
                        EXPECT_LT(grid_err.elementwise, 5e-4) << ctx;
                        EXPECT_LT(rgb_err.normwise, 1e-5) << ctx;

                        auto in_place = gout.clone();
                        grid.backward_in_place(image, in_place, 0, coords);
                        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << ctx;
                        EXPECT_EQ(cpu_copy(in_place), got_rgb) << ctx;
                        EXPECT_LT(relative_error(cpu_copy(grid.grad_slice()), got_grid).normwise, 1e-5) << ctx;
                    }
                }
            }
        }
    }

    // Fails if the parameter gate reaches the independent RGB-gradient kernel, ignores full-image tile offsets, treats
    // mapped grid coordinates as seal coordinates, or indexes the tile alpha by the HWC channel-interleaved offset.
    TEST_F(BilateralGridBackwardTiledTest, SealGateMatchesZeroedUpstreamAcrossLayoutsParameterizationsAndCoordinates) {
        const auto hwc = load_bicycle_hwc();
        if (!hwc.is_valid() || hwc.numel() == 0)
            GTEST_SKIP() << "missing data/bicycle/images_4/_DSC8679.JPG";

        constexpr int tile_height = 5;
        constexpr int tile_width = 7;
        constexpr int full_height = 10;
        constexpr int full_width = 12;
        constexpr int tile_x_offset = 4;
        constexpr int tile_y_offset = 3;
        const auto hwc_tile = hwc.slice(0, 0, tile_height).slice(1, 0, tile_width).contiguous();

        std::vector<float> seal_values(static_cast<size_t>(full_height * full_width), 0.0f);
        const auto seal_pixel = [&](const int x, const int y) {
            seal_values[static_cast<size_t>((y + tile_y_offset) * full_width + x + tile_x_offset)] = 1.0f;
        };
        seal_pixel(0, 0);
        seal_pixel(6, 1);
        seal_pixel(2, 3);
        seal_pixel(5, 4);
        const auto seal = Tensor::from_vector(
                              seal_values, {size_t{full_height}, size_t{full_width}}, Device::CUDA)
                              .to(DataType::UInt8);

        std::vector<float> alpha_values(static_cast<size_t>(tile_height * tile_width), 0.1f);
        alpha_values[0] = 0.5f;
        alpha_values[static_cast<size_t>(tile_width + 6)] = kSealSolidAlpha - 0.001f;
        alpha_values[static_cast<size_t>(3 * tile_width + 2)] = 0.0f;
        alpha_values[static_cast<size_t>(4 * tile_width + 5)] = kSealSolidAlpha;
        const auto alpha = Tensor::from_vector(
            alpha_values, {size_t{tile_height}, size_t{tile_width}}, Device::CUDA);
        const AppearanceGradientGate gate{
            .seal = seal.ptr<uint8_t>(),
            .alpha = alpha.ptr<float>(),
            .full_width = full_width,
            .full_height = full_height,
            .tile_x_offset = tile_x_offset,
            .tile_y_offset = tile_y_offset};

        constexpr int excluded[] = {0, tile_width + 6, 3 * tile_width + 2};
        for (const bool chw : {true, false}) {
            const auto image = chw ? hwc_to_chw(hwc_tile) : hwc_tile;
            const auto grad_output = random_grad(image.shape(), 47.0f);
            auto expected_values = cpu_copy(grad_output);
            for (const int pixel : excluded) {
                for (int channel = 0; channel < 3; ++channel) {
                    const int index = chw ? channel * tile_height * tile_width + pixel : 3 * pixel + channel;
                    expected_values[static_cast<size_t>(index)] = 0.0f;
                }
            }
            const auto expected_upstream = Tensor::from_vector(expected_values, image.shape(), Device::CUDA);

            for (const auto parameterization :
                 {BilateralGridParameterization::Affine, BilateralGridParameterization::ExposureChroma}) {
                for (const bool mapped : {false, true}) {
                    const auto uv = mapped ? make_mapped_uv(tile_height, tile_width, true) : Tensor{};
                    const GridCoordinates coords = mapped
                                                       ? GridCoordinates{
                                                             reinterpret_cast<const float2*>(uv.ptr<float>()), true}
                                                       : GridCoordinates{};
                    const std::string context =
                        std::string(chw ? "CHW " : "HWC ") +
                        std::string(bilateral_grid_parameterization_name(parameterization)) +
                        (mapped ? " mapped periodic" : " identity");
                    BilateralGrid grid(1, 8, 8, 4, 20, {}, parameterization);
                    fill_grid(grid, mapped ? 5.3f : 4.7f);

                    auto rgb_grad_ungated = grad_output.clone();
                    grid.backward_in_place(image, rgb_grad_ungated, 0, coords);
                    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << context;
                    const auto grid_grad_ungated = cpu_copy(grid.grad_slice());

                    auto rgb_grad_gated = grad_output.clone();
                    grid.backward_in_place(image, rgb_grad_gated, 0, coords, gate);
                    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << context;
                    const auto grid_grad_gated = cpu_copy(grid.grad_slice());
                    EXPECT_EQ(cpu_copy(rgb_grad_gated), cpu_copy(rgb_grad_ungated)) << context;

                    auto expected_rgb = expected_upstream.clone();
                    grid.backward_in_place(image, expected_rgb, 0, coords);
                    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << context;
                    const auto expected_grid_grad = cpu_copy(grid.grad_slice());
                    expect_rel_near(grid_grad_gated, expected_grid_grad, 2e-5f, context, 2e-6f);

                    bool excluded_contribution_was_nonzero = false;
                    for (size_t i = 0; i < grid_grad_gated.size(); ++i) {
                        excluded_contribution_was_nonzero |=
                            std::abs(grid_grad_gated[i] - grid_grad_ungated[i]) > 1e-6f;
                    }
                    EXPECT_TRUE(excluded_contribution_was_nonzero) << context;
                }
            }
        }
    }

    // Fails if a raw launcher trusts a seal without alpha or a tile that overruns the seal row: release builds would
    // then read the missing alpha or the next seal row on the device.
    TEST_F(BilateralGridBackwardTiledTest, RawLaunchersRejectIncompleteSealGate) {
        const auto hwc = load_bicycle_hwc();
        if (!hwc.is_valid() || hwc.numel() == 0)
            GTEST_SKIP() << "missing data/bicycle/images_4/_DSC8679.JPG";

        constexpr int h = 4;
        constexpr int w = 6;
        const auto hwc_tile = hwc.slice(0, 0, h).slice(1, 0, w).contiguous();
        const auto chw_tile = hwc_to_chw(hwc_tile);
        const auto seal = Tensor::zeros({size_t{h + 1}, size_t{w}}, Device::CUDA, DataType::UInt8);
        const auto alpha = Tensor::ones({size_t{h}, size_t{w}}, Device::CUDA);
        const AppearanceGradientGate missing_alpha{
            .seal = seal.ptr<uint8_t>(),
            .full_width = w,
            .full_height = h + 1};
        const AppearanceGradientGate overrunning_cols{
            .seal = seal.ptr<uint8_t>(),
            .alpha = alpha.ptr<float>(),
            .full_width = w,
            .full_height = h + 1,
            .tile_x_offset = 1};
        const AppearanceGradientGate overrunning_rows{
            .seal = seal.ptr<uint8_t>(),
            .alpha = alpha.ptr<float>(),
            .full_width = w,
            .full_height = h + 1,
            .tile_y_offset = 2};

        using Launcher = decltype(&launch_bilateral_grid_slice_backward);
        const std::pair<Launcher, bool> launchers[] = {
            {launch_bilateral_grid_slice_backward, false},
            {launch_bilateral_grid_slice_backward_chw, true},
            {launch_bilateral_grid_slice_backward_exposure_chroma, false},
            {launch_bilateral_grid_slice_backward_exposure_chroma_chw, true}};
        BilateralGrid grid(1, 8, 8, 4, 20);
        const auto grid_cuda = grid.grids().cuda().contiguous();
        auto grad_grid = Tensor::zeros(grid.grad_slice().shape(), Device::CUDA);
        for (const auto& [launch, chw] : launchers) {
            const auto& image = chw ? chw_tile : hwc_tile;
            const auto grad_output = random_grad(image.shape(), 11.0f);
            auto grad_rgb = Tensor::empty(image.shape(), Device::CUDA);
            for (const auto& gate : {missing_alpha, overrunning_cols, overrunning_rows}) {
                EXPECT_THROW(launch(grid_cuda.ptr<float>(), image.ptr<float>(), grad_output.ptr<float>(),
                                    grad_grid.ptr<float>(), grad_rgb.ptr<float>(), grid.grid_guidance(),
                                    grid.grid_height(), grid.grid_width(), h, w, grid.shared_offset().ptr<float>(),
                                    nullptr, {}, gate),
                             std::runtime_error);
            }
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }

    TEST_F(BilateralGridBackwardTiledTest, DISABLED_MicroBenchBackwardMapped) {
        constexpr int w = 2000;
        constexpr int h = 2000;
        const auto uv_periodic = make_mapped_uv(h, w, true);
        const auto uv_clamped = make_mapped_uv(h, w, false);
        struct Case {
            const char* label;
            int pattern; // 0=constant, 1=smooth, 2=noise, 3=alternating
            bool periodic;
        };
        const Case cases[] = {
            {"const_clamped", 0, false},
            {"smooth_clamped", 1, false},
            {"noise_clamped", 2, false},
            {"alt_seam", 3, true},
        };
        for (const Case& c : cases) {
            const auto& uv = c.periodic ? uv_periodic : uv_clamped;
            const GridCoordinates coords{reinterpret_cast<const float2*>(uv.ptr<float>()), c.periodic};
            for (const BackwardVariant& variant : {kVariants[1], kVariants[3]}) {
                BilateralGrid grid(1, 16, 16, 8, 20, {}, variant.param);
                fill_grid(grid, 4.1f);
                const auto image = c.pattern == 0
                                       ? Tensor::full({size_t{3}, size_t{h}, size_t{w}}, 0.45f, Device::CUDA)
                                   : c.pattern == 3 ? make_alternating_image(h, w, true)
                                                    : make_image(h, w, true, c.pattern == 1 ? Content::Smooth : Content::Noise, 21);
                const auto gout = make_grad(image.shape(), 23);
                auto grad_grid = Tensor::zeros(grid.grad_slice().shape(), Device::CUDA);
                auto grad_rgb = Tensor::empty(image.shape(), Device::CUDA);
                const auto grid_cuda = grid.grids().cuda().contiguous();
                const auto measure = [&](auto fn) {
                    for (int i = 0; i < 5; ++i)
                        fn();
                    cudaDeviceSynchronize();
                    cudaEvent_t start = nullptr, stop = nullptr;
                    cudaEventCreate(&start);
                    cudaEventCreate(&stop);
                    std::vector<float> times;
                    for (int i = 0; i < 30; ++i) {
                        cudaEventRecord(start);
                        fn();
                        cudaEventRecord(stop);
                        cudaEventSynchronize(stop);
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, start, stop);
                        times.push_back(ms);
                    }
                    cudaEventDestroy(start);
                    cudaEventDestroy(stop);
                    std::sort(times.begin(), times.end());
                    return 0.5f * (times[14] + times[15]);
                };
                const float tiled_ms = measure([&]() {
                    if (variant.param == BilateralGridParameterization::ExposureChroma)
                        launch_bilateral_grid_slice_backward_exposure_chroma_chw(
                            grid_cuda.ptr<float>(), image.ptr<float>(), gout.ptr<float>(),
                            grad_grid.ptr<float>(), grad_rgb.ptr<float>(),
                            grid.grid_guidance(), grid.grid_height(), grid.grid_width(),
                            h, w, grid.shared_offset().ptr<float>(), nullptr, coords);
                    else
                        launch_bilateral_grid_slice_backward_chw(
                            grid_cuda.ptr<float>(), image.ptr<float>(), gout.ptr<float>(),
                            grad_grid.ptr<float>(), grad_rgb.ptr<float>(),
                            grid.grid_guidance(), grid.grid_height(), grid.grid_width(),
                            h, w, grid.shared_offset().ptr<float>(), nullptr, coords);
                });
                const float ref_ms = measure([&]() {
                    variant.reference(grid_cuda.ptr<float>(), image.ptr<float>(), gout.ptr<float>(),
                                      grad_grid.ptr<float>(), grad_rgb.ptr<float>(),
                                      grid.grid_guidance(), grid.grid_height(), grid.grid_width(),
                                      h, w, grid.shared_offset().ptr<float>(), nullptr, coords);
                });
                std::cout << "[MappedBwdMicroBench] " << variant.name << " " << c.label
                          << " tiled_ms=" << tiled_ms << " ref_ms=" << ref_ms
                          << " speedup=" << (ref_ms / std::max(1e-4f, tiled_ms)) << "x\n";
            }
        }
    }

} // namespace
