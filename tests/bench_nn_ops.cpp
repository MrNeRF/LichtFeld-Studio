/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/image_io.hpp"
#include "core/nn.hpp"
#include "core/nn/models/bert_text.hpp"
#include "core/nn/models/llmdet.hpp"
#include "core/nn/models/llmdet_decoder.hpp"
#include "core/nn/models/llmdet_encoder.hpp"
#include "core/nn/models/sam2.hpp"
#include "core/nn/models/semantic_mask.hpp"
#include "core/nn/models/swin_tiny.hpp"
#include "core/nn/nn_nvtx.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

namespace {

    constexpr double kPeakFp16 = 82.6;
    constexpr double kPeakFp32 = 48.0;

    bool benches_enabled() {
        if (std::getenv("LFS_NN_BENCH") != nullptr) {
            return true;
        }
        return false;
    }

    float elapsed_ms(cudaEvent_t start, cudaEvent_t stop) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        return ms;
    }

    struct BenchResult {
        const char* name;
        const char* dtype;
        float ms = 0.0f;
        double tflops = 0.0;
        double frac = 0.0;
    };

    void print_row(const BenchResult& r) {
        std::printf("%-32s %-6s %10.3f %10.3f %8.2f%%\n", r.name, r.dtype, r.ms, r.tflops,
                    r.frac * 100.0);
    }

    float time_op(const int warmup, const int iters, const std::function<void()>& fn) {
        cudaEvent_t start{};
        cudaEvent_t stop{};
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        for (int i = 0; i < warmup; ++i) {
            fn();
        }
        cudaDeviceSynchronize();
        cudaEventRecord(start);
        for (int i = 0; i < iters; ++i) {
            fn();
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        const float ms = elapsed_ms(start, stop) / static_cast<float>(iters);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return ms;
    }

    lfs::core::Tensor randn(const std::vector<std::size_t>& shape, lfs::core::DataType dtype) {
        auto t = lfs::core::Tensor::randn(lfs::core::TensorShape(shape), lfs::core::Device::CUDA);
        if (dtype == lfs::core::DataType::Float16) {
            return t.to(lfs::core::DataType::Float16);
        }
        return t;
    }

    std::pair<lfs::core::Tensor, lfs::core::Tensor> load_lpips_bench_pair() {
        namespace fs = std::filesystem;
        const char* input = std::getenv("LFS_LPIPS_BENCH_PNG");
        if (!input || !*input)
            throw std::runtime_error("Set LFS_LPIPS_BENCH_PNG to an evaluation comparison PNG");
        const fs::path path(input);
        auto [data, width, height, channels] = lfs::core::load_image(path);
        constexpr int separator = 4;
        if (!data || channels != 3 || width < 36 || height < 16 || (width - separator) % 2 != 0) {
            if (data)
                lfs::core::free_image(data);
            throw std::runtime_error("Invalid LPIPS benchmark comparison PNG: " + path.string());
        }
        const int image_width = (width - separator) / 2;
        std::vector<float> left(3 * static_cast<std::size_t>(height) * image_width);
        std::vector<float> right(left.size());
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < image_width; ++x) {
                const auto pixel = static_cast<std::size_t>(y) * width + x;
                const auto right_pixel = static_cast<std::size_t>(y) * width + image_width + separator + x;
                for (int c = 0; c < 3; ++c) {
                    left[static_cast<std::size_t>(c) * height * image_width +
                         static_cast<std::size_t>(y) * image_width + x] =
                        static_cast<float>(data[3 * pixel + c]) / 255.0f;
                    right[static_cast<std::size_t>(c) * height * image_width +
                          static_cast<std::size_t>(y) * image_width + x] =
                        static_cast<float>(data[3 * right_pixel + c]) / 255.0f;
                }
            }
        }
        lfs::core::free_image(data);
        const lfs::core::TensorShape shape({1, 3, static_cast<std::size_t>(height), static_cast<std::size_t>(image_width)});
        return {lfs::core::Tensor::from_vector(left, shape, lfs::core::Device::CUDA),
                lfs::core::Tensor::from_vector(right, shape, lfs::core::Device::CUDA)};
    }

    struct Distribution {
        double median = 0.0;
        double p90 = 0.0;
    };

    Distribution timed_lpips(lfs::core::nn::models::Lpips& model,
                             const lfs::core::Tensor& pred,
                             const lfs::core::Tensor& target) {
        const bool profile = std::getenv("LFS_NN_BENCH_PROFILE") != nullptr;
        const int warmups = profile ? 0 : 20;
        const int iterations = profile ? 1 : 100;
        for (int i = 0; i < warmups; ++i) {
            const auto value = model.forward(pred, target);
            if (!value) {
                throw std::runtime_error(std::string(value.error().detail()));
            }
        }
        cudaDeviceSynchronize();
        std::vector<cudaEvent_t> starts(iterations), stops(iterations);
        for (int i = 0; i < iterations; ++i) {
            cudaEventCreate(&starts[i]);
            cudaEventCreate(&stops[i]);
            cudaEventRecord(starts[i]);
            {
                lfs::core::nn::NvtxRange range("benchmark/lpips_forward");
                const auto value = model.forward(pred, target);
                if (!value) {
                    throw std::runtime_error(std::string(value.error().detail()));
                }
            }
            cudaEventRecord(stops[i]);
        }
        cudaEventSynchronize(stops.back());
        std::vector<float> samples;
        samples.reserve(starts.size());
        for (int i = 0; i < iterations; ++i) {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, starts[i], stops[i]);
            samples.push_back(ms);
            cudaEventDestroy(starts[i]);
            cudaEventDestroy(stops[i]);
        }
        std::sort(samples.begin(), samples.end());
        if (profile)
            return {samples.front(), samples.front()};
        return {samples[49], samples[89]};
    }

} // namespace

TEST(NnBench, DISABLED_ReportTable) {
    if (!benches_enabled() && testing::GTEST_FLAG(also_run_disabled_tests) == false) {
        GTEST_SKIP();
    }
    std::printf("\nNN inference benches (under concurrent load if taken before 16:00)\n");
    std::printf("%-32s %-6s %10s %10s %8s\n", "op", "dtype", "ms", "TFLOP/s", "peak");
    const int warmup = 5;
    const int iters = 20;

    auto bench_gemm = [&](const char* name, int m, int n, int k, bool trans_b,
                          lfs::core::DataType dtype, double peak) {
        auto a = randn({static_cast<std::size_t>(m), static_cast<std::size_t>(k)}, dtype);
        auto b = trans_b ? randn({static_cast<std::size_t>(n), static_cast<std::size_t>(k)}, dtype)
                         : randn({static_cast<std::size_t>(k), static_cast<std::size_t>(n)}, dtype);
        const float ms = time_op(warmup, iters, [&] {
            auto c = lfs::core::nn::gemm(a, b, false, trans_b);
            (void)c;
        });
        const double flops = 2.0 * m * n * k;
        const double tflops = flops / (static_cast<double>(ms) * 1e-3) / 1e12;
        BenchResult row{name, dtype == lfs::core::DataType::Float16 ? "fp16" : "fp32", ms, tflops,
                        tflops / peak};
        print_row(row);
    };

    bench_gemm("gemm M1370 K768 N3072", 1370, 3072, 768, true, lfs::core::DataType::Float32,
               kPeakFp32);
    bench_gemm("gemm M1370 K768 N3072", 1370, 3072, 768, true, lfs::core::DataType::Float16,
               kPeakFp16);
    bench_gemm("gemm M1370 K768 N768", 1370, 768, 768, true, lfs::core::DataType::Float32, kPeakFp32);
    bench_gemm("gemm M1370 K768 N768", 1370, 768, 768, true, lfs::core::DataType::Float16, kPeakFp16);
    bench_gemm("hiera M65536 K112 N112", 65536, 112, 112, true, lfs::core::DataType::Float16,
               kPeakFp16);
    bench_gemm("hiera M65536 K112 N336", 65536, 336, 112, true, lfs::core::DataType::Float16,
               kPeakFp16);
    bench_gemm("hiera M65536 K112 N448", 65536, 448, 112, true, lfs::core::DataType::Float16,
               kPeakFp16);
    bench_gemm("hiera M4096 K448 N448", 4096, 448, 448, true, lfs::core::DataType::Float16,
               kPeakFp16);
    bench_gemm("hiera M4096 K448 N1792", 4096, 1792, 448, true, lfs::core::DataType::Float16,
               kPeakFp16);
    bench_gemm("hiera M4096 K1792 N448", 4096, 448, 1792, true, lfs::core::DataType::Float16,
               kPeakFp16);

    auto bench_bmm = [&](lfs::core::DataType dtype, double peak) {
        auto a = randn({12, 1370, 64}, dtype);
        auto b = randn({12, 1370, 64}, dtype);
        const float ms = time_op(warmup, iters, [&] {
            auto c = lfs::core::nn::bmm(a, b, false, true);
            (void)c;
        });
        const double flops = 12.0 * 2.0 * 1370.0 * 1370.0 * 64.0;
        const double tflops = flops / (static_cast<double>(ms) * 1e-3) / 1e12;
        BenchResult row{"bmm 12x1370x64 attn product",
                        dtype == lfs::core::DataType::Float16 ? "fp16" : "fp32", ms, tflops,
                        tflops / peak};
        print_row(row);
    };
    bench_bmm(lfs::core::DataType::Float32, kPeakFp32);
    bench_bmm(lfs::core::DataType::Float16, kPeakFp16);

    auto bench_attn = [&](lfs::core::DataType dtype, double peak) {
        auto q = randn({1, 12, 1370, 64}, dtype);
        auto k = randn({1, 12, 1370, 64}, dtype);
        auto v = randn({1, 12, 1370, 64}, dtype);
        const float ms = time_op(warmup, iters, [&] {
            auto o = lfs::core::nn::attention(q, k, v);
            (void)o;
        });
        const double flops = 4.0 * 1.0 * 12.0 * 1370.0 * 1370.0 * 64.0;
        const double tflops = flops / (static_cast<double>(ms) * 1e-3) / 1e12;
        BenchResult row{"attention B1 H12 N1370 d64",
                        dtype == lfs::core::DataType::Float16 ? "fp16" : "fp32", ms, tflops,
                        tflops / peak};
        print_row(row);
    };
    bench_attn(lfs::core::DataType::Float32, kPeakFp32);
    bench_attn(lfs::core::DataType::Float16, kPeakFp16);

    auto bench_conv = [&](lfs::core::DataType dtype, double peak) {
        auto in = randn({1, 256, 148, 148}, dtype);
        auto w = randn({256, 256, 3, 3}, dtype);
        lfs::core::nn::Conv2dParams p;
        p.pad_h = 1;
        p.pad_w = 1;
        const auto bytes = lfs::core::nn::conv2d_workspace_bytes(in.shape(), w.shape(), p, dtype);
        auto ws = lfs::core::Tensor::empty(
            lfs::core::TensorShape{std::vector<std::size_t>{
                (bytes + lfs::core::dtype_size(dtype) - 1) / lfs::core::dtype_size(dtype)}},
            lfs::core::Device::CUDA, dtype);
        const float ms = time_op(warmup, std::max(iters / 4, 5), [&] {
            auto o = lfs::core::nn::conv2d(in, w, nullptr, p, &ws);
            (void)o;
        });
        const double flops = 2.0 * 1.0 * 256.0 * 148.0 * 148.0 * 256.0 * 3.0 * 3.0;
        const double tflops = flops / (static_cast<double>(ms) * 1e-3) / 1e12;
        BenchResult row{"conv2d 3x3 256ch 148x148",
                        dtype == lfs::core::DataType::Float16 ? "fp16" : "fp32", ms, tflops,
                        tflops / peak};
        print_row(row);
    };
    bench_conv(lfs::core::DataType::Float32, kPeakFp32);
    bench_conv(lfs::core::DataType::Float16, kPeakFp16);

    auto bench_resize = [&](lfs::core::DataType dtype) {
        auto in = randn({1, 3, 256, 256}, dtype);
        const float ms = time_op(warmup, iters, [&] {
            auto o = lfs::core::nn::resize2d(in, 512, 512, lfs::core::nn::ResizeMode::Bilinear,
                                             lfs::core::nn::CoordTransform::HalfPixel);
            (void)o;
        });
        BenchResult row{"resize2d bilinear 256->512",
                        dtype == lfs::core::DataType::Float16 ? "fp16" : "fp32", ms, 0.0, 0.0};
        print_row(row);
    };
    bench_resize(lfs::core::DataType::Float32);
    bench_resize(lfs::core::DataType::Float16);
}

TEST(NnBench, DISABLED_LpipsFullResolution) {
    if (!benches_enabled() && testing::GTEST_FLAG(also_run_disabled_tests) == false) {
        GTEST_SKIP();
    }
    const char* weights = std::getenv("LFS_LPIPS_WEIGHTS");
    if (!weights || !*weights || !std::getenv("LFS_LPIPS_BENCH_PNG"))
        GTEST_SKIP() << "Set LFS_LPIPS_WEIGHTS and LFS_LPIPS_BENCH_PNG to run the LPIPS benchmark";
    auto pair = load_lpips_bench_pair();
    const char* const only_dtype = std::getenv("LFS_NN_BENCH_DTYPE");
    for (const auto dtype : {lfs::core::DataType::Float32, lfs::core::DataType::Float16}) {
        const char* const label = dtype == lfs::core::DataType::Float32 ? "fp32" : "fp16";
        if (only_dtype != nullptr && std::strcmp(only_dtype, label) != 0) {
            continue;
        }
        auto loaded = lfs::core::nn::models::Lpips::load(weights, lfs::core::Device::CUDA, dtype);
        ASSERT_TRUE(loaded.has_value()) << loaded.error().detail();
        auto model = std::move(*loaded);
        const auto result = timed_lpips(model, pair.first, pair.second);
        std::printf("LPIPS_BENCH native_%s median_ms=%.6f p90_ms=%.6f arena_bytes=%zu workspace_bytes=%zu\n",
                    label, result.median, result.p90, model.arena_bytes(), model.workspace_bytes());
        model.release_activations();
    }
}

TEST(NnBench, DISABLED_LpipsConv64FullResolution) {
    if (!benches_enabled() && testing::GTEST_FLAG(also_run_disabled_tests) == false) {
        GTEST_SKIP();
    }
    const bool fp32 = std::getenv("LFS_NN_BENCH_FP32") != nullptr;
    const auto dtype = fp32 ? lfs::core::DataType::Float32 : lfs::core::DataType::Float16;
    auto input = randn({1, 64, 822, 1237}, dtype);
    auto weight = randn({64, 64, 3, 3}, dtype);
    lfs::core::nn::Conv2dParams params;
    params.pad_h = 1;
    params.pad_w = 1;
    for (int i = 0; i < 20; ++i) {
        auto output = lfs::core::nn::conv2d(input, weight, nullptr, params);
        (void)output;
    }
    cudaDeviceSynchronize();
    for (int i = 0; i < 5; ++i) {
        lfs::core::nn::NvtxRange range("benchmark/lpips_conv64");
        auto output = lfs::core::nn::conv2d(input, weight, nullptr, params);
        (void)output;
    }
    cudaDeviceSynchronize();
}

TEST(NnBench, DISABLED_LlmDetProfile) {
    if (!benches_enabled() && testing::GTEST_FLAG(also_run_disabled_tests) == false) {
        GTEST_SKIP();
    }
    const char* weights = std::getenv("LFS_LLMDET_WEIGHTS");
    if (!weights || !*weights) {
        GTEST_SKIP() << "Set LFS_LLMDET_WEIGHTS to llmdet-tiny-v1.lfw";
    }
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    {
        lfs::core::CUDAStreamGuard guard(stream);

        auto opened = lfs::core::nn::WeightFile::open(weights);
        ASSERT_TRUE(opened) << opened.error().detail();

        auto [pixels, width, height, channels] = lfs::core::load_image(
            std::filesystem::path(PROJECT_ROOT_PATH) / "tests/data/nn/semantic_people.png");
        ASSERT_EQ(channels, 3);
        std::vector<float> rgb(size_t(width) * height * 3);
        for (size_t i = 0; i < rgb.size(); ++i)
            rgb[i] = pixels[i] / 255.f;
        lfs::core::free_image(pixels);
        const auto real_img = lfs::core::Tensor::from_vector(rgb, {1, size_t(height), size_t(width), 3}, lfs::core::Device::CPU)
                                  .to(lfs::core::Device::CUDA)
                                  .permute({0, 3, 1, 2})
                                  .contiguous();
        const auto fisheye_img = lfs::core::Tensor::rand({1, 3, 1500, 1500}, lfs::core::Device::CUDA);
        const auto hd_img = lfs::core::Tensor::rand({1, 3, 1080, 1920}, lfs::core::Device::CUDA);
        const std::vector<std::vector<int>> person_phrases{{101, 2711, 1012, 102}};

        auto time_stream = [&](int warmup, int iters, const auto& fn) {
            for (int i = 0; i < warmup; ++i)
                fn();
            cudaStreamSynchronize(stream);
            auto w0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i)
                fn();
            cudaStreamSynchronize(stream);
            auto w1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(w1 - w0).count() / double(iters);
        };

        const auto mean = lfs::core::Tensor::from_vector({.485f, .456f, .406f}, {1, 3, 1, 1}, lfs::core::Device::CUDA);
        const auto stdev = lfs::core::Tensor::from_vector({.229f, .224f, .225f}, {1, 3, 1, 1}, lfs::core::Device::CUDA);
        const bool only_fp16 = std::getenv("LFS_LLMDET_ONLY_FP16") != nullptr;

        for (const auto dtype : {lfs::core::DataType::Float32, lfs::core::DataType::Float16}) {
            if (only_fp16 && dtype != lfs::core::DataType::Float16)
                continue;
            const char* tag = dtype == lfs::core::DataType::Float16 ? "fp16" : "fp32";
            auto t_load0 = std::chrono::steady_clock::now();
            auto swin = lfs::core::nn::models::SwinTiny::load(*opened, lfs::core::Device::CUDA, dtype);
            auto encoder = lfs::core::nn::models::LlmDetEncoder::load(*opened, lfs::core::Device::CUDA, dtype);
            auto decoder = lfs::core::nn::models::LlmDetDecoder::load(*opened, lfs::core::Device::CUDA, dtype);
            auto model = lfs::core::nn::models::LlmDet::load(*opened, lfs::core::Device::CUDA, dtype);
            cudaStreamSynchronize(stream);
            auto t_load1 = std::chrono::steady_clock::now();
            ASSERT_TRUE(swin && encoder && decoder && model);
            std::printf("\nLLMDET[%s] load_all_ms=%.2f weights_MB=%.1f\n",
                        tag,
                        std::chrono::duration<double, std::milli>(t_load1 - t_load0).count(),
                        double(model->weights_bytes()) / (1024.0 * 1024.0));

            auto text_res = model->encode(person_phrases);
            ASSERT_TRUE(text_res);
            if (only_fp16) {
                for (int i = 0; i < 2; ++i) {
                    auto r = model->forward(hd_img, *text_res);
                    ASSERT_TRUE(r);
                }
                cudaStreamSynchronize(stream);
                const double ms = time_stream(0, 5, [&] {
                    lfs::core::nn::NvtxRange range("benchmark/llmdet_hd_fp16");
                    auto r = model->forward(hd_img, *text_res);
                    ASSERT_TRUE(r);
                });
                std::printf("LLMDET[fp16] hd_1920x1080_only=%.2f ms arena_MB=%.1f\n",
                            ms, double(model->arena_bytes()) / (1024.0 * 1024.0));
                continue;
            }
            const double bert_ms = time_stream(2, 10, [&] {
                auto r = model->encode(person_phrases);
                ASSERT_TRUE(r);
            });
            std::printf("LLMDET[%s] bert_encode_ms=%.3f\n", tag, bert_ms);

            auto profile_case = [&](const char* label, const lfs::core::Tensor& img) {
                const auto sz = lfs::core::nn::models::LlmDet::input_size(img.size(2), img.size(3));
                ASSERT_TRUE(sz);
                lfs::core::Tensor norm_img;
                const double prep_ms = time_stream(2, 5, [&] {
                    norm_img = (lfs::core::nn::resize2d_pil(img, (*sz)[0], (*sz)[1], lfs::core::nn::ResizeMode::Bilinear) - mean) / stdev;
                    if (dtype == lfs::core::DataType::Float16)
                        norm_img = norm_img.to(lfs::core::DataType::Float16);
                });
                std::array<lfs::core::Tensor, 3> feats;
                const double swin_ms = time_stream(2, 5, [&] {
                    auto r = swin->encode(norm_img);
                    ASSERT_TRUE(r);
                    feats = std::move(*r);
                });
                lfs::core::nn::models::LlmDetEncoded enc;
                const double enc_ms = time_stream(2, 5, [&] {
                    auto r = encoder->encode(feats, text_res->features, text_res->positions, text_res->attention_mask,
                                             &text_res->text_mask_gpu, &text_res->text_positions_gpu);
                    ASSERT_TRUE(r);
                    enc = std::move(*r);
                });
                const double dec_ms = time_stream(2, 5, [&] {
                    auto r = decoder->forward(enc);
                    ASSERT_TRUE(r);
                });
                const double total_ms = time_stream(2, 5, [&] {
                    auto r = model->forward(img, *text_res);
                    ASSERT_TRUE(r);
                });
                std::printf("LLMDET[%s] %-18s in=%zux%zu resize=%dx%d prep=%.2f swin=%.2f enc=%.2f dec=%.2f sum=%.2f total=%.2f ms arena_MB=%.1f\n",
                            tag, label, img.size(3), img.size(2), (*sz)[1], (*sz)[0],
                            prep_ms, swin_ms, enc_ms, dec_ms, prep_ms + swin_ms + enc_ms + dec_ms, total_ms,
                            double(model->arena_bytes()) / (1024.0 * 1024.0));
            };

            profile_case("people_640x268", real_img);
            profile_case("fisheye_1500x1500", fisheye_img);
            profile_case("hd_1920x1080", hd_img);

            auto det = lfs::core::nn::models::detect_semantic_boxes(*model, real_img, *text_res, width, height, stream);
            ASSERT_TRUE(det);
            std::printf("LLMDET[%s] semantic_people boxes=%zu\n", tag, det->boxes.size());
            for (size_t i = 0; i < det->boxes.size(); ++i) {
                const auto& b = det->boxes[i];
                std::printf("  box[%zu]: [%.2f, %.2f, %.2f, %.2f]\n", i, b[0], b[1], b[2], b[3]);
            }
        }
        cudaStreamSynchronize(stream);
    }
    lfs::core::CudaMemoryPool::instance().release_stream(stream);
    cudaStreamDestroy(stream);
}

TEST(NnOpsBench, DISABLED_Sam2Profile) {
    if (!benches_enabled() && testing::GTEST_FLAG(also_run_disabled_tests) == false) {
        GTEST_SKIP();
    }
    const auto resolve_weights = [](const char* env_name, const char* filename) -> std::filesystem::path {
        if (const char* env = std::getenv(env_name); env && env[0]) {
            return std::filesystem::path(env);
        }
        if (const char* home = std::getenv("HOME"); home && home[0]) {
            return std::filesystem::path(home) / ".lichtfeld/onnx" / filename;
        }
        return {};
    };
    const auto weights = resolve_weights("LFS_SAM2_VIDEO_WEIGHTS", "sam2.1-hiera-base-plus-video-v2.lfw");
    if (weights.empty() || !std::filesystem::is_regular_file(weights)) {
        GTEST_SKIP() << "SAM2 video weights absent: " << weights;
    }

    const auto photo = std::filesystem::path(PROJECT_ROOT_PATH) / "tests/data/nn/lpips_crop_a.png";
    auto [pixels, src_w, src_h, src_c] = lfs::core::load_image(photo);
    ASSERT_NE(pixels, nullptr);
    ASSERT_EQ(src_c, 3);

    // Synthesize a 1920x1080 smoothly-translating frame sequence from the test image so
    // resize2d_pil, Hiera, video memory attention (full 7 frames + 16 pointers), and decoder
    // are exercised with realistic shapes and non-trivial motion.
    constexpr int kW = 1920;
    constexpr int kH = 1080;
    constexpr int kTotalFrames = 24;
    constexpr int kSteadyStart = 16; // >= 16 frames ensures full 7 memory frames + 16 object pointers

    auto make_frame_host = [&](int frame_idx) {
        std::vector<float> chw(static_cast<std::size_t>(3) * kH * kW);
        const int shift_x = frame_idx * 12;
        const int shift_y = frame_idx * 5;
        for (int y = 0; y < kH; ++y) {
            const int sy = (y + shift_y) % src_h;
            for (int x = 0; x < kW; ++x) {
                const int sx = (x + shift_x) % src_w;
                const std::size_t src_off = (static_cast<std::size_t>(sy) * src_w + sx) * 3;
                const std::size_t dst_off = static_cast<std::size_t>(y) * kW + x;
                chw[0 * kH * kW + dst_off] = static_cast<float>(pixels[src_off + 0]) / 255.0f;
                chw[1 * kH * kW + dst_off] = static_cast<float>(pixels[src_off + 1]) / 255.0f;
                chw[2 * kH * kW + dst_off] = static_cast<float>(pixels[src_off + 2]) / 255.0f;
            }
        }
        return lfs::core::Tensor::from_vector(
            chw, lfs::core::TensorShape({1, 3, static_cast<std::size_t>(kH), static_cast<std::size_t>(kW)}),
            lfs::core::Device::CPU);
    };

    std::vector<lfs::core::Tensor> host_frames;
    host_frames.reserve(kTotalFrames);
    for (int f = 0; f < kTotalFrames; ++f) {
        host_frames.push_back(make_frame_host(f));
    }
    lfs::core::free_image(pixels);

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    struct StreamCleanup {
        cudaStream_t s;
        ~StreamCleanup() {
            cudaStreamSynchronize(s);
            lfs::core::CudaMemoryPool::instance().release_stream(s);
            cudaStreamDestroy(s);
        }
    } stream_cleanup{stream};
    lfs::core::CUDAStreamGuard guard(stream);

    const char* ref_dir_env = std::getenv("LFS_SAM2_REF_DIR");
    const std::filesystem::path ref_dir = (ref_dir_env && ref_dir_env[0]) ? std::filesystem::path(ref_dir_env)
                                                                          : std::filesystem::path{};

    auto run_profile = [&](const char* label, lfs::core::DataType compute_dtype,
                           lfs::core::DataType encoder_dtype) {
        size_t free_before = 0, total_vram = 0;
        cudaMemGetInfo(&free_before, &total_vram);

        const auto load_t0 = std::chrono::steady_clock::now();
        auto loaded = lfs::core::nn::models::Sam2::load(weights, lfs::core::Device::CUDA, compute_dtype);
        ASSERT_TRUE(loaded.has_value()) << loaded.error().detail();
        auto model = std::move(*loaded);
        if (encoder_dtype != compute_dtype) {
            model.set_encoder_dtype(encoder_dtype);
        }
        cudaStreamSynchronize(stream);
        const double load_ms = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - load_t0)
                                   .count();

        auto gpu_frame0 = host_frames[0].to(lfs::core::Device::CUDA, stream);

        const std::vector<lfs::core::nn::models::Sam2PointPrompt> pts{{kW * 0.5f, kH * 0.5f, 1}};
        const std::array<float, 4> box{kW * 0.3f, kH * 0.3f, kW * 0.7f, kH * 0.7f};
        for (int i = 0; i < 3; ++i) {
            ASSERT_TRUE(model.set_image(gpu_frame0).has_value());
            ASSERT_TRUE(model.predict(pts, box, true).has_value());
        }
        cudaStreamSynchronize(stream);

        auto measure_wall_ms = [&](int iters, const auto& fn) {
            std::vector<double> samples;
            samples.reserve(iters);
            for (int i = 0; i < iters; ++i) {
                cudaStreamSynchronize(stream);
                const auto t0 = std::chrono::steady_clock::now();
                fn();
                cudaStreamSynchronize(stream);
                samples.push_back(std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - t0)
                                      .count());
            }
            std::sort(samples.begin(), samples.end());
            return samples[samples.size() / 2];
        };

        const double encode_ms = measure_wall_ms(10, [&] {
            auto r = model.set_image(gpu_frame0);
            ASSERT_TRUE(r.has_value());
        });
        const double predict_multi_ms = measure_wall_ms(20, [&] {
            auto r = model.predict(pts, box, true);
            ASSERT_TRUE(r.has_value());
        });
        const auto init_single = model.predict({}, box, false, nullptr,
                                               lfs::core::nn::models::Sam2MaskOutput::RawLowResolution);
        ASSERT_TRUE(init_single.has_value());
        const auto refine_mask = init_single->low_res_logits.clamp(-32.0f, 32.0f).unsqueeze(1).contiguous();
        const double predict_single_ms = measure_wall_ms(20, [&] {
            auto r = model.predict({}, box, false, nullptr,
                                   lfs::core::nn::models::Sam2MaskOutput::RawLowResolution);
            ASSERT_TRUE(r.has_value());
        });
        const double predict_refine_ms = measure_wall_ms(20, [&] {
            auto r = model.predict({}, box, false, &refine_mask,
                                   lfs::core::nn::models::Sam2MaskOutput::RawLowResolution);
            ASSERT_TRUE(r.has_value());
        });

        std::vector<float> seed_vec(static_cast<std::size_t>(kH) * kW, 0.0f);
        for (int y = kH / 4; y < (3 * kH) / 4; ++y) {
            for (int x = kW / 3; x < (2 * kW) / 3; ++x) {
                seed_vec[static_cast<std::size_t>(y) * kW + x] = 1.0f;
            }
        }
        const auto seed_mask = lfs::core::Tensor::from_vector(
                                   seed_vec, {1, 1, static_cast<std::size_t>(kH), static_cast<std::size_t>(kW)},
                                   lfs::core::Device::CPU)
                                   .to(lfs::core::Device::CUDA, stream);

        model.reset_video();
        double sum_enc = 0.0, sum_track = 0.0, sum_total = 0.0;
        int steady_count = 0;
        std::vector<double> enc_samples, track_samples, total_samples;

        for (int f = 0; f < kTotalFrames; ++f) {
            auto gpu_frame = host_frames[static_cast<std::size_t>(f)].to(lfs::core::Device::CUDA, stream);
            cudaStreamSynchronize(stream);

            const auto t0 = std::chrono::steady_clock::now();
            auto enc_res = model.set_video_image(gpu_frame);
            ASSERT_TRUE(enc_res.has_value()) << enc_res.error().detail();
            cudaStreamSynchronize(stream);
            const auto t1 = std::chrono::steady_clock::now();

            auto pred = (f == 0) ? model.seed_video(seed_mask, 0, kTotalFrames, false)
                                 : model.track_video(f);
            ASSERT_TRUE(pred.has_value()) << pred.error().detail();
            cudaStreamSynchronize(stream);
            const auto t2 = std::chrono::steady_clock::now();

            const double ms_enc = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double ms_trk = std::chrono::duration<double, std::milli>(t2 - t1).count();
            const double ms_tot = std::chrono::duration<double, std::milli>(t2 - t0).count();

            if (f >= kSteadyStart) {
                sum_enc += ms_enc;
                sum_track += ms_trk;
                sum_total += ms_tot;
                enc_samples.push_back(ms_enc);
                track_samples.push_back(ms_trk);
                total_samples.push_back(ms_tot);
                ++steady_count;
            }

            if (!ref_dir.empty() && (f == 1 || f == 8 || f == 16 || f == kTotalFrames - 1)) {
                std::filesystem::create_directories(ref_dir);
                const auto low = pred->low_res_logits.to(lfs::core::Device::CPU).contiguous().to_vector();
                const float iou_v = pred->iou_value.value_or(pred->iou.to(lfs::core::DataType::Float32).item<float>());
                const float obj_v = pred->object_score_value.value_or(
                    pred->object_score_logits.to(lfs::core::DataType::Float32).item<float>());
                const auto ref_path = ref_dir / ("frame_" + std::to_string(f) + ".bin");
                if (std::getenv("LFS_SAM2_SAVE_REF") != nullptr &&
                    compute_dtype == lfs::core::DataType::Float32) {
                    std::ofstream out(ref_path, std::ios::binary);
                    out.write(reinterpret_cast<const char*>(&iou_v), sizeof(float));
                    out.write(reinterpret_cast<const char*>(&obj_v), sizeof(float));
                    out.write(reinterpret_cast<const char*>(low.data()),
                              static_cast<std::streamsize>(low.size() * sizeof(float)));
                } else if (std::filesystem::is_regular_file(ref_path)) {
                    std::ifstream in(ref_path, std::ios::binary);
                    float ref_iou = 0.0f, ref_obj = 0.0f;
                    in.read(reinterpret_cast<char*>(&ref_iou), sizeof(float));
                    in.read(reinterpret_cast<char*>(&ref_obj), sizeof(float));
                    std::vector<float> ref_low(low.size());
                    in.read(reinterpret_cast<char*>(ref_low.data()),
                            static_cast<std::streamsize>(ref_low.size() * sizeof(float)));
                    std::size_t inter = 0, uni = 0;
                    for (std::size_t i = 0; i < low.size(); ++i) {
                        const bool a = low[i] > 0.0f;
                        const bool b = ref_low[i] > 0.0f;
                        inter += (a && b) ? 1u : 0u;
                        uni += (a || b) ? 1u : 0u;
                    }
                    const double mask_iou = uni > 0 ? static_cast<double>(inter) / static_cast<double>(uni) : 1.0;
                    std::printf("SAM2_PARITY[%s] frame=%d mask_iou=%.6f iou=%.4f(ref=%.4f) obj=%.4f(ref=%.4f)\n",
                                label, f, mask_iou, iou_v, ref_iou, obj_v, ref_obj);
                }
            }
        }

        size_t free_after = 0;
        cudaMemGetInfo(&free_after, &total_vram);
        std::sort(enc_samples.begin(), enc_samples.end());
        std::sort(track_samples.begin(), track_samples.end());
        std::sort(total_samples.begin(), total_samples.end());

        std::printf("\n=== SAM2 Profile [%s] (1920x1080, steady-state 7 mem frames + 16 ptrs) ===\n", label);
        std::printf("load_ms=%.2f weights_mb=%.1f arena_mb=%.1f vram_delta_mb=%.1f\n",
                    load_ms,
                    static_cast<double>(model.weights_bytes()) / (1024.0 * 1024.0),
                    static_cast<double>(model.arena_bytes()) / (1024.0 * 1024.0),
                    static_cast<double>(free_before > free_after ? free_before - free_after : 0) / (1024.0 * 1024.0));
        std::printf("single_frame: set_image=%.3f ms | predict_multi=%.3f ms | predict_single=%.3f ms | predict_refine=%.3f ms\n",
                    encode_ms, predict_multi_ms, predict_single_ms, predict_refine_ms);
        std::printf("video_steady (%d frames): encode_med=%.3f ms (mean=%.3f) | track_med=%.3f ms (mean=%.3f) | total_med=%.3f ms (mean=%.3f)\n",
                    steady_count,
                    enc_samples[enc_samples.size() / 2], sum_enc / steady_count,
                    track_samples[track_samples.size() / 2], sum_track / steady_count,
                    total_samples[total_samples.size() / 2], sum_total / steady_count);
    };

    run_profile("fp16_all", lfs::core::DataType::Float16, lfs::core::DataType::Float16);
    run_profile("fp32_compute_fp16_enc", lfs::core::DataType::Float32, lfs::core::DataType::Float16);
}
