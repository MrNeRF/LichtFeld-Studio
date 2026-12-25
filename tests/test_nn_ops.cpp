/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/image_io.hpp"
#include "core/nn.hpp"
#include "core/tensor_cuda_interop.hpp"
#include "cuda_backend_test.hpp"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

    constexpr float kF32Rtol = 1e-5f;
    constexpr float kF32Atol = 1e-5f;
    constexpr float kF16Rtol = 2e-2f;
    constexpr float kF16Atol = 2e-2f;

    std::vector<float> host_f32(const lfs::core::Tensor& t) {
        return t.to(lfs::core::DataType::Float32).to(lfs::core::Device::CPU).contiguous().to_vector();
    }

    lfs::core::Tensor upload(const std::vector<float>& data, const std::vector<std::size_t>& shape,
                             lfs::core::DataType dtype) {
        auto t = lfs::core::Tensor::from_vector(data, lfs::core::TensorShape(shape),
                                                lfs::core::Device::GPU);
        if (dtype == lfs::core::DataType::Float16) {
            return t.to(lfs::core::DataType::Float16);
        }
        return t;
    }

    bool all_close(const std::vector<float>& a, const std::vector<float>& b, float rtol, float atol) {
        if (a.size() != b.size()) {
            ADD_FAILURE() << "size mismatch " << a.size() << " vs " << b.size();
            return false;
        }
        int mismatches = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const float diff = std::abs(a[i] - b[i]);
            const float tol = atol + rtol * std::abs(b[i]);
            if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || diff > tol) {
                if (mismatches < 8) {
                    ADD_FAILURE() << "idx " << i << " got " << a[i] << " expected " << b[i]
                                  << " diff " << diff;
                }
                ++mismatches;
            }
        }
        if (mismatches > 0) {
            ADD_FAILURE() << mismatches << " / " << a.size() << " mismatches";
            return false;
        }
        return true;
    }

    std::vector<float> cpu_gemm(const std::vector<float>& a, const std::vector<float>& b, int m,
                                int n, int k, bool trans_b, const float* bias, int act) {
        std::vector<float> c(static_cast<std::size_t>(m) * n);
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                float sum = 0.0f;
                for (int t = 0; t < k; ++t) {
                    const float av = a[static_cast<std::size_t>(i) * k + t];
                    const float bv = trans_b ? b[static_cast<std::size_t>(j) * k + t]
                                             : b[static_cast<std::size_t>(t) * n + j];
                    sum += av * bv;
                }
                if (bias) {
                    sum += bias[j];
                }
                if (act == 1) {
                    sum = std::max(sum, 0.0f);
                } else if (act == 2) {
                    const float inner = 0.7978845608028654f * (sum + 0.044715f * sum * sum * sum);
                    sum = 0.5f * sum * (1.0f + std::tanh(inner));
                } else if (act == 3) {
                    sum = 0.5f * sum * (1.0f + std::erf(sum * 0.7071067811865476f));
                } else if (act == 4) {
                    sum = sum / (1.0f + std::exp(-sum));
                }
                c[static_cast<std::size_t>(i) * n + j] = sum;
            }
        }
        return c;
    }

    std::vector<float> cpu_layer_norm(const std::vector<float>& x, const std::vector<float>& w,
                                      const std::vector<float>& b, int rows, int cols, float eps) {
        std::vector<float> y(x.size());
        for (int r = 0; r < rows; ++r) {
            float mean = 0.0f;
            for (int c = 0; c < cols; ++c) {
                mean += x[r * cols + c];
            }
            mean /= static_cast<float>(cols);
            float var = 0.0f;
            for (int c = 0; c < cols; ++c) {
                const float d = x[r * cols + c] - mean;
                var += d * d;
            }
            var /= static_cast<float>(cols);
            const float inv = 1.0f / std::sqrt(var + eps);
            for (int c = 0; c < cols; ++c) {
                y[r * cols + c] = (x[r * cols + c] - mean) * inv * w[c] + b[c];
            }
        }
        return y;
    }

    std::vector<float> cpu_softmax(const std::vector<float>& x, int rows, int cols) {
        std::vector<float> y(x.size());
        for (int r = 0; r < rows; ++r) {
            float m = x[r * cols];
            for (int c = 1; c < cols; ++c) {
                m = std::max(m, x[r * cols + c]);
            }
            float s = 0.0f;
            for (int c = 0; c < cols; ++c) {
                y[r * cols + c] = std::exp(x[r * cols + c] - m);
                s += y[r * cols + c];
            }
            for (int c = 0; c < cols; ++c) {
                y[r * cols + c] /= s;
            }
        }
        return y;
    }

    std::vector<float> cpu_attention(const std::vector<float>& q, const std::vector<float>& k,
                                     const std::vector<float>& v, int b, int h, int n_q, int n_k,
                                     int d, const std::vector<float>* mask = nullptr) {
        const float scale = 1.0f / std::sqrt(static_cast<float>(d));
        std::vector<float> o(static_cast<std::size_t>(b) * h * n_q * d, 0.0f);
        std::vector<float> scores(static_cast<std::size_t>(n_q) * n_k);
        for (int bh = 0; bh < b * h; ++bh) {
            const float* qh = q.data() + static_cast<std::size_t>(bh) * n_q * d;
            const float* kh = k.data() + static_cast<std::size_t>(bh) * n_k * d;
            const float* vh = v.data() + static_cast<std::size_t>(bh) * n_k * d;
            float* oh = o.data() + static_cast<std::size_t>(bh) * n_q * d;
            for (int i = 0; i < n_q; ++i) {
                for (int j = 0; j < n_k; ++j) {
                    float dot = 0.0f;
                    for (int t = 0; t < d; ++t) {
                        dot += qh[i * d + t] * kh[j * d + t];
                    }
                    scores[i * n_k + j] = dot * scale + (mask ? (*mask)[(size_t(bh) * n_q * n_k + i * n_k + j) % mask->size()] : 0.0f);
                }
            }
            auto p = cpu_softmax(scores, n_q, n_k);
            for (int i = 0; i < n_q; ++i) {
                for (int t = 0; t < d; ++t) {
                    float sum = 0.0f;
                    for (int j = 0; j < n_k; ++j) {
                        sum += p[i * n_k + j] * vh[j * d + t];
                    }
                    oh[i * d + t] = sum;
                }
            }
        }
        return o;
    }

    std::vector<float> cpu_attention(const std::vector<float>& q, const std::vector<float>& k,
                                     const std::vector<float>& v, int b, int h, int n, int d) {
        return cpu_attention(q, k, v, b, h, n, n, d);
    }

    std::vector<float> cpu_conv2d(const std::vector<float>& in, const std::vector<float>& w,
                                  const std::vector<float>* bias, int n, int cin, int h, int wi,
                                  int cout, int kh, int kw, int sh, int sw, int ph, int pw, int dh,
                                  int dw, int groups, int pad_mode = 0) {
        const int cin_g = cin / groups;
        const int cout_g = cout / groups;
        const int oh = (h + 2 * ph - dh * (kh - 1) - 1) / sh + 1;
        const int ow = (wi + 2 * pw - dw * (kw - 1) - 1) / sw + 1;
        std::vector<float> out(static_cast<std::size_t>(n) * cout * oh * ow, 0.0f);
        for (int ni = 0; ni < n; ++ni) {
            for (int g = 0; g < groups; ++g) {
                for (int oc = 0; oc < cout_g; ++oc) {
                    const int oc_g = g * cout_g + oc;
                    for (int y = 0; y < oh; ++y) {
                        for (int x = 0; x < ow; ++x) {
                            float sum = bias ? (*bias)[oc_g] : 0.0f;
                            for (int ic = 0; ic < cin_g; ++ic) {
                                const int ic_g = g * cin_g + ic;
                                for (int ky = 0; ky < kh; ++ky) {
                                    const int iy0 = y * sh - ph + ky * dh;
                                    for (int kx = 0; kx < kw; ++kx) {
                                        const int ix0 = x * sw - pw + kx * dw;
                                        int iy = iy0;
                                        int ix = ix0;
                                        if (pad_mode == 1) {
                                            iy = std::clamp(iy, 0, h - 1);
                                            ix = std::clamp(ix, 0, wi - 1);
                                        } else if (iy < 0 || iy >= h || ix < 0 || ix >= wi) {
                                            continue;
                                        }
                                        const float iv =
                                            in[(((ni * cin + ic_g) * h + iy) * wi + ix)];
                                        const float wv = w[((((oc_g * cin_g) + ic) * kh + ky) * kw + kx)];
                                        sum += iv * wv;
                                    }
                                }
                            }
                            out[(((ni * cout + oc_g) * oh + y) * ow + x)] = sum;
                        }
                    }
                }
            }
        }
        return out;
    }

    std::string project_root() {
        return PROJECT_ROOT_PATH;
    }

    std::string vcpkg_python() {
        return project_root() + "/build/vcpkg_installed/x64-linux/tools/python3/python3";
    }

    // Sample the committed photo bytes; offsets give distinct inputs, weights and biases.
    std::vector<float> photo_values(size_t count, size_t offset = 0, float scale = 1, float bias = 0) {
        const auto path = std::filesystem::path(project_root()) / "tests/data/nn/lpips_crop_a.png";
        auto [pixels, width, height, channels] = lfs::core::load_image(path);
        const size_t size = size_t(width) * height * channels;
        std::vector<float> values(count);
        for (size_t i = 0; i < count; ++i)
            values[i] = scale * (pixels[(i + offset) % size] / 255.0f) + bias;
        lfs::core::free_image(pixels);
        return values;
    }

    // CPU separable reconstruction filter. Enumerating the whole source axis also checks
    // the GPU's truncated support and boundary normalization. PIL rounds each pass to bytes.
    std::vector<float> cpu_photo_resize(std::vector<float> input, int planes, int height, int width,
                                        int out_h, int out_w, bool cubic, bool byte_rounding) {
        const auto filter = [cubic](double distance) {
            const double x = std::abs(distance);
            if (!cubic)
                return std::max(0.0, 1.0 - x);
            if (x < 1)
                return 1 - 2.5 * x * x + 1.5 * x * x * x;
            if (x < 2)
                return 2 - 4 * x + 2.5 * x * x - 0.5 * x * x * x;
            return 0.0;
        };
        for (const bool horizontal : {true, false}) {
            const int source_size = horizontal ? width : height;
            const int target_size = horizontal ? out_w : out_h;
            if (source_size == target_size)
                continue;
            const int next_h = horizontal ? height : out_h, next_w = horizontal ? out_w : width;
            const double scale = double(source_size) / target_size;
            std::vector<float> output(size_t(planes) * next_h * next_w);
            for (int target = 0; target < target_size; ++target) {
                std::vector<double> weights(size_t(source_size), 0);
                for (int source = 0; source < source_size; ++source)
                    weights[source] = filter((source + 0.5 - (target + 0.5) * scale) / std::max(1.0, scale));
                const double total = std::accumulate(weights.begin(), weights.end(), 0.0);
                for (auto& weight : weights)
                    weight = byte_rounding ? std::round(weight / total * (1 << 22)) : weight / total;
                for (int plane = 0; plane < planes; ++plane)
                    for (int other = 0; other < (horizontal ? height : width); ++other) {
                        double sum = 0;
                        for (int source = 0; source < source_size; ++source) {
                            const int y = horizontal ? other : source, x = horizontal ? source : other;
                            const float value = input[(plane * height + y) * width + x];
                            sum += weights[source] * (byte_rounding ? std::round(value * 255.0) : value);
                        }
                        const int y = horizontal ? other : target, x = horizontal ? target : other;
                        output[(plane * next_h + y) * next_w + x] = byte_rounding
                                                                        ? float(std::clamp(std::floor(sum / (1 << 22) + 0.5), 0.0, 255.0) / 255.0)
                                                                        : float(sum);
                    }
            }
            input = std::move(output);
            height = next_h;
            width = next_w;
        }
        return input;
    }

} // namespace

class NnOpsTest : public lfs::test::CudaDeviceTest {};

TEST_F(NnOpsTest, DeformableAttentionBilinearPaddingAndIndependentBatches) {
    using namespace lfs::core;
    // Two levels (2x2 and 1x1), two batches and two heads distinguish every
    // indexing axis. The three queries sample centers, borders and outside.
    std::vector<float> value(2 * 5 * 2 * 2);
    for (int b = 0; b < 2; ++b)
        for (int s = 0; s < 5; ++s)
            for (int h = 0; h < 2; ++h)
                for (int c = 0; c < 2; ++c)
                    value[((b * 5 + s) * 2 + h) * 2 + c] = float(b * 100 + h * 10 + c + s);
    std::vector<float> xy, weights, expected;
    for (int b = 0; b < 2; ++b)
        for (int q = 0; q < 3; ++q)
            for (int h = 0; h < 2; ++h) {
                for (int level = 0; level < 2; ++level)
                    for (int p = 0; p < 2; ++p) {
                        float x = .5f, y = .5f;
                        if (q == 1 || (q == 0 && p == 1))
                            x = y = 0;
                        else if (q == 2 && level == 0)
                            x = y = -100;
                        else if (q == 0 && level == 0) {
                            x = .25f;
                            y = .75f;
                        }
                        xy.insert(xy.end(), {x, y});
                        constexpr float per_sample_weights[]{.125f, .125f, .25f, .5f};
                        weights.push_back(q == 1 ? .25f : per_sample_weights[level * 2 + p]);
                    }
                for (int c = 0; c < 2; ++c) {
                    const float base = float(b * 100 + h * 10 + c);
                    expected.push_back(q == 0 ? .53125f * base + 1.75f : q == 1 ? .25f * base + .5f
                                                                                : .75f * base + 3.f);
                }
            }
    const std::array<std::pair<int, int>, 2> levels{{{2, 2}, {1, 1}}};
    for (const auto dtype : {DataType::Float32, DataType::Float16}) {
        const auto v = upload(value, {2, 5, 2, 2}, dtype);
        // Exercise the public strided-input contract, not only a flat kernel.
        const auto locations = upload(xy, {2, 3, 2, 2, 2, 2}, dtype).permute({0, 2, 1, 3, 4, 5}).contiguous().permute({0, 2, 1, 3, 4, 5});
        const auto a = upload(weights, {2, 3, 2, 2, 2}, dtype);
        const auto actual = nn::deformable_attention(v, locations, a, levels);
        EXPECT_EQ(actual.shape(), TensorShape({2, 3, 4}));
        EXPECT_TRUE(all_close(host_f32(actual), expected, 0, dtype == DataType::Float32 ? 1e-5f : .04f));
        const std::array<std::pair<int, int>, 2> oversized{{{2, 3}, {1, 1}}};
        EXPECT_THROW((void)nn::deformable_attention(v, locations, a, oversized), std::exception);
        EXPECT_THROW((void)nn::deformable_attention(v, locations, a, {}), std::exception);
    }
}

TEST_F(NnOpsTest, GroupNormUsesPopulationVarianceAndPerChannelAffine) {
    using namespace lfs::core;
    std::vector<float> input(2 * 4 * 2 * 3), expected(input.size());
    const std::vector<float> scale{.5f, -1.f, 2.f, .25f}, bias{-.125f, .25f, .5f, -.5f};
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = float(int(i % 17) - 8) / 4.f;
    for (size_t first = 0; first < input.size(); first += 12) {
        double mean = 0, variance = 0;
        for (size_t i = first; i < first + 12; ++i)
            mean += input[i] / 12.;
        for (size_t i = first; i < first + 12; ++i)
            variance += (input[i] - mean) * (input[i] - mean) / 12.;
        for (size_t i = first; i < first + 12; ++i)
            expected[i] = float((input[i] - mean) / std::sqrt(variance + 1e-5) * scale[i / 6 % 4] + bias[i / 6 % 4]);
    }
    for (const auto dtype : {DataType::Float32, DataType::Float16}) {
        const auto x = upload(input, {2, 4, 2, 3}, dtype);
        const auto w = upload(scale, {4}, dtype), b = upload(bias, {4}, dtype);
        EXPECT_TRUE(all_close(host_f32(nn::group_norm(x, w, b, 2)), expected, 0,
                              dtype == DataType::Float32 ? 1e-5f : .003f));
        EXPECT_THROW((void)nn::group_norm(x, w, b, 3), std::exception);
    }
}

class NnOpsCudaTest : public lfs::test::CudaBackendTest {};

TEST_F(NnOpsCudaTest, ConvWaitsForPrecomputedWeightTaps) {
    using namespace lfs::core;
    struct Streams {
        cudaStream_t producer = nullptr, consumer = nullptr;
        ~Streams() {
            for (auto stream : {producer, consumer}) {
                if (stream) {
                    release_cuda_stream(stream);
                    cudaStreamDestroy(stream);
                }
            }
        }
    } streams;
    ASSERT_EQ(cudaStreamCreateWithFlags(&streams.producer, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&streams.consumer, cudaStreamNonBlocking), cudaSuccess);
    CUDAStreamGuard guard(streams.consumer);
    auto input = Tensor::ones({1, 8, 5, 7}, Device::GPU, DataType::Float16);
    auto weight = Tensor::ones({8, 8, 3, 3}, Device::GPU, DataType::Float16);
    auto taps = Tensor::zeros({9, 8, 8}, Device::GPU, DataType::Float16);
    nn::Conv2dParams params;
    params.pad_h = params.pad_w = 1;
    const auto expected = host_f32(nn::conv2d(input, weight, nullptr, params));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    uint16_t* raw_host = nullptr;
    ASSERT_EQ(cudaMallocHost(reinterpret_cast<void**>(&raw_host), taps.bytes()), cudaSuccess);
    const std::unique_ptr<uint16_t, decltype(&cudaFreeHost)> host(raw_host, cudaFreeHost);
    std::fill_n(raw_host, taps.numel(), uint16_t{0x3c00}); // fp16 1.0
    taps.set_stream(streams.producer);
    ASSERT_EQ(cudaLaunchHostFunc(streams.producer, [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(100)); }, nullptr), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(taps.data_ptr(), raw_host, taps.bytes(), cudaMemcpyHostToDevice,
                              streams.producer),
              cudaSuccess);
    const auto actual = host_f32(nn::conv2d(input, weight, nullptr, params, nullptr, &taps));
    EXPECT_TRUE(all_close(actual, expected, kF16Rtol, kF16Atol));
    ASSERT_EQ(cudaStreamSynchronize(streams.producer), cudaSuccess);
}

TEST_F(NnOpsTest, GemmOddShapesFp32AndFp16) {
    const int shapes[][3] = {{17, 19, 13}, {1, 8, 3}, {64, 64, 32}, {137, 65, 17}};
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (const auto& mnk : shapes) {
        const int m = mnk[0], n = mnk[1], k = mnk[2];
        std::vector<float> a(m * k), b(n * k), bias(n);
        for (auto& v : a) {
            v = dist(rng);
        }
        for (auto& v : b) {
            v = dist(rng);
        }
        for (auto& v : bias) {
            v = dist(rng);
        }
        const auto ref = cpu_gemm(a, b, m, n, k, true, bias.data(), 0);
        for (const auto dtype : {lfs::core::DataType::Float32, lfs::core::DataType::Float16}) {
            auto A = upload(a, {static_cast<std::size_t>(m), static_cast<std::size_t>(k)}, dtype);
            auto B = upload(b, {static_cast<std::size_t>(n), static_cast<std::size_t>(k)}, dtype);
            auto Bs = upload(bias, {static_cast<std::size_t>(n)}, dtype);
            auto C = lfs::core::nn::gemm(A, B, false, true, &Bs, lfs::core::nn::Activation::None);
            const float rtol = dtype == lfs::core::DataType::Float16 ? kF16Rtol : kF32Rtol;
            const float atol = dtype == lfs::core::DataType::Float16 ? kF16Atol : kF32Atol;
            EXPECT_TRUE(all_close(host_f32(C), ref, rtol, atol)) << "m=" << m << " n=" << n << " k=" << k;
        }
    }
}

TEST_F(NnOpsTest, GemmNnAndReluEpilogue) {
    const int m = 21, n = 18, k = 11;
    std::vector<float> a(m * k, 0.25f), b(k * n);
    for (int i = 0; i < k * n; ++i) {
        b[i] = (i % 7) * 0.05f - 0.1f;
    }
    const auto ref = cpu_gemm(a, b, m, n, k, false, nullptr, 1);
    auto A = upload(a, {static_cast<std::size_t>(m), static_cast<std::size_t>(k)},
                    lfs::core::DataType::Float32);
    auto B = upload(b, {static_cast<std::size_t>(k), static_cast<std::size_t>(n)},
                    lfs::core::DataType::Float32);
    auto C = lfs::core::nn::gemm(A, B, false, false, nullptr, lfs::core::nn::Activation::Relu);
    EXPECT_TRUE(all_close(host_f32(C), ref, kF32Rtol, kF32Atol));
}

TEST_F(NnOpsTest, LinearMatchesGemmNT) {
    std::vector<float> x(8 * 5), w(3 * 5), bias(3, 0.1f);
    std::iota(x.begin(), x.end(), 0.0f);
    std::iota(w.begin(), w.end(), -2.0f);
    auto X = upload(x, {8, 5}, lfs::core::DataType::Float32);
    auto W = upload(w, {3, 5}, lfs::core::DataType::Float32);
    auto B = upload(bias, {3}, lfs::core::DataType::Float32);
    auto y = lfs::core::nn::linear(X, W, &B, lfs::core::nn::Activation::None);
    const auto ref = cpu_gemm(x, w, 8, 3, 5, true, bias.data(), 0);
    EXPECT_TRUE(all_close(host_f32(y), ref, kF32Rtol, kF32Atol));
}

TEST_F(NnOpsTest, GemmAlignedNtResidualScaleGelu) {
    const int shapes[][3] = {
        {128, 112, 112},
        {256, 336, 112},
        {192, 128, 64},
        {1370, 768, 768},
        {160, 80, 48}};
    std::mt19937 rng(2);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    for (const auto& mnk : shapes) {
        const int m = mnk[0], n = mnk[1], k = mnk[2];
        std::vector<float> a(static_cast<std::size_t>(m) * k);
        std::vector<float> b(static_cast<std::size_t>(n) * k);
        std::vector<float> bias(static_cast<std::size_t>(n));
        std::vector<float> scale(static_cast<std::size_t>(n));
        std::vector<float> residual(static_cast<std::size_t>(m) * n);
        for (auto& v : a) {
            v = dist(rng);
        }
        for (auto& v : b) {
            v = dist(rng);
        }
        for (auto& v : bias) {
            v = dist(rng);
        }
        for (auto& v : scale) {
            v = 0.75f + dist(rng);
        }
        for (auto& v : residual) {
            v = dist(rng);
        }
        auto ref = cpu_gemm(a, b, m, n, k, true, bias.data(), 3);
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                const int idx = i * n + j;
                ref[static_cast<std::size_t>(idx)] =
                    ref[static_cast<std::size_t>(idx)] * scale[static_cast<std::size_t>(j)] +
                    residual[static_cast<std::size_t>(idx)];
            }
        }
        auto A = upload(a, {static_cast<std::size_t>(m), static_cast<std::size_t>(k)},
                        lfs::core::DataType::Float16);
        auto B = upload(b, {static_cast<std::size_t>(n), static_cast<std::size_t>(k)},
                        lfs::core::DataType::Float16);
        auto Bs = upload(bias, {static_cast<std::size_t>(n)}, lfs::core::DataType::Float16);
        auto Sc = upload(scale, {static_cast<std::size_t>(n)}, lfs::core::DataType::Float16);
        auto R = upload(residual, {static_cast<std::size_t>(m), static_cast<std::size_t>(n)},
                        lfs::core::DataType::Float16);
        auto C = lfs::core::nn::gemm(A, B, false, true, &Bs, lfs::core::nn::Activation::GeluErf, &R,
                                     &Sc);
        EXPECT_TRUE(all_close(host_f32(C), ref, kF16Rtol, kF16Atol))
            << "m=" << m << " n=" << n << " k=" << k;
    }
}

TEST_F(NnOpsTest, LinearResidualMatchesAdd) {
    const int m = 192, n = 112, k = 112;
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> x(static_cast<std::size_t>(m) * k);
    std::vector<float> w(static_cast<std::size_t>(n) * k);
    std::vector<float> bias(static_cast<std::size_t>(n));
    std::vector<float> residual(static_cast<std::size_t>(m) * n);
    for (auto& v : x) {
        v = dist(rng);
    }
    for (auto& v : w) {
        v = dist(rng);
    }
    for (auto& v : bias) {
        v = dist(rng);
    }
    for (auto& v : residual) {
        v = dist(rng);
    }
    for (const auto dtype : {lfs::core::DataType::Float32, lfs::core::DataType::Float16}) {
        auto X = upload(x, {2, 96, static_cast<std::size_t>(k)}, dtype);
        auto W = upload(w, {static_cast<std::size_t>(n), static_cast<std::size_t>(k)}, dtype);
        auto B = upload(bias, {static_cast<std::size_t>(n)}, dtype);
        auto R = upload(residual, {2, 96, static_cast<std::size_t>(n)}, dtype);
        auto fused = lfs::core::nn::linear(X, W, &B, lfs::core::nn::Activation::None, &R);
        auto composed = lfs::core::nn::linear(X, W, &B, lfs::core::nn::Activation::None).add(R);
        const float rtol = dtype == lfs::core::DataType::Float16 ? kF16Rtol : kF32Rtol;
        const float atol = dtype == lfs::core::DataType::Float16 ? kF16Atol : kF32Atol;
        EXPECT_TRUE(all_close(host_f32(fused), host_f32(composed), rtol, atol));
    }
}

// LayerNorm reduces the sum and the sum of squares through shared memory. A
// single buffer for both needs a barrier between reading the block sum and
// refilling it; without one a fast warp overwrites the sum while a slow warp is
// still reading it, and roughly one launch in a few hundred comes out wrong.
// Softmax reduces the row max and the row sum through shared memory and has the
// same buffer-reuse hazard as LayerNorm.
TEST_F(NnOpsTest, SoftmaxIsBitwiseRepeatable) {
    const int rows = 1029;
    const int cols = 1024;
    std::vector<float> x(static_cast<std::size_t>(rows) * cols);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = std::sin(0.41f * static_cast<float>(i)) * 6.0f;
    }
    auto X = upload(x, {static_cast<std::size_t>(rows), static_cast<std::size_t>(cols)},
                    lfs::core::DataType::Float32);
    const auto reference = host_f32(lfs::core::nn::softmax(X));
    int differing = 0;
    for (int run = 0; run < 200; ++run) {
        const auto got = host_f32(lfs::core::nn::softmax(X));
        ASSERT_EQ(got.size(), reference.size());
        for (std::size_t i = 0; i < got.size(); ++i) {
            if (got[i] != reference[i]) {
                ++differing;
                break;
            }
        }
    }
    EXPECT_EQ(differing, 0) << "softmax gave a different answer on " << differing
                            << " of 200 launches with identical input";
}

TEST_F(NnOpsTest, LayerNormIsBitwiseRepeatable) {
    const int rows = 1029;
    const int cols = 1024;
    std::vector<float> x(static_cast<std::size_t>(rows) * cols);
    std::vector<float> w(cols);
    std::vector<float> b(cols);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = std::sin(0.37f * static_cast<float>(i)) * 3.0f;
    }
    for (int c = 0; c < cols; ++c) {
        w[c] = 1.0f + 0.001f * static_cast<float>(c);
        b[c] = -0.25f + 0.002f * static_cast<float>(c);
    }
    auto X = upload(x, {static_cast<std::size_t>(rows), static_cast<std::size_t>(cols)},
                    lfs::core::DataType::Float16);
    auto W = upload(w, {static_cast<std::size_t>(cols)}, lfs::core::DataType::Float16);
    auto B = upload(b, {static_cast<std::size_t>(cols)}, lfs::core::DataType::Float16);

    const auto reference = host_f32(lfs::core::nn::layer_norm(X, W, B, 1e-5f));
    int differing = 0;
    for (int run = 0; run < 300; ++run) {
        const auto got = host_f32(lfs::core::nn::layer_norm(X, W, B, 1e-5f));
        ASSERT_EQ(got.size(), reference.size());
        for (std::size_t i = 0; i < got.size(); ++i) {
            if (got[i] != reference[i]) {
                ++differing;
                break;
            }
        }
    }
    EXPECT_EQ(differing, 0) << "layer_norm gave a different answer on " << differing
                            << " of 300 launches with identical input";
}

TEST_F(NnOpsTest, LayerNormAndRmsNorm) {
    const int rows = 6, cols = 17;
    std::vector<float> x(rows * cols), w(cols, 1.2f), b(cols, -0.3f);
    for (int i = 0; i < rows * cols; ++i) {
        x[i] = std::sin(0.1f * i);
    }
    auto X = upload(x, {static_cast<std::size_t>(rows), static_cast<std::size_t>(cols)},
                    lfs::core::DataType::Float32);
    auto W = upload(w, {static_cast<std::size_t>(cols)}, lfs::core::DataType::Float32);
    auto B = upload(b, {static_cast<std::size_t>(cols)}, lfs::core::DataType::Float32);
    auto y = lfs::core::nn::layer_norm(X, W, B, 1e-5f);
    EXPECT_TRUE(all_close(host_f32(y), cpu_layer_norm(x, w, b, rows, cols, 1e-5f), kF32Rtol, kF32Atol));

    std::vector<float> rms_ref(x.size());
    for (int r = 0; r < rows; ++r) {
        float ss = 0.0f;
        for (int c = 0; c < cols; ++c) {
            ss += x[r * cols + c] * x[r * cols + c];
        }
        const float inv = 1.0f / std::sqrt(ss / cols + 1e-6f);
        for (int c = 0; c < cols; ++c) {
            rms_ref[r * cols + c] = x[r * cols + c] * inv * w[c];
        }
    }
    auto yr = lfs::core::nn::rms_norm(X, W, 1e-6f);
    EXPECT_TRUE(all_close(host_f32(yr), rms_ref, kF32Rtol, kF32Atol));
}

// Rows span several warps, so every warp must normalise with the block-wide mean; under compute-sanitizer racecheck
// this fails when the reduction scratch is reused before all warps have read the mean.
TEST_F(NnOpsTest, LayerNormAcrossWarpsMatchesReference) {
    const int rows = 257;
    for (const int cols : {112, 224, 448, 896}) {
        SCOPED_TRACE(cols);
        std::vector<float> x(static_cast<std::size_t>(rows) * cols), w(cols), b(cols);
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] = std::sin(0.13f * i) + 0.3f * std::cos(0.23f * i);
        }
        for (int c = 0; c < cols; ++c) {
            w[c] = 0.7f + 0.001f * c;
            b[c] = 0.03f * std::sin(0.1f * c);
        }
        const auto expected = cpu_layer_norm(x, w, b, rows, cols, 1e-6f);
        for (const auto dtype : {lfs::core::DataType::Float32, lfs::core::DataType::Float16}) {
            auto X = upload(x, {static_cast<std::size_t>(rows), static_cast<std::size_t>(cols)}, dtype);
            auto W = upload(w, {static_cast<std::size_t>(cols)}, dtype);
            auto B = upload(b, {static_cast<std::size_t>(cols)}, dtype);
            auto y = lfs::core::nn::layer_norm(X, W, B, 1e-6f);
            const bool half = dtype == lfs::core::DataType::Float16;
            EXPECT_TRUE(all_close(host_f32(y), expected, half ? kF16Rtol : kF32Rtol, half ? kF16Atol : kF32Atol));
        }
    }
}

TEST_F(NnOpsTest, SoftmaxLastDim) {
    std::vector<float> x = {1.0f, 2.0f, 3.0f, -1.0f, 0.0f, 5.0f};
    auto X = upload(x, {2, 3}, lfs::core::DataType::Float32);
    auto y = lfs::core::nn::softmax(X);
    EXPECT_TRUE(all_close(host_f32(y), cpu_softmax(x, 2, 3), kF32Rtol, kF32Atol));
}

TEST_F(NnOpsTest, AttentionWmmaTileParity) {
    const int b = 1, h = 1, n = 17, d = 64;
    std::vector<float> q(b * h * n * d), k(q.size()), v(q.size());
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    for (auto& val : q) {
        val = dist(rng);
    }
    for (auto& val : k) {
        val = dist(rng);
    }
    for (auto& val : v) {
        val = dist(rng);
    }
    const auto ref = cpu_attention(q, k, v, b, h, n, d);
    auto shape = std::vector<std::size_t>{1, 1, static_cast<std::size_t>(n),
                                          static_cast<std::size_t>(d)};
    auto Q = upload(q, shape, lfs::core::DataType::Float16);
    auto K = upload(k, shape, lfs::core::DataType::Float16);
    auto V = upload(v, shape, lfs::core::DataType::Float16);
    auto O = lfs::core::nn::attention(Q, K, V);
    EXPECT_TRUE(all_close(host_f32(O), ref, kF16Rtol, kF16Atol));
}

TEST_F(NnOpsTest, AttentionD56RectangularParity) {
    std::mt19937 rng(23);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    const auto run = [&](int b, int h, int n_q, int n_k, int d) {
        std::vector<float> q(static_cast<std::size_t>(b) * h * n_q * d);
        std::vector<float> k(static_cast<std::size_t>(b) * h * n_k * d);
        std::vector<float> v(k.size());
        for (auto& val : q) {
            val = dist(rng);
        }
        for (auto& val : k) {
            val = dist(rng);
        }
        for (auto& val : v) {
            val = dist(rng);
        }
        const auto ref = cpu_attention(q, k, v, b, h, n_q, n_k, d);
        auto q_shape = std::vector<std::size_t>{static_cast<std::size_t>(b),
                                                static_cast<std::size_t>(h),
                                                static_cast<std::size_t>(n_q),
                                                static_cast<std::size_t>(d)};
        auto kv_shape = std::vector<std::size_t>{static_cast<std::size_t>(b),
                                                 static_cast<std::size_t>(h),
                                                 static_cast<std::size_t>(n_k),
                                                 static_cast<std::size_t>(d)};
        auto Q = upload(q, q_shape, lfs::core::DataType::Float16);
        auto K = upload(k, kv_shape, lfs::core::DataType::Float16);
        auto V = upload(v, kv_shape, lfs::core::DataType::Float16);
        auto O = lfs::core::nn::attention(Q, K, V);
        EXPECT_TRUE(all_close(host_f32(O), ref, kF16Rtol, kF16Atol))
            << "b=" << b << " h=" << h << " n_q=" << n_q << " n_k=" << n_k << " d=" << d;
    };
    run(1, 1, 17, 17, 56);
    run(1, 2, 49, 196, 56);
    run(2, 8, 12, 40, 56);
    run(1, 8, 128, 128, 56);
    run(1, 1, 64, 64, 32);
}

// Head dimensions wider than the key tile take the WMMA path with a
// probability-weighted-value stride that differs from the score stride. Getting
// that stride wrong overruns shared memory and silently corrupts the output.
TEST_F(NnOpsTest, AttentionWideHeadDimParity) {
    std::mt19937 rng(37);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    const auto run = [&](int b, int h, int n_q, int n_k, int d) {
        std::vector<float> q(static_cast<std::size_t>(b) * h * n_q * d);
        std::vector<float> k(static_cast<std::size_t>(b) * h * n_k * d);
        std::vector<float> v(k.size());
        for (auto& val : q) {
            val = dist(rng);
        }
        for (auto& val : k) {
            val = dist(rng);
        }
        for (auto& val : v) {
            val = dist(rng);
        }
        const auto ref = cpu_attention(q, k, v, b, h, n_q, n_k, d);
        auto q_shape = std::vector<std::size_t>{
            static_cast<std::size_t>(b), static_cast<std::size_t>(h),
            static_cast<std::size_t>(n_q), static_cast<std::size_t>(d)};
        auto kv_shape = std::vector<std::size_t>{
            static_cast<std::size_t>(b), static_cast<std::size_t>(h),
            static_cast<std::size_t>(n_k), static_cast<std::size_t>(d)};
        auto Q = upload(q, q_shape, lfs::core::DataType::Float16);
        auto K = upload(k, kv_shape, lfs::core::DataType::Float16);
        auto V = upload(v, kv_shape, lfs::core::DataType::Float16);
        auto O = lfs::core::nn::attention(Q, K, V);
        EXPECT_TRUE(all_close(host_f32(O), ref, kF16Rtol, kF16Atol))
            << "b=" << b << " h=" << h << " n_q=" << n_q << " n_k=" << n_k << " d=" << d;
    };
    // The RoMa v1 coarse decoder: 1024 channels over 8 heads.
    run(1, 8, 128, 128, 128);
    run(1, 1, 65, 65, 128);
    run(1, 2, 33, 97, 96);
    run(2, 4, 64, 64, 80);
}

TEST_F(NnOpsTest, AttentionVsExplicitSoftmax) {
    const int b = 1, h = 2, n = 9, d = 8;
    std::vector<float> q(b * h * n * d), k(q.size()), v(q.size());
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    for (auto& val : q) {
        val = dist(rng);
    }
    for (auto& val : k) {
        val = dist(rng);
    }
    for (auto& val : v) {
        val = dist(rng);
    }
    const auto ref = cpu_attention(q, k, v, b, h, n, d);
    auto shape = std::vector<std::size_t>{static_cast<std::size_t>(b), static_cast<std::size_t>(h),
                                          static_cast<std::size_t>(n), static_cast<std::size_t>(d)};
    for (const auto dtype : {lfs::core::DataType::Float32, lfs::core::DataType::Float16}) {
        auto Q = upload(q, shape, dtype);
        auto K = upload(k, shape, dtype);
        auto V = upload(v, shape, dtype);
        auto O = lfs::core::nn::attention(Q, K, V);
        const float rtol = dtype == lfs::core::DataType::Float16 ? kF16Rtol : 2e-4f;
        const float atol = dtype == lfs::core::DataType::Float16 ? kF16Atol : 2e-4f;
        EXPECT_TRUE(all_close(host_f32(O), ref, rtol, atol));
    }
}

TEST_F(NnOpsTest, WindowedAttentionMatchesPerWindow) {
    const int b = 1, h = 1, n = 10, d = 4, win = 4;
    std::vector<float> q(b * h * n * d);
    for (int i = 0; i < static_cast<int>(q.size()); ++i) {
        q[i] = 0.05f * (i - 7);
    }
    auto shape = std::vector<std::size_t>{1, 1, static_cast<std::size_t>(n), static_cast<std::size_t>(d)};
    auto Q = upload(q, shape, lfs::core::DataType::Float32);
    auto Qw = lfs::core::nn::window_partition(Q, win);
    auto Ow = lfs::core::nn::attention(Qw, Qw, Qw);
    auto O = lfs::core::nn::window_unpartition(Ow, win, n);
    const int n_win = (n + win - 1) / win;
    std::vector<float> ref(q.size(), 0.0f);
    for (int w = 0; w < n_win; ++w) {
        const int start = w * win;
        const int len = std::min(win, n - start);
        std::vector<float> qw(static_cast<std::size_t>(win) * d, 0.0f);
        for (int i = 0; i < len; ++i) {
            for (int t = 0; t < d; ++t) {
                qw[i * d + t] = q[(start + i) * d + t];
            }
        }
        auto local = cpu_attention(qw, qw, qw, 1, 1, win, d);
        for (int i = 0; i < len; ++i) {
            for (int t = 0; t < d; ++t) {
                ref[(start + i) * d + t] = local[i * d + t];
            }
        }
    }
    EXPECT_TRUE(all_close(host_f32(O), ref, 2e-4f, 2e-4f));
}

TEST_F(NnOpsTest, Conv2dMatchesSevenLoop) {
    const int n = 1, cin = 4, h = 9, w = 11, cout = 6, kh = 3, kw = 3;
    std::vector<float> in(n * cin * h * w), wt(cout * (cin / 2) * kh * kw), bias(cout);
    for (int i = 0; i < static_cast<int>(in.size()); ++i) {
        in[i] = std::sin(0.07f * i);
    }
    for (int i = 0; i < static_cast<int>(wt.size()); ++i) {
        wt[i] = std::cos(0.03f * i) * 0.2f;
    }
    for (int i = 0; i < cout; ++i) {
        bias[i] = 0.01f * i;
    }
    lfs::core::nn::Conv2dParams p;
    p.stride_h = 2;
    p.stride_w = 1;
    p.pad_h = 1;
    p.pad_w = 2;
    p.dilation_h = 1;
    p.dilation_w = 2;
    p.groups = 2;
    const auto ref = cpu_conv2d(in, wt, &bias, n, cin, h, w, cout, kh, kw, p.stride_h, p.stride_w,
                                p.pad_h, p.pad_w, p.dilation_h, p.dilation_w, p.groups);
    auto In = upload(in, {1, 4, 9, 11}, lfs::core::DataType::Float32);
    auto W = upload(wt, {6, 2, 3, 3}, lfs::core::DataType::Float32);
    auto B = upload(bias, {6}, lfs::core::DataType::Float32);
    auto Out = lfs::core::nn::conv2d(In, W, &B, p);
    EXPECT_TRUE(all_close(host_f32(Out), ref, 2e-5f, 2e-5f));

    lfs::core::nn::Conv2dParams p1;
    p1.stride_h = 1;
    p1.stride_w = 1;
    p1.pad_h = 1;
    p1.pad_w = 1;
    std::vector<float> w1(cout * cin * kh * kw);
    for (int i = 0; i < static_cast<int>(w1.size()); ++i) {
        w1[i] = std::cos(0.03f * i) * 0.2f;
    }
    const auto ref1 = cpu_conv2d(in, w1, &bias, n, cin, h, w, cout, kh, kw, 1, 1, 1, 1, 1, 1, 1);
    auto W1 = upload(w1, {6, 4, 3, 3}, lfs::core::DataType::Float32);
    auto Out1 = lfs::core::nn::conv2d(In, W1, &B, p1);
    EXPECT_TRUE(all_close(host_f32(Out1), ref1, 2e-5f, 2e-5f));
}

TEST_F(NnOpsTest, Conv2dDirect1x1And3x3) {
    const int n = 1, cin = 4, h = 7, w = 9, cout = 5;
    std::vector<float> in(n * cin * h * w), w1(cout * cin), b(cout);
    std::vector<float> w3(cout * cin * 9);
    for (int i = 0; i < static_cast<int>(in.size()); ++i) {
        in[i] = std::sin(0.11f * i);
    }
    for (int i = 0; i < static_cast<int>(w1.size()); ++i) {
        w1[i] = std::cos(0.07f * i) * 0.15f;
    }
    for (int i = 0; i < static_cast<int>(w3.size()); ++i) {
        w3[i] = std::cos(0.05f * i) * 0.12f;
    }
    for (int i = 0; i < cout; ++i) {
        b[i] = 0.02f * i;
    }
    const auto ref1 = cpu_conv2d(in, w1, &b, n, cin, h, w, cout, 1, 1, 1, 1, 0, 0, 1, 1, 1);
    const auto ref3 = cpu_conv2d(in, w3, &b, n, cin, h, w, cout, 3, 3, 1, 1, 1, 1, 1, 1, 1);
    for (const auto dtype : {lfs::core::DataType::Float32, lfs::core::DataType::Float16}) {
        auto In = upload(in, {1, 4, 7, 9}, dtype);
        auto W1 = upload(w1, {5, 4, 1, 1}, dtype);
        auto W3 = upload(w3, {5, 4, 3, 3}, dtype);
        auto B = upload(b, {5}, dtype);
        lfs::core::nn::Conv2dParams p1;
        auto Out1 = lfs::core::nn::conv2d(In, W1, &B, p1);
        const float rtol = dtype == lfs::core::DataType::Float16 ? kF16Rtol : 2e-5f;
        const float atol = dtype == lfs::core::DataType::Float16 ? kF16Atol : 2e-5f;
        EXPECT_TRUE(all_close(host_f32(Out1), ref1, rtol, atol)) << "1x1 " << static_cast<int>(dtype);
        lfs::core::nn::Conv2dParams p3;
        p3.pad_h = 1;
        p3.pad_w = 1;
        auto Out3 = lfs::core::nn::conv2d(In, W3, &B, p3);
        EXPECT_TRUE(all_close(host_f32(Out3), ref3, rtol, atol)) << "3x3 " << static_cast<int>(dtype);
        p3.pad_mode = lfs::core::nn::ConvPadMode::Replicate;
        auto OutR = lfs::core::nn::conv2d(In, W3, &B, p3);
        EXPECT_EQ(OutR.shape()[2], 7u);
        EXPECT_EQ(OutR.shape()[3], 9u);
    }
}

TEST_F(NnOpsTest, Conv2dFp16Large3x3MatchesRef) {
    const int n = 1, cin = 32, h = 16, w = 20, cout = 64;
    std::vector<float> in(n * cin * h * w), wt(cout * cin * 9), bias(cout);
    for (int i = 0; i < static_cast<int>(in.size()); ++i) {
        in[i] = std::sin(0.013f * i);
    }
    for (int i = 0; i < static_cast<int>(wt.size()); ++i) {
        wt[i] = std::cos(0.017f * i) * 0.08f;
    }
    for (int i = 0; i < cout; ++i) {
        bias[i] = 0.01f * static_cast<float>(i);
    }
    const auto refz = cpu_conv2d(in, wt, &bias, n, cin, h, w, cout, 3, 3, 1, 1, 1, 1, 1, 1, 1);
    auto In = upload(in, {1, 32, 16, 20}, lfs::core::DataType::Float16);
    auto W = upload(wt, {64, 32, 3, 3}, lfs::core::DataType::Float16);
    auto B = upload(bias, {64}, lfs::core::DataType::Float16);
    lfs::core::nn::Conv2dParams p;
    p.pad_h = 1;
    p.pad_w = 1;
    auto OutZ = lfs::core::nn::conv2d(In, W, &B, p);
    EXPECT_TRUE(all_close(host_f32(OutZ), refz, kF16Rtol, kF16Atol));
    p.pad_mode = lfs::core::nn::ConvPadMode::Replicate;
    const auto refr = cpu_conv2d(in, wt, &bias, n, cin, h, w, cout, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1);
    auto OutR = lfs::core::nn::conv2d(In, W, &B, p);
    EXPECT_TRUE(all_close(host_f32(OutR), refr, kF16Rtol, kF16Atol)) << "3x3 replicate";
}

// Fails when a convolution over a large photo cannot launch or misses pixels: the output tiles used to sit in
// grid.y, whose 65,535 blocks of 64 pixels end at 4.2 MP, and a 1x1 convolution runs as a GEMM over the same pixels.
// A committed photo crop is enlarged past that limit; rows on both sides of it are checked against direct sums.
TEST_F(NnOpsTest, ConvolutionsCoverPhotosAboveFourMegapixels) {
    auto [data, crop_width, crop_height, channels] =
        lfs::core::load_image(std::filesystem::path(project_root()) / "tests/data/nn/lpips_crop_a.png");
    ASSERT_TRUE(data != nullptr && channels == 3);
    constexpr int width = 2400, height = 2400;
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    ASSERT_GT(pixels, std::size_t{65535} * 64);
    constexpr int cin = 8, cout = 8;
    std::vector<float> in(cin * pixels);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t source =
                static_cast<std::size_t>(y * crop_height / height) * crop_width + x * crop_width / width;
            for (int c = 0; c < cin; ++c) {
                in[c * pixels + static_cast<std::size_t>(y) * width + x] =
                    static_cast<float>(data[3 * source + c % 3]) / 255.0f * (c < 3 ? 1.0f : -0.5f);
            }
        }
    }
    lfs::core::free_image(data);
    std::vector<float> w3(cout * cin * 9), w1(cout * cin), bias(cout);
    for (int i = 0; i < static_cast<int>(w3.size()); ++i) {
        w3[i] = std::cos(0.05f * i) * 0.1f;
    }
    for (int i = 0; i < static_cast<int>(w1.size()); ++i) {
        w1[i] = std::cos(0.07f * i) * 0.2f;
    }
    for (int i = 0; i < cout; ++i) {
        bias[i] = 0.01f * i;
    }
    const auto direct_row = [&](const std::vector<float>& weights, const int k, const int row) {
        std::vector<float> out(static_cast<std::size_t>(cout) * width);
        const int r = k / 2;
        for (int o = 0; o < cout; ++o) {
            for (int x = 0; x < width; ++x) {
                double sum = bias[o];
                for (int c = 0; c < cin; ++c) {
                    for (int dy = 0; dy < k; ++dy) {
                        for (int dx = 0; dx < k; ++dx) {
                            const int y = row + dy - r, xx = x + dx - r;
                            if (y < 0 || y >= height || xx < 0 || xx >= width) {
                                continue;
                            }
                            sum += static_cast<double>(weights[((o * cin + c) * k + dy) * k + dx]) *
                                   in[c * pixels + static_cast<std::size_t>(y) * width + xx];
                        }
                    }
                }
                out[static_cast<std::size_t>(o) * width + x] = static_cast<float>(sum);
            }
        }
        return out;
    };
    const auto shape = std::vector<std::size_t>{1, cin, static_cast<std::size_t>(height), static_cast<std::size_t>(width)};
    for (const auto dtype : {lfs::core::DataType::Float32, lfs::core::DataType::Float16}) {
        auto In = upload(in, shape, dtype);
        auto B = upload(bias, {cout}, dtype);
        lfs::core::nn::Conv2dParams p3;
        p3.pad_h = 1;
        p3.pad_w = 1;
        const auto Out3 = lfs::core::nn::conv2d(In, upload(w3, {cout, cin, 3, 3}, dtype), &B, p3);
        const auto Out1 = lfs::core::nn::conv2d(In, upload(w1, {cout, cin, 1, 1}, dtype), &B, lfs::core::nn::Conv2dParams{});
        const float rtol = dtype == lfs::core::DataType::Float16 ? kF16Rtol : 2e-5f;
        const float atol = dtype == lfs::core::DataType::Float16 ? kF16Atol : 2e-5f;
        for (const int row : {0, height / 2, height - 1}) {
            EXPECT_TRUE(all_close(host_f32(Out3.slice(2, row, row + 1)), direct_row(w3, 3, row), rtol, atol))
                << "3x3 row " << row << " dtype " << static_cast<int>(dtype);
            EXPECT_TRUE(all_close(host_f32(Out1.slice(2, row, row + 1)), direct_row(w1, 1, row), rtol, atol))
                << "1x1 row " << row << " dtype " << static_cast<int>(dtype);
        }
    }
}

TEST_F(NnOpsTest, Fp32PointwiseConvolutionCoversPhotosAboveEightMegapixels) {
    RecordProperty("catches", "Pixel tiles of the tiled fp32 GEMM in grid.y fail to launch above 65535 tiles");
    auto [data, crop_width, crop_height, channels] =
        lfs::core::load_image(std::filesystem::path(project_root()) / "tests/data/nn/lpips_crop_a.png");
    ASSERT_TRUE(data != nullptr && channels == 3);
    constexpr int width = 2900, height = 2900;
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    ASSERT_GT(pixels, std::size_t{65535} * 128);
    constexpr int cin = 8, cout = 8;
    std::vector<float> in(cin * pixels);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t source =
                static_cast<std::size_t>(y * crop_height / height) * crop_width + x * crop_width / width;
            for (int c = 0; c < cin; ++c) {
                in[c * pixels + static_cast<std::size_t>(y) * width + x] =
                    static_cast<float>(data[3 * source + c % 3]) / 255.0f * (c < 3 ? 1.0f : -0.5f);
            }
        }
    }
    lfs::core::free_image(data);
    std::vector<float> weights(cout * cin), bias(cout);
    for (int i = 0; i < static_cast<int>(weights.size()); ++i) {
        weights[i] = std::cos(0.07f * i) * 0.2f;
    }
    for (int i = 0; i < cout; ++i) {
        bias[i] = 0.01f * i;
    }
    constexpr auto dtype = lfs::core::DataType::Float32;
    const auto B = upload(bias, {cout}, dtype);
    const auto Out = lfs::core::nn::conv2d(
        upload(in, {1, cin, static_cast<std::size_t>(height), static_cast<std::size_t>(width)}, dtype),
        upload(weights, {cout, cin, 1, 1}, dtype), &B, lfs::core::nn::Conv2dParams{});
    for (const int row : {0, height / 2, height - 1}) {
        std::vector<float> expected(static_cast<std::size_t>(cout) * width);
        for (int o = 0; o < cout; ++o) {
            for (int x = 0; x < width; ++x) {
                double sum = bias[o];
                for (int c = 0; c < cin; ++c) {
                    sum += static_cast<double>(weights[o * cin + c]) *
                           in[c * pixels + static_cast<std::size_t>(row) * width + x];
                }
                expected[static_cast<std::size_t>(o) * width + x] = static_cast<float>(sum);
            }
        }
        EXPECT_TRUE(all_close(host_f32(Out.slice(2, row, row + 1)), expected, 2e-5f, 2e-5f)) << "row " << row;
    }
}

TEST_F(NnOpsTest, SplitQkvWindow2dMatchesComposed) {
    const int b = 1, h = 16, w = 16, heads = 2, d = 8, ws = 8;
    std::vector<float> qkv(static_cast<std::size_t>(b) * h * w * 3 * heads * d);
    for (int i = 0; i < static_cast<int>(qkv.size()); ++i) {
        qkv[static_cast<std::size_t>(i)] = 0.01f * (i - 40);
    }
    for (const auto dtype : {lfs::core::DataType::Float32, lfs::core::DataType::Float16}) {
        auto QKV = upload(qkv,
                          {static_cast<std::size_t>(b), static_cast<std::size_t>(h),
                           static_cast<std::size_t>(w), static_cast<std::size_t>(3 * heads * d)},
                          dtype);
        auto part = lfs::core::nn::window_partition_2d(QKV, ws);
        auto packed = part.windows.reshape(lfs::core::TensorShape(std::vector<std::size_t>{
            part.windows.shape()[0],
            part.windows.shape()[1] * part.windows.shape()[2],
            part.windows.shape()[3]}));
        auto ref = lfs::core::nn::split_qkv(packed, heads);
        auto got = lfs::core::nn::split_qkv_window_2d(QKV, heads, ws);
        const float rtol = dtype == lfs::core::DataType::Float16 ? kF16Rtol : kF32Rtol;
        const float atol = dtype == lfs::core::DataType::Float16 ? kF16Atol : kF32Atol;
        EXPECT_TRUE(all_close(host_f32(got[0]), host_f32(ref[0]), rtol, atol)) << "Q";
        EXPECT_TRUE(all_close(host_f32(got[1]), host_f32(ref[1]), rtol, atol)) << "K";
        EXPECT_TRUE(all_close(host_f32(got[2]), host_f32(ref[2]), rtol, atol)) << "V";
    }

    const int hp = 14, wp = 14;
    std::vector<float> qkvp(static_cast<std::size_t>(b) * hp * wp * 3 * heads * d);
    for (int i = 0; i < static_cast<int>(qkvp.size()); ++i) {
        qkvp[static_cast<std::size_t>(i)] = 0.02f * (i - 9);
    }
    auto QKVp = upload(qkvp,
                       {1, static_cast<std::size_t>(hp), static_cast<std::size_t>(wp),
                        static_cast<std::size_t>(3 * heads * d)},
                       lfs::core::DataType::Float16);
    auto partp = lfs::core::nn::window_partition_2d(QKVp, ws);
    auto packedp = partp.windows.reshape(lfs::core::TensorShape(std::vector<std::size_t>{
        partp.windows.shape()[0], partp.windows.shape()[1] * partp.windows.shape()[2],
        partp.windows.shape()[3]}));
    auto refp = lfs::core::nn::split_qkv(packedp, heads);
    auto gotp = lfs::core::nn::split_qkv_window_2d(QKVp, heads, ws);
    EXPECT_TRUE(all_close(host_f32(gotp[0]), host_f32(refp[0]), kF16Rtol, kF16Atol)) << "Q pad";
}

TEST_F(NnOpsTest, MergeHeadsUnwindow2dMatchesComposed) {
    const int b = 1, h = 16, w = 16, heads = 2, d = 8, ws = 8;
    const int nwin = (h / ws) * (w / ws);
    const int seq = ws * ws;
    std::vector<float> ctx(static_cast<std::size_t>(b) * nwin * heads * seq * d);
    for (int i = 0; i < static_cast<int>(ctx.size()); ++i) {
        ctx[static_cast<std::size_t>(i)] = 0.015f * (i - 11);
    }
    auto Ctx = upload(ctx,
                      {static_cast<std::size_t>(b * nwin), static_cast<std::size_t>(heads),
                       static_cast<std::size_t>(seq), static_cast<std::size_t>(d)},
                      lfs::core::DataType::Float16);
    auto merged = lfs::core::nn::merge_heads(Ctx);
    auto spatial = merged.reshape(lfs::core::TensorShape(std::vector<std::size_t>{
        static_cast<std::size_t>(b * nwin), static_cast<std::size_t>(ws),
        static_cast<std::size_t>(ws), static_cast<std::size_t>(heads * d)}));
    auto ref = lfs::core::nn::window_unpartition_2d(spatial, ws, 0, 0, h, w);
    auto got = lfs::core::nn::merge_heads_unwindow_2d(Ctx, ws, h, w);
    EXPECT_TRUE(all_close(host_f32(got), host_f32(ref), kF16Rtol, kF16Atol));
}

TEST_F(NnOpsTest, MaxPoolHeads2dMatchesComposed) {
    const int b = 2, heads = 4, hh = 8, ww = 8, d = 8;
    std::vector<float> q(static_cast<std::size_t>(b) * heads * hh * ww * d);
    for (int i = 0; i < static_cast<int>(q.size()); ++i) {
        q[static_cast<std::size_t>(i)] = std::sin(0.03f * i);
    }
    auto Q = upload(q,
                    {static_cast<std::size_t>(b), static_cast<std::size_t>(heads),
                     static_cast<std::size_t>(hh * ww), static_cast<std::size_t>(d)},
                    lfs::core::DataType::Float16);
    auto qmap = Q.permute({0, 2, 1, 3})
                    .contiguous()
                    .reshape(lfs::core::TensorShape(std::vector<std::size_t>{
                        static_cast<std::size_t>(b), static_cast<std::size_t>(hh),
                        static_cast<std::size_t>(ww),
                        static_cast<std::size_t>(heads * d)}));
    auto nchw = qmap.permute({0, 3, 1, 2}).contiguous();
    auto pooled = lfs::core::nn::max_pool2d(nchw, 2, 2, 2, 2, 0, 0);
    auto bhwc = pooled.permute({0, 2, 3, 1}).contiguous();
    auto ref = bhwc
                   .reshape(lfs::core::TensorShape(std::vector<std::size_t>{
                       static_cast<std::size_t>(b), static_cast<std::size_t>((hh / 2) * (ww / 2)),
                       static_cast<std::size_t>(heads), static_cast<std::size_t>(d)}))
                   .permute({0, 2, 1, 3})
                   .contiguous();
    auto got = lfs::core::nn::max_pool_heads_2d(Q, hh, ww);
    EXPECT_TRUE(all_close(host_f32(got), host_f32(ref), kF16Rtol, kF16Atol));
}

TEST_F(NnOpsTest, MaxPool2dBhwcMatchesComposed) {
    const int b = 1, h = 8, w = 8, c = 16;
    std::vector<float> x(static_cast<std::size_t>(b) * h * w * c);
    for (int i = 0; i < static_cast<int>(x.size()); ++i) {
        x[static_cast<std::size_t>(i)] = std::cos(0.02f * i);
    }
    auto X = upload(x,
                    {static_cast<std::size_t>(b), static_cast<std::size_t>(h),
                     static_cast<std::size_t>(w), static_cast<std::size_t>(c)},
                    lfs::core::DataType::Float16);
    auto nchw = X.permute({0, 3, 1, 2}).contiguous();
    auto pooled = lfs::core::nn::max_pool2d(nchw, 2, 2, 2, 2, 0, 0);
    auto ref = pooled.permute({0, 2, 3, 1}).contiguous();
    auto got = lfs::core::nn::max_pool2d_bhwc(X);
    EXPECT_TRUE(all_close(host_f32(got), host_f32(ref), kF16Rtol, kF16Atol));
}

TEST_F(NnOpsTest, SplitQkvMergeHeadsAndResidual) {
    const int b = 1, s = 5, h = 2, d = 4;
    std::vector<float> qkv(b * s * 3 * h * d);
    for (int i = 0; i < static_cast<int>(qkv.size()); ++i) {
        qkv[i] = 0.01f * (i - 20);
    }
    auto QKV = upload(qkv, {1, 5, 3, 2, 4}, lfs::core::DataType::Float32);
    auto split = lfs::core::nn::split_qkv(QKV, h);
    auto merged = lfs::core::nn::merge_heads(split[0]);
    EXPECT_EQ(merged.shape()[0], 1u);
    EXPECT_EQ(merged.shape()[1], 5u);
    EXPECT_EQ(merged.shape()[2], 8u);
    std::vector<float> x(s * 8, 0.5f), hid(s * 8), gamma(8, 1.25f);
    for (int i = 0; i < static_cast<int>(hid.size()); ++i) {
        hid[i] = 0.1f * i;
    }
    auto X = upload(x, {5, 8}, lfs::core::DataType::Float32);
    auto H = upload(hid, {5, 8}, lfs::core::DataType::Float32);
    auto G = upload(gamma, {8}, lfs::core::DataType::Float32);
    auto Y = lfs::core::nn::residual_scale(X, H, G);
    std::vector<float> ref(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        ref[i] = x[i] + hid[i] * gamma[i % 8];
    }
    EXPECT_TRUE(all_close(host_f32(Y), ref, kF32Rtol, kF32Atol));
}

TEST_F(NnOpsTest, UvGridMatchesCpuFormula) {
    const int height = 3, width = 5;
    const float aspect = 1.5f;
    auto t = lfs::core::nn::uv_grid(height, width, aspect, lfs::core::DataType::Float32,
                                    lfs::core::Device::GPU, nullptr);
    const auto got = host_f32(t);
    const float span_x = aspect / std::sqrt(1.0f + aspect * aspect);
    const float span_y = 1.0f / std::sqrt(1.0f + aspect * aspect);
    const float u0 = -span_x * static_cast<float>(width - 1) / static_cast<float>(width);
    const float u1 = span_x * static_cast<float>(width - 1) / static_cast<float>(width);
    const float v0 = -span_y * static_cast<float>(height - 1) / static_cast<float>(height);
    const float v1 = span_y * static_cast<float>(height - 1) / static_cast<float>(height);
    std::vector<float> ref(static_cast<std::size_t>(2) * height * width);
    for (int y = 0; y < height; ++y) {
        const float vv = v0 + (v1 - v0) * static_cast<float>(y) / static_cast<float>(height - 1);
        for (int x = 0; x < width; ++x) {
            const float uu = u0 + (u1 - u0) * static_cast<float>(x) / static_cast<float>(width - 1);
            const std::size_t pix = static_cast<std::size_t>(y) * width + x;
            ref[pix] = uu;
            ref[static_cast<std::size_t>(height) * width + pix] = vv;
        }
    }
    EXPECT_TRUE(all_close(got, ref, kF32Rtol, kF32Atol));
}

TEST_F(NnOpsTest, ConvTranspose2dFp16Scatter) {
    std::vector<float> in(1 * 2 * 3 * 3, 1.0f);
    std::vector<float> wt(2 * 3 * 2 * 2, 0.25f);
    auto In = upload(in, {1, 2, 3, 3}, lfs::core::DataType::Float16);
    auto W = upload(wt, {2, 3, 2, 2}, lfs::core::DataType::Float16);
    lfs::core::nn::Conv2dParams p;
    p.stride_h = 2;
    p.stride_w = 2;
    auto Out = lfs::core::nn::conv_transpose2d(In, W, nullptr, p);
    EXPECT_EQ(Out.shape()[1], 3u);
    const auto got = host_f32(Out);
    const float expected = 0.5f;
    int mismatches = 0;
    for (float v : got) {
        if (std::abs(v - expected) > 2e-3f) {
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0);
}

TEST_F(NnOpsTest, ConvTranspose2dBasic) {
    std::vector<float> in(1 * 2 * 3 * 3, 1.0f);
    std::vector<float> wt(2 * 3 * 2 * 2, 0.25f);
    auto In = upload(in, {1, 2, 3, 3}, lfs::core::DataType::Float32);
    auto W = upload(wt, {2, 3, 2, 2}, lfs::core::DataType::Float32);
    lfs::core::nn::Conv2dParams p;
    p.stride_h = 2;
    p.stride_w = 2;
    auto Out = lfs::core::nn::conv_transpose2d(In, W, nullptr, p);
    EXPECT_EQ(Out.shape()[1], 3u);
    EXPECT_GT(Out.shape()[2], 3u);
    EXPECT_GT(Out.shape()[3], 3u);

    // ONNX ConvTranspose: each input channel contributes W[cin, cout, kh, kw]
    // at out[y*s+kh, x*s+kw]. With ones input and 0.25 weights, overlapped
    // 2x2 kernels on stride 2 do not overlap, so every spatial output is 0.5.
    const auto got = host_f32(Out);
    const float expected = 0.5f; // 2 input channels * 0.25
    int mismatches = 0;
    for (float v : got) {
        if (std::abs(v - expected) > 1e-5f) {
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0);
}

TEST_F(NnOpsTest, ResizeMatchesNumpyFixture) {
    const std::string dir = project_root() + "/tests/data/nn/";
    struct Case {
        const char* file;
        lfs::core::nn::ResizeMode mode;
        lfs::core::nn::CoordTransform coord;
    };
    const Case cases[] = {
        {"resize_nearest_asymmetric.json", lfs::core::nn::ResizeMode::Nearest,
         lfs::core::nn::CoordTransform::Asymmetric},
        {"resize_bilinear_half_pixel.json", lfs::core::nn::ResizeMode::Bilinear,
         lfs::core::nn::CoordTransform::HalfPixel},
        {"resize_align_corners.json", lfs::core::nn::ResizeMode::Bilinear,
         lfs::core::nn::CoordTransform::AlignCorners},
    };
    for (const auto& c : cases) {
        std::ifstream in(dir + c.file);
        if (!in) {
            GTEST_SKIP() << "missing fixture " << c.file;
        }
        const auto body = nlohmann::json::parse(in);
        const auto input = body["input"].get<std::vector<float>>();
        const auto output = body["output"].get<std::vector<float>>();
        const auto in_shape = body["input_shape"].get<std::vector<std::size_t>>();
        const auto out_shape = body["output_shape"].get<std::vector<std::size_t>>();
        auto X = upload(input, in_shape, lfs::core::DataType::Float32);
        auto Y = lfs::core::nn::resize2d(X, static_cast<int>(out_shape[2]),
                                         static_cast<int>(out_shape[3]), c.mode, c.coord);
        EXPECT_TRUE(all_close(host_f32(Y), output, kF32Rtol, kF32Atol)) << c.file;
    }
}

// The source pixel of a nearest resize is the floor of a ratio of whole numbers. Taken through a float scale, the
// doubling of 33, 37, 41, 47, 55 and other widths repeated the wrong pixel at every second place.
TEST_F(NnOpsTest, NearestResizeTakesTheExactSourcePixelAtEverySize) {
    using lfs::core::nn::CoordTransform;
    const auto sources = [](const int from, const int to, const CoordTransform coord) {
        std::vector<float> ramp(static_cast<std::size_t>(from));
        std::iota(ramp.begin(), ramp.end(), 0.0f);
        const auto row = upload(ramp, {1, 1, 1, static_cast<std::size_t>(from)}, lfs::core::DataType::Float32);
        return host_f32(lfs::core::nn::resize2d(row, 1, to, lfs::core::nn::ResizeMode::Nearest, coord));
    };
    for (int from = 1; from <= 160; ++from) {
        for (const int to : {2 * from, 3 * from, from + 7, (from + 1) / 2}) {
            const auto asymmetric = sources(from, to, CoordTransform::Asymmetric);
            const auto half_pixel = sources(from, to, CoordTransform::HalfPixel);
            for (int i = 0; i < to; ++i) {
                ASSERT_EQ(asymmetric[static_cast<std::size_t>(i)], static_cast<float>(to > 1 ? i * from / to : 0))
                    << from << " to " << to << " at " << i;
                const int centred = to > 1 ? std::clamp(((2 * i + 1) * from - to + 2 * to) / (2 * to) - 1, 0, from - 1) : 0;
                ASSERT_EQ(half_pixel[static_cast<std::size_t>(i)], static_cast<float>(centred))
                    << from << " to " << to << " at " << i;
            }
        }
    }
}

TEST_F(NnOpsTest, GeluSiluReluAndCast) {
    std::vector<float> x = {-2.0f, -0.5f, 0.0f, 0.5f, 2.0f, 3.0f};
    auto X = upload(x, {6}, lfs::core::DataType::Float32);
    auto erf = lfs::core::nn::gelu(X, lfs::core::nn::GELUApprox::Erf);
    auto tanh = lfs::core::nn::gelu(X, lfs::core::nn::GELUApprox::Tanh);
    auto sl = lfs::core::nn::silu(X);
    auto rl = lfs::core::nn::relu(X);
    std::vector<float> erf_ref(x.size()), tanh_ref(x.size()), sl_ref(x.size()), rl_ref(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        erf_ref[i] = 0.5f * x[i] * (1.0f + std::erf(x[i] * 0.7071067811865476f));
        const float inner = 0.7978845608028654f * (x[i] + 0.044715f * x[i] * x[i] * x[i]);
        tanh_ref[i] = 0.5f * x[i] * (1.0f + std::tanh(inner));
        sl_ref[i] = x[i] / (1.0f + std::exp(-x[i]));
        rl_ref[i] = std::max(x[i], 0.0f);
    }
    EXPECT_TRUE(all_close(host_f32(erf), erf_ref, kF32Rtol, kF32Atol));
    EXPECT_TRUE(all_close(host_f32(tanh), tanh_ref, kF32Rtol, kF32Atol));
    EXPECT_TRUE(all_close(host_f32(sl), sl_ref, kF32Rtol, kF32Atol));
    EXPECT_TRUE(all_close(host_f32(rl), rl_ref, kF32Rtol, kF32Atol));
    auto h = lfs::core::nn::cast(X, lfs::core::DataType::Float16);
    auto back = lfs::core::nn::cast(h, lfs::core::DataType::Float32);
    EXPECT_TRUE(all_close(host_f32(back), x, kF16Rtol, kF16Atol));
}

TEST_F(NnOpsTest, AvgAndMaxPool) {
    std::vector<float> x(1 * 1 * 4 * 4);
    std::iota(x.begin(), x.end(), 1.0f);
    auto X = upload(x, {1, 1, 4, 4}, lfs::core::DataType::Float32);
    auto mx = lfs::core::nn::max_pool2d(X, 2, 2, 2, 2, 0, 0);
    auto av = lfs::core::nn::avg_pool2d(X, 2, 2, 2, 2, 0, 0, true);
    EXPECT_TRUE(all_close(host_f32(mx), {6.0f, 8.0f, 14.0f, 16.0f}, kF32Rtol, kF32Atol));
    EXPECT_TRUE(all_close(host_f32(av), {3.5f, 5.5f, 11.5f, 13.5f}, kF32Rtol, kF32Atol));
}

TEST_F(NnOpsTest, WeightFilePythonRoundTrip) {
    const std::string py = vcpkg_python();
    const std::string script = project_root() + "/tools/nn_export/export_onnx_weights.py";
    const std::string out = project_root() + "/tests/data/nn/roundtrip.lfw";
    const std::string cmd = py + " " + script + " --write-test-lfw " + out;
    const int rc = std::system(cmd.c_str());
    if (rc != 0) {
        GTEST_SKIP() << "python writer unavailable: " << cmd;
    }
    auto file = lfs::core::nn::WeightFile::open(out);
    ASSERT_TRUE(file.has_value()) << std::string(file.error().detail());
    auto w = file->load("w", lfs::core::Device::GPU);
    ASSERT_TRUE(w.has_value()) << std::string(w.error().detail());
    EXPECT_EQ(w->shape()[0], 3u);
    EXPECT_EQ(w->dtype(), lfs::core::DataType::Float32);
    auto h = file->load("h", lfs::core::Device::CPU, lfs::core::DataType::Float32);
    ASSERT_TRUE(h.has_value());
    EXPECT_EQ(h->numel(), 8u);
    auto b = file->load("b", lfs::core::Device::GPU);
    ASSERT_TRUE(b.has_value());
    EXPECT_TRUE(all_close(host_f32(*b), {0.5f, -1.25f, 3.0f}, kF32Rtol, kF32Atol));
}

TEST_F(NnOpsTest, WindowPartition2dRoundTripAndPad) {
    const int b = 2, h = 5, w = 6, c = 3, ws = 4;
    std::vector<float> x(static_cast<std::size_t>(b) * h * w * c);
    for (int i = 0; i < static_cast<int>(x.size()); ++i) {
        x[static_cast<std::size_t>(i)] = 0.1f * (i - 17);
    }
    auto X = upload(x, {static_cast<std::size_t>(b), static_cast<std::size_t>(h), static_cast<std::size_t>(w), static_cast<std::size_t>(c)},
                    lfs::core::DataType::Float32);
    auto part = lfs::core::nn::window_partition_2d(X, ws);
    EXPECT_EQ(part.pad_h, 3);
    EXPECT_EQ(part.pad_w, 2);
    EXPECT_EQ(part.windows.shape()[0], static_cast<std::size_t>(b * 2 * 2));
    EXPECT_EQ(part.windows.shape()[1], static_cast<std::size_t>(ws));
    auto back = lfs::core::nn::window_unpartition_2d(part.windows, ws, part.pad_h, part.pad_w, h, w);
    EXPECT_TRUE(all_close(host_f32(back), x, kF32Rtol, kF32Atol));

    const auto got_w = host_f32(part.windows);
    const int n_h = 2, n_w = 2;
    for (int bi = 0; bi < b; ++bi) {
        for (int nh = 0; nh < n_h; ++nh) {
            for (int nw = 0; nw < n_w; ++nw) {
                const int win = ((bi * n_h + nh) * n_w) + nw;
                for (int wy = 0; wy < ws; ++wy) {
                    for (int wx = 0; wx < ws; ++wx) {
                        const int y = nh * ws + wy;
                        const int xj = nw * ws + wx;
                        for (int ch = 0; ch < c; ++ch) {
                            const std::size_t oi =
                                ((((static_cast<std::size_t>(win) * ws + wy) * ws + wx) *
                                  static_cast<std::size_t>(c)) +
                                 static_cast<std::size_t>(ch));
                            float expect = 0.0f;
                            if (y < h && xj < w) {
                                expect = x[(((static_cast<std::size_t>(bi) * h + y) * w + xj) *
                                            static_cast<std::size_t>(c)) +
                                           static_cast<std::size_t>(ch)];
                            }
                            EXPECT_NEAR(got_w[oi], expect, 1e-6f);
                        }
                    }
                }
            }
        }
    }

    auto X16 = upload(x, {static_cast<std::size_t>(b), static_cast<std::size_t>(h), static_cast<std::size_t>(w), static_cast<std::size_t>(c)},
                      lfs::core::DataType::Float16);
    auto part16 = lfs::core::nn::window_partition_2d(X16, ws);
    auto back16 = lfs::core::nn::window_unpartition_2d(part16.windows, ws, part16.pad_h,
                                                       part16.pad_w, h, w);
    EXPECT_TRUE(all_close(host_f32(back16), x, kF16Rtol, kF16Atol));
}

TEST_F(NnOpsTest, FourierPe) {
    std::vector<float> coords = {0.25f, 0.75f, 0.0f, 1.0f};
    std::vector<float> gauss = {0.2f, -0.1f, 0.5f, 0.3f, -0.4f, 0.15f};
    auto Co = upload(coords, {2, 2}, lfs::core::DataType::Float32);
    auto G = upload(gauss, {2, 3}, lfs::core::DataType::Float32);
    auto pe = lfs::core::nn::fourier_pe(Co, G);
    std::vector<float> peref(12);
    const float twopi = 6.283185307179586f;
    for (int n = 0; n < 2; ++n) {
        const float xn = 2.0f * coords[static_cast<std::size_t>(n) * 2] - 1.0f;
        const float yn = 2.0f * coords[static_cast<std::size_t>(n) * 2 + 1] - 1.0f;
        for (int f = 0; f < 3; ++f) {
            const float ang = twopi * (xn * gauss[static_cast<std::size_t>(f)] +
                                       yn * gauss[3 + f]);
            peref[static_cast<std::size_t>(n) * 6 + f] = std::sin(ang);
            peref[static_cast<std::size_t>(n) * 6 + 3 + f] = std::cos(ang);
        }
    }
    EXPECT_TRUE(all_close(host_f32(pe), peref, 1e-5f, 1e-5f));

    auto grid = lfs::core::nn::fourier_pe_grid(2, 3, G, lfs::core::DataType::Float32,
                                               lfs::core::Device::GPU, 0);
    EXPECT_EQ(grid.shape()[1], 6u);
    EXPECT_EQ(grid.shape()[2], 2u);
    EXPECT_EQ(grid.shape()[3], 3u);
    const auto ggot = host_f32(grid);
    for (int y = 0; y < 2; ++y) {
        for (int xj = 0; xj < 3; ++xj) {
            const float xn = 2.0f * ((static_cast<float>(xj) + 0.5f) / 3.0f) - 1.0f;
            const float yn = 2.0f * ((static_cast<float>(y) + 0.5f) / 2.0f) - 1.0f;
            for (int f = 0; f < 3; ++f) {
                const float ang = twopi * (xn * gauss[static_cast<std::size_t>(f)] +
                                           yn * gauss[3 + f]);
                const int spatial = 2 * 3;
                EXPECT_NEAR(ggot[f * spatial + y * 3 + xj], std::sin(ang), 1e-5f);
                EXPECT_NEAR(ggot[(3 + f) * spatial + y * 3 + xj], std::cos(ang), 1e-5f);
            }
        }
    }
}

TEST_F(NnOpsTest, LayerNorm2dMatchesChannelNorm) {
    const int n = 1, c = 4, h = 3, w = 2;
    std::vector<float> x(static_cast<std::size_t>(n) * c * h * w);
    std::vector<float> wt(c), bs(c);
    for (int i = 0; i < static_cast<int>(x.size()); ++i) {
        x[static_cast<std::size_t>(i)] = 0.2f * (i - 5);
    }
    for (int i = 0; i < c; ++i) {
        wt[static_cast<std::size_t>(i)] = 0.5f + 0.1f * i;
        bs[static_cast<std::size_t>(i)] = -0.05f * i;
    }
    auto X = upload(x, {1, 4, 3, 2}, lfs::core::DataType::Float32);
    auto W = upload(wt, {4}, lfs::core::DataType::Float32);
    auto B = upload(bs, {4}, lfs::core::DataType::Float32);
    auto Y = lfs::core::nn::layer_norm_2d(X, W, B, 1e-6f);
    std::vector<float> yref(x.size());
    const int spatial = h * w;
    for (int s = 0; s < spatial; ++s) {
        float mean = 0.0f;
        for (int ch = 0; ch < c; ++ch) {
            mean += x[static_cast<std::size_t>(ch) * spatial + s];
        }
        mean /= static_cast<float>(c);
        float var = 0.0f;
        for (int ch = 0; ch < c; ++ch) {
            const float d = x[static_cast<std::size_t>(ch) * spatial + s] - mean;
            var += d * d;
        }
        var /= static_cast<float>(c);
        const float inv = 1.0f / std::sqrt(var + 1e-6f);
        for (int ch = 0; ch < c; ++ch) {
            const float nrm = (x[static_cast<std::size_t>(ch) * spatial + s] - mean) * inv;
            yref[static_cast<std::size_t>(ch) * spatial + s] =
                nrm * wt[static_cast<std::size_t>(ch)] + bs[static_cast<std::size_t>(ch)];
        }
    }
    EXPECT_TRUE(all_close(host_f32(Y), yref, 1e-5f, 1e-5f));
}

TEST_F(NnOpsTest, PhotoRowAttention) {
    // Catches dropping the final partial key block or using the wrong batch/head stride in row attention.
    using namespace lfs::core;
    constexpr int b = 2, h = 2, nq = 3, nk = 259;
    for (const int d : {56, 128})
        for (const auto dtype : {DataType::Float32, DataType::Float16}) {
            if (d <= 64 && dtype == DataType::Float16)
                continue; // This shape uses the existing tensor-core path.
            SCOPED_TRACE(std::to_string(d) + ":" + std::to_string(int(dtype)));
            auto q = upload(photo_values(b * h * nq * d, 0, 2, -1), {b, h, nq, size_t(d)}, dtype);
            auto k = upload(photo_values(b * h * nk * d, 173, 2, -1), {b, h, nk, size_t(d)}, dtype);
            auto v = upload(photo_values(b * h * nk * d, 739, 2, -1), {b, h, nk, size_t(d)}, dtype);
            const auto expected = cpu_attention(host_f32(q), host_f32(k), host_f32(v), b, h, nq, nk, d);
            const float tolerance = dtype == DataType::Float16 ? 5e-4f : 2e-5f;
            EXPECT_TRUE(all_close(host_f32(nn::attention(q, k, v)), expected, tolerance, tolerance));
        }
}

TEST_F(NnOpsTest, PhotoRegisterSoftmax) {
    // Catches a missing normalization or padded register values contributing to the sum in any specialization.
    using namespace lfs::core;
    for (const int columns : {4097, 8193, 16385}) {
        SCOPED_TRACE(columns);
        const auto values = photo_values(size_t(3) * columns, 0, 20, 1000);
        const auto actual = host_f32(nn::softmax(upload(values, {3, size_t(columns)}, DataType::Float32)));
        EXPECT_TRUE(all_close(actual, cpu_softmax(values, 3, columns), 3e-5f, 1e-7f));
    }
}

TEST_F(NnOpsTest, PhotoWideTiledAttention) {
    // Catches copying a remainder tile to row zero, omitting attention scale, or slicing a mask at the wrong row.
    using namespace lfs::core;
    constexpr int b = 2, h = 2, nq = 129, nk = 17, d = 160;
    for (const auto dtype : {DataType::Float32, DataType::Float16}) {
        auto q = upload(photo_values(b * h * nq * d, 0, 2, -1), {b, h, nq, d}, dtype);
        auto k = upload(photo_values(b * h * nk * d, 173, 2, -1), {b, h, nk, d}, dtype);
        auto v = upload(photo_values(b * h * nk * d, 739, 2, -1), {b, h, nk, d}, dtype);
        for (const int mask_rank : {0, 2, 4}) {
            SCOPED_TRACE(std::to_string(int(dtype)) + ":" + std::to_string(mask_rank));
            auto mask = upload(photo_values((mask_rank == 4 ? b * h : 1) * nq * nk, 41, 4, -2),
                               mask_rank == 4 ? std::vector<size_t>{b, h, nq, nk} : std::vector<size_t>{nq, nk}, dtype);
            const auto mask_values = host_f32(mask);
            const auto expected = cpu_attention(host_f32(q), host_f32(k), host_f32(v), b, h, nq, nk, d,
                                                mask_rank ? &mask_values : nullptr);
            const float tolerance = dtype == DataType::Float16 ? 2e-3f : 2e-5f;
            EXPECT_TRUE(all_close(host_f32(nn::attention(q, k, v, mask_rank ? &mask : nullptr)), expected, tolerance, tolerance));
        }
    }
}

TEST_F(NnOpsTest, PhotoDepthwiseConvolution) {
    // Catches reading channel zero's filter for every channel, ignoring dilation, or zero padding replicated edges.
    using namespace lfs::core;
    constexpr int n = 2, c = 3, height = 11, width = 13, kh = 3, kw = 5;
    const auto values = photo_values(n * c * height * width);
    const auto weights = photo_values(c * kh * kw, 217, 2, -1);
    const auto biases = photo_values(c, 913, 2, -1);
    auto input = upload(values, {n, c, height, width}, DataType::Float32);
    auto weight = upload(weights, {c, 1, kh, kw}, DataType::Float32);
    auto bias = upload(biases, {c}, DataType::Float32);
    for (const auto padding : {nn::ConvPadMode::Zeros, nn::ConvPadMode::Replicate})
        for (const bool biased : {false, true}) {
            nn::Conv2dParams params;
            params.groups = c;
            params.stride_h = 2;
            params.pad_h = params.pad_w = 2;
            params.dilation_h = params.dilation_w = 2;
            params.pad_mode = padding;
            const auto expected = cpu_conv2d(values, weights, biased ? &biases : nullptr, n, c, height, width,
                                             c, kh, kw, 2, 1, 2, 2, 2, 2, c, int(padding));
            EXPECT_TRUE(all_close(host_f32(nn::conv2d(input, weight, biased ? &bias : nullptr, params)), expected, 2e-5f, 2e-5f));
        }
}

TEST_F(NnOpsCudaTest, PhotoPilResize) {
    // Catches omitting byte rounding after either axis or using ordinary cubic interpolation without downsampling support.
    using namespace lfs::core;
    const auto values = photo_values(2 * 3 * 11 * 13);
    auto input = upload(values, {2, 3, 11, 13}, DataType::Float32);
    for (const auto [height, width] : {std::pair{5, 7}, {19, 17}, {11, 7}, {5, 13}}) {
        for (const bool cubic : {false, true}) {
            const auto expected = cpu_photo_resize(values, 6, 11, 13, height, width, cubic, true);
            EXPECT_TRUE(all_close(host_f32(nn::resize2d_pil(input, height, width, cubic ? nn::ResizeMode::Cubic : nn::ResizeMode::Bilinear)), expected, 0, 1e-7f));
        }
    }
}

TEST_F(NnOpsTest, PhotoAntialiasedBilinearResize) {
    // Catches fixing filter support at one pixel during downsampling or failing to renormalize boundary weights.
    using namespace lfs::core;
    const auto values = photo_values(2 * 3 * 11 * 13);
    for (const auto dtype : {DataType::Float32, DataType::Float16}) {
        auto input = upload(values, {2, 3, 11, 13}, dtype);
        for (const auto [height, width] : {std::pair{5, 7}, {19, 17}, {1, 1}}) {
            const auto expected = cpu_photo_resize(host_f32(input), 6, 11, 13, height, width, false, false);
            const float tolerance = dtype == DataType::Float16 ? 6e-4f : 2e-6f;
            EXPECT_TRUE(all_close(host_f32(nn::resize2d_bilinear_antialiased(input, height, width)), expected, 0, tolerance));
        }
    }
}

TEST_F(NnOpsCudaTest, PhotoRotaryEmbedding) {
    // Catches swapping the x/y axes, failing to repeat spatial positions, or rotating trailing pointer tokens.
    using namespace lfs::core;
    constexpr int b = 2, heads = 2, height = 3, width = 5, pointers = 3, tokens = height * width * 2 + pointers, d = 32;
    for (const auto dtype : {DataType::Float32, DataType::Float16}) {
        auto input = upload(photo_values(b * heads * tokens * d, 0, 2, -1), {b, heads, tokens, d}, dtype);
        auto expected = host_f32(input);
        for (int batch_head = 0; batch_head < b * heads; ++batch_head)
            for (int token = 0; token < tokens - pointers; ++token)
                for (int axis = 0; axis < 2; ++axis)
                    for (int frequency = 0; frequency < d / 4; ++frequency) {
                        const int position = axis == 0 ? token % width : (token % (height * width)) / width;
                        const double angle = position * std::pow(10000.0, -4.0 * frequency / d);
                        const size_t index = (batch_head * tokens + token) * d + axis * d / 2 + 2 * frequency;
                        const double real = expected[index], imaginary = expected[index + 1];
                        expected[index] = float(real * std::cos(angle) - imaginary * std::sin(angle));
                        expected[index + 1] = float(real * std::sin(angle) + imaginary * std::cos(angle));
                    }
        const float tolerance = dtype == DataType::Float16 ? 6e-4f : 2e-6f;
        EXPECT_TRUE(all_close(host_f32(nn::rotary_embedding_2d(input, height, width, pointers)), expected, 0, tolerance));
    }
}

TEST_F(NnOpsCudaTest, PhotoBfloat16Rounding) {
    // Catches truncation or rounding ties away from even instead of round-to-nearest-even, including negative values.
    using namespace lfs::core;
    auto values = photo_values(1027, 0, 2, -1);
    for (size_t i = 1; i < 32; ++i) {
        const uint32_t bits = std::bit_cast<uint32_t>(values[i]);
        values.push_back(std::bit_cast<float>((bits & 0xffff0000u) | 0x8000u));
    }
    auto expected = values;
    for (auto& value : expected) {
        const uint32_t bits = std::bit_cast<uint32_t>(value);
        value = std::bit_cast<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
    }
    EXPECT_EQ(host_f32(nn::round_bfloat16(upload(values, {values.size()}, DataType::Float32))), expected);
}

TEST_F(NnOpsTest, VideoTrackingOpsRejectBackendsWithoutKernels) {
    // Catches a backend without the SAM2 video tracking kernels running them silently instead of reporting it.
    using namespace lfs::core;
    auto input = upload(photo_values(2 * 3 * 11 * 13), {2, 3, 11, 13}, DataType::Float32);
    if (gpu_backend_of(input) == GpuBackend::CUDA)
        GTEST_SKIP() << "The CUDA backend runs the video tracking ops";
    auto tokens = upload(photo_values(2 * 2 * 15 * 32, 0, 2, -1), {2, 2, 15, 32}, DataType::Float32);
    EXPECT_EQ(nn::resize2d_pil_bicubic(input, 5, 7).shape(), TensorShape({2, 3, 5, 7}));
    EXPECT_THROW((void)nn::round_bfloat16(input), std::runtime_error);
    EXPECT_THROW((void)nn::rotary_embedding_2d(tokens, 3, 5), std::runtime_error);
    EXPECT_THROW((void)nn::dilate_binary_disk(input.gt(0.5f).to(DataType::Float32), 2), std::runtime_error);
    EXPECT_THROW((void)nn::fill_small_background(input, 0.1f), std::runtime_error);
    EXPECT_THROW((void)nn::remove_small_foreground(input, -0.1f), std::runtime_error);
}

TEST_F(NnOpsTest, FlashAttentionD256Parity) {
    using namespace lfs::core;
    struct Shape {
        int b, h, nq, nk;
    };
    const std::array<Shape, 3> shapes{{
        {1, 1, 37, 131},
        {2, 2, 65, 259},
        {1, 1, 128, 193},
    }};
    for (const auto& s : shapes) {
        SCOPED_TRACE(std::to_string(s.nq) + "x" + std::to_string(s.nk));
        constexpr int d = 256;
        auto q = upload(photo_values(size_t(s.b) * s.h * s.nq * d, 0, 2, -1),
                        {size_t(s.b), size_t(s.h), size_t(s.nq), d}, DataType::Float16);
        auto k = upload(photo_values(size_t(s.b) * s.h * s.nk * d, 191, 2, -1),
                        {size_t(s.b), size_t(s.h), size_t(s.nk), d}, DataType::Float16);
        auto v = upload(photo_values(size_t(s.b) * s.h * s.nk * d, 613, 2, -1),
                        {size_t(s.b), size_t(s.h), size_t(s.nk), d}, DataType::Float16);
        const auto expected = cpu_attention(host_f32(q), host_f32(k), host_f32(v), s.b, s.h, s.nq, s.nk, d);
        EXPECT_TRUE(all_close(host_f32(nn::attention(q, k, v)), expected, 2e-3f, 2e-3f));
    }
}

TEST_F(NnOpsTest, FlashAttentionShortWindowAndQ16Parity) {
    using namespace lfs::core;
    struct Shape {
        int b, h, nq, nk, d;
    };
    const std::array<Shape, 6> shapes{{
        {32, 2, 4, 17, 64},
        {32, 2, 16, 64, 64},
        {32, 2, 16, 49, 56},
        {4, 2, 49, 49, 32},
        {2, 3, 64, 131, 64},
        {2, 2, 33, 65, 56},
    }};
    for (const auto& s : shapes) {
        SCOPED_TRACE(std::to_string(s.nq) + "x" + std::to_string(s.nk) + "xd" + std::to_string(s.d));
        auto q = upload(photo_values(size_t(s.b) * s.h * s.nq * s.d, 11, 2, -1),
                        {size_t(s.b), size_t(s.h), size_t(s.nq), size_t(s.d)}, DataType::Float16);
        auto k = upload(photo_values(size_t(s.b) * s.h * s.nk * s.d, 211, 2, -1),
                        {size_t(s.b), size_t(s.h), size_t(s.nk), size_t(s.d)}, DataType::Float16);
        auto v = upload(photo_values(size_t(s.b) * s.h * s.nk * s.d, 503, 2, -1),
                        {size_t(s.b), size_t(s.h), size_t(s.nk), size_t(s.d)}, DataType::Float16);
        const auto expected = cpu_attention(host_f32(q), host_f32(k), host_f32(v), s.b, s.h, s.nq, s.nk, s.d);
        EXPECT_TRUE(all_close(host_f32(nn::attention(q, k, v)), expected, 2e-3f, 2e-3f));
    }
}

TEST_F(NnOpsTest, FusedLayerNorm2dMultiChannelAndHalf) {
    using namespace lfs::core;
    constexpr int n = 2, h = 7, w = 9;
    for (const int c : {4, 16, 32, 64, 256}) {
        for (const auto dtype : {DataType::Float32, DataType::Float16}) {
            SCOPED_TRACE(std::to_string(c) + ":" + std::to_string(int(dtype)));
            auto X = upload(photo_values(size_t(n) * c * h * w, 7, 2, -1),
                            {size_t(n), size_t(c), size_t(h), size_t(w)}, dtype);
            auto W = upload(photo_values(size_t(c), 101, 1.5f, 0.25f), {size_t(c)}, dtype);
            auto B = upload(photo_values(size_t(c), 307, 1.0f, -0.5f), {size_t(c)}, dtype);
            const auto x = host_f32(X);
            const auto wt = host_f32(W);
            const auto bs = host_f32(B);
            std::vector<float> yref(x.size());
            const int spatial = h * w;
            for (int bi = 0; bi < n; ++bi) {
                for (int s = 0; s < spatial; ++s) {
                    float mean = 0.0f;
                    for (int ch = 0; ch < c; ++ch)
                        mean += x[(size_t(bi) * c + ch) * spatial + s];
                    mean /= float(c);
                    float var = 0.0f;
                    for (int ch = 0; ch < c; ++ch) {
                        const float diff = x[(size_t(bi) * c + ch) * spatial + s] - mean;
                        var += diff * diff;
                    }
                    var /= float(c);
                    const float inv = 1.0f / std::sqrt(var + 1e-6f);
                    for (int ch = 0; ch < c; ++ch) {
                        const size_t idx = (size_t(bi) * c + ch) * spatial + s;
                        yref[idx] = (x[idx] - mean) * inv * wt[size_t(ch)] + bs[size_t(ch)];
                    }
                }
            }
            const float tol = dtype == DataType::Float16 ? 4e-3f : 1e-5f;
            EXPECT_TRUE(all_close(host_f32(nn::layer_norm_2d(X, W, B, 1e-6f)), yref, tol, tol));
        }
    }
}

TEST_F(NnOpsTest, DepthwiseConv2dFloat16Parity) {
    using namespace lfs::core;
    constexpr int n = 1, c = 16, h = 11, w = 13, kh = 7, kw = 7;
    auto input = upload(photo_values(n * c * h * w, 13, 2, -1), {n, c, h, w}, DataType::Float16);
    auto weight = upload(photo_values(c * kh * kw, 197, 0.5f, -0.25f), {c, 1, kh, kw}, DataType::Float16);
    auto bias = upload(photo_values(c, 409, 0.5f, -0.25f), {c}, DataType::Float16);
    nn::Conv2dParams params;
    params.groups = c;
    params.pad_h = params.pad_w = 3;
    const auto xv = host_f32(input);
    const auto wv = host_f32(weight);
    const auto bv = host_f32(bias);
    const auto expected = cpu_conv2d(xv, wv, &bv, n, c, h, w, c, kh, kw, 1, 1, 3, 3, 1, 1, c, 0);
    EXPECT_TRUE(all_close(host_f32(nn::conv2d(input, weight, &bias, params)), expected, 5e-3f, 5e-3f));
}

TEST_F(NnOpsTest, BoolMaskToU8Parity) {
    using namespace lfs::core;
    constexpr size_t n = 1031;
    std::vector<uint8_t> obj_b(n), cir_b(n);
    for (size_t i = 0; i < n; ++i) {
        obj_b[i] = (i * 7 + 3) % 5 < 2 ? 1 : 0;
        cir_b[i] = (i * 11 + 1) % 3 != 0 ? 1 : 0;
    }
    auto obj = Tensor::empty({n}, Device::CPU, DataType::Bool);
    auto cir = Tensor::empty({n}, Device::CPU, DataType::Bool);
    std::memcpy(obj.data_ptr(), obj_b.data(), n);
    std::memcpy(cir.data_ptr(), cir_b.data(), n);
    auto obj_gpu = obj.to(Device::CUDA);
    auto cir_gpu = cir.to(Device::CUDA);
    for (const bool keep_subject : {false, true}) {
        const auto got = nn::bool_mask_to_u8(obj_gpu, cir_gpu, keep_subject).to(Device::CPU).contiguous();
        ASSERT_EQ(got.dtype(), DataType::UInt8);
        ASSERT_EQ(got.numel(), n);
        const auto* p = got.ptr<uint8_t>();
        for (size_t i = 0; i < n; ++i) {
            const bool want = (keep_subject ? (obj_b[i] != 0) : (obj_b[i] == 0)) && (cir_b[i] != 0);
            ASSERT_EQ(p[i], want ? 255u : 0u) << "i=" << i << " keep=" << keep_subject;
        }
    }
}
