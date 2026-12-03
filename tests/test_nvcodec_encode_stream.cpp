/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// The derived-image cache encodes on the loader's non-blocking sidecar stream
// while the worker thread has no current stream. The encoders' own staging
// (permute, contiguous copy, dtype conversion) must still be ordered before the
// encoder reads it on that stream.

#include "core/tensor.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "io/nvcodec_image_loader.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <memory>
#include <thread>
#include <vector>

namespace {
    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::Tensor;
    using lfs::core::TensorShape;

    constexpr size_t kHeight = 48;
    constexpr size_t kWidth = 64;

    // Smooth CHW values on the 16-bit grid, so JPEG 2000 round-trips them exactly
    // and JPEG stays close. Each encode gets its own pattern, so a recycled staging
    // buffer from an earlier encode cannot pass for the right one.
    std::vector<float> smooth_chw(const size_t pattern) {
        std::vector<float> values(3 * kHeight * kWidth);
        for (size_t c = 0; c < 3; ++c)
            for (size_t y = 0; y < kHeight; ++y)
                for (size_t x = 0; x < kWidth; ++x) {
                    const size_t code = 2000 * (pattern + 1) + 9000 * c + 300 * y + 250 * x;
                    values[(c * kHeight + y) * kWidth + x] = static_cast<float>(code) / 65535.0f;
                }
        return values;
    }

    // Keeps the legacy stream busy. Anything staged there lands long after work
    // queued on a non-blocking stream, so an encoder that does not wait for it
    // reads the staging buffer before it is written. Each test first encodes once
    // at the same size: a cold allocation can synchronize the device and hide
    // the missing dependency.
    void hold_legacy_stream() {
        ASSERT_EQ(cudaLaunchHostFunc(
                      nullptr,
                      [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(200)); },
                      nullptr),
                  cudaSuccess);
    }

    class EncodeOnNonBlockingStream : public ::testing::Test {
    protected:
        void SetUp() override {
            int devices = 0;
            if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
                GTEST_SKIP() << "No CUDA device available";
            ASSERT_EQ(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), cudaSuccess);
            lfs::io::NvCodecImageLoader::Options options;
            options.decoder_pool_size = 1;
            loader_ = std::make_unique<lfs::io::NvCodecImageLoader>(options);
            ASSERT_EQ(lfs::core::getCurrentCUDAStream(), nullptr);
        }

        void TearDown() override {
            loader_.reset();
            if (stream_) {
                EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                lfs::core::CudaMemoryPool::instance().release_stream(stream_);
                EXPECT_EQ(cudaStreamDestroy(stream_), cudaSuccess);
            }
        }

        // The image as the loader's cold worker leaves it: uploaded on the sidecar stream.
        Tensor upload(const std::vector<float>& chw) const {
            return Tensor::from_vector(chw, TensorShape({3, kHeight, kWidth}), Device::CPU)
                .to(Device::CUDA, stream_);
        }

        cudaStream_t stream_ = nullptr;
        std::unique_ptr<lfs::io::NvCodecImageLoader> loader_;
    };
} // namespace

TEST_F(EncodeOnNonBlockingStream, JpegMatchesTheChwInput) {
    for (const bool uint8_input : {false, true}) {
        const auto prepare = [&](const size_t pattern) {
            const Tensor chw = upload(smooth_chw(pattern));
            return uint8_input ? (chw * 255.0f).round().to(DataType::UInt8) : chw;
        };
        (void)loader_->encode_to_jpeg(prepare(0), 100, stream_);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto expected = smooth_chw(1);
        const Tensor chw = prepare(1);
        hold_legacy_stream();
        const auto bytes = loader_->encode_to_jpeg(chw, 100, stream_);
        const auto decoded = loader_->load_image_from_memory_gpu(bytes).cpu().to_vector();
        ASSERT_EQ(decoded.size(), expected.size());
        double total = 0.0;
        float worst = 0.0f;
        for (size_t i = 0; i < expected.size(); ++i) {
            const float error = std::abs(decoded[i] - expected[i]);
            total += error;
            worst = std::max(worst, error);
        }
        EXPECT_LT(total / expected.size(), 2.0 / 255.0) << "uint8 input " << uint8_input;
        EXPECT_LT(worst, 8.0f / 255.0f) << "uint8 input " << uint8_input;
    }
}

TEST_F(EncodeOnNonBlockingStream, Jpeg2kMatchesTheChwInput) {
    (void)loader_->encode_to_jpeg2k(upload(smooth_chw(0)), lfs::io::RgbLayout::CHW, stream_);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto expected = smooth_chw(1);
    const Tensor chw = upload(expected);
    hold_legacy_stream();
    const auto bytes = loader_->encode_to_jpeg2k(chw, lfs::io::RgbLayout::CHW, stream_);
    const auto decoded = loader_->decode_jpeg2k_16bit_from_memory_gpu(bytes)
                             .permute({2, 0, 1})
                             .contiguous()
                             .cpu()
                             .to_vector();
    ASSERT_EQ(decoded.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i)
        ASSERT_NEAR(decoded[i], expected[i], 0.5f / 65535.0f) << "index " << i;
}
