/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "cuda_backend_test.hpp"
#include "fast_raster_test_helpers.hpp"
#include "lfs/training/sh_value_storage.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <ios>
#include <stdexcept>

namespace {
    using namespace lfs::core;
    using namespace lfs::training;

    // FNV-1a of every pinhole forward output below, recorded with this test on dc0220e534 (47c5720599,
    // identical rasterizer) on this RTX 4090 GPU and toolchain.
    constexpr std::uint64_t kRecordedDigest = 0x3767a3d0b350307cull;

    void mix(std::uint64_t& hash, const Tensor& tensor) {
        constexpr std::uint64_t prime = 0x100000001b3ull;
        if (!tensor.is_valid() || tensor.numel() == 0) {
            hash = (hash ^ 0xffu) * prime;
            return;
        }
        const auto host = tensor.cpu().contiguous();
        const float* values = host.ptr<float>();
        for (size_t i = 0; i < host.numel(); ++i) {
            std::uint32_t bits;
            std::memcpy(&bits, values + i, sizeof(bits));
            for (int b = 0; b < 4; ++b)
                hash = (hash ^ ((bits >> (8 * b)) & 0xffu)) * prime;
        }
    }

    SplatData make_model(const bool quantize) {
        constexpr size_t count = 300;
        auto means = Tensor::empty({count, 3}, Device::CPU);
        auto scales = Tensor::empty({count, 3}, Device::CPU);
        auto rotations = Tensor::empty({count, 4}, Device::CPU);
        auto sh0 = Tensor::empty({count, 1, 3}, Device::CPU);
        auto shN = Tensor::empty({count, 15, 3}, Device::CPU);
        auto opacity = Tensor::empty({count}, Device::CPU);
        for (size_t i = 0; i < count; ++i) {
            const float f = static_cast<float>(i);
            means.ptr<float>()[3 * i] = 0.9f * std::sin(0.37f * f);
            means.ptr<float>()[3 * i + 1] = 0.7f * std::cos(0.53f * f);
            means.ptr<float>()[3 * i + 2] = (i % 11 == 0 ? -4.0f : 0.0f) + 0.8f * std::sin(0.11f * f);
            for (int c = 0; c < 3; ++c)
                scales.ptr<float>()[3 * i + c] = -3.0f + 0.6f * std::sin(0.7f * f + static_cast<float>(c));
            rotations.ptr<float>()[4 * i] = 1.0f;
            rotations.ptr<float>()[4 * i + 1] = 0.3f * std::sin(f);
            rotations.ptr<float>()[4 * i + 2] = 0.2f * std::cos(1.3f * f);
            rotations.ptr<float>()[4 * i + 3] = 0.1f * std::sin(2.1f * f);
            for (int c = 0; c < 3; ++c)
                sh0.ptr<float>()[3 * i + c] = 0.3f * std::sin(0.9f * f + static_cast<float>(c));
            for (size_t k = 0; k < 45; ++k)
                shN.ptr<float>()[45 * i + k] = 0.06f * std::sin(static_cast<float>(i * 7 + k));
            opacity.ptr<float>()[i] = 2.0f * std::sin(0.23f * f);
        }
        SplatData model(3, means.cuda(), sh0.cuda(), shN.cuda(), scales.cuda(), rotations.cuda(), opacity.cuda(), 1.0f);
        if (quantize)
            sh_value::apply_shN_value_quant(model);
        return model;
    }

    std::uint64_t render_digest() {
        constexpr int width = 77, height = 61;
        auto translation = Tensor::zeros({3}, Device::CPU);
        translation.ptr<float>()[2] = 3.0f;
        Camera camera(Tensor::eye(3, Device::GPU), translation.cuda(), 58.0f, 61.5f, 37.25f, 31.5f, Tensor{},
                      Tensor{}, CameraModelType::PINHOLE, "pinhole_digest", "", std::filesystem::path{}, width, height,
                      0);
        auto bg = Tensor::full({3}, 0.1f, Device::GPU);
        constexpr int tile_x = 7, tile_y = 5, tile_w = 31, tile_h = 29;
        const auto tile_background = Tensor::full({3, static_cast<size_t>(tile_h), static_cast<size_t>(tile_w)}, 0.2f, Device::GPU);

        std::uint64_t hash = 0xcbf29ce484222325ull;
        const auto render = [&](SplatData& model, const int x, const int y, const int w, const int h, const bool mip,
                                const Tensor& background, const bool surface_depth) {
            auto result = fast_rasterize_forward(camera, model, bg, x, y, w, h, mip, background,
                                                 true, true, 1.0f, {.surface_depth = surface_depth});
            if (!result)
                throw std::runtime_error(lfs::format_for_developer(result.error()));
            for (const Tensor* output : {&result->first.image, &result->first.alpha, &result->first.depth,
                                         &result->first.normal})
                mix(hash, *output);
        };
        for (const bool quantize : {false, true}) {
            auto model = make_model(quantize);
            for (int degree = 0; degree <= 3; ++degree) {
                model.set_active_sh_degree(degree);
                for (const bool mip : {false, true})
                    render(model, 0, 0, 0, 0, mip, {}, false);
            }
            render(model, tile_x, tile_y, tile_w, tile_h, false, tile_background, false);
            render(model, 0, 0, 0, 0, true, {}, true);
        }
        return hash;
    }

    using FastGSPinholeDigest = lfs::test::CudaBackendTest;
    TEST_F(FastGSPinholeDigest, ForwardOutputsMatchRecordedDigest) {
        const std::uint64_t digest = render_digest();
        ASSERT_EQ(render_digest(), digest) << "the pinhole forward is not deterministic";
        if (kRecordedDigest == 0)
            GTEST_SKIP() << "Record kRecordedDigest = 0x" << std::hex << digest << " from the base commit";
        EXPECT_EQ(digest, kRecordedDigest) << std::hex << "0x" << digest;
    }

} // namespace
