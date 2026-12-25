/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "kernels_forward.cuh"

#include <algorithm>
#include <array>
#include <gtest/gtest.h>
#include <memory>
#include <vector>

namespace {
    namespace raster = fast_lfs::rasterization;
    namespace forward = raster::kernels::forward;

    constexpr uint kGrid = 64;
    constexpr uint kTileCount = kGrid * kGrid;
    constexpr uint kEmpty = ~0u;

    struct Buffers {
        float3 means[2];
        float3 scales[2];
        float4 rotations[2];
        float opacities[2];
        float3 sh[2];
        float4 w2c[3];
        float3 camera;
        raster::ScanHeader scan;
        std::uint64_t scan_tile;
        uint work[2];
        uint visible[2];
        uint depth_keys[2];
        uint counts[2];
        ushort4 bounds[2];
        raster::PackedMeanBBox geometry[2];
        raster::ProjectedAttrs attrs[2];
        uint offsets[2];
        uint keys[2 * kTileCount];
        uint primitives[2 * kTileCount];
        raster::FastGSForwardStatus status;
    };

    template <class... Lens>
    cudaError_t preprocess(Buffers& b, uint count, Lens... lens) {
        forward::preprocess_single_pass_cu<1, false, true, Lens...><<<1, raster::config::block_size_preprocess>>>(
            b.means, b.scales, b.rotations, b.opacities, b.sh, nullptr, nullptr, 0, 0,
            b.w2c, &b.camera, &b.scan, &b.scan_tile, nullptr, nullptr, b.work, b.visible,
            b.depth_keys, nullptr, b.counts, b.bounds, b.geometry, b.attrs, nullptr,
            count, count, 1, kGrid, kGrid, 0, 1.0f, 1.0f, 0.0f, 0.0f,
            -1024.0f, 1024.0f, -1024.0f, 1024.0f, 0.1f, 10.0f, false, 1.0f, false, false,
            nullptr, lens...);
        const auto launch = cudaGetLastError();
        return launch == cudaSuccess ? cudaDeviceSynchronize() : launch;
    }

    template <class... LensTiles>
    cudaError_t emit(Buffers& b, uint count, LensTiles... tiles) {
        forward::create_instances_cu<uint, true, false><<<1, raster::config::block_size_create_instances>>>(
            b.counts, b.offsets, b.depth_keys, b.bounds, b.geometry, b.attrs, b.visible, b.work,
            b.keys, b.primitives, &b.status, kGrid, count, 2 * kTileCount, tiles...);
        const auto launch = cudaGetLastError();
        return launch == cudaSuccess ? cudaDeviceSynchronize() : launch;
    }

    TEST(FastGSTileCullingBoundary, ProductionCountAndEmitAgreeAcrossKernelLaunches) {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
            GTEST_SKIP() << "CUDA device required";

        Buffers* device = nullptr;
        ASSERT_EQ(cudaMallocManaged(&device, sizeof(Buffers)), cudaSuccess);
        const std::unique_ptr<Buffers, decltype([](Buffers* p) { cudaFree(p); })> storage(device);
        auto& b = *storage;
        raster::ForwardNativeLens<raster::NativeLens> native_lens{};
        native_lens.kind = raster::ProjectionKind::DistortedPerspective;
        native_lens.domain_limit = 1024.0f;
        for (const bool native : {false, true}) {
            for (const bool transpose : {false, true}) {
                for (const bool cooperative : {false, true}) {
                    SCOPED_TRACE(::testing::Message() << "native=" << native << ", transpose=" << transpose
                                                      << ", cooperative=" << cooperative);
                    b = {};
                    // The upper endpoint in the first row is one ULP below x=32
                    // with fused multiply-add, and exactly x=32 with two roundings.
                    constexpr float center = 0x1.f7519ep+2f;
                    constexpr float long_scale = 0x1.05bda6p+1f;
                    constexpr float short_scale = 0x1.40b512p+0f;
                    b.means[0] = transpose ? make_float3(19.5f, center, 1.0f) : make_float3(center, 19.5f, 1.0f);
                    b.scales[0] = transpose ? make_float3(short_scale, long_scale, -8.0f)
                                            : make_float3(long_scale, short_scale, -8.0f);
                    // A long-tail splat in the same warp selects cooperative emit for the boundary splat.
                    b.means[1] = make_float3(400.0f, 400.0f, 1.0f);
                    b.scales[1] = make_float3(4.6f, 4.6f, -8.0f);
                    b.rotations[0] = b.rotations[1] = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
                    b.opacities[0] = b.opacities[1] = 2.0f;
                    b.w2c[0] = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
                    b.w2c[1] = make_float4(0.0f, 1.0f, 0.0f, 0.0f);
                    b.w2c[2] = make_float4(0.0f, 0.0f, 1.0f, 0.0f);
                    const uint count = cooperative ? 2 : 1;
                    ASSERT_EQ(native ? preprocess(b, count, native_lens) : preprocess(b, count), cudaSuccess);
                    ASSERT_EQ(b.scan.n_visible, count);
                    const auto boundary = b.bounds[0];
                    const int width = boundary.y - boundary.x;
                    const int height = boundary.w - boundary.z;
                    ASSERT_EQ(height <= width, !transpose);
                    ASSERT_LT(std::min(width, height), 32);
                    // Use a wider, conservative bound for emission so it takes the
                    // ellipse path even when every tile in the count box was hit.
                    if (transpose)
                        ++b.bounds[0].w;
                    else
                        ++b.bounds[0].y;
                    if (cooperative) {
                        const auto companion = b.bounds[1];
                        ASSERT_GE(std::min(companion.y - companion.x, companion.w - companion.z), 32);
                    }

                    // Give each emitter a whole grid's worth of slots. Valid keys count even
                    // beyond the preprocess count, and native invalid-fill keys are excluded.
                    b.offsets[0] = kTileCount;
                    b.offsets[1] = 2 * kTileCount;
                    std::fill_n(b.keys, 2 * kTileCount, kEmpty);
                    ASSERT_EQ(native ? emit(b, count, raster::NativeLensTiles{}) : emit(b, count), cudaSuccess);
                    std::vector<uint> actual;
                    for (uint slot = 0; slot < kTileCount; ++slot) {
                        if (b.keys[slot] < kTileCount) {
                            EXPECT_EQ(b.primitives[slot], 0u);
                            actual.push_back(b.keys[slot]);
                        }
                    }
                    std::array<uint, 6> expected{0, 1, 2, kGrid, kGrid + 1, kGrid + 2};
                    if (transpose) {
                        for (auto& tile : expected)
                            tile = (tile % kGrid) * kGrid + tile / kGrid;
                    }
                    EXPECT_EQ(b.counts[0], expected.size());
                    EXPECT_EQ(actual, (std::vector<uint>{expected.begin(), expected.end()}));
                }
            }
        }
    }
} // namespace
