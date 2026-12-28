/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "bilateral_grid_sampling.cuh"
#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include <cassert>
#include <cuda_runtime.h>

#include "kernel_stream.hpp"

namespace lfs::training::kernels {

    constexpr int BLOCK_SIZE = 256;

    __device__ __forceinline__ float finalize_bilateral_channel(const float v, const bool clamp_01) {
        const float safe = isfinite(v) ? v : 0.5f;
        return clamp_01 ? fminf(1.0f, fmaxf(0.0f, safe)) : safe;
    }

    template <bool kCHW, bool ExposureChroma, bool Mapped, typename Source>
    __device__ __forceinline__ void slice_forward_pixel(
        const float* __restrict__ grid,
        const FloatImageView& rgb,
        const MutableFloatImageView& output,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset,
        const GridCoordinates& coords, const bool clamp_01, const Source& source, GridRegion region = {}) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= h * w)
            return;
        const int hi = idx / w;
        const int wi = idx - hi * w;

        const float3 color = finite_or(source(load_rgb<kCHW>(rgb, idx, h * w), wi, hi, w, h), 0.5f);
        const GridCell cell = locate_grid_cell<Mapped>(
            coords, color, wi * region.stride, hi * region.stride + region.y_offset,
            region.full_width > 0 ? region.full_width : w, region.full_height > 0 ? region.full_height : h, L, H, W);
        const float3 out = apply_grid<ExposureChroma>(GridSampler(grid, shared_offset, cell, L, H, W), color);

        // Recomputed instead of kept alive across the slice: saves registers.
        const size_t p = blockIdx.x * blockDim.x + threadIdx.x;
        const size_t n = static_cast<size_t>(h) * static_cast<size_t>(w);
        output.store(rgb_index<kCHW>(p, n, 0), finalize_bilateral_channel(out.x, clamp_01));
        output.store(rgb_index<kCHW>(p, n, 1), finalize_bilateral_channel(out.y, clamp_01));
        output.store(rgb_index<kCHW>(p, n, 2), finalize_bilateral_channel(out.z, clamp_01));
    }

    template <bool kCHW, bool ExposureChroma, bool Mapped>
    __global__ __launch_bounds__(BLOCK_SIZE, 4) void bilateral_grid_slice_forward_kernel(
        const float* __restrict__ grid,
        FloatImageView rgb,
        MutableFloatImageView output,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset, GridCoordinates coords, const bool clamp_01, GridRegion region) {
        slice_forward_pixel<kCHW, ExposureChroma, Mapped>(
            grid, rgb, output, L, H, W, h, w, shared_offset, coords, clamp_01, PlainPixel{}, region);
    }

    // Fused PPISP -> BilateralGrid CHW forward kernel: eliminates intermediate FP16 image
    // roundtrip between PPISP and BilateralGrid while keeping <=64 regs (4 blocks/SM on SM89).
    template <bool ExposureChroma, bool Mapped>
    __global__ __launch_bounds__(BLOCK_SIZE, 4) void ppisp_bilateral_slice_forward_chw_kernel(
        const PPISPParamsView ppisp,
        const float* __restrict__ grid,
        FloatImageView raw_rgb,
        MutableFloatImageView output,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset,
        GridCoordinates coords,
        const bool clamp_01) {
        __shared__ PPISPBlockConstants s_c;
        if (threadIdx.x == 0)
            load_ppisp_block_constants(ppisp, s_c);
        __syncthreads();
        slice_forward_pixel<true, ExposureChroma, Mapped>(
            grid, raw_rgb, output, L, H, W, h, w, shared_offset, coords, clamp_01,
            PPISPPixel{s_c, ppisp.camera_idx, ppisp.frame_idx});
    }

    static void check_slice_forward(const FloatImageView& rgb, const MutableFloatImageView& output,
                                    const int L, const int H, const int W, const int h, const int w) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        LFS_ASSERT_MSG(static_cast<bool>(rgb) && static_cast<bool>(output),
                       "BilateralGrid forward requires valid input and output image pointers");
        LFS_ASSERT_MSG(!(rgb.data == output.data && rgb.fp16 != output.fp16),
                       "BilateralGrid forward does not support mixed-width in-place aliasing");
    }

    void launch_bilateral_grid_slice_forward(
        const float* grid, FloatImageView rgb, MutableFloatImageView output,
        int L, int H, int W, int h, int w,
        const float* shared_offset, BilateralSliceMode mode,
        cudaStream_t stream, GridCoordinates coords, bool clamp_01, GridRegion region) {
        check_slice_forward(rgb, output, L, H, W, h, w);
        if (region.full_width || region.full_height || region.y_offset || region.stride != 1) {
            LFS_ASSERT_MSG(!coords.uv && region.stride > 0 && region.y_offset >= 0 &&
                               (w - 1LL) * region.stride < region.full_width &&
                               (h - 1LL) * region.stride + region.y_offset < region.full_height,
                           "BilateralGrid region exceeds the full image");
        }
        stream = resolve_stream(stream);
        const int blocks = (h * w + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const auto launch = [&]<bool kCHW, bool ExposureChroma, bool Mapped>() {
            bilateral_grid_slice_forward_kernel<kCHW, ExposureChroma, Mapped><<<blocks, BLOCK_SIZE, 0, stream>>>(
                grid, rgb, output, L, H, W, h, w, shared_offset, coords, clamp_01, region);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_forward");
        };
        dispatch_flags(launch, mode.chw, mode.exposure_chroma, coords.uv != nullptr);
    }

    void launch_ppisp_bilateral_slice_forward_chw(
        PPISPParamsView ppisp,
        const float* grid, FloatImageView raw_rgb, MutableFloatImageView output,
        int L, int H, int W, int h, int w,
        const float* shared_offset, bool exposure_chroma,
        cudaStream_t stream, GridCoordinates coords, bool clamp_01) {
        check_slice_forward(raw_rgb, output, L, H, W, h, w);
        stream = resolve_stream(stream);
        const int blocks = (h * w + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const auto launch = [&]<bool ExposureChroma, bool Mapped>() {
            ppisp_bilateral_slice_forward_chw_kernel<ExposureChroma, Mapped><<<blocks, BLOCK_SIZE, 0, stream>>>(
                ppisp, grid, raw_rgb, output, L, H, W, h, w, shared_offset, coords, clamp_01);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.ppisp_slice_forward_chw");
        };
        dispatch_flags(launch, exposure_chroma, coords.uv != nullptr);
    }

} // namespace lfs::training::kernels
