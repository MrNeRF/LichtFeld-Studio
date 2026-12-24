/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "bilateral_coordinates.cuh"
#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "lfs/core/memory_ops.cuh"
#include "ppisp_math.cuh"
#include <cassert>
#include <cuda_runtime.h>

#include "kernel_stream.hpp"

namespace lfs::training::kernels {

    using namespace lfs::core;

    constexpr int BLOCK_SIZE = 256;

    // HWC layout forward kernel
    __device__ __forceinline__ float load_grid_offset(const float* __restrict__ shared_offset, int ci) {
        return shared_offset ? shared_offset[ci] : 0.0f;
    }

    __device__ __forceinline__ float finalize_bilateral_channel(const float v, const bool clamp_01) {
        const float safe = isfinite(v) ? v : 0.5f;
        return clamp_01 ? fminf(1.0f, fmaxf(0.0f, safe)) : safe;
    }

    template <bool Mapped>
    __global__ __launch_bounds__(BLOCK_SIZE, 4) void bilateral_grid_slice_forward_kernel(
        const float* __restrict__ grid,
        FloatImageView rgb,
        MutableFloatImageView output,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset, GridCoordinates coords, const bool clamp_01) {

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= h * w)
            return;

        const int hi = idx / w;
        const int wi = idx - hi * w;
        const size_t rgb_idx = static_cast<size_t>(idx) * 3u;

        const float r_raw = rgb.load(rgb_idx + 0u);
        const float g_raw = rgb.load(rgb_idx + 1u);
        const float b_raw = rgb.load(rgb_idx + 2u);
        const float sr = isfinite(r_raw) ? r_raw : 0.5f;
        const float sg = isfinite(g_raw) ? g_raw : 0.5f;
        const float sb = isfinite(b_raw) ? b_raw : 0.5f;
        float dr = 0.0f, dg = 0.0f, db = 0.0f;

        const auto position = grid_position<Mapped>(coords, wi, hi, w, h, W, H);
        const float x = position.x, y = position.y;
        const float guidance = fminf(1.0f, fmaxf(0.0f, kC2G_r * sr + kC2G_g * sg + kC2G_b * sb));
        const float z = guidance * (L - 1);

        const int x0 = floorf(x), y0 = floorf(y);
        int z0 = floorf(z);
        const int x1 = Mapped && coords.periodic ? (x0 + 1) % W : min(x0 + 1, W - 1);
        const int y1 = min(y0 + 1, H - 1);
        int z1 = z0 + 1;
        z0 = min(max(z0, 0), L - 1);
        z1 = min(max(z1, 0), L - 1);

        const float fx = x - x0, fy = y - y0, fz = z - z0;
        const float w00 = (1.0f - fx) * (1.0f - fy);
        const float w01 = fx * (1.0f - fy);
        const float w10 = (1.0f - fx) * fy;
        const float w11 = fx * fy;
        const int hw_grid = H * W;
        const int lhw_grid = L * hw_grid;
        const int r0 = y0 * W, r1 = y1 * W;
        const int z0_base = z0 * hw_grid;
        const int z1_base = z1 * hw_grid;

#pragma unroll
        for (int ci = 0; ci < 12; ++ci) {
            const int c_base = ci * lhw_grid;
            const int b0 = c_base + z0_base;
            const int b1 = c_base + z1_base;
            const float c0 = w00 * load_ro(&grid[b0 + r0 + x0]) + w01 * load_ro(&grid[b0 + r0 + x1]) +
                             w10 * load_ro(&grid[b0 + r1 + x0]) + w11 * load_ro(&grid[b0 + r1 + x1]);
            const float c1 = w00 * load_ro(&grid[b1 + r0 + x0]) + w01 * load_ro(&grid[b1 + r0 + x1]) +
                             w10 * load_ro(&grid[b1 + r1 + x0]) + w11 * load_ro(&grid[b1 + r1 + x1]);
            const float val = c0 + (c1 - c0) * fz + load_grid_offset(shared_offset, ci);

            const int si = ci % 4, di = ci / 4;
            (di == 0 ? dr : di == 1 ? dg
                                    : db) += val *
                                             (si == 0 ? sr : si == 1 ? sg
                                                         : si == 2   ? sb
                                                                     : 1.0f);
        }

        output.store(rgb_idx + 0u, finalize_bilateral_channel(dr, clamp_01));
        output.store(rgb_idx + 1u, finalize_bilateral_channel(dg, clamp_01));
        output.store(rgb_idx + 2u, finalize_bilateral_channel(db, clamp_01));
    }

    void launch_bilateral_grid_slice_forward(
        const float* grid, FloatImageView rgb, MutableFloatImageView output,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream, GridCoordinates coords, bool clamp_01) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        LFS_ASSERT_MSG(static_cast<bool>(rgb) && static_cast<bool>(output),
                       "BilateralGrid forward requires valid input and output image pointers");
        LFS_ASSERT_MSG(!(rgb.data == output.data && rgb.fp16 != output.fp16),
                       "BilateralGrid forward does not support mixed-width in-place aliasing");
        stream = resolve_stream(stream);

        const int blocks = (h * w + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const auto launch = [&]<bool Mapped>() {
            bilateral_grid_slice_forward_kernel<Mapped><<<blocks, BLOCK_SIZE, 0, stream>>>(
                grid, rgb, output, L, H, W, h, w, shared_offset, coords, clamp_01);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_forward");
        };
        if (coords.uv)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    }

    // CHW layout forward kernel
    template <bool Mapped>
    __global__ __launch_bounds__(BLOCK_SIZE, 4) void bilateral_grid_slice_forward_chw_kernel(
        const float* __restrict__ grid,
        FloatImageView rgb,
        MutableFloatImageView output,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset, GridCoordinates coords, const bool clamp_01) {

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int hw = h * w;
        if (idx >= hw)
            return;

        const int hi = idx / w;
        const int wi = idx - hi * w;

        const size_t n = static_cast<size_t>(hw);
        const size_t p = static_cast<size_t>(idx);
        const float r_raw = rgb.load(p);
        const float g_raw = rgb.load(n + p);
        const float b_raw = rgb.load(2u * n + p);
        const float sr = isfinite(r_raw) ? r_raw : 0.5f;
        const float sg = isfinite(g_raw) ? g_raw : 0.5f;
        const float sb = isfinite(b_raw) ? b_raw : 0.5f;
        float dr = 0.0f, dg = 0.0f, db = 0.0f;

        const auto position = grid_position<Mapped>(coords, wi, hi, w, h, W, H);
        const float x = position.x, y = position.y;
        const float guidance = fminf(1.0f, fmaxf(0.0f, kC2G_r * sr + kC2G_g * sg + kC2G_b * sb));
        const float z = guidance * (L - 1);

        const int x0 = floorf(x), y0 = floorf(y);
        int z0 = floorf(z);
        const int x1 = Mapped && coords.periodic ? (x0 + 1) % W : min(x0 + 1, W - 1);
        const int y1 = min(y0 + 1, H - 1);
        int z1 = z0 + 1;
        z0 = min(max(z0, 0), L - 1);
        z1 = min(max(z1, 0), L - 1);

        const float fx = x - x0, fy = y - y0, fz = z - z0;
        const float w00 = (1.0f - fx) * (1.0f - fy);
        const float w01 = fx * (1.0f - fy);
        const float w10 = (1.0f - fx) * fy;
        const float w11 = fx * fy;
        const int hw_grid = H * W;
        const int lhw_grid = L * hw_grid;
        const int r0 = y0 * W, r1 = y1 * W;
        const int z0_base = z0 * hw_grid;
        const int z1_base = z1 * hw_grid;

#pragma unroll
        for (int ci = 0; ci < 12; ++ci) {
            const int c_base = ci * lhw_grid;
            const int b0 = c_base + z0_base;
            const int b1 = c_base + z1_base;
            const float c0 = w00 * load_ro(&grid[b0 + r0 + x0]) + w01 * load_ro(&grid[b0 + r0 + x1]) +
                             w10 * load_ro(&grid[b0 + r1 + x0]) + w11 * load_ro(&grid[b0 + r1 + x1]);
            const float c1 = w00 * load_ro(&grid[b1 + r0 + x0]) + w01 * load_ro(&grid[b1 + r0 + x1]) +
                             w10 * load_ro(&grid[b1 + r1 + x0]) + w11 * load_ro(&grid[b1 + r1 + x1]);
            const float val = c0 + (c1 - c0) * fz + load_grid_offset(shared_offset, ci);

            const int si = ci % 4, di = ci / 4;
            (di == 0 ? dr : di == 1 ? dg
                                    : db) += val *
                                             (si == 0 ? sr : si == 1 ? sg
                                                         : si == 2   ? sb
                                                                     : 1.0f);
        }

        output.store(p, finalize_bilateral_channel(dr, clamp_01));
        output.store(n + p, finalize_bilateral_channel(dg, clamp_01));
        output.store(2u * n + p, finalize_bilateral_channel(db, clamp_01));
    }

    void launch_bilateral_grid_slice_forward_chw(
        const float* grid, FloatImageView rgb, MutableFloatImageView output,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream, GridCoordinates coords, bool clamp_01) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        LFS_ASSERT_MSG(static_cast<bool>(rgb) && static_cast<bool>(output),
                       "BilateralGrid forward requires valid input and output image pointers");
        LFS_ASSERT_MSG(!(rgb.data == output.data && rgb.fp16 != output.fp16),
                       "BilateralGrid forward does not support mixed-width in-place aliasing");
        stream = resolve_stream(stream);

        const int blocks = (h * w + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const auto launch = [&]<bool Mapped>() {
            bilateral_grid_slice_forward_chw_kernel<Mapped><<<blocks, BLOCK_SIZE, 0, stream>>>(
                grid, rgb, output, L, H, W, h, w, shared_offset, coords, clamp_01);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_forward_chw");
        };
        if (coords.uv)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    }

    __device__ __forceinline__ float sample_ec_channel(
        const float* __restrict__ grid,
        const int lhw_grid, const int z0_base, const int z1_base,
        const int r0, const int r1, const int x0, const int x1,
        const float w00, const float w01, const float w10, const float w11,
        const float fz, const float* __restrict__ shared_offset, const int ci) {
        const int c_base = ci * lhw_grid;
        const int b0 = c_base + z0_base;
        const int b1 = c_base + z1_base;
        const float c0 = w00 * load_ro(&grid[b0 + r0 + x0]) + w01 * load_ro(&grid[b0 + r0 + x1]) +
                         w10 * load_ro(&grid[b0 + r1 + x0]) + w11 * load_ro(&grid[b0 + r1 + x1]);
        const float c1 = w00 * load_ro(&grid[b1 + r0 + x0]) + w01 * load_ro(&grid[b1 + r0 + x1]) +
                         w10 * load_ro(&grid[b1 + r1 + x0]) + w11 * load_ro(&grid[b1 + r1 + x1]);
        return c0 + (c1 - c0) * fz + load_grid_offset(shared_offset, ci);
    }

    __device__ __forceinline__ void sample_and_apply_exposure_chroma(
        const float* __restrict__ grid,
        const int L, const int H, const int W,
        const int x0, const int y0, const int z0,
        const int x1, const int y1, const int z1,
        const float fx, const float fy, const float fz,
        const float* __restrict__ shared_offset,
        const float sr, const float sg, const float sb,
        float& dr, float& dg, float& db) {
        const float w00 = (1.0f - fx) * (1.0f - fy);
        const float w01 = fx * (1.0f - fy);
        const float w10 = (1.0f - fx) * fy;
        const float w11 = fx * fy;
        const int hw_grid = H * W;
        const int lhw_grid = L * hw_grid;
        const int r0 = y0 * W, r1 = y1 * W;
        const int z0_base = z0 * hw_grid;
        const int z1_base = z1 * hw_grid;

        const float ev = sample_ec_channel(
            grid, lhw_grid, z0_base, z1_base, r0, r1, x0, x1, w00, w01, w10, w11, fz, shared_offset, 0);
        float3 rgb_exp;
        ppisp_apply_exposure(make_float3(sr, sg, sb), ev, rgb_exp);

        ColorPPISPParams params;
        params.b = make_float2(
            sample_ec_channel(grid, lhw_grid, z0_base, z1_base, r0, r1, x0, x1, w00, w01, w10, w11, fz, shared_offset, 1),
            sample_ec_channel(grid, lhw_grid, z0_base, z1_base, r0, r1, x0, x1, w00, w01, w10, w11, fz, shared_offset, 2));
        params.r = make_float2(
            sample_ec_channel(grid, lhw_grid, z0_base, z1_base, r0, r1, x0, x1, w00, w01, w10, w11, fz, shared_offset, 3),
            sample_ec_channel(grid, lhw_grid, z0_base, z1_base, r0, r1, x0, x1, w00, w01, w10, w11, fz, shared_offset, 4));
        params.g = make_float2(
            sample_ec_channel(grid, lhw_grid, z0_base, z1_base, r0, r1, x0, x1, w00, w01, w10, w11, fz, shared_offset, 5),
            sample_ec_channel(grid, lhw_grid, z0_base, z1_base, r0, r1, x0, x1, w00, w01, w10, w11, fz, shared_offset, 6));
        params.n = make_float2(
            sample_ec_channel(grid, lhw_grid, z0_base, z1_base, r0, r1, x0, x1, w00, w01, w10, w11, fz, shared_offset, 7),
            sample_ec_channel(grid, lhw_grid, z0_base, z1_base, r0, r1, x0, x1, w00, w01, w10, w11, fz, shared_offset, 8));

        float3 rgb_out;
        ppisp_apply_color_correction(rgb_exp, &params, rgb_out);
        dr = rgb_out.x;
        dg = rgb_out.y;
        db = rgb_out.z;
    }

    template <bool Mapped>
    __global__ __launch_bounds__(BLOCK_SIZE, 4) void bilateral_grid_slice_forward_exposure_chroma_kernel(
        const float* __restrict__ grid,
        FloatImageView rgb,
        MutableFloatImageView output,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset, GridCoordinates coords, const bool clamp_01) {

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= h * w)
            return;

        const int hi = idx / w;
        const int wi = idx - hi * w;

        float sr, sg, sb;
        {
            const size_t rgb_idx = static_cast<size_t>(idx) * 3u;
            const float r_raw = rgb.load(rgb_idx + 0u);
            const float g_raw = rgb.load(rgb_idx + 1u);
            const float b_raw = rgb.load(rgb_idx + 2u);
            sr = isfinite(r_raw) ? r_raw : 0.5f;
            sg = isfinite(g_raw) ? g_raw : 0.5f;
            sb = isfinite(b_raw) ? b_raw : 0.5f;
        }

        const auto position = grid_position<Mapped>(coords, wi, hi, w, h, W, H);
        const float x = position.x, y = position.y;
        const float guidance = fminf(1.0f, fmaxf(0.0f, kC2G_r * sr + kC2G_g * sg + kC2G_b * sb));
        const float z = guidance * (L - 1);

        const int x0 = floorf(x), y0 = floorf(y);
        int z0 = floorf(z);
        const int x1 = Mapped && coords.periodic ? (x0 + 1) % W : min(x0 + 1, W - 1);
        const int y1 = min(y0 + 1, H - 1);
        int z1 = z0 + 1;
        z0 = min(max(z0, 0), L - 1);
        z1 = min(max(z1, 0), L - 1);

        const float fx = x - x0, fy = y - y0, fz = z - z0;

        float dr, dg, db;
        sample_and_apply_exposure_chroma(
            grid, L, H, W, x0, y0, z0, x1, y1, z1, fx, fy, fz, shared_offset, sr, sg, sb, dr, dg, db);

        const size_t rgb_idx = static_cast<size_t>(blockIdx.x * blockDim.x + threadIdx.x) * 3u;
        output.store(rgb_idx + 0u, finalize_bilateral_channel(dr, clamp_01));
        output.store(rgb_idx + 1u, finalize_bilateral_channel(dg, clamp_01));
        output.store(rgb_idx + 2u, finalize_bilateral_channel(db, clamp_01));
    }

    void launch_bilateral_grid_slice_forward_exposure_chroma(
        const float* grid, FloatImageView rgb, MutableFloatImageView output,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream, GridCoordinates coords, bool clamp_01) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        LFS_ASSERT_MSG(static_cast<bool>(rgb) && static_cast<bool>(output),
                       "BilateralGrid forward requires valid input and output image pointers");
        LFS_ASSERT_MSG(!(rgb.data == output.data && rgb.fp16 != output.fp16),
                       "BilateralGrid forward does not support mixed-width in-place aliasing");
        stream = resolve_stream(stream);

        const int blocks = (h * w + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const auto launch = [&]<bool Mapped>() {
            bilateral_grid_slice_forward_exposure_chroma_kernel<Mapped><<<blocks, BLOCK_SIZE, 0, stream>>>(
                grid, rgb, output, L, H, W, h, w, shared_offset, coords, clamp_01);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_forward_exposure_chroma");
        };
        if (coords.uv)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    }

    template <bool Mapped>
    __global__ __launch_bounds__(BLOCK_SIZE, 4) void bilateral_grid_slice_forward_exposure_chroma_chw_kernel(
        const float* __restrict__ grid,
        FloatImageView rgb,
        MutableFloatImageView output,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset, GridCoordinates coords, const bool clamp_01) {

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int hw = h * w;
        if (idx >= hw)
            return;

        const int hi = idx / w;
        const int wi = idx - hi * w;

        float sr, sg, sb;
        {
            const size_t n = static_cast<size_t>(hw);
            const size_t p = static_cast<size_t>(idx);
            const float r_raw = rgb.load(p);
            const float g_raw = rgb.load(n + p);
            const float b_raw = rgb.load(2u * n + p);
            sr = isfinite(r_raw) ? r_raw : 0.5f;
            sg = isfinite(g_raw) ? g_raw : 0.5f;
            sb = isfinite(b_raw) ? b_raw : 0.5f;
        }

        const auto position = grid_position<Mapped>(coords, wi, hi, w, h, W, H);
        const float x = position.x, y = position.y;
        const float guidance = fminf(1.0f, fmaxf(0.0f, kC2G_r * sr + kC2G_g * sg + kC2G_b * sb));
        const float z = guidance * (L - 1);

        const int x0 = floorf(x), y0 = floorf(y);
        int z0 = floorf(z);
        const int x1 = Mapped && coords.periodic ? (x0 + 1) % W : min(x0 + 1, W - 1);
        const int y1 = min(y0 + 1, H - 1);
        int z1 = z0 + 1;
        z0 = min(max(z0, 0), L - 1);
        z1 = min(max(z1, 0), L - 1);

        const float fx = x - x0, fy = y - y0, fz = z - z0;

        float dr, dg, db;
        sample_and_apply_exposure_chroma(
            grid, L, H, W, x0, y0, z0, x1, y1, z1, fx, fy, fz, shared_offset, sr, sg, sb, dr, dg, db);

        const size_t n = static_cast<size_t>(h) * static_cast<size_t>(w);
        const size_t p = static_cast<size_t>(blockIdx.x * blockDim.x + threadIdx.x);
        output.store(p, finalize_bilateral_channel(dr, clamp_01));
        output.store(n + p, finalize_bilateral_channel(dg, clamp_01));
        output.store(2u * n + p, finalize_bilateral_channel(db, clamp_01));
    }

    void launch_bilateral_grid_slice_forward_exposure_chroma_chw(
        const float* grid, FloatImageView rgb, MutableFloatImageView output,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream, GridCoordinates coords, bool clamp_01) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        LFS_ASSERT_MSG(static_cast<bool>(rgb) && static_cast<bool>(output),
                       "BilateralGrid forward requires valid input and output image pointers");
        LFS_ASSERT_MSG(!(rgb.data == output.data && rgb.fp16 != output.fp16),
                       "BilateralGrid forward does not support mixed-width in-place aliasing");
        stream = resolve_stream(stream);

        const int blocks = (h * w + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const auto launch = [&]<bool Mapped>() {
            bilateral_grid_slice_forward_exposure_chroma_chw_kernel<Mapped><<<blocks, BLOCK_SIZE, 0, stream>>>(
                grid, rgb, output, L, H, W, h, w, shared_offset, coords, clamp_01);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_forward_exposure_chroma_chw");
        };
        if (coords.uv)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    }

    // Fused PPISP -> BilateralGrid CHW forward kernel: eliminates intermediate FP16 image
    // roundtrip between PPISP and BilateralGrid while keeping <=64 regs (4 blocks/SM on SM89).
    template <bool Mapped, bool kExposureChroma>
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
        if (threadIdx.x == 0) {
            ppisp_load_block_constants(
                ppisp.exposure,
                reinterpret_cast<const VignettingChannelParams*>(ppisp.vignetting),
                reinterpret_cast<const ColorPPISPParams*>(ppisp.color),
                reinterpret_cast<const CRFPPISPChannelParams*>(ppisp.crf),
                ppisp.camera_idx, ppisp.frame_idx, s_c);
        }
        __syncthreads();

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int hw = h * w;
        if (idx >= hw)
            return;

        const int hi = idx / w;
        const int wi = idx - hi * w;
        float3 rgb;
        {
            const size_t n = static_cast<size_t>(hw);
            const size_t p = static_cast<size_t>(idx);
            rgb = make_float3(raw_rgb.load(p), raw_rgb.load(n + p), raw_rgb.load(2u * n + p));
        }

        const float max_res = fmaxf(static_cast<float>(w), static_cast<float>(h));
        const float2 uv = make_float2(
            __fdividef(static_cast<float>(wi) + 0.5f - static_cast<float>(w) * 0.5f, max_res),
            __fdividef(static_cast<float>(hi) + 0.5f - static_cast<float>(h) * 0.5f, max_res));
        rgb = ppisp_apply_forward_precomputed(rgb, s_c, uv, ppisp.camera_idx, ppisp.frame_idx);

        const float sr = isfinite(rgb.x) ? rgb.x : 0.5f;
        const float sg = isfinite(rgb.y) ? rgb.y : 0.5f;
        const float sb = isfinite(rgb.z) ? rgb.z : 0.5f;

        const auto position = grid_position<Mapped>(coords, wi, hi, w, h, W, H);
        const float x = position.x, y = position.y;
        const float guidance = fminf(1.0f, fmaxf(0.0f, kC2G_r * sr + kC2G_g * sg + kC2G_b * sb));
        const float z = guidance * (L - 1);

        const int x0 = floorf(x), y0 = floorf(y);
        int z0 = floorf(z);
        const int x1 = Mapped && coords.periodic ? (x0 + 1) % W : min(x0 + 1, W - 1);
        const int y1 = min(y0 + 1, H - 1);
        int z1 = z0 + 1;
        z0 = min(max(z0, 0), L - 1);
        z1 = min(max(z1, 0), L - 1);

        const float fx = x - x0, fy = y - y0, fz = z - z0;
        float dr = 0.0f, dg = 0.0f, db = 0.0f;
        if constexpr (kExposureChroma) {
            sample_and_apply_exposure_chroma(
                grid, L, H, W, x0, y0, z0, x1, y1, z1, fx, fy, fz, shared_offset, sr, sg, sb, dr, dg, db);
        } else {
            const float w00 = (1.0f - fx) * (1.0f - fy);
            const float w01 = fx * (1.0f - fy);
            const float w10 = (1.0f - fx) * fy;
            const float w11 = fx * fy;
            const int hw_grid = H * W;
            const int lhw_grid = L * hw_grid;
            const int r0 = y0 * W, r1 = y1 * W;
            const int z0_base = z0 * hw_grid;
            const int z1_base = z1 * hw_grid;
#pragma unroll
            for (int ci = 0; ci < 12; ++ci) {
                const int c_base = ci * lhw_grid;
                const int b0 = c_base + z0_base;
                const int b1 = c_base + z1_base;
                const float c0 = w00 * load_ro(&grid[b0 + r0 + x0]) + w01 * load_ro(&grid[b0 + r0 + x1]) +
                                 w10 * load_ro(&grid[b0 + r1 + x0]) + w11 * load_ro(&grid[b0 + r1 + x1]);
                const float c1 = w00 * load_ro(&grid[b1 + r0 + x0]) + w01 * load_ro(&grid[b1 + r0 + x1]) +
                                 w10 * load_ro(&grid[b1 + r1 + x0]) + w11 * load_ro(&grid[b1 + r1 + x1]);
                const float val = c0 + (c1 - c0) * fz + load_grid_offset(shared_offset, ci);
                const int si = ci % 4, di = ci / 4;
                (di == 0 ? dr : di == 1 ? dg
                                        : db) += val *
                                                 (si == 0 ? sr : si == 1 ? sg
                                                             : si == 2   ? sb
                                                                         : 1.0f);
            }
        }

        const size_t n = static_cast<size_t>(h) * static_cast<size_t>(w);
        const size_t p = static_cast<size_t>(blockIdx.x * blockDim.x + threadIdx.x);
        output.store(p, finalize_bilateral_channel(dr, clamp_01));
        output.store(n + p, finalize_bilateral_channel(dg, clamp_01));
        output.store(2u * n + p, finalize_bilateral_channel(db, clamp_01));
    }

    void launch_ppisp_bilateral_slice_forward_chw(
        PPISPParamsView ppisp,
        const float* grid, FloatImageView raw_rgb, MutableFloatImageView output,
        int L, int H, int W, int h, int w,
        const float* shared_offset, bool exposure_chroma,
        cudaStream_t stream, GridCoordinates coords, bool clamp_01) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        LFS_ASSERT_MSG(static_cast<bool>(raw_rgb) && static_cast<bool>(output),
                       "Fused PPISP+BilateralGrid forward requires valid input and output image pointers");
        LFS_ASSERT_MSG(!(raw_rgb.data == output.data && raw_rgb.fp16 != output.fp16),
                       "Fused PPISP+BilateralGrid forward does not support mixed-width in-place aliasing");
        stream = resolve_stream(stream);
        const int blocks = (h * w + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const auto launch = [&]<bool Mapped, bool EC>() {
            ppisp_bilateral_slice_forward_chw_kernel<Mapped, EC><<<blocks, BLOCK_SIZE, 0, stream>>>(
                ppisp, grid, raw_rgb, output, L, H, W, h, w, shared_offset, coords, clamp_01);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.ppisp_slice_forward_chw");
        };
        const auto dispatch_ec = [&]<bool Mapped>() {
            if (exposure_chroma)
                launch.template operator()<Mapped, true>();
            else
                launch.template operator()<Mapped, false>();
        };
        if (coords.uv)
            dispatch_ec.template operator()<true>();
        else
            dispatch_ec.template operator()<false>();
    }

} // namespace lfs::training::kernels
