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
    __global__ void bilateral_grid_slice_forward_kernel(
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
        const int wi = idx % w;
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

#pragma unroll
        for (int ci = 0; ci < 12; ++ci) {
            const int base = ci * L * H * W;
            const float v000 = load_ro(&grid[base + (z0 * H + y0) * W + x0]);
            const float v001 = load_ro(&grid[base + (z0 * H + y0) * W + x1]);
            const float v010 = load_ro(&grid[base + (z0 * H + y1) * W + x0]);
            const float v011 = load_ro(&grid[base + (z0 * H + y1) * W + x1]);
            const float v100 = load_ro(&grid[base + (z1 * H + y0) * W + x0]);
            const float v101 = load_ro(&grid[base + (z1 * H + y0) * W + x1]);
            const float v110 = load_ro(&grid[base + (z1 * H + y1) * W + x0]);
            const float v111 = load_ro(&grid[base + (z1 * H + y1) * W + x1]);

            const float c00 = v000 * (1 - fx) + v001 * fx;
            const float c01 = v010 * (1 - fx) + v011 * fx;
            const float c10 = v100 * (1 - fx) + v101 * fx;
            const float c11 = v110 * (1 - fx) + v111 * fx;
            const float c0 = c00 * (1 - fy) + c01 * fy;
            const float c1 = c10 * (1 - fy) + c11 * fy;
            const float val = c0 * (1 - fz) + c1 * fz + load_grid_offset(shared_offset, ci);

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
    __global__ void bilateral_grid_slice_forward_chw_kernel(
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
        const int wi = idx % w;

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

#pragma unroll
        for (int ci = 0; ci < 12; ++ci) {
            const int base = ci * L * H * W;
            const float v000 = load_ro(&grid[base + (z0 * H + y0) * W + x0]);
            const float v001 = load_ro(&grid[base + (z0 * H + y0) * W + x1]);
            const float v010 = load_ro(&grid[base + (z0 * H + y1) * W + x0]);
            const float v011 = load_ro(&grid[base + (z0 * H + y1) * W + x1]);
            const float v100 = load_ro(&grid[base + (z1 * H + y0) * W + x0]);
            const float v101 = load_ro(&grid[base + (z1 * H + y0) * W + x1]);
            const float v110 = load_ro(&grid[base + (z1 * H + y1) * W + x0]);
            const float v111 = load_ro(&grid[base + (z1 * H + y1) * W + x1]);

            const float c00 = v000 * (1 - fx) + v001 * fx;
            const float c01 = v010 * (1 - fx) + v011 * fx;
            const float c10 = v100 * (1 - fx) + v101 * fx;
            const float c11 = v110 * (1 - fx) + v111 * fx;
            const float c0 = c00 * (1 - fy) + c01 * fy;
            const float c1 = c10 * (1 - fy) + c11 * fy;
            const float val = c0 * (1 - fz) + c1 * fz + load_grid_offset(shared_offset, ci);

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

    __device__ __forceinline__ void sample_exposure_chroma_grid(
        const float* __restrict__ grid,
        const int L, const int H, const int W,
        const int x0, const int y0, const int z0,
        const int x1, const int y1, const int z1,
        const float fx, const float fy, const float fz,
        const float* __restrict__ shared_offset,
        float* __restrict__ sampled) {
#pragma unroll
        for (int ci = 0; ci < 9; ++ci) {
            const int base = ci * L * H * W;
            const float v000 = load_ro(&grid[base + (z0 * H + y0) * W + x0]);
            const float v001 = load_ro(&grid[base + (z0 * H + y0) * W + x1]);
            const float v010 = load_ro(&grid[base + (z0 * H + y1) * W + x0]);
            const float v011 = load_ro(&grid[base + (z0 * H + y1) * W + x1]);
            const float v100 = load_ro(&grid[base + (z1 * H + y0) * W + x0]);
            const float v101 = load_ro(&grid[base + (z1 * H + y0) * W + x1]);
            const float v110 = load_ro(&grid[base + (z1 * H + y1) * W + x0]);
            const float v111 = load_ro(&grid[base + (z1 * H + y1) * W + x1]);

            const float c00 = v000 * (1 - fx) + v001 * fx;
            const float c01 = v010 * (1 - fx) + v011 * fx;
            const float c10 = v100 * (1 - fx) + v101 * fx;
            const float c11 = v110 * (1 - fx) + v111 * fx;
            const float c0 = c00 * (1 - fy) + c01 * fy;
            const float c1 = c10 * (1 - fy) + c11 * fy;
            sampled[ci] = c0 * (1 - fz) + c1 * fz + load_grid_offset(shared_offset, ci);
        }
    }

    __device__ __forceinline__ void apply_sampled_exposure_chroma(
        const float sr, const float sg, const float sb,
        const float* __restrict__ sampled,
        float& dr, float& dg, float& db) {
        ColorPPISPParams params;
        params.b = make_float2(sampled[1], sampled[2]);
        params.r = make_float2(sampled[3], sampled[4]);
        params.g = make_float2(sampled[5], sampled[6]);
        params.n = make_float2(sampled[7], sampled[8]);

        const float3 rgb_in = make_float3(sr, sg, sb);
        float3 rgb_exp;
        float3 rgb_out;
        ppisp_apply_exposure(rgb_in, sampled[0], rgb_exp);
        ppisp_apply_color_correction(rgb_exp, &params, rgb_out);
        dr = rgb_out.x;
        dg = rgb_out.y;
        db = rgb_out.z;
    }

    template <bool Mapped>
    __global__ void bilateral_grid_slice_forward_exposure_chroma_kernel(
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
        const int wi = idx % w;
        const size_t rgb_idx = static_cast<size_t>(idx) * 3u;

        const float r_raw = rgb.load(rgb_idx + 0u);
        const float g_raw = rgb.load(rgb_idx + 1u);
        const float b_raw = rgb.load(rgb_idx + 2u);
        const float sr = isfinite(r_raw) ? r_raw : 0.5f;
        const float sg = isfinite(g_raw) ? g_raw : 0.5f;
        const float sb = isfinite(b_raw) ? b_raw : 0.5f;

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

        float sampled[9];
        sample_exposure_chroma_grid(grid, L, H, W, x0, y0, z0, x1, y1, z1, fx, fy, fz, shared_offset, sampled);

        float dr, dg, db;
        apply_sampled_exposure_chroma(sr, sg, sb, sampled, dr, dg, db);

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
    __global__ void bilateral_grid_slice_forward_exposure_chroma_chw_kernel(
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
        const int wi = idx % w;

        const size_t n = static_cast<size_t>(hw);
        const size_t p = static_cast<size_t>(idx);
        const float r_raw = rgb.load(p);
        const float g_raw = rgb.load(n + p);
        const float b_raw = rgb.load(2u * n + p);
        const float sr = isfinite(r_raw) ? r_raw : 0.5f;
        const float sg = isfinite(g_raw) ? g_raw : 0.5f;
        const float sb = isfinite(b_raw) ? b_raw : 0.5f;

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

        float sampled[9];
        sample_exposure_chroma_grid(grid, L, H, W, x0, y0, z0, x1, y1, z1, fx, fy, fz, shared_offset, sampled);

        float dr, dg, db;
        apply_sampled_exposure_chroma(sr, sg, sb, sampled, dr, dg, db);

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

} // namespace lfs::training::kernels
