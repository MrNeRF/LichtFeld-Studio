/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "bilateral_coordinates.cuh"
#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "lfs/core/memory_ops.cuh"
#include "ppisp_math_bwd.cuh"
#include <algorithm>
#include <cassert>
#include <cuda_runtime.h>

#include "kernel_stream.hpp"

namespace lfs::training::kernels {

    using namespace lfs::core;

    constexpr int BLOCK_SIZE = 256;

    // HWC layout backward kernel
    __device__ __forceinline__ float load_grid_offset(const float* __restrict__ shared_offset, int ci) {
        return shared_offset ? shared_offset[ci] : 0.0f;
    }

    template <bool Mapped>
    __global__ void bilateral_grid_slice_backward_reference_kernel(
        const float* __restrict__ grid,
        const float* __restrict__ rgb,
        const float* grad_output,
        float* __restrict__ grad_grid,
        float* grad_rgb,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset, GridCoordinates coords) {

        const int wi = threadIdx.x * ((w + blockDim.x - 1) / blockDim.x) + blockIdx.x;
        const int hi = threadIdx.y * ((h + blockDim.y - 1) / blockDim.y) + blockIdx.y;
        if (wi >= w || hi >= h)
            return;

        const int pixel_idx = hi * w + wi;
        const int rgb_offset = pixel_idx * 3;

        const RgbTriplet rgb_val = load_rgb_cs(&rgb[rgb_offset]);
        const float sr = isfinite(rgb_val.r) ? rgb_val.r : 0.5f;
        const float sg = isfinite(rgb_val.g) ? rgb_val.g : 0.5f;
        const float sb = isfinite(rgb_val.b) ? rgb_val.b : 0.5f;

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

        const RgbTriplet grad = load_rgb_cs(&grad_output[rgb_offset]);
        const float dr = isfinite(grad.r) ? grad.r : 0.0f;
        const float dg = isfinite(grad.g) ? grad.g : 0.0f;
        const float db = isfinite(grad.b) ? grad.b : 0.0f;

        float vr = 0.0f, vg = 0.0f, vb = 0.0f;
        const float weights[8] = {
            (1 - fx) * (1 - fy) * (1 - fz), fx * (1 - fy) * (1 - fz),
            (1 - fx) * fy * (1 - fz), fx * fy * (1 - fz),
            (1 - fx) * (1 - fy) * fz, fx * (1 - fy) * fz,
            (1 - fx) * fy * fz, fx * fy * fz};

        float gz_grad = 0.0f;

#pragma unroll
        for (int corner = 0; corner < 8; ++corner) {
            const int xi = (corner & 1) ? x1 : x0;
            const int yi = (corner & 2) ? y1 : y0;
            const int zi = (corner & 4) ? z1 : z0;
            const float wt = weights[corner];
            const float dfdz = ((corner & 1) ? fx : (1 - fx)) *
                               ((corner & 2) ? fy : (1 - fy)) *
                               ((corner & 4) ? 1.0f : -1.0f);

            float trilerp = 0.0f;
#pragma unroll
            for (int ci = 0; ci < 12; ++ci) {
                const int grid_idx = (ci * L + zi) * H * W + yi * W + xi;
                const int si = ci % 4, di = ci / 4;
                const float r_coeff = (si == 0 ? sr : si == 1 ? sg
                                                  : si == 2   ? sb
                                                              : 1.0f);
                const float gout = (di == 0 ? dr : di == 1 ? dg
                                                           : db);
                const float v = load_ro(&grid[grid_idx]) + load_grid_offset(shared_offset, ci);

                if (si < 3)
                    (si == 0 ? vr : si == 1 ? vg
                                            : vb) += v * wt * gout;

                const float grad_weight = r_coeff * gout;
                trilerp += v * grad_weight;
                atomicAdd(grad_grid + grid_idx, wt * grad_weight);
            }
            gz_grad += dfdz * (L - 1) * trilerp;
        }

        gz_grad *= static_cast<float>(z0 != z && z1 != z);
        grad_rgb[rgb_offset + 0] = vr + kC2G_r * gz_grad;
        grad_rgb[rgb_offset + 1] = vg + kC2G_g * gz_grad;
        grad_rgb[rgb_offset + 2] = vb + kC2G_b * gz_grad;
    }

    void launch_bilateral_grid_slice_backward_reference(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream, GridCoordinates coords) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        stream = resolve_stream(stream);

        const dim3 block(16, 16);
        const dim3 grid_dim((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
        const auto launch = [&]<bool Mapped>() {
            bilateral_grid_slice_backward_reference_kernel<Mapped><<<grid_dim, block, 0, stream>>>(
                grid, rgb, grad_output, grad_grid, grad_rgb, L, H, W, h, w, shared_offset, coords);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_reference");
        };
        if (coords.uv)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    }

    // CHW layout backward kernel
    template <bool Mapped>
    __global__ void bilateral_grid_slice_backward_chw_reference_kernel(
        const float* __restrict__ grid,
        const float* __restrict__ rgb,
        const float* grad_output,
        float* __restrict__ grad_grid,
        float* grad_rgb,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset, GridCoordinates coords) {

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int hw = h * w;
        if (idx >= hw)
            return;

        const int hi = idx / w;
        const int wi = idx % w;

        float sr = rgb[0 * hw + idx];
        float sg = rgb[1 * hw + idx];
        float sb = rgb[2 * hw + idx];
        sr = isfinite(sr) ? sr : 0.5f;
        sg = isfinite(sg) ? sg : 0.5f;
        sb = isfinite(sb) ? sb : 0.5f;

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

        float dr = grad_output[0 * hw + idx];
        float dg = grad_output[1 * hw + idx];
        float db = grad_output[2 * hw + idx];
        dr = isfinite(dr) ? dr : 0.0f;
        dg = isfinite(dg) ? dg : 0.0f;
        db = isfinite(db) ? db : 0.0f;

        float vr = 0.0f, vg = 0.0f, vb = 0.0f;
        const float weights[8] = {
            (1 - fx) * (1 - fy) * (1 - fz), fx * (1 - fy) * (1 - fz),
            (1 - fx) * fy * (1 - fz), fx * fy * (1 - fz),
            (1 - fx) * (1 - fy) * fz, fx * (1 - fy) * fz,
            (1 - fx) * fy * fz, fx * fy * fz};
        const int cx[8] = {x0, x1, x0, x1, x0, x1, x0, x1};
        const int cy[8] = {y0, y0, y1, y1, y0, y0, y1, y1};
        const int cz[8] = {z0, z0, z0, z0, z1, z1, z1, z1};
        const float dwdz[8] = {
            -(1 - fx) * (1 - fy), -fx * (1 - fy),
            -(1 - fx) * fy, -fx * fy,
            (1 - fx) * (1 - fy), fx * (1 - fy),
            (1 - fx) * fy, fx * fy};

        float gz_grad = 0.0f;

#pragma unroll
        for (int ci = 0; ci < 12; ++ci) {
            const int si = ci % 4, di = ci / 4;
            const float r_coeff = (si == 0 ? sr : si == 1 ? sg
                                              : si == 2   ? sb
                                                          : 1.0f);
            const float gout = (di == 0 ? dr : di == 1 ? dg
                                                       : db);
            const float grad_base = r_coeff * gout;

#pragma unroll
            for (int corner = 0; corner < 8; ++corner) {
                const int grid_idx = (ci * L + cz[corner]) * H * W + cy[corner] * W + cx[corner];
                const float wt = weights[corner];
                const float v = load_ro(&grid[grid_idx]) + load_grid_offset(shared_offset, ci);

                if (si < 3) {
                    const float contrib = v * wt * gout;
                    if (si == 0)
                        vr += contrib;
                    else if (si == 1)
                        vg += contrib;
                    else
                        vb += contrib;
                }

                atomicAdd(grad_grid + grid_idx, wt * grad_base);
                gz_grad += dwdz[corner] * (L - 1) * v * grad_base;
            }
        }

        gz_grad *= static_cast<float>(z0 != z && z1 != z);
        grad_rgb[0 * hw + idx] = vr + kC2G_r * gz_grad;
        grad_rgb[1 * hw + idx] = vg + kC2G_g * gz_grad;
        grad_rgb[2 * hw + idx] = vb + kC2G_b * gz_grad;
    }

    void launch_bilateral_grid_slice_backward_chw_reference(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream, GridCoordinates coords) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        stream = resolve_stream(stream);

        const int blocks = (h * w + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const auto launch = [&]<bool Mapped>() {
            bilateral_grid_slice_backward_chw_reference_kernel<Mapped><<<blocks, BLOCK_SIZE, 0, stream>>>(
                grid, rgb, grad_output, grad_grid, grad_rgb, L, H, W, h, w, shared_offset, coords);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_chw_reference");
        };
        if (coords.uv)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    }

    __device__ __forceinline__ void sample_exposure_chroma_grid_bwd(
        const float* __restrict__ grid,
        const int L, const int H, const int W,
        const int x0, const int y0, const int z0,
        const int x1, const int y1, const int z1,
        const float fx, const float fy, const float fz,
        const float* __restrict__ shared_offset,
        float* __restrict__ sampled) {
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
        for (int ci = 0; ci < 9; ++ci) {
            const int c_base = ci * lhw_grid;
            const int b0 = c_base + z0_base;
            const int b1 = c_base + z1_base;
            const float c0 = w00 * load_ro(&grid[b0 + r0 + x0]) + w01 * load_ro(&grid[b0 + r0 + x1]) +
                             w10 * load_ro(&grid[b0 + r1 + x0]) + w11 * load_ro(&grid[b0 + r1 + x1]);
            const float c1 = w00 * load_ro(&grid[b1 + r0 + x0]) + w01 * load_ro(&grid[b1 + r0 + x1]) +
                             w10 * load_ro(&grid[b1 + r1 + x0]) + w11 * load_ro(&grid[b1 + r1 + x1]);
            sampled[ci] = c0 + (c1 - c0) * fz + load_grid_offset(shared_offset, ci);
        }
    }

    // Single-pass grid sample + z-slope (c1 - c0) for exposure_chroma rgbgrad: halves grid reads (72 vs 144).
    __device__ __forceinline__ void sample_exposure_chroma_grid_with_dz(
        const float* __restrict__ grid,
        const int L, const int H, const int W,
        const int x0, const int y0, const int z0,
        const int x1, const int y1, const int z1,
        const float fx, const float fy, const float fz,
        const float* __restrict__ shared_offset,
        float* __restrict__ sampled,
        float* __restrict__ ds_dz) {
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
        for (int ci = 0; ci < 9; ++ci) {
            const int c_base = ci * lhw_grid;
            const int b0 = c_base + z0_base;
            const int b1 = c_base + z1_base;
            const float c0 = w00 * load_ro(&grid[b0 + r0 + x0]) + w01 * load_ro(&grid[b0 + r0 + x1]) +
                             w10 * load_ro(&grid[b0 + r1 + x0]) + w11 * load_ro(&grid[b0 + r1 + x1]);
            const float c1 = w00 * load_ro(&grid[b1 + r0 + x0]) + w01 * load_ro(&grid[b1 + r0 + x1]) +
                             w10 * load_ro(&grid[b1 + r1 + x0]) + w11 * load_ro(&grid[b1 + r1 + x1]);
            const float dz = c1 - c0;
            sampled[ci] = c0 + dz * fz + load_grid_offset(shared_offset, ci);
            ds_dz[ci] = dz;
        }
    }

    __device__ __forceinline__ void exposure_chroma_param_vjp(
        const float sr, const float sg, const float sb,
        const float* __restrict__ sampled,
        const float dr, const float dg, const float db,
        float3& grad_rgb_in,
        float* __restrict__ dL_dsampled) {
        ColorPPISPParams params;
        params.b = make_float2(sampled[1], sampled[2]);
        params.r = make_float2(sampled[3], sampled[4]);
        params.g = make_float2(sampled[5], sampled[6]);
        params.n = make_float2(sampled[7], sampled[8]);

        const float3 rgb_in = make_float3(sr, sg, sb);
        float3 rgb_exp;
        ppisp_apply_exposure(rgb_in, sampled[0], rgb_exp);

        const float3 grad_out = make_float3(dr, dg, db);
        ColorPPISPParams grad_color;
        grad_color.b = make_float2(0.0f, 0.0f);
        grad_color.r = make_float2(0.0f, 0.0f);
        grad_color.g = make_float2(0.0f, 0.0f);
        grad_color.n = make_float2(0.0f, 0.0f);

        float3 grad_rgb_exp;
        ppisp_apply_color_correction_bwd(rgb_exp, &params, grad_out, grad_rgb_exp, &grad_color);

        float grad_ev = 0.0f;
        ppisp_apply_exposure_bwd(rgb_in, sampled[0], grad_rgb_exp, grad_rgb_in, grad_ev);

        dL_dsampled[0] = grad_ev;
        dL_dsampled[1] = grad_color.b.x;
        dL_dsampled[2] = grad_color.b.y;
        dL_dsampled[3] = grad_color.r.x;
        dL_dsampled[4] = grad_color.r.y;
        dL_dsampled[5] = grad_color.g.x;
        dL_dsampled[6] = grad_color.g.y;
        dL_dsampled[7] = grad_color.n.x;
        dL_dsampled[8] = grad_color.n.y;
    }

    template <bool Mapped>
    __global__ void bilateral_grid_slice_backward_exposure_chroma_reference_kernel(
        const float* __restrict__ grid,
        const float* __restrict__ rgb,
        const float* grad_output,
        float* __restrict__ grad_grid,
        float* grad_rgb,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset, GridCoordinates coords) {

        const int wi = threadIdx.x * ((w + blockDim.x - 1) / blockDim.x) + blockIdx.x;
        const int hi = threadIdx.y * ((h + blockDim.y - 1) / blockDim.y) + blockIdx.y;
        if (wi >= w || hi >= h)
            return;

        const int pixel_idx = hi * w + wi;
        const int rgb_offset = pixel_idx * 3;

        const RgbTriplet rgb_val = load_rgb_cs(&rgb[rgb_offset]);
        const float sr = isfinite(rgb_val.r) ? rgb_val.r : 0.5f;
        const float sg = isfinite(rgb_val.g) ? rgb_val.g : 0.5f;
        const float sb = isfinite(rgb_val.b) ? rgb_val.b : 0.5f;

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

        const RgbTriplet grad = load_rgb_cs(&grad_output[rgb_offset]);
        const float dr = isfinite(grad.r) ? grad.r : 0.0f;
        const float dg = isfinite(grad.g) ? grad.g : 0.0f;
        const float db = isfinite(grad.b) ? grad.b : 0.0f;

        float sampled[9];
        sample_exposure_chroma_grid_bwd(grid, L, H, W, x0, y0, z0, x1, y1, z1, fx, fy, fz, shared_offset, sampled);

        float3 grad_rgb_in;
        float dL_dsampled[9];
        exposure_chroma_param_vjp(sr, sg, sb, sampled, dr, dg, db, grad_rgb_in, dL_dsampled);

        const float weights[8] = {
            (1 - fx) * (1 - fy) * (1 - fz), fx * (1 - fy) * (1 - fz),
            (1 - fx) * fy * (1 - fz), fx * fy * (1 - fz),
            (1 - fx) * (1 - fy) * fz, fx * (1 - fy) * fz,
            (1 - fx) * fy * fz, fx * fy * fz};

        float gz_grad = 0.0f;

#pragma unroll
        for (int corner = 0; corner < 8; ++corner) {
            const int xi = (corner & 1) ? x1 : x0;
            const int yi = (corner & 2) ? y1 : y0;
            const int zi = (corner & 4) ? z1 : z0;
            const float wt = weights[corner];
            const float dfdz = ((corner & 1) ? fx : (1 - fx)) *
                               ((corner & 2) ? fy : (1 - fy)) *
                               ((corner & 4) ? 1.0f : -1.0f);

            float trilerp = 0.0f;
#pragma unroll
            for (int ci = 0; ci < 9; ++ci) {
                const int grid_idx = (ci * L + zi) * H * W + yi * W + xi;
                const float v = load_ro(&grid[grid_idx]);
                trilerp += v * dL_dsampled[ci];
                atomicAdd(grad_grid + grid_idx, wt * dL_dsampled[ci]);
            }
            gz_grad += dfdz * (L - 1) * trilerp;
        }

        gz_grad *= static_cast<float>(z0 != z && z1 != z);
        grad_rgb[rgb_offset + 0] = grad_rgb_in.x + kC2G_r * gz_grad;
        grad_rgb[rgb_offset + 1] = grad_rgb_in.y + kC2G_g * gz_grad;
        grad_rgb[rgb_offset + 2] = grad_rgb_in.z + kC2G_b * gz_grad;
    }

    void launch_bilateral_grid_slice_backward_exposure_chroma_reference(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream, GridCoordinates coords) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        stream = resolve_stream(stream);

        const dim3 block(16, 16);
        const dim3 grid_dim((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
        const auto launch = [&]<bool Mapped>() {
            bilateral_grid_slice_backward_exposure_chroma_reference_kernel<Mapped><<<grid_dim, block, 0, stream>>>(
                grid, rgb, grad_output, grad_grid, grad_rgb, L, H, W, h, w, shared_offset, coords);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_exposure_chroma_reference");
        };
        if (coords.uv)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    }

    template <bool Mapped>
    __global__ void bilateral_grid_slice_backward_exposure_chroma_chw_reference_kernel(
        const float* __restrict__ grid,
        const float* __restrict__ rgb,
        const float* grad_output,
        float* __restrict__ grad_grid,
        float* grad_rgb,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset, GridCoordinates coords) {

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int hw = h * w;
        if (idx >= hw)
            return;

        const int hi = idx / w;
        const int wi = idx % w;

        float sr = rgb[0 * hw + idx];
        float sg = rgb[1 * hw + idx];
        float sb = rgb[2 * hw + idx];
        sr = isfinite(sr) ? sr : 0.5f;
        sg = isfinite(sg) ? sg : 0.5f;
        sb = isfinite(sb) ? sb : 0.5f;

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

        float dr = grad_output[0 * hw + idx];
        float dg = grad_output[1 * hw + idx];
        float db = grad_output[2 * hw + idx];
        dr = isfinite(dr) ? dr : 0.0f;
        dg = isfinite(dg) ? dg : 0.0f;
        db = isfinite(db) ? db : 0.0f;

        float sampled[9];
        sample_exposure_chroma_grid_bwd(grid, L, H, W, x0, y0, z0, x1, y1, z1, fx, fy, fz, shared_offset, sampled);

        float3 grad_rgb_in;
        float dL_dsampled[9];
        exposure_chroma_param_vjp(sr, sg, sb, sampled, dr, dg, db, grad_rgb_in, dL_dsampled);

        const float weights[8] = {
            (1 - fx) * (1 - fy) * (1 - fz), fx * (1 - fy) * (1 - fz),
            (1 - fx) * fy * (1 - fz), fx * fy * (1 - fz),
            (1 - fx) * (1 - fy) * fz, fx * (1 - fy) * fz,
            (1 - fx) * fy * fz, fx * fy * fz};
        const int cx[8] = {x0, x1, x0, x1, x0, x1, x0, x1};
        const int cy[8] = {y0, y0, y1, y1, y0, y0, y1, y1};
        const int cz[8] = {z0, z0, z0, z0, z1, z1, z1, z1};
        const float dwdz[8] = {
            -(1 - fx) * (1 - fy), -fx * (1 - fy),
            -(1 - fx) * fy, -fx * fy,
            (1 - fx) * (1 - fy), fx * (1 - fy),
            (1 - fx) * fy, fx * fy};

        float gz_grad = 0.0f;

#pragma unroll
        for (int ci = 0; ci < 9; ++ci) {
#pragma unroll
            for (int corner = 0; corner < 8; ++corner) {
                const int grid_idx = (ci * L + cz[corner]) * H * W + cy[corner] * W + cx[corner];
                const float wt = weights[corner];
                const float v = load_ro(&grid[grid_idx]);
                atomicAdd(grad_grid + grid_idx, wt * dL_dsampled[ci]);
                gz_grad += dwdz[corner] * (L - 1) * v * dL_dsampled[ci];
            }
        }

        gz_grad *= static_cast<float>(z0 != z && z1 != z);
        grad_rgb[0 * hw + idx] = grad_rgb_in.x + kC2G_r * gz_grad;
        grad_rgb[1 * hw + idx] = grad_rgb_in.y + kC2G_g * gz_grad;
        grad_rgb[2 * hw + idx] = grad_rgb_in.z + kC2G_b * gz_grad;
    }

    void launch_bilateral_grid_slice_backward_exposure_chroma_chw_reference(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream, GridCoordinates coords) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        stream = resolve_stream(stream);

        const int blocks = (h * w + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const auto launch = [&]<bool Mapped>() {
            bilateral_grid_slice_backward_exposure_chroma_chw_reference_kernel<Mapped><<<blocks, BLOCK_SIZE, 0, stream>>>(
                grid, rgb, grad_output, grad_grid, grad_rgb, L, H, W, h, w, shared_offset, coords);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_exposure_chroma_chw_reference");
        };
        if (coords.uv)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    }

    // grad_rgb kernels: 16x16 threads, one pixel each.
    constexpr int kBwdThreads = 16;

    __device__ __forceinline__ void fill_trilinear_corners(
        int cx[8], int cy[8], int cz[8],
        const int x0, const int x1, const int y0, const int y1, const int z0, const int z1) {
        cx[0] = x0;
        cx[1] = x1;
        cx[2] = x0;
        cx[3] = x1;
        cx[4] = x0;
        cx[5] = x1;
        cx[6] = x0;
        cx[7] = x1;
        cy[0] = y0;
        cy[1] = y0;
        cy[2] = y1;
        cy[3] = y1;
        cy[4] = y0;
        cy[5] = y0;
        cy[6] = y1;
        cy[7] = y1;
        cz[0] = z0;
        cz[1] = z0;
        cz[2] = z0;
        cz[3] = z0;
        cz[4] = z1;
        cz[5] = z1;
        cz[6] = z1;
        cz[7] = z1;
    }

    // Grid gradient, shared by the affine (12 coefficients) and the exposure-chroma (9) kernels.
    //
    // A block covers kGradTileX x kGradTileY pixels, one warp per pixel row, 32 pixels at a time. Each lane computes
    // dL/dcoefficient for its pixel and stages it in shared memory with fx, fz and the cell key (x0, z0); y0 and fy
    // are the same for the whole row. Then the lanes swap roles: lane 2 * ci + zc owns coefficient ci at z corner zc
    // and walks the 32 staged pixels in order, summing the weighted gradient for both x corners in registers while
    // the key stays the same. When it changes, and at the end of the row, every owner adds its two sums, split by
    // (1 - fy) and fy, to the block histogram: four atomics per lane, on addresses no other lane of the warp touches.
    // The block histogram goes to global memory once at the end.
    //
    // Scattering every pixel's 8 corners x C coefficients from each lane instead serialised: on a large image every
    // lane of a warp sits in the same grid cell, and a shared float atomicAdd is a compare-and-swap loop, so each of
    // those 8 * C atomics retried up to 32 times on a single address.
    constexpr int kGradWarps = 8;
    constexpr int kGradSegments = 4;
    constexpr int kGradTileX = 32 * kGradSegments;
    constexpr int kGradTileY = kGradWarps;
    // Odd stride: owners of different coefficients read the staged pixel from different banks.
    constexpr int kGradStageStride = 33;
    // Larger footprints (small images under a fine grid) add straight to global memory.
    constexpr size_t kGradMaxHistBytes = 16 * 1024;

    __host__ __device__ __forceinline__ float grid_coord(const int i, const int n, const int N) {
        return n > 1 ? static_cast<float>(i) / (n - 1) * (N - 1) : 0.0f;
    }

    struct GridGradPixel {
        float sr, sg, sb;
        float dr, dg, db;
        int x0, x1, y0, y1, z0, z1;
        float fx, fy, fz;
    };

    // hist == nullptr: add to grad_grid directly. Histogram layout is (y, x, z, coefficient), coefficient fastest,
    // so the 2 * C owners of one flush hit 2 * C consecutive words.
    struct GridGradTarget {
        float* hist;
        int xmin, ymin, width;
    };

    template <int C>
    __device__ __forceinline__ void add_grid_grad(
        float* __restrict__ grad_grid, const GridGradTarget& target,
        const int L, const int H, const int W,
        const int ci, const int zi, const int yi, const int xi, const float value) {
        if (target.hist)
            atomicAdd(target.hist + ((((yi - target.ymin) * target.width + (xi - target.xmin)) * L + zi) * C + ci), value);
        else
            atomicAdd(grad_grid + ((ci * L + zi) * H + yi) * W + xi, value);
    }

    template <int C>
    __device__ __forceinline__ void flush_grid_grad_run(
        float* __restrict__ grad_grid, const GridGradTarget& target,
        const int L, const int H, const int W,
        const int key, const int ci, const int zc,
        const int y0, const int y1, const float fy,
        const float acc0, const float acc1) {
        const int x0 = key >> 16;
        const int x1 = min(x0 + 1, W - 1);
        const int zi = min((key & 0xFFFF) + zc, L - 1);
        add_grid_grad<C>(grad_grid, target, L, H, W, ci, zi, y0, x0, acc0 * (1 - fy));
        add_grid_grad<C>(grad_grid, target, L, H, W, ci, zi, y0, x1, acc1 * (1 - fy));
        add_grid_grad<C>(grad_grid, target, L, H, W, ci, zi, y1, x0, acc0 * fy);
        add_grid_grad<C>(grad_grid, target, L, H, W, ci, zi, y1, x1, acc1 * fy);
    }

    // coeff_grad(const GridGradPixel&, float (&dL)[C]) fills dL/dcoefficient for one pixel.
    // Optional ppisp_consts (when non-null) applies PPISP forward in-register to raw_rgb before grid lookup.
    template <int C, bool kCHW, bool Mapped, bool kGated, bool kFusedPPISP = false, typename CoeffGrad>
    __device__ __forceinline__ void accumulate_slice_grid_grad(
        FloatImageView rgb,
        const float* __restrict__ grad_output,
        float* __restrict__ grad_grid,
        const int L, const int H, const int W,
        const int h, const int w,
        const int fx_cap, const int fy_cap,
        const GridCoordinates coords,
        const AppearanceGradientGate gate,
        CoeffGrad coeff_grad,
        const PPISPBlockConstants* ppisp_c = nullptr,
        const int ppisp_camera_idx = -1,
        const int ppisp_frame_idx = -1) {
        static_assert(2 * C <= 32, "one owner lane per coefficient and z corner");
        extern __shared__ float hist[];
        __shared__ float stage[kGradWarps][(C + (Mapped ? 3 : 2)) * kGradStageStride];
        __shared__ int stage_key[kGradWarps][32];
        // Store block/warp-uniform tile and row metadata in shared memory so registers stay free
        // across coeff_grad (avoiding spills in ExposureChroma !Mapped at 4 blocks/SM).
        __shared__ int s_tile[4]; // {xmin, ymin, tile_fx, nslots}
        __shared__ int s_row_y0[kGradWarps];
        __shared__ int s_row_y1[kGradWarps];
        __shared__ float s_row_fy[kGradWarps];

        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        const int px0 = blockIdx.x * kGradTileX;
        const int py0 = blockIdx.y * kGradTileY;
        const int px1 = min(px0 + kGradTileX, w);
        const int py1 = min(py0 + kGradTileY, h);

        if constexpr (!Mapped) {
            if (threadIdx.x == 0) {
                // Cells the tile touches; coordinates grow with the pixel index, so the end pixels bound them.
                const int xmin = static_cast<int>(floorf(grid_coord(px0, w, W)));
                const int ymin = static_cast<int>(floorf(grid_coord(py0, h, H)));
                const int xmax = min(static_cast<int>(floorf(grid_coord(px1 - 1, w, W))) + 1, W - 1);
                const int ymax = min(static_cast<int>(floorf(grid_coord(py1 - 1, h, H))) + 1, H - 1);
                const int tile_fx = xmax - xmin + 1;
                const int tile_fy = ymax - ymin + 1;
                const bool use_hist = tile_fx <= fx_cap && tile_fy <= fy_cap;
                s_tile[0] = xmin;
                s_tile[1] = ymin;
                s_tile[2] = tile_fx;
                s_tile[3] = use_hist ? C * L * tile_fx * tile_fy : 0;
            }
            if (lane == 0) {
                const int row_hi = py0 + warp;
                const float ry = row_hi < h ? grid_coord(row_hi, h, H) : 0.0f;
                const int ry0 = static_cast<int>(floorf(ry));
                s_row_y0[warp] = ry0;
                s_row_y1[warp] = min(ry0 + 1, H - 1);
                s_row_fy[warp] = ry - ry0;
            }
            __syncthreads();
            const int nslots = s_tile[3];
            for (int i = threadIdx.x; i < nslots; i += blockDim.x)
                hist[i] = 0.0f;
            __syncthreads();
        }

        const int hi = py0 + warp;
        if (hi < h) {
            int run_key = -1;
            float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
            const auto switch_run = [&](const int key) {
                const int l = threadIdx.x & 31;
                if (l < 2 * C && run_key >= 0) {
                    const int ci = l >> 1;
                    const int zc = l & 1;
                    if constexpr (Mapped) {
                        const int z0 = run_key % L;
                        const int xy = run_key / L;
                        const int x0 = xy % W;
                        const int y0 = xy / W;
                        const int x1 = coords.periodic ? (x0 + 1) % W : min(x0 + 1, W - 1);
                        const int y1 = min(y0 + 1, H - 1);
                        const int zi = min(z0 + zc, L - 1);
                        const int base = (ci * L + zi) * H * W;
                        if (acc00 != 0.0f)
                            atomicAdd(grad_grid + base + y0 * W + x0, acc00);
                        if (acc01 != 0.0f)
                            atomicAdd(grad_grid + base + y0 * W + x1, acc01);
                        if (acc10 != 0.0f)
                            atomicAdd(grad_grid + base + y1 * W + x0, acc10);
                        if (acc11 != 0.0f)
                            atomicAdd(grad_grid + base + y1 * W + x1, acc11);
                    } else {
                        const int w_id = threadIdx.x >> 5;
                        const GridGradTarget target{s_tile[3] > 0 ? hist : nullptr, s_tile[0], s_tile[1], s_tile[2]};
                        flush_grid_grad_run<C>(
                            grad_grid, target, L, H, W, run_key, ci, zc,
                            s_row_y0[w_id], s_row_y1[w_id], s_row_fy[w_id], acc00, acc01);
                    }
                }
                acc00 = acc01 = acc10 = acc11 = 0.0f;
                run_key = key;
            };
            const auto add_pixel = [&](const int p) {
                const int l = threadIdx.x & 31;
                const int ci = l >> 1;
                const int zc = l & 1;
                const float* const st_cur = stage[threadIdx.x >> 5];
                const float fx = st_cur[C * kGradStageStride + p];
                const float fz = st_cur[(C + 1) * kGradStageStride + p];
                const float t = (zc ? fz : 1 - fz) * st_cur[ci * kGradStageStride + p];
                if constexpr (Mapped) {
                    const float fy = st_cur[(C + 2) * kGradStageStride + p];
                    const float t0 = (1 - fy) * t;
                    const float t1 = fy * t;
                    acc00 += (1 - fx) * t0;
                    acc01 += fx * t0;
                    acc10 += (1 - fx) * t1;
                    acc11 += fx * t1;
                } else {
                    acc00 += (1 - fx) * t;
                    acc01 += fx * t;
                }
            };
            for (int seg = px0; seg < px1; seg += 32) {
                const int wi = seg + (threadIdx.x & 31);
                int key = -1;
                if (wi < px1) {
                    const int pixel_idx = hi * w + wi;
                    GridGradPixel s;
                    if constexpr (kCHW) {
                        const size_t n = static_cast<size_t>(h) * static_cast<size_t>(w);
                        const size_t p = static_cast<size_t>(pixel_idx);
                        s.sr = rgb.load(p);
                        s.sg = rgb.load(n + p);
                        s.sb = rgb.load(2u * n + p);
                        s.dr = grad_output[p];
                        s.dg = grad_output[n + p];
                        s.db = grad_output[2u * n + p];
                    } else {
                        const size_t base = static_cast<size_t>(pixel_idx) * 3u;
                        s.sr = rgb.load(base + 0u);
                        s.sg = rgb.load(base + 1u);
                        s.sb = rgb.load(base + 2u);
                        const RgbTriplet grad = load_rgb_cs(&grad_output[base]);
                        s.dr = grad.r;
                        s.dg = grad.g;
                        s.db = grad.b;
                    }
                    if constexpr (kFusedPPISP) {
                        const float max_res = fmaxf(static_cast<float>(w), static_cast<float>(h));
                        const float2 uv = make_float2(
                            __fdividef(static_cast<float>(wi) + 0.5f - static_cast<float>(w) * 0.5f, max_res),
                            __fdividef(static_cast<float>(hi) + 0.5f - static_cast<float>(h) * 0.5f, max_res));
                        const float3 mid = ppisp_apply_forward_precomputed(
                            make_float3(s.sr, s.sg, s.sb), *ppisp_c, uv, ppisp_camera_idx, ppisp_frame_idx);
                        s.sr = mid.x;
                        s.sg = mid.y;
                        s.sb = mid.z;
                    }
                    s.sr = isfinite(s.sr) ? s.sr : 0.5f;
                    s.sg = isfinite(s.sg) ? s.sg : 0.5f;
                    s.sb = isfinite(s.sb) ? s.sb : 0.5f;
                    s.dr = isfinite(s.dr) ? s.dr : 0.0f;
                    s.dg = isfinite(s.dg) ? s.dg : 0.0f;
                    s.db = isfinite(s.db) ? s.db : 0.0f;

                    const auto position = grid_position<Mapped>(coords, wi, hi, w, h, W, H);
                    const float guidance = fminf(1.0f, fmaxf(0.0f, kC2G_r * s.sr + kC2G_g * s.sg + kC2G_b * s.sb));
                    const float z = guidance * (L - 1);
                    s.x0 = floorf(position.x);
                    s.x1 = Mapped && coords.periodic ? (s.x0 + 1) % W : min(s.x0 + 1, W - 1);
                    if constexpr (Mapped) {
                        s.y0 = floorf(position.y);
                        s.y1 = min(s.y0 + 1, H - 1);
                        s.fy = position.y - s.y0;
                    } else {
                        const int w_id = threadIdx.x >> 5;
                        s.y0 = s_row_y0[w_id];
                        s.y1 = s_row_y1[w_id];
                        s.fy = s_row_fy[w_id];
                    }
                    const int zf = floorf(z);
                    s.z0 = min(max(zf, 0), L - 1);
                    s.z1 = min(max(zf + 1, 0), L - 1);
                    s.fx = position.x - s.x0;
                    s.fz = z - s.z0;

                    {
                        const int l = threadIdx.x & 31;
                        const int w_id = threadIdx.x >> 5;
                        float* const st_cur = stage[w_id];
                        st_cur[C * kGradStageStride + l] = s.fx;
                        st_cur[(C + 1) * kGradStageStride + l] = s.fz;
                        if constexpr (Mapped) {
                            st_cur[(C + 2) * kGradStageStride + l] = s.fy;
                            key = (s.y0 * W + s.x0) * L + s.z0;
                        } else {
                            key = (s.x0 << 16) | s.z0;
                            stage_key[w_id][l] = key;
                        }
                    }

                    float dL[C];
                    if constexpr (kGated) {
                        if (appearance_parameters_trainable(gate, wi, hi, w)) {
                            coeff_grad(s, dL);
                        } else {
#pragma unroll
                            for (int c = 0; c < C; ++c)
                                dL[c] = 0.0f;
                        }
                    } else {
                        coeff_grad(s, dL);
                    }
                    float* const st_cur = stage[threadIdx.x >> 5];
                    const int l = threadIdx.x & 31;
#pragma unroll
                    for (int c = 0; c < C; ++c)
                        st_cur[c * kGradStageStride + l] = dL[c];
                }
                __syncwarp();

                const bool owner = (threadIdx.x & 31) < 2 * C;
                // Whole segment in one cell (the usual case on large images): no key checks per pixel.
                const int first = __shfl_sync(0xffffffffu, key, 0);
                if (first >= 0 && __all_sync(0xffffffffu, key == first)) {
                    if (first != run_key)
                        switch_run(first);
                    if (owner) {
#pragma unroll
                        for (int p = 0; p < 32; ++p)
                            add_pixel(p);
                    }
                } else if constexpr (Mapped) {
                    // Group matching (y0, x0, z0) cells across the warp so textured or seam-crossing
                    // segments flush once per distinct cell instead of once per guidance transition.
                    unsigned remaining = __ballot_sync(0xffffffffu, wi < px1);
                    while (remaining) {
                        const int k = __shfl_sync(0xffffffffu, key, __ffs(remaining) - 1);
                        const unsigned group = __ballot_sync(0xffffffffu, wi < px1 && key == k);
                        remaining &= ~group;
                        if (k != run_key)
                            switch_run(k);
                        if (owner) {
                            for (unsigned m = group; m; m &= m - 1)
                                add_pixel(__ffs(m) - 1);
                        }
                    }
                } else {
                    const int* const sk_cur = stage_key[threadIdx.x >> 5];
                    const int count = min(32, px1 - seg);
                    for (int p = 0; p < count; ++p) {
                        if (sk_cur[p] != run_key)
                            switch_run(sk_cur[p]);
                        if (owner)
                            add_pixel(p);
                    }
                }
                __syncwarp();
            }
            switch_run(-1);
        }

        if constexpr (!Mapped) {
            __syncthreads();
            const int xmin = s_tile[0];
            const int ymin = s_tile[1];
            const int tile_fx = s_tile[2];
            const int nslots = s_tile[3];
            for (int i = threadIdx.x; i < nslots; i += blockDim.x) {
                const float v = hist[i];
                if (v == 0.0f)
                    continue;
                int rest = i;
                const int c = rest % C;
                rest /= C;
                const int zi = rest % L;
                rest /= L;
                const int lx = rest % tile_fx;
                const int ly = rest / tile_fx;
                atomicAdd(grad_grid + ((c * L + zi) * H + ymin + ly) * W + xmin + lx, v);
            }
        }
    }

    // Backward is split into two kernels. The fused version kept grad_rgb state
    // (96 cached grid loads, gz chain) and the grid-gradient histogram alive at
    // once and spilled past 250 registers; splitting keeps both below the spill
    // threshold and restores occupancy.

    template <bool kCHW, bool Mapped>
    __global__ __launch_bounds__(kBwdThreads* kBwdThreads, 4) void bilateral_grid_slice_backward_rgbgrad_kernel(
        const float* __restrict__ grid,
        FloatImageView rgb,
        const float* grad_output,
        float* grad_rgb,
        const float* __restrict__ add_grad_in,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset,
        const GridCoordinates coords) {
        const int wi = blockIdx.x * blockDim.x + threadIdx.x;
        const int hi = blockIdx.y * blockDim.y + threadIdx.y;
        if (wi >= w || hi >= h)
            return;
        const int hw = h * w;
        const int pixel_idx = hi * w + wi;
        const size_t n = static_cast<size_t>(hw);
        const size_t p = static_cast<size_t>(pixel_idx);
        float sr, sg, sb, dr, dg, db;
        if constexpr (kCHW) {
            sr = rgb.load(p);
            sg = rgb.load(n + p);
            sb = rgb.load(2u * n + p);
            dr = grad_output[p];
            dg = grad_output[n + p];
            db = grad_output[2u * n + p];
        } else {
            const size_t base = p * 3u;
            sr = rgb.load(base + 0u);
            sg = rgb.load(base + 1u);
            sb = rgb.load(base + 2u);
            const RgbTriplet grad = load_rgb_cs(&grad_output[base]);
            dr = grad.r;
            dg = grad.g;
            db = grad.b;
        }
        sr = isfinite(sr) ? sr : 0.5f;
        sg = isfinite(sg) ? sg : 0.5f;
        sb = isfinite(sb) ? sb : 0.5f;
        dr = isfinite(dr) ? dr : 0.0f;
        dg = isfinite(dg) ? dg : 0.0f;
        db = isfinite(db) ? db : 0.0f;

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
        const float w00 = (1 - fx) * (1 - fy);
        const float w01 = fx * (1 - fy);
        const float w10 = (1 - fx) * fy;
        const float w11 = fx * fy;

        float vr = 0.0f, vg = 0.0f, vb = 0.0f;
        float gz_grad = 0.0f;
#pragma unroll
        for (int ci = 0; ci < 12; ++ci) {
            const int si = ci % 4, di = ci / 4;
            const float r_coeff = (si == 0 ? sr : si == 1 ? sg
                                              : si == 2   ? sb
                                                          : 1.0f);
            const float gout = (di == 0 ? dr : di == 1 ? dg
                                                       : db);
            const int base0 = (ci * L + z0) * H * W;
            const int base1 = (ci * L + z1) * H * W;
            const int r0 = y0 * W, r1 = y1 * W;
            const float off = load_grid_offset(shared_offset, ci);
            const float p0 = w00 * load_ro(&grid[base0 + r0 + x0]) + w01 * load_ro(&grid[base0 + r0 + x1]) +
                             w10 * load_ro(&grid[base0 + r1 + x0]) + w11 * load_ro(&grid[base0 + r1 + x1]) + off;
            const float p1 = w00 * load_ro(&grid[base1 + r0 + x0]) + w01 * load_ro(&grid[base1 + r0 + x1]) +
                             w10 * load_ro(&grid[base1 + r1 + x0]) + w11 * load_ro(&grid[base1 + r1 + x1]) + off;
            const float v = p0 + (p1 - p0) * fz;
            if (si < 3) {
                const float add = v * gout;
                if (si == 0)
                    vr += add;
                else if (si == 1)
                    vg += add;
                else
                    vb += add;
            }
            gz_grad += (p1 - p0) * (L - 1) * r_coeff * gout;
        }

        gz_grad *= static_cast<float>(z0 != z && z1 != z);
        const float out_r = vr + kC2G_r * gz_grad;
        const float out_g = vg + kC2G_g * gz_grad;
        const float out_b = vb + kC2G_b * gz_grad;
        if constexpr (kCHW) {
            if (add_grad_in != nullptr) {
                grad_rgb[p] = out_r + add_grad_in[p];
                grad_rgb[n + p] = out_g + add_grad_in[n + p];
                grad_rgb[2u * n + p] = out_b + add_grad_in[2u * n + p];
            } else {
                grad_rgb[p] = out_r;
                grad_rgb[n + p] = out_g;
                grad_rgb[2u * n + p] = out_b;
            }
        } else {
            const size_t base = p * 3u;
            if (add_grad_in != nullptr) {
                grad_rgb[base + 0u] = out_r + add_grad_in[base + 0u];
                grad_rgb[base + 1u] = out_g + add_grad_in[base + 1u];
                grad_rgb[base + 2u] = out_b + add_grad_in[base + 2u];
            } else {
                grad_rgb[base + 0u] = out_r;
                grad_rgb[base + 1u] = out_g;
                grad_rgb[base + 2u] = out_b;
            }
        }
    }

    template <bool kCHW, bool Mapped, bool kGated>
    __global__ void __launch_bounds__(kGradWarps * 32, 4) bilateral_grid_slice_gridgrad_kernel(
        FloatImageView rgb,
        const float* __restrict__ grad_output,
        float* __restrict__ grad_grid,
        const int L, const int H, const int W,
        const int h, const int w,
        const int fx_cap, const int fy_cap,
        const GridCoordinates coords,
        const AppearanceGradientGate gate) {
        accumulate_slice_grid_grad<12, kCHW, Mapped, kGated>(
            rgb, grad_output, grad_grid, L, H, W, h, w, fx_cap, fy_cap, coords, gate,
            [](const GridGradPixel& s, float(&dL)[12]) {
#pragma unroll
                for (int ci = 0; ci < 12; ++ci) {
                    const int si = ci % 4, di = ci / 4;
                    const float r_coeff = (si == 0 ? s.sr : si == 1 ? s.sg
                                                        : si == 2   ? s.sb
                                                                    : 1.0f);
                    const float gout = (di == 0 ? s.dr : di == 1 ? s.dg
                                                                 : s.db);
                    dL[ci] = r_coeff * gout;
                }
            });
    }

    template <bool kCHW, bool Mapped>
    __global__ __launch_bounds__(kBwdThreads* kBwdThreads, 4) void bilateral_grid_slice_backward_exposure_chroma_rgbgrad_kernel(
        const float* __restrict__ grid,
        FloatImageView rgb,
        const float* grad_output,
        float* grad_rgb,
        const float* __restrict__ add_grad_in,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset,
        const GridCoordinates coords) {
        const int wi = blockIdx.x * blockDim.x + threadIdx.x;
        const int hi = blockIdx.y * blockDim.y + threadIdx.y;
        if (wi >= w || hi >= h)
            return;
        const int hw = h * w;
        const int pixel_idx = hi * w + wi;
        const size_t n = static_cast<size_t>(hw);
        const size_t p = static_cast<size_t>(pixel_idx);
        float sr, sg, sb, dr, dg, db;
        if constexpr (kCHW) {
            sr = rgb.load(p);
            sg = rgb.load(n + p);
            sb = rgb.load(2u * n + p);
            dr = grad_output[p];
            dg = grad_output[n + p];
            db = grad_output[2u * n + p];
        } else {
            const size_t base = p * 3u;
            sr = rgb.load(base + 0u);
            sg = rgb.load(base + 1u);
            sb = rgb.load(base + 2u);
            const RgbTriplet grad = load_rgb_cs(&grad_output[base]);
            dr = grad.r;
            dg = grad.g;
            db = grad.b;
        }
        sr = isfinite(sr) ? sr : 0.5f;
        sg = isfinite(sg) ? sg : 0.5f;
        sb = isfinite(sb) ? sb : 0.5f;
        dr = isfinite(dr) ? dr : 0.0f;
        dg = isfinite(dg) ? dg : 0.0f;
        db = isfinite(db) ? db : 0.0f;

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
        float ds_dz[9];
        sample_exposure_chroma_grid_with_dz(
            grid, L, H, W, x0, y0, z0, x1, y1, z1, fx, fy, fz, shared_offset, sampled, ds_dz);

        float dL[9];
        float3 grad_rgb_in;
        exposure_chroma_param_vjp(sr, sg, sb, sampled, dr, dg, db, grad_rgb_in, dL);

        float gz_grad = 0.0f;
#pragma unroll
        for (int ci = 0; ci < 9; ++ci) {
            gz_grad = __fmaf_rn(ds_dz[ci], dL[ci], gz_grad);
        }
        gz_grad *= static_cast<float>(L - 1) * static_cast<float>(z0 != z && z1 != z);

        const float out_r = grad_rgb_in.x + kC2G_r * gz_grad;
        const float out_g = grad_rgb_in.y + kC2G_g * gz_grad;
        const float out_b = grad_rgb_in.z + kC2G_b * gz_grad;
        if constexpr (kCHW) {
            if (add_grad_in != nullptr) {
                grad_rgb[p] = out_r + add_grad_in[p];
                grad_rgb[n + p] = out_g + add_grad_in[n + p];
                grad_rgb[2u * n + p] = out_b + add_grad_in[2u * n + p];
            } else {
                grad_rgb[p] = out_r;
                grad_rgb[n + p] = out_g;
                grad_rgb[2u * n + p] = out_b;
            }
        } else {
            const size_t base = p * 3u;
            if (add_grad_in != nullptr) {
                grad_rgb[base + 0u] = out_r + add_grad_in[base + 0u];
                grad_rgb[base + 1u] = out_g + add_grad_in[base + 1u];
                grad_rgb[base + 2u] = out_b + add_grad_in[base + 2u];
            } else {
                grad_rgb[base + 0u] = out_r;
                grad_rgb[base + 1u] = out_g;
                grad_rgb[base + 2u] = out_b;
            }
        }
    }

    template <bool kCHW, bool Mapped, bool kGated>
    __global__ void __launch_bounds__(kGradWarps * 32, 4) bilateral_grid_slice_exposure_chroma_gridgrad_kernel(
        const float* __restrict__ grid,
        FloatImageView rgb,
        const float* __restrict__ grad_output,
        float* __restrict__ grad_grid,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset,
        const int fx_cap, const int fy_cap,
        const GridCoordinates coords,
        const AppearanceGradientGate gate) {
        accumulate_slice_grid_grad<9, kCHW, Mapped, kGated>(
            rgb, grad_output, grad_grid, L, H, W, h, w, fx_cap, fy_cap, coords, gate,
            [=](const GridGradPixel& s, float(&dL)[9]) {
                float sampled[9];
                sample_exposure_chroma_grid_bwd(
                    grid, L, H, W, s.x0, s.y0, s.z0, s.x1, s.y1, s.z1, s.fx, s.fy, s.fz, shared_offset, sampled);
                float3 grad_rgb_in;
                exposure_chroma_param_vjp(s.sr, s.sg, s.sb, sampled, s.dr, s.dg, s.db, grad_rgb_in, dL);
            });
    }

    // Fused PPISP_fwd -> BilateralGrid backward kernels (eliminates 2nd ppisp_fwd replay & FP16 buffer).
    template <bool Mapped, bool kGated, bool kExposureChroma>
    __global__ void __launch_bounds__(kGradWarps * 32, 4) ppisp_bilateral_slice_gridgrad_chw_kernel(
        const PPISPParamsView ppisp,
        const float* __restrict__ grid,
        FloatImageView raw_rgb,
        const float* __restrict__ grad_output,
        float* __restrict__ grad_grid,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset,
        const int fx_cap, const int fy_cap,
        const GridCoordinates coords,
        const AppearanceGradientGate gate) {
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

        if constexpr (kExposureChroma) {
            accumulate_slice_grid_grad<9, true, Mapped, kGated, true>(
                raw_rgb, grad_output, grad_grid, L, H, W, h, w, fx_cap, fy_cap, coords, gate,
                [=](const GridGradPixel& s, float(&dL)[9]) {
                    float sampled[9];
                    sample_exposure_chroma_grid_bwd(
                        grid, L, H, W, s.x0, s.y0, s.z0, s.x1, s.y1, s.z1, s.fx, s.fy, s.fz, shared_offset, sampled);
                    float3 grad_rgb_in;
                    exposure_chroma_param_vjp(s.sr, s.sg, s.sb, sampled, s.dr, s.dg, s.db, grad_rgb_in, dL);
                },
                &s_c, ppisp.camera_idx, ppisp.frame_idx);
        } else {
            accumulate_slice_grid_grad<12, true, Mapped, kGated, true>(
                raw_rgb, grad_output, grad_grid, L, H, W, h, w, fx_cap, fy_cap, coords, gate,
                [](const GridGradPixel& s, float(&dL)[12]) {
#pragma unroll
                    for (int ci = 0; ci < 12; ++ci) {
                        const int si = ci % 4, di = ci / 4;
                        const float r_coeff = (si == 0 ? s.sr : si == 1 ? s.sg
                                                            : si == 2   ? s.sb
                                                                        : 1.0f);
                        const float gout = (di == 0 ? s.dr : di == 1 ? s.dg
                                                                     : s.db);
                        dL[ci] = r_coeff * gout;
                    }
                },
                &s_c, ppisp.camera_idx, ppisp.frame_idx);
        }
    }

    template <bool Mapped, bool kExposureChroma>
    __global__ __launch_bounds__(kBwdThreads* kBwdThreads, 4) void ppisp_bilateral_slice_rgbgrad_chw_kernel(
        const PPISPParamsView ppisp,
        const float* __restrict__ grid,
        FloatImageView raw_rgb,
        const float* grad_output,
        float* grad_mid_rgb,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset,
        const GridCoordinates coords) {
        __shared__ PPISPBlockConstants s_c;
        if (threadIdx.x == 0 && threadIdx.y == 0) {
            ppisp_load_block_constants(
                ppisp.exposure,
                reinterpret_cast<const VignettingChannelParams*>(ppisp.vignetting),
                reinterpret_cast<const ColorPPISPParams*>(ppisp.color),
                reinterpret_cast<const CRFPPISPChannelParams*>(ppisp.crf),
                ppisp.camera_idx, ppisp.frame_idx, s_c);
        }
        __syncthreads();

        const int wi = blockIdx.x * blockDim.x + threadIdx.x;
        const int hi = blockIdx.y * blockDim.y + threadIdx.y;
        if (wi >= w || hi >= h)
            return;
        const int hw = h * w;
        const size_t n = static_cast<size_t>(hw);
        const size_t p = static_cast<size_t>(hi * w + wi);

        const float max_res = fmaxf(static_cast<float>(w), static_cast<float>(h));
        const float2 uv = make_float2(
            __fdividef(static_cast<float>(wi) + 0.5f - static_cast<float>(w) * 0.5f, max_res),
            __fdividef(static_cast<float>(hi) + 0.5f - static_cast<float>(h) * 0.5f, max_res));
        const float3 mid = ppisp_apply_forward_precomputed(
            make_float3(raw_rgb.load(p), raw_rgb.load(n + p), raw_rgb.load(2u * n + p)),
            s_c, uv, ppisp.camera_idx, ppisp.frame_idx);

        const float sr = isfinite(mid.x) ? mid.x : 0.5f;
        const float sg = isfinite(mid.y) ? mid.y : 0.5f;
        const float sb = isfinite(mid.z) ? mid.z : 0.5f;
        float dr = grad_output[p];
        float dg = grad_output[n + p];
        float db = grad_output[2u * n + p];
        dr = isfinite(dr) ? dr : 0.0f;
        dg = isfinite(dg) ? dg : 0.0f;
        db = isfinite(db) ? db : 0.0f;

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
        if constexpr (kExposureChroma) {
            float sampled[9];
            float ds_dz[9];
            sample_exposure_chroma_grid_with_dz(
                grid, L, H, W, x0, y0, z0, x1, y1, z1, fx, fy, fz, shared_offset, sampled, ds_dz);
            float dL[9];
            float3 grad_rgb_in;
            exposure_chroma_param_vjp(sr, sg, sb, sampled, dr, dg, db, grad_rgb_in, dL);
            float gz_grad = 0.0f;
#pragma unroll
            for (int ci = 0; ci < 9; ++ci) {
                gz_grad = __fmaf_rn(ds_dz[ci], dL[ci], gz_grad);
            }
            gz_grad *= static_cast<float>(L - 1) * static_cast<float>(z0 != z && z1 != z);
            grad_mid_rgb[p] = grad_rgb_in.x + kC2G_r * gz_grad;
            grad_mid_rgb[n + p] = grad_rgb_in.y + kC2G_g * gz_grad;
            grad_mid_rgb[2u * n + p] = grad_rgb_in.z + kC2G_b * gz_grad;
        } else {
            const float w00 = (1.0f - fx) * (1.0f - fy);
            const float w01 = fx * (1.0f - fy);
            const float w10 = (1.0f - fx) * fy;
            const float w11 = fx * fy;
            float vr = 0.0f, vg = 0.0f, vb = 0.0f;
            float gz_grad = 0.0f;
#pragma unroll
            for (int ci = 0; ci < 12; ++ci) {
                const int si = ci % 4, di = ci / 4;
                const float r_coeff = (si == 0 ? sr : si == 1 ? sg
                                                  : si == 2   ? sb
                                                              : 1.0f);
                const float gout = (di == 0 ? dr : di == 1 ? dg
                                                           : db);
                const int base0 = (ci * L + z0) * H * W;
                const int base1 = (ci * L + z1) * H * W;
                const int r0 = y0 * W, r1 = y1 * W;
                const float off = load_grid_offset(shared_offset, ci);
                const float p0 = w00 * load_ro(&grid[base0 + r0 + x0]) + w01 * load_ro(&grid[base0 + r0 + x1]) +
                                 w10 * load_ro(&grid[base0 + r1 + x0]) + w11 * load_ro(&grid[base0 + r1 + x1]) + off;
                const float p1 = w00 * load_ro(&grid[base1 + r0 + x0]) + w01 * load_ro(&grid[base1 + r0 + x1]) +
                                 w10 * load_ro(&grid[base1 + r1 + x0]) + w11 * load_ro(&grid[base1 + r1 + x1]) + off;
                const float v = p0 + (p1 - p0) * fz;
                if (si < 3) {
                    const float add = v * gout;
                    if (si == 0)
                        vr += add;
                    else if (si == 1)
                        vg += add;
                    else
                        vb += add;
                }
                gz_grad += (p1 - p0) * (L - 1) * r_coeff * gout;
            }
            gz_grad *= static_cast<float>(z0 != z && z1 != z);
            grad_mid_rgb[p] = vr + kC2G_r * gz_grad;
            grad_mid_rgb[n + p] = vg + kC2G_g * gz_grad;
            grad_mid_rgb[2u * n + p] = vb + kC2G_b * gz_grad;
        }
    }

    struct GridGradLaunch {
        dim3 blocks;
        int fx_cap;
        int fy_cap;
        size_t smem;
    };

    // Upper bound of the grid cells along one axis under a tile of `tile` pixels, the +1 corner included.
    static int grid_grad_footprint_bound(const int tile, const int n, const int N) {
        if (n <= 1)
            return std::min(N, 2);
        const double span = static_cast<double>(tile - 1) * (N - 1) / (n - 1);
        return std::min(N, static_cast<int>(span) + 3);
    }

    static GridGradLaunch grid_grad_launch(const int C, const int L, const int H, const int W, const int h, const int w,
                                           const bool mapped) {
        GridGradLaunch launch{
            dim3((w + kGradTileX - 1) / kGradTileX, (h + kGradTileY - 1) / kGradTileY),
            mapped ? 0 : grid_grad_footprint_bound(kGradTileX, w, W),
            mapped ? 0 : grid_grad_footprint_bound(kGradTileY, h, H),
            0};
        if (mapped)
            return launch;
        const size_t bytes = sizeof(float) * C * L * launch.fx_cap * launch.fy_cap;
        if (bytes > kGradMaxHistBytes) {
            launch.fx_cap = 0;
            launch.fy_cap = 0;
        } else {
            launch.smem = bytes;
        }
        return launch;
    }

    template <bool kCHW>
    static void dispatch_affine_backward(
        const float* grid, FloatImageView rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        const int L, const int H, const int W, const int h, const int w,
        const float* shared_offset, cudaStream_t stream, const GridCoordinates coords,
        const AppearanceGradientGate gate, const float* add_grad_in) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        LFS_ASSERT_MSG(appearance_gradient_gate_valid(gate, w, h), "BilateralGrid appearance gate is incomplete");
        stream = resolve_stream(stream);
        const dim3 block(kBwdThreads, kBwdThreads);
        const dim3 pix_grid((w + kBwdThreads - 1) / kBwdThreads, (h + kBwdThreads - 1) / kBwdThreads);
        const GridGradLaunch gg = grid_grad_launch(12, L, H, W, h, w, coords.uv != nullptr);
        const auto run = [&]<bool Mapped, bool Gated>() {
            bilateral_grid_slice_gridgrad_kernel<kCHW, Mapped, Gated>
                <<<gg.blocks, kGradWarps * 32, gg.smem, stream>>>(
                    rgb, grad_output, grad_grid, L, H, W, h, w, gg.fx_cap, gg.fy_cap, coords, gate);
            if constexpr (kCHW) {
                LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_chw");
            } else {
                LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward");
            }
            bilateral_grid_slice_backward_rgbgrad_kernel<kCHW, Mapped>
                <<<pix_grid, block, 0, stream>>>(
                    grid, rgb, grad_output, grad_rgb, add_grad_in, L, H, W, h, w, shared_offset, coords);
            if constexpr (kCHW) {
                LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_rgbgrad_chw");
            } else {
                LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_rgbgrad");
            }
        };
        const auto run_mapped = [&]<bool Mapped>() {
            if (gate.seal)
                run.template operator()<Mapped, true>();
            else
                run.template operator()<Mapped, false>();
        };
        if (coords.uv)
            run_mapped.template operator()<true>();
        else
            run_mapped.template operator()<false>();
    }

    template <bool kCHW>
    static void dispatch_exposure_chroma_backward(
        const float* grid, FloatImageView rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        const int L, const int H, const int W, const int h, const int w,
        const float* shared_offset, cudaStream_t stream, const GridCoordinates coords,
        const AppearanceGradientGate gate, const float* add_grad_in) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        LFS_ASSERT_MSG(appearance_gradient_gate_valid(gate, w, h), "BilateralGrid appearance gate is incomplete");
        stream = resolve_stream(stream);
        const dim3 block(kBwdThreads, kBwdThreads);
        const dim3 pix_grid((w + kBwdThreads - 1) / kBwdThreads, (h + kBwdThreads - 1) / kBwdThreads);
        const GridGradLaunch gg = grid_grad_launch(9, L, H, W, h, w, coords.uv != nullptr);
        const auto run = [&]<bool Mapped, bool Gated>() {
            bilateral_grid_slice_exposure_chroma_gridgrad_kernel<kCHW, Mapped, Gated>
                <<<gg.blocks, kGradWarps * 32, gg.smem, stream>>>(
                    grid, rgb, grad_output, grad_grid, L, H, W, h, w, shared_offset, gg.fx_cap, gg.fy_cap, coords,
                    gate);
            if constexpr (kCHW) {
                LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_exposure_chroma_chw");
            } else {
                LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_exposure_chroma");
            }
            bilateral_grid_slice_backward_exposure_chroma_rgbgrad_kernel<kCHW, Mapped>
                <<<pix_grid, block, 0, stream>>>(
                    grid, rgb, grad_output, grad_rgb, add_grad_in, L, H, W, h, w, shared_offset, coords);
            if constexpr (kCHW) {
                LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_exposure_chroma_rgbgrad_chw");
            } else {
                LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_exposure_chroma_rgbgrad");
            }
        };
        const auto run_mapped = [&]<bool Mapped>() {
            if (gate.seal)
                run.template operator()<Mapped, true>();
            else
                run.template operator()<Mapped, false>();
        };
        if (coords.uv)
            run_mapped.template operator()<true>();
        else
            run_mapped.template operator()<false>();
    }

    void launch_bilateral_grid_slice_backward(
        const float* grid, FloatImageView rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream, GridCoordinates coords, AppearanceGradientGate gate) {
        dispatch_affine_backward<false>(grid, rgb, grad_output, grad_grid, grad_rgb, L, H, W, h, w, shared_offset,
                                        stream, coords, gate, nullptr);
    }

    void launch_bilateral_grid_slice_backward_add(
        const float* grid, FloatImageView rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream, GridCoordinates coords, AppearanceGradientGate gate, const float* add_grad_in) {
        dispatch_affine_backward<false>(grid, rgb, grad_output, grad_grid, grad_rgb, L, H, W, h, w, shared_offset,
                                        stream, coords, gate, add_grad_in);
    }

    void launch_bilateral_grid_slice_backward_chw(
        const float* grid, FloatImageView rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream, GridCoordinates coords, AppearanceGradientGate gate) {
        dispatch_affine_backward<true>(grid, rgb, grad_output, grad_grid, grad_rgb, L, H, W, h, w, shared_offset,
                                       stream, coords, gate, nullptr);
    }

    void launch_bilateral_grid_slice_backward_chw_add(
        const float* grid, FloatImageView rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream, GridCoordinates coords, AppearanceGradientGate gate, const float* add_grad_in) {
        dispatch_affine_backward<true>(grid, rgb, grad_output, grad_grid, grad_rgb, L, H, W, h, w, shared_offset,
                                       stream, coords, gate, add_grad_in);
    }

    void launch_bilateral_grid_slice_backward_exposure_chroma(
        const float* grid, FloatImageView rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream, GridCoordinates coords, AppearanceGradientGate gate) {
        dispatch_exposure_chroma_backward<false>(grid, rgb, grad_output, grad_grid, grad_rgb, L, H, W, h, w,
                                                 shared_offset, stream, coords, gate, nullptr);
    }

    void launch_bilateral_grid_slice_backward_exposure_chroma_add(
        const float* grid, FloatImageView rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream, GridCoordinates coords, AppearanceGradientGate gate, const float* add_grad_in) {
        dispatch_exposure_chroma_backward<false>(grid, rgb, grad_output, grad_grid, grad_rgb, L, H, W, h, w,
                                                 shared_offset, stream, coords, gate, add_grad_in);
    }

    void launch_bilateral_grid_slice_backward_exposure_chroma_chw(
        const float* grid, FloatImageView rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream, GridCoordinates coords, AppearanceGradientGate gate) {
        dispatch_exposure_chroma_backward<true>(grid, rgb, grad_output, grad_grid, grad_rgb, L, H, W, h, w,
                                                shared_offset, stream, coords, gate, nullptr);
    }

    void launch_bilateral_grid_slice_backward_exposure_chroma_chw_add(
        const float* grid, FloatImageView rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream, GridCoordinates coords, AppearanceGradientGate gate, const float* add_grad_in) {
        dispatch_exposure_chroma_backward<true>(grid, rgb, grad_output, grad_grid, grad_rgb, L, H, W, h, w,
                                                shared_offset, stream, coords, gate, add_grad_in);
    }

    void launch_ppisp_bilateral_slice_backward_chw(
        PPISPParamsView ppisp,
        const float* grid, FloatImageView raw_rgb, const float* grad_output,
        float* grad_grid, float* grad_mid_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset, bool exposure_chroma,
        cudaStream_t stream, GridCoordinates coords, AppearanceGradientGate gate) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        LFS_ASSERT_MSG(appearance_gradient_gate_valid(gate, w, h),
                       "Fused PPISP+BilateralGrid appearance gate is incomplete");
        stream = resolve_stream(stream);
        const dim3 block(kBwdThreads, kBwdThreads);
        const dim3 pix_grid((w + kBwdThreads - 1) / kBwdThreads, (h + kBwdThreads - 1) / kBwdThreads);
        const GridGradLaunch gg = grid_grad_launch(exposure_chroma ? 9 : 12, L, H, W, h, w, coords.uv != nullptr);
        const auto run = [&]<bool Mapped, bool Gated, bool EC>() {
            ppisp_bilateral_slice_gridgrad_chw_kernel<Mapped, Gated, EC>
                <<<gg.blocks, kGradWarps * 32, gg.smem, stream>>>(
                    ppisp, grid, raw_rgb, grad_output, grad_grid, L, H, W, h, w, shared_offset,
                    gg.fx_cap, gg.fy_cap, coords, gate);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.ppisp_slice_gridgrad_chw");
            ppisp_bilateral_slice_rgbgrad_chw_kernel<Mapped, EC>
                <<<pix_grid, block, 0, stream>>>(
                    ppisp, grid, raw_rgb, grad_output, grad_mid_rgb, L, H, W, h, w, shared_offset, coords);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.ppisp_slice_rgbgrad_chw");
        };
        const auto dispatch_ec = [&]<bool Mapped, bool Gated>() {
            if (exposure_chroma)
                run.template operator()<Mapped, Gated, true>();
            else
                run.template operator()<Mapped, Gated, false>();
        };
        const auto dispatch_gate = [&]<bool Mapped>() {
            if (gate.seal)
                dispatch_ec.template operator()<Mapped, true>();
            else
                dispatch_ec.template operator()<Mapped, false>();
        };
        if (coords.uv)
            dispatch_gate.template operator()<true>();
        else
            dispatch_gate.template operator()<false>();
    }

    __global__ void bilateral_grid_adam_update_kernel(
        float* __restrict__ grid,
        float* __restrict__ exp_avg,
        float* __restrict__ exp_avg_sq,
        const float* __restrict__ grad_grid,
        const int num_elements,
        const float lr, const float beta1, const float beta2,
        const float bias_corr1_rcp, const float bias_corr2_sqrt_rcp, const float eps,
        const float moment_scale_avg, const float moment_scale_avg_sq,
        float* __restrict__ grad_to_zero) {

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= num_elements)
            return;

        const float g = grad_grid[idx];
        float m = exp_avg[idx] * moment_scale_avg;
        float v = exp_avg_sq[idx] * moment_scale_avg_sq;

        m = beta1 * m + (1.0f - beta1) * g;
        v = beta2 * v + (1.0f - beta2) * g * g;

        exp_avg[idx] = m;
        exp_avg_sq[idx] = v;

        const float m_hat = m * bias_corr1_rcp;
        const float v_hat = v * bias_corr2_sqrt_rcp * bias_corr2_sqrt_rcp;

        grid[idx] -= lr * m_hat / (sqrtf(v_hat) + eps);
        if (grad_to_zero != nullptr) {
            grad_to_zero[idx] = 0.0f;
        }
    }

    void launch_bilateral_grid_adam_update(
        float* grid, float* exp_avg, float* exp_avg_sq, const float* grad_grid,
        int num_elements, float lr, float beta1, float beta2,
        float bias_corr1_rcp, float bias_corr2_sqrt_rcp, float eps,
        cudaStream_t stream, float moment_scale_avg, float moment_scale_avg_sq,
        float* grad_to_zero) {
        stream = resolve_stream(stream);

        const int blocks = (num_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
        bilateral_grid_adam_update_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            grid, exp_avg, exp_avg_sq, grad_grid, num_elements,
            lr, beta1, beta2, bias_corr1_rcp, bias_corr2_sqrt_rcp, eps,
            moment_scale_avg, moment_scale_avg_sq, grad_to_zero);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.adam_update");
    }

    __global__ void bilateral_grid_scale_moments_kernel(
        float* __restrict__ exp_avg,
        float* __restrict__ exp_avg_sq,
        const int num_elements,
        const float scale_avg,
        const float scale_avg_sq) {

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= num_elements)
            return;
        exp_avg[idx] *= scale_avg;
        exp_avg_sq[idx] *= scale_avg_sq;
    }

    void launch_bilateral_grid_scale_moments(
        float* exp_avg, float* exp_avg_sq, int num_elements,
        float scale_avg, float scale_avg_sq,
        cudaStream_t stream) {
        if (num_elements <= 0)
            return;
        stream = resolve_stream(stream);

        const int blocks = (num_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
        bilateral_grid_scale_moments_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            exp_avg, exp_avg_sq, num_elements, scale_avg, scale_avg_sq);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.scale_moments");
    }

    // Gradient accumulation kernel
    __global__ void bilateral_grid_accumulate_grad_kernel(
        float* __restrict__ dst,
        const float* __restrict__ src,
        const int num_elements) {

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= num_elements)
            return;
        dst[idx] += src[idx];
    }

    void launch_bilateral_grid_accumulate_grad(
        float* dst, const float* src, int num_elements,
        cudaStream_t stream) {
        stream = resolve_stream(stream);

        const int blocks = (num_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
        bilateral_grid_accumulate_grad_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            dst, src, num_elements);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.accumulate_grad");
    }

    // Initialize 3x4 affine identity: channels 0,5,10 = 1.0 (diagonal)
    __global__ void bilateral_grid_init_identity_kernel(
        float* __restrict__ grids,
        const int num_cells,
        const int num_elements) {

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= num_elements)
            return;

        const int ci = (idx / num_cells) % 12;
        const float val = (ci == 0 || ci == 5 || ci == 10) ? 1.0f : 0.0f;
        grids[idx] = val;
    }

    __global__ void bilateral_grid_project_mean_kernel(
        float* __restrict__ grids,
        const float* __restrict__ mean,
        const float* __restrict__ identity,
        const int N, const int C, const int spatial, const int per_image) {

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int total = N * C * spatial;
        if (idx >= total)
            return;

        int tmp = idx;
        tmp /= spatial;
        const int ci = tmp % C;
        tmp /= C;
        const int ni = tmp;
        const float m = per_image ? mean[ni * C + ci] : mean[ci];
        grids[idx] += identity[ci] - m;
    }

    void launch_bilateral_grid_project_mean(
        float* grids, const float* mean, const float* identity,
        int N, int C, int L, int H, int W, int per_image,
        cudaStream_t stream) {
        assert(N > 0 && C > 0 && L > 0 && H > 0 && W > 0);
        stream = resolve_stream(stream);
        const int spatial = L * H * W;
        const int total = N * C * spatial;
        const int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
        bilateral_grid_project_mean_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            grids, mean, identity, N, C, spatial, per_image);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.project_mean");
    }

    // One block per channel: reduces spatial mean in smem and shifts the slice in-place.
    __global__ void bilateral_grid_project_slice_in_place_kernel(
        float* __restrict__ grid_slice,
        const float* __restrict__ identity,
        float* __restrict__ mean_out,
        const int spatial) {
        const int ci = static_cast<int>(blockIdx.x);
        float* const ch = grid_slice + static_cast<size_t>(ci) * static_cast<size_t>(spatial);
        float local = 0.0f;
        for (int i = static_cast<int>(threadIdx.x); i < spatial; i += BLOCK_SIZE) {
            local += ch[i];
        }
        // Warp + block reduction
        for (int offset = 16; offset > 0; offset >>= 1)
            local += __shfl_down_sync(0xffffffffu, local, offset);
        __shared__ float s_warps[BLOCK_SIZE / 32];
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        if (lane == 0)
            s_warps[warp] = local;
        __syncthreads();
        __shared__ float s_shift;
        if (threadIdx.x == 0) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < BLOCK_SIZE / 32; ++w)
                total += s_warps[w];
            const float mean = total / static_cast<float>(spatial);
            if (mean_out != nullptr)
                mean_out[ci] = mean;
            s_shift = identity[ci] - mean;
        }
        __syncthreads();
        const float shift = s_shift;
        for (int i = static_cast<int>(threadIdx.x); i < spatial; i += BLOCK_SIZE) {
            ch[i] += shift;
        }
    }

    void launch_bilateral_grid_project_slice_in_place(
        float* grid_slice, const float* identity, float* mean_out,
        int C, int L, int H, int W,
        cudaStream_t stream) {
        assert(C > 0 && L > 0 && H > 0 && W > 0);
        stream = resolve_stream(stream);
        const int spatial = L * H * W;
        bilateral_grid_project_slice_in_place_kernel<<<C, BLOCK_SIZE, 0, stream>>>(
            grid_slice, identity, mean_out, spatial);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.project_slice_in_place");
    }

    __global__ void bilateral_grid_update_shared_offset_kernel(
        float* __restrict__ channel_sum,
        float* __restrict__ shared_offset,
        const float* __restrict__ identity,
        const float* __restrict__ mean_old,
        const float* __restrict__ mean_new,
        const int C, const float spatial, const float inv_n_spatial) {
        const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (c >= C)
            return;
        channel_sum[c] += (mean_new[c] - mean_old[c]) * spatial;
        shared_offset[c] = identity[c] - channel_sum[c] * inv_n_spatial;
    }

    void launch_bilateral_grid_update_shared_offset(
        float* channel_sum, float* shared_offset,
        const float* identity, const float* mean_old, const float* mean_new,
        int C, float spatial, float inv_n_spatial,
        cudaStream_t stream) {
        assert(C > 0);
        stream = resolve_stream(stream);
        const int blocks = (C + BLOCK_SIZE - 1) / BLOCK_SIZE;
        bilateral_grid_update_shared_offset_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            channel_sum, shared_offset, identity, mean_old, mean_new, C, spatial, inv_n_spatial);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.update_shared_offset");
    }

    void launch_bilateral_grid_init_identity(
        float* grids, int N, int L, int H, int W,
        cudaStream_t stream) {
        stream = resolve_stream(stream);

        const int num_cells = L * H * W;
        const int num_elements = N * 12 * num_cells;
        const int threads = BLOCK_SIZE;
        const int blocks = (num_elements + threads - 1) / threads;

        bilateral_grid_init_identity_kernel<<<blocks, threads, 0, stream>>>(
            grids, num_cells, num_elements);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.init_identity");
    }

} // namespace lfs::training::kernels
