/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "lfs/core/memory_ops.cuh"
#include "ppisp_math_bwd.cuh"

namespace lfs::training::kernels {

    using namespace lfs::core;

    __device__ __forceinline__ float load_grid_offset(const float* __restrict__ shared_offset, int ci) {
        return shared_offset ? shared_offset[ci] : 0.0f;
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

} // namespace lfs::training::kernels
