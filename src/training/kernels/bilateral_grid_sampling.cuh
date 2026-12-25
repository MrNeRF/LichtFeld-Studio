/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "bilateral_coordinates.cuh"
#include "ppisp_math_bwd.cuh"
#include "training/kernels/memory_ops.cuh"

namespace lfs::training::kernels {

    using namespace lfs::core;

    inline constexpr int kAffineCoefficients = 12;
    inline constexpr int kExposureChromaCoefficients = 9;

    __device__ __forceinline__ float load_grid_offset(const float* __restrict__ shared_offset, int ci) {
        return shared_offset ? shared_offset[ci] : 0.0f;
    }

    __device__ __forceinline__ float3 finite_or(const float3 v, const float fallback) {
        return {isfinite(v.x) ? v.x : fallback, isfinite(v.y) ? v.y : fallback, isfinite(v.z) ? v.z : fallback};
    }

    // Index of channel c of one pixel in a planar (CHW) or interleaved (HWC) image. Form it right at the access:
    // computing the three indices up front costs the forward kernels a spill.
    template <bool kCHW>
    __device__ __forceinline__ size_t rgb_index(const size_t pixel, const size_t num_pixels, const size_t c) {
        return kCHW ? c * num_pixels + pixel : pixel * 3u + c;
    }

    template <bool kCHW>
    __device__ __forceinline__ float3 load_rgb(const FloatImageView& image, const size_t pixel, const size_t n) {
        return {image.load(rgb_index<kCHW>(pixel, n, 0)), image.load(rgb_index<kCHW>(pixel, n, 1)),
                image.load(rgb_index<kCHW>(pixel, n, 2))};
    }

    template <bool kCHW>
    __device__ __forceinline__ float3 load_rgb_gradient(const float* grad, const size_t pixel, const size_t n) {
        if constexpr (kCHW) {
            return {grad[pixel], grad[n + pixel], grad[2u * n + pixel]};
        } else {
            const RgbTriplet v = load_rgb_cs(grad + pixel * 3u);
            return {v.r, v.g, v.b};
        }
    }

    // The grid cell around one pixel. z_free is false where the guidance sits on a z plane or is clamped to one, so
    // the cell passes no gradient back through the guidance.
    struct GridCell {
        int x0, x1, y0, y1, z0, z1;
        float fx, fy, fz;
        bool z_free;
    };

    template <bool Mapped>
    __device__ __forceinline__ GridCell locate_grid_cell(
        const GridCoordinates& coords, const float3 rgb,
        const int wi, const int hi, const int w, const int h,
        const int L, const int H, const int W) {
        const auto position = grid_position<Mapped>(coords, wi, hi, w, h, W, H);
        const float x = position.x, y = position.y;
        const float guidance = fminf(1.0f, fmaxf(0.0f, kC2G_r * rgb.x + kC2G_g * rgb.y + kC2G_b * rgb.z));
        const float z = guidance * (L - 1);

        GridCell cell;
        cell.x0 = floorf(x);
        cell.y0 = floorf(y);
        const int z_floor = floorf(z);
        cell.x1 = Mapped && coords.periodic ? (cell.x0 + 1) % W : min(cell.x0 + 1, W - 1);
        cell.y1 = min(cell.y0 + 1, H - 1);
        cell.z0 = min(max(z_floor, 0), L - 1);
        cell.z1 = min(max(z_floor + 1, 0), L - 1);
        cell.fx = x - cell.x0;
        cell.fy = y - cell.y0;
        cell.fz = z - cell.z0;
        cell.z_free = cell.z0 != z && cell.z1 != z;
        return cell;
    }

    // Reads coefficients of one grid slice at one cell.
    struct GridSampler {
        const float* grid;
        const float* shared_offset;
        float w00, w01, w10, w11, fz;
        int x0, x1, row0, row1;
        int plane0, plane1, coefficient_stride;

        __device__ __forceinline__ GridSampler(const float* grid_slice, const float* offset, const GridCell& cell,
                                               const int L, const int H, const int W)
            : grid(grid_slice),
              shared_offset(offset),
              w00((1.0f - cell.fx) * (1.0f - cell.fy)),
              w01(cell.fx * (1.0f - cell.fy)),
              w10((1.0f - cell.fx) * cell.fy),
              w11(cell.fx * cell.fy),
              fz(cell.fz),
              x0(cell.x0),
              x1(cell.x1),
              row0(cell.y0 * W),
              row1(cell.y1 * W),
              plane0(cell.z0 * (H * W)),
              plane1(cell.z1 * (H * W)),
              coefficient_stride(L * (H * W)) {}

        __device__ __forceinline__ float plane(const int base) const {
            return w00 * load_ro(&grid[base + row0 + x0]) + w01 * load_ro(&grid[base + row0 + x1]) +
                   w10 * load_ro(&grid[base + row1 + x0]) + w11 * load_ro(&grid[base + row1 + x1]);
        }
        __device__ __forceinline__ float lower(const int ci) const { return plane(ci * coefficient_stride + plane0); }
        __device__ __forceinline__ float upper(const int ci) const { return plane(ci * coefficient_stride + plane1); }
        __device__ __forceinline__ float offset(const int ci) const { return load_grid_offset(shared_offset, ci); }

        __device__ __forceinline__ float sample(const int ci, float& dz) const {
            const float c0 = lower(ci);
            const float c1 = upper(ci);
            dz = c1 - c0;
            return c0 + dz * fz + offset(ci);
        }
        __device__ __forceinline__ float operator()(const int ci) const {
            float dz;
            return sample(ci, dz);
        }
    };

    // Affine coefficient ci maps input ci % 4 (r, g, b, 1) to output channel ci / 4.
    __device__ __forceinline__ float affine_input(const float3 rgb, const int ci) {
        const int si = ci % 4;
        return si == 0 ? rgb.x : si == 1 ? rgb.y
                             : si == 2   ? rgb.z
                                         : 1.0f;
    }

    template <typename Vec>
    __device__ __forceinline__ auto& affine_output(Vec& rgb, const int ci) {
        const int di = ci / 4;
        return di == 0 ? rgb.x : di == 1 ? rgb.y
                                         : rgb.z;
    }

    // Exposure-chroma coefficient 0 is the exposure, 1 to 8 are the PPISP color parameters.
    template <typename Coefficients>
    __device__ __forceinline__ ColorPPISPParams exposure_chroma_color(const Coefficients& coefficient) {
        ColorPPISPParams params;
        params.b = make_float2(coefficient(1), coefficient(2));
        params.r = make_float2(coefficient(3), coefficient(4));
        params.g = make_float2(coefficient(5), coefficient(6));
        params.n = make_float2(coefficient(7), coefficient(8));
        return params;
    }

    // Color of one pixel after the grid slice.
    template <bool ExposureChroma>
    __device__ __forceinline__ float3 apply_grid(const GridSampler& coefficient, const float3 rgb) {
        if constexpr (ExposureChroma) {
            float3 exposed;
            ppisp_apply_exposure(rgb, coefficient(0), exposed);
            const ColorPPISPParams params = exposure_chroma_color(coefficient);
            float3 out;
            ppisp_apply_color_correction(exposed, &params, out);
            return out;
        } else {
            float3 out = {0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ci = 0; ci < kAffineCoefficients; ++ci)
                affine_output(out, ci) += coefficient(ci) * affine_input(rgb, ci);
            return out;
        }
    }

    __device__ __forceinline__ void exposure_chroma_param_vjp(
        const float3 rgb_in,
        const float* __restrict__ sampled,
        const float3 grad_out,
        float3& grad_rgb_in,
        float* __restrict__ dL_dsampled) {
        const ColorPPISPParams params = exposure_chroma_color([&](const int ci) { return sampled[ci]; });
        float3 rgb_exp;
        ppisp_apply_exposure(rgb_in, sampled[0], rgb_exp);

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

    // Gradient with respect to the pixel color going into the grid slice, both through the coefficients' inputs and
    // through the guidance that picks the z position.
    template <bool ExposureChroma>
    __device__ __forceinline__ float3 grid_rgb_gradient(const GridSampler& coefficient, const GridCell& cell,
                                                        const int L, const float3 rgb, const float3 grad) {
        float3 out;
        float guidance_grad = 0.0f;
        if constexpr (ExposureChroma) {
            float sampled[kExposureChromaCoefficients];
            float dz[kExposureChromaCoefficients];
#pragma unroll
            for (int ci = 0; ci < kExposureChromaCoefficients; ++ci)
                sampled[ci] = coefficient.sample(ci, dz[ci]);
            float dL[kExposureChromaCoefficients];
            exposure_chroma_param_vjp(rgb, sampled, grad, out, dL);
#pragma unroll
            for (int ci = 0; ci < kExposureChromaCoefficients; ++ci)
                guidance_grad = __fmaf_rn(dz[ci], dL[ci], guidance_grad);
            guidance_grad *= static_cast<float>(L - 1) * static_cast<float>(cell.z_free);
        } else {
            out = {0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ci = 0; ci < kAffineCoefficients; ++ci) {
                const float gout = affine_output(grad, ci);
                const float offset = coefficient.offset(ci);
                const float c0 = coefficient.lower(ci) + offset;
                const float c1 = coefficient.upper(ci) + offset;
                const float value = c0 + (c1 - c0) * coefficient.fz;
                const int si = ci % 4;
                if (si < 3)
                    (si == 0 ? out.x : si == 1 ? out.y
                                               : out.z) += value * gout;
                guidance_grad += (c1 - c0) * (L - 1) * affine_input(rgb, ci) * gout;
            }
            guidance_grad *= static_cast<float>(cell.z_free);
        }
        return {out.x + kC2G_r * guidance_grad, out.y + kC2G_g * guidance_grad, out.z + kC2G_b * guidance_grad};
    }

    // PPISP evaluated in registers on one raw pixel, so the fused kernels need no image between the two corrections.
    struct PPISPPixel {
        const PPISPBlockConstants& constants;
        int camera_idx, frame_idx;

        __device__ __forceinline__ float3 operator()(const float3 raw, const int wi, const int hi,
                                                     const int w, const int h) const {
            const float max_res = fmaxf(static_cast<float>(w), static_cast<float>(h));
            const float2 uv = make_float2(
                __fdividef(static_cast<float>(wi) + 0.5f - static_cast<float>(w) * 0.5f, max_res),
                __fdividef(static_cast<float>(hi) + 0.5f - static_cast<float>(h) * 0.5f, max_res));
            return ppisp_apply_forward_precomputed(raw, constants, uv, camera_idx, frame_idx);
        }
    };

    // The slice input is the image itself.
    struct PlainPixel {
        __device__ __forceinline__ float3 operator()(const float3 rgb, int, int, int, int) const { return rgb; }
    };

    __device__ __forceinline__ void load_ppisp_block_constants(const PPISPParamsView& ppisp, PPISPBlockConstants& out) {
        ppisp_load_block_constants(
            ppisp.exposure,
            reinterpret_cast<const VignettingChannelParams*>(ppisp.vignetting),
            reinterpret_cast<const ColorPPISPParams*>(ppisp.color),
            reinterpret_cast<const CRFPPISPChannelParams*>(ppisp.crf),
            ppisp.camera_idx, ppisp.frame_idx, out);
    }

} // namespace lfs::training::kernels
