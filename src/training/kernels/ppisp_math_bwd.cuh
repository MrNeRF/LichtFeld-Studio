/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: GPL-3.0-or-later AND Apache-2.0
 *
 * Based on NVIDIA PPISP implementation.
 */

#pragma once

#include "ppisp_math.cuh"

// Matrix backward helpers
__device__ __forceinline__ float2x2 ppisp_transpose_2x2(const float2x2& A) {
    float2x2 AT;
    AT(0, 0) = A(0, 0);
    AT(0, 1) = A(1, 0);
    AT(1, 0) = A(0, 1);
    AT(1, 1) = A(1, 1);
    return AT;
}

__device__ __forceinline__ void ppisp_mul_bwd(const float2x2& A, const float2& x, const float2& grad_y,
                                              float2x2& grad_A, float2& grad_x) {
    grad_x = ppisp_transpose_2x2(A) * grad_y;

#pragma unroll
    for (int i = 0; i < 2; i++) {
        float grad_y_i = (i == 0) ? grad_y.x : grad_y.y;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float x_j = (j == 0) ? x.x : x.y;
            grad_A(i, j) = grad_y_i * x_j;
        }
    }
}

__device__ __forceinline__ void ppisp_mul_bwd(const float3x3& A, const float3& x, const float3& grad_y,
                                              float3x3& grad_A, float3& grad_x) {
    grad_x = ppisp_transpose(A) * grad_y;

#pragma unroll
    for (int i = 0; i < 3; i++) {
        float grad_y_i = (i == 0) ? grad_y.x : (i == 1) ? grad_y.y
                                                        : grad_y.z;
#pragma unroll
        for (int j = 0; j < 3; j++) {
            float x_j = (j == 0) ? x.x : (j == 1) ? x.y
                                                  : x.z;
            grad_A(i, j) = grad_y_i * x_j;
        }
    }
}

// Exposure backward
__device__ __forceinline__ void ppisp_apply_exposure_bwd(const float3& rgb_in, float exposure_param,
                                                         const float3& grad_rgb_out, float3& grad_rgb_in,
                                                         float& grad_exposure_param) {
    const float exposure_factor = exp2f(ppisp_exposure_value(exposure_param));
    const float3 rgb_out = rgb_in * exposure_factor;
    const bool exposure_has_gradient = isfinite(exposure_param) &&
                                       exposure_param > PPISP_MIN_EXPOSURE_EV &&
                                       exposure_param < PPISP_MAX_EXPOSURE_EV;
    grad_exposure_param = exposure_has_gradient
                              ? ppisp_dot(grad_rgb_out, rgb_out) * 0.69314718f
                              : 0.0f;
    if (!isfinite(grad_exposure_param))
        grad_exposure_param = 0.0f;
    grad_rgb_in = grad_rgb_out * exposure_factor;
}

// Algebraic, low-register homography backward (exact match to T * D * S_inv / H(2,2)).
__device__ __forceinline__ void ppisp_compute_homography_bwd_impl(const ColorPPISPParams* color_params,
                                                                  const float3x3& grad_H,
                                                                  ColorPPISPParams* grad_color_params) {
    const float2 b_lat = ppisp_finite_or_zero(color_params->b);
    const float2 r_lat = ppisp_finite_or_zero(color_params->r);
    const float2 g_lat = ppisp_finite_or_zero(color_params->g);
    const float2 n_lat = ppisp_finite_or_zero(color_params->n);

    const float bx = __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[0][0], b_lat.x, PPISP_COLOR_PINV_BLOCKS[0][1] * b_lat.y);
    const float by = __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[0][2], b_lat.x, PPISP_COLOR_PINV_BLOCKS[0][3] * b_lat.y);
    const float rx = 1.0f + __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[1][0], r_lat.x, PPISP_COLOR_PINV_BLOCKS[1][1] * r_lat.y);
    const float ry = __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[1][2], r_lat.x, PPISP_COLOR_PINV_BLOCKS[1][3] * r_lat.y);
    const float gx = __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[2][0], g_lat.x, PPISP_COLOR_PINV_BLOCKS[2][1] * g_lat.y);
    const float gy = 1.0f + __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[2][2], g_lat.x, PPISP_COLOR_PINV_BLOCKS[2][3] * g_lat.y);
    const float wx = (1.0f / 3.0f) + __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[3][0], n_lat.x, PPISP_COLOR_PINV_BLOCKS[3][1] * n_lat.y);
    const float wy = (1.0f / 3.0f) + __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[3][2], n_lat.x, PPISP_COLOR_PINV_BLOCKS[3][3] * n_lat.y);

    const float3 r0 = make_float3(wy - by, wy - ry, wy - gy);
    const float3 r1 = make_float3(bx - wx, rx - wx, gx - wx);

    float3 lam = ppisp_cross(r0, r1);
    int branch = 0;
    float3 r2 = make_float3(0.0f, 0.0f, 0.0f);
    if (ppisp_dot(lam, lam) < 1.0e-20f) {
        r2 = make_float3(wx * by - wy * bx, wx * ry - wy * rx, wx * gy - wy * gx);
        lam = ppisp_cross(r0, r2);
        branch = 1;
        if (ppisp_dot(lam, lam) < 1.0e-20f) {
            lam = ppisp_cross(r1, r2);
            branch = 2;
        }
    }

    // Normalization backward: H = H_unnorm / s where s = H_unnorm(2,2) == lam.x.
    float gH00 = grad_H.m[0], gH01 = grad_H.m[1], gH02 = grad_H.m[2];
    float gH10 = grad_H.m[3], gH11 = grad_H.m[4], gH12 = grad_H.m[5];
    float gH20 = grad_H.m[6], gH21 = grad_H.m[7], gH22 = grad_H.m[8];
    const float s = lam.x;
    if (fabsf(s) > 1.0e-20f) {
        const float inv_s = 1.0f / s;
        const float inv_s2 = inv_s * inv_s;
        const float h02 = lam.x * bx;
        const float h12 = lam.x * by;
        const float dot_gH =
            gH00 * (lam.y * rx - h02) + gH01 * (lam.z * gx - h02) + gH02 * h02 +
            gH10 * (lam.y * ry - h12) + gH11 * (lam.z * gy - h12) + gH12 * h12 +
            gH20 * (lam.y - lam.x) + gH21 * (lam.z - lam.x) + gH22 * lam.x;
        gH00 *= inv_s;
        gH01 *= inv_s;
        gH02 *= inv_s;
        gH10 *= inv_s;
        gH11 *= inv_s;
        gH12 *= inv_s;
        gH20 *= inv_s;
        gH21 *= inv_s;
        gH22 = gH22 * inv_s - dot_gH * inv_s2;
    }

    // grad_TD = grad_H_unnorm * S_inv^T: col0 = -c0 - c1 + c2, col1 = c0, col2 = c1.
    const float gTD00 = -gH00 - gH01 + gH02;
    const float gTD10 = -gH10 - gH11 + gH12;
    const float gTD20 = -gH20 - gH21 + gH22;

    // grad_lambda = diag(T^T * grad_TD)
    const float3 grad_lambda = make_float3(
        __fmaf_rn(bx, gTD00, __fmaf_rn(by, gTD10, gTD20)),
        __fmaf_rn(rx, gH00, __fmaf_rn(ry, gH10, gH20)),
        __fmaf_rn(gx, gH01, __fmaf_rn(gy, gH11, gH21)));

    // Nullspace backward: rows of grad_M
    float3 gr0 = make_float3(0.0f, 0.0f, 0.0f);
    float3 gr1 = make_float3(0.0f, 0.0f, 0.0f);
    float3 gr2 = make_float3(0.0f, 0.0f, 0.0f);
    if (branch == 0) {
        gr0 = ppisp_cross(r1, grad_lambda);
        gr1 = ppisp_cross(grad_lambda, r0);
    } else if (branch == 1) {
        gr0 = ppisp_cross(r2, grad_lambda);
        gr2 = ppisp_cross(grad_lambda, r0);
    } else {
        gr1 = ppisp_cross(r2, grad_lambda);
        gr2 = ppisp_cross(grad_lambda, r1);
    }

    // Combine grad_T = grad_TD * D + skew^T * grad_M (only rows 0 and 1 needed).
    const float2 grad_bd = make_float2(
        __fmaf_rn(lam.x, gTD00, gr1.x - wy * gr2.x),
        __fmaf_rn(lam.x, gTD10, -gr0.x + wx * gr2.x));
    const float2 grad_rd = make_float2(
        __fmaf_rn(lam.y, gH00, gr1.y - wy * gr2.y),
        __fmaf_rn(lam.y, gH10, -gr0.y + wx * gr2.y));
    const float2 grad_gd = make_float2(
        __fmaf_rn(lam.z, gH01, gr1.z - wy * gr2.z),
        __fmaf_rn(lam.z, gH11, -gr0.z + wx * gr2.z));

    // grad_t_gray from grad_skew = grad_M * T^T
    const float2 grad_nd = make_float2(
        (gr2.x * by + gr2.y * ry + gr2.z * gy) - (gr1.x + gr1.y + gr1.z),
        (gr0.x + gr0.y + gr0.z) - (gr2.x * bx + gr2.y * rx + gr2.z * gx));

    // Backprop through 2x2 ZCA pinv blocks (zca^T * grad)
    grad_color_params->b.x += __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[0][0], grad_bd.x, PPISP_COLOR_PINV_BLOCKS[0][2] * grad_bd.y);
    grad_color_params->b.y += __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[0][1], grad_bd.x, PPISP_COLOR_PINV_BLOCKS[0][3] * grad_bd.y);
    grad_color_params->r.x += __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[1][0], grad_rd.x, PPISP_COLOR_PINV_BLOCKS[1][2] * grad_rd.y);
    grad_color_params->r.y += __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[1][1], grad_rd.x, PPISP_COLOR_PINV_BLOCKS[1][3] * grad_rd.y);
    grad_color_params->g.x += __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[2][0], grad_gd.x, PPISP_COLOR_PINV_BLOCKS[2][2] * grad_gd.y);
    grad_color_params->g.y += __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[2][1], grad_gd.x, PPISP_COLOR_PINV_BLOCKS[2][3] * grad_gd.y);
    grad_color_params->n.x += __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[3][0], grad_nd.x, PPISP_COLOR_PINV_BLOCKS[3][2] * grad_nd.y);
    grad_color_params->n.y += __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[3][1], grad_nd.x, PPISP_COLOR_PINV_BLOCKS[3][3] * grad_nd.y);
}

// Main homography backward
__device__ __forceinline__ void ppisp_compute_homography_bwd(const ColorPPISPParams* color_params,
                                                             const float3x3& grad_H,
                                                             ColorPPISPParams* grad_color_params) {
    ppisp_compute_homography_bwd_impl(color_params, grad_H, grad_color_params);
}

// Color correction backward
__device__ __forceinline__ void ppisp_apply_color_correction_bwd(const float3& rgb_in,
                                                                 const ColorPPISPParams* color_params,
                                                                 const float3& grad_rgb_out, float3& grad_rgb_in,
                                                                 ColorPPISPParams* grad_color_params,
                                                                 const bool train_params = true) {
    float3x3 H = ppisp_compute_homography(color_params);

    const float3 rgb = make_float3(fmaxf(rgb_in.x, 0.0f), fmaxf(rgb_in.y, 0.0f), fmaxf(rgb_in.z, 0.0f));
    float intensity = rgb.x + rgb.y + rgb.z;
    float3 rgi_in = make_float3(rgb.x, rgb.y, intensity);
    float3 rgi_out = H * rgi_in;

    const float z_safe = fmaxf(rgi_out.z, 0.0f);
    float norm_factor = __fdividef(intensity, z_safe + 1.0e-5f);

    float3 grad_rgi_out_norm;
    grad_rgi_out_norm.x = grad_rgb_out.x - grad_rgb_out.z;
    grad_rgi_out_norm.y = grad_rgb_out.y - grad_rgb_out.z;
    grad_rgi_out_norm.z = grad_rgb_out.z;

    float3 grad_rgi_out = grad_rgi_out_norm * norm_factor;
    float grad_norm_factor = ppisp_dot(grad_rgi_out_norm, rgi_out);
    // d(norm_factor)/d(rgi_out.z) is zero on the clamped (z <= 0) side.
    float grad_rgi_out_z_norm = 0.0f;
    if (rgi_out.z > 0.0f) {
        grad_rgi_out_z_norm = -grad_norm_factor * norm_factor / (rgi_out.z + 1.0e-5f);
    }
    grad_rgi_out.z = grad_rgi_out.z + grad_rgi_out_z_norm;

    float3x3 grad_H;
    float3 grad_rgi_in;
    ppisp_mul_bwd(H, rgi_in, grad_rgi_out, grad_H, grad_rgi_in);

    grad_rgb_in.x = grad_rgi_in.x + grad_rgi_in.z;
    grad_rgb_in.y = grad_rgi_in.y + grad_rgi_in.z;
    grad_rgb_in.z = grad_rgi_in.z;

    // Differentiate the numerator directly, including at very low intensity.
    const float grad_intensity = __fdividef(grad_norm_factor, z_safe + 1.0e-5f);

    grad_rgb_in.x = grad_rgb_in.x + grad_intensity;
    grad_rgb_in.y = grad_rgb_in.y + grad_intensity;
    grad_rgb_in.z = grad_rgb_in.z + grad_intensity;

    // Match the lower clamp in the forward color-correction stage.
    if (rgb_in.x < 0.0f)
        grad_rgb_in.x = 0.0f;
    if (rgb_in.y < 0.0f)
        grad_rgb_in.y = 0.0f;
    if (rgb_in.z < 0.0f)
        grad_rgb_in.z = 0.0f;

    if (train_params)
        ppisp_compute_homography_bwd(color_params, grad_H, grad_color_params);
}
