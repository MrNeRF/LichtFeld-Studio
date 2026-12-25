/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/cuda_error.hpp"
#include "nn_device.cuh"

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace lfs::core::nn::kernels::detail {

    __device__ __forceinline__ float load_a_f32(const float* a, int row, int col, int m,
                                                int k, bool trans_a) {
        if (row >= m || col >= k) {
            return 0.0f;
        }
        return trans_a ? __ldg(&a[col * m + row]) : __ldg(&a[row * k + col]);
    }

    __device__ __forceinline__ float load_b_f32(const float* b, int row, int col, int n,
                                                int k, bool trans_b) {
        if (row >= k || col >= n) {
            return 0.0f;
        }
        return trans_b ? __ldg(&b[col * k + row]) : __ldg(&b[row * n + col]);
    }

    __device__ __forceinline__ void store_c_f32(float* C, int gr, int gc, int m, int n,
                                                float v, const float* bias, int activation,
                                                bool trans_c, const float* residual,
                                                const float* scale) {
        if (gr >= m || gc >= n) {
            return;
        }
        if (bias) {
            v += __ldg(&bias[gc]);
        }
        v = device::apply_activation(v, activation);
        if (scale) {
            v *= __ldg(&scale[gc]);
        }
        if (residual) {
            v += residual[static_cast<long long>(gr) * n + gc];
        }
        if (trans_c) {
            C[static_cast<long long>(gc) * m + gr] = v;
        } else {
            C[static_cast<long long>(gr) * n + gc] = v;
        }
    }

    __device__ __forceinline__ void store_c_f16(__half* C, int gr, int gc, int m, int n,
                                                float v, const __half* bias, int activation,
                                                bool trans_c, const __half* residual,
                                                const __half* scale, int scatter_h,
                                                int scatter_w) {
        if (gr >= m || gc >= n) {
            return;
        }
        if (bias) {
            v += __half2float(bias[scatter_h > 0 ? gc / 4 : gc]);
        }
        // The WMMA kernels unroll this epilogue once per accumulator. Inlining GELU/SiLU
        // into every copy made one 128x64 kernel 1.49 MB of PTX (3.6 s of driver JIT)
        // instead of 0.17 MB (0.2 s), and ran slower. ReLU stays inline. Bitwise identical.
        if (activation == 1) {
            v = fmaxf(v, 0.0f);
        } else if (activation >= 2 && activation <= 4) {
            v = device::apply_activation_out_of_line(v, activation);
        }
        if (scale) {
            v *= __half2float(scale[gc]);
        }
        if (residual) {
            v += __half2float(residual[static_cast<long long>(gr) * n + gc]);
        }
        const __half h = __float2half_rn(v);
        if (scatter_h > 0) {
            const int hw = scatter_h * scatter_w;
            const int ni = hw > 0 ? gr / hw : 0;
            const int spatial = hw > 0 ? gr % hw : gr;
            const int ih = scatter_w > 0 ? spatial / scatter_w : 0;
            const int iw = scatter_w > 0 ? spatial % scatter_w : 0;
            const int oc = gc / 4;
            const int kh = (gc & 3) >> 1;
            const int kw = gc & 1;
            const int oh = ih * 2 + kh;
            const int ow = iw * 2 + kw;
            const int out_h = scatter_h * 2;
            const int out_w = scatter_w * 2;
            const int cout = n / 4;
            C[((((static_cast<long long>(ni) * cout + oc) * out_h) + oh) * out_w) + ow] = h;
            return;
        }
        if (trans_c) {
            C[static_cast<long long>(gc) * m + gr] = h;
        } else {
            C[static_cast<long long>(gr) * n + gc] = h;
        }
    }

    void launch_hgemm_nt_aligned_128x128(const __half* a, const __half* b, __half* c,
                                         const __half* bias, int m, int n, int k,
                                         long long stride_a, long long stride_b,
                                         long long stride_c, int batch, int activation,
                                         cudaStream_t stream, const __half* residual,
                                         const __half* scale);

    void launch_hgemm_nt_aligned_128x64(const __half* a, const __half* b, __half* c,
                                        const __half* bias, int m, int n, int k,
                                        long long stride_a, long long stride_b,
                                        long long stride_c, int batch, int activation,
                                        cudaStream_t stream, const __half* residual,
                                        const __half* scale);

    void launch_hgemm_wmma_generic(const __half* a, const __half* b, __half* c, const __half* bias,
                                   int m, int n, int k, long long stride_a, long long stride_b,
                                   long long stride_c, int batch, bool trans_a, bool trans_b,
                                   int activation, bool trans_c, cudaStream_t stream,
                                   const __half* residual, const __half* scale, int scatter_h,
                                   int scatter_w);

} // namespace lfs::core::nn::kernels::detail
