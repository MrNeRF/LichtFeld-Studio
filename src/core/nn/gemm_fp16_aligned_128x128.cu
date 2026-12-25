/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gemm_fp16_aligned_detail.cuh"
#include "nn_kernels.hpp"

#include <cassert>

namespace lfs::core::nn::kernels {

    namespace detail {

        void launch_hgemm_nt_aligned_128x128(const __half* a, const __half* b, __half* c,
                                             const __half* bias, int m, int n, int k,
                                             long long stride_a, long long stride_b,
                                             long long stride_c, int batch, int activation,
                                             cudaStream_t stream, const __half* residual,
                                             const __half* scale) {
            constexpr int BM = 128, BN = 128;
            dim3 block(256);
            dim3 grid((m + BM - 1) / BM, (n + BN - 1) / BN, batch);
            const bool k32 = (k % 32 == 0) && k >= 32;
            if (k32) {
                hgemm_nt_aligned_kernel<BM, BN, 32><<<grid, block, 0, stream>>>(
                    a, b, c, bias, m, n, k, stride_a, stride_b, stride_c, activation, residual,
                    scale);
                LFS_CUDA_LAUNCH_CHECK(stream, "nn.gemm.hgemm_nt_128x128x32");
            } else {
                hgemm_nt_aligned_kernel<BM, BN, 16><<<grid, block, 0, stream>>>(
                    a, b, c, bias, m, n, k, stride_a, stride_b, stride_c, activation, residual,
                    scale);
                LFS_CUDA_LAUNCH_CHECK(stream, "nn.gemm.hgemm_nt_128x128x16");
            }
        }

    } // namespace detail

    void gemm_fp16_splitk2(const void* x, const void* weight, const void* bias, void* y,
                           int rows, int cols, int inner, cudaStream_t stream) {
        if (rows <= 0 || cols <= 0)
            return;
        assert(inner > 0 && inner % 64 == 0);
        const dim3 grid((rows + 127) / 128, (cols + 127) / 128);
        detail::hgemm_nt_aligned_kernel<128, 128, 32, true><<<grid, 256, 0, stream>>>(
            static_cast<const __half*>(x), static_cast<const __half*>(weight),
            static_cast<__half*>(y), static_cast<const __half*>(bias), rows, cols, inner,
            0, 0, 0, 0, nullptr, nullptr);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.gemm.fp16_splitk2");
    }

} // namespace lfs::core::nn::kernels
