/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gemm_fp16_aligned_detail.cuh"

namespace lfs::core::nn::kernels::detail {

    void launch_hgemm_nt_aligned_128x64(const __half* a, const __half* b, __half* c,
                                        const __half* bias, int m, int n, int k,
                                        long long stride_a, long long stride_b,
                                        long long stride_c, int batch, int activation,
                                        cudaStream_t stream, const __half* residual,
                                        const __half* scale) {
        constexpr int BM = 128, BN = 64;
        dim3 block(256);
        dim3 grid((m + BM - 1) / BM, (n + BN - 1) / BN, batch);
        const bool k32 = (k % 32 == 0) && k >= 32;
        if (k32) {
            hgemm_nt_aligned_kernel<BM, BN, 32><<<grid, block, 0, stream>>>(
                a, b, c, bias, m, n, k, stride_a, stride_b, stride_c, activation, residual, scale);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.gemm.hgemm_nt_128x64x32");
        } else {
            hgemm_nt_aligned_kernel<BM, BN, 16><<<grid, block, 0, stream>>>(
                a, b, c, bias, m, n, k, stride_a, stride_b, stride_c, activation, residual, scale);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.gemm.hgemm_nt_128x64x16");
        }
    }

} // namespace lfs::core::nn::kernels::detail
