/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "gemm_detail.cuh"

#include <mma.h>

namespace lfs::core::nn::kernels::detail {

    __device__ __forceinline__ void store_nt_pair(__half* C, int gr, int gc, int m, int n,
                                                  float v0, float v1, const __half* bias,
                                                  int activation, const __half* residual,
                                                  const __half* scale) {
        const bool r_ok = gr < m;
        const bool c0 = r_ok && gc < n;
        const bool c1 = r_ok && (gc + 1) < n;
        if (!c0 && !c1) {
            return;
        }
        if (bias) {
            if (c0) {
                v0 += __half2float(__ldg(bias + gc));
            }
            if (c1) {
                v1 += __half2float(__ldg(bias + gc + 1));
            }
        }
        v0 = device::apply_activation(v0, activation);
        v1 = device::apply_activation(v1, activation);
        if (scale) {
            if (c0) {
                v0 *= __half2float(__ldg(scale + gc));
            }
            if (c1) {
                v1 *= __half2float(__ldg(scale + gc + 1));
            }
        }
        const long long base = static_cast<long long>(gr) * n + gc;
        if (residual) {
            if (c0) {
                v0 += __half2float(residual[base]);
            }
            if (c1) {
                v1 += __half2float(residual[base + 1]);
            }
        }
        if (c0 && c1 && (reinterpret_cast<uintptr_t>(C + base) & 3u) == 0) {
            *reinterpret_cast<__half2*>(C + base) = __floats2half2_rn(v0, v1);
        } else if (c0) {
            C[base] = __float2half_rn(v0);
            if (c1) {
                C[base + 1] = __float2half_rn(v1);
            }
        } else {
            C[base + 1] = __float2half_rn(v1);
        }
    }

    // NT (C = A @ Bᵀ) double-buffered WMMA. A is [M,K] row-major, B is [N,K].
    // Requires K%8==0 so every 16-byte vector is in-bounds or fully OOB
    // (predicated cp.async, no scalar K-tail). 8 warps: 4×2 for BN=64
    // (32×32/warp) or 2×4 for BN=128 (64×32/warp).
    template <int BM, int BN, int BK, bool kSplitHalf = false>
    __global__ void __launch_bounds__(256, kSplitHalf ? 1 : ((BN <= 64 && BK <= 32) ? 3 : 2))
        hgemm_nt_aligned_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                __half* __restrict__ C, const __half* __restrict__ bias,
                                int m, int n, int k, long long stride_a, long long stride_b,
                                long long stride_c, int activation,
                                const __half* __restrict__ residual,
                                const __half* __restrict__ scale) {
        const int batch = static_cast<int>(blockIdx.z);
        A += batch * stride_a;
        B += batch * stride_b;
        C += batch * stride_c;
        if (residual) {
            residual += batch * stride_c;
        }

        const int tid = static_cast<int>(threadIdx.x);
        const int block_row = static_cast<int>(blockIdx.x) * BM;
        const int block_col = static_cast<int>(blockIdx.y) * BN;

#if __CUDA_ARCH__ >= 700
        using namespace nvcuda::wmma;
        constexpr int WM = 16;
        constexpr int WN = 16;
        constexpr int WK = 16;
        constexpr int kWarpM = (BN == 64) ? 4 : 2;
        constexpr int kWarpN = (BN == 64) ? 2 : 4;
        constexpr int kFragM = (BM / kWarpM) / WM;
        constexpr int kFragN = (BN / kWarpN) / WN;
        constexpr int kAVecs = (BM * BK) / (256 * 8);
        constexpr int kBVecs = (BN * BK) / (256 * 8);

        const int warp_id = tid / 32;
        const int warp_m = warp_id / kWarpN;
        const int warp_n = warp_id % kWarpN;
        const int lane = tid % 32;

        constexpr int SK = BK + 8;
        __shared__ __align__(16) __half As[2][BM][SK];
        __shared__ __align__(16) __half Bs[2][BN][SK];

        fragment<matrix_a, WM, WN, WK, __half, row_major> a_frag[kFragM];
        fragment<matrix_b, WM, WN, WK, __half, col_major> b_frag[kFragN];
        fragment<accumulator, WM, WN, WK, float> c_frag[kFragM][kFragN];
        fragment<accumulator, WM, WN, WK, float> first_part[kFragM][kFragN];
#pragma unroll
        for (int i = 0; i < kFragM; ++i) {
#pragma unroll
            for (int j = 0; j < kFragN; ++j) {
                fill_fragment(c_frag[i][j], 0.0f);
                if constexpr (kSplitHalf) {
                    fill_fragment(first_part[i][j], 0.0f);
                }
            }
        }

        auto load_ab = [&](int stage, int k0) {
#pragma unroll
            for (int v = 0; v < kAVecs; ++v) {
                const int vec = tid + v * 256;
                const int elem = vec * 8;
                const int r = elem / BK;
                const int c = elem % BK;
                const int gr = block_row + r;
                const int gc = k0 + c;
                const bool pred = gr < m && gc + 7 < k;
                const __half* src = A + static_cast<long long>(pred ? gr : 0) * k +
                                    (pred ? gc : 0);
                device::cp_async16_pred<true>(&As[stage][r][c], src, pred);
            }
            if constexpr (kBVecs == 0) {
                if (tid < (BN * BK) / 8) {
                    const int elem = tid * 8;
                    const int r = elem / BK;
                    const int c = elem % BK;
                    const int gc = block_col + r;
                    const int kk = k0 + c;
                    const bool pred = gc < n && kk + 7 < k;
                    const __half* src = B + static_cast<long long>(pred ? gc : 0) * k +
                                        (pred ? kk : 0);
                    device::cp_async16_pred<false>(&Bs[stage][r][c], src, pred);
                }
            } else {
#pragma unroll
                for (int v = 0; v < kBVecs; ++v) {
                    const int vec = tid + v * 256;
                    const int elem = vec * 8;
                    const int r = elem / BK;
                    const int c = elem % BK;
                    const int gc = block_col + r;
                    const int kk = k0 + c;
                    const bool pred = gc < n && kk + 7 < k;
                    const __half* src = B + static_cast<long long>(pred ? gc : 0) * k +
                                        (pred ? kk : 0);
                    device::cp_async16_pred<false>(&Bs[stage][r][c], src, pred);
                }
            }
            device::cp_async_commit();
        };

        auto mma_stage = [&](int stage) {
            const int am = warp_m * (kFragM * WM);
            const int bn = warp_n * (kFragN * WN);
#pragma unroll
            for (int kk = 0; kk < BK; kk += WK) {
#pragma unroll
                for (int fi = 0; fi < kFragM; ++fi) {
                    load_matrix_sync(a_frag[fi], &As[stage][am + fi * WM][kk], SK);
                }
#pragma unroll
                for (int fj = 0; fj < kFragN; ++fj) {
                    load_matrix_sync(b_frag[fj], &Bs[stage][bn + fj * WN][kk], SK);
                }
#pragma unroll
                for (int fi = 0; fi < kFragM; ++fi) {
#pragma unroll
                    for (int fj = 0; fj < kFragN; ++fj) {
                        mma_sync(c_frag[fi][fj], a_frag[fi], b_frag[fj], c_frag[fi][fj]);
                    }
                }
            }
        };

        load_ab(0, 0);
        device::cp_async_wait0();
        __syncthreads();

        int stage = 0;
        for (int k0 = 0; k0 < k; k0 += BK) {
            const int next = k0 + BK;
            const int other = stage ^ 1;
            if (next < k) {
                load_ab(other, next);
            }
            mma_stage(stage);
            if constexpr (kSplitHalf) {
                if (next == k / 2) {
#pragma unroll
                    for (int fi = 0; fi < kFragM; ++fi) {
#pragma unroll
                        for (int fj = 0; fj < kFragN; ++fj) {
#pragma unroll
                            for (int i = 0; i < 8; ++i)
                                first_part[fi][fj].x[i] =
                                    __half2float(__float2half_rn(c_frag[fi][fj].x[i]));
                            fill_fragment(c_frag[fi][fj], 0.0f);
                        }
                    }
                }
            }
            if (next < k) {
                device::cp_async_wait0();
            }
            __syncthreads();
            stage = other;
        }

        const int am = warp_m * (kFragM * WM);
        const int bn = warp_n * (kFragN * WN);
        const int base_row = lane / 4;
        const int base_col = (lane % 4) * 2;
#pragma unroll
        for (int fi = 0; fi < kFragM; ++fi) {
#pragma unroll
            for (int fj = 0; fj < kFragN; ++fj) {
                if constexpr (kSplitHalf) {
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        c_frag[fi][fj].x[i] += first_part[fi][fj].x[i];
                }
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    const int r = am + fi * WM + base_row + ((i >> 1) & 1) * 8;
                    const int c = bn + fj * WN + base_col + ((i & 4) ? 8 : 0);
                    store_nt_pair(C, block_row + r, block_col + c, m, n, c_frag[fi][fj].x[i],
                                  c_frag[fi][fj].x[i + 1], bias, activation, residual, scale);
                }
            }
        }
#else
        for (int i = tid; i < BM * BN; i += 256) {
            const int r = i / BN;
            const int c = i % BN;
            const int gr = block_row + r;
            const int gc = block_col + c;
            if (gr >= m || gc >= n) {
                continue;
            }
            float acc = 0.0f;
            for (int kk = 0; kk < k; ++kk) {
                acc += __half2float(A[static_cast<long long>(gr) * k + kk]) *
                       __half2float(B[static_cast<long long>(gc) * k + kk]);
            }
            store_c_f16(C, gr, gc, m, n, acc, bias, activation, false, residual, scale, 0, 0);
        }
#endif
    }

} // namespace lfs::core::nn::kernels::detail
