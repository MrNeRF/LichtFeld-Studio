/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gemm_detail.cuh"

#include <mma.h>

namespace lfs::core::nn::kernels::detail {
    namespace {

        // Ampere/Ada tensor-core GEMM. 16x16x16 WMMA tiles lower to
        // mma.sync.aligned.m16n8k16 with fp16 inputs and fp32 accumulate.
        // Block tile 64x64, K-tile 32. trans_b selects C = A @ Bᵀ (B is [N,K]).
        template <bool kTransB>
        __global__ void __launch_bounds__(128, 4)
            hgemm_wmma_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                              __half* __restrict__ C, const __half* __restrict__ bias,
                              int m, int n, int k, long long stride_a, long long stride_b,
                              long long stride_c, bool trans_a, int activation, bool trans_c) {
            const int batch = static_cast<int>(blockIdx.z);
            A += batch * stride_a;
            B += batch * stride_b;
            C += batch * stride_c;

            const int tid = static_cast<int>(threadIdx.x);
            const int block_row = static_cast<int>(blockIdx.x) * 64;
            const int block_col = static_cast<int>(blockIdx.y) * 64;

#if __CUDA_ARCH__ >= 700
            using namespace nvcuda::wmma;
            constexpr int BM = 64;
            constexpr int BN = 64;
            constexpr int BK = 32;
            constexpr int WM = 16;
            constexpr int WN = 16;
            constexpr int WK = 16;

            const int warp_id = tid / 32;
            const int warp_m = warp_id / 2;
            const int warp_n = warp_id % 2;

            __shared__ __half As[BM][BK];
            __shared__ __half Bs[BN][BK];
            __shared__ float Cs[BM][BN];

            fragment<matrix_a, WM, WN, WK, __half, row_major> a_frag[2];
            fragment<matrix_b, WM, WN, WK, __half, col_major> b_frag[2];
            fragment<accumulator, WM, WN, WK, float> c_frag[2][2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    fill_fragment(c_frag[i][j], 0.0f);
                }
            }

            auto load_a = [&](int row, int col) -> __half {
                if (row >= m || col >= k) {
                    return __float2half(0.0f);
                }
                return trans_a ? A[col * m + row] : A[row * k + col];
            };
            auto load_b = [&](int brow, int bcol) -> __half {
                if constexpr (kTransB) {
                    if (bcol >= n || brow >= k) {
                        return __float2half(0.0f);
                    }
                    return B[bcol * k + brow];
                } else {
                    if (brow >= k || bcol >= n) {
                        return __float2half(0.0f);
                    }
                    return B[brow * n + bcol];
                }
            };

            for (int k0 = 0; k0 < k; k0 += BK) {
                for (int i = tid; i < BM * BK; i += 128) {
                    const int r = i / BK;
                    const int c = i % BK;
                    As[r][c] = load_a(block_row + r, k0 + c);
                }
                for (int i = tid; i < BN * BK; i += 128) {
                    const int r = i / BK;
                    const int c = i % BK;
                    Bs[r][c] = load_b(k0 + c, block_col + r);
                }
                __syncthreads();

#pragma unroll
                for (int kk = 0; kk < BK; kk += WK) {
                    const int am = warp_m * 32;
                    const int bn = warp_n * 32;
                    load_matrix_sync(a_frag[0], &As[am][kk], BK);
                    load_matrix_sync(a_frag[1], &As[am + 16][kk], BK);
                    load_matrix_sync(b_frag[0], &Bs[bn][kk], BK);
                    load_matrix_sync(b_frag[1], &Bs[bn + 16][kk], BK);
                    mma_sync(c_frag[0][0], a_frag[0], b_frag[0], c_frag[0][0]);
                    mma_sync(c_frag[0][1], a_frag[0], b_frag[1], c_frag[0][1]);
                    mma_sync(c_frag[1][0], a_frag[1], b_frag[0], c_frag[1][0]);
                    mma_sync(c_frag[1][1], a_frag[1], b_frag[1], c_frag[1][1]);
                }
                __syncthreads();
            }

            const int am = warp_m * 32;
            const int bn = warp_n * 32;
            store_matrix_sync(&Cs[am][bn], c_frag[0][0], BN, mem_row_major);
            store_matrix_sync(&Cs[am][bn + 16], c_frag[0][1], BN, mem_row_major);
            store_matrix_sync(&Cs[am + 16][bn], c_frag[1][0], BN, mem_row_major);
            store_matrix_sync(&Cs[am + 16][bn + 16], c_frag[1][1], BN, mem_row_major);
            __syncthreads();

            if (trans_c) {
                for (int i = tid; i < BM * BN; i += 128) {
                    const int c = i / BM;
                    const int r = i % BM;
                    store_c_f16(C, block_row + r, block_col + c, m, n, Cs[r][c], bias, activation,
                                true, nullptr, nullptr, 0, 0);
                }
            } else {
                for (int i = tid; i < BM * BN; i += 128) {
                    const int r = i / BN;
                    const int c = i % BN;
                    store_c_f16(C, block_row + r, block_col + c, m, n, Cs[r][c], bias, activation,
                                false, nullptr, nullptr, 0, 0);
                }
            }
#else
            for (int i = tid; i < 64 * 64; i += 128) {
                const int r = i / 64;
                const int c = i % 64;
                const int gr = block_row + r;
                const int gc = block_col + c;
                if (gr >= m || gc >= n) {
                    continue;
                }
                float acc = 0.0f;
                for (int kk = 0; kk < k; ++kk) {
                    const float av = trans_a ? __half2float(A[kk * m + gr])
                                             : __half2float(A[gr * k + kk]);
                    const float bv = kTransB ? __half2float(B[gc * k + kk])
                                             : __half2float(B[kk * n + gc]);
                    acc += av * bv;
                }
                store_c_f16(C, gr, gc, m, n, acc, bias, activation, trans_c, nullptr, nullptr, 0,
                            0);
            }
#endif
        }

        // 128×64 WMMA tile. 8 warps cover a 128×64 output tile (4 along M × 2
        // along N). Double-buffered cp.async K-tiles; C is stored from fragments
        // (no Cs smem) so both buffers fit in 24 KB.
        template <bool kTransB>
        __global__ void __launch_bounds__(256, 3)
            hgemm_wmma_128x64_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                     __half* __restrict__ C, const __half* __restrict__ bias,
                                     int m, int n, int k, long long stride_a, long long stride_b,
                                     long long stride_c, bool trans_a, int activation,
                                     bool trans_c, const __half* __restrict__ residual,
                                     const __half* __restrict__ scale, int scatter_h,
                                     int scatter_w) {
            const int batch = static_cast<int>(blockIdx.z);
            A += batch * stride_a;
            B += batch * stride_b;
            C += batch * stride_c;

            const int tid = static_cast<int>(threadIdx.x);
            const int block_row = static_cast<int>(blockIdx.x) * 128;
            const int block_col = static_cast<int>(blockIdx.y) * 64;

#if __CUDA_ARCH__ >= 700
            using namespace nvcuda::wmma;
            constexpr int BM = 128;
            constexpr int BN = 64;
            constexpr int BK = 32;
            constexpr int WM = 16;
            constexpr int WN = 16;
            constexpr int WK = 16;

            const int warp_id = tid / 32;
            const int warp_m = warp_id / 2;
            const int warp_n = warp_id % 2;

            __shared__ __align__(16) __half As[2][BM][BK];
            __shared__ __align__(16) __half Bs[2][BN][BK];

            fragment<matrix_a, WM, WN, WK, __half, row_major> a_frag[2];
            fragment<matrix_b, WM, WN, WK, __half, col_major> b_frag[2];
            fragment<accumulator, WM, WN, WK, float> c_frag[2][2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    fill_fragment(c_frag[i][j], 0.0f);
                }
            }

            auto load_ab = [&](int stage, int k0) {
                if (!trans_a) {
#pragma unroll
                    for (int v = 0; v < 2; ++v) {
                        const int vec = tid + v * 256;
                        const int elem = vec * 8;
                        const int r = elem / BK;
                        const int c = elem % BK;
                        const int gr = block_row + r;
                        const int gc = k0 + c;
                        const __half* src = A + static_cast<long long>(gr) * k + gc;
                        __half* dst = &As[stage][r][c];
                        if (r < BM && gr < m && gc + 7 < k &&
                            (reinterpret_cast<uintptr_t>(src) & 15u) == 0 &&
                            (reinterpret_cast<uintptr_t>(dst) & 15u) == 0) {
                            device::cp_async16(dst, src);
                        } else {
#pragma unroll
                            for (int t = 0; t < 8; ++t) {
                                const int cc = c + t;
                                __half val = __float2half(0.0f);
                                if (r < BM && gr < m && k0 + cc < k) {
                                    val = A[static_cast<long long>(gr) * k + (k0 + cc)];
                                }
                                if (r < BM && cc < BK) {
                                    As[stage][r][cc] = val;
                                }
                            }
                        }
                    }
                } else {
                    for (int i = tid; i < BM * BK; i += 256) {
                        const int r = i / BK;
                        const int c = i % BK;
                        const int gr = block_row + r;
                        const int gc = k0 + c;
                        __half val = __float2half(0.0f);
                        if (gr < m && gc < k) {
                            val = A[static_cast<long long>(gc) * m + gr];
                        }
                        As[stage][r][c] = val;
                    }
                }
                if constexpr (kTransB) {
#pragma unroll
                    for (int v = 0; v < 1; ++v) {
                        const int vec = tid + v * 256;
                        const int elem = vec * 8;
                        const int r = elem / BK;
                        const int c = elem % BK;
                        const int gc = block_col + r;
                        const int kk = k0 + c;
                        const __half* src = B + static_cast<long long>(gc) * k + kk;
                        __half* dst = &Bs[stage][r][c];
                        if (r < BN && gc < n && kk + 7 < k &&
                            (reinterpret_cast<uintptr_t>(src) & 15u) == 0 &&
                            (reinterpret_cast<uintptr_t>(dst) & 15u) == 0) {
                            device::cp_async16(dst, src);
                        } else {
#pragma unroll
                            for (int t = 0; t < 8; ++t) {
                                const int cc = c + t;
                                __half val = __float2half(0.0f);
                                if (r < BN && gc < n && k0 + cc < k) {
                                    val = B[static_cast<long long>(gc) * k + (k0 + cc)];
                                }
                                if (r < BN && cc < BK) {
                                    Bs[stage][r][cc] = val;
                                }
                            }
                        }
                    }
                } else {
                    for (int i = tid; i < BN * BK; i += 256) {
                        const int r = i / BK;
                        const int c = i % BK;
                        const int gc = block_col + r;
                        const int kk = k0 + c;
                        __half val = __float2half(0.0f);
                        if (gc < n && kk < k) {
                            val = B[static_cast<long long>(kk) * n + gc];
                        }
                        Bs[stage][r][c] = val;
                    }
                }
                device::cp_async_commit();
            };

            auto mma_stage = [&](int stage) {
#pragma unroll
                for (int kk = 0; kk < BK; kk += WK) {
                    const int am = warp_m * 32;
                    const int bn = warp_n * 32;
                    load_matrix_sync(a_frag[0], &As[stage][am][kk], BK);
                    load_matrix_sync(a_frag[1], &As[stage][am + 16][kk], BK);
                    load_matrix_sync(b_frag[0], &Bs[stage][bn][kk], BK);
                    load_matrix_sync(b_frag[1], &Bs[stage][bn + 16][kk], BK);
                    mma_sync(c_frag[0][0], a_frag[0], b_frag[0], c_frag[0][0]);
                    mma_sync(c_frag[0][1], a_frag[0], b_frag[1], c_frag[0][1]);
                    mma_sync(c_frag[1][0], a_frag[1], b_frag[0], c_frag[1][0]);
                    mma_sync(c_frag[1][1], a_frag[1], b_frag[1], c_frag[1][1]);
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
                if (next < k) {
                    device::cp_async_wait0();
                }
                __syncthreads();
                stage = other;
            }

            const int am = warp_m * 32;
            const int bn = warp_n * 32;
            const int lane = tid % 32;
            const int base_row = lane / 4;
            const int base_col = (lane % 4) * 2;
            const __half* res_ptr = residual ? residual + batch * stride_c : nullptr;
#pragma unroll
            for (int fi = 0; fi < 2; ++fi) {
#pragma unroll
                for (int fj = 0; fj < 2; ++fj) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int r = am + fi * 16 + base_row + ((i >> 1) & 1) * 8;
                        const int c = bn + fj * 16 + base_col + (i & 1) + ((i & 4) ? 8 : 0);
                        store_c_f16(C, block_row + r, block_col + c, m, n, c_frag[fi][fj].x[i],
                                    bias, activation, trans_c, res_ptr, scale, scatter_h,
                                    scatter_w);
                    }
                }
            }
#else
            for (int i = tid; i < 128 * 64; i += 256) {
                const int r = i / 64;
                const int c = i % 64;
                const int gr = block_row + r;
                const int gc = block_col + c;
                if (gr >= m || gc >= n) {
                    continue;
                }
                float acc = 0.0f;
                for (int kk = 0; kk < k; ++kk) {
                    const float av = trans_a ? __half2float(A[kk * m + gr])
                                             : __half2float(A[gr * k + kk]);
                    const float bv = kTransB ? __half2float(B[gc * k + kk])
                                             : __half2float(B[kk * n + gc]);
                    acc += av * bv;
                }
                store_c_f16(C, gr, gc, m, n, acc, bias, activation, trans_c,
                            residual ? residual + batch * stride_c : nullptr, scale, scatter_h,
                            scatter_w);
            }
#endif
        }

    } // namespace

    void launch_hgemm_wmma_generic(const __half* a, const __half* b, __half* c, const __half* bias,
                                   int m, int n, int k, long long stride_a, long long stride_b,
                                   long long stride_c, int batch, bool trans_a, bool trans_b,
                                   int activation, bool trans_c, cudaStream_t stream,
                                   const __half* residual, const __half* scale, int scatter_h,
                                   int scatter_w) {
        const bool large = (m >= 96 && n >= 64 && k >= 32) || scatter_h > 0 || residual || scale;
        if (large) {
            constexpr int BM = 128, BN = 64;
            dim3 block(256);
            dim3 grid((m + BM - 1) / BM, (n + BN - 1) / BN, batch);
            if (trans_b) {
                hgemm_wmma_128x64_kernel<true><<<grid, block, 0, stream>>>(
                    a, b, c, bias, m, n, k, stride_a, stride_b, stride_c, trans_a, activation,
                    trans_c, residual, scale, scatter_h, scatter_w);
                LFS_CUDA_LAUNCH_CHECK(stream, "nn.gemm.hgemm_wmma_128x64_nt");
            } else {
                hgemm_wmma_128x64_kernel<false><<<grid, block, 0, stream>>>(
                    a, b, c, bias, m, n, k, stride_a, stride_b, stride_c, trans_a, activation,
                    trans_c, residual, scale, scatter_h, scatter_w);
                LFS_CUDA_LAUNCH_CHECK(stream, "nn.gemm.hgemm_wmma_128x64_nn");
            }
            return;
        }
        constexpr int BM = 64, BN = 64;
        dim3 block(128);
        dim3 grid((m + BM - 1) / BM, (n + BN - 1) / BN, batch);
        if (trans_b) {
            hgemm_wmma_kernel<true><<<grid, block, 0, stream>>>(
                a, b, c, bias, m, n, k, stride_a, stride_b, stride_c, trans_a, activation, trans_c);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.gemm.hgemm_wmma_nt");
        } else {
            hgemm_wmma_kernel<false><<<grid, block, 0, stream>>>(
                a, b, c, bias, m, n, k, stride_a, stride_b, stride_c, trans_a, activation, trans_c);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.gemm.hgemm_wmma_nn");
        }
    }

} // namespace lfs::core::nn::kernels::detail
