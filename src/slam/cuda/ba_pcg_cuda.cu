/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "cuda/ba_pcg_cuda.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <core/logger.hpp>
#include <core/tensor/internal/cuda_stream_context.hpp>
#include <core/tensor/internal/stream_lifetime.hpp>
#include <cuda_runtime.h>
#include <thread>
#include <type_traits>
#include <vector>

namespace lfs::slam::engine {
    namespace {
        constexpr int kSpMvBlockThreads = 256;
        constexpr int kSpMvWarpsPerBlock = kSpMvBlockThreads / 32;
        constexpr int kSpMvGroupsPerWarp = 5; // 5 * 6 = 30 active lanes per warp, zero 6-way divergence
        constexpr int kSpMvGroupsPerBlock = kSpMvWarpsPerBlock * kSpMvGroupsPerWarp;
        constexpr int kVecBlockThreads = 256;
        constexpr int kMaxGpuIntrDim = 32;
        constexpr int kDevicePcgBatchIters = 8;

        struct DevicePcgState {
            double rz;
            double rz0;
            double pAp;
            double p_norm_sq;
            double alpha;
            double beta;
            double r_norm_sq;
            double rz_new;
            int status; // 0 = running, 1 = converged, 2 = reject_indefinite, 3 = stopped_nonpos_rz
            int iters_done;
        };

        __device__ __forceinline__ double warpReduceSum(double v) {
            for (int offset = 16; offset > 0; offset >>= 1)
                v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
            return v;
        }

        // One CTA per block-row `va`. Five 6-lane groups per warp (40 groups/CTA) stride across
        // CSR entries in the row with zero 6-way branch divergence, single scalar accumulator per
        // lane, and optional fused dot(p, Ap) / dot(p, p) accumulation when d_state != nullptr.
        template <typename BlockT>
        __global__ void spmvBlock6x6Kernel(
            const int n_var,
            const int32_t* __restrict__ row_ptr,
            const int32_t* __restrict__ col_idx,
            const int32_t* __restrict__ blk_idx,
            const uint8_t* __restrict__ blk_trans,
            const BlockT* __restrict__ blocks,
            const double* __restrict__ in_c,
            const double* __restrict__ S_ci,
            const double* __restrict__ in_i,
            const int intr_dim,
            double* __restrict__ out_c,
            DevicePcgState* __restrict__ d_state) {
            if (d_state != nullptr && d_state->status != 0)
                return;
            const int va = blockIdx.x;
            if (va >= n_var)
                return;

            const int tid = threadIdx.x;
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int g = lane / 6;
            const int r = lane - g * 6;
            const int group_id = warp * kSpMvGroupsPerWarp + g;

            double acc = 0.0;
            if (lane < kSpMvGroupsPerWarp * 6) {
                const int32_t start = row_ptr[va];
                const int32_t end = row_ptr[va + 1];
                for (int32_t k = start + group_id; k < end; k += kSpMvGroupsPerBlock) {
                    const int col = col_idx[k];
                    const int bi = blk_idx[k];
                    const uint8_t tr = blk_trans[k];
                    const BlockT* __restrict__ blk = blocks + size_t(bi) * 36u;
                    const double* __restrict__ x = in_c + size_t(col) * 6u;
                    if constexpr (std::is_same_v<BlockT, float>) {
                        const float x0 = static_cast<float>(x[0]);
                        const float x1 = static_cast<float>(x[1]);
                        const float x2 = static_cast<float>(x[2]);
                        const float x3 = static_cast<float>(x[3]);
                        const float x4 = static_cast<float>(x[4]);
                        const float x5 = static_cast<float>(x[5]);
                        float prod;
                        if (!tr) {
                            prod = fmaf(blk[0 * 6 + r], x0,
                                        fmaf(blk[1 * 6 + r], x1,
                                             fmaf(blk[2 * 6 + r], x2,
                                                  fmaf(blk[3 * 6 + r], x3,
                                                       fmaf(blk[4 * 6 + r], x4,
                                                            blk[5 * 6 + r] * x5)))));
                        } else {
                            prod = fmaf(blk[r * 6 + 0], x0,
                                        fmaf(blk[r * 6 + 1], x1,
                                             fmaf(blk[r * 6 + 2], x2,
                                                  fmaf(blk[r * 6 + 3], x3,
                                                       fmaf(blk[r * 6 + 4], x4,
                                                            blk[r * 6 + 5] * x5)))));
                        }
                        acc += static_cast<double>(prod);
                    } else {
                        if (!tr) {
                            acc += blk[0 * 6 + r] * x[0] + blk[1 * 6 + r] * x[1] +
                                   blk[2 * 6 + r] * x[2] + blk[3 * 6 + r] * x[3] +
                                   blk[4 * 6 + r] * x[4] + blk[5 * 6 + r] * x[5];
                        } else {
                            acc += blk[r * 6 + 0] * x[0] + blk[r * 6 + 1] * x[1] +
                                   blk[r * 6 + 2] * x[2] + blk[r * 6 + 3] * x[3] +
                                   blk[r * 6 + 4] * x[4] + blk[r * 6 + 5] * x[5];
                        }
                    }
                }
            }

            __shared__ double smem[kSpMvGroupsPerBlock][6];
            if (lane < kSpMvGroupsPerWarp * 6)
                smem[group_id][r] = acc;
            __syncthreads();

            __shared__ double row_pAp[6];
            __shared__ double row_pp[6];
            if (tid < 6) {
                double sum = 0.0;
#pragma unroll
                for (int grp = 0; grp < kSpMvGroupsPerBlock; ++grp)
                    sum += smem[grp][tid];
                if (intr_dim > 0) {
                    const size_t cam_dim = size_t(n_var) * 6u;
                    const size_t row = size_t(va) * 6u + size_t(tid);
                    for (int j = 0; j < intr_dim; ++j)
                        sum += S_ci[size_t(j) * cam_dim + row] * in_i[j];
                }
                const size_t idx = size_t(va) * 6u + size_t(tid);
                out_c[idx] = sum;
                if (d_state != nullptr) {
                    const double pv = in_c[idx];
                    row_pAp[tid] = pv * sum;
                    row_pp[tid] = pv * pv;
                }
            }
            if (d_state != nullptr) {
                __syncthreads();
                if (tid == 0) {
                    const double s_pAp =
                        row_pAp[0] + row_pAp[1] + row_pAp[2] + row_pAp[3] + row_pAp[4] + row_pAp[5];
                    const double s_pp =
                        row_pp[0] + row_pp[1] + row_pp[2] + row_pp[3] + row_pp[4] + row_pp[5];
                    atomicAdd(&d_state->pAp, s_pAp);
                    atomicAdd(&d_state->p_norm_sq, s_pp);
                }
            }
        }

        // Intrinsic part of SpMV: out_i = S_ci^T * in_c + S_ii * in_i (intr_dim <= 32).
        __global__ void spmvIntrKernel(
            const int cam_dim,
            const int intr_dim,
            const double* __restrict__ S_ci,
            const double* __restrict__ S_ii,
            const double* __restrict__ in_c,
            const double* __restrict__ in_i,
            double* __restrict__ out_i) {
            const int j = blockIdx.x;
            if (j >= intr_dim)
                return;
            const double* __restrict__ col = S_ci + size_t(j) * size_t(cam_dim);
            double acc = 0.0;
            for (int row = threadIdx.x; row < cam_dim; row += blockDim.x)
                acc += col[row] * in_c[row];
            acc = warpReduceSum(acc);
            __shared__ double smem[kVecBlockThreads / 32];
            const int warp = threadIdx.x >> 5;
            const int lane = threadIdx.x & 31;
            if (lane == 0)
                smem[warp] = acc;
            __syncthreads();
            if (threadIdx.x == 0) {
                double total = 0.0;
                for (int w = 0; w < (blockDim.x >> 5); ++w)
                    total += smem[w];
                for (int k = 0; k < intr_dim; ++k)
                    total += S_ii[size_t(k) * size_t(intr_dim) + size_t(j)] * in_i[k];
                out_i[j] = total;
            }
        }

        // Apply 6x6 block-Jacobi preconditioner and simultaneously accumulate r^T z into out_rz.
        __global__ void applyPrecondAndDotKernel(
            const int n_var,
            const double* __restrict__ precond,
            const double* __restrict__ in_c,
            double* __restrict__ out_c,
            double* __restrict__ out_rz) {
            const int tid = blockIdx.x * blockDim.x + threadIdx.x;
            double local_rz = 0.0;
            for (int idx = tid; idx < n_var * 6; idx += gridDim.x * blockDim.x) {
                const int vc = idx / 6;
                const int r = idx % 6;
                const double* __restrict__ M = precond + size_t(vc) * 36u;
                const double* __restrict__ x = in_c + size_t(vc) * 6u;
                double val = 0.0;
#pragma unroll
                for (int c = 0; c < 6; ++c)
                    val += M[c * 6 + r] * x[c];
                out_c[idx] = val;
                local_rz += x[r] * val;
            }
            local_rz = warpReduceSum(local_rz);
            __shared__ double smem[kVecBlockThreads / 32];
            const int warp = threadIdx.x >> 5;
            const int lane = threadIdx.x & 31;
            if (lane == 0)
                smem[warp] = local_rz;
            __syncthreads();
            if (threadIdx.x == 0) {
                double sum = 0.0;
                for (int w = 0; w < (blockDim.x >> 5); ++w)
                    sum += smem[w];
                atomicAdd(out_rz, sum);
            }
        }

        __global__ void applyIntrPrecondAndDotKernel(
            const int intr_dim,
            const double* __restrict__ intr_pre,
            const double* __restrict__ in_i,
            double* __restrict__ out_i,
            double* __restrict__ out_rz) {
            if (threadIdx.x >= intr_dim)
                return;
            const int r = threadIdx.x;
            double val = 0.0;
            for (int c = 0; c < intr_dim; ++c)
                val += intr_pre[size_t(c) * size_t(intr_dim) + size_t(r)] * in_i[c];
            out_i[r] = val;
            atomicAdd(out_rz, in_i[r] * val);
        }

        // Device-side PCG scalar state transitions (zero host synchronization per iteration).
        __global__ void initDevicePcgStateKernel(DevicePcgState* __restrict__ d_state, const double rhs_norm_sq) {
            const double rz = d_state->rz;
            d_state->rz0 = rz;
            d_state->pAp = 0.0;
            d_state->p_norm_sq = 0.0;
            d_state->alpha = 0.0;
            d_state->beta = 0.0;
            d_state->r_norm_sq = rhs_norm_sq;
            d_state->rz_new = 0.0;
            d_state->iters_done = 0;
            d_state->status = (!isfinite(rz) || rz <= 0.0) ? 2 : 0;
        }

        __global__ void computeAlphaDeviceKernel(DevicePcgState* __restrict__ d_state) {
            if (d_state->status != 0)
                return;
            const double pAp = d_state->pAp;
            const double p_norm_sq = d_state->p_norm_sq;
            if (!isfinite(pAp) || pAp <= 1e-30 * p_norm_sq) {
                d_state->status = 2;
                return;
            }
            d_state->alpha = d_state->rz / pAp;
            d_state->iters_done += 1;
            d_state->r_norm_sq = 0.0;
            d_state->rz_new = 0.0;
        }

        // Fused per-camera update: x += alpha*p, r -= alpha*Ap, z = M*r, ||r||^2, r^T z.
        __global__ void updateXRAndPrecondDotDeviceKernel(
            const int n_var,
            const double* __restrict__ precond,
            double* __restrict__ x_c,
            double* __restrict__ r_c,
            const double* __restrict__ p_c,
            const double* __restrict__ Ap_c,
            double* __restrict__ z_c,
            DevicePcgState* __restrict__ d_state) {
            if (d_state->status != 0)
                return;
            const double alpha = d_state->alpha;
            double local_r2 = 0.0;
            double local_rz = 0.0;
            for (int vc = blockIdx.x * blockDim.x + threadIdx.x; vc < n_var; vc += gridDim.x * blockDim.x) {
                const size_t base = size_t(vc) * 6u;
                double rv[6];
#pragma unroll
                for (int i = 0; i < 6; ++i) {
                    x_c[base + i] += alpha * p_c[base + i];
                    const double r_new = r_c[base + i] - alpha * Ap_c[base + i];
                    r_c[base + i] = r_new;
                    rv[i] = r_new;
                    local_r2 += r_new * r_new;
                }
                const double* __restrict__ M = precond + size_t(vc) * 36u;
#pragma unroll
                for (int row = 0; row < 6; ++row) {
                    const double zv =
                        M[0 * 6 + row] * rv[0] + M[1 * 6 + row] * rv[1] +
                        M[2 * 6 + row] * rv[2] + M[3 * 6 + row] * rv[3] +
                        M[4 * 6 + row] * rv[4] + M[5 * 6 + row] * rv[5];
                    z_c[base + row] = zv;
                    local_rz += rv[row] * zv;
                }
            }
            local_r2 = warpReduceSum(local_r2);
            local_rz = warpReduceSum(local_rz);
            __shared__ double sm_r2[kVecBlockThreads / 32];
            __shared__ double sm_rz[kVecBlockThreads / 32];
            const int warp = threadIdx.x >> 5;
            const int lane = threadIdx.x & 31;
            if (lane == 0) {
                sm_r2[warp] = local_r2;
                sm_rz[warp] = local_rz;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                double tot_r2 = 0.0, tot_rz = 0.0;
                for (int w = 0; w < (blockDim.x >> 5); ++w) {
                    tot_r2 += sm_r2[w];
                    tot_rz += sm_rz[w];
                }
                atomicAdd(&d_state->r_norm_sq, tot_r2);
                atomicAdd(&d_state->rz_new, tot_rz);
            }
        }

        __global__ void computeBetaDeviceKernel(DevicePcgState* __restrict__ d_state, const double tol_sq) {
            if (d_state->status != 0)
                return;
            if (isfinite(d_state->r_norm_sq) && d_state->r_norm_sq <= tol_sq) {
                d_state->status = 1;
                return;
            }
            const double rz_new = d_state->rz_new;
            if (!isfinite(rz_new) || rz_new <= 0.0) {
                d_state->status = 3;
                return;
            }
            d_state->beta = rz_new / d_state->rz;
            d_state->rz = rz_new;
            d_state->pAp = 0.0;
            d_state->p_norm_sq = 0.0;
        }

        __global__ void updatePDeviceKernel(
            const int cam_dim,
            double* __restrict__ p_c,
            const double* __restrict__ z_c,
            const DevicePcgState* __restrict__ d_state) {
            if (d_state->status != 0)
                return;
            const double beta = d_state->beta;
            for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < cam_dim; idx += gridDim.x * blockDim.x)
                p_c[idx] = z_c[idx] + beta * p_c[idx];
        }

        // Computes out_ab = dot(a, b) and (optional) out_aa = dot(a, a).
        __global__ void dotPairKernel(
            const int cam_dim,
            const double* __restrict__ a_c,
            const double* __restrict__ b_c,
            const int intr_dim,
            const double* __restrict__ a_i,
            const double* __restrict__ b_i,
            double* __restrict__ out_ab,
            double* __restrict__ out_aa) {
            double s_ab = 0.0;
            double s_aa = 0.0;
            for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < cam_dim; idx += gridDim.x * blockDim.x) {
                const double av = a_c[idx];
                s_ab += av * b_c[idx];
                s_aa += av * av;
            }
            if (blockIdx.x == 0 && threadIdx.x < intr_dim) {
                const double av = a_i[threadIdx.x];
                s_ab += av * b_i[threadIdx.x];
                s_aa += av * av;
            }
            s_ab = warpReduceSum(s_ab);
            s_aa = warpReduceSum(s_aa);
            __shared__ double sm_ab[kVecBlockThreads / 32];
            __shared__ double sm_aa[kVecBlockThreads / 32];
            const int warp = threadIdx.x >> 5;
            const int lane = threadIdx.x & 31;
            if (lane == 0) {
                sm_ab[warp] = s_ab;
                sm_aa[warp] = s_aa;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                double tot_ab = 0.0, tot_aa = 0.0;
                for (int w = 0; w < (blockDim.x >> 5); ++w) {
                    tot_ab += sm_ab[w];
                    tot_aa += sm_aa[w];
                }
                atomicAdd(out_ab, tot_ab);
                if (out_aa)
                    atomicAdd(out_aa, tot_aa);
            }
        }

        // Fused update for coupled-intrinsics path: x += alpha * p, r -= alpha * Ap.
        __global__ void updateXRKernel(
            const int cam_dim,
            const double alpha,
            double* __restrict__ x_c,
            double* __restrict__ r_c,
            const double* __restrict__ p_c,
            const double* __restrict__ Ap_c,
            const int intr_dim,
            double* __restrict__ x_i,
            double* __restrict__ r_i,
            const double* __restrict__ p_i,
            const double* __restrict__ Ap_i,
            double* __restrict__ out_r_sq) {
            double local_r2 = 0.0;
            for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < cam_dim; idx += gridDim.x * blockDim.x) {
                x_c[idx] += alpha * p_c[idx];
                const double rv = r_c[idx] - alpha * Ap_c[idx];
                r_c[idx] = rv;
                local_r2 += rv * rv;
            }
            if (blockIdx.x == 0 && threadIdx.x < intr_dim) {
                x_i[threadIdx.x] += alpha * p_i[threadIdx.x];
                r_i[threadIdx.x] -= alpha * Ap_i[threadIdx.x];
            }
            if (out_r_sq) {
                local_r2 = warpReduceSum(local_r2);
                __shared__ double smem[kVecBlockThreads / 32];
                const int warp = threadIdx.x >> 5;
                const int lane = threadIdx.x & 31;
                if (lane == 0)
                    smem[warp] = local_r2;
                __syncthreads();
                if (threadIdx.x == 0) {
                    double sum = 0.0;
                    for (int w = 0; w < (blockDim.x >> 5); ++w)
                        sum += smem[w];
                    atomicAdd(out_r_sq, sum);
                }
            }
        }

        __global__ void updatePKernel(
            const int cam_dim,
            const double beta,
            double* __restrict__ p_c,
            const double* __restrict__ z_c,
            const int intr_dim,
            double* __restrict__ p_i,
            const double* __restrict__ z_i) {
            for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < cam_dim; idx += gridDim.x * blockDim.x)
                p_c[idx] = z_c[idx] + beta * p_c[idx];
            if (blockIdx.x == 0 && threadIdx.x < intr_dim)
                p_i[threadIdx.x] = z_i[threadIdx.x] + beta * p_i[threadIdx.x];
        }

        bool ensureBytesTensor(core::Tensor& t, size_t bytes, core::Device device, cudaStream_t stream) {
            if (bytes == 0)
                return true;
            if (t.is_valid() && t.device() == device && t.dtype() == core::DataType::UInt8 &&
                t.numel() >= bytes && t.is_contiguous()) {
                if (device == core::Device::CUDA) {
                    t.sync_to_stream(stream);
                    t.set_stream(stream);
                } else {
                    t.record_stream(stream);
                }
                return true;
            }
            t = core::Tensor::empty({bytes}, device, core::DataType::UInt8);
            if (!t.is_valid())
                return false;
            if (device == core::Device::CUDA) {
                t.set_stream(stream);
            } else {
                t.record_stream(stream);
            }
            return true;
        }

        bool ensureInt32Tensor(core::Tensor& t, size_t count, cudaStream_t stream) {
            if (count == 0)
                return true;
            if (t.is_valid() && t.device() == core::Device::CUDA && t.dtype() == core::DataType::Int32 &&
                t.numel() >= count && t.is_contiguous()) {
                t.sync_to_stream(stream);
                t.set_stream(stream);
                return true;
            }
            t = core::Tensor::empty({count}, core::Device::CUDA, core::DataType::Int32);
            if (!t.is_valid())
                return false;
            t.set_stream(stream);
            return true;
        }

        // Convert FP64 block array into pinned FP32 staging buffer while verifying safe dynamic range.
        bool convertBlocksToFp32Safe(const double* src, float* dst, const size_t count) {
            auto convert_range = [&](const size_t begin, const size_t end, std::atomic<bool>& ok) {
                for (size_t i = begin; i < end; ++i) {
                    const double v = src[i];
                    if (v != 0.0) {
                        const double av = std::abs(v);
                        if (!std::isfinite(av) || av > 1e18 || av < 1e-18) {
                            ok.store(false, std::memory_order_relaxed);
                            return;
                        }
                    }
                    dst[i] = static_cast<float>(v);
                }
            };
            std::atomic<bool> ok{true};
            if (count < 262144) {
                convert_range(0, count, ok);
                return ok.load(std::memory_order_relaxed);
            }
            const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
            const size_t n_threads = std::min<size_t>(6, hw);
            const size_t chunk = (count + n_threads - 1) / n_threads;
            std::vector<std::jthread> workers;
            workers.reserve(n_threads - 1);
            for (size_t t = 1; t < n_threads; ++t) {
                const size_t b = t * chunk;
                const size_t e = std::min(count, b + chunk);
                if (b < e)
                    workers.emplace_back(convert_range, b, e, std::ref(ok));
            }
            convert_range(0, std::min(count, chunk), ok);
            workers.clear();
            return ok.load(std::memory_order_relaxed);
        }

        // Exact FP64 residual verification: computes ||rhs - S_fp64 * x||_2 and x^T rhs
        // against the original FP64 block system so ill-conditioned FP32 solves cannot
        // falsely satisfy convergence or partial-acceptance thresholds.
        void computeTrueResidualFp64(
            const int n_var,
            const int32_t* const csr_row_ptr,
            const int32_t* const csr_col_idx,
            const int32_t* const csr_blk_idx,
            const uint8_t* const csr_blk_trans,
            const double* const sparse_blocks_colmajor,
            const double* const rhs_c,
            const double* const x_c,
            double& out_r_norm,
            double& out_x_dot_rhs) {
            auto eval_rows = [&](const int row_begin, const int row_end,
                                 double& local_r_sq, double& local_x_dot_rhs) {
                double r_sq = 0.0;
                double x_dot = 0.0;
                for (int va = row_begin; va < row_end; ++va) {
                    double acc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                    const int32_t k0 = csr_row_ptr[va];
                    const int32_t k1 = csr_row_ptr[va + 1];
                    for (int32_t k = k0; k < k1; ++k) {
                        const int vb = csr_col_idx[k];
                        const double* const blk = sparse_blocks_colmajor + size_t(csr_blk_idx[k]) * 36u;
                        const double* const xb = x_c + size_t(vb) * 6u;
                        if (csr_blk_trans[k] == 0) {
                            for (int c = 0; c < 6; ++c) {
                                const double xc = xb[c];
                                const double* const col = blk + c * 6;
                                for (int r = 0; r < 6; ++r)
                                    acc[r] += col[r] * xc;
                            }
                        } else {
                            for (int r = 0; r < 6; ++r) {
                                const double* const col = blk + r * 6;
                                double dot = 0.0;
                                for (int c = 0; c < 6; ++c)
                                    dot += col[c] * xb[c];
                                acc[r] += dot;
                            }
                        }
                    }
                    const double* const rhs_row = rhs_c + size_t(va) * 6u;
                    const double* const x_row = x_c + size_t(va) * 6u;
                    for (int r = 0; r < 6; ++r) {
                        const double diff = rhs_row[r] - acc[r];
                        r_sq += diff * diff;
                        x_dot += x_row[r] * rhs_row[r];
                    }
                }
                local_r_sq = r_sq;
                local_x_dot_rhs = x_dot;
            };

            const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
            const size_t n_threads = (n_var >= 256) ? std::min<size_t>(6, hw) : size_t(1);
            if (n_threads <= 1) {
                double r_sq = 0.0, x_dot = 0.0;
                eval_rows(0, n_var, r_sq, x_dot);
                out_r_norm = std::sqrt(std::max(0.0, r_sq));
                out_x_dot_rhs = x_dot;
                return;
            }
            std::vector<double> part_r_sq(n_threads, 0.0);
            std::vector<double> part_x_dot(n_threads, 0.0);
            const int chunk = (n_var + int(n_threads) - 1) / int(n_threads);
            std::vector<std::jthread> workers;
            workers.reserve(n_threads - 1);
            for (size_t t = 1; t < n_threads; ++t) {
                const int b = int(t) * chunk;
                const int e = std::min(n_var, b + chunk);
                if (b < e) {
                    workers.emplace_back(
                        eval_rows, b, e, std::ref(part_r_sq[t]), std::ref(part_x_dot[t]));
                }
            }
            eval_rows(0, std::min(n_var, chunk), part_r_sq[0], part_x_dot[0]);
            workers.clear();
            double total_r_sq = 0.0;
            double total_x_dot = 0.0;
            for (size_t t = 0; t < n_threads; ++t) {
                total_r_sq += part_r_sq[t];
                total_x_dot += part_x_dot[t];
            }
            out_r_norm = std::sqrt(std::max(0.0, total_r_sq));
            out_x_dot_rhs = total_x_dot;
        }
    } // namespace

    GpuBlockPcgResult solveBlock6x6PcgCuda(
        GpuBlockPcgWorkspace& ws,
        const int n_var,
        const int intr_dim,
        const int32_t* const csr_row_ptr,
        const int32_t* const csr_col_idx,
        const int32_t* const csr_blk_idx,
        const uint8_t* const csr_blk_trans,
        const size_t num_csr_entries,
        const double* const sparse_blocks_colmajor,
        const size_t num_blocks,
        const double* const precond_colmajor,
        const double* const rhs_c,
        const double* const S_ci_colmajor,
        const double* const S_ii_colmajor,
        const double* const intr_precond_colmajor,
        const double* const rhs_i,
        const double rhs_norm,
        const double tol,
        const int max_pcg,
        const std::function<bool()>& over_budget,
        double* const out_x_c,
        double* const out_x_i,
        const int min_gpu_n_var,
        const uint64_t topology_generation) {
        GpuBlockPcgResult res{};
        if (n_var < std::max(1, min_gpu_n_var) || num_blocks == 0 || num_csr_entries == 0 ||
            intr_dim < 0 || intr_dim > kMaxGpuIntrDim)
            return res;
        if (!csr_row_ptr || !csr_col_idx || !csr_blk_idx || !csr_blk_trans ||
            !sparse_blocks_colmajor || !precond_colmajor || !rhs_c || !out_x_c)
            return res;
        if (intr_dim > 0 && (!S_ci_colmajor || !S_ii_colmajor || !intr_precond_colmajor || !rhs_i || !out_x_i))
            return res;

        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0)
            return res;

        const size_t cam_dim = size_t(n_var) * 6u;
        const size_t blocks_count = num_blocks * 36u;
        const size_t blocks_f64_bytes = blocks_count * sizeof(double);
        const size_t blocks_f32_bytes = blocks_count * sizeof(float);
        const size_t precond_bytes = size_t(n_var) * 36u * sizeof(double);
        const size_t vec_bytes = cam_dim * sizeof(double);
        const size_t csr_bytes = (size_t(n_var) + 1u + 2u * num_csr_entries) * sizeof(int32_t) + num_csr_entries;
        const size_t intr_bytes = intr_dim > 0
                                      ? (cam_dim * size_t(intr_dim) + 2u * size_t(intr_dim) * size_t(intr_dim) +
                                         6u * size_t(intr_dim)) *
                                            sizeof(double)
                                      : 0u;
        const size_t needed_bytes =
            (intr_dim == 0 ? blocks_f32_bytes : blocks_f64_bytes) + precond_bytes + 6u * vec_bytes + csr_bytes +
            intr_bytes;

        // Reuse GPU CSR buffers only when the caller supplies an explicit non-zero
        // immutable topology generation matching the uploaded workspace dimensions.
        const bool topology_matches =
            topology_generation != 0 && ws.topology_ready &&
            ws.topology_generation == topology_generation &&
            ws.n_var == n_var && ws.intr_dim == intr_dim &&
            ws.num_blocks == num_blocks && ws.num_csr_entries == num_csr_entries;
        if (!topology_matches) {
            size_t free_bytes = 0, total_bytes = 0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess ||
                free_bytes < needed_bytes + (384ull << 20)) {
                return res;
            }
        }

        cudaStream_t stream = core::getCurrentCUDAStream();
        if (stream != nullptr && core::is_stream_retired(stream))
            stream = nullptr;
        core::CUDAStreamGuard guard(stream);

        try {
            if (!topology_matches) {
                ws.reset();
                if (!ensureInt32Tensor(ws.d_row_ptr, size_t(n_var) + 1u, stream) ||
                    !ensureInt32Tensor(ws.d_col_idx, num_csr_entries, stream) ||
                    !ensureInt32Tensor(ws.d_blk_idx, num_csr_entries, stream) ||
                    !ensureBytesTensor(ws.d_blk_trans, num_csr_entries, core::Device::CUDA, stream) ||
                    !ensureBytesTensor(ws.d_precond, precond_bytes, core::Device::CUDA, stream) ||
                    !ensureBytesTensor(ws.d_rhs, vec_bytes, core::Device::CUDA, stream) ||
                    !ensureBytesTensor(ws.d_x, vec_bytes, core::Device::CUDA, stream) ||
                    !ensureBytesTensor(ws.d_r, vec_bytes, core::Device::CUDA, stream) ||
                    !ensureBytesTensor(ws.d_z, vec_bytes, core::Device::CUDA, stream) ||
                    !ensureBytesTensor(ws.d_p, vec_bytes, core::Device::CUDA, stream) ||
                    !ensureBytesTensor(ws.d_Ap, vec_bytes, core::Device::CUDA, stream) ||
                    !ensureBytesTensor(ws.d_scalars, 4u * sizeof(double), core::Device::CUDA, stream) ||
                    !ensureBytesTensor(ws.h_scalars, 4u * sizeof(double), core::Device::CPU, stream) ||
                    !ensureBytesTensor(ws.d_state, sizeof(DevicePcgState), core::Device::CUDA, stream) ||
                    !ensureBytesTensor(ws.h_state, sizeof(DevicePcgState), core::Device::CPU, stream)) {
                    ws.reset();
                    return res;
                }
                if (intr_dim > 0) {
                    const size_t s_ci_bytes = cam_dim * size_t(intr_dim) * sizeof(double);
                    const size_t s_ii_bytes = size_t(intr_dim) * size_t(intr_dim) * sizeof(double);
                    const size_t iv_bytes = size_t(intr_dim) * sizeof(double);
                    if (!ensureBytesTensor(ws.d_blocks, blocks_f64_bytes, core::Device::CUDA, stream) ||
                        !ensureBytesTensor(ws.d_S_ci, s_ci_bytes, core::Device::CUDA, stream) ||
                        !ensureBytesTensor(ws.d_S_ii, s_ii_bytes, core::Device::CUDA, stream) ||
                        !ensureBytesTensor(ws.d_intr_pre, s_ii_bytes, core::Device::CUDA, stream) ||
                        !ensureBytesTensor(ws.d_rhs_i, iv_bytes, core::Device::CUDA, stream) ||
                        !ensureBytesTensor(ws.d_xi, iv_bytes, core::Device::CUDA, stream) ||
                        !ensureBytesTensor(ws.d_ri, iv_bytes, core::Device::CUDA, stream) ||
                        !ensureBytesTensor(ws.d_zi, iv_bytes, core::Device::CUDA, stream) ||
                        !ensureBytesTensor(ws.d_pi, iv_bytes, core::Device::CUDA, stream) ||
                        !ensureBytesTensor(ws.d_Api, iv_bytes, core::Device::CUDA, stream)) {
                        ws.reset();
                        return res;
                    }
                }
                if (cudaMemcpyAsync(ws.d_row_ptr.data_ptr(), csr_row_ptr, (size_t(n_var) + 1u) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                    cudaMemcpyAsync(ws.d_col_idx.data_ptr(), csr_col_idx, num_csr_entries * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                    cudaMemcpyAsync(ws.d_blk_idx.data_ptr(), csr_blk_idx, num_csr_entries * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                    cudaMemcpyAsync(ws.d_blk_trans.data_ptr(), csr_blk_trans, num_csr_entries,
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    ws.reset();
                    return res;
                }
                ws.n_var = n_var;
                ws.intr_dim = intr_dim;
                ws.num_blocks = num_blocks;
                ws.num_csr_entries = num_csr_entries;
                ws.topology_generation = topology_generation;
                ws.topology_ready = true;
            } else {
                auto adopt_device = [&](core::Tensor& t) {
                    if (t.is_valid() && t.device() == core::Device::CUDA) {
                        t.sync_to_stream(stream);
                        t.set_stream(stream);
                    }
                };
                adopt_device(ws.d_row_ptr);
                adopt_device(ws.d_col_idx);
                adopt_device(ws.d_blk_idx);
                adopt_device(ws.d_blk_trans);
                adopt_device(ws.d_precond);
                adopt_device(ws.d_rhs);
                adopt_device(ws.d_x);
                adopt_device(ws.d_r);
                adopt_device(ws.d_z);
                adopt_device(ws.d_p);
                adopt_device(ws.d_Ap);
                adopt_device(ws.d_scalars);
                adopt_device(ws.d_state);
                if (ws.h_scalars.is_valid())
                    ws.h_scalars.record_stream(stream);
                if (ws.h_state.is_valid())
                    ws.h_state.record_stream(stream);
                if (intr_dim > 0) {
                    adopt_device(ws.d_blocks);
                    adopt_device(ws.d_S_ci);
                    adopt_device(ws.d_S_ii);
                    adopt_device(ws.d_intr_pre);
                    adopt_device(ws.d_rhs_i);
                    adopt_device(ws.d_xi);
                    adopt_device(ws.d_ri);
                    adopt_device(ws.d_zi);
                    adopt_device(ws.d_pi);
                    adopt_device(ws.d_Api);
                }
            }

            // Upload precond and RHS once for this LM trial.
            if (cudaMemcpyAsync(ws.d_precond.data_ptr(), precond_colmajor, precond_bytes,
                                cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(ws.d_rhs.data_ptr(), rhs_c, vec_bytes,
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                return res;
            }

            auto* const d_row_ptr = ws.d_row_ptr.ptr<int32_t>();
            auto* const d_col_idx = ws.d_col_idx.ptr<int32_t>();
            auto* const d_blk_idx = ws.d_blk_idx.ptr<int32_t>();
            auto* const d_blk_trans = ws.d_blk_trans.ptr<uint8_t>();
            auto* const d_precond = reinterpret_cast<double*>(ws.d_precond.data_ptr());
            auto* const d_rhs = reinterpret_cast<double*>(ws.d_rhs.data_ptr());
            auto* const d_x = reinterpret_cast<double*>(ws.d_x.data_ptr());
            auto* const d_r = reinterpret_cast<double*>(ws.d_r.data_ptr());
            auto* const d_z = reinterpret_cast<double*>(ws.d_z.data_ptr());
            auto* const d_p = reinterpret_cast<double*>(ws.d_p.data_ptr());
            auto* const d_Ap = reinterpret_cast<double*>(ws.d_Ap.data_ptr());
            auto* const d_scalars = reinterpret_cast<double*>(ws.d_scalars.data_ptr());
            auto* const h_scalars = reinterpret_cast<double*>(ws.h_scalars.data_ptr());
            auto* const d_state = reinterpret_cast<DevicePcgState*>(ws.d_state.data_ptr());
            auto* const h_state = reinterpret_cast<DevicePcgState*>(ws.h_state.data_ptr());

            const int vec_blocks = std::min<int>(128, int((cam_dim + kVecBlockThreads - 1) / kVecBlockThreads));
            const int cam_blocks = std::min<int>(128, int((n_var + kVecBlockThreads - 1) / kVecBlockThreads));
            const double tol_sq = tol * tol;

            auto read_scalars = [&](int count) -> bool {
                if (cudaMemcpyAsync(h_scalars, d_scalars, size_t(count) * sizeof(double),
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess)
                    return false;
                return cudaStreamSynchronize(stream) == cudaSuccess;
            };

            // Fast device-scalar pipelined path for camera-only systems (intr_dim == 0):
            // attempts FP32-block SpMV (halved bandwidth, 64x FMA rate on Ada) with transparent
            // exact FP64 fallback if dynamic range, conditioning, or indefiniteness requires it.
            if (intr_dim == 0) {
                auto run_device_pcg = [&]<typename BlockT>(const BlockT* d_blk_ptr, GpuBlockPcgResult& out) -> bool {
                    out = {};
                    if (cudaMemsetAsync(d_x, 0, vec_bytes, stream) != cudaSuccess ||
                        cudaMemcpyAsync(d_r, d_rhs, vec_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
                        cudaMemsetAsync(&d_state->rz, 0, sizeof(double), stream) != cudaSuccess)
                        return false;

                    applyPrecondAndDotKernel<<<vec_blocks, kVecBlockThreads, 0, stream>>>(
                        n_var, d_precond, d_r, d_z, &d_state->rz);
                    if (cudaGetLastError() != cudaSuccess)
                        return false;
                    if (cudaMemcpyAsync(d_p, d_z, vec_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                        return false;
                    initDevicePcgStateKernel<<<1, 1, 0, stream>>>(d_state, rhs_norm * rhs_norm);
                    if (cudaGetLastError() != cudaSuccess)
                        return false;

                    bool budget_hit = false;
                    if (max_pcg <= 0) {
                        if (cudaMemcpyAsync(h_state, d_state, sizeof(DevicePcgState),
                                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                            cudaStreamSynchronize(stream) != cudaSuccess)
                            return false;
                    } else {
                        for (int cg = 0; cg < max_pcg; cg += kDevicePcgBatchIters) {
                            if (cg > 0 && over_budget && over_budget()) {
                                budget_hit = true;
                                break;
                            }
                            const int batch_end = std::min(max_pcg, cg + kDevicePcgBatchIters);
                            for (int it = cg; it < batch_end; ++it) {
                                spmvBlock6x6Kernel<BlockT><<<n_var, kSpMvBlockThreads, 0, stream>>>(
                                    n_var, d_row_ptr, d_col_idx, d_blk_idx, d_blk_trans,
                                    d_blk_ptr, d_p, nullptr, nullptr, 0, d_Ap, d_state);
                                if (cudaGetLastError() != cudaSuccess)
                                    return false;
                                computeAlphaDeviceKernel<<<1, 1, 0, stream>>>(d_state);
                                if (cudaGetLastError() != cudaSuccess)
                                    return false;
                                updateXRAndPrecondDotDeviceKernel<<<cam_blocks, kVecBlockThreads, 0, stream>>>(
                                    n_var, d_precond, d_x, d_r, d_p, d_Ap, d_z, d_state);
                                if (cudaGetLastError() != cudaSuccess)
                                    return false;
                                computeBetaDeviceKernel<<<1, 1, 0, stream>>>(d_state, tol_sq);
                                if (cudaGetLastError() != cudaSuccess)
                                    return false;
                                updatePDeviceKernel<<<vec_blocks, kVecBlockThreads, 0, stream>>>(
                                    int(cam_dim), d_p, d_z, d_state);
                                if (cudaGetLastError() != cudaSuccess)
                                    return false;
                            }
                            if (cudaMemcpyAsync(h_state, d_state, sizeof(DevicePcgState),
                                                cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                                cudaStreamSynchronize(stream) != cudaSuccess) {
                                return false;
                            }
                            if (h_state->status != 0)
                                break;
                        }
                    }

                    out.used_gpu = true;
                    out.iterations = h_state->iters_done;
                    out.rz = h_state->rz;
                    if (h_state->status == 2) {
                        out.reject_indefinite = true;
                        return true;
                    }
                    out.converged = (h_state->status == 1);

                    if (cudaMemsetAsync(d_scalars, 0, 2u * sizeof(double), stream) != cudaSuccess)
                        return false;
                    dotPairKernel<<<vec_blocks, kVecBlockThreads, 0, stream>>>(
                        int(cam_dim), d_x, d_rhs, 0, nullptr, nullptr, d_scalars, nullptr);
                    if (cudaGetLastError() != cudaSuccess)
                        return false;
                    dotPairKernel<<<vec_blocks, kVecBlockThreads, 0, stream>>>(
                        int(cam_dim), d_r, d_r, 0, nullptr, nullptr, d_scalars + 1, nullptr);
                    if (cudaGetLastError() != cudaSuccess ||
                        cudaMemcpyAsync(out_x_c, d_x, vec_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                        !read_scalars(2)) {
                        return false;
                    }
                    out.x_dot_rhs = h_scalars[0];
                    out.r_norm = std::sqrt(std::max(0.0, h_scalars[1]));
                    out.partial_ok = (out.r_norm <= 0.25 * rhs_norm && out.x_dot_rhs > 0.0);
                    (void)budget_hit;
                    return true;
                };

                if (ensureBytesTensor(ws.h_blocks_f32, blocks_f32_bytes, core::Device::CPU, stream) &&
                    ensureBytesTensor(ws.d_blocks_f32, blocks_f32_bytes, core::Device::CUDA, stream)) {
                    auto* const h_blk_f32 = reinterpret_cast<float*>(ws.h_blocks_f32.data_ptr());
                    if (convertBlocksToFp32Safe(sparse_blocks_colmajor, h_blk_f32, blocks_count)) {
                        if (cudaMemcpyAsync(ws.d_blocks_f32.data_ptr(), h_blk_f32, blocks_f32_bytes,
                                            cudaMemcpyHostToDevice, stream) == cudaSuccess) {
                            const auto* d_blk_f32 = reinterpret_cast<const float*>(ws.d_blocks_f32.data_ptr());
                            if (run_device_pcg(d_blk_f32, res)) {
                                if (!res.reject_indefinite) {
                                    // Verify the FP32-SpMV solution against the exact FP64 system
                                    // before accepting convergence or partial-acceptance thresholds.
                                    double true_r_norm = 0.0;
                                    double true_x_dot_rhs = 0.0;
                                    computeTrueResidualFp64(
                                        n_var, csr_row_ptr, csr_col_idx, csr_blk_idx, csr_blk_trans,
                                        sparse_blocks_colmajor, rhs_c, out_x_c, true_r_norm, true_x_dot_rhs);
                                    res.r_norm = true_r_norm;
                                    res.x_dot_rhs = true_x_dot_rhs;
                                    res.converged = std::isfinite(true_r_norm) && (true_r_norm <= tol);
                                    res.partial_ok = std::isfinite(true_r_norm) && std::isfinite(true_x_dot_rhs) &&
                                                     (true_r_norm <= 0.25 * rhs_norm) && (true_x_dot_rhs > 0.0);
                                    const bool fp32_accepted =
                                        res.converged || (over_budget && over_budget() && res.partial_ok);
                                    if (fp32_accepted)
                                        return res;
                                }
                            }
                        }
                    }
                }

                // Exact FP64 GPU fallback (used when FP32 range check fails, indefinite is detected,
                // or ill-conditioning prevents FP32 convergence).
                if (!ensureBytesTensor(ws.d_blocks, blocks_f64_bytes, core::Device::CUDA, stream) ||
                    cudaMemcpyAsync(ws.d_blocks.data_ptr(), sparse_blocks_colmajor, blocks_f64_bytes,
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    res = {};
                    return res;
                }
                const auto* d_blk_f64 = reinterpret_cast<const double*>(ws.d_blocks.data_ptr());
                if (!run_device_pcg(d_blk_f64, res)) {
                    res = {};
                }
                return res;
            }

            // Coupled camera + intrinsics FP64 path (intr_dim > 0).
            const size_t s_ci_bytes = cam_dim * size_t(intr_dim) * sizeof(double);
            const size_t s_ii_bytes = size_t(intr_dim) * size_t(intr_dim) * sizeof(double);
            const size_t iv_bytes = size_t(intr_dim) * sizeof(double);
            if (!ensureBytesTensor(ws.d_blocks, blocks_f64_bytes, core::Device::CUDA, stream) ||
                cudaMemcpyAsync(ws.d_blocks.data_ptr(), sparse_blocks_colmajor, blocks_f64_bytes,
                                cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaMemsetAsync(d_x, 0, vec_bytes, stream) != cudaSuccess ||
                cudaMemcpyAsync(d_r, d_rhs, vec_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(ws.d_S_ci.data_ptr(), S_ci_colmajor, s_ci_bytes,
                                cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(ws.d_S_ii.data_ptr(), S_ii_colmajor, s_ii_bytes,
                                cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(ws.d_intr_pre.data_ptr(), intr_precond_colmajor, s_ii_bytes,
                                cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(ws.d_rhs_i.data_ptr(), rhs_i, iv_bytes,
                                cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaMemsetAsync(ws.d_xi.data_ptr(), 0, iv_bytes, stream) != cudaSuccess ||
                cudaMemcpyAsync(ws.d_ri.data_ptr(), ws.d_rhs_i.data_ptr(), iv_bytes,
                                cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                return res;
            }

            auto* const d_blocks = reinterpret_cast<const double*>(ws.d_blocks.data_ptr());
            auto* const d_S_ci = reinterpret_cast<const double*>(ws.d_S_ci.data_ptr());
            auto* const d_S_ii = reinterpret_cast<const double*>(ws.d_S_ii.data_ptr());
            auto* const d_intr_pre = reinterpret_cast<const double*>(ws.d_intr_pre.data_ptr());
            auto* const d_rhs_i = reinterpret_cast<const double*>(ws.d_rhs_i.data_ptr());
            auto* const d_xi = reinterpret_cast<double*>(ws.d_xi.data_ptr());
            auto* const d_ri = reinterpret_cast<double*>(ws.d_ri.data_ptr());
            auto* const d_zi = reinterpret_cast<double*>(ws.d_zi.data_ptr());
            auto* const d_pi = reinterpret_cast<double*>(ws.d_pi.data_ptr());
            auto* const d_Api = reinterpret_cast<double*>(ws.d_Api.data_ptr());

            if (cudaMemsetAsync(d_scalars, 0, sizeof(double), stream) != cudaSuccess)
                return res;
            applyPrecondAndDotKernel<<<vec_blocks, kVecBlockThreads, 0, stream>>>(
                n_var, d_precond, d_r, d_z, d_scalars);
            if (cudaGetLastError() != cudaSuccess)
                return res;
            applyIntrPrecondAndDotKernel<<<1, 32, 0, stream>>>(intr_dim, d_intr_pre, d_ri, d_zi, d_scalars);
            if (cudaGetLastError() != cudaSuccess ||
                cudaMemcpyAsync(d_p, d_z, vec_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(d_pi, d_zi, iv_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
                !read_scalars(1))
                return res;

            double rz = h_scalars[0];
            const double rz0 = rz;
            res.used_gpu = true;
            if (!std::isfinite(rz) || rz <= 0.0) {
                res.reject_indefinite = true;
                return res;
            }

            for (int cg = 0; cg < max_pcg; ++cg) {
                if ((cg & 15) == 15 && over_budget && over_budget())
                    break;

                spmvBlock6x6Kernel<double><<<n_var, kSpMvBlockThreads, 0, stream>>>(
                    n_var, d_row_ptr, d_col_idx, d_blk_idx, d_blk_trans,
                    d_blocks, d_p, d_S_ci, d_pi, intr_dim, d_Ap, nullptr);
                if (cudaGetLastError() != cudaSuccess) {
                    res.used_gpu = false;
                    return res;
                }
                spmvIntrKernel<<<intr_dim, kVecBlockThreads, 0, stream>>>(
                    int(cam_dim), intr_dim, d_S_ci, d_S_ii, d_p, d_pi, d_Api);
                if (cudaGetLastError() != cudaSuccess) {
                    res.used_gpu = false;
                    return res;
                }
                if (cudaMemsetAsync(d_scalars, 0, 2u * sizeof(double), stream) != cudaSuccess) {
                    res.used_gpu = false;
                    return res;
                }
                dotPairKernel<<<vec_blocks, kVecBlockThreads, 0, stream>>>(
                    int(cam_dim), d_p, d_Ap, intr_dim, d_pi, d_Api, d_scalars, d_scalars + 1);
                if (cudaGetLastError() != cudaSuccess || !read_scalars(2)) {
                    res.used_gpu = false;
                    return res;
                }

                const double pAp = h_scalars[0];
                const double p_norm_sq = h_scalars[1];
                if (!std::isfinite(pAp) || pAp <= 1e-30 * p_norm_sq) {
                    res.reject_indefinite = true;
                    break;
                }

                const double alpha = rz / pAp;
                res.iterations = cg + 1;

                if (cudaMemsetAsync(d_scalars, 0, 2u * sizeof(double), stream) != cudaSuccess) {
                    res.used_gpu = false;
                    return res;
                }
                updateXRKernel<<<vec_blocks, kVecBlockThreads, 0, stream>>>(
                    int(cam_dim), alpha, d_x, d_r, d_p, d_Ap, intr_dim, d_xi, d_ri, d_pi, d_Api, nullptr);
                if (cudaGetLastError() != cudaSuccess) {
                    res.used_gpu = false;
                    return res;
                }
                applyPrecondAndDotKernel<<<vec_blocks, kVecBlockThreads, 0, stream>>>(
                    n_var, d_precond, d_r, d_z, d_scalars + 1);
                if (cudaGetLastError() != cudaSuccess) {
                    res.used_gpu = false;
                    return res;
                }
                applyIntrPrecondAndDotKernel<<<1, 32, 0, stream>>>(intr_dim, d_intr_pre, d_ri, d_zi, d_scalars + 1);
                if (cudaGetLastError() != cudaSuccess || !read_scalars(2)) {
                    res.used_gpu = false;
                    return res;
                }

                const double rz_new = h_scalars[1];
                if (!std::isfinite(rz_new) || rz_new <= 0.0)
                    break;
                if (rz_new <= 4e-4 * rz0) {
                    rz = rz_new;
                    res.converged = true;
                    break;
                }
                const double beta = rz_new / rz;
                updatePKernel<<<vec_blocks, kVecBlockThreads, 0, stream>>>(
                    int(cam_dim), beta, d_p, d_z, intr_dim, d_pi, d_zi);
                if (cudaGetLastError() != cudaSuccess) {
                    res.used_gpu = false;
                    return res;
                }
                rz = rz_new;
            }

            if (res.reject_indefinite)
                return res;

            if (cudaMemsetAsync(d_scalars, 0, 2u * sizeof(double), stream) != cudaSuccess) {
                res.used_gpu = false;
                return res;
            }
            dotPairKernel<<<vec_blocks, kVecBlockThreads, 0, stream>>>(
                int(cam_dim), d_x, d_rhs, intr_dim, d_xi, d_rhs_i, d_scalars, nullptr);
            if (cudaMemcpyAsync(out_x_c, d_x, vec_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaMemcpyAsync(out_x_i, d_xi, iv_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaGetLastError() != cudaSuccess || !read_scalars(2)) {
                res.used_gpu = false;
                return res;
            }

            res.rz = rz;
            res.x_dot_rhs = h_scalars[0];
            res.r_norm = 0.0;
            res.partial_ok = (rz <= 0.0625 * rz0 && res.x_dot_rhs > 0.0);
            return res;
        } catch (const std::exception& e) {
            LOG_WARN("GPU Block-6x6 PCG fell back to CPU: %s", e.what());
            ws.reset();
            res = {};
            return res;
        }
    }
} // namespace lfs::slam::engine
