/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda_error.hpp"
#include "core/cuda_safe_format.hpp"
#include "core/memory_pressure.hpp"
#include "core/tensor/internal/cuda_event_pool.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/stream_lifetime.hpp"
#include "lfs/kernels/float_image_view.hpp"
#include "lfs/kernels/loss_tensor_contract.hpp"
#include "lfs/kernels/ssim.cuh"
#include "lfs/kernels/ssim_reduction.cuh"
#include <algorithm>
#include <cmath>
#include <cooperative_groups.h>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mutex>
#include <type_traits>
#include <vector>

namespace cg = cooperative_groups;

namespace {
    // ------------------------------------------
    // Constant Memory for Gaussian Coefficients
    // ------------------------------------------
    __constant__ float cGauss[11] = {
        0.001028380123898387f,
        0.0075987582094967365f,
        0.036000773310661316f,
        0.10936068743467331f,
        0.21300552785396576f,
        0.26601171493530273f,
        0.21300552785396576f,
        0.10936068743467331f,
        0.036000773310661316f,
        0.0075987582094967365f,
        0.001028380123898387f};

// ------------------------------------------
// Block and Shared Memory Dimensions
// ------------------------------------------
#define BLOCK_X 16
#define BLOCK_Y 16
#define HALO    5

#define SHARED_X (BLOCK_X + 2 * HALO)
#define SHARED_Y (BLOCK_Y + 2 * HALO)

// For partial results after horizontal pass
#define CONV_X BLOCK_X
#define CONV_Y SHARED_Y

    constexpr float UINT8_TO_FLOAT = 1.0f / 255.0f;

    using lfs::training::kernels::FloatImageView;

    template <typename T>
    __device__ __forceinline__ float pixel_value(const T* data, const int index) {
        if constexpr (std::is_same_v<std::remove_cv_t<T>, uint8_t>) {
            return static_cast<float>(data[index]) * UINT8_TO_FLOAT;
        } else {
            return static_cast<float>(data[index]);
        }
    }

    template <typename T>
    __device__ __forceinline__ float mask_value(const T* data, const int index) {
        if constexpr (std::is_same_v<std::remove_cv_t<T>, uint8_t>) {
            return data[index] != 0 ? 1.0f : 0.0f;
        } else {
            return static_cast<float>(data[index]);
        }
    }

    // ------------------------------------------
    // Utility: Safe pixel fetch w/ zero padding
    // ------------------------------------------
    template <typename T>
    __device__ __forceinline__ float get_pix_value(
        const T* img,
        int b, int c, int y, int x,
        int CH, int H, int W) {
        if (x < 0 || x >= W || y < 0 || y >= H) {
            return 0.0f;
        }
        return pixel_value(img, b * CH * H * W + c * H * W + y * W + x);
    }

    __device__ __forceinline__ float get_pix_value(
        const FloatImageView img,
        int b, int c, int y, int x,
        int CH, int H, int W) {
        if (x < 0 || x >= W || y < 0 || y >= H) {
            return 0.0f;
        }
        return img.load(static_cast<size_t>(b) * CH * H * W + static_cast<size_t>(c) * H * W +
                        static_cast<size_t>(y) * W + static_cast<size_t>(x));
    }

    // ------------------------------------------
    // Forward Kernel: Fused SSIM
    //  - Two-pass convolution to get mu1, mu2,
    //    sigma1_sq, sigma2_sq, sigma12, etc.
    //  - Writes final SSIM map to ssim_map
    //  - Optionally writes partial derivatives
    //    to dm_dmu1, dm_dsigma1_sq, dm_dsigma12
    // ------------------------------------------
    template <typename TargetT>
    __global__ void fusedssimCUDA(
        int H,
        int W,
        int CH,
        float C1,
        float C2,
        FloatImageView img1,
        const TargetT* __restrict__ img2,
        float* __restrict__ ssim_map,
        float* __restrict__ cs_map,
        __half* __restrict__ dm_dmu1,
        __half* __restrict__ dm_dsigma1_sq,
        __half* __restrict__ dm_dsigma12) {
        auto block = cg::this_thread_block();
        const int bIdx = block.group_index().z; // batch index
        const int pix_y = block.group_index().y * BLOCK_Y + block.thread_index().y;
        const int pix_x = block.group_index().x * BLOCK_X + block.thread_index().x;
        const int pix_id = pix_y * W + pix_x;
        const int num_pix = H * W;

        // Shared memory for the tile (img1, img2)
        __shared__ float sTile[SHARED_Y][SHARED_X][2];
        // After horizontal pass, store partial sums here
        // xconv[y][x] -> (sumX, sumX^2, sumY, sumY^2, sumXY)
        __shared__ float xconv[CONV_Y][CONV_X][5];

        // Each block processes B x C sub-batches. We loop over channels:
        for (int c = 0; c < CH; ++c) {
            // ------------------------------------------------------------
            // 1) Load (img1, img2) tile + halo into shared memory
            // ------------------------------------------------------------
            {
                const int tileSize = SHARED_Y * SHARED_X;
                const int threads = BLOCK_X * BLOCK_Y;
                const int steps = (tileSize + threads - 1) / threads;

                const int tileStartY = block.group_index().y * BLOCK_Y;
                const int tileStartX = block.group_index().x * BLOCK_X;

                for (int s = 0; s < steps; ++s) {
                    int tid = s * threads + block.thread_rank();
                    if (tid < tileSize) {
                        int local_y = tid / SHARED_X;
                        int local_x = tid % SHARED_X;
                        int gy = tileStartY + local_y - HALO;
                        int gx = tileStartX + local_x - HALO;

                        float X = get_pix_value(img1, bIdx, c, gy, gx, CH, H, W);
                        float Y = get_pix_value(img2, bIdx, c, gy, gx, CH, H, W);

                        sTile[local_y][local_x][0] = X;
                        sTile[local_y][local_x][1] = Y;
                    }
                }
            }
            block.sync();

            // ------------------------------------------------------------
            // 2) Horizontal convolution (11x1) in shared memory
            //    We'll accumulate symmetrical pairs around center.
            // ------------------------------------------------------------
            {
                int ly = threadIdx.y;
                int lx = threadIdx.x + HALO; // skip left halo

                float sumX = 0.f;
                float sumX2 = 0.f;
                float sumY = 0.f;
                float sumY2 = 0.f;
                float sumXY = 0.f;

                // #pragma unroll for those 5 pairs
#pragma unroll
                for (int d = 1; d <= HALO; ++d) {
                    float w = cGauss[HALO - d];
                    float Xleft = sTile[ly][lx - d][0];
                    float Yleft = sTile[ly][lx - d][1];
                    float Xright = sTile[ly][lx + d][0];
                    float Yright = sTile[ly][lx + d][1];

                    sumX += (Xleft + Xright) * w;
                    sumX2 += ((Xleft * Xleft) + (Xright * Xright)) * w;
                    sumY += (Yleft + Yright) * w;
                    sumY2 += ((Yleft * Yleft) + (Yright * Yright)) * w;
                    sumXY += ((Xleft * Yleft) + (Xright * Yright)) * w;
                }
                // center
                {
                    float centerX = sTile[ly][lx][0];
                    float centerY = sTile[ly][lx][1];
                    float wc = cGauss[HALO];
                    sumX += centerX * wc;
                    sumX2 += (centerX * centerX) * wc;
                    sumY += centerY * wc;
                    sumY2 += (centerY * centerY) * wc;
                    sumXY += (centerX * centerY) * wc;
                }

                // Write out partial sums
                xconv[ly][threadIdx.x][0] = sumX;
                xconv[ly][threadIdx.x][1] = sumX2;
                xconv[ly][threadIdx.x][2] = sumY;
                xconv[ly][threadIdx.x][3] = sumY2;
                xconv[ly][threadIdx.x][4] = sumXY;

                // Possibly handle second row in same warp
                int ly2 = ly + BLOCK_Y;
                if (ly2 < CONV_Y) {
                    sumX = 0.f;
                    sumX2 = 0.f;
                    sumY = 0.f;
                    sumY2 = 0.f;
                    sumXY = 0.f;

#pragma unroll
                    for (int d = 1; d <= HALO; ++d) {
                        float w = cGauss[HALO - d];
                        float Xleft = sTile[ly2][lx - d][0];
                        float Yleft = sTile[ly2][lx - d][1];
                        float Xright = sTile[ly2][lx + d][0];
                        float Yright = sTile[ly2][lx + d][1];

                        sumX += (Xleft + Xright) * w;
                        sumX2 += ((Xleft * Xleft) + (Xright * Xright)) * w;
                        sumY += (Yleft + Yright) * w;
                        sumY2 += ((Yleft * Yleft) + (Yright * Yright)) * w;
                        sumXY += ((Xleft * Yleft) + (Xright * Yright)) * w;
                    }
                    // center
                    {
                        float cx = sTile[ly2][lx][0];
                        float cy = sTile[ly2][lx][1];
                        float wc = cGauss[HALO];
                        sumX += cx * wc;
                        sumX2 += (cx * cx) * wc;
                        sumY += cy * wc;
                        sumY2 += (cy * cy) * wc;
                        sumXY += (cx * cy) * wc;
                    }
                    xconv[ly2][threadIdx.x][0] = sumX;
                    xconv[ly2][threadIdx.x][1] = sumX2;
                    xconv[ly2][threadIdx.x][2] = sumY;
                    xconv[ly2][threadIdx.x][3] = sumY2;
                    xconv[ly2][threadIdx.x][4] = sumXY;
                }
            }
            block.sync();

            // ------------------------------------------------------------
            // 3) Vertical convolution (1x11) + final SSIM
            // ------------------------------------------------------------
            {
                int ly = threadIdx.y + HALO;
                int lx = threadIdx.x;

                float out0 = 0.f, out1 = 0.f, out2 = 0.f, out3 = 0.f, out4 = 0.f;

#pragma unroll
                for (int d = 1; d <= HALO; ++d) {
                    float w = cGauss[HALO - d];
                    float* top = xconv[ly - d][lx];
                    float* bot = xconv[ly + d][lx];

                    out0 += (top[0] + bot[0]) * w;
                    out1 += (top[1] + bot[1]) * w;
                    out2 += (top[2] + bot[2]) * w;
                    out3 += (top[3] + bot[3]) * w;
                    out4 += (top[4] + bot[4]) * w;
                }
                // center
                {
                    float wC = cGauss[HALO];
                    float* ctr = xconv[ly][lx];
                    out0 += ctr[0] * wC;
                    out1 += ctr[1] * wC;
                    out2 += ctr[2] * wC;
                    out3 += ctr[3] * wC;
                    out4 += ctr[4] * wC;
                }

                if (pix_x < W && pix_y < H) {
                    float mu1 = out0;
                    float mu2 = out2;
                    float mu1_sq = mu1 * mu1;
                    float mu2_sq = mu2 * mu2;

                    float sigma1_sq = out1 - mu1_sq;
                    float sigma2_sq = out3 - mu2_sq;
                    float sigma12 = out4 - mu1 * mu2;

                    float A = mu1_sq + mu2_sq + C1;
                    float B = sigma1_sq + sigma2_sq + C2;
                    float C_ = 2.f * mu1 * mu2 + C1;
                    float D_ = 2.f * sigma12 + C2;

                    float val = (C_ * D_) / (A * B);

                    int global_idx = bIdx * CH * num_pix + c * num_pix + pix_id;
                    ssim_map[global_idx] = val;
                    if (cs_map) {
                        cs_map[global_idx] = D_ / B;
                    }

                    if (dm_dmu1) {
                        // partial derivatives
                        float d_m_dmu1 = ((mu2 * 2.f * D_) / (A * B) - (mu2 * 2.f * C_) / (A * B) - (mu1 * 2.f * C_ * D_) / (A * A * B) + (mu1 * 2.f * C_ * D_) / (A * B * B));
                        float d_m_dsigma1_sq = (-C_ * D_) / (A * B * B);
                        float d_m_dsigma12 = (2.f * C_) / (A * B);

                        dm_dmu1[global_idx] = static_cast<__half>(d_m_dmu1);
                        dm_dsigma1_sq[global_idx] = static_cast<__half>(d_m_dsigma1_sq);
                        dm_dsigma12[global_idx] = static_cast<__half>(d_m_dsigma12);
                    }
                }
            }
        }
    }

    // ------------------------------------------
    // Backward Kernel: Apply chain rule to get
    //    dL/d(img1) from partial derivatives
    //    (dm_dmu1, dm_dsigma1_sq, dm_dsigma12)
    //    and dL/dmap (the gradient from above).
    // ------------------------------------------
    template <typename TargetT>
    __global__ void fusedssim_backwardCUDA(
        int H,
        int W,
        int CH,
        float C1,
        float C2,
        FloatImageView img1,
        const TargetT* __restrict__ img2,
        const float* __restrict__ dL_dmap,
        float* __restrict__ dL_dimg1,
        const __half* __restrict__ dm_dmu1,
        const __half* __restrict__ dm_dsigma1_sq,
        const __half* __restrict__ dm_dsigma12) {
        auto block = cg::this_thread_block();

        const int pix_y = block.group_index().y * BLOCK_Y + block.thread_index().y;
        const int pix_x = block.group_index().x * BLOCK_X + block.thread_index().x;
        const int pix_id = pix_y * W + pix_x;
        const int num_pix = H * W;
        const int bIdx = block.group_index().z;

        // Shared memory for the fused data:
        // [0]: dm_dmu1*dL, [1]: dm_dsigma1_sq*dL, [2]: dm_dsigma12*dL
        __shared__ float sData[3][SHARED_Y][SHARED_X];
        __shared__ float sScratch[CONV_Y][CONV_X][3];

        for (int c = 0; c < CH; ++c) {
            float p1 = 0.f, p2 = 0.f;
            if (pix_x < W && pix_y < H) {
                p1 = get_pix_value(img1, bIdx, c, pix_y, pix_x, CH, H, W);
                p2 = get_pix_value(img2, bIdx, c, pix_y, pix_x, CH, H, W);
            }

            // (1) Load + fuse multiplication
            {
                const int start_y = block.group_index().y * BLOCK_Y;
                const int start_x = block.group_index().x * BLOCK_X;

                int tid = threadIdx.y * blockDim.x + threadIdx.x;
                int warp_id = tid / 32;
                int lane_id = tid % 32;
                int totalThreads = BLOCK_X * BLOCK_Y;
                int num_warps = (totalThreads + 31) / 32;

                for (int row = warp_id; row < SHARED_Y; row += num_warps) {
                    int gy = start_y + row - HALO;
                    for (int col = lane_id; col < SHARED_X; col += 32) {
                        int gx = start_x + col - HALO;

                        float chain = get_pix_value(dL_dmap, bIdx, c, gy, gx, CH, H, W);
                        float vmu = get_pix_value(dm_dmu1, bIdx, c, gy, gx, CH, H, W);
                        float vs1 = get_pix_value(dm_dsigma1_sq, bIdx, c, gy, gx, CH, H, W);
                        float vs12 = get_pix_value(dm_dsigma12, bIdx, c, gy, gx, CH, H, W);

                        sData[0][row][col] = vmu * chain;
                        sData[1][row][col] = vs1 * chain;
                        sData[2][row][col] = vs12 * chain;
                    }
                }
            }
            block.sync();

            // (2) Horizontal pass
            {
                int ly = threadIdx.y;
                int lx = threadIdx.x + HALO;

                for (int pass = 0; pass < 2; ++pass) {
                    int yy = ly + pass * BLOCK_Y;
                    if (yy < CONV_Y) {
                        float accum0 = 0.f, accum1 = 0.f, accum2 = 0.f;

#pragma unroll
                        for (int d = 1; d <= HALO; ++d) {
                            float w = cGauss[HALO - d];
                            float left0 = sData[0][yy][lx - d];
                            float left1 = sData[1][yy][lx - d];
                            float left2 = sData[2][yy][lx - d];

                            float right0 = sData[0][yy][lx + d];
                            float right1 = sData[1][yy][lx + d];
                            float right2 = sData[2][yy][lx + d];

                            accum0 += (left0 + right0) * w;
                            accum1 += (left1 + right1) * w;
                            accum2 += (left2 + right2) * w;
                        }
                        // center
                        {
                            float wc = cGauss[HALO];
                            float c0 = sData[0][yy][lx];
                            float c1 = sData[1][yy][lx];
                            float c2 = sData[2][yy][lx];
                            accum0 += c0 * wc;
                            accum1 += c1 * wc;
                            accum2 += c2 * wc;
                        }

                        sScratch[yy][threadIdx.x][0] = accum0;
                        sScratch[yy][threadIdx.x][1] = accum1;
                        sScratch[yy][threadIdx.x][2] = accum2;
                    }
                }
            }
            block.sync();

            // (3) Vertical pass -> finalize dL/d(img1)
            if (pix_x < W && pix_y < H) {
                int ly = threadIdx.y + HALO;
                int lx = threadIdx.x;

                float sum0 = 0.f, sum1 = 0.f, sum2 = 0.f;

#pragma unroll
                for (int d = 1; d <= HALO; ++d) {
                    float w = cGauss[HALO - d];
                    float* top = sScratch[ly - d][lx];
                    float* bot = sScratch[ly + d][lx];

                    sum0 += (top[0] + bot[0]) * w;
                    sum1 += (top[1] + bot[1]) * w;
                    sum2 += (top[2] + bot[2]) * w;
                }
                // center
                {
                    float wc = cGauss[HALO];
                    float* ctr = sScratch[ly][lx];
                    sum0 += ctr[0] * wc;
                    sum1 += ctr[1] * wc;
                    sum2 += ctr[2] * wc;
                }

                // final accumulation
                float dL_dpix = sum0 + (2.f * p1) * sum1 + (p2)*sum2;

                int out_idx = bIdx * CH * num_pix + c * num_pix + pix_id;
                dL_dimg1[out_idx] = dL_dpix;
            }
            block.sync();
        }
    }

    // Fused L1+SSIM Forward Kernel
    template <typename TargetT>
    __global__ void fusedL1SSIMForwardCUDA(
        int H,
        int W,
        int CH,
        float C1,
        float C2,
        FloatImageView img1,
        const TargetT* __restrict__ img2,
        __half* __restrict__ dm_dmu1,
        __half* __restrict__ dm_dsigma1_sq,
        __half* __restrict__ dm_dsigma12,
        float* __restrict__ ssim_map,
        float* __restrict__ cs_map) {

        auto block = cg::this_thread_block();
        const int bIdx = block.group_index().z;
        const int pix_y = block.group_index().y * BLOCK_Y + block.thread_index().y;
        const int pix_x = block.group_index().x * BLOCK_X + block.thread_index().x;
        const int pix_id = pix_y * W + pix_x;
        const int num_pix = H * W;

        __shared__ float sTile[SHARED_Y][SHARED_X][2];
        __shared__ float xconv[CONV_Y][CONV_X][5];

        float ssim_sum = 0.0f;
        float cs_sum = 0.0f;
        for (int c = 0; c < CH; ++c) {
            // 1) Load tile + halo into shared memory
            {
                const int tileSize = SHARED_Y * SHARED_X;
                const int threads = BLOCK_X * BLOCK_Y;
                const int steps = (tileSize + threads - 1) / threads;
                const int tileStartY = block.group_index().y * BLOCK_Y;
                const int tileStartX = block.group_index().x * BLOCK_X;

                for (int s = 0; s < steps; ++s) {
                    int tid = s * threads + block.thread_rank();
                    if (tid < tileSize) {
                        int local_y = tid / SHARED_X;
                        int local_x = tid % SHARED_X;
                        int gy = tileStartY + local_y - HALO;
                        int gx = tileStartX + local_x - HALO;

                        float X = get_pix_value(img1, bIdx, c, gy, gx, CH, H, W);
                        float Y = get_pix_value(img2, bIdx, c, gy, gx, CH, H, W);

                        sTile[local_y][local_x][0] = X;
                        sTile[local_y][local_x][1] = Y;
                    }
                }
            }
            block.sync();

            // 2) Horizontal convolution
            {
                int ly = threadIdx.y;
                int lx = threadIdx.x + HALO;

                float sumX = 0.f, sumX2 = 0.f, sumY = 0.f, sumY2 = 0.f, sumXY = 0.f;

#pragma unroll
                for (int d = 1; d <= HALO; ++d) {
                    float w = cGauss[HALO - d];
                    float Xleft = sTile[ly][lx - d][0];
                    float Yleft = sTile[ly][lx - d][1];
                    float Xright = sTile[ly][lx + d][0];
                    float Yright = sTile[ly][lx + d][1];

                    sumX += (Xleft + Xright) * w;
                    sumX2 += ((Xleft * Xleft) + (Xright * Xright)) * w;
                    sumY += (Yleft + Yright) * w;
                    sumY2 += ((Yleft * Yleft) + (Yright * Yright)) * w;
                    sumXY += ((Xleft * Yleft) + (Xright * Yright)) * w;
                }
                // center
                {
                    float centerX = sTile[ly][lx][0];
                    float centerY = sTile[ly][lx][1];
                    float wc = cGauss[HALO];
                    sumX += centerX * wc;
                    sumX2 += (centerX * centerX) * wc;
                    sumY += centerY * wc;
                    sumY2 += (centerY * centerY) * wc;
                    sumXY += (centerX * centerY) * wc;
                }

                xconv[ly][threadIdx.x][0] = sumX;
                xconv[ly][threadIdx.x][1] = sumX2;
                xconv[ly][threadIdx.x][2] = sumY;
                xconv[ly][threadIdx.x][3] = sumY2;
                xconv[ly][threadIdx.x][4] = sumXY;

                // Second row
                int ly2 = ly + BLOCK_Y;
                if (ly2 < CONV_Y) {
                    sumX = 0.f;
                    sumX2 = 0.f;
                    sumY = 0.f;
                    sumY2 = 0.f;
                    sumXY = 0.f;

#pragma unroll
                    for (int d = 1; d <= HALO; ++d) {
                        float w = cGauss[HALO - d];
                        float Xleft = sTile[ly2][lx - d][0];
                        float Yleft = sTile[ly2][lx - d][1];
                        float Xright = sTile[ly2][lx + d][0];
                        float Yright = sTile[ly2][lx + d][1];

                        sumX += (Xleft + Xright) * w;
                        sumX2 += ((Xleft * Xleft) + (Xright * Xright)) * w;
                        sumY += (Yleft + Yright) * w;
                        sumY2 += ((Yleft * Yleft) + (Yright * Yright)) * w;
                        sumXY += ((Xleft * Yleft) + (Xright * Yright)) * w;
                    }
                    {
                        float cx = sTile[ly2][lx][0];
                        float cy = sTile[ly2][lx][1];
                        float wc = cGauss[HALO];
                        sumX += cx * wc;
                        sumX2 += (cx * cx) * wc;
                        sumY += cy * wc;
                        sumY2 += (cy * cy) * wc;
                        sumXY += (cx * cy) * wc;
                    }
                    xconv[ly2][threadIdx.x][0] = sumX;
                    xconv[ly2][threadIdx.x][1] = sumX2;
                    xconv[ly2][threadIdx.x][2] = sumY;
                    xconv[ly2][threadIdx.x][3] = sumY2;
                    xconv[ly2][threadIdx.x][4] = sumXY;
                }
            }
            block.sync();

            // 3) Vertical convolution + SSIM + combined loss
            {
                int ly = threadIdx.y + HALO;
                int lx = threadIdx.x;

                float out0 = 0.f, out1 = 0.f, out2 = 0.f, out3 = 0.f, out4 = 0.f;

#pragma unroll
                for (int d = 1; d <= HALO; ++d) {
                    float w = cGauss[HALO - d];
                    float* top = xconv[ly - d][lx];
                    float* bot = xconv[ly + d][lx];

                    out0 += (top[0] + bot[0]) * w;
                    out1 += (top[1] + bot[1]) * w;
                    out2 += (top[2] + bot[2]) * w;
                    out3 += (top[3] + bot[3]) * w;
                    out4 += (top[4] + bot[4]) * w;
                }
                {
                    float wC = cGauss[HALO];
                    float* ctr = xconv[ly][lx];
                    out0 += ctr[0] * wC;
                    out1 += ctr[1] * wC;
                    out2 += ctr[2] * wC;
                    out3 += ctr[3] * wC;
                    out4 += ctr[4] * wC;
                }

                if (pix_x < W && pix_y < H) {
                    float mu1 = out0;
                    float mu2 = out2;
                    float mu1_sq = mu1 * mu1;
                    float mu2_sq = mu2 * mu2;

                    float sigma1_sq = out1 - mu1_sq;
                    float sigma2_sq = out3 - mu2_sq;
                    float sigma12 = out4 - mu1 * mu2;

                    float A = mu1_sq + mu2_sq + C1;
                    float B = sigma1_sq + sigma2_sq + C2;
                    float C_ = 2.f * mu1 * mu2 + C1;
                    float D_ = 2.f * sigma12 + C2;

                    float ssim_val = (C_ * D_) / (A * B);

                    int global_idx = bIdx * CH * num_pix + c * num_pix + pix_id;

                    ssim_sum += ssim_val;
                    if (cs_map) {
                        const float c2_cs = C2 * 0.25f;
                        cs_sum += (2.f * sigma12 + c2_cs) / (sigma1_sq + sigma2_sq + c2_cs);
                    }

                    if (dm_dmu1) {
                        float d_m_dmu1 = ((mu2 * 2.f * D_) / (A * B) - (mu2 * 2.f * C_) / (A * B) - (mu1 * 2.f * C_ * D_) / (A * A * B) + (mu1 * 2.f * C_ * D_) / (A * B * B));
                        float d_m_dsigma1_sq = (-C_ * D_) / (A * B * B);
                        float d_m_dsigma12 = (2.f * C_) / (A * B);

                        dm_dmu1[global_idx] = d_m_dmu1;
                        dm_dsigma1_sq[global_idx] = d_m_dsigma1_sq;
                        dm_dsigma12[global_idx] = d_m_dsigma12;
                    }
                }
            }
        }

        if (pix_x < W && pix_y < H) {
            const float inv_c = 1.0f / static_cast<float>(CH);
            if (ssim_map) {
                ssim_map[bIdx * num_pix + pix_id] = ssim_sum * inv_c;
            }
            if (cs_map) {
                cs_map[bIdx * num_pix + pix_id] = cs_sum * inv_c;
            }
        }
    }

    // Fused L1+SSIM Backward Kernel.
    // HasSigmaPartials=false: sigma partials are identically zero (decoupled
    // appearance branch). Avoids a full-image zero_terms buffer.
    template <typename TargetT, bool HasSigmaPartials = true, bool Accumulate = false>
    __global__ void fusedL1SSIMBackwardCUDA(
        float ssim_weight,
        int H,
        int W,
        int CH,
        float C1,
        float C2,
        float grad_per_pixel,
        bool apply_valid_padding,
        FloatImageView img1,
        const TargetT* __restrict__ img2,
        float* __restrict__ dL_dimg1,
        const __half* __restrict__ dm_dmu1,
        const __half* __restrict__ dm_dsigma1_sq,
        const __half* __restrict__ dm_dsigma12) {

        auto block = cg::this_thread_block();
        const int pix_y = block.group_index().y * BLOCK_Y + block.thread_index().y;
        const int pix_x = block.group_index().x * BLOCK_X + block.thread_index().x;
        const int pix_id = pix_y * W + pix_x;
        const int num_pix = H * W;
        const int bIdx = block.group_index().z;

        const float l1_weight = 1.0f - ssim_weight;

        constexpr int Planes = HasSigmaPartials ? 3 : 1;
        __shared__ float sData[SHARED_Y][SHARED_X][Planes];
        __shared__ float sScratch[CONV_Y][CONV_X][Planes];

        for (int c = 0; c < CH; ++c) {
            float p1 = 0.f, p2 = 0.f;
            if (pix_x < W && pix_y < H) {
                p1 = get_pix_value(img1, bIdx, c, pix_y, pix_x, CH, H, W);
                p2 = get_pix_value(img2, bIdx, c, pix_y, pix_x, CH, H, W);
            }

            // 1) Load + fuse multiplication
            {
                const int start_y = block.group_index().y * BLOCK_Y;
                const int start_x = block.group_index().x * BLOCK_X;

                int tid = threadIdx.y * blockDim.x + threadIdx.x;
                int warp_id = tid / 32;
                int lane_id = tid % 32;
                int totalThreads = BLOCK_X * BLOCK_Y;
                int num_warps = (totalThreads + 31) / 32;

                for (int row = warp_id; row < SHARED_Y; row += num_warps) {
                    int gy = start_y + row - HALO;
                    for (int col = lane_id; col < SHARED_X; col += 32) {
                        int gx = start_x + col - HALO;

                        float chain = 0.0f;
                        if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
                            const bool inside_valid_region =
                                !apply_valid_padding ||
                                ((H <= 10 || (gy >= 5 && gy < H - 5)) &&
                                 (W <= 10 || (gx >= 5 && gx < W - 5)));
                            if (inside_valid_region) {
                                chain = grad_per_pixel;
                            }
                        }
                        // SSIM gradient needs -ssim_weight (d(1-ssim)/d(ssim) = -1)
                        const float vmu = get_pix_value(dm_dmu1, bIdx, c, gy, gx, CH, H, W);
                        sData[row][col][0] = -ssim_weight * vmu * chain;
                        if constexpr (HasSigmaPartials) {
                            const float vs1 = get_pix_value(dm_dsigma1_sq, bIdx, c, gy, gx, CH, H, W);
                            const float vs12 = get_pix_value(dm_dsigma12, bIdx, c, gy, gx, CH, H, W);
                            sData[row][col][1] = -ssim_weight * vs1 * chain;
                            sData[row][col][2] = -ssim_weight * vs12 * chain;
                        }
                    }
                }
            }
            block.sync();

            // 2) Horizontal pass
            {
                int ly = threadIdx.y;
                int lx = threadIdx.x + HALO;

                for (int pass = 0; pass < 2; ++pass) {
                    int yy = ly + pass * BLOCK_Y;
                    if (yy < CONV_Y) {
                        float accum[Planes] = {};
#pragma unroll
                        for (int d = 1; d <= HALO; ++d)
#pragma unroll
                            for (int k = 0; k < Planes; ++k)
                                accum[k] += (sData[yy][lx - d][k] + sData[yy][lx + d][k]) * cGauss[HALO - d];
#pragma unroll
                        for (int k = 0; k < Planes; ++k)
                            sScratch[yy][threadIdx.x][k] = accum[k] + sData[yy][lx][k] * cGauss[HALO];
                    }
                }
            }
            block.sync();

            // 3) Vertical pass + L1 gradient + output
            if (pix_x < W && pix_y < H) {
                int ly = threadIdx.y + HALO;
                int lx = threadIdx.x;

                float sum[Planes] = {};
#pragma unroll
                for (int d = 1; d <= HALO; ++d)
#pragma unroll
                    for (int k = 0; k < Planes; ++k)
                        sum[k] += (sScratch[ly - d][lx][k] + sScratch[ly + d][lx][k]) * cGauss[HALO - d];
#pragma unroll
                for (int k = 0; k < Planes; ++k)
                    sum[k] += sScratch[ly][lx][k] * cGauss[HALO];

                float ssim_sum = sum[0];
                if constexpr (HasSigmaPartials)
                    ssim_sum = sum[0] + (2.f * p1) * sum[1] + p2 * sum[2];
                const float grad_ssim = ssim_sum;

                // L1 gradient: sign(p1 - p2) * l1_weight * chain
                int out_idx = bIdx * CH * num_pix + c * num_pix + pix_id;
                float chain_local = 0.0f;
                const bool inside_valid_region =
                    !apply_valid_padding ||
                    ((H <= 10 || (pix_y >= 5 && pix_y < H - 5)) &&
                     (W <= 10 || (pix_x >= 5 && pix_x < W - 5)));
                if (inside_valid_region) {
                    chain_local = grad_per_pixel;
                }
                float sign_grad = (p1 == p2) ? 0.0f : copysignf(1.0f, p1 - p2);
                float grad_l1 = l1_weight * sign_grad * chain_local;

                // Combined gradient
                if constexpr (Accumulate)
                    dL_dimg1[out_idx] += grad_ssim + grad_l1;
                else
                    dL_dimg1[out_idx] = grad_ssim + grad_l1;
            }
            block.sync();
        }
    }

    // Reciprocal Gaussian mass of this thread's window over the weights in tile; one when every weight of the
    // block's tile is one. Starts with a barrier. Scratch storage is reused by the image convolution, so no
    // per-pixel allocation or extra kernel is needed.
    template <int Pitch, int Moments>
    __device__ float window_mass_reciprocal(
        const float (&tile)[SHARED_Y][Pitch],
        float (&scratch)[CONV_Y][CONV_X][Moments], const bool all_one, bool& full_support) {
        // Most binary-mask tiles have full support; their Gaussian mass is one.
        full_support = __syncthreads_and(all_one);
        if (full_support)
            return 1.0f;
        const int x = threadIdx.x + HALO;
        for (int y = threadIdx.y; y < CONV_Y; y += BLOCK_Y) {
            float sum = tile[y][x] * cGauss[HALO];
#pragma unroll
            for (int d = 1; d <= HALO; ++d)
                sum += (tile[y][x - d] + tile[y][x + d]) * cGauss[HALO - d];
            scratch[y][threadIdx.x][0] = sum;
        }
        __syncthreads();
        const int y = threadIdx.y + HALO;
        float sum = scratch[y][threadIdx.x][0] * cGauss[HALO];
#pragma unroll
        for (int d = 1; d <= HALO; ++d)
            sum += (scratch[y - d][threadIdx.x][0] + scratch[y + d][threadIdx.x][0]) * cGauss[HALO - d];
        // Below this mass the window is unsupported. This is far below the
        // loss reduction's epsilon, and bounds the reciprocal even without FTZ.
        constexpr float min_window_mass = 1.0e-30f;
        return sum >= min_window_mass ? 1.0f / sum : 0.0f;
    }

    // Ordinary masks retain unit support for zero padding.
    template <typename MaskT, int Moments>
    __device__ float load_mask_window(
        const MaskT* mask, int H, int W,
        float (&tile)[SHARED_Y][SHARED_X],
        float (&scratch)[CONV_Y][CONV_X][Moments], bool& full_support) {
        const auto block = cg::this_thread_block();
        const int start_y = block.group_index().y * BLOCK_Y;
        const int start_x = block.group_index().x * BLOCK_X;
        // A common scale cancels from normalized moments and center/mass.
        // Removing it improves second-moment precision for structure weights.
        const int anchor_y = min(start_y + BLOCK_Y / 2, H - 1);
        const int anchor_x = min(start_x + BLOCK_X / 2, W - 1);
        const float inv_scale = 1.0f / fmaxf(1.0f, mask_value(mask, anchor_y * W + anchor_x));
        bool all_one = true;
        for (int i = block.thread_rank(); i < SHARED_Y * SHARED_X; i += BLOCK_X * BLOCK_Y) {
            const int y = i / SHARED_X;
            const int x = i % SHARED_X;
            const int gy = start_y + y - HALO;
            const int gx = start_x + x - HALO;
            const float value = (gx >= 0 && gx < W && gy >= 0 && gy < H ? mask_value(mask, gy * W + gx) : 1.f) * inv_scale;
            tile[y][x] = value;
            all_one = all_one && value == 1.0f;
        }
        return window_mass_reciprocal(tile, scratch, all_one, full_support);
    }

    // Full-support tiles retain the cheaper symmetric convolution.
    template <bool Weighted>
    __device__ __forceinline__ void masked_horizontal_moments(
        const float (&sTile)[SHARED_Y][SHARED_X][2],
        const float (&mask_tile)[SHARED_Y][SHARED_X],
        float (&xconv)[CONV_Y][CONV_X][5]) {
        int ly = threadIdx.y;
        int lx = threadIdx.x + HALO;

        float sumX = 0.f, sumX2 = 0.f, sumY = 0.f, sumY2 = 0.f, sumXY = 0.f;

#pragma unroll
        for (int d = 1; d <= HALO; ++d) {
            float w = cGauss[HALO - d];
            float Xleft = sTile[ly][lx - d][0];
            float Yleft = sTile[ly][lx - d][1];
            float Xright = sTile[ly][lx + d][0];
            float Yright = sTile[ly][lx + d][1];
            if constexpr (Weighted) {
                const float ml = mask_tile[ly][lx - d] * w;
                const float mr = mask_tile[ly][lx + d] * w;

                sumX += Xleft * ml + Xright * mr;
                sumX2 += (Xleft * Xleft) * ml + (Xright * Xright) * mr;
                sumY += Yleft * ml + Yright * mr;
                sumY2 += (Yleft * Yleft) * ml + (Yright * Yright) * mr;
                sumXY += (Xleft * Yleft) * ml + (Xright * Yright) * mr;
            } else {
                sumX += (Xleft + Xright) * w;
                sumX2 += (Xleft * Xleft + Xright * Xright) * w;
                sumY += (Yleft + Yright) * w;
                sumY2 += (Yleft * Yleft + Yright * Yright) * w;
                sumXY += (Xleft * Yleft + Xright * Yright) * w;
            }
        }
        {
            float centerX = sTile[ly][lx][0];
            float centerY = sTile[ly][lx][1];
            float wc = cGauss[HALO];
            if constexpr (Weighted)
                wc *= mask_tile[ly][lx];
            sumX += centerX * wc;
            sumX2 += (centerX * centerX) * wc;
            sumY += centerY * wc;
            sumY2 += (centerY * centerY) * wc;
            sumXY += (centerX * centerY) * wc;
        }

        xconv[ly][threadIdx.x][0] = sumX;
        xconv[ly][threadIdx.x][1] = sumX2;
        xconv[ly][threadIdx.x][2] = sumY;
        xconv[ly][threadIdx.x][3] = sumY2;
        xconv[ly][threadIdx.x][4] = sumXY;

        int ly2 = ly + BLOCK_Y;
        if (ly2 < CONV_Y) {
            sumX = 0.f;
            sumX2 = 0.f;
            sumY = 0.f;
            sumY2 = 0.f;
            sumXY = 0.f;

#pragma unroll
            for (int d = 1; d <= HALO; ++d) {
                float w = cGauss[HALO - d];
                float Xleft = sTile[ly2][lx - d][0];
                float Yleft = sTile[ly2][lx - d][1];
                float Xright = sTile[ly2][lx + d][0];
                float Yright = sTile[ly2][lx + d][1];
                if constexpr (Weighted) {
                    const float ml = mask_tile[ly2][lx - d] * w;
                    const float mr = mask_tile[ly2][lx + d] * w;

                    sumX += Xleft * ml + Xright * mr;
                    sumX2 += (Xleft * Xleft) * ml + (Xright * Xright) * mr;
                    sumY += Yleft * ml + Yright * mr;
                    sumY2 += (Yleft * Yleft) * ml + (Yright * Yright) * mr;
                    sumXY += (Xleft * Yleft) * ml + (Xright * Yright) * mr;
                } else {
                    sumX += (Xleft + Xright) * w;
                    sumX2 += (Xleft * Xleft + Xright * Xright) * w;
                    sumY += (Yleft + Yright) * w;
                    sumY2 += (Yleft * Yleft + Yright * Yright) * w;
                    sumXY += (Xleft * Yleft + Xright * Yright) * w;
                }
            }
            {
                float cx = sTile[ly2][lx][0];
                float cy = sTile[ly2][lx][1];
                float wc = cGauss[HALO];
                if constexpr (Weighted)
                    wc *= mask_tile[ly2][lx];
                sumX += cx * wc;
                sumX2 += (cx * cx) * wc;
                sumY += cy * wc;
                sumY2 += (cy * cy) * wc;
                sumXY += (cx * cy) * wc;
            }
            xconv[ly2][threadIdx.x][0] = sumX;
            xconv[ly2][threadIdx.x][1] = sumX2;
            xconv[ly2][threadIdx.x][2] = sumY;
            xconv[ly2][threadIdx.x][3] = sumY2;
            xconv[ly2][threadIdx.x][4] = sumXY;
        }
    }

    // Masked Fused L1+SSIM Forward Kernel.
    template <typename TargetT, typename MaskT>
    __global__ void maskedFusedL1SSIMForwardCUDA(
        int H,
        int W,
        int CH,
        float C1,
        float C2,
        FloatImageView img1,
        const TargetT* __restrict__ img2,
        const MaskT* __restrict__ mask,
        __half* __restrict__ dm_dmu1,
        __half* __restrict__ dm_dsigma1_sq,
        __half* __restrict__ dm_dsigma12,
        float* __restrict__ ssim_map,
        float* __restrict__ cs_map) {

        auto block = cg::this_thread_block();
        const int bIdx = block.group_index().z;
        const int pix_y = block.group_index().y * BLOCK_Y + block.thread_index().y;
        const int pix_x = block.group_index().x * BLOCK_X + block.thread_index().x;
        const int pix_id = pix_y * W + pix_x;
        const int num_pix = H * W;

        __shared__ float sTile[SHARED_Y][SHARED_X][2];
        __shared__ float xconv[CONV_Y][CONV_X][5];

        __shared__ float mask_tile[SHARED_Y][SHARED_X];
        bool full_support;
        const float inv_window = load_mask_window(mask, H, W, mask_tile, xconv, full_support);
        const float center_weight = mask_tile[threadIdx.y + HALO][threadIdx.x + HALO];
        const float derivative_weight = center_weight * inv_window;
        // Ignored centers contribute no loss or partials, even near a kept tile.
        if (!__syncthreads_or(pix_x < W && pix_y < H && center_weight != 0.0f)) {
            if (pix_x < W && pix_y < H) {
                for (int c = 0; c < CH; ++c) {
                    const int index = bIdx * CH * num_pix + c * num_pix + pix_id;
                    if (dm_dmu1)
                        dm_dmu1[index] = __float2half(0.0f);
                    if (dm_dsigma1_sq)
                        dm_dsigma1_sq[index] = __float2half(0.0f);
                    if (dm_dsigma12)
                        dm_dsigma12[index] = __float2half(0.0f);
                }
                if (ssim_map)
                    ssim_map[bIdx * num_pix + pix_id] = 1.0f;
                if (cs_map)
                    cs_map[bIdx * num_pix + pix_id] = 1.0f;
            }
            return;
        }

        float ssim_sum = 0.0f;
        float cs_sum = 0.0f;
        for (int c = 0; c < CH; ++c) {
            // 1) Load tile
            {
                const int tileSize = SHARED_Y * SHARED_X;
                const int threads = BLOCK_X * BLOCK_Y;
                const int steps = (tileSize + threads - 1) / threads;
                const int tileStartY = block.group_index().y * BLOCK_Y;
                const int tileStartX = block.group_index().x * BLOCK_X;

                for (int s = 0; s < steps; ++s) {
                    int tid = s * threads + block.thread_rank();
                    if (tid < tileSize) {
                        int local_y = tid / SHARED_X;
                        int local_x = tid % SHARED_X;
                        int gy = tileStartY + local_y - HALO;
                        int gx = tileStartX + local_x - HALO;

                        float X = get_pix_value(img1, bIdx, c, gy, gx, CH, H, W);
                        float Y = get_pix_value(img2, bIdx, c, gy, gx, CH, H, W);

                        sTile[local_y][local_x][0] = X;
                        sTile[local_y][local_x][1] = Y;
                    }
                }
            }
            block.sync();

            if (full_support)
                masked_horizontal_moments<false>(sTile, mask_tile, xconv);
            else
                masked_horizontal_moments<true>(sTile, mask_tile, xconv);
            block.sync();

            // 3) Vertical convolution + SSIM
            {
                int ly = threadIdx.y + HALO;
                int lx = threadIdx.x;

                float out0 = 0.f, out1 = 0.f, out2 = 0.f, out3 = 0.f, out4 = 0.f;

#pragma unroll
                for (int d = 1; d <= HALO; ++d) {
                    float w = cGauss[HALO - d];
                    float* top = xconv[ly - d][lx];
                    float* bot = xconv[ly + d][lx];

                    out0 += (top[0] + bot[0]) * w;
                    out1 += (top[1] + bot[1]) * w;
                    out2 += (top[2] + bot[2]) * w;
                    out3 += (top[3] + bot[3]) * w;
                    out4 += (top[4] + bot[4]) * w;
                }
                {
                    float wC = cGauss[HALO];
                    float* ctr = xconv[ly][lx];
                    out0 += ctr[0] * wC;
                    out1 += ctr[1] * wC;
                    out2 += ctr[2] * wC;
                    out3 += ctr[3] * wC;
                    out4 += ctr[4] * wC;
                }

                if (pix_x < W && pix_y < H) {
                    float mu1 = out0 * inv_window;
                    float mu2 = out2 * inv_window;
                    float mu1_sq = mu1 * mu1;
                    float mu2_sq = mu2 * mu2;

                    float sigma1_sq = out1 * inv_window - mu1_sq;
                    float sigma2_sq = out3 * inv_window - mu2_sq;
                    float sigma12 = out4 * inv_window - mu1 * mu2;

                    float A = mu1_sq + mu2_sq + C1;
                    float B = sigma1_sq + sigma2_sq + C2;
                    float C_ = 2.f * mu1 * mu2 + C1;
                    float D_ = 2.f * sigma12 + C2;

                    float ssim_val = (C_ * D_) / (A * B);

                    int global_idx = bIdx * CH * num_pix + c * num_pix + pix_id;

                    ssim_sum += ssim_val;
                    if (cs_map) {
                        const float c2_cs = C2 * 0.25f;
                        cs_sum += (2.f * sigma12 + c2_cs) / (sigma1_sq + sigma2_sq + c2_cs);
                    }

                    if (dm_dmu1) {
                        float d_m_dmu1 = ((mu2 * 2.f * D_) / (A * B) - (mu2 * 2.f * C_) / (A * B) - (mu1 * 2.f * C_ * D_) / (A * A * B) + (mu1 * 2.f * C_ * D_) / (A * B * B));
                        float d_m_dsigma1_sq = (-C_ * D_) / (A * B * B);
                        float d_m_dsigma12 = (2.f * C_) / (A * B);

                        dm_dmu1[global_idx] = static_cast<__half>(d_m_dmu1 * derivative_weight);
                        dm_dsigma1_sq[global_idx] = static_cast<__half>(d_m_dsigma1_sq * derivative_weight);
                        dm_dsigma12[global_idx] = static_cast<__half>(d_m_dsigma12 * derivative_weight);
                    }
                }
            }
        }

        if (pix_x < W && pix_y < H) {
            const float inv_c = 1.0f / static_cast<float>(CH);
            if (ssim_map) {
                ssim_map[bIdx * num_pix + pix_id] = center_weight > 0.0f ? ssim_sum * inv_c : 1.0f;
            }
            if (cs_map) {
                cs_map[bIdx * num_pix + pix_id] = center_weight > 0.0f ? cs_sum * inv_c : 1.0f;
            }
        }
    }

    template <typename TargetT, typename MaskT>
    __global__ void maskedDecoupledFusedL1SSIMForwardCUDA(
        int H,
        int W,
        int CH,
        float C1,
        float C2,
        float ssim_weight,
        FloatImageView corrected_img,
        FloatImageView raw_img,
        const TargetT* __restrict__ gt_img,
        const MaskT* __restrict__ mask,
        __half* __restrict__ app_dm_dmu1,
        __half* __restrict__ raw_dm_dmu1,
        __half* __restrict__ raw_dm_dsigma1_sq,
        __half* __restrict__ raw_dm_dsigma12,
        float* __restrict__ ssim_map,
        float* __restrict__ cs_map) {

        auto block = cg::this_thread_block();
        const int bIdx = block.group_index().z;
        const int pix_y = block.group_index().y * BLOCK_Y + block.thread_index().y;
        const int pix_x = block.group_index().x * BLOCK_X + block.thread_index().x;
        const int pix_id = pix_y * W + pix_x;
        const int num_pix = H * W;

        __shared__ float sTile[SHARED_Y][SHARED_X][3];
        // [0]=corrected, [1]=raw, [2]=raw^2, [3]=gt, [4]=gt^2, [5]=raw*gt
        __shared__ float xconv[CONV_Y][CONV_X][6];

        __shared__ float mask_tile[SHARED_Y][SHARED_X];
        bool full_support;
        const float inv_window = load_mask_window(mask, H, W, mask_tile, xconv, full_support);
        const float center_weight = mask_tile[threadIdx.y + HALO][threadIdx.x + HALO];
        const float derivative_weight = center_weight * inv_window;
        // Ignored centers contribute no loss or partials, even near a kept tile.
        if (!__syncthreads_or(pix_x < W && pix_y < H && center_weight != 0.0f)) {
            if (pix_x < W && pix_y < H) {
                for (int c = 0; c < CH; ++c) {
                    const int index = bIdx * CH * num_pix + c * num_pix + pix_id;
                    if (app_dm_dmu1)
                        app_dm_dmu1[index] = __float2half(0.0f);
                    if (raw_dm_dmu1)
                        raw_dm_dmu1[index] = __float2half(0.0f);
                    if (raw_dm_dsigma1_sq)
                        raw_dm_dsigma1_sq[index] = __float2half(0.0f);
                    if (raw_dm_dsigma12)
                        raw_dm_dsigma12[index] = __float2half(0.0f);
                }
                if (ssim_map)
                    ssim_map[bIdx * num_pix + pix_id] = 1.0f;
                if (cs_map)
                    cs_map[bIdx * num_pix + pix_id] = 1.0f;
            }
            return;
        }

        float ssim_sum = 0.0f;
        float cs_sum = 0.0f;
        for (int c = 0; c < CH; ++c) {
            {
                const int tileSize = SHARED_Y * SHARED_X;
                const int threads = BLOCK_X * BLOCK_Y;
                const int steps = (tileSize + threads - 1) / threads;
                const int tileStartY = block.group_index().y * BLOCK_Y;
                const int tileStartX = block.group_index().x * BLOCK_X;

                for (int s = 0; s < steps; ++s) {
                    int tid = s * threads + block.thread_rank();
                    if (tid < tileSize) {
                        int local_y = tid / SHARED_X;
                        int local_x = tid % SHARED_X;
                        int gy = tileStartY + local_y - HALO;
                        int gx = tileStartX + local_x - HALO;

                        sTile[local_y][local_x][0] = get_pix_value(corrected_img, bIdx, c, gy, gx, CH, H, W);
                        sTile[local_y][local_x][1] = get_pix_value(raw_img, bIdx, c, gy, gx, CH, H, W);
                        sTile[local_y][local_x][2] = get_pix_value(gt_img, bIdx, c, gy, gx, CH, H, W);
                    }
                }
            }
            block.sync();

            {
                int ly = threadIdx.y;
                int lx = threadIdx.x + HALO;

                float sum_corrected = 0.f;
                float sum_raw = 0.f;
                float sum_raw_sq = 0.f;
                float sum_gt = 0.f;
                float sum_gt_sq = 0.f;
                float sum_raw_gt = 0.f;

#pragma unroll
                for (int d = 1; d <= HALO; ++d) {
                    const float w = cGauss[HALO - d];

                    const float corrected_left = sTile[ly][lx - d][0];
                    const float corrected_right = sTile[ly][lx + d][0];
                    const float raw_left = sTile[ly][lx - d][1];
                    const float raw_right = sTile[ly][lx + d][1];
                    const float gt_left = sTile[ly][lx - d][2];
                    const float gt_right = sTile[ly][lx + d][2];
                    const float ml = mask_tile[ly][lx - d] * w;
                    const float mr = mask_tile[ly][lx + d] * w;

                    sum_corrected += corrected_left * ml + corrected_right * mr;
                    sum_raw += raw_left * ml + raw_right * mr;
                    sum_raw_sq += (raw_left * raw_left) * ml + (raw_right * raw_right) * mr;
                    sum_gt += gt_left * ml + gt_right * mr;
                    sum_gt_sq += (gt_left * gt_left) * ml + (gt_right * gt_right) * mr;
                    sum_raw_gt += (raw_left * gt_left) * ml + (raw_right * gt_right) * mr;
                }

                {
                    const float corrected_center = sTile[ly][lx][0];
                    const float raw_center = sTile[ly][lx][1];
                    const float gt_center = sTile[ly][lx][2];
                    const float wc = cGauss[HALO] * mask_tile[ly][lx];

                    sum_corrected += corrected_center * wc;
                    sum_raw += raw_center * wc;
                    sum_raw_sq += (raw_center * raw_center) * wc;
                    sum_gt += gt_center * wc;
                    sum_gt_sq += (gt_center * gt_center) * wc;
                    sum_raw_gt += (raw_center * gt_center) * wc;
                }

                xconv[ly][threadIdx.x][0] = sum_corrected;
                xconv[ly][threadIdx.x][1] = sum_raw;
                xconv[ly][threadIdx.x][2] = sum_raw_sq;
                xconv[ly][threadIdx.x][3] = sum_gt;
                xconv[ly][threadIdx.x][4] = sum_gt_sq;
                xconv[ly][threadIdx.x][5] = sum_raw_gt;

                const int ly2 = ly + BLOCK_Y;
                if (ly2 < CONV_Y) {
                    sum_corrected = 0.f;
                    sum_raw = 0.f;
                    sum_raw_sq = 0.f;
                    sum_gt = 0.f;
                    sum_gt_sq = 0.f;
                    sum_raw_gt = 0.f;

#pragma unroll
                    for (int d = 1; d <= HALO; ++d) {
                        const float w = cGauss[HALO - d];

                        const float corrected_left = sTile[ly2][lx - d][0];
                        const float corrected_right = sTile[ly2][lx + d][0];
                        const float raw_left = sTile[ly2][lx - d][1];
                        const float raw_right = sTile[ly2][lx + d][1];
                        const float gt_left = sTile[ly2][lx - d][2];
                        const float gt_right = sTile[ly2][lx + d][2];
                        const float ml = mask_tile[ly2][lx - d] * w;
                        const float mr = mask_tile[ly2][lx + d] * w;

                        sum_corrected += corrected_left * ml + corrected_right * mr;
                        sum_raw += raw_left * ml + raw_right * mr;
                        sum_raw_sq += (raw_left * raw_left) * ml + (raw_right * raw_right) * mr;
                        sum_gt += gt_left * ml + gt_right * mr;
                        sum_gt_sq += (gt_left * gt_left) * ml + (gt_right * gt_right) * mr;
                        sum_raw_gt += (raw_left * gt_left) * ml + (raw_right * gt_right) * mr;
                    }

                    {
                        const float corrected_center = sTile[ly2][lx][0];
                        const float raw_center = sTile[ly2][lx][1];
                        const float gt_center = sTile[ly2][lx][2];
                        const float wc = cGauss[HALO] * mask_tile[ly2][lx];

                        sum_corrected += corrected_center * wc;
                        sum_raw += raw_center * wc;
                        sum_raw_sq += (raw_center * raw_center) * wc;
                        sum_gt += gt_center * wc;
                        sum_gt_sq += (gt_center * gt_center) * wc;
                        sum_raw_gt += (raw_center * gt_center) * wc;
                    }

                    xconv[ly2][threadIdx.x][0] = sum_corrected;
                    xconv[ly2][threadIdx.x][1] = sum_raw;
                    xconv[ly2][threadIdx.x][2] = sum_raw_sq;
                    xconv[ly2][threadIdx.x][3] = sum_gt;
                    xconv[ly2][threadIdx.x][4] = sum_gt_sq;
                    xconv[ly2][threadIdx.x][5] = sum_raw_gt;
                }
            }
            block.sync();

            {
                int ly = threadIdx.y + HALO;
                int lx = threadIdx.x;

                float corrected_conv = 0.f;
                float raw_conv = 0.f;
                float raw_sq_conv = 0.f;
                float gt_conv = 0.f;
                float gt_sq_conv = 0.f;
                float raw_gt_conv = 0.f;

#pragma unroll
                for (int d = 1; d <= HALO; ++d) {
                    const float w = cGauss[HALO - d];
                    float* top = xconv[ly - d][lx];
                    float* bot = xconv[ly + d][lx];

                    corrected_conv += (top[0] + bot[0]) * w;
                    raw_conv += (top[1] + bot[1]) * w;
                    raw_sq_conv += (top[2] + bot[2]) * w;
                    gt_conv += (top[3] + bot[3]) * w;
                    gt_sq_conv += (top[4] + bot[4]) * w;
                    raw_gt_conv += (top[5] + bot[5]) * w;
                }

                {
                    const float wc = cGauss[HALO];
                    float* ctr = xconv[ly][lx];
                    corrected_conv += ctr[0] * wc;
                    raw_conv += ctr[1] * wc;
                    raw_sq_conv += ctr[2] * wc;
                    gt_conv += ctr[3] * wc;
                    gt_sq_conv += ctr[4] * wc;
                    raw_gt_conv += ctr[5] * wc;
                }

                if (pix_x < W && pix_y < H) {
                    const float mu_corrected = corrected_conv * inv_window;
                    const float mu_raw = raw_conv * inv_window;
                    const float mu_gt = gt_conv * inv_window;

                    const float mu_corrected_sq = mu_corrected * mu_corrected;
                    const float mu_raw_sq = mu_raw * mu_raw;
                    const float mu_gt_sq = mu_gt * mu_gt;

                    const float sigma_raw_sq = raw_sq_conv * inv_window - mu_raw_sq;
                    const float sigma_gt_sq = gt_sq_conv * inv_window - mu_gt_sq;
                    const float sigma12 = raw_gt_conv * inv_window - mu_raw * mu_gt;

                    const float A_app = mu_corrected_sq + mu_gt_sq + C1;
                    const float C_app = 2.f * mu_corrected * mu_gt + C1;
                    const float luminance = C_app / A_app;

                    const float B_raw = sigma_raw_sq + sigma_gt_sq + C2;
                    const float D_raw = 2.f * sigma12 + C2;
                    const float contrast_structure = D_raw / B_raw;

                    const int global_idx = bIdx * CH * num_pix + c * num_pix + pix_id;
                    const float ssim_val = luminance * contrast_structure;
                    ssim_sum += ssim_val;
                    if (cs_map) {
                        const float c2_cs = C2 * 0.25f;
                        cs_sum += (2.f * sigma12 + c2_cs) / (sigma_raw_sq + sigma_gt_sq + c2_cs);
                    }

                    if (app_dm_dmu1) {
                        const float dl_dmu1 =
                            2.f * (mu_gt * A_app - mu_corrected * C_app) / (A_app * A_app);
                        app_dm_dmu1[global_idx] = static_cast<__half>(contrast_structure * dl_dmu1 * derivative_weight);

                        const float ds1sq = ssim_weight * (-(luminance * D_raw) / (B_raw * B_raw));
                        const float ds12 = ssim_weight * ((2.f * luminance) / B_raw);
                        raw_dm_dsigma1_sq[global_idx] = static_cast<__half>(ds1sq * derivative_weight);
                        raw_dm_dsigma12[global_idx] = static_cast<__half>(ds12 * derivative_weight);
                        // center / mass < 16 can overflow the raw mean partial
                        // in half even for raw RGB = 3. Remove that amplification
                        // with an exact power of two; backward restores it in float.
                        raw_dm_dmu1[global_idx] =
                            static_cast<__half>((ds1sq * (-2.f * mu_raw) + ds12 * (-mu_gt)) * (derivative_weight * (1.0f / 16.0f)));
                    }
                }
            }
        }

        if (pix_x < W && pix_y < H) {
            const float inv_c = 1.0f / static_cast<float>(CH);
            if (ssim_map) {
                ssim_map[bIdx * num_pix + pix_id] = center_weight > 0.0f ? ssim_sum * inv_c : 1.0f;
            }
            if (cs_map) {
                cs_map[bIdx * num_pix + pix_id] = center_weight > 0.0f ? cs_sum * inv_c : 1.0f;
            }
        }
    }

    // Masked Fused L1+SSIM Backward Kernel.
    // HasSigmaPartials=false: appearance branch skips unused sigma partials.
    template <typename TargetT, typename MaskT, bool HasSigmaPartials = true, bool Accumulate = false, bool ScaledMeanPartial = false>
    __global__ void maskedFusedL1SSIMBackwardCUDA(
        float ssim_weight,
        float inv_mask_sum, // 1.0 / mask_sum for normalization
        int H,
        int W,
        int CH,
        float C1,
        float C2,
        FloatImageView img1,
        const TargetT* __restrict__ img2,
        const MaskT* __restrict__ mask,
        float* __restrict__ dL_dimg1,
        const __half* __restrict__ dm_dmu1,
        const __half* __restrict__ dm_dsigma1_sq,
        const __half* __restrict__ dm_dsigma12) {

        auto block = cg::this_thread_block();
        const int pix_y = block.group_index().y * BLOCK_Y + block.thread_index().y;
        const int pix_x = block.group_index().x * BLOCK_X + block.thread_index().x;
        const int pix_id = pix_y * W + pix_x;
        const int num_pix = H * W;
        const int bIdx = block.group_index().z;

        const float l1_weight = 1.0f - ssim_weight;

        // Get mask value
        float mask_val = 0.0f;
        if (pix_x < W && pix_y < H) {
            mask_val = mask_value(mask, pix_y * W + pix_x);
        }

        // No sample gradient can cross into an ignored output tile.
        if (!__syncthreads_or(mask_val != 0.0f)) {
            if constexpr (!Accumulate) {
                if (pix_x < W && pix_y < H)
                    for (int c = 0; c < CH; ++c)
                        dL_dimg1[bIdx * CH * num_pix + c * num_pix + pix_id] = 0.0f;
            }
            return;
        }

        constexpr int Planes = HasSigmaPartials ? 3 : 1;
        __shared__ float sData[SHARED_Y][SHARED_X][Planes];
        __shared__ float sScratch[CONV_Y][CONV_X][Planes];

        for (int c = 0; c < CH; ++c) {
            float p1 = 0.f, p2 = 0.f;
            if (pix_x < W && pix_y < H) {
                p1 = get_pix_value(img1, bIdx, c, pix_y, pix_x, CH, H, W);
                p2 = get_pix_value(img2, bIdx, c, pix_y, pix_x, CH, H, W);
            }

            // 1) Load SSIM derivatives (weighted by mask and inv_mask_sum)
            {
                const int start_y = block.group_index().y * BLOCK_Y;
                const int start_x = block.group_index().x * BLOCK_X;

                int tid = threadIdx.y * blockDim.x + threadIdx.x;
                int warp_id = tid / 32;
                int lane_id = tid % 32;
                int totalThreads = BLOCK_X * BLOCK_Y;
                int num_warps = (totalThreads + 31) / 32;

                for (int row = warp_id; row < SHARED_Y; row += num_warps) {
                    int gy = start_y + row - HALO;
                    for (int col = lane_id; col < SHARED_X; col += 32) {
                        int gx = start_x + col - HALO;

                        // Forward partials include center weight / window mass.
                        const float chain = inv_mask_sum;

                        float vmu = get_pix_value(dm_dmu1, bIdx, c, gy, gx, CH, H, W);
                        if constexpr (ScaledMeanPartial)
                            vmu *= 16.0f;
                        sData[row][col][0] = -ssim_weight * vmu * chain;
                        if constexpr (HasSigmaPartials) {
                            const float vs1 = get_pix_value(dm_dsigma1_sq, bIdx, c, gy, gx, CH, H, W);
                            const float vs12 = get_pix_value(dm_dsigma12, bIdx, c, gy, gx, CH, H, W);
                            sData[row][col][1] = -ssim_weight * vs1 * chain;
                            sData[row][col][2] = -ssim_weight * vs12 * chain;
                        }
                    }
                }
            }
            block.sync();

            // 2) Horizontal pass
            {
                int ly = threadIdx.y;
                int lx = threadIdx.x + HALO;

                for (int pass = 0; pass < 2; ++pass) {
                    int yy = ly + pass * BLOCK_Y;
                    if (yy < CONV_Y) {
                        float accum[Planes] = {};
#pragma unroll
                        for (int d = 1; d <= HALO; ++d)
#pragma unroll
                            for (int k = 0; k < Planes; ++k)
                                accum[k] += (sData[yy][lx - d][k] + sData[yy][lx + d][k]) * cGauss[HALO - d];
#pragma unroll
                        for (int k = 0; k < Planes; ++k)
                            sScratch[yy][threadIdx.x][k] = accum[k] + sData[yy][lx][k] * cGauss[HALO];
                    }
                }
            }
            block.sync();

            // 3) Vertical pass + L1 gradient
            if (pix_x < W && pix_y < H) {
                int ly = threadIdx.y + HALO;
                int lx = threadIdx.x;

                float sum[Planes] = {};
#pragma unroll
                for (int d = 1; d <= HALO; ++d)
#pragma unroll
                    for (int k = 0; k < Planes; ++k)
                        sum[k] += (sScratch[ly - d][lx][k] + sScratch[ly + d][lx][k]) * cGauss[HALO - d];
#pragma unroll
                for (int k = 0; k < Planes; ++k)
                    sum[k] += sScratch[ly][lx][k] * cGauss[HALO];

                float ssim_sum = sum[0];
                if constexpr (HasSigmaPartials)
                    ssim_sum = sum[0] + (2.f * p1) * sum[1] + p2 * sum[2];
                const float grad_ssim = mask_val * ssim_sum;

                // L1 gradient with mask
                float sign_grad = (p1 == p2) ? 0.0f : copysignf(1.0f, p1 - p2);
                float grad_l1 = l1_weight * sign_grad * mask_val * inv_mask_sum;

                int out_idx = bIdx * CH * num_pix + c * num_pix + pix_id;
                if constexpr (Accumulate)
                    dL_dimg1[out_idx] += grad_ssim + grad_l1;
                else
                    dL_dimg1[out_idx] = grad_ssim + grad_l1;
            }
            block.sync();
        }
    }

    template <typename TargetT>
    __global__ void decoupledFusedL1SSIMForwardCUDA(
        int H,
        int W,
        int CH,
        float C1,
        float C2,
        float ssim_weight,
        FloatImageView corrected_img,
        FloatImageView raw_img,
        const TargetT* __restrict__ gt_img,
        __half* __restrict__ app_dm_dmu1,
        __half* __restrict__ raw_dm_dmu1,
        __half* __restrict__ raw_dm_dsigma1_sq,
        __half* __restrict__ raw_dm_dsigma12,
        float* __restrict__ ssim_map,
        float* __restrict__ cs_map) {

        auto block = cg::this_thread_block();
        const int bIdx = block.group_index().z;
        const int pix_y = block.group_index().y * BLOCK_Y + block.thread_index().y;
        const int pix_x = block.group_index().x * BLOCK_X + block.thread_index().x;
        const int pix_id = pix_y * W + pix_x;
        const int num_pix = H * W;

        __shared__ float sTile[SHARED_Y][SHARED_X][3];
        // [0]=corrected, [1]=raw, [2]=raw^2, [3]=gt, [4]=gt^2, [5]=raw*gt
        __shared__ float xconv[CONV_Y][CONV_X][6];

        float ssim_sum = 0.0f;
        float cs_sum = 0.0f;
        for (int c = 0; c < CH; ++c) {
            {
                const int tileSize = SHARED_Y * SHARED_X;
                const int threads = BLOCK_X * BLOCK_Y;
                const int steps = (tileSize + threads - 1) / threads;
                const int tileStartY = block.group_index().y * BLOCK_Y;
                const int tileStartX = block.group_index().x * BLOCK_X;

                for (int s = 0; s < steps; ++s) {
                    int tid = s * threads + block.thread_rank();
                    if (tid < tileSize) {
                        int local_y = tid / SHARED_X;
                        int local_x = tid % SHARED_X;
                        int gy = tileStartY + local_y - HALO;
                        int gx = tileStartX + local_x - HALO;

                        sTile[local_y][local_x][0] = get_pix_value(corrected_img, bIdx, c, gy, gx, CH, H, W);
                        sTile[local_y][local_x][1] = get_pix_value(raw_img, bIdx, c, gy, gx, CH, H, W);
                        sTile[local_y][local_x][2] = get_pix_value(gt_img, bIdx, c, gy, gx, CH, H, W);
                    }
                }
            }
            block.sync();

            {
                int ly = threadIdx.y;
                int lx = threadIdx.x + HALO;

                float sum_corrected = 0.f;
                float sum_raw = 0.f;
                float sum_raw_sq = 0.f;
                float sum_gt = 0.f;
                float sum_gt_sq = 0.f;
                float sum_raw_gt = 0.f;

#pragma unroll
                for (int d = 1; d <= HALO; ++d) {
                    const float w = cGauss[HALO - d];

                    const float corrected_left = sTile[ly][lx - d][0];
                    const float corrected_right = sTile[ly][lx + d][0];
                    const float raw_left = sTile[ly][lx - d][1];
                    const float raw_right = sTile[ly][lx + d][1];
                    const float gt_left = sTile[ly][lx - d][2];
                    const float gt_right = sTile[ly][lx + d][2];

                    sum_corrected += (corrected_left + corrected_right) * w;
                    sum_raw += (raw_left + raw_right) * w;
                    sum_raw_sq += ((raw_left * raw_left) + (raw_right * raw_right)) * w;
                    sum_gt += (gt_left + gt_right) * w;
                    sum_gt_sq += ((gt_left * gt_left) + (gt_right * gt_right)) * w;
                    sum_raw_gt += ((raw_left * gt_left) + (raw_right * gt_right)) * w;
                }

                {
                    const float corrected_center = sTile[ly][lx][0];
                    const float raw_center = sTile[ly][lx][1];
                    const float gt_center = sTile[ly][lx][2];
                    const float wc = cGauss[HALO];

                    sum_corrected += corrected_center * wc;
                    sum_raw += raw_center * wc;
                    sum_raw_sq += (raw_center * raw_center) * wc;
                    sum_gt += gt_center * wc;
                    sum_gt_sq += (gt_center * gt_center) * wc;
                    sum_raw_gt += (raw_center * gt_center) * wc;
                }

                xconv[ly][threadIdx.x][0] = sum_corrected;
                xconv[ly][threadIdx.x][1] = sum_raw;
                xconv[ly][threadIdx.x][2] = sum_raw_sq;
                xconv[ly][threadIdx.x][3] = sum_gt;
                xconv[ly][threadIdx.x][4] = sum_gt_sq;
                xconv[ly][threadIdx.x][5] = sum_raw_gt;

                const int ly2 = ly + BLOCK_Y;
                if (ly2 < CONV_Y) {
                    sum_corrected = 0.f;
                    sum_raw = 0.f;
                    sum_raw_sq = 0.f;
                    sum_gt = 0.f;
                    sum_gt_sq = 0.f;
                    sum_raw_gt = 0.f;

#pragma unroll
                    for (int d = 1; d <= HALO; ++d) {
                        const float w = cGauss[HALO - d];

                        const float corrected_left = sTile[ly2][lx - d][0];
                        const float corrected_right = sTile[ly2][lx + d][0];
                        const float raw_left = sTile[ly2][lx - d][1];
                        const float raw_right = sTile[ly2][lx + d][1];
                        const float gt_left = sTile[ly2][lx - d][2];
                        const float gt_right = sTile[ly2][lx + d][2];

                        sum_corrected += (corrected_left + corrected_right) * w;
                        sum_raw += (raw_left + raw_right) * w;
                        sum_raw_sq += ((raw_left * raw_left) + (raw_right * raw_right)) * w;
                        sum_gt += (gt_left + gt_right) * w;
                        sum_gt_sq += ((gt_left * gt_left) + (gt_right * gt_right)) * w;
                        sum_raw_gt += ((raw_left * gt_left) + (raw_right * gt_right)) * w;
                    }

                    {
                        const float corrected_center = sTile[ly2][lx][0];
                        const float raw_center = sTile[ly2][lx][1];
                        const float gt_center = sTile[ly2][lx][2];
                        const float wc = cGauss[HALO];

                        sum_corrected += corrected_center * wc;
                        sum_raw += raw_center * wc;
                        sum_raw_sq += (raw_center * raw_center) * wc;
                        sum_gt += gt_center * wc;
                        sum_gt_sq += (gt_center * gt_center) * wc;
                        sum_raw_gt += (raw_center * gt_center) * wc;
                    }

                    xconv[ly2][threadIdx.x][0] = sum_corrected;
                    xconv[ly2][threadIdx.x][1] = sum_raw;
                    xconv[ly2][threadIdx.x][2] = sum_raw_sq;
                    xconv[ly2][threadIdx.x][3] = sum_gt;
                    xconv[ly2][threadIdx.x][4] = sum_gt_sq;
                    xconv[ly2][threadIdx.x][5] = sum_raw_gt;
                }
            }
            block.sync();

            {
                int ly = threadIdx.y + HALO;
                int lx = threadIdx.x;

                float corrected_conv = 0.f;
                float raw_conv = 0.f;
                float raw_sq_conv = 0.f;
                float gt_conv = 0.f;
                float gt_sq_conv = 0.f;
                float raw_gt_conv = 0.f;

#pragma unroll
                for (int d = 1; d <= HALO; ++d) {
                    const float w = cGauss[HALO - d];
                    float* top = xconv[ly - d][lx];
                    float* bot = xconv[ly + d][lx];

                    corrected_conv += (top[0] + bot[0]) * w;
                    raw_conv += (top[1] + bot[1]) * w;
                    raw_sq_conv += (top[2] + bot[2]) * w;
                    gt_conv += (top[3] + bot[3]) * w;
                    gt_sq_conv += (top[4] + bot[4]) * w;
                    raw_gt_conv += (top[5] + bot[5]) * w;
                }

                {
                    const float wc = cGauss[HALO];
                    float* ctr = xconv[ly][lx];
                    corrected_conv += ctr[0] * wc;
                    raw_conv += ctr[1] * wc;
                    raw_sq_conv += ctr[2] * wc;
                    gt_conv += ctr[3] * wc;
                    gt_sq_conv += ctr[4] * wc;
                    raw_gt_conv += ctr[5] * wc;
                }

                if (pix_x < W && pix_y < H) {
                    const float mu_corrected = corrected_conv;
                    const float mu_raw = raw_conv;
                    const float mu_gt = gt_conv;

                    const float mu_corrected_sq = mu_corrected * mu_corrected;
                    const float mu_raw_sq = mu_raw * mu_raw;
                    const float mu_gt_sq = mu_gt * mu_gt;

                    const float sigma_raw_sq = raw_sq_conv - mu_raw_sq;
                    const float sigma_gt_sq = gt_sq_conv - mu_gt_sq;
                    const float sigma12 = raw_gt_conv - mu_raw * mu_gt;

                    const float A_app = mu_corrected_sq + mu_gt_sq + C1;
                    const float C_app = 2.f * mu_corrected * mu_gt + C1;
                    const float luminance = C_app / A_app;

                    const float B_raw = sigma_raw_sq + sigma_gt_sq + C2;
                    const float D_raw = 2.f * sigma12 + C2;
                    const float contrast_structure = D_raw / B_raw;

                    const int global_idx = bIdx * CH * num_pix + c * num_pix + pix_id;
                    const float ssim_val = luminance * contrast_structure;
                    ssim_sum += ssim_val;
                    if (cs_map) {
                        const float c2_cs = C2 * 0.25f;
                        cs_sum += (2.f * sigma12 + c2_cs) / (sigma_raw_sq + sigma_gt_sq + c2_cs);
                    }

                    if (app_dm_dmu1) {
                        const float dl_dmu1 =
                            2.f * (mu_gt * A_app - mu_corrected * C_app) / (A_app * A_app);
                        app_dm_dmu1[global_idx] = static_cast<__half>(contrast_structure * dl_dmu1);

                        const float ds1sq = ssim_weight * (-(luminance * D_raw) / (B_raw * B_raw));
                        const float ds12 = ssim_weight * ((2.f * luminance) / B_raw);
                        raw_dm_dsigma1_sq[global_idx] = static_cast<__half>(ds1sq);
                        raw_dm_dsigma12[global_idx] = static_cast<__half>(ds12);
                        raw_dm_dmu1[global_idx] =
                            static_cast<__half>(ds1sq * (-2.f * mu_raw) + ds12 * (-mu_gt));
                    }
                }
            }
        }

        if (pix_x < W && pix_y < H) {
            const float inv_c = 1.0f / static_cast<float>(CH);
            if (ssim_map) {
                ssim_map[bIdx * num_pix + pix_id] = ssim_sum * inv_c;
            }
            if (cs_map) {
                cs_map[bIdx * num_pix + pix_id] = cs_sum * inv_c;
            }
        }
    }

    // Evaluation needs only the map: normalized masked moments, without backward
    // partials or contrast buffers. Keep the unmasked kernels independent.
    template <typename TargetT, typename MaskT>
    __global__ void maskedSSIMMapCUDA(
        int H, int W, int CH, FloatImageView pred,
        const TargetT* __restrict__ target, const MaskT* __restrict__ mask,
        float* __restrict__ map) {
        const auto block = cg::this_thread_block();
        const int start_y = block.group_index().y * BLOCK_Y;
        const int start_x = block.group_index().x * BLOCK_X;
        const int py = start_y + threadIdx.y, px = start_x + threadIdx.x;
        const int b = block.group_index().z;
        __shared__ float samples[SHARED_Y][SHARED_X][2];
        __shared__ float weights[SHARED_Y][SHARED_X];
        __shared__ float horizontal[CONV_Y][CONV_X][5];
        bool all_one = true;
        for (int i = block.thread_rank(); i < SHARED_Y * SHARED_X; i += BLOCK_X * BLOCK_Y) {
            const int y = i / SHARED_X, x = i % SHARED_X;
            const int gy = start_y + y - HALO, gx = start_x + x - HALO;
            // Byte masks represent binary support, as in the training loss.
            const float value = gx >= 0 && gx < W && gy >= 0 && gy < H
                                    ? mask_value(mask, gy * W + gx)
                                    : 1.0f;
            weights[y][x] = value;
            all_one = all_one && value == 1.0f;
        }
        const bool full_support = __syncthreads_and(all_one);
        const bool kept = px < W && py < H && weights[threadIdx.y + HALO][threadIdx.x + HALO] > 0.0f;
        if (!__syncthreads_or(kept)) {
            if (px < W && py < H)
                for (int c = 0; c < CH; ++c)
                    map[(b * CH + c) * H * W + py * W + px] = 1.0f;
            return;
        }
        float inv_mass = 1.0f;
        if (!full_support) {
            const int x = threadIdx.x + HALO;
            for (int y = threadIdx.y; y < CONV_Y; y += BLOCK_Y) {
                float mass = weights[y][x] * cGauss[HALO];
#pragma unroll
                for (int d = 1; d <= HALO; ++d)
                    mass += (weights[y][x - d] + weights[y][x + d]) * cGauss[HALO - d];
                horizontal[y][threadIdx.x][0] = mass;
            }
            block.sync();
            const int y = threadIdx.y + HALO;
            float mass = horizontal[y][threadIdx.x][0] * cGauss[HALO];
#pragma unroll
            for (int d = 1; d <= HALO; ++d)
                mass += (horizontal[y - d][threadIdx.x][0] + horizontal[y + d][threadIdx.x][0]) * cGauss[HALO - d];
            // Tiny support is neutral, including when subnormals are retained.
            inv_mass = mass >= 1.0e-30f ? 1.0f / mass : 0.0f;
            block.sync();
        }
        for (int c = 0; c < CH; ++c) {
            for (int i = block.thread_rank(); i < SHARED_Y * SHARED_X; i += BLOCK_X * BLOCK_Y) {
                const int y = i / SHARED_X, x = i % SHARED_X;
                const int gy = start_y + y - HALO, gx = start_x + x - HALO;
                const bool supported = weights[y][x] > 0.0f;
                samples[y][x][0] = supported ? get_pix_value(pred, b, c, gy, gx, CH, H, W) : 0.0f;
                samples[y][x][1] = supported ? get_pix_value(target, b, c, gy, gx, CH, H, W) : 0.0f;
            }
            block.sync();
            const int x = threadIdx.x + HALO;
            for (int y = threadIdx.y; y < CONV_Y; y += BLOCK_Y) {
                float sx = 0, sxx = 0, sy = 0, syy = 0, sxy = 0;
#pragma unroll
                for (int d = 1; d <= HALO; ++d) {
                    const float w = cGauss[HALO - d];
                    const float xl = samples[y][x - d][0], xr = samples[y][x + d][0];
                    const float yl = samples[y][x - d][1], yr = samples[y][x + d][1];
                    if (full_support) {
                        sx = __fmaf_rn(xl + xr, w, sx);
                        sxx = __fmaf_rn(xl * xl + xr * xr, w, sxx);
                        sy = __fmaf_rn(yl + yr, w, sy);
                        syy = __fmaf_rn(yl * yl + yr * yr, w, syy);
                        sxy = __fmaf_rn(xl * yl + xr * yr, w, sxy);
                    } else {
                        const float ml = weights[y][x - d] * w, mr = weights[y][x + d] * w;
                        sx += xl * ml + xr * mr;
                        sxx += xl * xl * ml + xr * xr * mr;
                        sy += yl * ml + yr * mr;
                        syy += yl * yl * ml + yr * yr * mr;
                        sxy += xl * yl * ml + xr * yr * mr;
                    }
                }
                const float cx = samples[y][x][0], cy = samples[y][x][1];
                const float wc = full_support ? cGauss[HALO] : cGauss[HALO] * weights[y][x];
                horizontal[y][threadIdx.x][0] = sx + cx * wc;
                horizontal[y][threadIdx.x][1] = sxx + cx * cx * wc;
                horizontal[y][threadIdx.x][2] = sy + cy * wc;
                horizontal[y][threadIdx.x][3] = syy + cy * cy * wc;
                horizontal[y][threadIdx.x][4] = sxy + cx * cy * wc;
            }
            block.sync();
            const int y = threadIdx.y + HALO;
            float moments[5] = {};
#pragma unroll
            for (int d = 1; d <= HALO; ++d)
#pragma unroll
                for (int k = 0; k < 5; ++k)
                    moments[k] += (horizontal[y - d][threadIdx.x][k] + horizontal[y + d][threadIdx.x][k]) * cGauss[HALO - d];
#pragma unroll
            for (int k = 0; k < 5; ++k)
                moments[k] += horizontal[y][threadIdx.x][k] * cGauss[HALO];
            // Preserve the unmasked kernel's FMA rounding with full support.
            if (!full_support) {
#pragma unroll
                for (int k = 0; k < 5; ++k)
                    moments[k] *= inv_mass;
            }
            if (px < W && py < H) {
                const float mx = moments[0], my = moments[2];
                const float xx = mx * mx, yy = my * my;
                const float vx = moments[1] - xx, vy = moments[3] - yy;
                const float xy = moments[4] - mx * my;
                constexpr float C1 = 0.01f * 0.01f, C2 = 0.03f * 0.03f;
                const float A = xx + yy + C1, B = vx + vy + C2;
                const float C = __fmaf_rn(2.0f * mx, my, C1), D = 2.0f * xy + C2;
                map[(b * CH + c) * H * W + py * W + px] = kept ? (C * D) / (A * B) : 1.0f;
            }
            block.sync();
        }
    }

    template <typename Fn>
    void dispatch_target_ptr(const lfs::core::Tensor& target, Fn&& fn) {
        if (target.dtype() == lfs::core::DataType::UInt8) {
            fn(target.ptr<uint8_t>());
        } else {
            fn(target.ptr<float>());
        }
    }

    template <typename Fn>
    void dispatch_mask_ptr(const lfs::core::Tensor& mask, Fn&& fn) {
        if (mask.dtype() == lfs::core::DataType::UInt8 || mask.dtype() == lfs::core::DataType::Bool) {
            fn(mask.ptr<uint8_t>());
        } else {
            fn(mask.ptr<float>());
        }
    }

} // anonymous namespace

// LibTorch-Free API
namespace lfs::training::kernels {

    namespace {
        void validate_ssim_context(const SSIMContext& ctx) {
            validate_loss_context_images(ctx.img1, ctx.img2, ctx.original_h, ctx.original_w);
            const auto stream = lfs::core::getCurrentCUDAStream();
            const auto validate_derivative = [&](const lfs::core::Tensor& tensor, const std::string_view name) {
                LFS_ASSERT_MSG(tensor.is_valid() && tensor.device() == lfs::core::Device::CUDA &&
                                   tensor.dtype() == lfs::core::DataType::Float16,
                               lfs::core::detail::format_cuda_safe(
                                   "{} must be a Float16 CUDA tensor matching {} (shape={})",
                                   name, ctx.img1.shape().str(), tensor.is_valid() ? tensor.shape().str() : "<invalid>"));
                (void)tensor.data_ptr();
                LFS_ASSERT_MSG(tensor.is_contiguous() && tensor.shape() == ctx.img1.shape(),
                               lfs::core::detail::format_cuda_safe(
                                   "{} must be a contiguous Float16 CUDA tensor matching {} (shape={})",
                                   name, ctx.img1.shape().str(), tensor.shape().str()));
                tensor.sync_to_stream(stream);
            };
            validate_derivative(ctx.dm_dmu1, "SSIM dmu derivative");
            validate_derivative(ctx.dm_dsigma1_sq, "SSIM variance derivative");
            validate_derivative(ctx.dm_dsigma12, "SSIM covariance derivative");
        }

        struct ArenaBackingRecord {
            uintptr_t begin = 0;
            uintptr_t end = 0;
            cudaStream_t home_stream = nullptr;
            std::vector<cudaStream_t> reader_streams;
        };

        struct ArenaBackingRegistry {
            std::mutex mutex;
            std::vector<ArenaBackingRecord> records;

            static ArenaBackingRegistry& instance() {
                static ArenaBackingRegistry reg;
                return reg;
            }

            void register_backing(const lfs::core::Tensor& backing, const cudaStream_t home_stream) {
                if (!backing.is_valid() || backing.device() != lfs::core::Device::CUDA || backing.bytes() == 0)
                    return;
                const auto begin = reinterpret_cast<uintptr_t>(backing.data_ptr());
                const auto end = begin + backing.bytes();
                std::lock_guard<std::mutex> lock(mutex);
                std::erase_if(records, [&](const ArenaBackingRecord& r) {
                    return r.begin < end && begin < r.end;
                });
                records.push_back(ArenaBackingRecord{begin, end, home_stream, {}});
            }

            void release_backing(lfs::core::Tensor& backing) noexcept {
                if (!backing.is_valid() || backing.device() != lfs::core::Device::CUDA || backing.bytes() == 0)
                    return;
                const auto begin = reinterpret_cast<uintptr_t>(backing.data_ptr());
                std::vector<cudaStream_t> readers;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    for (auto it = records.begin(); it != records.end(); ++it) {
                        if (it->begin == begin) {
                            readers = std::move(it->reader_streams);
                            records.erase(it);
                            break;
                        }
                    }
                }
                for (const cudaStream_t reader : readers) {
                    if (!lfs::core::is_stream_retired(reader)) {
                        backing.record_stream(reader);
                    }
                }
            }

            void sync_for_write(lfs::core::Tensor& backing, const cudaStream_t write_stream) {
                if (!backing.is_valid() || backing.device() != lfs::core::Device::CUDA || backing.bytes() == 0)
                    return;
                const auto begin = reinterpret_cast<uintptr_t>(backing.data_ptr());
                const auto end = begin + backing.bytes();
                std::vector<cudaStream_t> readers;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    bool found = false;
                    for (auto& rec : records) {
                        if (rec.begin == begin) {
                            readers = std::move(rec.reader_streams);
                            rec.reader_streams.clear();
                            rec.home_stream = write_stream;
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        records.push_back(ArenaBackingRecord{begin, end, write_stream, {}});
                    }
                }
                for (const cudaStream_t reader : readers) {
                    if (reader != write_stream && !lfs::core::is_stream_retired(reader) &&
                        !lfs::core::bridgeStreams(reader, write_stream)) {
                        throw std::runtime_error("CUDA arena reader synchronization failed");
                    }
                }
                if (backing.stream() != write_stream) {
                    backing.sync_to_stream(write_stream);
                    backing.set_stream(write_stream);
                }
            }

            std::vector<cudaStream_t> record_read(const void* ptr, const cudaStream_t consumer_stream) {
                std::vector<cudaStream_t> targets;
                if (!ptr)
                    return targets;
                const auto addr = reinterpret_cast<uintptr_t>(ptr);
                std::lock_guard<std::mutex> lock(mutex);
                for (auto& rec : records) {
                    if (addr >= rec.begin && addr < rec.end) {
                        if (std::find(rec.reader_streams.begin(), rec.reader_streams.end(), consumer_stream) ==
                            rec.reader_streams.end()) {
                            rec.reader_streams.push_back(consumer_stream);
                        }
                        targets.push_back(rec.home_stream);
                        break;
                    }
                }
                return targets;
            }
        };

        void bridge_borrowed_partials_back(
            const cudaStream_t consumer_stream,
            std::initializer_list<const lfs::core::Tensor*> partials) {
            std::vector<cudaStream_t> targets;
            auto add_target = [&](const cudaStream_t s) {
                if (s != consumer_stream && !lfs::core::is_stream_retired(s) &&
                    std::find(targets.begin(), targets.end(), s) == targets.end()) {
                    targets.push_back(s);
                }
            };
            for (const auto* tensor : partials) {
                if (!tensor || !tensor->is_valid() || tensor->device() != lfs::core::Device::CUDA)
                    continue;
                add_target(tensor->stream());
                for (const cudaStream_t home :
                     ArenaBackingRegistry::instance().record_read(tensor->data_ptr(), consumer_stream)) {
                    add_target(home);
                }
            }
            for (const cudaStream_t target : targets) {
                if (!lfs::core::bridgeStreams(consumer_stream, target)) {
                    throw std::runtime_error("CUDA borrowed partial stream synchronization failed");
                }
            }
        }
        bool all_views_on_stream(
            const cudaStream_t stream,
            std::initializer_list<const lfs::core::Tensor*> views) {
            for (const auto* t : views) {
                if (t && t->is_valid() && t->stream() != stream)
                    return false;
            }
            return true;
        }
    } // namespace

    void record_borrowed_loss_view_use(
        const lfs::core::Tensor& view,
        const cudaStream_t consumer_stream,
        const std::optional<cudaStream_t> original_producer_stream) {
        if (!view.is_valid() || view.device() != lfs::core::Device::CUDA)
            return;
        bridge_borrowed_partials_back(consumer_stream, {&view});
        if (original_producer_stream && *original_producer_stream != consumer_stream &&
            !lfs::core::is_stream_retired(*original_producer_stream) &&
            !lfs::core::bridgeStreams(consumer_stream, *original_producer_stream)) {
            throw std::runtime_error("CUDA borrowed loss-view stream synchronization failed");
        }
    }

    std::pair<lfs::core::Tensor, SSIMContext> ssim_forward(
        const lfs::core::Tensor& img1_input,
        const lfs::core::Tensor& img2_input,
        bool apply_valid_padding) {

        const float C1 = 0.01f * 0.01f;
        const float C2 = 0.03f * 0.03f;

        auto prepared_images = prepare_loss_images(img1_input, img2_input);
        auto& img1 = prepared_images.prediction;
        auto& img2 = prepared_images.target;

        int N = static_cast<int>(img1.shape()[0]);
        int C = static_cast<int>(img1.shape()[1]);
        int H = static_cast<int>(img1.shape()[2]);
        int W = static_cast<int>(img1.shape()[3]);

        // Launch config
        dim3 grid((W + BLOCK_X - 1) / BLOCK_X,
                  (H + BLOCK_Y - 1) / BLOCK_Y,
                  N);
        dim3 block(BLOCK_X, BLOCK_Y);

        // Output SSIM map
        auto ssim_map = lfs::core::Tensor::zeros(img1.shape(), lfs::core::Device::CUDA);

        auto dm_dmu1 = lfs::core::Tensor::zeros(img1.shape(), lfs::core::Device::CUDA,
                                                lfs::core::DataType::Float16);
        auto dm_dsigma1_sq = lfs::core::Tensor::zeros(img1.shape(), lfs::core::Device::CUDA,
                                                      lfs::core::DataType::Float16);
        auto dm_dsigma12 = lfs::core::Tensor::zeros(img1.shape(), lfs::core::Device::CUDA,
                                                    lfs::core::DataType::Float16);

        dispatch_target_ptr(img2, [&](auto* img2_ptr) {
            using TargetT = std::remove_cv_t<std::remove_pointer_t<decltype(img2_ptr)>>;
            fusedssimCUDA<TargetT><<<grid, block, 0, lfs::core::getCurrentCUDAStream()>>>(
                H, W, C, C1, C2,
                FloatImageView(img1),
                img2_ptr,
                ssim_map.ptr<float>(),
                /*cs_map=*/nullptr,
                dm_dmu1.ptr<__half>(),
                dm_dsigma1_sq.ptr<__half>(),
                dm_dsigma12.ptr<__half>());
            LFS_CUDA_LAUNCH_CHECK(lfs::core::getCurrentCUDAStream(), "training.ssim.forward");
        });

        // Store original dimensions
        int h = H;
        int w = W;

        // Apply valid padding (crop 5 pixels from each side) using efficient view slicing
        // Then compute mean using optimized tensor reduction (matches PyTorch speed!)
        lfs::core::Tensor ssim_map_cropped = ssim_map;
        if (apply_valid_padding) {
            if (H > 10) {
                ssim_map_cropped = ssim_map_cropped.slice(2, 5, H - 5);
            }
            if (W > 10) {
                ssim_map_cropped = ssim_map_cropped.slice(3, 5, W - 5);
            }
        }

        // Use tensor library's optimized mean (warp reductions + vectorized loads)
        // CRITICAL FIX: Return Tensor (on GPU) instead of syncing to CPU with .item<float>()!
        lfs::core::Tensor ssim_value_tensor = ssim_map_cropped.mean(); // Keep on GPU!

        // Save context for backward
        SSIMContext ctx;
        ctx.img1 = img1;
        ctx.img2 = img2;
        ctx.dm_dmu1 = dm_dmu1;
        ctx.dm_dsigma1_sq = dm_dsigma1_sq;
        ctx.dm_dsigma12 = dm_dsigma12;
        ctx.original_h = h;
        ctx.original_w = w;
        ctx.apply_valid_padding = apply_valid_padding;

        return {ssim_value_tensor, ctx};
    }

    SSIMMapResult ssim_forward_map(
        const lfs::core::Tensor& img1_input,
        const lfs::core::Tensor& img2_input,
        const bool apply_valid_padding) {

        constexpr float C1 = 0.01f * 0.01f;
        constexpr float C2 = 0.03f * 0.03f;

        auto prepared_images = prepare_loss_images(img1_input, img2_input);
        auto& img1 = prepared_images.prediction;
        auto& img2 = prepared_images.target;

        const int N = static_cast<int>(img1.shape()[0]);
        const int C = static_cast<int>(img1.shape()[1]);
        const int H = static_cast<int>(img1.shape()[2]);
        const int W = static_cast<int>(img1.shape()[3]);

        const dim3 grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, N);
        const dim3 block(BLOCK_X, BLOCK_Y);

        auto ssim_map = lfs::core::Tensor::zeros(img1.shape(), lfs::core::Device::CUDA);
        auto cs_map = lfs::core::Tensor::zeros(img1.shape(), lfs::core::Device::CUDA);
        // dm_* fp16 (map path still materializes them for SSIMContext).
        auto dm_dmu1 = lfs::core::Tensor::zeros(img1.shape(), lfs::core::Device::CUDA,
                                                lfs::core::DataType::Float16);
        auto dm_dsigma1_sq = lfs::core::Tensor::zeros(img1.shape(), lfs::core::Device::CUDA,
                                                      lfs::core::DataType::Float16);
        auto dm_dsigma12 = lfs::core::Tensor::zeros(img1.shape(), lfs::core::Device::CUDA,
                                                    lfs::core::DataType::Float16);

        dispatch_target_ptr(img2, [&](auto* img2_ptr) {
            using TargetT = std::remove_cv_t<std::remove_pointer_t<decltype(img2_ptr)>>;
            fusedssimCUDA<TargetT><<<grid, block, 0, lfs::core::getCurrentCUDAStream()>>>(
                H, W, C, C1, C2,
                FloatImageView(img1), img2_ptr,
                ssim_map.ptr<float>(), cs_map.ptr<float>(),
                dm_dmu1.ptr<__half>(),
                dm_dsigma1_sq.ptr<__half>(), dm_dsigma12.ptr<__half>());
            LFS_CUDA_LAUNCH_CHECK(lfs::core::getCurrentCUDAStream(), "training.ssim.forward_map");
        });

        lfs::core::Tensor ssim_map_for_mean = ssim_map;
        if (apply_valid_padding) {
            if (H > 10) {
                ssim_map_for_mean = ssim_map_for_mean.slice(2, 5, H - 5);
            }
            if (W > 10) {
                ssim_map_for_mean = ssim_map_for_mean.slice(3, 5, W - 5);
            }
        }

        return SSIMMapResult{
            .ssim_map = ssim_map,
            .cs_map = cs_map,
            .ssim_value = ssim_map_for_mean.mean(),
            .ctx = SSIMContext{
                .img1 = img1,
                .img2 = img2,
                .dm_dmu1 = dm_dmu1,
                .dm_dsigma1_sq = dm_dsigma1_sq,
                .dm_dsigma12 = dm_dsigma12,
                .original_h = H,
                .original_w = W,
                .apply_valid_padding = apply_valid_padding}};
    }

    lfs::core::Tensor masked_ssim_map_forward(
        const lfs::core::Tensor& pred_input, const lfs::core::Tensor& target_input,
        const lfs::core::Tensor& mask_input) {
        auto images = prepare_loss_images(pred_input, target_input);
        auto& pred = images.prediction;
        auto& target = images.target;
        const auto dtype = mask_input.dtype();
        const auto mask = prepare_loss_mask(
            mask_input.to(lfs::core::Device::CUDA).to(dtype == lfs::core::DataType::UInt8 || dtype == lfs::core::DataType::Bool ? dtype : lfs::core::DataType::Float32), pred);
        auto map = lfs::core::Tensor::empty(pred.shape(), lfs::core::Device::CUDA);
        const int N = pred.shape()[0], C = pred.shape()[1], H = pred.shape()[2], W = pred.shape()[3];
        const dim3 grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, N);
        const dim3 block(BLOCK_X, BLOCK_Y);
        dispatch_target_ptr(target, [&](auto* target_ptr) {
            using TargetT = std::remove_cv_t<std::remove_pointer_t<decltype(target_ptr)>>;
            dispatch_mask_ptr(mask, [&](auto* mask_ptr) {
                using MaskT = std::remove_cv_t<std::remove_pointer_t<decltype(mask_ptr)>>;
                maskedSSIMMapCUDA<TargetT, MaskT><<<grid, block, 0, lfs::core::getCurrentCUDAStream()>>>(
                    H, W, C, FloatImageView(pred), target_ptr, mask_ptr, map.ptr<float>());
                LFS_CUDA_LAUNCH_CHECK(lfs::core::getCurrentCUDAStream(), "training.ssim.masked_metric_map");
            });
        });
        return map;
    }

    void ssim_error_map_forward(
        const lfs::core::Tensor& img1_input,
        const lfs::core::Tensor& img2_input,
        SSIMMapWorkspace& workspace,
        lfs::core::Tensor& error_map,
        bool contrast_structure_only) {

        constexpr float C1 = 0.01f * 0.01f;
        constexpr float C2 = 0.03f * 0.03f;

        auto prepared_images = prepare_loss_images(img1_input, img2_input);
        auto& img1 = prepared_images.prediction;
        auto& img2 = prepared_images.target;
        LFS_ASSERT_MSG(img1.shape()[0] == 1,
                       lfs::core::detail::format_cuda_safe(
                           "SSIM error maps require a single-image batch (shape={})",
                           img1.shape().str()));

        const int N = static_cast<int>(img1.shape()[0]);
        const int C = static_cast<int>(img1.shape()[1]);
        const int H = static_cast<int>(img1.shape()[2]);
        const int W = static_cast<int>(img1.shape()[3]);

        workspace.ensure_size(img1.shape().dims());
        const auto stream = lfs::core::getCurrentCUDAStream();
        for (auto* field : {&workspace.ssim_map, &workspace.cs_map}) {
            if (field->is_valid() && field->stream() != stream) {
                field->sync_to_stream(stream);
                field->set_stream(stream);
            }
        }

        const dim3 grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, N);
        const dim3 block(BLOCK_X, BLOCK_Y);

        dispatch_target_ptr(img2, [&](auto* img2_ptr) {
            using TargetT = std::remove_cv_t<std::remove_pointer_t<decltype(img2_ptr)>>;
            fusedssimCUDA<TargetT><<<grid, block, 0, lfs::core::getCurrentCUDAStream()>>>(
                H, W, C, C1, C2,
                FloatImageView(img1), img2_ptr,
                workspace.ssim_map.ptr<float>(),
                workspace.cs_map.ptr<float>(),
                static_cast<__half*>(nullptr), static_cast<__half*>(nullptr),
                static_cast<__half*>(nullptr));
            LFS_CUDA_LAUNCH_CHECK(lfs::core::getCurrentCUDAStream(), "training.ssim.error_map_forward");
        });

        if (error_map.is_valid())
            (void)error_map.data_ptr();
        std::optional<cudaStream_t> reused_error_producer_stream;
        if (!error_map.is_valid() ||
            error_map.device() != lfs::core::Device::CUDA ||
            error_map.dtype() != lfs::core::DataType::Float32 ||
            !error_map.is_contiguous() ||
            error_map.ndim() != 2 ||
            error_map.shape()[0] != static_cast<size_t>(H) ||
            error_map.shape()[1] != static_cast<size_t>(W)) {
            error_map = lfs::core::Tensor::empty({static_cast<size_t>(H), static_cast<size_t>(W)},
                                                 lfs::core::Device::CUDA);
        } else {
            const auto stream = lfs::core::getCurrentCUDAStream();
            reused_error_producer_stream = error_map.stream();
            error_map.sync_to_stream(stream);
            if (error_map.stream() != stream)
                error_map.set_stream(stream);
        }

        launch_ssim_to_error_map(
            contrast_structure_only ? workspace.cs_map : workspace.ssim_map, error_map);
        if (reused_error_producer_stream) {
            record_borrowed_loss_view_use(
                error_map, lfs::core::getCurrentCUDAStream(), reused_error_producer_stream);
        }
    }

    lfs::core::Tensor ssim_backward(
        const SSIMContext& ctx,
        float grad_loss) {

        validate_ssim_context(ctx);
        LFS_ASSERT_MSG(std::isfinite(grad_loss), "SSIM loss gradient must be finite");

        const float C1 = 0.01f * 0.01f;
        const float C2 = 0.03f * 0.03f;

        // Compute gradient map size (after cropping if applicable)
        int grad_h = ctx.original_h;
        int grad_w = ctx.original_w;
        size_t N = ctx.img1.shape()[0];
        size_t C = ctx.img1.shape()[1];
        size_t numel = N * C * grad_h * grad_w;

        if (ctx.apply_valid_padding) {
            grad_h = grad_h > 10 ? grad_h - 10 : grad_h;
            grad_w = grad_w > 10 ? grad_w - 10 : grad_w;
            numel = N * C * grad_h * grad_w;
        }

        // Create gradient map: d(loss)/d(ssim_scalar) = grad_loss
        // d(ssim_scalar)/d(ssim_map[i]) = 1/numel
        // So: d(loss)/d(ssim_map[i]) = grad_loss / numel
        float grad_per_pixel = grad_loss / static_cast<float>(numel);

        // Create gradient tensor for cropped region
        auto dL_dmap = lfs::core::Tensor::zeros(ctx.img1.shape(), lfs::core::Device::CUDA);

        auto cropped_view = dL_dmap;
        if (ctx.apply_valid_padding && ctx.original_h > 10) {
            cropped_view = cropped_view.slice(2, 5, ctx.original_h - 5);
        }
        if (ctx.apply_valid_padding && ctx.original_w > 10) {
            cropped_view = cropped_view.slice(3, 5, ctx.original_w - 5);
        }
        const auto stream = lfs::core::getCurrentCUDAStream();
        ctx.dm_dmu1.sync_to_stream(stream);
        ctx.dm_dsigma1_sq.sync_to_stream(stream);
        ctx.dm_dsigma12.sync_to_stream(stream);
        cropped_view.fill_(grad_per_pixel, stream);

        // Allocate output gradient
        auto dL_dimg1 = lfs::core::Tensor::zeros(ctx.img1.shape(), lfs::core::Device::CUDA);

        // Launch backward kernel
        dim3 grid((ctx.original_w + BLOCK_X - 1) / BLOCK_X,
                  (ctx.original_h + BLOCK_Y - 1) / BLOCK_Y,
                  N);
        dim3 block(BLOCK_X, BLOCK_Y);

        dispatch_target_ptr(ctx.img2, [&](auto* img2_ptr) {
            using TargetT = std::remove_cv_t<std::remove_pointer_t<decltype(img2_ptr)>>;
            fusedssim_backwardCUDA<TargetT><<<grid, block, 0, stream>>>(
                ctx.original_h, ctx.original_w, static_cast<int>(C), C1, C2,
                FloatImageView(ctx.img1),
                img2_ptr,
                dL_dmap.ptr<float>(),
                dL_dimg1.ptr<float>(),
                ctx.dm_dmu1.ptr<__half>(),
                ctx.dm_dsigma1_sq.ptr<__half>(),
                ctx.dm_dsigma12.ptr<__half>());
            LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim.backward");
        });
        bridge_borrowed_partials_back(
            stream, {&ctx.dm_dmu1, &ctx.dm_dsigma1_sq, &ctx.dm_dsigma12});

        return dL_dimg1;
    }

    lfs::core::Tensor ssim_backward_with_grad_map(
        const SSIMContext& ctx,
        const lfs::core::Tensor& dL_dmap) {

        validate_ssim_context(ctx);
        auto gradient_map = prepare_loss_prediction(dL_dmap, "SSIM gradient map");
        if (dL_dmap.is_valid() && gradient_map.data_ptr() != dL_dmap.data_ptr()) {
            record_borrowed_loss_view_use(dL_dmap, gradient_map.stream(), dL_dmap.stream());
        }
        LFS_ASSERT_MSG(gradient_map.dtype() == lfs::core::DataType::Float32,
                       "SSIM gradient map must be Float32");
        LFS_ASSERT_MSG(gradient_map.shape() == ctx.img1.shape(),
                       lfs::core::detail::format_cuda_safe(
                           "SSIM gradient map must match the context image (gradient={}, image={})",
                           gradient_map.shape().str(), ctx.img1.shape().str()));

        constexpr float C1 = 0.01f * 0.01f;
        constexpr float C2 = 0.03f * 0.03f;
        const size_t N = ctx.img1.shape()[0];
        const size_t C = ctx.img1.shape()[1];
        const auto stream = lfs::core::getCurrentCUDAStream();

        auto dL_dimg1 = lfs::core::Tensor::zeros(ctx.img1.shape(), lfs::core::Device::CUDA);
        const dim3 grid((ctx.original_w + BLOCK_X - 1) / BLOCK_X,
                        (ctx.original_h + BLOCK_Y - 1) / BLOCK_Y, N);
        const dim3 block(BLOCK_X, BLOCK_Y);

        dispatch_target_ptr(ctx.img2, [&](auto* img2_ptr) {
            using TargetT = std::remove_cv_t<std::remove_pointer_t<decltype(img2_ptr)>>;
            fusedssim_backwardCUDA<TargetT><<<grid, block, 0, stream>>>(
                ctx.original_h, ctx.original_w, static_cast<int>(C), C1, C2,
                FloatImageView(ctx.img1), img2_ptr, gradient_map.ptr<float>(),
                dL_dimg1.ptr<float>(), ctx.dm_dmu1.ptr<__half>(),
                ctx.dm_dsigma1_sq.ptr<__half>(), ctx.dm_dsigma12.ptr<__half>());
            LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim.backward_grad_map");
        });
        bridge_borrowed_partials_back(
            stream, {&ctx.dm_dmu1, &ctx.dm_dsigma1_sq, &ctx.dm_dsigma12, &gradient_map});

        return dL_dimg1;
    }

    // Version with pre-allocated workspace
    std::pair<lfs::core::Tensor, SSIMContext> ssim_forward(
        const lfs::core::Tensor& img1_input,
        const lfs::core::Tensor& img2_input,
        SSIMWorkspace& workspace,
        bool apply_valid_padding) {

        const float C1 = 0.01f * 0.01f;
        const float C2 = 0.03f * 0.03f;

        auto prepared_images = prepare_loss_images(img1_input, img2_input);
        auto& img1 = prepared_images.prediction;
        auto& img2 = prepared_images.target;

        int N = static_cast<int>(img1.shape()[0]);
        int C = static_cast<int>(img1.shape()[1]);
        int H = static_cast<int>(img1.shape()[2]);
        int W = static_cast<int>(img1.shape()[3]);

        // Ensure workspace is sized correctly (only reallocates if shape changed)
        workspace.ensure_size(img1.shape().dims());

        // Launch config
        dim3 grid((W + BLOCK_X - 1) / BLOCK_X,
                  (H + BLOCK_Y - 1) / BLOCK_Y,
                  N);
        dim3 block(BLOCK_X, BLOCK_Y);

        // Use pre-allocated workspace buffers (zero them out)
        workspace.ssim_map.zero_();
        workspace.dm_dmu1.zero_();
        workspace.dm_dsigma1_sq.zero_();
        workspace.dm_dsigma12.zero_();

        dispatch_target_ptr(img2, [&](auto* img2_ptr) {
            using TargetT = std::remove_cv_t<std::remove_pointer_t<decltype(img2_ptr)>>;
            fusedssimCUDA<TargetT><<<grid, block, 0, lfs::core::getCurrentCUDAStream()>>>(
                H, W, C, C1, C2,
                FloatImageView(img1),
                img2_ptr,
                workspace.ssim_map.ptr<float>(),
                workspace.cs_map.is_valid() ? workspace.cs_map.ptr<float>() : nullptr,
                workspace.dm_dmu1.ptr<__half>(),
                workspace.dm_dsigma1_sq.ptr<__half>(),
                workspace.dm_dsigma12.ptr<__half>());
            LFS_CUDA_LAUNCH_CHECK(lfs::core::getCurrentCUDAStream(), "training.ssim.forward");
        });

        // Store original dimensions
        int h = H;
        int w = W;

        launch_fused_ssim_mean_device(
            workspace.ssim_map.ptr<float>(),
            workspace.reduction_temp.ptr<float>(),
            workspace.reduction_result.ptr<float>(),
            N, C, H, W,
            apply_valid_padding,
            workspace.ssim_map.stream());
        // The returned scalar aliases the workspace and must be consumed before
        // the next forward using this workspace.
        lfs::core::Tensor ssim_value_tensor = workspace.reduction_result;

        // Save context for backward (reference workspace buffers, not copies!)
        SSIMContext ctx;
        ctx.img1 = img1;
        ctx.img2 = img2;
        ctx.dm_dmu1 = workspace.dm_dmu1; // Reference to workspace
        ctx.dm_dsigma1_sq = workspace.dm_dsigma1_sq;
        ctx.dm_dsigma12 = workspace.dm_dsigma12;
        ctx.original_h = h;
        ctx.original_w = w;
        ctx.apply_valid_padding = apply_valid_padding;

        return {ssim_value_tensor, ctx};
    }

    // Optimized version with pre-allocated workspace
    lfs::core::Tensor ssim_backward(
        const SSIMContext& ctx,
        SSIMWorkspace& workspace,
        float grad_loss) {

        validate_ssim_context(ctx);
        LFS_ASSERT_MSG(std::isfinite(grad_loss), "SSIM loss gradient must be finite");
        workspace.ensure_size(ctx.img1.shape().dims());

        const float C1 = 0.01f * 0.01f;
        const float C2 = 0.03f * 0.03f;

        // Compute gradient map size (after cropping if applicable)
        int grad_h = ctx.original_h;
        int grad_w = ctx.original_w;
        size_t N = ctx.img1.shape()[0];
        size_t C = ctx.img1.shape()[1];
        size_t numel = N * C * grad_h * grad_w;

        if (ctx.apply_valid_padding) {
            grad_h = grad_h > 10 ? grad_h - 10 : grad_h;
            grad_w = grad_w > 10 ? grad_w - 10 : grad_w;
            numel = N * C * grad_h * grad_w;
        }

        float grad_per_pixel = grad_loss / static_cast<float>(numel);

        // Use pre-allocated workspace buffer
        workspace.dL_dmap.zero_();

        auto cropped_view = workspace.dL_dmap;
        if (ctx.apply_valid_padding && ctx.original_h > 10) {
            cropped_view = cropped_view.slice(2, 5, ctx.original_h - 5);
        }
        if (ctx.apply_valid_padding && ctx.original_w > 10) {
            cropped_view = cropped_view.slice(3, 5, ctx.original_w - 5);
        }
        const auto stream = lfs::core::getCurrentCUDAStream();
        ctx.dm_dmu1.sync_to_stream(stream);
        ctx.dm_dsigma1_sq.sync_to_stream(stream);
        ctx.dm_dsigma12.sync_to_stream(stream);
        cropped_view.fill_(grad_per_pixel, stream);

        // Use pre-allocated output buffer
        workspace.dL_dimg1.zero_();

        // Launch backward kernel
        dim3 grid((ctx.original_w + BLOCK_X - 1) / BLOCK_X,
                  (ctx.original_h + BLOCK_Y - 1) / BLOCK_Y,
                  N);
        dim3 block(BLOCK_X, BLOCK_Y);

        dispatch_target_ptr(ctx.img2, [&](auto* img2_ptr) {
            using TargetT = std::remove_cv_t<std::remove_pointer_t<decltype(img2_ptr)>>;
            fusedssim_backwardCUDA<TargetT><<<grid, block, 0, stream>>>(
                ctx.original_h, ctx.original_w, static_cast<int>(C), C1, C2,
                FloatImageView(ctx.img1),
                img2_ptr,
                workspace.dL_dmap.ptr<float>(),
                workspace.dL_dimg1.ptr<float>(),
                ctx.dm_dmu1.ptr<__half>(),
                ctx.dm_dsigma1_sq.ptr<__half>(),
                ctx.dm_dsigma12.ptr<__half>());
            LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim.backward");
        });
        bridge_borrowed_partials_back(
            stream, {&ctx.dm_dmu1, &ctx.dm_dsigma1_sq, &ctx.dm_dsigma12});

        return workspace.dL_dimg1;
    }

    // ============================================================================
    // Fused L1+SSIM Implementation
    // ============================================================================

    std::pair<lfs::core::Tensor, FusedL1SSIMContext> fused_l1_ssim_forward(
        const lfs::core::Tensor& img1_input,
        const lfs::core::Tensor& img2_input,
        float ssim_weight,
        FusedL1SSIMWorkspace& workspace,
        bool apply_valid_padding) {

        constexpr float C1 = 0.01f * 0.01f;
        constexpr float C2 = 0.03f * 0.03f;

        validate_loss_weight(ssim_weight);
        auto prepared_images = prepare_loss_images(img1_input, img2_input);
        auto& img1 = prepared_images.prediction;
        auto& img2 = prepared_images.target;

        const int N = static_cast<int>(img1.shape()[0]);
        const int C = static_cast<int>(img1.shape()[1]);
        const int H = static_cast<int>(img1.shape()[2]);
        const int W = static_cast<int>(img1.shape()[3]);

        workspace.ensure_size(img1.shape().dims());

        const dim3 grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, N);
        const dim3 block(BLOCK_X, BLOCK_Y);

        dispatch_target_ptr(img2, [&](auto* img2_ptr) {
            using TargetT = std::remove_cv_t<std::remove_pointer_t<decltype(img2_ptr)>>;
            const FloatImageView img1_view(img1);
            fusedL1SSIMForwardCUDA<TargetT><<<grid, block, 0, lfs::core::getCurrentCUDAStream()>>>(
                H, W, C, C1, C2,
                img1_view, img2_ptr,
                workspace.dm_dmu1.ptr<__half>(),
                workspace.dm_dsigma1_sq.ptr<__half>(),
                workspace.dm_dsigma12.ptr<__half>(),
                workspace.ssim_map.ptr<float>(),
                workspace.cs_map.is_valid() ? workspace.cs_map.ptr<float>() : nullptr);
            LFS_CUDA_LAUNCH_CHECK(lfs::core::getCurrentCUDAStream(), "training.ssim.fused_l1_forward");

            launch_fused_l1_ssim_mean_device(
                img1_view,
                img2_ptr,
                workspace.ssim_map.ptr<float>(),
                ssim_weight,
                workspace.reduction_temp.ptr<float>(),
                workspace.reduction_result.ptr<float>(),
                N, C, H, W,
                apply_valid_padding,
                lfs::core::getCurrentCUDAStream());
        });
        lfs::core::Tensor loss_scalar = workspace.reduction_result;

        FusedL1SSIMContext ctx{
            .img1 = img1,
            .img2 = img2,
            .dm_dmu1 = workspace.dm_dmu1,
            .dm_dsigma1_sq = workspace.dm_dsigma1_sq,
            .dm_dsigma12 = workspace.dm_dsigma12,
            .ssim_weight = ssim_weight,
            .H = H,
            .W = W,
            .apply_valid_padding = apply_valid_padding};

        return {loss_scalar, ctx};
    }

    lfs::core::Tensor fused_l1_ssim_backward(
        const FusedL1SSIMContext& ctx,
        FusedL1SSIMWorkspace& workspace) {

        validate_loss_context_images(ctx.img1, ctx.img2, ctx.H, ctx.W);
        validate_loss_weight(ctx.ssim_weight);
        workspace.ensure_size(ctx.img1.shape().dims());

        constexpr float C1 = 0.01f * 0.01f;
        constexpr float C2 = 0.03f * 0.03f;

        const size_t N = ctx.img1.shape()[0];
        const size_t C = ctx.img1.shape()[1];

        // Compute gradient normalization factor
        int grad_h = ctx.H;
        int grad_w = ctx.W;
        if (ctx.apply_valid_padding) {
            grad_h = grad_h > 10 ? grad_h - 10 : grad_h;
            grad_w = grad_w > 10 ? grad_w - 10 : grad_w;
        }
        const size_t numel = N * C * grad_h * grad_w;
        const float grad_per_pixel = 1.0f / static_cast<float>(numel);

        const dim3 grid((ctx.W + BLOCK_X - 1) / BLOCK_X, (ctx.H + BLOCK_Y - 1) / BLOCK_Y, N);
        const dim3 block(BLOCK_X, BLOCK_Y);

        const auto stream = lfs::core::getCurrentCUDAStream();
        ctx.dm_dmu1.sync_to_stream(stream);
        ctx.dm_dsigma1_sq.sync_to_stream(stream);
        ctx.dm_dsigma12.sync_to_stream(stream);

        dispatch_target_ptr(ctx.img2, [&](auto* img2_ptr) {
            using TargetT = std::remove_cv_t<std::remove_pointer_t<decltype(img2_ptr)>>;
            fusedL1SSIMBackwardCUDA<TargetT><<<grid, block, 0, stream>>>(
                ctx.ssim_weight, ctx.H, ctx.W, static_cast<int>(C), C1, C2,
                grad_per_pixel, ctx.apply_valid_padding,
                FloatImageView(ctx.img1), img2_ptr,
                workspace.grad_img.ptr<float>(),
                ctx.dm_dmu1.ptr<__half>(), ctx.dm_dsigma1_sq.ptr<__half>(),
                ctx.dm_dsigma12.ptr<__half>());
            LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim.fused_l1_backward");
        });
        bridge_borrowed_partials_back(
            stream, {&ctx.dm_dmu1, &ctx.dm_dsigma1_sq, &ctx.dm_dsigma12});

        return workspace.grad_img;
    }

    // ============================================================================
    // Decoupled Fused L1+SSIM Implementation
    // ============================================================================

    std::pair<lfs::core::Tensor, DecoupledFusedL1SSIMContext> decoupled_fused_l1_ssim_forward(
        const lfs::core::Tensor& corrected_input,
        const lfs::core::Tensor& raw_input,
        const lfs::core::Tensor& gt_input,
        float ssim_weight,
        DecoupledFusedL1SSIMWorkspace& workspace,
        bool apply_valid_padding) {

        constexpr float C1 = 0.01f * 0.01f;
        constexpr float C2 = 0.03f * 0.03f;

        validate_loss_weight(ssim_weight);
        auto corrected = prepare_loss_prediction(corrected_input, "Corrected loss image");
        auto raw = prepare_loss_prediction(raw_input, "Raw loss image");
        auto gt = prepare_loss_target(gt_input, "Loss target");
        LFS_ASSERT_MSG(corrected.shape() == raw.shape() && corrected.shape() == gt.shape(),
                       lfs::core::detail::format_cuda_safe(
                           "Decoupled loss image shapes must match (corrected={}, raw={}, target={})",
                           corrected.shape().str(), raw.shape().str(), gt.shape().str()));

        const int N = static_cast<int>(corrected.shape()[0]);
        const int C = static_cast<int>(corrected.shape()[1]);
        const int H = static_cast<int>(corrected.shape()[2]);
        const int W = static_cast<int>(corrected.shape()[3]);

        workspace.ensure_size(corrected.shape().dims());

        const dim3 grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, N);
        const dim3 block(BLOCK_X, BLOCK_Y);

        dispatch_target_ptr(gt, [&](auto* gt_ptr) {
            using TargetT = std::remove_cv_t<std::remove_pointer_t<decltype(gt_ptr)>>;
            const FloatImageView corrected_view(corrected);
            decoupledFusedL1SSIMForwardCUDA<TargetT><<<grid, block, 0, lfs::core::getCurrentCUDAStream()>>>(
                H, W, C, C1, C2, ssim_weight,
                corrected_view, FloatImageView(raw), gt_ptr,
                workspace.app_dm_dmu1.ptr<__half>(),
                workspace.raw_dm_dmu1.ptr<__half>(),
                workspace.raw_dm_dsigma1_sq.ptr<__half>(),
                workspace.raw_dm_dsigma12.ptr<__half>(),
                workspace.ssim_map.ptr<float>(),
                workspace.cs_map.is_valid() ? workspace.cs_map.ptr<float>() : nullptr);
            LFS_CUDA_LAUNCH_CHECK(lfs::core::getCurrentCUDAStream(), "training.ssim.decoupled_fused_l1_forward");

            launch_fused_l1_ssim_mean_device(
                corrected_view,
                gt_ptr,
                workspace.ssim_map.ptr<float>(),
                ssim_weight,
                workspace.reduction_temp.ptr<float>(),
                workspace.reduction_result.ptr<float>(),
                N, C, H, W,
                apply_valid_padding,
                lfs::core::getCurrentCUDAStream());
        });
        lfs::core::Tensor loss_scalar = workspace.reduction_result;

        DecoupledFusedL1SSIMContext ctx{
            .corrected_img = corrected,
            .raw_img = raw,
            .gt_img = gt,
            .app_dm_dmu1 = workspace.app_dm_dmu1,
            .raw_dm_dmu1 = workspace.raw_dm_dmu1,
            .raw_dm_dsigma1_sq = workspace.raw_dm_dsigma1_sq,
            .raw_dm_dsigma12 = workspace.raw_dm_dsigma12,
            .ssim_weight = ssim_weight,
            .H = H,
            .W = W,
            .apply_valid_padding = apply_valid_padding};

        return {loss_scalar, ctx};
    }

    DecoupledGradients decoupled_fused_l1_ssim_backward(
        const DecoupledFusedL1SSIMContext& ctx,
        DecoupledFusedL1SSIMWorkspace& workspace) {

        validate_loss_context_images(ctx.corrected_img, ctx.gt_img, ctx.H, ctx.W);
        validate_loss_context_images(ctx.raw_img, ctx.gt_img, ctx.H, ctx.W);
        validate_loss_weight(ctx.ssim_weight);
        workspace.ensure_size(ctx.corrected_img.shape().dims());

        constexpr float C1 = 0.01f * 0.01f;
        constexpr float C2 = 0.03f * 0.03f;

        const size_t N = ctx.corrected_img.shape()[0];
        const size_t C = ctx.corrected_img.shape()[1];

        int grad_h = ctx.H;
        int grad_w = ctx.W;
        if (ctx.apply_valid_padding) {
            grad_h = grad_h > 10 ? grad_h - 10 : grad_h;
            grad_w = grad_w > 10 ? grad_w - 10 : grad_w;
        }
        const size_t numel = N * C * grad_h * grad_w;
        const float grad_per_pixel = 1.0f / static_cast<float>(numel);

        const dim3 grid((ctx.W + BLOCK_X - 1) / BLOCK_X, (ctx.H + BLOCK_Y - 1) / BLOCK_Y, N);
        const dim3 block(BLOCK_X, BLOCK_Y);

        const auto stream = lfs::core::getCurrentCUDAStream();
        ctx.app_dm_dmu1.sync_to_stream(stream);

        dispatch_target_ptr(ctx.gt_img, [&](auto* gt_ptr) {
            using TargetT = std::remove_cv_t<std::remove_pointer_t<decltype(gt_ptr)>>;
            fusedL1SSIMBackwardCUDA<TargetT, /*HasSigmaPartials=*/false>
                <<<grid, block, 0, stream>>>(
                    ctx.ssim_weight, ctx.H, ctx.W, static_cast<int>(C), C1, C2,
                    grad_per_pixel, ctx.apply_valid_padding,
                    FloatImageView(ctx.corrected_img), gt_ptr,
                    workspace.grad_corrected.ptr<float>(),
                    ctx.app_dm_dmu1.ptr<__half>(),
                    /*dm_dsigma1_sq=*/nullptr,
                    /*dm_dsigma12=*/nullptr);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim.decoupled_fused_l1_backward");
        });
        bridge_borrowed_partials_back(stream, {&ctx.app_dm_dmu1});

        return DecoupledGradients{.grad_corrected = workspace.grad_corrected};
    }

    DecoupledRawGradient decoupled_raw_gradient(const DecoupledFusedL1SSIMContext& ctx) {
        return DecoupledRawGradient{
            .raw_img = ctx.raw_img,
            .gt_img = ctx.gt_img,
            .raw_dm_dmu1 = ctx.raw_dm_dmu1,
            .raw_dm_dsigma1_sq = ctx.raw_dm_dsigma1_sq,
            .raw_dm_dsigma12 = ctx.raw_dm_dsigma12,
            .H = ctx.H,
            .W = ctx.W,
            .apply_valid_padding = ctx.apply_valid_padding};
    }

    DecoupledRawGradient decoupled_raw_gradient(const MaskedDecoupledFusedL1SSIMContext& ctx) {
        return DecoupledRawGradient{
            .raw_img = ctx.raw_img,
            .gt_img = ctx.gt_img,
            .mask = ctx.mask,
            .raw_dm_dmu1 = ctx.raw_dm_dmu1,
            .raw_dm_dsigma1_sq = ctx.raw_dm_dsigma1_sq,
            .raw_dm_dsigma12 = ctx.raw_dm_dsigma12,
            .mask_sum_value = ctx.mask_sum_value,
            .H = ctx.H,
            .W = ctx.W};
    }

    namespace {
        __global__ void add_gradient_kernel(float* __restrict__ dst, const float* __restrict__ src, const size_t n) {
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx < n)
                dst[idx] += src[idx];
        }

        template <bool Accumulate>
        void dispatch_decoupled_raw_gradient(const DecoupledRawGradient& raw, lfs::core::Tensor& grad_image) {
            validate_loss_context_images(raw.raw_img, raw.gt_img, raw.H, raw.W);
            const auto stream = lfs::core::getCurrentCUDAStream();
            const auto grad_producer_stream = grad_image.stream();
            raw.raw_dm_dmu1.sync_to_stream(stream);
            raw.raw_dm_dsigma1_sq.sync_to_stream(stream);
            raw.raw_dm_dsigma12.sync_to_stream(stream);
            grad_image.sync_to_stream(stream);
            if (grad_image.stream() != stream)
                grad_image.set_stream(stream);

            constexpr float C1 = 0.01f * 0.01f;
            constexpr float C2 = 0.03f * 0.03f;

            const size_t N = raw.raw_img.shape()[0];
            const size_t C = raw.raw_img.shape()[1];
            const dim3 grid((raw.W + BLOCK_X - 1) / BLOCK_X, (raw.H + BLOCK_Y - 1) / BLOCK_Y, N);
            const dim3 block(BLOCK_X, BLOCK_Y);

            if (raw.mask.is_valid()) {
                LFS_ASSERT_MSG(std::isfinite(raw.mask_sum_value) && raw.mask_sum_value > 0.0f,
                               "Masked loss normalization must be positive and finite");
                const auto mask = prepare_loss_mask(raw.mask, raw.raw_img);
                const float inv_mask_sum = 1.0f / raw.mask_sum_value;
                dispatch_target_ptr(raw.gt_img, [&](auto* gt_ptr) {
                    using TargetT = std::remove_cv_t<std::remove_pointer_t<decltype(gt_ptr)>>;
                    dispatch_mask_ptr(mask, [&](auto* mask_ptr) {
                        using MaskT = std::remove_cv_t<std::remove_pointer_t<decltype(mask_ptr)>>;
                        maskedFusedL1SSIMBackwardCUDA<TargetT, MaskT, /*HasSigmaPartials=*/true, Accumulate, /*ScaledMeanPartial=*/true>
                            <<<grid, block, 0, stream>>>(
                                1.0f, inv_mask_sum, raw.H, raw.W, static_cast<int>(C), C1, C2,
                                FloatImageView(raw.raw_img), gt_ptr, mask_ptr,
                                grad_image.ptr<float>(),
                                raw.raw_dm_dmu1.ptr<__half>(),
                                raw.raw_dm_dsigma1_sq.ptr<__half>(),
                                raw.raw_dm_dsigma12.ptr<__half>());
                        LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim.masked_decoupled_raw_backward");
                    });
                });
                bridge_borrowed_partials_back(
                    stream, {&raw.raw_dm_dmu1, &raw.raw_dm_dsigma1_sq, &raw.raw_dm_dsigma12});
                record_borrowed_loss_view_use(grad_image, stream, grad_producer_stream);
                return;
            }

            int grad_h = raw.H;
            int grad_w = raw.W;
            if (raw.apply_valid_padding) {
                grad_h = grad_h > 10 ? grad_h - 10 : grad_h;
                grad_w = grad_w > 10 ? grad_w - 10 : grad_w;
            }
            const size_t numel = N * C * grad_h * grad_w;
            const float grad_per_pixel = 1.0f / static_cast<float>(numel);

            dispatch_target_ptr(raw.gt_img, [&](auto* gt_ptr) {
                using TargetT = std::remove_cv_t<std::remove_pointer_t<decltype(gt_ptr)>>;
                fusedL1SSIMBackwardCUDA<TargetT, /*HasSigmaPartials=*/true, Accumulate>
                    <<<grid, block, 0, stream>>>(
                        1.0f, raw.H, raw.W, static_cast<int>(C), C1, C2,
                        grad_per_pixel, raw.apply_valid_padding,
                        FloatImageView(raw.raw_img), gt_ptr,
                        grad_image.ptr<float>(),
                        raw.raw_dm_dmu1.ptr<__half>(),
                        raw.raw_dm_dsigma1_sq.ptr<__half>(),
                        raw.raw_dm_dsigma12.ptr<__half>());
                LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim.decoupled_raw_backward");
            });
            bridge_borrowed_partials_back(
                stream, {&raw.raw_dm_dmu1, &raw.raw_dm_dsigma1_sq, &raw.raw_dm_dsigma12});
            record_borrowed_loss_view_use(grad_image, stream, grad_producer_stream);
        }
    } // namespace

    void compute_decoupled_raw_gradient(const DecoupledRawGradient& raw, lfs::core::Tensor& grad_out) {
        LFS_ASSERT(grad_out.is_valid() && grad_out.device() == lfs::core::Device::CUDA);
        (void)grad_out.data_ptr();
        LFS_ASSERT(grad_out.is_contiguous() && grad_out.dtype() == lfs::core::DataType::Float32 &&
                   grad_out.numel() == raw.raw_img.numel());
        if (raw.precomputed.is_valid()) {
            LFS_ASSERT(raw.precomputed.device() == lfs::core::Device::CUDA);
            (void)raw.precomputed.data_ptr();
            LFS_ASSERT(raw.precomputed.is_contiguous() && raw.precomputed.dtype() == lfs::core::DataType::Float32 &&
                       raw.precomputed.numel() == grad_out.numel() &&
                       raw.precomputed.data_ptr() != grad_out.data_ptr());
            const auto producer_stream = raw.precomputed.stream();
            const auto grad_out_producer_stream = grad_out.stream();
            grad_out.copy_from(raw.precomputed);
            const auto copy_stream = grad_out.stream();
            record_borrowed_loss_view_use(raw.precomputed, copy_stream, producer_stream);
            record_borrowed_loss_view_use(grad_out, copy_stream, grad_out_producer_stream);
            return;
        }
        dispatch_decoupled_raw_gradient</*Accumulate=*/false>(raw, grad_out);
    }

    void accumulate_decoupled_raw_gradient(const DecoupledRawGradient& raw, lfs::core::Tensor& grad_image) {
        LFS_ASSERT(grad_image.is_valid() && grad_image.device() == lfs::core::Device::CUDA);
        (void)grad_image.data_ptr();
        LFS_ASSERT(grad_image.is_contiguous() && grad_image.dtype() == lfs::core::DataType::Float32 &&
                   grad_image.numel() == raw.raw_img.numel());
        if (raw.precomputed.is_valid()) {
            LFS_ASSERT(raw.precomputed.device() == lfs::core::Device::CUDA);
            (void)raw.precomputed.data_ptr();
            LFS_ASSERT(raw.precomputed.is_contiguous() && raw.precomputed.dtype() == lfs::core::DataType::Float32 &&
                       raw.precomputed.numel() == grad_image.numel());
            const size_t n = grad_image.numel();
            const auto stream = lfs::core::getCurrentCUDAStream();
            const auto grad_producer_stream = grad_image.stream();
            // Bridge producer stream and order producer stream after this read so borrowed
            // scratch cannot be reused on another stream while accumulation is in flight.
            raw.precomputed.sync_to_stream(stream);
            grad_image.sync_to_stream(stream);
            if (grad_image.stream() != stream)
                grad_image.set_stream(stream);
            add_gradient_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
                grad_image.ptr<float>(), raw.precomputed.ptr<float>(), n);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim.decoupled_raw_precomputed");
            record_borrowed_loss_view_use(raw.precomputed, stream, raw.precomputed.stream());
            record_borrowed_loss_view_use(grad_image, stream, grad_producer_stream);
            return;
        }
        dispatch_decoupled_raw_gradient</*Accumulate=*/true>(raw, grad_image);
    }

    // ============================================================================
    // Masked Fused L1+SSIM Implementation
    // ============================================================================

    std::pair<lfs::core::Tensor, MaskedFusedL1SSIMContext> masked_fused_l1_ssim_forward(
        const lfs::core::Tensor& img1_input,
        const lfs::core::Tensor& img2_input,
        const lfs::core::Tensor& mask_input,
        float ssim_weight,
        MaskedFusedL1SSIMWorkspace& workspace, float denominator) {
        LFS_ASSERT(std::isfinite(denominator) && denominator >= 0.0f);

        constexpr float C1 = 0.01f * 0.01f;
        constexpr float C2 = 0.03f * 0.03f;

        validate_loss_weight(ssim_weight);
        auto prepared_images = prepare_loss_images(img1_input, img2_input);
        auto& img1 = prepared_images.prediction;
        auto& img2 = prepared_images.target;
        auto mask_2d = prepare_loss_mask(mask_input, img1);

        const int N = static_cast<int>(img1.shape()[0]);
        const int C = static_cast<int>(img1.shape()[1]);
        const int H = static_cast<int>(img1.shape()[2]);
        const int W = static_cast<int>(img1.shape()[3]);

        workspace.ensure_size(img1.shape().dims());

        const dim3 grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, N);
        const dim3 block(BLOCK_X, BLOCK_Y);

        const auto stream = lfs::core::getCurrentCUDAStream();
        dispatch_target_ptr(img2, [&](auto* img2_ptr) {
            using TargetT = std::remove_cv_t<std::remove_pointer_t<decltype(img2_ptr)>>;
            dispatch_mask_ptr(mask_2d, [&](auto* mask_ptr) {
                using MaskT = std::remove_cv_t<std::remove_pointer_t<decltype(mask_ptr)>>;
                const FloatImageView img1_view(img1);
                maskedFusedL1SSIMForwardCUDA<TargetT, MaskT><<<grid, block, 0, stream>>>(
                    H, W, C, C1, C2,
                    img1_view, img2_ptr, mask_ptr,
                    workspace.dm_dmu1.ptr<__half>(),
                    workspace.dm_dsigma1_sq.ptr<__half>(),
                    workspace.dm_dsigma12.ptr<__half>(),
                    workspace.ssim_map.ptr<float>(),
                    workspace.cs_map.is_valid() ? workspace.cs_map.ptr<float>() : nullptr);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim.masked_fused_l1_forward");

                launch_masked_fused_l1_ssim_mean_device(
                    img1_view,
                    img2_ptr,
                    workspace.ssim_map.ptr<float>(),
                    mask_ptr,
                    ssim_weight,
                    workspace.reduction_temp.ptr<float>(),
                    workspace.masked_loss.ptr<float>(),
                    workspace.mask_sum.ptr<float>(),
                    N, C, H, W,
                    stream, denominator);
            });
        });

        auto loss_scalar = workspace.masked_loss;
        const float mask_sum = denominator > 0.0f ? denominator : workspace.mask_sum.item<float>();

        MaskedFusedL1SSIMContext ctx{
            .img1 = img1,
            .img2 = img2,
            .mask = mask_2d,
            .dm_dmu1 = workspace.dm_dmu1,
            .dm_dsigma1_sq = workspace.dm_dsigma1_sq,
            .dm_dsigma12 = workspace.dm_dsigma12,
            .ssim_weight = ssim_weight,
            .mask_sum_value = mask_sum,
            .H = H,
            .W = W};

        return {loss_scalar, ctx};
    }

    void masked_fused_l1_ssim_value(
        const lfs::core::Tensor& corrected_input,
        const lfs::core::Tensor& raw_input,
        const lfs::core::Tensor& target_input,
        const lfs::core::Tensor& mask_input,
        float ssim_weight,
        MaskedL1SSIMValueWorkspace& workspace,
        const float denominator) {
        LFS_ASSERT(std::isfinite(denominator) && denominator >= 0.0f);
        constexpr float C1 = 0.01f * 0.01f;
        constexpr float C2 = 0.03f * 0.03f;

        validate_loss_weight(ssim_weight);
        auto prepared_images = prepare_loss_images(corrected_input, target_input);
        auto& corrected = prepared_images.prediction;
        auto& target = prepared_images.target;
        const bool decoupled = raw_input.is_valid() && raw_input.numel() > 0;
        lfs::core::Tensor raw;
        if (decoupled) {
            raw = prepare_loss_prediction(raw_input, "Raw loss image");
            LFS_ASSERT_MSG(raw.shape() == corrected.shape(), "Raw and corrected loss images must match");
        }
        auto mask_2d = prepare_loss_mask(mask_input, corrected);

        const int N = static_cast<int>(corrected.shape()[0]);
        const int C = static_cast<int>(corrected.shape()[1]);
        const int H = static_cast<int>(corrected.shape()[2]);
        const int W = static_cast<int>(corrected.shape()[3]);

        const lfs::core::TensorShape map_shape{static_cast<size_t>(N), 1, static_cast<size_t>(H),
                                               static_cast<size_t>(W)};
        if (!workspace.ssim_map.is_valid() || workspace.ssim_map.shape() != map_shape) {
            workspace.ssim_map = lfs::core::Tensor::empty(map_shape, lfs::core::Device::CUDA);
            workspace.reduction_temp = lfs::core::Tensor::empty({2048}, lfs::core::Device::CUDA);
            workspace.loss = lfs::core::Tensor::empty({1}, lfs::core::Device::CUDA);
            workspace.mask_sum = lfs::core::Tensor::empty({1}, lfs::core::Device::CUDA);
        } else {
            const auto s = lfs::core::getCurrentCUDAStream();
            for (auto* field : {&workspace.ssim_map, &workspace.reduction_temp, &workspace.loss, &workspace.mask_sum}) {
                if (field->is_valid() && field->stream() != s) {
                    field->sync_to_stream(s);
                    field->set_stream(s);
                }
            }
        }

        const dim3 grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, N);
        const dim3 block(BLOCK_X, BLOCK_Y);
        const auto stream = lfs::core::getCurrentCUDAStream();
        dispatch_target_ptr(target, [&](auto* target_ptr) {
            using TargetT = std::remove_cv_t<std::remove_pointer_t<decltype(target_ptr)>>;
            dispatch_mask_ptr(mask_2d, [&](auto* mask_ptr) {
                using MaskT = std::remove_cv_t<std::remove_pointer_t<decltype(mask_ptr)>>;
                const FloatImageView corrected_view(corrected);
                // Null partials and cs_map: the kernels write only the SSIM map.
                if (decoupled) {
                    maskedDecoupledFusedL1SSIMForwardCUDA<TargetT, MaskT><<<grid, block, 0, stream>>>(
                        H, W, C, C1, C2, ssim_weight,
                        corrected_view, FloatImageView(raw), target_ptr, mask_ptr,
                        nullptr, nullptr, nullptr, nullptr,
                        workspace.ssim_map.ptr<float>(),
                        nullptr);
                    LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim.masked_decoupled_fused_l1_value");
                } else {
                    maskedFusedL1SSIMForwardCUDA<TargetT, MaskT><<<grid, block, 0, stream>>>(
                        H, W, C, C1, C2,
                        corrected_view, target_ptr, mask_ptr,
                        nullptr, nullptr, nullptr,
                        workspace.ssim_map.ptr<float>(),
                        nullptr);
                    LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim.masked_fused_l1_value");
                }

                launch_masked_fused_l1_ssim_mean_device(
                    corrected_view,
                    target_ptr,
                    workspace.ssim_map.ptr<float>(),
                    mask_ptr,
                    ssim_weight,
                    workspace.reduction_temp.ptr<float>(),
                    workspace.loss.ptr<float>(),
                    workspace.mask_sum.ptr<float>(),
                    N, C, H, W,
                    stream, denominator);
            });
        });
        // A fixed denominator skips the mask sum; it is the normalization then.
        if (denominator > 0.0f)
            workspace.mask_sum.fill_(denominator, stream);
    }

    lfs::core::Tensor masked_fused_l1_ssim_backward(
        const MaskedFusedL1SSIMContext& ctx,
        MaskedFusedL1SSIMWorkspace& workspace) {

        validate_loss_context_images(ctx.img1, ctx.img2, ctx.H, ctx.W);
        validate_loss_weight(ctx.ssim_weight);
        LFS_ASSERT_MSG(std::isfinite(ctx.mask_sum_value) && ctx.mask_sum_value > 0.0f,
                       "Masked loss normalization must be positive and finite");
        const auto mask = prepare_loss_mask(ctx.mask, ctx.img1);
        workspace.ensure_size(ctx.img1.shape().dims());

        constexpr float C1 = 0.01f * 0.01f;
        constexpr float C2 = 0.03f * 0.03f;

        const size_t N = ctx.img1.shape()[0];
        const size_t C = ctx.img1.shape()[1];
        const float inv_mask_sum = 1.0f / ctx.mask_sum_value;

        const dim3 grid((ctx.W + BLOCK_X - 1) / BLOCK_X, (ctx.H + BLOCK_Y - 1) / BLOCK_Y, N);
        const dim3 block(BLOCK_X, BLOCK_Y);

        const auto stream = lfs::core::getCurrentCUDAStream();
        ctx.dm_dmu1.sync_to_stream(stream);
        ctx.dm_dsigma1_sq.sync_to_stream(stream);
        ctx.dm_dsigma12.sync_to_stream(stream);

        dispatch_target_ptr(ctx.img2, [&](auto* img2_ptr) {
            using TargetT = std::remove_cv_t<std::remove_pointer_t<decltype(img2_ptr)>>;
            dispatch_mask_ptr(mask, [&](auto* mask_ptr) {
                using MaskT = std::remove_cv_t<std::remove_pointer_t<decltype(mask_ptr)>>;
                maskedFusedL1SSIMBackwardCUDA<TargetT, MaskT, /*HasSigmaPartials=*/true>
                    <<<grid, block, 0, stream>>>(
                        ctx.ssim_weight, inv_mask_sum, ctx.H, ctx.W, static_cast<int>(C), C1, C2,
                        FloatImageView(ctx.img1), img2_ptr, mask_ptr,
                        workspace.grad_img.ptr<float>(),
                        ctx.dm_dmu1.ptr<__half>(), ctx.dm_dsigma1_sq.ptr<__half>(),
                        ctx.dm_dsigma12.ptr<__half>());
                LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim.masked_fused_l1_backward");
            });
        });
        bridge_borrowed_partials_back(
            stream, {&ctx.dm_dmu1, &ctx.dm_dsigma1_sq, &ctx.dm_dsigma12});

        return workspace.grad_img;
    }

    std::pair<lfs::core::Tensor, MaskedDecoupledFusedL1SSIMContext> masked_decoupled_fused_l1_ssim_forward(
        const lfs::core::Tensor& corrected_input,
        const lfs::core::Tensor& raw_input,
        const lfs::core::Tensor& gt_input,
        const lfs::core::Tensor& mask_input,
        float ssim_weight,
        MaskedDecoupledFusedL1SSIMWorkspace& workspace, float denominator) {
        LFS_ASSERT(std::isfinite(denominator) && denominator >= 0.0f);

        constexpr float C1 = 0.01f * 0.01f;
        constexpr float C2 = 0.03f * 0.03f;

        validate_loss_weight(ssim_weight);
        auto corrected = prepare_loss_prediction(corrected_input, "Corrected loss image");
        auto raw = prepare_loss_prediction(raw_input, "Raw loss image");
        auto gt = prepare_loss_target(gt_input, "Loss target");
        LFS_ASSERT_MSG(corrected.shape() == raw.shape() && corrected.shape() == gt.shape(),
                       lfs::core::detail::format_cuda_safe(
                           "Masked decoupled loss image shapes must match "
                           "(corrected={}, raw={}, target={})",
                           corrected.shape().str(), raw.shape().str(), gt.shape().str()));
        auto mask_2d = prepare_loss_mask(mask_input, corrected);

        const int N = static_cast<int>(corrected.shape()[0]);
        const int C = static_cast<int>(corrected.shape()[1]);
        const int H = static_cast<int>(corrected.shape()[2]);
        const int W = static_cast<int>(corrected.shape()[3]);

        workspace.ensure_size(corrected.shape().dims());

        const dim3 grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, N);
        const dim3 block(BLOCK_X, BLOCK_Y);

        const auto stream = lfs::core::getCurrentCUDAStream();
        dispatch_target_ptr(gt, [&](auto* gt_ptr) {
            using TargetT = std::remove_cv_t<std::remove_pointer_t<decltype(gt_ptr)>>;
            dispatch_mask_ptr(mask_2d, [&](auto* mask_ptr) {
                using MaskT = std::remove_cv_t<std::remove_pointer_t<decltype(mask_ptr)>>;
                const FloatImageView corrected_view(corrected);
                maskedDecoupledFusedL1SSIMForwardCUDA<TargetT, MaskT><<<grid, block, 0, stream>>>(
                    H, W, C, C1, C2, ssim_weight,
                    corrected_view, FloatImageView(raw), gt_ptr, mask_ptr,
                    workspace.app_dm_dmu1.ptr<__half>(),
                    workspace.raw_dm_dmu1.ptr<__half>(),
                    workspace.raw_dm_dsigma1_sq.ptr<__half>(),
                    workspace.raw_dm_dsigma12.ptr<__half>(),
                    workspace.ssim_map.ptr<float>(),
                    workspace.cs_map.is_valid() ? workspace.cs_map.ptr<float>() : nullptr);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim.masked_decoupled_fused_l1_forward");

                launch_masked_fused_l1_ssim_mean_device(
                    corrected_view,
                    gt_ptr,
                    workspace.ssim_map.ptr<float>(),
                    mask_ptr,
                    ssim_weight,
                    workspace.reduction_temp.ptr<float>(),
                    workspace.masked_loss.ptr<float>(),
                    workspace.mask_sum.ptr<float>(),
                    N, C, H, W,
                    stream, denominator);
            });
        });

        auto loss_scalar = workspace.masked_loss;
        const float mask_sum = denominator > 0.0f ? denominator : workspace.mask_sum.item<float>();

        MaskedDecoupledFusedL1SSIMContext ctx{
            .corrected_img = corrected,
            .raw_img = raw,
            .gt_img = gt,
            .mask = mask_2d,
            .app_dm_dmu1 = workspace.app_dm_dmu1,
            .raw_dm_dmu1 = workspace.raw_dm_dmu1,
            .raw_dm_dsigma1_sq = workspace.raw_dm_dsigma1_sq,
            .raw_dm_dsigma12 = workspace.raw_dm_dsigma12,
            .ssim_weight = ssim_weight,
            .mask_sum_value = mask_sum,
            .H = H,
            .W = W};

        return {loss_scalar, ctx};
    }

    DecoupledGradients masked_decoupled_fused_l1_ssim_backward(
        const MaskedDecoupledFusedL1SSIMContext& ctx,
        MaskedDecoupledFusedL1SSIMWorkspace& workspace) {

        validate_loss_context_images(ctx.corrected_img, ctx.gt_img, ctx.H, ctx.W);
        validate_loss_context_images(ctx.raw_img, ctx.gt_img, ctx.H, ctx.W);
        validate_loss_weight(ctx.ssim_weight);
        LFS_ASSERT_MSG(std::isfinite(ctx.mask_sum_value) && ctx.mask_sum_value > 0.0f,
                       "Masked loss normalization must be positive and finite");
        const auto mask = prepare_loss_mask(ctx.mask, ctx.corrected_img);
        workspace.ensure_size(ctx.corrected_img.shape().dims());

        constexpr float C1 = 0.01f * 0.01f;
        constexpr float C2 = 0.03f * 0.03f;

        const size_t N = ctx.corrected_img.shape()[0];
        const size_t C = ctx.corrected_img.shape()[1];
        const float inv_mask_sum = 1.0f / ctx.mask_sum_value;

        const dim3 grid((ctx.W + BLOCK_X - 1) / BLOCK_X, (ctx.H + BLOCK_Y - 1) / BLOCK_Y, N);
        const dim3 block(BLOCK_X, BLOCK_Y);

        const auto stream = lfs::core::getCurrentCUDAStream();
        ctx.app_dm_dmu1.sync_to_stream(stream);

        dispatch_target_ptr(ctx.gt_img, [&](auto* gt_ptr) {
            using TargetT = std::remove_cv_t<std::remove_pointer_t<decltype(gt_ptr)>>;
            dispatch_mask_ptr(mask, [&](auto* mask_ptr) {
                using MaskT = std::remove_cv_t<std::remove_pointer_t<decltype(mask_ptr)>>;
                maskedFusedL1SSIMBackwardCUDA<TargetT, MaskT, /*HasSigmaPartials=*/false>
                    <<<grid, block, 0, stream>>>(
                        ctx.ssim_weight, inv_mask_sum, ctx.H, ctx.W, static_cast<int>(C), C1, C2,
                        FloatImageView(ctx.corrected_img), gt_ptr, mask_ptr,
                        workspace.grad_corrected.ptr<float>(),
                        ctx.app_dm_dmu1.ptr<__half>(),
                        /*dm_dsigma1_sq=*/nullptr,
                        /*dm_dsigma12=*/nullptr);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim.masked_decoupled_fused_l1_backward");
            });
        });
        bridge_borrowed_partials_back(stream, {&ctx.app_dm_dmu1});

        return DecoupledGradients{.grad_corrected = workspace.grad_corrected};
    }

    // Fused SSIM map [1, C, H, W] → error map [H, W]
    // error_map[i] = max(0, 1 - mean_c(ssim_map[c, i]))
    namespace {
        __global__ void ssim_to_error_map_kernel(
            const float* __restrict__ ssim_map,
            float* __restrict__ error_map,
            int C, int H, int W, bool square) {

            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            int HW = H * W;
            if (idx >= HW)
                return;

            float sum = 0.0f;
            for (int c = 0; c < C; ++c) {
                sum += ssim_map[c * HW + idx];
            }
            float inv_c = 1.0f / static_cast<float>(C);
            const float err = fmaxf(1.0f - sum * inv_c, 0.0f);
            error_map[idx] = square ? err * err : err;
        }

        __global__ void ssim_to_error_map_inplace_kernel(
            float* __restrict__ map,
            int HW, bool square) {

            const int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= HW)
                return;
            const float err = fmaxf(1.0f - map[idx], 0.0f);
            map[idx] = square ? err * err : err;
        }
    } // namespace

    void launch_ssim_to_error_map(
        const lfs::core::Tensor& ssim_map,
        lfs::core::Tensor& error_map,
        const bool square) {

        LFS_ASSERT_MSG(ssim_map.is_valid() && ssim_map.device() == lfs::core::Device::CUDA &&
                           ssim_map.dtype() == lfs::core::DataType::Float32 &&
                           ssim_map.ndim() == 4 &&
                           ssim_map.shape()[0] == 1 && ssim_map.shape()[1] > 0 &&
                           ssim_map.shape()[2] > 0 && ssim_map.shape()[3] > 0,
                       lfs::core::detail::format_cuda_safe(
                           "SSIM map must be Float32 CUDA [1,C,H,W] (shape={})",
                           ssim_map.is_valid() ? ssim_map.shape().str() : "<invalid>"));
        (void)ssim_map.data_ptr();
        LFS_ASSERT_MSG(ssim_map.is_contiguous(),
                       lfs::core::detail::format_cuda_safe(
                           "SSIM map must be contiguous Float32 CUDA [1,C,H,W] (shape={})",
                           ssim_map.shape().str()));

        const int C = static_cast<int>(ssim_map.shape()[1]);
        const int H = static_cast<int>(ssim_map.shape()[2]);
        const int W = static_cast<int>(ssim_map.shape()[3]);
        const int HW = H * W;

        LFS_ASSERT_MSG(error_map.is_valid() && error_map.device() == lfs::core::Device::CUDA &&
                           error_map.dtype() == lfs::core::DataType::Float32 &&
                           error_map.ndim() == 2 &&
                           error_map.shape()[0] == static_cast<size_t>(H) &&
                           error_map.shape()[1] == static_cast<size_t>(W),
                       lfs::core::detail::format_cuda_safe(
                           "SSIM error map must be Float32 CUDA [H,W] "
                           "(map={}, expected=[{}, {}])",
                           error_map.is_valid() ? error_map.shape().str() : "<invalid>", H, W));
        (void)error_map.data_ptr();
        LFS_ASSERT_MSG(error_map.is_contiguous(),
                       lfs::core::detail::format_cuda_safe(
                           "SSIM error map must be contiguous Float32 CUDA [H,W] "
                           "(map={}, expected=[{}, {}])",
                           error_map.shape().str(), H, W));

        constexpr int THREADS = 256;
        dim3 grid((HW + THREADS - 1) / THREADS);
        dim3 block(THREADS);
        const auto stream = lfs::core::getCurrentCUDAStream();
        const auto ssim_producer_stream = ssim_map.stream();
        const auto error_producer_stream = error_map.stream();
        ssim_map.sync_to_stream(stream);
        error_map.sync_to_stream(stream);
        if (error_map.stream() != stream)
            error_map.set_stream(stream);

        if (C == 1 && ssim_map.data_ptr() == error_map.data_ptr()) {
            ssim_to_error_map_inplace_kernel<<<grid, block, 0, stream>>>(
                error_map.ptr<float>(), HW, square);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim.to_error_map");
        } else {
            LFS_ASSERT_MSG(ssim_map.data_ptr() != error_map.data_ptr(),
                           "Multi-channel SSIM to error map conversion cannot alias input and output");
            ssim_to_error_map_kernel<<<grid, block, 0, stream>>>(
                ssim_map.ptr<float>(),
                error_map.ptr<float>(),
                C, H, W, square);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim.to_error_map");
        }
        record_borrowed_loss_view_use(ssim_map, stream, ssim_producer_stream);
        if (error_map.data_ptr() != ssim_map.data_ptr())
            record_borrowed_loss_view_use(error_map, stream, error_producer_stream);
    }

    // =========================================================================
    // Blur-tolerant SSIM (MRNF)
    // =========================================================================
    // G is a normalised Gaussian blur over the kept pixels: G v = n * T(keep v) with n = 1 / T(keep), T the separable
    // taps of the photo's blur sigma (radius R <= HALO). Three passes over 16 x 16 pixel blocks:
    //   forward:  the sharp window moments, then G corrected and G raw over the SSIM tile (blurred in shared memory)
    //             and the blurred moments with the same photo statistics; the soft-maximum map the loss reduces, the
    //             sharp SSIM map, the blend's contrast-structure map and fp16 partials of both branches;
    //   branch:   the blurred branch's backward at G raw, times the pixel's weight * n (fp16);
    //   gradient: both images' gradients, the sharp backward plus the adjoint T of the branch pass.
    namespace {
        constexpr int BT_THREADS = BLOCK_X * BLOCK_Y;

        // Centre-first normalised taps of a blur sigma in (0, 1.5]: radius ceil(3 sigma) <= HALO.
        struct BlurTaps {
            float weight[HALO + 1];
            int radius;
            __device__ float operator()(const int d) const { return weight[d < 0 ? -d : d]; }
        };

        BlurTaps blur_taps(const float sigma) {
            if (sigma == 0.f)
                return {.weight = {1.f}, .radius = 1};
            LFS_ASSERT_MSG(std::isfinite(sigma) && sigma > 0.0f && sigma <= BLUR_TOLERANT_SSIM_MAX_SIGMA,
                           "Blur-tolerant SSIM sigma must be within (0, 1.5]");
            BlurTaps taps{.weight = {}, .radius = static_cast<int>(std::ceil(3.0 * sigma))};
            double raw[HALO + 1] = {}, sum = 0.0;
            for (int d = 0; d <= taps.radius; ++d) {
                raw[d] = std::exp(-0.5 * d * d / (static_cast<double>(sigma) * sigma));
                sum += d == 0 ? raw[d] : 2.0 * raw[d];
            }
            for (int d = 0; d <= taps.radius; ++d)
                taps.weight[d] = static_cast<float>(raw[d] / sum);
            return taps;
        }

        template <typename Fn>
        void dispatch_blur_radius(const int radius, Fn&& fn) {
            switch (radius) {
            case 1: fn(std::integral_constant<int, 1>{}); break;
            case 2: fn(std::integral_constant<int, 2>{}); break;
            case 3: fn(std::integral_constant<int, 3>{}); break;
            case 4: fn(std::integral_constant<int, 4>{}); break;
            case 5: fn(std::integral_constant<int, 5>{}); break;
            default: LFS_ASSERT_MSG(false, "Blur radius must be within [1, 5]");
            }
        }

        struct WindowTaps { // the SSIM window
            __device__ float operator()(const int d) const { return cGauss[HALO + d]; }
        };

        // All image addressing stays global. Only derivatives use a compact plane.
        struct BlurBand {
            int first_row, pixels, output_row;

            __device__ int index(int plane, int pixel, int width) const {
                return plane * pixels + pixel - first_row * width;
            }
        };

        struct alignas(8) Half4 { // the four partials of one pixel
            __half2 lo, hi;
        };

        // raw mean, raw sigma^2, raw sigma12, corrected mean of the sharp branch
        struct Partials {
            Half4* narrow;
            // Independent centers can exceed the local window mass by an
            // arbitrary factor. Keep their derivatives in float throughout.
            float4* wide;
            float4* wide_blur;
            float2* wide_vu;
        };

        // One 64-bit access per pixel.
        __device__ __forceinline__ void store(Half4* const p, const float (&v)[4]) {
            const Half4 h{__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
            *reinterpret_cast<uint2*>(p) = reinterpret_cast<const uint2&>(h);
        }
        __device__ __forceinline__ float4 load(const Half4* const p) {
            const uint2 bits = *reinterpret_cast<const uint2*>(p);
            const Half4& h = reinterpret_cast<const Half4&>(bits);
            return make_float4(__low2float(h.lo), __high2float(h.lo), __low2float(h.hi), __high2float(h.hi));
        }

        __device__ __forceinline__ void unpack(const float a, float (&v)[1]) { v[0] = a; }
        __device__ __forceinline__ void unpack(const float2 a, float (&v)[2]) { v[0] = a.x, v[1] = a.y; }
        __device__ __forceinline__ void unpack(const float4 a, float (&v)[4]) { v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w; }
        __device__ __forceinline__ float pack(const float (&a)[1]) { return a[0]; }
        __device__ __forceinline__ float2 pack(const float (&a)[2]) { return make_float2(a[0], a[1]); }
        __device__ __forceinline__ float4 pack(const float (&a)[4]) { return make_float4(a[0], a[1], a[2], a[3]); }

        // Block-local pixel coordinates ((0, 0) is the block's first pixel) and the pixel weights.
        template <bool Masked, typename MaskT>
        struct BtBlock {
            int H, W, x0, y0;
            const MaskT* mask;
            __device__ BtBlock(const int H, const int W, const MaskT* mask, int first_row)
                : H(H), W(W), x0(blockIdx.x * BLOCK_X), y0(first_row + blockIdx.y * BLOCK_Y), mask(mask) {}
            __device__ bool inside(const int y, const int x) const { return y0 + y >= 0 && y0 + y < H && x0 + x >= 0 && x0 + x < W; }
            __device__ int index(const int y, const int x) const { return (y0 + y) * W + x0 + x; }
            // The loss weight of a pixel (the blur keeps the pixels above 0): the mask, or 1 inside the image.
            __device__ float weight(const int y, const int x) const {
                if (!inside(y, x))
                    return 0.f;
                if constexpr (Masked)
                    return mask_value(mask, index(y, x));
                return 1.f;
            }
            // Whether a window centre has partials: masked partials carry their own window weights; unmasked, the
            // valid padding counts only centres 5 pixels or more inside the border.
            __device__ bool valid(const int y, const int x) const {
                const int gy = y0 + y, gx = x0 + x;
                return inside(y, x) && (Masked || ((H <= 10 || (gy >= 5 && gy < H - 5)) && (W <= 10 || (gx >= 5 && gx < W - 5))));
            }
        };

        // fn(y, x) over the Rows x Cols region from block-local (Y0, X0), row-major with a column per thread.
        template <int Rows, int Cols, int Y0, int X0, typename Fn>
        __device__ __forceinline__ void for_region(const Fn& fn) {
            constexpr int step = BT_THREADS / Cols;
            const int t = threadIdx.y * BLOCK_X + threadIdx.x, r = t / Cols, x = X0 + t % Cols;
#pragma unroll
            for (int k = 0; k < (Rows + step - 1) / step; ++k)
                if (t < step * Cols && r + k * step < Rows)
                    fn(Y0 + r + k * step, x);
        }

        // One pass of a separable filter over the Rows x Cols outputs at array position (Y0, X0): store(y, x, sums)
        // takes the K sums of tap(d) * sample(the output + d along the axis) over |d| <= R; sample(y, x, v) reads the
        // K inputs at (y, x). A thread takes a strip of S outputs along the axis and reads each input once for all of
        // them; neighbouring threads take neighbouring strips across the axis (rows of a horizontal pass: an odd row
        // pitch keeps them on distinct banks).
        template <int K, int R, int S, bool Vertical, int Y0, int X0, int Rows, int Cols, typename Tap, typename Sample,
                  typename Store>
        __device__ __forceinline__ void filter_pass(const Tap tap, const Sample& sample, const Store& store) {
            static_assert((Vertical ? Rows : Cols) % S == 0, "Strips must tile the filter axis");
            constexpr int across = Vertical ? Cols : Rows;
            for (int i = threadIdx.y * BLOCK_X + threadIdx.x; i < Rows * Cols / S; i += BT_THREADS) {
                const int a = i % across, b = i / across * S;
                const int y = Y0 + (Vertical ? b : a), x = X0 + (Vertical ? a : b);
                float acc[S][K] = {};
#pragma unroll
                for (int j = 0; j < S + 2 * R; ++j) {
                    float v[K];
                    sample(Vertical ? y + j - R : y, Vertical ? x : x + j - R, v);
#pragma unroll
                    for (int s = 0; s < S; ++s)
                        if (j - s >= 0 && j - s <= 2 * R)
#pragma unroll
                            for (int k = 0; k < K; ++k)
                                acc[s][k] += tap(j - s - R) * v[k];
                }
#pragma unroll
                for (int s = 0; s < S; ++s)
                    store(Vertical ? y + s : y, Vertical ? x : x + s, acc[s]);
            }
        }

        // A separable filter of the K planes of `source` over the Rows x Cols outputs at array position (R, R): rows
        // into `rows` (strips of 2), then columns (strips of SV) into store(y, x, sums) at output position (y, x).
        // `rows` is column-major with an odd pitch, [Cols][Rows + 2 R + 1]: a warp writes one column and reads one row.
        template <int K, int R, int SV, int Rows, int Cols, typename Tap, typename Source, typename RowSums, typename Store>
        __device__ __forceinline__ void separable(const Tap tap, const Source& source, RowSums& rows, const Store& store) {
            filter_pass<K, R, 2, false, 0, R, Rows + 2 * R, Cols>(
                tap, [&](const int y, const int x, float(&v)[K]) { unpack(source[y][x], v); },
                [&](const int y, const int x, const float(&a)[K]) { rows[x - R][y] = pack(a); });
            __syncthreads();
            filter_pass<K, R, SV, true, R, 0, Rows, Cols>(
                tap, [&](const int y, const int x, float(&v)[K]) { unpack(rows[x][y], v); },
                [&](const int y, const int x, const float(&a)[K]) { store(y - R, x, a); });
        }

        // Row sums of the window moments, column-major for conflict-free row writes and column reads.
        template <int K>
        struct MomentRows {
            float4 a[BLOCK_X][SHARED_Y + 1];
            float b[BLOCK_X][SHARED_Y + 1];
        };
        template <>
        struct MomentRows<4> {
            float4 a[BLOCK_X][SHARED_Y + 1];
        };

        template <bool Weighted, int K, int Pitch, typename Sample>
        __device__ __forceinline__ void moment_rows(MomentRows<K>& rows, const float (&weights)[SHARED_Y][Pitch], const Sample& sample) {
            filter_pass<K, HALO, 4, false, 0, HALO, SHARED_Y, BLOCK_X>(
                WindowTaps{}, [&](const int r, const int q, float(&v)[K]) {
                    sample(r, q, v);
                    if constexpr (Weighted) {
                        const float w = weights[r][q];
#pragma unroll
                        for (int k = 0; k < K; ++k)
                            v[k] *= w;
                    } },
                [&](const int y, const int x, const float(&a)[K]) {
                    rows.a[x - HALO][y] = make_float4(a[0], a[1], a[2], a[3]);
                    if constexpr (K == 5)
                        rows.b[x - HALO][y] = a[4]; });
        }

        // K window moments (4 or 5) at this thread's pixel from sample(r, q, v) at SSIM tile positions, each sample
        // times its window weight. unit_weights, the same for the whole block, skips the weights when all are one.
        template <bool Masked, int K, int Pitch, typename Sample>
        __device__ __forceinline__ void window_moments(MomentRows<K>& rows, const float (&weights)[SHARED_Y][Pitch], const bool unit_weights,
                                                       const Sample& sample, const float inv_window, float (&m)[K]) {
            if (!Masked || unit_weights)
                moment_rows<false>(rows, weights, sample);
            else
                moment_rows<Masked>(rows, weights, sample);
            __syncthreads();
            filter_pass<K, HALO, 1, true, HALO, 0, BLOCK_Y, BLOCK_X>(
                WindowTaps{}, [&](const int y, const int x, float(&v)[K]) {
                    unpack(rows.a[x][y], reinterpret_cast<float (&)[4]>(v));
                    if constexpr (K == 5)
                        v[4] = rows.b[x][y]; },
                [&](int, int, const float(&a)[K]) {
#pragma unroll
                    for (int k = 0; k < K; ++k)
                        m[k] = a[k] * inv_window; });
            __syncthreads();
        }

        // One decoupled SSIM branch from window means (luminance of mc, contrast-structure of the raw render), as
        // decoupledFusedL1SSIMForwardCUDA: returns S, writes cs and the partials in Partials order.
        __device__ __forceinline__ float bt_branch(const float mc, const float mr, const float mrr, const float my,
                                                   const float myy, const float mry, const float ssim_weight, float& cs,
                                                   float (&p)[4]) {
            constexpr float C1 = 0.01f * 0.01f, C2 = 0.03f * 0.03f;
            const float A = mc * mc + my * my + C1;
            const float Cn = 2.f * mc * my + C1;
            const float lum = Cn / A;
            const float B = (mrr - mr * mr) + (myy - my * my) + C2;
            const float D = 2.f * (mry - mr * my) + C2;
            cs = D / B;
            const float ds1 = ssim_weight * (-(lum * D) / (B * B));
            const float ds12 = ssim_weight * ((2.f * lum) / B);
            p[0] = ds1 * (-2.f * mr) + ds12 * (-my);
            p[1] = ds1;
            p[2] = ds12;
            p[3] = cs * (2.f * (my * A - mc * Cn) / (A * A));
            return lum * cs;
        }

        // Forward: both branches from the same photo window statistics and their soft maximum. A photo window flatter
        // than BLUR_TOLERANT_SSIM_FLAT_VARIANCE keeps the sharp branch alone. The plain loss (Decoupled false) has one
        // render, so it blurs one plane and takes its luminance from the raw means. blend_map covers the band only.
        template <bool Decoupled, bool Masked, int R, typename TargetT, typename MaskT>
        __global__ void __launch_bounds__(BT_THREADS) blurTolerantForwardCUDA(
            const int H, const int W, const int CH, const float ssim_weight, const FloatImageView xc,
            const FloatImageView xr, const TargetT* __restrict__ y, const MaskT* mask, const float* centers,
            const BlurBand band, const BlurTaps taps, const Partials sharp, Half4* __restrict__ blurred, float* __restrict__ ssim_map,
            float* __restrict__ cs_map, float* __restrict__ blend_map) {
            constexpr int E = SHARED_X + 2 * R; // the SSIM tile and the blur's reach
            constexpr int K = Decoupled ? 2 : 1, M = Decoupled ? 5 : 4;
            using Render = std::conditional_t<Decoupled, float2, float>; // corrected, raw; or the one render
            const BtBlock<Masked, MaskT> at(H, W, mask, band.first_row);
            const int b = blockIdx.z, num_pix = H * W, pix = at.index(threadIdx.y, threadIdx.x);
            const bool in_image = at.inside(threadIdx.y, threadIdx.x);
            if constexpr (Masked) {
                const bool counts = in_image && (centers ? centers[pix] : mask_value(mask, pix)) != 0.f;
                if (!__syncthreads_or(counts)) { // no loss term in the block
                    for (int c = 0; in_image && c < CH; ++c) {
                        const int q = band.index(b * CH + c, pix, W);
                        if (sharp.wide) {
                            sharp.wide[q] = sharp.wide_blur[q] = make_float4(0, 0, 0, 0);
                            continue;
                        }
                        store(sharp.narrow + q, {0.f, 0.f, 0.f, 0.f});
                        store(blurred + q, {0.f, 0.f, 0.f, 0.f});
                    }
                    if (in_image) {
                        const int out_idx = b * num_pix + pix;
                        if (ssim_map)
                            ssim_map[out_idx] = 1.f;
                        if (cs_map)
                            cs_map[out_idx] = 1.f;
                        blend_map[band.index(b, pix, W)] = 1.f;
                    }
                    return;
                }
            }
            __shared__ Render source[E][E + 1]; // keep render; G render over the tile once blurred
            __shared__ float photo[SHARED_Y][SHARED_X + 1];
            __shared__ float support[SHARED_Y][SHARED_X];     // n
            __shared__ float weights[SHARED_Y][SHARED_X + 1]; // window weights (masked loss)
            __shared__ bool keep[E][E + 1];
            __shared__ union {
                Render rows[SHARED_X][E + 1];
                float keep_rows[SHARED_X][E + 1];
                MomentRows<M> moments;
                float mask_scratch[CONV_Y][CONV_X][1];
            } s;

            // The blur's reach holds the SSIM tile, so one read of the mask gives the kept pixels and the window weights.
            float inv_scale = 1.f; // as load_mask_window; independent centres need the weights unscaled
            if constexpr (Masked) {
                if (!centers)
                    inv_scale = 1.f / fmaxf(1.f, mask_value(mask, at.index(min(BLOCK_Y / 2, H - 1 - at.y0), min(BLOCK_X / 2, W - 1 - at.x0))));
            }
            bool region_kept = true, all_one = true;
            for_region<E, E, -HALO - R, -HALO - R>([&](const int yy, const int xx) {
                const bool inside = at.inside(yy, xx);
                float m = inside ? 1.f : 0.f;
                if constexpr (Masked) {
                    if (inside)
                        m = mask_value(mask, at.index(yy, xx));
                    const int r = yy + HALO, q = xx + HALO;
                    if (r >= 0 && r < SHARED_Y && q >= 0 && q < SHARED_X) {
                        const float w = (inside || centers ? m : 1.f) * inv_scale;
                        weights[r][q] = w;
                        all_one = all_one && w == 1.f;
                    }
                }
                keep[yy + HALO + R][xx + HALO + R] = m > 0.f;
                region_kept = region_kept && m > 0.f;
            });
            float inv_window = 1.f, center = 1.f;
            bool full_support = true;
            if constexpr (Masked) {
                inv_window = window_mass_reciprocal(weights, s.mask_scratch, all_one, full_support);
                center = centers && in_image ? centers[pix] : weights[threadIdx.y + HALO][threadIdx.x + HALO];
            }
            const bool all_kept = __syncthreads_and(region_kept); // n = 1 when the blur's reach is all kept
            if (!all_kept)
                separable<1, R, 2, SHARED_Y, SHARED_X>(taps, keep, s.keep_rows, [&](const int r, const int q, const float(&a)[1]) {
                    support[r][q] = at.inside(r - HALO, q - HALO) && a[0] > 1.0e-30f ? 1.f / a[0] : 0.f;
                });

            float ssim_sum = 0.f, blend_sum = 0.f, cs_sum = 0.f;
            for (int c = 0; c < CH; ++c) {
                const int plane = (b * CH + c) * num_pix;
                __syncthreads();
                for_region<E, E, -HALO - R, -HALO - R>([&](const int yy, const int xx) {
                    const auto g = static_cast<size_t>(plane + at.index(yy, xx));
                    const int r = yy + HALO + R, q = xx + HALO + R;
                    const bool kept = all_kept || keep[r][q];
                    if constexpr (Decoupled)
                        source[r][q] = kept ? make_float2(xc.load(g), xr.load(g)) : make_float2(0.f, 0.f);
                    else
                        source[r][q] = kept ? xr.load(g) : 0.f;
                });
                for_region<SHARED_Y, SHARED_X, -HALO, -HALO>([&](const int yy, const int xx) {
                    photo[yy + HALO][xx + HALO] = at.inside(yy, xx) ? pixel_value(y, plane + at.index(yy, xx)) : 0.f;
                });
                __syncthreads();
                // Sharp moments: raw, raw^2, raw photo, photo; blurred: photo^2, G raw, (G raw)^2, G raw photo; each
                // followed by the corrected mean of the decoupled loss.
                float ms[M], mb[M];
                window_moments<Masked>(s.moments, weights, full_support, [&](const int r, const int q, float(&v)[M]) {
                    float x[K];
                    unpack(source[r + R][q + R], x);
                    const float py = photo[r][q], raw = x[K - 1];
                    v[0] = raw, v[1] = raw * raw, v[2] = raw * py, v[3] = py;
                    if constexpr (Decoupled)
                        v[4] = x[0]; }, inv_window, ms);
                separable<K, R, 2, SHARED_Y, SHARED_X>(taps, source, s.rows, [&](const int r, const int q, const float(&a)[K]) {
                    const float n = all_kept ? 1.f : support[r][q];
                    float g[K];
#pragma unroll
                    for (int k = 0; k < K; ++k)
                        g[k] = a[k] * n;
                    source[r + R][q + R] = pack(g);
                });
                __syncthreads();
                window_moments<Masked>(s.moments, weights, full_support, [&](const int r, const int q, float(&v)[M]) {
                    float g[K];
                    unpack(source[r + R][q + R], g);
                    const float py = photo[r][q], raw = g[K - 1];
                    v[0] = py * py, v[1] = raw, v[2] = raw * raw, v[3] = raw * py;
                    if constexpr (Decoupled)
                        v[4] = g[0]; }, inv_window, mb);
                if (!in_image)
                    continue;
                float p0[4], p1[4], cs0, cs1;
                const float s0 = bt_branch(ms[Decoupled ? 4 : 0], ms[0], ms[1], ms[3], mb[0], ms[2], ssim_weight, cs0, p0);
                const float s1 = bt_branch(mb[Decoupled ? 4 : 1], mb[1], mb[2], ms[3], mb[0], mb[3], ssim_weight, cs1, p1);
                // Recenter the split derivatives to reduce cancellation.
                if (centers) {
                    p0[0] += p0[1] + .5f * p0[2];
                    p1[0] += p1[1] + .5f * p1[2];
                }
                const float d = BLUR_TOLERANT_SSIM_TEMPERATURE * (s0 - s1), e = expf(-fabsf(d));
                const float high = 1.f / (1.f + e), low = e * high;                                                  // the soft-max weights of the larger, smaller branch
                const bool flat = taps.weight[0] == 1.f || mb[0] - ms[3] * ms[3] < BLUR_TOLERANT_SSIM_FLAT_VARIANCE; // flat photo window: plain SSIM
                const float w0 = flat ? 1.f : (d >= 0.f ? high : low), w1 = flat ? 0.f : (d >= 0.f ? low : high);
                ssim_sum += s0;
                blend_sum += flat ? s0 : fmaxf(s0, s1) + (log1pf(e) - 0.69314718055994531f) / BLUR_TOLERANT_SSIM_TEMPERATURE;
                cs_sum += w0 * cs0 + w1 * cs1;
                // Partial scaling as the masked decoupled kernels: the masked raw mean partial is stored / 16.
                const int q = band.index(b * CH + c, pix, W);
                const float dw = center * inv_window;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float scale = Masked && k == 0 ? dw * (1.f / 16.f) : dw;
                    p0[k] *= w0 * scale;
                    p1[k] *= w1 * scale * (k == 3 ? ssim_weight : 1.f);
                }
                if (sharp.wide) {
                    sharp.wide[q] = make_float4(p0[0], p0[1], p0[2], p0[3]);
                    sharp.wide_blur[q] = make_float4(p1[0], p1[1], p1[2], p1[3]);
                } else {
                    store(sharp.narrow + q, p0);
                    store(blurred + q, p1);
                }
            }
            if (in_image) {
                const float inv_c = 1.f / static_cast<float>(CH);
                const bool kept = !Masked || center > 0.f;
                const int out_idx = b * num_pix + pix;
                if (ssim_map)
                    ssim_map[out_idx] = kept ? ssim_sum * inv_c : 1.f;
                if (cs_map)
                    cs_map[out_idx] = kept ? cs_sum * inv_c : 1.f;
                blend_map[band.index(b, pix, W)] = kept ? blend_sum * inv_c : 1.f;
            }
        }

        // Backward: the window adjoint of the partials and T of the keep raw or v, u planes per channel, then per pixel
        //   branch (Gradient false): the blurred branch's backward at G raw = T(keep raw) / T(keep) and the photo,
        //     times weight * n: v, u for the corrected image and the raw render (fp16);
        //   gradient: the sharp backward (SSIM weight sw, L1 1 - sw) plus keep * T(v) and keep * T(u); without out_r
        //     both images' gradients go to out_c (the plain loss).
        template <bool Gradient, bool Masked, int R, typename TargetT, typename MaskT>
        __global__ void __launch_bounds__(BT_THREADS, 4) blurTolerantBackwardCUDA(
            const int H, const int W, const int CH, const float sw, const float chain, const FloatImageView xc,
            const FloatImageView xr, const TargetT* __restrict__ y, const MaskT* mask, const float* centers,
            const BlurBand band, const BlurTaps taps, const Partials sharp, const Half4* __restrict__ blurred, __half2* __restrict__ vu,
            float* __restrict__ out_c, float* __restrict__ out_r) {
            constexpr int F = BLOCK_X + 2 * R;
            const BtBlock<Masked, MaskT> at(H, W, mask, band.output_row);
            const int b = blockIdx.z, num_pix = H * W, pix = at.index(threadIdx.y, threadIdx.x);
            const bool in_image = at.inside(threadIdx.y, threadIdx.x);
            const float center = at.weight(threadIdx.y, threadIdx.x);
            // Independent centre weights can contribute L1 even without a valid SSIM window.
            const bool needs_l1 = Gradient && centers && sw < 1.f && in_image && centers[pix] != 0.f;
            if (Masked && !__syncthreads_or(center != 0.f || needs_l1)) {
                for (int c = 0; in_image && c < CH; ++c) {
                    const int q = Gradient ? (b * CH + c) * num_pix + pix : band.index(b * CH + c, pix, W);
                    if (!Gradient && sharp.wide)
                        sharp.wide_vu[q] = make_float2(0, 0);
                    else if (!Gradient)
                        vu[q] = __float2half2_rn(0.f);
                    else if (out_r)
                        out_c[q] = out_r[q] = 0.f;
                    else
                        out_c[q] = 0.f;
                }
                return;
            }
            __shared__ float4 data[SHARED_Y][SHARED_X + 1]; // the partials
            __shared__ float4 conv[BLOCK_X][SHARED_Y + 1];
            constexpr int K = Gradient ? 2 : 1;
            using Source = std::conditional_t<Gradient, float2, float>; // v, u; or keep raw
            __shared__ Source source[F][F + 1];
            __shared__ Source rows[BLOCK_X][F + 1];
            __shared__ bool keep[Gradient ? 1 : F][F + 1];
            bool all_kept = true; // the branch's blur window: n = 1
            float n = 1.f;
            if constexpr (!Gradient) {
                for_region<F, F, -R, -R>([&](const int yy, const int xx) {
                    const bool kept = at.weight(yy, xx) > 0.f;
                    keep[yy + R][xx + R] = kept;
                    all_kept = all_kept && kept;
                });
                all_kept = __syncthreads_and(all_kept);
                if (!all_kept) {
                    float mass = 0.f; // T(keep), the same for every channel
                    separable<1, R, 1, BLOCK_Y, BLOCK_X>(taps, keep, rows, [&](int, int, const float(&a)[1]) { mass = a[0]; });
                    n = mass > 1.0e-30f ? 1.f / mass : 0.f;
                }
            }
            for (int c = 0; c < CH; ++c) {
                const int plane = (b * CH + c) * num_pix;
                __syncthreads();
                for_region<SHARED_Y, SHARED_X, -HALO, -HALO>([&](const int yy, const int xx) {
                    const int local = at.index(yy, xx) - band.first_row * W;
                    const int g = (b * CH + c) * band.pixels + local;
                    float4 p{};
                    if (local >= 0 && local < band.pixels && at.valid(yy, xx)) {
                        if (sharp.wide)
                            p = Gradient ? sharp.wide[g] : sharp.wide_blur[g];
                        else
                            p = load((Gradient ? sharp.narrow : blurred) + g);
                    }
                    data[yy + HALO][xx + HALO] = p;
                });
                for_region<F, F, -R, -R>([&](const int yy, const int xx) {
                    const int pixel = at.index(yy, xx);
                    const int g = Gradient ? band.index(b * CH + c, pixel, W) : plane + pixel;
                    if constexpr (Gradient)
                        source[yy + R][xx + R] = at.inside(yy, xx) ? (sharp.wide ? sharp.wide_vu[g] : __half22float2(vu[g])) : make_float2(0.f, 0.f);
                    else
                        source[yy + R][xx + R] = all_kept || keep[yy + R][xx + R] ? xr.load(static_cast<size_t>(g)) : 0.f;
                });
                __syncthreads();
                float m[4], t[K]; // W(partials), T(source) at this pixel
                separable<4, HALO, 1, BLOCK_Y, BLOCK_X>(WindowTaps{}, data, conv, [&](int, int, const float(&a)[4]) {
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        m[k] = a[k];
                });
                separable<K, R, 1, BLOCK_Y, BLOCK_X>(taps, source, rows, [&](int, int, const float(&a)[K]) {
#pragma unroll
                    for (int k = 0; k < K; ++k)
                        t[k] = a[k];
                });
                if (!in_image)
                    continue;
                const int q = plane + pix;
                const float midpoint = centers ? .5f : 0.f;
                const float p2 = pixel_value(y, q), s0 = (Masked ? -16.f : -1.f) * m[0]; // the masked mean partial is / 16
                if constexpr (Gradient) {
                    const float pc = xc.load(static_cast<size_t>(q)), pr = xr.load(static_cast<size_t>(q)), keep = center > 0.f ? 1.f : 0.f; // the adjoint lands on kept pixels
                    const float sign = pc == p2 ? 0.f : copysignf(1.f, pc - p2);
                    const float loss_weight = centers ? centers[pix] : (Masked ? center : at.valid(threadIdx.y, threadIdx.x));
                    const float l1 = (1.f - sw) * sign * loss_weight;
                    const float gc = chain * (center * -sw * m[3] + l1 + keep * t[0]);
                    const float gr = chain * (center * (s0 - 2.f * (pr - midpoint) * m[1] - (p2 - midpoint) * m[2]) + keep * t[1]);
                    if (out_r)
                        out_c[q] = gc, out_r[q] = gr;
                    else
                        out_c[q] = gc + gr;
                } else {
                    const float kn = center * n;
                    const float2 value = make_float2(-kn * m[3], kn * (s0 - 2.f * (t[0] * n - midpoint) * m[1] - (p2 - midpoint) * m[2]));
                    const int dst = band.index(b * CH + c, pix, W);
                    if (sharp.wide)
                        sharp.wide_vu[dst] = value;
                    else
                        vu[dst] = __floats2half2_rn(value.x, value.y);
                }
            }
        }
    } // namespace

    BlurTolerantResult blur_tolerant_loss(const lfs::core::Tensor& corrected_input, const lfs::core::Tensor& raw_input,
                                          const lfs::core::Tensor& target_input, const lfs::core::Tensor& weight,
                                          const float ssim_weight, const float blur_sigma, LossWorkspaceArena& arena,
                                          const float denominator, const core::Tensor& validity, const int bands,
                                          const DensifyMap densify_map) {
        using lfs::core::DataType;
        using lfs::core::Tensor;
        validate_loss_weight(ssim_weight);
        LFS_ASSERT(std::isfinite(denominator) && denominator >= 0.0f);
        const BlurTaps taps = blur_taps(blur_sigma);
        const bool decoupled = raw_input.is_valid() && raw_input.numel() > 0;
        const auto corrected = prepare_loss_prediction(corrected_input, "Corrected loss image");
        const auto raw = decoupled ? prepare_loss_prediction(raw_input, "Raw loss image") : corrected;
        const auto gt = prepare_loss_target(target_input, "Loss target");
        LFS_ASSERT_MSG(corrected.shape() == raw.shape() && corrected.shape() == gt.shape(),
                       lfs::core::detail::format_cuda_safe(
                           "Blur-tolerant loss image shapes must match (corrected={}, raw={}, target={})",
                           corrected.shape().str(), raw.shape().str(), gt.shape().str()));
        const bool masked = weight.is_valid() && weight.numel() > 0;
        const Tensor mask = masked ? prepare_loss_mask(weight, corrected) : Tensor{};
        const Tensor window = validity.is_valid() ? prepare_loss_mask(validity, corrected) : mask;
        const float* centers = nullptr;
        if (validity.is_valid()) {
            LFS_ASSERT(masked && mask.dtype() == DataType::Float32 && window.dtype() == DataType::Float32);
            centers = mask.ptr<float>();
        }
        const auto& dims = corrected.shape().dims();
        const int N = static_cast<int>(dims[0]), C = static_cast<int>(dims[1]);
        const int H = static_cast<int>(dims[2]), W = static_cast<int>(dims[3]);
        const auto stream = lfs::core::getCurrentCUDAStream();
        const dim3 grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, N);
        const dim3 block(BLOCK_X, BLOCK_Y);

        BlurTolerantResult result;
        const auto run = [&](auto& aws, const auto* y, const auto* m) {
            using TargetT = std::remove_cv_t<std::remove_pointer_t<decltype(y)>>;
            using MaskT = std::remove_cv_t<std::remove_pointer_t<decltype(m)>>;
            constexpr bool Masked = std::is_same_v<std::remove_reference_t<decltype(aws)>, MaskedDecoupledFusedL1SSIMWorkspace>;
            arena.ensure_blur_outputs(dims, Masked, densify_map);
            const int count = blur_tolerant_band_count(H, W, bands);
            const int blocks = static_cast<int>(grid.y);
            const int stride = (blocks - 1) / count + 1;
            const bool banded = stride < blocks;
            // An output needs vu within R, hence partials within R + HALO. Round
            // out to whole blocks to preserve mask anchors and all-kept tests.
            static_assert(2 * HALO <= BLOCK_Y && L1_SSIM_TILE_ROWS == BLOCK_Y);
            const int rows = std::min(H, (stride + 2) * BLOCK_Y);
            const size_t pixels = static_cast<size_t>(N) * H * W;
            const size_t samples = static_cast<size_t>(N) * C * rows * W;
            const auto aligned = [](size_t bytes) { return (bytes + 255) & ~size_t{255}; };
            const size_t quads = aligned(samples * (centers ? sizeof(float4) : sizeof(Half4)));
            const size_t pairs = aligned(samples * (centers ? sizeof(float2) : sizeof(__half2)));
            // Each band's reduction precedes its vu, so the band's blend map shares that
            // memory. In a single band raw_grad follows the last read of blurred; across
            // bands it must survive reuse, as the loss's partial sums do.
            const size_t scratch = 2 * quads + pairs;
            const size_t sums = aligned(l1_ssim_band_sum_count(N, H, W) * sizeof(float));
            const size_t raw_bytes = banded && decoupled ? pixels * C * sizeof(float) : 0;
            char* const base = arena.take_step_scratch(scratch + sums + raw_bytes, "loss.blur_tolerant");
            Partials sharp{};
            if (centers) {
                sharp.wide = reinterpret_cast<float4*>(base);
                sharp.wide_blur = reinterpret_cast<float4*>(base + quads);
                sharp.wide_vu = reinterpret_cast<float2*>(base + 2 * quads);
            } else {
                sharp.narrow = reinterpret_cast<Half4*>(base);
            }
            auto* blurred = centers ? nullptr : reinterpret_cast<Half4*>(base + quads);
            auto* vu = centers ? nullptr : reinterpret_cast<__half2*>(base + 2 * quads);
            auto* blend_map = reinterpret_cast<float*>(base + 2 * quads);
            auto* loss_sums = reinterpret_cast<float*>(base + scratch);
            Tensor raw_grad = decoupled ? Tensor::from_blob(base + (banded ? scratch + sums : quads), corrected.shape(),
                                                            core::Device::CUDA, DataType::Float32, stream)
                                        : Tensor{};
            const auto* loss_centers = m;
            if constexpr (std::is_same_v<MaskT, float>) {
                if (centers)
                    loss_centers = centers;
            }
            float normalization;
            if constexpr (Masked) {
                result.mask_sum_value = denominator;
                if (denominator == 0.f) {
                    launch_ssim_mask_sum(loss_centers, aws.reduction_temp.template ptr<float>(),
                                         aws.mask_sum.template ptr<float>(), N, C, H, W, stream);
                    result.mask_sum_value = aws.mask_sum.template item<float>();
                }
                LFS_ASSERT_MSG(std::isfinite(result.mask_sum_value) && result.mask_sum_value > 0.0f,
                               "Masked loss normalization must be positive and finite");
                normalization = result.mask_sum_value;
                result.loss = aws.masked_loss;
            } else {
                normalization = static_cast<float>(static_cast<size_t>(N) * C * (H > 10 ? H - 10 : H) * (W > 10 ? W - 10 : W));
                result.loss = aws.reduction_result;
            }
            const float chain = 1.f / normalization;
            const FloatImageView corrected_view(corrected);
            const FloatImageView raw_view(raw);
            dispatch_blur_radius(taps.radius, [&](auto radius) {
                constexpr int R = decltype(radius)::value;
                for (int start = 0; start < blocks; start += stride) {
                    const int end = std::min(start + stride, blocks);
                    const int first = std::max(0, start - 1);
                    const int last = std::min(blocks, end + 1);
                    const dim3 extended(grid.x, last - first, N), interior(grid.x, end - start, N);
                    const int band_rows = std::min(H, last * BLOCK_Y) - first * BLOCK_Y;
                    BlurBand band{first * BLOCK_Y, band_rows * W, first * BLOCK_Y};
                    const auto forward = [&](auto two_renders, auto use_mask) {
                        blurTolerantForwardCUDA<decltype(two_renders)::value, decltype(use_mask)::value, R, TargetT, MaskT><<<extended, block, 0, stream>>>(
                            H, W, C, ssim_weight, corrected_view, raw_view, y, m, centers, band, taps, sharp, blurred,
                            aws.ssim_map.is_valid() ? aws.ssim_map.template ptr<float>() : nullptr,
                            aws.cs_map.is_valid() ? aws.cs_map.template ptr<float>() : nullptr, blend_map);
                        LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim.blur_tolerant_forward");
                    };
                    if (decoupled)
                        forward(std::true_type{}, std::bool_constant<Masked>{});
                    else
                        forward(std::false_type{}, std::bool_constant<Masked>{});
                    launch_l1_ssim_band_sums(corrected_view, y, blend_map, loss_centers, ssim_weight, loss_sums,
                                             {.N = N, .C = C, .H = H, .W = W, .map_first_row = first * BLOCK_Y, .map_rows = band_rows, .first_tile_row = start, .tile_rows = end - start},
                                             stream);
                    blurTolerantBackwardCUDA<false, Masked, R, TargetT, MaskT><<<extended, block, 0, stream>>>(
                        H, W, C, ssim_weight, chain, corrected_view, raw_view, y, m, centers, band, taps, sharp, blurred, vu,
                        nullptr, nullptr);
                    LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim.blur_tolerant_branch");
                    band.output_row = start * BLOCK_Y;
                    blurTolerantBackwardCUDA<true, Masked, R, TargetT, MaskT><<<interior, block, 0, stream>>>(
                        H, W, C, ssim_weight, chain, corrected_view, raw_view, y, m, centers, band, taps, sharp, nullptr, vu,
                        aws.grad_corrected.template ptr<float>(), decoupled ? raw_grad.ptr<float>() : nullptr);
                    LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim.blur_tolerant_gradient");
                }
            });
            launch_l1_ssim_band_mean(loss_sums, result.loss.ptr<float>(), N, H, W, normalization, stream);
            result.grad_corrected = aws.grad_corrected;
            if (decoupled)
                result.raw = DecoupledRawGradient{.raw_img = raw, .precomputed = raw_grad};
        };
        dispatch_target_ptr(gt, [&](const auto* y) {
            if (masked)
                dispatch_mask_ptr(window, [&](const auto* m) { run(arena.masked_decoupled(), y, m); });
            else
                run(arena.decoupled(), y, static_cast<const float*>(nullptr));
        });
        return result;
    }

    // =========================================================================
    // LossWorkspaceArena + independent ensure_size fallbacks
    // =========================================================================
    namespace {
        constexpr size_t kArenaAlign = 256;

        size_t align_up_bytes(size_t x) {
            return (x + kArenaAlign - 1) & ~(kArenaAlign - 1);
        }

        size_t numel_of(const std::vector<size_t>& shape) {
            size_t n = 1;
            for (size_t d : shape) {
                n *= d;
            }
            return n;
        }

        size_t field_bytes(const std::vector<size_t>& shape, lfs::core::DataType dtype) {
            return numel_of(shape) * lfs::core::dtype_size(dtype);
        }

        size_t pack_fields(std::initializer_list<size_t> field_sizes) {
            size_t total = 0;
            for (size_t s : field_sizes) {
                total = align_up_bytes(total) + s;
            }
            return align_up_bytes(total);
        }

        bool is_blur_kind(const LossWorkspaceArena::Kind kind) {
            return kind == LossWorkspaceArena::Kind::Blur || kind == LossWorkspaceArena::Kind::MaskedBlur;
        }

        bool blur_has_ssim(const DensifyMap densify_map) {
            return densify_map == DensifyMap::Ssim || densify_map == DensifyMap::Both;
        }

        bool blur_has_cs(const DensifyMap densify_map) {
            return densify_map == DensifyMap::ContrastStructure || densify_map == DensifyMap::Both;
        }

        void ensure_independent_cs_map(lfs::core::Tensor& cs_map, const lfs::core::Tensor& ssim_map) {
            if (!ssim_map.is_valid())
                return;
            if (cs_map.is_valid() && cs_map.shape() == ssim_map.shape() &&
                cs_map.dtype() == ssim_map.dtype() && cs_map.device() == ssim_map.device() &&
                cs_map.is_contiguous()) {
                if (cs_map.stream() != ssim_map.stream()) {
                    cs_map.sync_to_stream(ssim_map.stream());
                    cs_map.set_stream(ssim_map.stream());
                }
                return;
            }
            cs_map = ssim_map.device() == lfs::core::Device::CUDA
                         ? lfs::core::Tensor::empty_exact(ssim_map.shape(), ssim_map.dtype())
                         : lfs::core::Tensor::empty(ssim_map.shape(), ssim_map.device(), ssim_map.dtype());
        }

        void sync_independent_cs_map(lfs::core::Tensor& cs_map, const lfs::core::Tensor& ssim_map,
                                     const LossWorkspaceArena* arena) {
            if (!arena || arena->want_cs_map()) {
                ensure_independent_cs_map(cs_map, ssim_map);
            } else {
                cs_map = {};
            }
        }
    } // namespace

    void SSIMWorkspace::ensure_size(const std::vector<size_t>& shape) {
        if (arena) {
            arena->ensure_pure_ssim(shape);
            sync_independent_cs_map(cs_map, ssim_map, arena);
            return;
        }
        if (allocated_shape != shape) {
            lfs::core::TensorShape tshape(shape);
            ssim_map = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA);
            dm_dmu1 = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA, lfs::core::DataType::Float16);
            dm_dsigma1_sq = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA, lfs::core::DataType::Float16);
            dm_dsigma12 = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA, lfs::core::DataType::Float16);
            dL_dmap = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA);
            dL_dimg1 = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA);
            reduction_temp = lfs::core::Tensor::empty({1024}, lfs::core::Device::CUDA);
            reduction_result = lfs::core::Tensor::empty({1}, lfs::core::Device::CUDA);
            allocated_shape = shape;
        } else {
            const auto stream = lfs::core::getCurrentCUDAStream();
            for (auto* field : {&ssim_map, &dm_dmu1, &dm_dsigma1_sq, &dm_dsigma12, &dL_dmap, &dL_dimg1, &reduction_temp, &reduction_result}) {
                if (field->is_valid() && field->stream() != stream) {
                    field->sync_to_stream(stream);
                    field->set_stream(stream);
                }
            }
        }
        ensure_independent_cs_map(cs_map, ssim_map);
    }

    void FusedL1SSIMWorkspace::ensure_size(const std::vector<size_t>& shape) {
        if (arena) {
            arena->ensure_fused(shape);
            sync_independent_cs_map(cs_map, ssim_map, arena);
            return;
        }
        if (allocated_shape != shape) {
            lfs::core::TensorShape tshape(shape);
            std::vector<size_t> map_shape = shape;
            map_shape[1] = 1;
            ssim_map = lfs::core::Tensor::empty(lfs::core::TensorShape(map_shape), lfs::core::Device::CUDA);
            dm_dmu1 = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA, lfs::core::DataType::Float16);
            dm_dsigma1_sq = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA, lfs::core::DataType::Float16);
            dm_dsigma12 = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA, lfs::core::DataType::Float16);
            grad_img = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA);
            reduction_temp = lfs::core::Tensor::empty({1024}, lfs::core::Device::CUDA);
            reduction_result = lfs::core::Tensor::empty({1}, lfs::core::Device::CUDA);
            allocated_shape = shape;
        } else {
            const auto stream = lfs::core::getCurrentCUDAStream();
            for (auto* field : {&ssim_map, &dm_dmu1, &dm_dsigma1_sq, &dm_dsigma12, &grad_img, &reduction_temp, &reduction_result}) {
                if (field->is_valid() && field->stream() != stream) {
                    field->sync_to_stream(stream);
                    field->set_stream(stream);
                }
            }
        }
        ensure_independent_cs_map(cs_map, ssim_map);
    }

    void DecoupledFusedL1SSIMWorkspace::ensure_size(const std::vector<size_t>& shape) {
        if (arena) {
            arena->ensure_decoupled(shape);
            sync_independent_cs_map(cs_map, ssim_map, arena);
            return;
        }
        if (allocated_shape != shape) {
            lfs::core::TensorShape tshape(shape);
            std::vector<size_t> map_shape = shape;
            map_shape[1] = 1;
            ssim_map = lfs::core::Tensor::empty(lfs::core::TensorShape(map_shape), lfs::core::Device::CUDA);
            app_dm_dmu1 = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA, lfs::core::DataType::Float16);
            raw_dm_dmu1 = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA, lfs::core::DataType::Float16);
            raw_dm_dsigma1_sq = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA, lfs::core::DataType::Float16);
            raw_dm_dsigma12 = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA, lfs::core::DataType::Float16);
            grad_corrected = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA);
            reduction_temp = lfs::core::Tensor::empty({1024}, lfs::core::Device::CUDA);
            reduction_result = lfs::core::Tensor::empty({1}, lfs::core::Device::CUDA);
            allocated_shape = shape;
        } else {
            const auto stream = lfs::core::getCurrentCUDAStream();
            for (auto* field : {&ssim_map, &app_dm_dmu1, &raw_dm_dmu1, &raw_dm_dsigma1_sq, &raw_dm_dsigma12, &grad_corrected, &reduction_temp, &reduction_result}) {
                if (field->is_valid() && field->stream() != stream) {
                    field->sync_to_stream(stream);
                    field->set_stream(stream);
                }
            }
        }
        ensure_independent_cs_map(cs_map, ssim_map);
    }

    void MaskedFusedL1SSIMWorkspace::ensure_size(const std::vector<size_t>& shape) {
        if (arena) {
            arena->ensure_masked_fused(shape);
            sync_independent_cs_map(cs_map, ssim_map, arena);
            return;
        }
        if (allocated_shape != shape) {
            lfs::core::TensorShape tshape(shape);
            std::vector<size_t> map_shape = shape;
            map_shape[1] = 1;
            ssim_map = lfs::core::Tensor::empty(lfs::core::TensorShape(map_shape), lfs::core::Device::CUDA);
            dm_dmu1 = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA, lfs::core::DataType::Float16);
            dm_dsigma1_sq = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA, lfs::core::DataType::Float16);
            dm_dsigma12 = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA, lfs::core::DataType::Float16);
            grad_img = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA);
            reduction_temp = lfs::core::Tensor::empty({2048}, lfs::core::Device::CUDA);
            masked_loss = lfs::core::Tensor::empty({1}, lfs::core::Device::CUDA);
            mask_sum = lfs::core::Tensor::empty({1}, lfs::core::Device::CUDA);
            allocated_shape = shape;
        } else {
            const auto stream = lfs::core::getCurrentCUDAStream();
            for (auto* field : {&ssim_map, &dm_dmu1, &dm_dsigma1_sq, &dm_dsigma12, &grad_img, &reduction_temp, &masked_loss, &mask_sum}) {
                if (field->is_valid() && field->stream() != stream) {
                    field->sync_to_stream(stream);
                    field->set_stream(stream);
                }
            }
        }
        ensure_independent_cs_map(cs_map, ssim_map);
    }

    void MaskedDecoupledFusedL1SSIMWorkspace::ensure_size(const std::vector<size_t>& shape) {
        if (arena) {
            arena->ensure_masked_decoupled(shape);
            sync_independent_cs_map(cs_map, ssim_map, arena);
            return;
        }
        if (allocated_shape != shape) {
            lfs::core::TensorShape tshape(shape);
            std::vector<size_t> map_shape = shape;
            map_shape[1] = 1;
            ssim_map = lfs::core::Tensor::empty(lfs::core::TensorShape(map_shape), lfs::core::Device::CUDA);
            app_dm_dmu1 = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA, lfs::core::DataType::Float16);
            raw_dm_dmu1 = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA, lfs::core::DataType::Float16);
            raw_dm_dsigma1_sq = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA, lfs::core::DataType::Float16);
            raw_dm_dsigma12 = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA, lfs::core::DataType::Float16);
            grad_corrected = lfs::core::Tensor::empty(tshape, lfs::core::Device::CUDA);
            reduction_temp = lfs::core::Tensor::empty({2048}, lfs::core::Device::CUDA);
            masked_loss = lfs::core::Tensor::empty({1}, lfs::core::Device::CUDA);
            mask_sum = lfs::core::Tensor::empty({1}, lfs::core::Device::CUDA);
            allocated_shape = shape;
        } else {
            const auto stream = lfs::core::getCurrentCUDAStream();
            for (auto* field : {&ssim_map, &app_dm_dmu1, &raw_dm_dmu1, &raw_dm_dsigma1_sq, &raw_dm_dsigma12, &grad_corrected, &reduction_temp, &masked_loss, &mask_sum}) {
                if (field->is_valid() && field->stream() != stream) {
                    field->sync_to_stream(stream);
                    field->set_stream(stream);
                }
            }
        }
        ensure_independent_cs_map(cs_map, ssim_map);
    }

    size_t LossWorkspaceArena::fused_layout_bytes(const std::vector<size_t>& shape, const bool step_partials) {
        const size_t partial = step_partials ? 0 : field_bytes(shape, lfs::core::DataType::Float16);
        std::vector<size_t> map_shape = shape;
        map_shape[1] = 1;
        return pack_fields({
            field_bytes(map_shape, lfs::core::DataType::Float32),
            partial,
            partial,
            partial,
            field_bytes(shape, lfs::core::DataType::Float32),
            1024 * sizeof(float),
            sizeof(float),
        });
    }

    size_t LossWorkspaceArena::pure_ssim_layout_bytes(const std::vector<size_t>& shape, const bool step_partials) {
        const size_t partial = step_partials ? 0 : field_bytes(shape, lfs::core::DataType::Float16);
        // 3× dm_* fp16; ssim_map / dL_dmap / dL_dimg1 stay fp32.
        return pack_fields({
            field_bytes(shape, lfs::core::DataType::Float32),
            partial,
            partial,
            partial,
            field_bytes(shape, lfs::core::DataType::Float32),
            field_bytes(shape, lfs::core::DataType::Float32),
            1024 * sizeof(float),
            sizeof(float),
        });
    }

    size_t LossWorkspaceArena::decoupled_layout_bytes(const std::vector<size_t>& shape, const bool step_partials) {
        const size_t partial = step_partials ? 0 : field_bytes(shape, lfs::core::DataType::Float16);
        std::vector<size_t> map_shape = shape;
        map_shape[1] = 1;
        // Four dm_* fields use fp16; the corrected gradient remains fp32. The raw-render
        // gradient accumulates into the caller's buffer. There is no zero_terms field.
        return pack_fields({
            field_bytes(map_shape, lfs::core::DataType::Float32),
            partial,
            partial,
            partial,
            partial,
            field_bytes(shape, lfs::core::DataType::Float32),
            1024 * sizeof(float),
            sizeof(float),
        });
    }

    size_t LossWorkspaceArena::masked_fused_layout_bytes(const std::vector<size_t>& shape, const bool step_partials) {
        const size_t partial = step_partials ? 0 : field_bytes(shape, lfs::core::DataType::Float16);
        std::vector<size_t> map_shape = shape;
        map_shape[1] = 1;
        return pack_fields({
            field_bytes(map_shape, lfs::core::DataType::Float32),
            partial,
            partial,
            partial,
            field_bytes(shape, lfs::core::DataType::Float32),
            2048 * sizeof(float),
            sizeof(float),
            sizeof(float),
        });
    }

    size_t LossWorkspaceArena::masked_decoupled_layout_bytes(const std::vector<size_t>& shape, const bool step_partials) {
        const size_t partial = step_partials ? 0 : field_bytes(shape, lfs::core::DataType::Float16);
        std::vector<size_t> map_shape = shape;
        map_shape[1] = 1;
        // Four dm_* fields use fp16, with no zero_terms field.
        return pack_fields({
            field_bytes(map_shape, lfs::core::DataType::Float32),
            partial,
            partial,
            partial,
            partial,
            field_bytes(shape, lfs::core::DataType::Float32),
            2048 * sizeof(float),
            sizeof(float),
            sizeof(float),
        });
    }

    size_t LossWorkspaceArena::blur_layout_bytes(const std::vector<size_t>& shape, const bool masked,
                                                 const DensifyMap densify_map) {
        std::vector<size_t> map_shape = shape;
        map_shape[1] = 1;
        const size_t map_bytes = field_bytes(map_shape, lfs::core::DataType::Float32);
        return pack_fields({
            blur_has_ssim(densify_map) ? map_bytes : 0,
            blur_has_cs(densify_map) ? map_bytes : 0,
            field_bytes(shape, lfs::core::DataType::Float32),
            (masked ? 2048 : 1024) * sizeof(float),
            sizeof(float),
            masked ? sizeof(float) : 0,
        });
    }

    size_t LossWorkspaceArena::max_variant_bytes(const std::vector<size_t>& shape) {
        return std::max({fused_layout_bytes(shape), pure_ssim_layout_bytes(shape),
                         decoupled_layout_bytes(shape), masked_fused_layout_bytes(shape),
                         masked_decoupled_layout_bytes(shape)});
    }

    bool LossWorkspaceArena::has_arena_cs_map() const {
        return is_blur_kind(active_kind_) && blur_has_cs(active_blur_densify_map_);
    }

    size_t LossWorkspaceArena::independent_cs_bytes() const {
        if (is_blur_kind(active_kind_)) {
            return 0;
        }
        auto cs_bytes = [](const lfs::core::Tensor& t) -> size_t {
            return t.is_valid() && t.numel() > 0 ? t.bytes() : 0;
        };
        return cs_bytes(fused_.cs_map) + cs_bytes(pure_ssim_.cs_map) + cs_bytes(decoupled_.cs_map) +
               cs_bytes(masked_fused_.cs_map) + cs_bytes(masked_decoupled_.cs_map);
    }

    lfs::core::Tensor LossWorkspaceArena::active_densify_map(const bool contrast_structure) const {
        switch (active_kind_) {
        case Kind::Fused:
            return contrast_structure ? fused_.cs_map : fused_.ssim_map;
        case Kind::PureSSIM:
            return contrast_structure ? pure_ssim_.cs_map : pure_ssim_.ssim_map;
        case Kind::Blur:
        case Kind::Decoupled:
            return contrast_structure ? decoupled_.cs_map : decoupled_.ssim_map;
        case Kind::MaskedFused:
            return contrast_structure ? masked_fused_.cs_map : masked_fused_.ssim_map;
        case Kind::MaskedBlur:
        case Kind::MaskedDecoupled:
            return contrast_structure ? masked_decoupled_.cs_map : masked_decoupled_.ssim_map;
        case Kind::None:
            return {};
        }
        return {};
    }

    void LossWorkspaceArena::set_want_cs_map(const bool want) {
        want_cs_map_ = want;
        if (!want && !has_arena_cs_map()) {
            release_independent_cs_maps();
        }
    }

    size_t LossWorkspaceArena::required_bytes() const {
        if (active_shape_.empty()) {
            return 0;
        }
        switch (active_kind_) {
        case Kind::Fused:
            return fused_layout_bytes(active_shape_, active_step_partials_);
        case Kind::PureSSIM:
            return pure_ssim_layout_bytes(active_shape_, active_step_partials_);
        case Kind::Blur:
            return blur_layout_bytes(active_shape_, false, active_blur_densify_map_);
        case Kind::MaskedBlur:
            return blur_layout_bytes(active_shape_, true, active_blur_densify_map_);
        case Kind::Decoupled:
            return decoupled_layout_bytes(active_shape_, active_step_partials_);
        case Kind::MaskedFused:
            return masked_fused_layout_bytes(active_shape_, active_step_partials_);
        case Kind::MaskedDecoupled:
            return masked_decoupled_layout_bytes(active_shape_, active_step_partials_);
        case Kind::None:
            return 0;
        }
        return 0;
    }

    void LossWorkspaceArena::replace_storage_exact(const size_t bytes, const bool clear_independent_cs) {
        const size_t required_capacity = align_up_bytes(bytes);
        LFS_ASSERT_MSG(required_capacity > 0,
                       "LossWorkspaceArena cannot allocate an empty active layout");

        const auto stream = lfs::core::getCurrentCUDAStream();
        auto new_storage = lfs::core::Tensor::empty_exact({required_capacity}, lfs::core::DataType::UInt8);
        // Stamp the home stream so from_blob views inherit a valid producer stream.
        if (new_storage.stream() != stream) {
            new_storage.set_stream(stream);
        }

        clear_all_views();
        if (clear_independent_cs) {
            release_independent_cs_maps();
        }
        ArenaBackingRegistry::instance().release_backing(storage_);
        storage_ = std::move(new_storage);
        ArenaBackingRegistry::instance().register_backing(storage_, stream);
        capacity_bytes_ = required_capacity;
        active_kind_ = Kind::None;
        active_shape_.clear();
    }

    void LossWorkspaceArena::ensure_capacity_for(const Kind kind, const size_t bytes) {
        const size_t required_capacity = align_up_bytes(bytes);
        const bool variant_changed = active_kind_ != Kind::None &&
                                     (active_kind_ != kind || active_step_partials_ != static_cast<bool>(step_scratch_));
        const bool must_allocate = !storage_.is_valid() || variant_changed ||
                                   required_capacity > capacity_bytes_;
        if (!must_allocate) {
            const auto stream = lfs::core::getCurrentCUDAStream();
            const bool stream_changed = storage_.stream() != stream;
            ArenaBackingRegistry::instance().sync_for_write(storage_, stream);
            if (stream_changed) {
                clear_all_views(); // Rebind non-owning views with the new home.
            }
            return;
        }
        // Variant switches, including moving the partials to or from the step
        // allocator, are exact in either direction. Within one variant, shape
        // changes only grow; smaller shapes rebind into the retained block.
        replace_storage_exact(required_capacity, variant_changed && active_kind_ != kind);
    }

    void LossWorkspaceArena::release_independent_cs_maps() {
        fused_.cs_map = {};
        pure_ssim_.cs_map = {};
        decoupled_.cs_map = {};
        masked_fused_.cs_map = {};
        masked_decoupled_.cs_map = {};
    }

    void LossWorkspaceArena::clear_all_views() {
        auto clear_fused = [](FusedL1SSIMWorkspace& w) {
            w.ssim_map = {};
            w.dm_dmu1 = {};
            w.dm_dsigma1_sq = {};
            w.dm_dsigma12 = {};
            w.grad_img = {};
            w.reduction_temp = {};
            w.reduction_result = {};
            w.allocated_shape.clear();
        };
        auto clear_ssim = [](SSIMWorkspace& w) {
            w.ssim_map = {};
            w.dm_dmu1 = {};
            w.dm_dsigma1_sq = {};
            w.dm_dsigma12 = {};
            w.dL_dmap = {};
            w.dL_dimg1 = {};
            w.reduction_temp = {};
            w.reduction_result = {};
            w.allocated_shape.clear();
        };
        auto clear_decoupled = [](DecoupledFusedL1SSIMWorkspace& w) {
            w.ssim_map = {};
            w.app_dm_dmu1 = {};
            w.raw_dm_dmu1 = {};
            w.raw_dm_dsigma1_sq = {};
            w.raw_dm_dsigma12 = {};
            w.grad_corrected = {};
            w.reduction_temp = {};
            w.reduction_result = {};
            w.allocated_shape.clear();
        };
        auto clear_masked = [](MaskedFusedL1SSIMWorkspace& w) {
            w.ssim_map = {};
            w.dm_dmu1 = {};
            w.dm_dsigma1_sq = {};
            w.dm_dsigma12 = {};
            w.grad_img = {};
            w.reduction_temp = {};
            w.masked_loss = {};
            w.mask_sum = {};
            w.allocated_shape.clear();
        };
        auto clear_masked_dec = [](MaskedDecoupledFusedL1SSIMWorkspace& w) {
            w.ssim_map = {};
            w.app_dm_dmu1 = {};
            w.raw_dm_dmu1 = {};
            w.raw_dm_dsigma1_sq = {};
            w.raw_dm_dsigma12 = {};
            w.grad_corrected = {};
            w.reduction_temp = {};
            w.masked_loss = {};
            w.mask_sum = {};
            w.allocated_shape.clear();
        };
        clear_fused(fused_);
        clear_ssim(pure_ssim_);
        clear_decoupled(decoupled_);
        clear_masked(masked_fused_);
        clear_masked_dec(masked_decoupled_);
        if (has_arena_cs_map()) {
            decoupled_.cs_map = {};
            masked_decoupled_.cs_map = {};
        }
        fused_.arena = this;
        pure_ssim_.arena = this;
        decoupled_.arena = this;
        masked_fused_.arena = this;
        masked_decoupled_.arena = this;
    }

    lfs::core::Tensor LossWorkspaceArena::make_view(size_t& offset,
                                                    const std::vector<size_t>& shape,
                                                    lfs::core::DataType dtype) {
        const size_t nbytes = field_bytes(shape, dtype);
        offset = align_up_bytes(offset);
        LFS_ASSERT_MSG(offset + nbytes <= capacity_bytes_,
                       lfs::core::detail::format_cuda_safe(
                           "LossWorkspaceArena view exceeds capacity (offset={}, need={}, cap={})",
                           offset, nbytes, capacity_bytes_));
        void* ptr = static_cast<char*>(storage_.data_ptr()) + offset;
        offset += nbytes;
        // Prefer current stream (matches training step); fall back to storage home.
        cudaStream_t home = lfs::core::getCurrentCUDAStream();
        if (home == nullptr) {
            home = storage_.stream();
        }
        return lfs::core::Tensor::from_blob(ptr, lfs::core::TensorShape(shape),
                                            lfs::core::Device::CUDA, dtype, home);
    }

    lfs::core::Tensor LossWorkspaceArena::partial_view(size_t& offset, const std::vector<size_t>& shape) {
        if (!step_scratch_) {
            return make_view(offset, shape, lfs::core::DataType::Float16);
        }
        const size_t nbytes = field_bytes(shape, lfs::core::DataType::Float16);
        char* const ptr = step_scratch_(nbytes);
        if (!ptr)
            throw lfs::core::MemoryAllocationError(lfs::core::AllocationFailure{
                .requested_bytes = nbytes,
                .label = "training.loss_step_scratch",
                .operation = "loss.partials"});
        cudaStream_t home = lfs::core::getCurrentCUDAStream();
        if (home == nullptr) {
            home = storage_.stream();
        }
        return lfs::core::Tensor::from_blob(ptr, lfs::core::TensorShape(shape), lfs::core::Device::CUDA,
                                            lfs::core::DataType::Float16, home);
    }

    void LossWorkspaceArena::bind_step_scratch(const std::function<char*(size_t)>& allocator) {
        LFS_ASSERT_MSG(allocator, "Loss step scratch needs an allocator");
        step_scratch_ = allocator;
        clear_all_views();
    }

    void LossWorkspaceArena::release_step_scratch() {
        if (!step_scratch_) {
            return;
        }
        step_scratch_ = {};
        clear_all_views();
    }

    char* LossWorkspaceArena::take_step_scratch(const size_t bytes, const char* const operation) {
        if (step_scratch_) {
            char* const ptr = step_scratch_(bytes);
            if (!ptr)
                throw lfs::core::MemoryAllocationError(lfs::core::AllocationFailure{
                    .requested_bytes = bytes,
                    .label = "training.loss_step_scratch",
                    .operation = operation});
            return ptr;
        }
        const auto stream = lfs::core::getCurrentCUDAStream();
        if (step_fallback_.numel() < bytes) {
            ArenaBackingRegistry::instance().release_backing(step_fallback_);
            step_fallback_ = {};
            step_fallback_ = lfs::core::Tensor::empty_exact({align_up_bytes(bytes)}, lfs::core::DataType::UInt8);
            if (step_fallback_.stream() != stream)
                step_fallback_.set_stream(stream);
            ArenaBackingRegistry::instance().register_backing(step_fallback_, stream);
        } else {
            ArenaBackingRegistry::instance().sync_for_write(step_fallback_, stream);
        }
        return static_cast<char*>(step_fallback_.data_ptr());
    }

    void LossWorkspaceArena::bind_fused(const std::vector<size_t>& shape) {
        std::vector<size_t> map_shape = shape;
        map_shape[1] = 1;
        size_t off = 0;
        fused_.ssim_map = make_view(off, map_shape, lfs::core::DataType::Float32);
        fused_.dm_dmu1 = partial_view(off, shape);
        fused_.dm_dsigma1_sq = partial_view(off, shape);
        fused_.dm_dsigma12 = partial_view(off, shape);
        fused_.grad_img = make_view(off, shape, lfs::core::DataType::Float32);
        fused_.reduction_temp = make_view(off, {1024}, lfs::core::DataType::Float32);
        fused_.reduction_result = make_view(off, {1}, lfs::core::DataType::Float32);
        fused_.allocated_shape = shape;
        fused_.arena = this;
    }

    void LossWorkspaceArena::bind_pure_ssim(const std::vector<size_t>& shape) {
        size_t off = 0;
        pure_ssim_.ssim_map = make_view(off, shape, lfs::core::DataType::Float32);
        pure_ssim_.dm_dmu1 = partial_view(off, shape);
        pure_ssim_.dm_dsigma1_sq = partial_view(off, shape);
        pure_ssim_.dm_dsigma12 = partial_view(off, shape);
        pure_ssim_.dL_dmap = make_view(off, shape, lfs::core::DataType::Float32);
        pure_ssim_.dL_dimg1 = make_view(off, shape, lfs::core::DataType::Float32);
        pure_ssim_.reduction_temp = make_view(off, {1024}, lfs::core::DataType::Float32);
        pure_ssim_.reduction_result = make_view(off, {1}, lfs::core::DataType::Float32);
        pure_ssim_.allocated_shape = shape;
        pure_ssim_.arena = this;
    }

    void LossWorkspaceArena::bind_decoupled(const std::vector<size_t>& shape) {
        std::vector<size_t> map_shape = shape;
        map_shape[1] = 1;
        size_t off = 0;
        decoupled_.ssim_map = make_view(off, map_shape, lfs::core::DataType::Float32);
        decoupled_.app_dm_dmu1 = partial_view(off, shape);
        decoupled_.raw_dm_dmu1 = partial_view(off, shape);
        decoupled_.raw_dm_dsigma1_sq = partial_view(off, shape);
        decoupled_.raw_dm_dsigma12 = partial_view(off, shape);
        decoupled_.grad_corrected = make_view(off, shape, lfs::core::DataType::Float32);
        decoupled_.reduction_temp = make_view(off, {1024}, lfs::core::DataType::Float32);
        decoupled_.reduction_result = make_view(off, {1}, lfs::core::DataType::Float32);
        decoupled_.allocated_shape = shape;
        decoupled_.arena = this;
    }

    void LossWorkspaceArena::bind_masked_fused(const std::vector<size_t>& shape) {
        std::vector<size_t> map_shape = shape;
        map_shape[1] = 1;
        size_t off = 0;
        masked_fused_.ssim_map = make_view(off, map_shape, lfs::core::DataType::Float32);
        masked_fused_.dm_dmu1 = partial_view(off, shape);
        masked_fused_.dm_dsigma1_sq = partial_view(off, shape);
        masked_fused_.dm_dsigma12 = partial_view(off, shape);
        masked_fused_.grad_img = make_view(off, shape, lfs::core::DataType::Float32);
        masked_fused_.reduction_temp = make_view(off, {2048}, lfs::core::DataType::Float32);
        masked_fused_.masked_loss = make_view(off, {1}, lfs::core::DataType::Float32);
        masked_fused_.mask_sum = make_view(off, {1}, lfs::core::DataType::Float32);
        masked_fused_.allocated_shape = shape;
        masked_fused_.arena = this;
    }

    void LossWorkspaceArena::bind_masked_decoupled(const std::vector<size_t>& shape) {
        std::vector<size_t> map_shape = shape;
        map_shape[1] = 1;
        size_t off = 0;
        masked_decoupled_.ssim_map = make_view(off, map_shape, lfs::core::DataType::Float32);
        masked_decoupled_.app_dm_dmu1 = partial_view(off, shape);
        masked_decoupled_.raw_dm_dmu1 = partial_view(off, shape);
        masked_decoupled_.raw_dm_dsigma1_sq = partial_view(off, shape);
        masked_decoupled_.raw_dm_dsigma12 = partial_view(off, shape);
        masked_decoupled_.grad_corrected = make_view(off, shape, lfs::core::DataType::Float32);
        masked_decoupled_.reduction_temp = make_view(off, {2048}, lfs::core::DataType::Float32);
        masked_decoupled_.masked_loss = make_view(off, {1}, lfs::core::DataType::Float32);
        masked_decoupled_.mask_sum = make_view(off, {1}, lfs::core::DataType::Float32);
        masked_decoupled_.allocated_shape = shape;
        masked_decoupled_.arena = this;
    }

    void LossWorkspaceArena::bind_blur(const std::vector<size_t>& shape, const bool masked,
                                       const DensifyMap densify_map) {
        std::vector<size_t> map_shape = shape;
        map_shape[1] = 1;
        const bool has_ssim = blur_has_ssim(densify_map);
        const bool has_cs = blur_has_cs(densify_map);
        size_t off = 0;
        if (masked) {
            if (has_ssim)
                masked_decoupled_.ssim_map = make_view(off, map_shape, lfs::core::DataType::Float32);
            if (has_cs)
                masked_decoupled_.cs_map = make_view(off, map_shape, lfs::core::DataType::Float32);
            masked_decoupled_.grad_corrected = make_view(off, shape, lfs::core::DataType::Float32);
            masked_decoupled_.reduction_temp = make_view(off, {2048}, lfs::core::DataType::Float32);
            masked_decoupled_.masked_loss = make_view(off, {1}, lfs::core::DataType::Float32);
            masked_decoupled_.mask_sum = make_view(off, {1}, lfs::core::DataType::Float32);
            masked_decoupled_.allocated_shape = shape;
            masked_decoupled_.arena = this;
        } else {
            if (has_ssim)
                decoupled_.ssim_map = make_view(off, map_shape, lfs::core::DataType::Float32);
            if (has_cs)
                decoupled_.cs_map = make_view(off, map_shape, lfs::core::DataType::Float32);
            decoupled_.grad_corrected = make_view(off, shape, lfs::core::DataType::Float32);
            decoupled_.reduction_temp = make_view(off, {1024}, lfs::core::DataType::Float32);
            decoupled_.reduction_result = make_view(off, {1}, lfs::core::DataType::Float32);
            decoupled_.allocated_shape = shape;
            decoupled_.arena = this;
        }
    }

    void LossWorkspaceArena::ensure_blur_outputs(const std::vector<size_t>& shape, const bool masked,
                                                 const DensifyMap densify_map) {
        const Kind kind = masked ? Kind::MaskedBlur : Kind::Blur;
        const size_t required_capacity = align_up_bytes(blur_layout_bytes(shape, masked, densify_map));
        const bool densify_changed = active_kind_ == kind && active_blur_densify_map_ != densify_map;
        if (densify_changed && storage_.is_valid() && capacity_bytes_ == required_capacity) {
            // Identical physical capacity (e.g., Ssim <-> ContrastStructure): rebind in place.
            ArenaBackingRegistry::instance().sync_for_write(storage_, lfs::core::getCurrentCUDAStream());
        } else if (densify_changed) {
            replace_storage_exact(required_capacity, /*clear_independent_cs=*/true);
        } else {
            ensure_capacity_for(kind, required_capacity);
        }
        const auto stream = lfs::core::getCurrentCUDAStream();
        const auto& grad = masked ? masked_decoupled_.grad_corrected : decoupled_.grad_corrected;
        const auto& ssim_map = masked ? masked_decoupled_.ssim_map : decoupled_.ssim_map;
        const auto& cs_map = masked ? masked_decoupled_.cs_map : decoupled_.cs_map;
        const auto& rtemp = masked ? masked_decoupled_.reduction_temp : decoupled_.reduction_temp;
        const auto& rloss = masked ? masked_decoupled_.masked_loss : decoupled_.reduction_result;
        const bool outputs_ready = grad.is_valid() &&
                                   (!blur_has_ssim(densify_map) || ssim_map.is_valid()) &&
                                   (!blur_has_cs(densify_map) || cs_map.is_valid()) &&
                                   all_views_on_stream(stream, {&grad, &ssim_map, &cs_map, &rtemp, &rloss});
        if (active_kind_ != kind || active_shape_ != shape ||
            active_blur_densify_map_ != densify_map || !outputs_ready) {
            clear_all_views();
            release_independent_cs_maps();
            bind_blur(shape, masked, densify_map);
            active_kind_ = kind;
            active_shape_ = shape;
            active_blur_densify_map_ = densify_map;
            active_step_partials_ = static_cast<bool>(step_scratch_);
        }
    }

    FusedL1SSIMWorkspace& LossWorkspaceArena::ensure_fused(const std::vector<size_t>& shape) {
        ensure_capacity_for(Kind::Fused, fused_layout_bytes(shape, static_cast<bool>(step_scratch_)));
        const auto stream = lfs::core::getCurrentCUDAStream();
        if (active_kind_ == Kind::Fused && active_shape_ == shape && fused_.ssim_map.is_valid() &&
            all_views_on_stream(stream, {&fused_.ssim_map, &fused_.dm_dmu1, &fused_.dm_dsigma1_sq,
                                         &fused_.dm_dsigma12, &fused_.grad_img, &fused_.reduction_temp,
                                         &fused_.reduction_result})) {
            return fused_;
        }
        clear_all_views();
        bind_fused(shape);
        active_kind_ = Kind::Fused;
        active_shape_ = shape;
        active_step_partials_ = static_cast<bool>(step_scratch_);
        return fused_;
    }

    SSIMWorkspace& LossWorkspaceArena::ensure_pure_ssim(const std::vector<size_t>& shape) {
        ensure_capacity_for(Kind::PureSSIM, pure_ssim_layout_bytes(shape, static_cast<bool>(step_scratch_)));
        const auto stream = lfs::core::getCurrentCUDAStream();
        if (active_kind_ == Kind::PureSSIM && active_shape_ == shape && pure_ssim_.ssim_map.is_valid() &&
            all_views_on_stream(stream, {&pure_ssim_.ssim_map, &pure_ssim_.dm_dmu1, &pure_ssim_.dm_dsigma1_sq,
                                         &pure_ssim_.dm_dsigma12, &pure_ssim_.dL_dmap, &pure_ssim_.dL_dimg1,
                                         &pure_ssim_.reduction_temp, &pure_ssim_.reduction_result})) {
            return pure_ssim_;
        }
        clear_all_views();
        bind_pure_ssim(shape);
        active_kind_ = Kind::PureSSIM;
        active_shape_ = shape;
        active_step_partials_ = static_cast<bool>(step_scratch_);
        return pure_ssim_;
    }

    DecoupledFusedL1SSIMWorkspace& LossWorkspaceArena::ensure_decoupled(const std::vector<size_t>& shape) {
        ensure_capacity_for(Kind::Decoupled, decoupled_layout_bytes(shape, static_cast<bool>(step_scratch_)));
        const auto stream = lfs::core::getCurrentCUDAStream();
        if (active_kind_ == Kind::Decoupled && active_shape_ == shape && decoupled_.ssim_map.is_valid() &&
            all_views_on_stream(stream, {&decoupled_.ssim_map, &decoupled_.app_dm_dmu1, &decoupled_.raw_dm_dmu1,
                                         &decoupled_.raw_dm_dsigma1_sq, &decoupled_.raw_dm_dsigma12,
                                         &decoupled_.grad_corrected, &decoupled_.reduction_temp,
                                         &decoupled_.reduction_result})) {
            return decoupled_;
        }
        clear_all_views();
        bind_decoupled(shape);
        active_kind_ = Kind::Decoupled;
        active_shape_ = shape;
        active_step_partials_ = static_cast<bool>(step_scratch_);
        return decoupled_;
    }

    MaskedFusedL1SSIMWorkspace& LossWorkspaceArena::ensure_masked_fused(const std::vector<size_t>& shape) {
        ensure_capacity_for(Kind::MaskedFused, masked_fused_layout_bytes(shape, static_cast<bool>(step_scratch_)));
        const auto stream = lfs::core::getCurrentCUDAStream();
        if (active_kind_ == Kind::MaskedFused && active_shape_ == shape &&
            masked_fused_.ssim_map.is_valid() &&
            all_views_on_stream(stream, {&masked_fused_.ssim_map, &masked_fused_.dm_dmu1,
                                         &masked_fused_.dm_dsigma1_sq, &masked_fused_.dm_dsigma12,
                                         &masked_fused_.grad_img, &masked_fused_.reduction_temp,
                                         &masked_fused_.masked_loss, &masked_fused_.mask_sum})) {
            return masked_fused_;
        }
        clear_all_views();
        bind_masked_fused(shape);
        active_kind_ = Kind::MaskedFused;
        active_shape_ = shape;
        active_step_partials_ = static_cast<bool>(step_scratch_);
        return masked_fused_;
    }

    MaskedDecoupledFusedL1SSIMWorkspace&
    LossWorkspaceArena::ensure_masked_decoupled(const std::vector<size_t>& shape) {
        ensure_capacity_for(Kind::MaskedDecoupled, masked_decoupled_layout_bytes(shape, static_cast<bool>(step_scratch_)));
        const auto stream = lfs::core::getCurrentCUDAStream();
        if (active_kind_ == Kind::MaskedDecoupled && active_shape_ == shape &&
            masked_decoupled_.ssim_map.is_valid() &&
            all_views_on_stream(stream, {&masked_decoupled_.ssim_map, &masked_decoupled_.app_dm_dmu1,
                                         &masked_decoupled_.raw_dm_dmu1, &masked_decoupled_.raw_dm_dsigma1_sq,
                                         &masked_decoupled_.raw_dm_dsigma12, &masked_decoupled_.grad_corrected,
                                         &masked_decoupled_.reduction_temp, &masked_decoupled_.masked_loss,
                                         &masked_decoupled_.mask_sum})) {
            return masked_decoupled_;
        }
        clear_all_views();
        bind_masked_decoupled(shape);
        active_kind_ = Kind::MaskedDecoupled;
        active_shape_ = shape;
        active_step_partials_ = static_cast<bool>(step_scratch_);
        return masked_decoupled_;
    }

    void LossWorkspaceArena::shrink_to_required() {
        ArenaBackingRegistry::instance().release_backing(step_fallback_);
        step_fallback_ = {};
        if (active_kind_ == Kind::None || active_shape_.empty()) {
            reset();
            return;
        }

        const Kind kind = active_kind_;
        const std::vector<size_t> shape = active_shape_;
        const size_t required_capacity = align_up_bytes(required_bytes());
        if (storage_.is_valid() && capacity_bytes_ == required_capacity) {
            return;
        }

        const bool step_partials = active_step_partials_;
        const DensifyMap blur_map = active_blur_densify_map_;
        replace_storage_exact(required_capacity);
        if (step_partials) {
            // The views are carved again with the next step's partials.
            active_kind_ = kind;
            active_shape_ = shape;
            active_step_partials_ = true;
            active_blur_densify_map_ = blur_map;
            return;
        }
        switch (kind) {
        case Kind::Fused:
            bind_fused(shape);
            break;
        case Kind::PureSSIM:
            bind_pure_ssim(shape);
            break;
        case Kind::Blur:
            bind_blur(shape, false, blur_map);
            break;
        case Kind::MaskedBlur:
            bind_blur(shape, true, blur_map);
            break;
        case Kind::Decoupled:
            bind_decoupled(shape);
            break;
        case Kind::MaskedFused:
            bind_masked_fused(shape);
            break;
        case Kind::MaskedDecoupled:
            bind_masked_decoupled(shape);
            break;
        case Kind::None:
            return;
        }
        active_kind_ = kind;
        active_shape_ = shape;
        active_blur_densify_map_ = blur_map;
    }

    void LossWorkspaceArena::reset() noexcept {
        clear_all_views();
        release_independent_cs_maps();
        ArenaBackingRegistry::instance().release_backing(storage_);
        ArenaBackingRegistry::instance().release_backing(step_fallback_);
        storage_ = {};
        step_fallback_ = {};
        capacity_bytes_ = 0;
        active_kind_ = Kind::None;
        active_shape_.clear();
        active_step_partials_ = false;
        active_blur_densify_map_ = DensifyMap::Both;
    }

} // namespace lfs::training::kernels
