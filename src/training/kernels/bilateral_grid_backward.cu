/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "bilateral_grid_sampling.cuh"
#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include <algorithm>
#include <cassert>
#include <cuda_runtime.h>

#include "kernel_stream.hpp"

namespace lfs::training::kernels {

    constexpr int BLOCK_SIZE = 256;

    constexpr int kBwdThreads = 16;

    // Grid gradient, shared by the affine (12 coefficients) and the exposure-chroma (9) kernels.
    //
    // A block covers kGradTileX x kGradTileY pixels, one warp per pixel row, 32 pixels at a time. Each lane computes
    // dL/dcoefficient for its pixel and stages it in shared memory with fx, fz and the cell key (x0, z0); y0 and fy
    // are the same for the whole row. Then the lanes swap roles: lane 2 * ci + zc owns coefficient ci at z corner zc
    // and walks the 32 staged pixels in order, summing the weighted gradient for both x corners in registers while
    // the key stays the same. When it changes, and at the end of the row, every owner adds its two sums, split by
    // (1 - fy) and fy, to the block histogram: four atomics per lane, on addresses no other lane of the warp touches.
    // The block histogram goes to global memory once at the end.
    //
    // Scattering every pixel's 8 corners x C coefficients from each lane instead serialised: on a large image every
    // lane of a warp sits in the same grid cell, and a shared float atomicAdd is a compare-and-swap loop, so each of
    // those 8 * C atomics retried up to 32 times on a single address.
    constexpr int kGradWarps = 8;
    constexpr int kGradSegments = 4;
    constexpr int kGradTileX = 32 * kGradSegments;
    constexpr int kGradTileY = kGradWarps;
    // Odd stride: owners of different coefficients read the staged pixel from different banks.
    constexpr int kGradStageStride = 33;
    // Larger footprints (small images under a fine grid) add straight to global memory.
    constexpr size_t kGradMaxHistBytes = 16 * 1024;

    __host__ __device__ __forceinline__ float grid_coord(const int i, const int n, const int N) {
        return n > 1 ? static_cast<float>(i) / (n - 1) * (N - 1) : 0.0f;
    }

    struct GridGradPixel {
        float3 rgb;
        float3 grad;
        GridCell cell;
    };

    // dL/dcoefficient of one pixel.
    template <bool ExposureChroma>
    struct CoefficientGradient {
        static constexpr int kCount = ExposureChroma ? kExposureChromaCoefficients : kAffineCoefficients;
        const float* grid;
        const float* shared_offset;
        int L, H, W;

        __device__ __forceinline__ void operator()(const GridGradPixel& s, float (&dL)[kCount]) const {
            if constexpr (ExposureChroma) {
                const GridSampler coefficient(grid, shared_offset, s.cell, L, H, W);
                float sampled[kCount];
#pragma unroll
                for (int ci = 0; ci < kCount; ++ci)
                    sampled[ci] = coefficient(ci);
                float3 grad_rgb_in;
                exposure_chroma_param_vjp(s.rgb, sampled, s.grad, grad_rgb_in, dL);
            } else {
#pragma unroll
                for (int ci = 0; ci < kCount; ++ci)
                    dL[ci] = affine_input(s.rgb, ci) * affine_output(s.grad, ci);
            }
        }
    };

    // hist == nullptr: add to grad_grid directly. Histogram layout is (y, x, z, coefficient), coefficient fastest,
    // so the 2 * C owners of one flush hit 2 * C consecutive words.
    struct GridGradTarget {
        float* hist;
        int xmin, ymin, width;
    };

    template <int C>
    __device__ __forceinline__ void add_grid_grad(
        float* __restrict__ grad_grid, const GridGradTarget& target,
        const int L, const int H, const int W,
        const int ci, const int zi, const int yi, const int xi, const float value) {
        if (target.hist)
            atomicAdd(target.hist + ((((yi - target.ymin) * target.width + (xi - target.xmin)) * L + zi) * C + ci), value);
        else
            atomicAdd(grad_grid + ((ci * L + zi) * H + yi) * W + xi, value);
    }

    template <int C>
    __device__ __forceinline__ void flush_grid_grad_run(
        float* __restrict__ grad_grid, const GridGradTarget& target,
        const int L, const int H, const int W,
        const int key, const int ci, const int zc,
        const int y0, const int y1, const float fy,
        const float acc0, const float acc1) {
        const int x0 = key >> 16;
        const int x1 = min(x0 + 1, W - 1);
        const int zi = min((key & 0xFFFF) + zc, L - 1);
        add_grid_grad<C>(grad_grid, target, L, H, W, ci, zi, y0, x0, acc0 * (1 - fy));
        add_grid_grad<C>(grad_grid, target, L, H, W, ci, zi, y0, x1, acc1 * (1 - fy));
        add_grid_grad<C>(grad_grid, target, L, H, W, ci, zi, y1, x0, acc0 * fy);
        add_grid_grad<C>(grad_grid, target, L, H, W, ci, zi, y1, x1, acc1 * fy);
    }

    template <bool kCHW, bool ExposureChroma, bool Mapped, bool kGated, typename Source>
    __device__ __forceinline__ void accumulate_slice_grid_grad(
        const float* __restrict__ grid,
        FloatImageView rgb,
        const float* __restrict__ grad_output,
        float* __restrict__ grad_grid,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset,
        const int fx_cap, const int fy_cap,
        const GridCoordinates coords,
        const AppearanceGradientGate gate,
        const Source source) {
        const CoefficientGradient<ExposureChroma> coeff_grad{grid, shared_offset, L, H, W};
        constexpr int C = coeff_grad.kCount;
        static_assert(2 * C <= 32, "one owner lane per coefficient and z corner");
        extern __shared__ float hist[];
        __shared__ float stage[kGradWarps][(C + (Mapped ? 3 : 2)) * kGradStageStride];
        __shared__ int stage_key[kGradWarps][32];
        // Store block/warp-uniform tile and row metadata in shared memory so registers stay free
        // across coeff_grad (avoiding spills in ExposureChroma !Mapped at 4 blocks/SM).
        __shared__ int s_tile[4]; // {xmin, ymin, tile_fx, nslots}
        __shared__ int s_row_y0[kGradWarps];
        __shared__ int s_row_y1[kGradWarps];
        __shared__ float s_row_fy[kGradWarps];

        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        const int px0 = blockIdx.x * kGradTileX;
        const int py0 = blockIdx.y * kGradTileY;
        const int px1 = min(px0 + kGradTileX, w);
        const int py1 = min(py0 + kGradTileY, h);

        if constexpr (!Mapped) {
            if (threadIdx.x == 0) {
                // Cells the tile touches; coordinates grow with the pixel index, so the end pixels bound them.
                const int xmin = static_cast<int>(floorf(grid_coord(px0, w, W)));
                const int ymin = static_cast<int>(floorf(grid_coord(py0, h, H)));
                const int xmax = min(static_cast<int>(floorf(grid_coord(px1 - 1, w, W))) + 1, W - 1);
                const int ymax = min(static_cast<int>(floorf(grid_coord(py1 - 1, h, H))) + 1, H - 1);
                const int tile_fx = xmax - xmin + 1;
                const int tile_fy = ymax - ymin + 1;
                const bool use_hist = tile_fx <= fx_cap && tile_fy <= fy_cap;
                s_tile[0] = xmin;
                s_tile[1] = ymin;
                s_tile[2] = tile_fx;
                s_tile[3] = use_hist ? C * L * tile_fx * tile_fy : 0;
            }
            if (lane == 0) {
                const int row_hi = py0 + warp;
                const float ry = row_hi < h ? grid_coord(row_hi, h, H) : 0.0f;
                const int ry0 = static_cast<int>(floorf(ry));
                s_row_y0[warp] = ry0;
                s_row_y1[warp] = min(ry0 + 1, H - 1);
                s_row_fy[warp] = ry - ry0;
            }
            __syncthreads();
            const int nslots = s_tile[3];
            for (int i = threadIdx.x; i < nslots; i += blockDim.x)
                hist[i] = 0.0f;
            __syncthreads();
        }

        const int hi = py0 + warp;
        if (hi < h) {
            int run_key = -1;
            float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
            const auto switch_run = [&](const int key) {
                const int l = threadIdx.x & 31;
                if (l < 2 * C && run_key >= 0) {
                    const int ci = l >> 1;
                    const int zc = l & 1;
                    if constexpr (Mapped) {
                        const int z0 = run_key % L;
                        const int xy = run_key / L;
                        const int x0 = xy % W;
                        const int y0 = xy / W;
                        const int x1 = coords.periodic ? (x0 + 1) % W : min(x0 + 1, W - 1);
                        const int y1 = min(y0 + 1, H - 1);
                        const int zi = min(z0 + zc, L - 1);
                        const int base = (ci * L + zi) * H * W;
                        if (acc00 != 0.0f)
                            atomicAdd(grad_grid + base + y0 * W + x0, acc00);
                        if (acc01 != 0.0f)
                            atomicAdd(grad_grid + base + y0 * W + x1, acc01);
                        if (acc10 != 0.0f)
                            atomicAdd(grad_grid + base + y1 * W + x0, acc10);
                        if (acc11 != 0.0f)
                            atomicAdd(grad_grid + base + y1 * W + x1, acc11);
                    } else {
                        const int w_id = threadIdx.x >> 5;
                        const GridGradTarget target{s_tile[3] > 0 ? hist : nullptr, s_tile[0], s_tile[1], s_tile[2]};
                        flush_grid_grad_run<C>(
                            grad_grid, target, L, H, W, run_key, ci, zc,
                            s_row_y0[w_id], s_row_y1[w_id], s_row_fy[w_id], acc00, acc01);
                    }
                }
                acc00 = acc01 = acc10 = acc11 = 0.0f;
                run_key = key;
            };
            const auto add_pixel = [&](const int p) {
                const int l = threadIdx.x & 31;
                const int ci = l >> 1;
                const int zc = l & 1;
                const float* const st_cur = stage[threadIdx.x >> 5];
                const float fx = st_cur[C * kGradStageStride + p];
                const float fz = st_cur[(C + 1) * kGradStageStride + p];
                const float t = (zc ? fz : 1 - fz) * st_cur[ci * kGradStageStride + p];
                if constexpr (Mapped) {
                    const float fy = st_cur[(C + 2) * kGradStageStride + p];
                    const float t0 = (1 - fy) * t;
                    const float t1 = fy * t;
                    acc00 += (1 - fx) * t0;
                    acc01 += fx * t0;
                    acc10 += (1 - fx) * t1;
                    acc11 += fx * t1;
                } else {
                    acc00 += (1 - fx) * t;
                    acc01 += fx * t;
                }
            };
            for (int seg = px0; seg < px1; seg += 32) {
                const int wi = seg + (threadIdx.x & 31);
                int key = -1;
                if (wi < px1) {
                    const size_t pixel = hi * w + wi;
                    const size_t n = h * w;
                    GridGradPixel s;
                    s.rgb = load_rgb<kCHW>(rgb, pixel, n);
                    s.grad = load_rgb_gradient<kCHW>(grad_output, pixel, n);
                    s.rgb = finite_or(source(s.rgb, wi, hi, w, h), 0.5f);
                    s.grad = finite_or(s.grad, 0.0f);

                    s.cell = locate_grid_cell<Mapped>(coords, s.rgb, wi, hi, w, h, L, H, W);
                    if constexpr (!Mapped) {
                        const int w_id = threadIdx.x >> 5;
                        s.cell.y0 = s_row_y0[w_id];
                        s.cell.y1 = s_row_y1[w_id];
                        s.cell.fy = s_row_fy[w_id];
                    }

                    {
                        const int l = threadIdx.x & 31;
                        const int w_id = threadIdx.x >> 5;
                        float* const st_cur = stage[w_id];
                        st_cur[C * kGradStageStride + l] = s.cell.fx;
                        st_cur[(C + 1) * kGradStageStride + l] = s.cell.fz;
                        if constexpr (Mapped) {
                            st_cur[(C + 2) * kGradStageStride + l] = s.cell.fy;
                            key = (s.cell.y0 * W + s.cell.x0) * L + s.cell.z0;
                        } else {
                            key = (s.cell.x0 << 16) | s.cell.z0;
                            stage_key[w_id][l] = key;
                        }
                    }

                    float dL[C];
                    if constexpr (kGated) {
                        if (appearance_parameters_trainable(gate, wi, hi, w)) {
                            coeff_grad(s, dL);
                        } else {
#pragma unroll
                            for (int c = 0; c < C; ++c)
                                dL[c] = 0.0f;
                        }
                    } else {
                        coeff_grad(s, dL);
                    }
                    float* const st_cur = stage[threadIdx.x >> 5];
                    const int l = threadIdx.x & 31;
#pragma unroll
                    for (int c = 0; c < C; ++c)
                        st_cur[c * kGradStageStride + l] = dL[c];
                }
                __syncwarp();

                const bool owner = (threadIdx.x & 31) < 2 * C;
                // Whole segment in one cell (the usual case on large images): no key checks per pixel.
                const int first = __shfl_sync(0xffffffffu, key, 0);
                if (first >= 0 && __all_sync(0xffffffffu, key == first)) {
                    if (first != run_key)
                        switch_run(first);
                    if (owner) {
#pragma unroll
                        for (int p = 0; p < 32; ++p)
                            add_pixel(p);
                    }
                } else if constexpr (Mapped) {
                    // Group matching (y0, x0, z0) cells across the warp so textured or seam-crossing
                    // segments flush once per distinct cell instead of once per guidance transition.
                    unsigned remaining = __ballot_sync(0xffffffffu, wi < px1);
                    while (remaining) {
                        const int k = __shfl_sync(0xffffffffu, key, __ffs(remaining) - 1);
                        const unsigned group = __ballot_sync(0xffffffffu, wi < px1 && key == k);
                        remaining &= ~group;
                        if (k != run_key)
                            switch_run(k);
                        if (owner) {
                            for (unsigned m = group; m; m &= m - 1)
                                add_pixel(__ffs(m) - 1);
                        }
                    }
                } else {
                    const int* const sk_cur = stage_key[threadIdx.x >> 5];
                    const int count = min(32, px1 - seg);
                    for (int p = 0; p < count; ++p) {
                        if (sk_cur[p] != run_key)
                            switch_run(sk_cur[p]);
                        if (owner)
                            add_pixel(p);
                    }
                }
                __syncwarp();
            }
            switch_run(-1);
        }

        if constexpr (!Mapped) {
            __syncthreads();
            const int xmin = s_tile[0];
            const int ymin = s_tile[1];
            const int tile_fx = s_tile[2];
            const int nslots = s_tile[3];
            for (int i = threadIdx.x; i < nslots; i += blockDim.x) {
                const float v = hist[i];
                if (v == 0.0f)
                    continue;
                int rest = i;
                const int c = rest % C;
                rest /= C;
                const int zi = rest % L;
                rest /= L;
                const int lx = rest % tile_fx;
                const int ly = rest / tile_fx;
                atomicAdd(grad_grid + ((c * L + zi) * H + ymin + ly) * W + xmin + lx, v);
            }
        }
    }

    // Backward is split into two kernels. The fused version kept grad_rgb state
    // (96 cached grid loads, gz chain) and the grid-gradient histogram alive at
    // once and spilled past 250 registers; splitting keeps both below the spill
    // threshold and restores occupancy.

    template <bool kCHW, bool ExposureChroma, bool Mapped, typename Source>
    __device__ __forceinline__ void slice_rgb_grad_pixel(
        const float* __restrict__ grid,
        const FloatImageView& rgb,
        const float* grad_output,
        float* grad_rgb,
        const float* __restrict__ add_grad_in,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset,
        const GridCoordinates& coords, const Source& source) {
        const int wi = blockIdx.x * blockDim.x + threadIdx.x;
        const int hi = blockIdx.y * blockDim.y + threadIdx.y;
        if (wi >= w || hi >= h)
            return;
        const size_t pixel = hi * w + wi;
        const size_t n = h * w;
        const float3 color = finite_or(source(load_rgb<kCHW>(rgb, pixel, n), wi, hi, w, h), 0.5f);
        const float3 grad = finite_or(load_rgb_gradient<kCHW>(grad_output, pixel, n), 0.0f);
        const GridCell cell = locate_grid_cell<Mapped>(coords, color, wi, hi, w, h, L, H, W);
        const float3 out =
            grid_rgb_gradient<ExposureChroma>(GridSampler(grid, shared_offset, cell, L, H, W), cell, L, color, grad);
        const auto store = [&](const size_t at, const float v) {
            grad_rgb[at] = add_grad_in != nullptr ? v + add_grad_in[at] : v;
        };
        store(rgb_index<kCHW>(pixel, n, 0), out.x);
        store(rgb_index<kCHW>(pixel, n, 1), out.y);
        store(rgb_index<kCHW>(pixel, n, 2), out.z);
    }

    template <bool kCHW, bool ExposureChroma, bool Mapped>
    __global__ __launch_bounds__(kBwdThreads* kBwdThreads, 4) void bilateral_grid_slice_rgbgrad_kernel(
        const float* __restrict__ grid,
        FloatImageView rgb,
        const float* grad_output,
        float* grad_rgb,
        const float* __restrict__ add_grad_in,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset,
        const GridCoordinates coords) {
        slice_rgb_grad_pixel<kCHW, ExposureChroma, Mapped>(
            grid, rgb, grad_output, grad_rgb, add_grad_in, L, H, W, h, w, shared_offset, coords, PlainPixel{});
    }

    template <bool kCHW, bool ExposureChroma, bool Mapped, bool kGated>
    __global__ void __launch_bounds__(kGradWarps * 32, 4) bilateral_grid_slice_gridgrad_kernel(
        const float* __restrict__ grid,
        FloatImageView rgb,
        const float* __restrict__ grad_output,
        float* __restrict__ grad_grid,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset,
        const int fx_cap, const int fy_cap,
        const GridCoordinates coords,
        const AppearanceGradientGate gate) {
        accumulate_slice_grid_grad<kCHW, ExposureChroma, Mapped, kGated>(
            grid, rgb, grad_output, grad_grid, L, H, W, h, w, shared_offset, fx_cap, fy_cap, coords, gate,
            PlainPixel{});
    }

    // Fused PPISP_fwd -> BilateralGrid backward kernels (eliminates 2nd ppisp_fwd replay & FP16 buffer).
    template <bool ExposureChroma, bool Mapped, bool kGated>
    __global__ void __launch_bounds__(kGradWarps * 32, 4) ppisp_bilateral_slice_gridgrad_chw_kernel(
        const PPISPParamsView ppisp,
        const float* __restrict__ grid,
        FloatImageView raw_rgb,
        const float* __restrict__ grad_output,
        float* __restrict__ grad_grid,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset,
        const int fx_cap, const int fy_cap,
        const GridCoordinates coords,
        const AppearanceGradientGate gate) {
        __shared__ PPISPBlockConstants s_c;
        if (threadIdx.x == 0)
            load_ppisp_block_constants(ppisp, s_c);
        __syncthreads();
        accumulate_slice_grid_grad<true, ExposureChroma, Mapped, kGated>(
            grid, raw_rgb, grad_output, grad_grid, L, H, W, h, w, shared_offset, fx_cap, fy_cap, coords, gate,
            PPISPPixel{s_c, ppisp.camera_idx, ppisp.frame_idx});
    }

    template <bool ExposureChroma, bool Mapped>
    __global__ __launch_bounds__(kBwdThreads* kBwdThreads, 4) void ppisp_bilateral_slice_rgbgrad_chw_kernel(
        const PPISPParamsView ppisp,
        const float* __restrict__ grid,
        FloatImageView raw_rgb,
        const float* grad_output,
        float* grad_mid_rgb,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset,
        const GridCoordinates coords) {
        __shared__ PPISPBlockConstants s_c;
        if (threadIdx.x == 0 && threadIdx.y == 0)
            load_ppisp_block_constants(ppisp, s_c);
        __syncthreads();
        slice_rgb_grad_pixel<true, ExposureChroma, Mapped>(
            grid, raw_rgb, grad_output, grad_mid_rgb, nullptr, L, H, W, h, w, shared_offset, coords,
            PPISPPixel{s_c, ppisp.camera_idx, ppisp.frame_idx});
    }

    struct GridGradLaunch {
        dim3 blocks;
        int fx_cap;
        int fy_cap;
        size_t smem;
    };

    // Upper bound of the grid cells along one axis under a tile of `tile` pixels, the +1 corner included.
    static int grid_grad_footprint_bound(const int tile, const int n, const int N) {
        if (n <= 1)
            return std::min(N, 2);
        const double span = static_cast<double>(tile - 1) * (N - 1) / (n - 1);
        return std::min(N, static_cast<int>(span) + 3);
    }

    static GridGradLaunch grid_grad_launch(const bool exposure_chroma, const int L, const int H, const int W, const int h, const int w,
                                           const bool mapped) {
        GridGradLaunch launch{
            dim3((w + kGradTileX - 1) / kGradTileX, (h + kGradTileY - 1) / kGradTileY),
            mapped ? 0 : grid_grad_footprint_bound(kGradTileX, w, W),
            mapped ? 0 : grid_grad_footprint_bound(kGradTileY, h, H),
            0};
        if (mapped)
            return launch;
        const int C = exposure_chroma ? kExposureChromaCoefficients : kAffineCoefficients;
        const size_t bytes = sizeof(float) * C * L * launch.fx_cap * launch.fy_cap;
        if (bytes > kGradMaxHistBytes) {
            launch.fx_cap = 0;
            launch.fy_cap = 0;
        } else {
            launch.smem = bytes;
        }
        return launch;
    }

    static dim3 rgb_grad_blocks(const int h, const int w) {
        return {static_cast<unsigned>((w + kBwdThreads - 1) / kBwdThreads),
                static_cast<unsigned>((h + kBwdThreads - 1) / kBwdThreads)};
    }

    // The grid gradient runs first because grad_rgb may alias grad_output.
    void launch_bilateral_grid_slice_backward(
        const float* grid, FloatImageView rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset, BilateralSliceMode mode,
        cudaStream_t stream, GridCoordinates coords, AppearanceGradientGate gate, const float* add_grad_in) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        LFS_ASSERT_MSG(appearance_gradient_gate_valid(gate, w, h), "BilateralGrid appearance gate is incomplete");
        stream = resolve_stream(stream);
        const GridGradLaunch gg = grid_grad_launch(mode.exposure_chroma, L, H, W, h, w, coords.uv != nullptr);
        const auto grid_grad = [&]<bool kCHW, bool ExposureChroma, bool Mapped, bool Gated>() {
            bilateral_grid_slice_gridgrad_kernel<kCHW, ExposureChroma, Mapped, Gated>
                <<<gg.blocks, kGradWarps * 32, gg.smem, stream>>>(
                    grid, rgb, grad_output, grad_grid, L, H, W, h, w, shared_offset, gg.fx_cap, gg.fy_cap, coords,
                    gate);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_gridgrad");
        };
        const auto rgb_grad = [&]<bool kCHW, bool ExposureChroma, bool Mapped>() {
            bilateral_grid_slice_rgbgrad_kernel<kCHW, ExposureChroma, Mapped>
                <<<rgb_grad_blocks(h, w), dim3(kBwdThreads, kBwdThreads), 0, stream>>>(
                    grid, rgb, grad_output, grad_rgb, add_grad_in, L, H, W, h, w, shared_offset, coords);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_rgbgrad");
        };
        dispatch_flags(grid_grad, mode.chw, mode.exposure_chroma, coords.uv != nullptr, gate.seal != nullptr);
        dispatch_flags(rgb_grad, mode.chw, mode.exposure_chroma, coords.uv != nullptr);
    }

    void launch_ppisp_bilateral_slice_backward_chw(
        PPISPParamsView ppisp,
        const float* grid, FloatImageView raw_rgb, const float* grad_output,
        float* grad_grid, float* grad_mid_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset, bool exposure_chroma,
        cudaStream_t stream, GridCoordinates coords, AppearanceGradientGate gate) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        LFS_ASSERT_MSG(appearance_gradient_gate_valid(gate, w, h),
                       "Fused PPISP+BilateralGrid appearance gate is incomplete");
        stream = resolve_stream(stream);
        const GridGradLaunch gg = grid_grad_launch(exposure_chroma, L, H, W, h, w, coords.uv != nullptr);
        const auto grid_grad = [&]<bool ExposureChroma, bool Mapped, bool Gated>() {
            ppisp_bilateral_slice_gridgrad_chw_kernel<ExposureChroma, Mapped, Gated>
                <<<gg.blocks, kGradWarps * 32, gg.smem, stream>>>(
                    ppisp, grid, raw_rgb, grad_output, grad_grid, L, H, W, h, w, shared_offset,
                    gg.fx_cap, gg.fy_cap, coords, gate);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.ppisp_slice_gridgrad_chw");
        };
        const auto rgb_grad = [&]<bool ExposureChroma, bool Mapped>() {
            ppisp_bilateral_slice_rgbgrad_chw_kernel<ExposureChroma, Mapped>
                <<<rgb_grad_blocks(h, w), dim3(kBwdThreads, kBwdThreads), 0, stream>>>(
                    ppisp, grid, raw_rgb, grad_output, grad_mid_rgb, L, H, W, h, w, shared_offset, coords);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.ppisp_slice_rgbgrad_chw");
        };
        dispatch_flags(grid_grad, exposure_chroma, coords.uv != nullptr, gate.seal != nullptr);
        dispatch_flags(rgb_grad, exposure_chroma, coords.uv != nullptr);
    }

    __global__ void bilateral_grid_adam_update_kernel(
        float* __restrict__ grid,
        float* __restrict__ exp_avg,
        float* __restrict__ exp_avg_sq,
        const float* __restrict__ grad_grid,
        const int num_elements,
        const float lr, const float beta1, const float beta2,
        const float bias_corr1_rcp, const float bias_corr2_sqrt_rcp, const float eps,
        const float moment_scale_avg, const float moment_scale_avg_sq,
        float* __restrict__ grad_to_zero) {

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= num_elements)
            return;

        const float g = grad_grid[idx];
        float m = exp_avg[idx] * moment_scale_avg;
        float v = exp_avg_sq[idx] * moment_scale_avg_sq;

        m = beta1 * m + (1.0f - beta1) * g;
        v = beta2 * v + (1.0f - beta2) * g * g;

        exp_avg[idx] = m;
        exp_avg_sq[idx] = v;

        const float m_hat = m * bias_corr1_rcp;
        const float v_hat = v * bias_corr2_sqrt_rcp * bias_corr2_sqrt_rcp;

        grid[idx] -= lr * m_hat / (sqrtf(v_hat) + eps);
        if (grad_to_zero != nullptr) {
            grad_to_zero[idx] = 0.0f;
        }
    }

    void launch_bilateral_grid_adam_update(
        float* grid, float* exp_avg, float* exp_avg_sq, const float* grad_grid,
        int num_elements, float lr, float beta1, float beta2,
        float bias_corr1_rcp, float bias_corr2_sqrt_rcp, float eps,
        cudaStream_t stream, float moment_scale_avg, float moment_scale_avg_sq,
        float* grad_to_zero) {
        stream = resolve_stream(stream);

        const int blocks = (num_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
        bilateral_grid_adam_update_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            grid, exp_avg, exp_avg_sq, grad_grid, num_elements,
            lr, beta1, beta2, bias_corr1_rcp, bias_corr2_sqrt_rcp, eps,
            moment_scale_avg, moment_scale_avg_sq, grad_to_zero);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.adam_update");
    }

    // One block per channel: reduces spatial mean in smem and shifts the slice in-place.
    __global__ void bilateral_grid_project_slice_in_place_kernel(
        float* __restrict__ grid_slice,
        const float* __restrict__ identity,
        float* __restrict__ mean_out,
        const int spatial) {
        const int ci = static_cast<int>(blockIdx.x);
        float* const ch = grid_slice + static_cast<size_t>(ci) * static_cast<size_t>(spatial);
        float local = 0.0f;
        for (int i = static_cast<int>(threadIdx.x); i < spatial; i += BLOCK_SIZE) {
            local += ch[i];
        }
        // Warp + block reduction
        for (int offset = 16; offset > 0; offset >>= 1)
            local += __shfl_down_sync(0xffffffffu, local, offset);
        __shared__ float s_warps[BLOCK_SIZE / 32];
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        if (lane == 0)
            s_warps[warp] = local;
        __syncthreads();
        __shared__ float s_shift;
        if (threadIdx.x == 0) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < BLOCK_SIZE / 32; ++w)
                total += s_warps[w];
            const float mean = total / static_cast<float>(spatial);
            if (mean_out != nullptr)
                mean_out[ci] = mean;
            s_shift = identity[ci] - mean;
        }
        __syncthreads();
        const float shift = s_shift;
        for (int i = static_cast<int>(threadIdx.x); i < spatial; i += BLOCK_SIZE) {
            ch[i] += shift;
        }
    }

    __global__ void bilateral_grid_scale_moments_kernel(
        float* __restrict__ exp_avg,
        float* __restrict__ exp_avg_sq,
        const int num_elements,
        const float scale_avg,
        const float scale_avg_sq) {

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= num_elements)
            return;
        exp_avg[idx] *= scale_avg;
        exp_avg_sq[idx] *= scale_avg_sq;
    }

    void launch_bilateral_grid_scale_moments(
        float* exp_avg, float* exp_avg_sq, int num_elements,
        float scale_avg, float scale_avg_sq,
        cudaStream_t stream) {
        if (num_elements <= 0)
            return;
        stream = resolve_stream(stream);

        const int blocks = (num_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
        bilateral_grid_scale_moments_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            exp_avg, exp_avg_sq, num_elements, scale_avg, scale_avg_sq);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.scale_moments");
    }

    __global__ void bilateral_grid_project_mean_kernel(
        float* __restrict__ grids,
        const float* __restrict__ mean,
        const float* __restrict__ identity,
        const int N, const int C, const int spatial, const int per_image) {

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int total = N * C * spatial;
        if (idx >= total)
            return;

        int tmp = idx;
        tmp /= spatial;
        const int ci = tmp % C;
        tmp /= C;
        const int ni = tmp;
        const float m = per_image ? mean[ni * C + ci] : mean[ci];
        grids[idx] += identity[ci] - m;
    }

    void launch_bilateral_grid_project_mean(
        float* grids, const float* mean, const float* identity,
        int N, int C, int L, int H, int W, int per_image,
        cudaStream_t stream) {
        assert(N > 0 && C > 0 && L > 0 && H > 0 && W > 0);
        stream = resolve_stream(stream);
        const int spatial = L * H * W;
        const int total = N * C * spatial;
        const int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
        bilateral_grid_project_mean_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            grids, mean, identity, N, C, spatial, per_image);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.project_mean");
    }

    void launch_bilateral_grid_project_slice_in_place(
        float* grid_slice, const float* identity, float* mean_out,
        int C, int L, int H, int W,
        cudaStream_t stream) {
        assert(C > 0 && L > 0 && H > 0 && W > 0);
        stream = resolve_stream(stream);
        const int spatial = L * H * W;
        bilateral_grid_project_slice_in_place_kernel<<<C, BLOCK_SIZE, 0, stream>>>(
            grid_slice, identity, mean_out, spatial);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.project_slice_in_place");
    }

    __global__ void bilateral_grid_update_shared_offset_kernel(
        float* __restrict__ channel_sum,
        float* __restrict__ shared_offset,
        const float* __restrict__ identity,
        const float* __restrict__ mean_old,
        const float* __restrict__ mean_new,
        const int C, const float spatial, const float inv_n_spatial) {
        const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (c >= C)
            return;
        channel_sum[c] += (mean_new[c] - mean_old[c]) * spatial;
        shared_offset[c] = identity[c] - channel_sum[c] * inv_n_spatial;
    }

    void launch_bilateral_grid_update_shared_offset(
        float* channel_sum, float* shared_offset,
        const float* identity, const float* mean_old, const float* mean_new,
        int C, float spatial, float inv_n_spatial,
        cudaStream_t stream) {
        assert(C > 0);
        stream = resolve_stream(stream);
        const int blocks = (C + BLOCK_SIZE - 1) / BLOCK_SIZE;
        bilateral_grid_update_shared_offset_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            channel_sum, shared_offset, identity, mean_old, mean_new, C, spatial, inv_n_spatial);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.update_shared_offset");
    }

} // namespace lfs::training::kernels
