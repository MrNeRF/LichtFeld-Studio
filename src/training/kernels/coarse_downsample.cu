/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "coarse_downsample.cuh"
#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <type_traits>

namespace lfs::training::kernels {

    namespace {

        template <typename T>
        __device__ __forceinline__ float load_as_float(const T* ptr, const int idx) {
            return static_cast<float>(ptr[idx]);
        }

        template <typename T>
        __device__ __forceinline__ void store_from_float(T* ptr, const int idx, const float value) {
            if constexpr (std::is_same_v<T, uint8_t>) {
                const float clamped = fminf(fmaxf(value, 0.0f), 255.0f);
                ptr[idx] = static_cast<uint8_t>(lrintf(clamped));
            } else {
                ptr[idx] = value;
            }
        }

        template <typename T, int FACTOR>
        __global__ __launch_bounds__(256, 4) void coarse_downsample_exact_box_chw_kernel(
            const T* __restrict__ src,
            T* __restrict__ dst,
            const int channels,
            const int src_h,
            const int src_w,
            const int dst_h,
            const int dst_w) {
            const int ox = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
            const int oy = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
            const int c = static_cast<int>(blockIdx.z);
            if (ox >= dst_w || oy >= dst_h || c >= channels)
                return;

            const int src_plane = c * src_h * src_w;
            const int dst_plane = c * dst_h * dst_w;
            const int y0 = oy * FACTOR;
            const int x0 = ox * FACTOR;
            constexpr float kInvArea = 1.0f / static_cast<float>(FACTOR * FACTOR);

            float sum = 0.0f;
#pragma unroll
            for (int dy = 0; dy < FACTOR; ++dy) {
                const int row = src_plane + (y0 + dy) * src_w + x0;
#pragma unroll
                for (int dx = 0; dx < FACTOR; ++dx) {
                    sum += load_as_float(src, row + dx);
                }
            }
            store_from_float(dst, dst_plane + oy * dst_w + ox, sum * kInvArea);
        }

        template <typename T>
        __global__ __launch_bounds__(256, 4) void coarse_downsample_area_chw_kernel(
            const T* __restrict__ src,
            T* __restrict__ dst,
            const int channels,
            const int src_h,
            const int src_w,
            const int dst_h,
            const int dst_w,
            const float scale_y,
            const float scale_x) {
            const int ox = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
            const int oy = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
            const int c = static_cast<int>(blockIdx.z);
            if (ox >= dst_w || oy >= dst_h || c >= channels)
                return;

            const float fy0 = static_cast<float>(oy) * scale_y;
            const float fy1 = static_cast<float>(oy + 1) * scale_y;
            const float fx0 = static_cast<float>(ox) * scale_x;
            const float fx1 = static_cast<float>(ox + 1) * scale_x;

            const int iy0 = max(0, static_cast<int>(floorf(fy0)));
            const int iy1 = min(src_h, static_cast<int>(ceilf(fy1)));
            const int ix0 = max(0, static_cast<int>(floorf(fx0)));
            const int ix1 = min(src_w, static_cast<int>(ceilf(fx1)));

            const int src_plane = c * src_h * src_w;
            const int dst_plane = c * dst_h * dst_w;

            float sum = 0.0f;
            float w_sum = 0.0f;
            for (int iy = iy0; iy < iy1; ++iy) {
                const float wy = fminf(fy1, static_cast<float>(iy + 1)) - fmaxf(fy0, static_cast<float>(iy));
                if (wy <= 0.0f)
                    continue;
                const int row = src_plane + iy * src_w;
                for (int ix = ix0; ix < ix1; ++ix) {
                    const float wx = fminf(fx1, static_cast<float>(ix + 1)) - fmaxf(fx0, static_cast<float>(ix));
                    if (wx <= 0.0f)
                        continue;
                    const float w = wy * wx;
                    sum += w * load_as_float(src, row + ix);
                    w_sum += w;
                }
            }
            const float avg = (w_sum > 0.0f) ? (sum / w_sum) : 0.0f;
            store_from_float(dst, dst_plane + oy * dst_w + ox, avg);
        }

        __global__ __launch_bounds__(256, 4) void coarse_renormalize_normals_3chw_kernel(
            float* __restrict__ normals_3chw,
            const int hw) {
            const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
            if (idx >= hw)
                return;
            const float nx = normals_3chw[idx];
            const float ny = normals_3chw[hw + idx];
            const float nz = normals_3chw[2 * hw + idx];
            const float norm_sq = nx * nx + ny * ny + nz * nz;
            if (norm_sq > 1e-12f && isfinite(norm_sq)) {
                const float inv_norm = rsqrtf(norm_sq);
                normals_3chw[idx] = nx * inv_norm;
                normals_3chw[hw + idx] = ny * inv_norm;
                normals_3chw[2 * hw + idx] = nz * inv_norm;
            } else {
                normals_3chw[idx] = 0.0f;
                normals_3chw[hw + idx] = 0.0f;
                normals_3chw[2 * hw + idx] = 0.0f;
            }
        }

        __global__ __launch_bounds__(256, 4) void coarse_downsample_depth_area_kernel(
            const float* __restrict__ src,
            float* __restrict__ dst,
            const int src_h,
            const int src_w,
            const int dst_h,
            const int dst_w,
            const float scale_y,
            const float scale_x) {
            const int ox = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
            const int oy = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
            if (ox >= dst_w || oy >= dst_h)
                return;

            const float fy0 = static_cast<float>(oy) * scale_y;
            const float fy1 = static_cast<float>(oy + 1) * scale_y;
            const float fx0 = static_cast<float>(ox) * scale_x;
            const float fx1 = static_cast<float>(ox + 1) * scale_x;

            const int iy0 = max(0, static_cast<int>(floorf(fy0)));
            const int iy1 = min(src_h, static_cast<int>(ceilf(fy1)));
            const int ix0 = max(0, static_cast<int>(floorf(fx0)));
            const int ix1 = min(src_w, static_cast<int>(ceilf(fx1)));

            float sum = 0.0f;
            float w_sum = 0.0f;
            for (int iy = iy0; iy < iy1; ++iy) {
                const float wy = fminf(fy1, static_cast<float>(iy + 1)) - fmaxf(fy0, static_cast<float>(iy));
                if (wy <= 0.0f)
                    continue;
                const int row = iy * src_w;
                for (int ix = ix0; ix < ix1; ++ix) {
                    const float d = src[row + ix];
                    if (!(d > 0.0f) || !isfinite(d))
                        continue;
                    const float wx = fminf(fx1, static_cast<float>(ix + 1)) - fmaxf(fx0, static_cast<float>(ix));
                    if (wx <= 0.0f)
                        continue;
                    const float w = wy * wx;
                    sum += w * d;
                    w_sum += w;
                }
            }
            dst[oy * dst_w + ox] = (w_sum > 0.0f) ? (sum / w_sum) : 0.0f;
        }

        __global__ __launch_bounds__(256, 4) void coarse_downsample_bool_area_kernel(
            const uint8_t* __restrict__ src,
            uint8_t* __restrict__ dst,
            const int src_h,
            const int src_w,
            const int dst_h,
            const int dst_w,
            const float scale_y,
            const float scale_x) {
            const int ox = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
            const int oy = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
            if (ox >= dst_w || oy >= dst_h)
                return;

            const float fy0 = static_cast<float>(oy) * scale_y;
            const float fy1 = static_cast<float>(oy + 1) * scale_y;
            const float fx0 = static_cast<float>(ox) * scale_x;
            const float fx1 = static_cast<float>(ox + 1) * scale_x;

            const int iy0 = max(0, static_cast<int>(floorf(fy0)));
            const int iy1 = min(src_h, static_cast<int>(ceilf(fy1)));
            const int ix0 = max(0, static_cast<int>(floorf(fx0)));
            const int ix1 = min(src_w, static_cast<int>(ceilf(fx1)));

            float sum = 0.0f;
            float w_sum = 0.0f;
            for (int iy = iy0; iy < iy1; ++iy) {
                const float wy = fminf(fy1, static_cast<float>(iy + 1)) - fmaxf(fy0, static_cast<float>(iy));
                if (wy <= 0.0f)
                    continue;
                const int row = iy * src_w;
                for (int ix = ix0; ix < ix1; ++ix) {
                    const float wx = fminf(fx1, static_cast<float>(ix + 1)) - fmaxf(fx0, static_cast<float>(ix));
                    if (wx <= 0.0f)
                        continue;
                    const float w = wy * wx;
                    sum += (src[row + ix] != 0) ? w : 0.0f;
                    w_sum += w;
                }
            }
            dst[oy * dst_w + ox] = (w_sum > 0.0f && (sum / w_sum) >= 0.5f) ? uint8_t{1} : uint8_t{0};
        }

        template <typename T>
        void dispatch_downsample_chw(
            const T* d_src_chw,
            T* d_dst_chw,
            const int channels,
            const int src_h,
            const int src_w,
            const int dst_h,
            const int dst_w,
            const cudaStream_t stream) {
            if (channels <= 0 || src_h <= 0 || src_w <= 0 || dst_h <= 0 || dst_w <= 0)
                return;
            const dim3 block(16, 16, 1);
            const dim3 grid(
                static_cast<unsigned int>((dst_w + 15) / 16),
                static_cast<unsigned int>((dst_h + 15) / 16),
                static_cast<unsigned int>(channels));
            if (src_h == dst_h * 2 && src_w == dst_w * 2) {
                coarse_downsample_exact_box_chw_kernel<T, 2><<<grid, block, 0, stream>>>(
                    d_src_chw, d_dst_chw, channels, src_h, src_w, dst_h, dst_w);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.coarse.downsample_exact_2x");
            } else if (src_h == dst_h * 4 && src_w == dst_w * 4) {
                coarse_downsample_exact_box_chw_kernel<T, 4><<<grid, block, 0, stream>>>(
                    d_src_chw, d_dst_chw, channels, src_h, src_w, dst_h, dst_w);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.coarse.downsample_exact_4x");
            } else {
                const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
                const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
                coarse_downsample_area_chw_kernel<T><<<grid, block, 0, stream>>>(
                    d_src_chw, d_dst_chw, channels, src_h, src_w, dst_h, dst_w, scale_y, scale_x);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.coarse.downsample_area");
            }
        }

        struct TensorSpatialLayout {
            int channels = 0;
            int height = 0;
            int width = 0;
            lfs::core::TensorShape out_shape;
            bool valid = false;
        };

        TensorSpatialLayout parse_chw_layout(
            const lfs::core::Tensor& src,
            const int dst_h,
            const int dst_w) {
            TensorSpatialLayout layout{};
            if (!src.is_valid() || dst_h <= 0 || dst_w <= 0)
                return layout;
            const auto& dims = src.shape();
            if (src.ndim() == 3) {
                layout.channels = static_cast<int>(dims[0]);
                layout.height = static_cast<int>(dims[1]);
                layout.width = static_cast<int>(dims[2]);
                layout.out_shape = lfs::core::TensorShape({dims[0], static_cast<size_t>(dst_h), static_cast<size_t>(dst_w)});
                layout.valid = true;
            } else if (src.ndim() == 4 && dims[0] == 1) {
                layout.channels = static_cast<int>(dims[1]);
                layout.height = static_cast<int>(dims[2]);
                layout.width = static_cast<int>(dims[3]);
                layout.out_shape = lfs::core::TensorShape({size_t{1}, dims[1], static_cast<size_t>(dst_h), static_cast<size_t>(dst_w)});
                layout.valid = true;
            }
            return layout;
        }

        TensorSpatialLayout parse_hw_layout(
            const lfs::core::Tensor& src,
            const int dst_h,
            const int dst_w) {
            TensorSpatialLayout layout{};
            if (!src.is_valid() || dst_h <= 0 || dst_w <= 0)
                return layout;
            const auto& dims = src.shape();
            if (src.ndim() == 2) {
                layout.channels = 1;
                layout.height = static_cast<int>(dims[0]);
                layout.width = static_cast<int>(dims[1]);
                layout.out_shape = lfs::core::TensorShape({static_cast<size_t>(dst_h), static_cast<size_t>(dst_w)});
                layout.valid = true;
            } else if (src.ndim() == 3 && dims[0] == 1) {
                layout.channels = 1;
                layout.height = static_cast<int>(dims[1]);
                layout.width = static_cast<int>(dims[2]);
                layout.out_shape = lfs::core::TensorShape({size_t{1}, static_cast<size_t>(dst_h), static_cast<size_t>(dst_w)});
                layout.valid = true;
            } else if (src.ndim() == 4 && dims[0] == 1 && dims[1] == 1) {
                layout.channels = 1;
                layout.height = static_cast<int>(dims[2]);
                layout.width = static_cast<int>(dims[3]);
                layout.out_shape = lfs::core::TensorShape({size_t{1}, size_t{1}, static_cast<size_t>(dst_h), static_cast<size_t>(dst_w)});
                layout.valid = true;
            }
            return layout;
        }

    } // namespace

    void launch_coarse_downsample_chw_f32(
        const float* const d_src_chw,
        float* const d_dst_chw,
        const int channels,
        const int src_h,
        const int src_w,
        const int dst_h,
        const int dst_w,
        const bool renormalize_normals,
        const cudaStream_t stream) {
        const cudaStream_t s = lfs::resolve_stream(stream);
        dispatch_downsample_chw<float>(d_src_chw, d_dst_chw, channels, src_h, src_w, dst_h, dst_w, s);
        if (renormalize_normals && channels == 3 && dst_h > 0 && dst_w > 0) {
            const int hw = dst_h * dst_w;
            constexpr int kBlock = 256;
            const int grid = (hw + kBlock - 1) / kBlock;
            coarse_renormalize_normals_3chw_kernel<<<grid, kBlock, 0, s>>>(d_dst_chw, hw);
            LFS_CUDA_LAUNCH_CHECK(s, "training.coarse.renormalize_normals");
        }
    }

    void launch_coarse_downsample_chw_u8(
        const uint8_t* const d_src_chw,
        uint8_t* const d_dst_chw,
        const int channels,
        const int src_h,
        const int src_w,
        const int dst_h,
        const int dst_w,
        const cudaStream_t stream) {
        const cudaStream_t s = lfs::resolve_stream(stream);
        dispatch_downsample_chw<uint8_t>(d_src_chw, d_dst_chw, channels, src_h, src_w, dst_h, dst_w, s);
    }

    void launch_coarse_downsample_hw_depth_f32(
        const float* const d_src_hw,
        float* const d_dst_hw,
        const int src_h,
        const int src_w,
        const int dst_h,
        const int dst_w,
        const cudaStream_t stream) {
        if (src_h <= 0 || src_w <= 0 || dst_h <= 0 || dst_w <= 0)
            return;
        const cudaStream_t s = lfs::resolve_stream(stream);
        const dim3 block(16, 16);
        const dim3 grid(
            static_cast<unsigned int>((dst_w + 15) / 16),
            static_cast<unsigned int>((dst_h + 15) / 16));
        const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
        const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
        coarse_downsample_depth_area_kernel<<<grid, block, 0, s>>>(
            d_src_hw, d_dst_hw, src_h, src_w, dst_h, dst_w, scale_y, scale_x);
        LFS_CUDA_LAUNCH_CHECK(s, "training.coarse.downsample_depth");
    }

    void launch_coarse_downsample_hw_bool(
        const uint8_t* const d_src_hw,
        uint8_t* const d_dst_hw,
        const int src_h,
        const int src_w,
        const int dst_h,
        const int dst_w,
        const cudaStream_t stream) {
        if (src_h <= 0 || src_w <= 0 || dst_h <= 0 || dst_w <= 0)
            return;
        const cudaStream_t s = lfs::resolve_stream(stream);
        const dim3 block(16, 16);
        const dim3 grid(
            static_cast<unsigned int>((dst_w + 15) / 16),
            static_cast<unsigned int>((dst_h + 15) / 16));
        const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
        const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
        coarse_downsample_bool_area_kernel<<<grid, block, 0, s>>>(
            d_src_hw, d_dst_hw, src_h, src_w, dst_h, dst_w, scale_y, scale_x);
        LFS_CUDA_LAUNCH_CHECK(s, "training.coarse.downsample_bool");
    }

    lfs::core::Tensor coarse_downsample_image(
        const lfs::core::Tensor& src,
        const int dst_h,
        const int dst_w,
        const cudaStream_t stream) {
        const auto layout = parse_chw_layout(src, dst_h, dst_w);
        if (!layout.valid || (layout.height == dst_h && layout.width == dst_w))
            return src;
        LFS_ASSERT_MSG(src.device() == lfs::core::Device::CUDA,
                       "coarse_downsample_image requires a CUDA tensor");
        const cudaStream_t s = lfs::resolve_stream(stream);
        auto contig = src.is_contiguous() ? src : src.contiguous();
        contig.sync_to_stream(s);
        auto out = lfs::core::Tensor::empty(layout.out_shape, lfs::core::Device::CUDA, contig.dtype());
        out.set_stream(s);
        if (contig.dtype() == lfs::core::DataType::Float32) {
            launch_coarse_downsample_chw_f32(
                contig.ptr<float>(), out.ptr<float>(),
                layout.channels, layout.height, layout.width, dst_h, dst_w, false, s);
        } else if (contig.dtype() == lfs::core::DataType::UInt8) {
            launch_coarse_downsample_chw_u8(
                contig.ptr<uint8_t>(), out.ptr<uint8_t>(),
                layout.channels, layout.height, layout.width, dst_h, dst_w, s);
        } else {
            LFS_ASSERT_MSG(false, "coarse_downsample_image supports Float32 and UInt8 tensors");
        }
        return out;
    }

    lfs::core::Tensor coarse_downsample_mask(
        const lfs::core::Tensor& src,
        const int dst_h,
        const int dst_w,
        const cudaStream_t stream) {
        const auto layout = parse_hw_layout(src, dst_h, dst_w);
        if (!layout.valid || (layout.height == dst_h && layout.width == dst_w))
            return src;
        LFS_ASSERT_MSG(src.device() == lfs::core::Device::CUDA,
                       "coarse_downsample_mask requires a CUDA tensor");
        const cudaStream_t s = lfs::resolve_stream(stream);
        auto contig = src.is_contiguous() ? src : src.contiguous();
        contig.sync_to_stream(s);
        auto out = lfs::core::Tensor::empty(layout.out_shape, lfs::core::Device::CUDA, contig.dtype());
        out.set_stream(s);
        if (contig.dtype() == lfs::core::DataType::Float32) {
            launch_coarse_downsample_chw_f32(
                contig.ptr<float>(), out.ptr<float>(),
                1, layout.height, layout.width, dst_h, dst_w, false, s);
        } else if (contig.dtype() == lfs::core::DataType::UInt8) {
            launch_coarse_downsample_chw_u8(
                contig.ptr<uint8_t>(), out.ptr<uint8_t>(),
                1, layout.height, layout.width, dst_h, dst_w, s);
        } else if (contig.dtype() == lfs::core::DataType::Bool) {
            launch_coarse_downsample_hw_bool(
                contig.ptr<uint8_t>(), out.ptr<uint8_t>(),
                layout.height, layout.width, dst_h, dst_w, s);
        } else {
            LFS_ASSERT_MSG(false, "coarse_downsample_mask supports Float32, UInt8, and Bool tensors");
        }
        return out;
    }

    lfs::core::Tensor coarse_downsample_depth(
        const lfs::core::Tensor& src,
        const int dst_h,
        const int dst_w,
        const cudaStream_t stream) {
        const auto layout = parse_hw_layout(src, dst_h, dst_w);
        if (!layout.valid || (layout.height == dst_h && layout.width == dst_w))
            return src;
        LFS_ASSERT_MSG(src.device() == lfs::core::Device::CUDA &&
                           src.dtype() == lfs::core::DataType::Float32,
                       "coarse_downsample_depth requires a Float32 CUDA tensor");
        const cudaStream_t s = lfs::resolve_stream(stream);
        auto contig = src.is_contiguous() ? src : src.contiguous();
        contig.sync_to_stream(s);
        auto out = lfs::core::Tensor::empty(layout.out_shape, lfs::core::Device::CUDA, lfs::core::DataType::Float32);
        out.set_stream(s);
        launch_coarse_downsample_hw_depth_f32(
            contig.ptr<float>(), out.ptr<float>(),
            layout.height, layout.width, dst_h, dst_w, s);
        return out;
    }

    lfs::core::Tensor coarse_downsample_normals(
        const lfs::core::Tensor& src,
        const int dst_h,
        const int dst_w,
        const cudaStream_t stream) {
        const auto layout = parse_chw_layout(src, dst_h, dst_w);
        if (!layout.valid || (layout.height == dst_h && layout.width == dst_w))
            return src;
        LFS_ASSERT_MSG(src.device() == lfs::core::Device::CUDA &&
                           src.dtype() == lfs::core::DataType::Float32 &&
                           layout.channels == 3,
                       "coarse_downsample_normals requires a 3-channel Float32 CUDA tensor");
        const cudaStream_t s = lfs::resolve_stream(stream);
        auto contig = src.is_contiguous() ? src : src.contiguous();
        contig.sync_to_stream(s);
        auto out = lfs::core::Tensor::empty(layout.out_shape, lfs::core::Device::CUDA, lfs::core::DataType::Float32);
        out.set_stream(s);
        launch_coarse_downsample_chw_f32(
            contig.ptr<float>(), out.ptr<float>(),
            3, layout.height, layout.width, dst_h, dst_w, true, s);
        return out;
    }

} // namespace lfs::training::kernels
