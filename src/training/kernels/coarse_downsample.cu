/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "coarse_downsample.cuh"
#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"

#include <cstdint>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <type_traits>

namespace lfs::training::kernels {

    namespace {

        // What a downsampled image averages: which pixels count, their value, and how the mean is stored.
        template <typename T>
        struct ImagePixels {
            using Type = T;
            static constexpr auto DTYPE =
                std::is_same_v<T, float> ? lfs::core::DataType::Float32 : lfs::core::DataType::UInt8;
            static constexpr bool ALL_COUNT = true;
            static constexpr bool MINIMUM = false;

            static __device__ __forceinline__ float value(const T pixel) { return static_cast<float>(pixel); }
            static __device__ __forceinline__ T store(const float mean) {
                if constexpr (std::is_same_v<T, uint8_t>)
                    return static_cast<uint8_t>(lrintf(fminf(fmaxf(mean, 0.0f), 255.0f)));
                else
                    return mean;
            }
        };

        struct DepthPixels {
            using Type = float;
            static constexpr auto DTYPE = lfs::core::DataType::Float32;
            static constexpr bool ALL_COUNT = false;
            static constexpr bool MINIMUM = false;

            // Also false for NaN.
            static __device__ __forceinline__ bool counts(const float depth) { return depth > 0.0f && isfinite(depth); }
            static __device__ __forceinline__ float value(const float depth) { return depth; }
            static __device__ __forceinline__ float store(const float mean) { return mean; }
        };

        template <typename T>
        struct MaskMinPixels {
            using Type = T;
            static constexpr auto DTYPE =
                std::is_same_v<T, float> ? lfs::core::DataType::Float32 : lfs::core::DataType::UInt8;
            static constexpr bool MINIMUM = true;

            static __device__ __forceinline__ T identity() {
                if constexpr (std::is_same_v<T, float>)
                    return 1.0f;
                else
                    return 255u;
            }
            static __device__ __forceinline__ T sanitize(const T v) {
                if constexpr (std::is_same_v<T, float>)
                    return isfinite(v) && v > 0.0f ? v : 0.0f;
                else
                    return v;
            }
            static __device__ __forceinline__ T combine(const T a, const T b) {
                if constexpr (std::is_same_v<T, float>)
                    return fminf(a, b);
                else
                    return a < b ? a : b;
            }
        };

        struct BoolMinPixels {
            using Type = uint8_t;
            static constexpr auto DTYPE = lfs::core::DataType::Bool;
            static constexpr bool MINIMUM = true;

            static __device__ __forceinline__ uint8_t identity() { return 1u; }
            static __device__ __forceinline__ uint8_t sanitize(const uint8_t v) { return v != 0 ? 1u : 0u; }
            static __device__ __forceinline__ uint8_t combine(const uint8_t a, const uint8_t b) { return a & b; }
        };

        template <typename Pixels, int FACTOR>
        __global__ __launch_bounds__(256, 4) void coarse_downsample_mask_exact_min_kernel(
            const typename Pixels::Type* __restrict__ src,
            typename Pixels::Type* __restrict__ dst,
            const int src_h,
            const int src_w,
            const int dst_h,
            const int dst_w) {
            const int ox = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
            const int oy = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
            const int plane = static_cast<int>(blockIdx.z);
            if (ox >= dst_w || oy >= dst_h)
                return;

            const int src_plane = plane * src_h * src_w;
            const int dst_plane = plane * dst_h * dst_w;
            const int y0 = oy * FACTOR;
            const int x0 = ox * FACTOR;

            auto acc = Pixels::identity();
            bool has_sample = false;
#pragma unroll
            for (int dy = 0; dy < FACTOR; ++dy) {
                const int row = src_plane + (y0 + dy) * src_w + x0;
#pragma unroll
                for (int dx = 0; dx < FACTOR; ++dx) {
                    const auto v = Pixels::sanitize(src[row + dx]);
                    acc = has_sample ? Pixels::combine(acc, v) : v;
                    has_sample = true;
                }
            }
            dst[dst_plane + oy * dst_w + ox] = has_sample ? acc : static_cast<typename Pixels::Type>(0);
        }

        template <typename Pixels>
        __global__ __launch_bounds__(256, 4) void coarse_downsample_mask_area_min_kernel(
            const typename Pixels::Type* __restrict__ src,
            typename Pixels::Type* __restrict__ dst,
            const int src_h,
            const int src_w,
            const int dst_h,
            const int dst_w,
            const float scale_y,
            const float scale_x) {
            const int ox = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
            const int oy = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
            const int plane = static_cast<int>(blockIdx.z);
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

            const int src_plane = plane * src_h * src_w;
            const int dst_plane = plane * dst_h * dst_w;

            auto acc = Pixels::identity();
            bool has_sample = false;
            for (int iy = iy0; iy < iy1; ++iy) {
                const float wy = fminf(fy1, static_cast<float>(iy + 1)) - fmaxf(fy0, static_cast<float>(iy));
                if (wy <= 0.0f)
                    continue;
                const int row = src_plane + iy * src_w;
                for (int ix = ix0; ix < ix1; ++ix) {
                    const float wx = fminf(fx1, static_cast<float>(ix + 1)) - fmaxf(fx0, static_cast<float>(ix));
                    if (wx <= 0.0f)
                        continue;
                    const auto v = Pixels::sanitize(src[row + ix]);
                    acc = has_sample ? Pixels::combine(acc, v) : v;
                    has_sample = true;
                }
            }
            dst[dst_plane + oy * dst_w + ox] = has_sample ? acc : static_cast<typename Pixels::Type>(0);
        }

        template <typename Pixels, int FACTOR>
        __global__ __launch_bounds__(256, 4) void coarse_downsample_exact_box_kernel(
            const typename Pixels::Type* __restrict__ src,
            typename Pixels::Type* __restrict__ dst,
            const int src_h,
            const int src_w,
            const int dst_h,
            const int dst_w) {
            const int ox = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
            const int oy = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
            const int plane = static_cast<int>(blockIdx.z);
            if (ox >= dst_w || oy >= dst_h)
                return;

            const int src_plane = plane * src_h * src_w;
            const int dst_plane = plane * dst_h * dst_w;
            const int y0 = oy * FACTOR;
            const int x0 = ox * FACTOR;
            constexpr float kInvArea = 1.0f / static_cast<float>(FACTOR * FACTOR);

            float sum = 0.0f;
#pragma unroll
            for (int dy = 0; dy < FACTOR; ++dy) {
                const int row = src_plane + (y0 + dy) * src_w + x0;
#pragma unroll
                for (int dx = 0; dx < FACTOR; ++dx) {
                    sum += Pixels::value(src[row + dx]);
                }
            }
            dst[dst_plane + oy * dst_w + ox] = Pixels::store(sum * kInvArea);
        }

        template <typename Pixels>
        __global__ __launch_bounds__(256, 4) void coarse_downsample_area_kernel(
            const typename Pixels::Type* __restrict__ src,
            typename Pixels::Type* __restrict__ dst,
            const int src_h,
            const int src_w,
            const int dst_h,
            const int dst_w,
            const float scale_y,
            const float scale_x) {
            const int ox = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
            const int oy = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
            const int plane = static_cast<int>(blockIdx.z);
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

            const int src_plane = plane * src_h * src_w;
            const int dst_plane = plane * dst_h * dst_w;

            float sum = 0.0f;
            float w_sum = 0.0f;
            for (int iy = iy0; iy < iy1; ++iy) {
                const float wy = fminf(fy1, static_cast<float>(iy + 1)) - fmaxf(fy0, static_cast<float>(iy));
                if (wy <= 0.0f)
                    continue;
                const int row = src_plane + iy * src_w;
                for (int ix = ix0; ix < ix1; ++ix) {
                    const auto pixel = src[row + ix];
                    if constexpr (!Pixels::ALL_COUNT) {
                        if (!Pixels::counts(pixel))
                            continue;
                    }
                    const float wx = fminf(fx1, static_cast<float>(ix + 1)) - fmaxf(fx0, static_cast<float>(ix));
                    if (wx <= 0.0f)
                        continue;
                    const float w = wy * wx;
                    sum += w * Pixels::value(pixel);
                    w_sum += w;
                }
            }
            dst[dst_plane + oy * dst_w + ox] = Pixels::store(w_sum > 0.0f ? sum / w_sum : 0.0f);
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
            const float inv_norm = norm_sq > 1e-12f && isfinite(norm_sq) ? rsqrtf(norm_sq) : 0.0f;
            const bool valid = inv_norm > 0.0f;
            normals_3chw[idx] = valid ? nx * inv_norm : 0.0f;
            normals_3chw[hw + idx] = valid ? ny * inv_norm : 0.0f;
            normals_3chw[2 * hw + idx] = valid ? nz * inv_norm : 0.0f;
        }

        [[nodiscard]] bool has_size(const lfs::core::Tensor& tensor, const int height, const int width) {
            const auto& dims = tensor.shape();
            const size_t rank = dims.rank();
            LFS_ASSERT_MSG(rank >= 2, "coarse downsampling needs [..., height, width]");
            return dims[rank - 2] == static_cast<size_t>(height) && dims[rank - 1] == static_cast<size_t>(width);
        }

        template <typename Pixels>
        void downsample_into(const lfs::core::Tensor& src, lfs::core::Tensor& out, const cudaStream_t stream) {
            using T = typename Pixels::Type;
            const auto& src_dims = src.shape();
            const auto& dst_dims = out.shape();
            const int src_h = static_cast<int>(src_dims[src_dims.rank() - 2]);
            const int src_w = static_cast<int>(src_dims[src_dims.rank() - 1]);
            const int dst_h = static_cast<int>(dst_dims[dst_dims.rank() - 2]);
            const int dst_w = static_cast<int>(dst_dims[dst_dims.rank() - 1]);
            LFS_ASSERT_MSG(src.device() == lfs::core::Device::CUDA && src.dtype() == Pixels::DTYPE &&
                               out.device() == lfs::core::Device::CUDA && out.dtype() == Pixels::DTYPE &&
                               out.is_contiguous() && dst_h > 0 && dst_w > 0,
                           "coarse downsampling got an unsupported tensor or size");

            const auto contig = src.is_contiguous() ? src : src.contiguous();
            contig.sync_to_stream(stream);
            out.sync_to_stream(stream);
            if (out.stream() != stream)
                out.set_stream(stream);
            const T* const from = contig.template ptr<T>();
            T* const to = out.template ptr<T>();

            const dim3 block(16, 16, 1);
            const dim3 grid(
                static_cast<unsigned int>((dst_w + 15) / 16),
                static_cast<unsigned int>((dst_h + 15) / 16),
                static_cast<unsigned int>(out.numel() / (static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w))));
            const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
            const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
            if constexpr (Pixels::MINIMUM) {
                if (src_h == dst_h * 2 && src_w == dst_w * 2) {
                    coarse_downsample_mask_exact_min_kernel<Pixels, 2><<<grid, block, 0, stream>>>(
                        from, to, src_h, src_w, dst_h, dst_w);
                    LFS_CUDA_LAUNCH_CHECK(stream, "training.coarse.downsample_mask_exact_2x");
                } else if (src_h == dst_h * 4 && src_w == dst_w * 4) {
                    coarse_downsample_mask_exact_min_kernel<Pixels, 4><<<grid, block, 0, stream>>>(
                        from, to, src_h, src_w, dst_h, dst_w);
                    LFS_CUDA_LAUNCH_CHECK(stream, "training.coarse.downsample_mask_exact_4x");
                } else {
                    coarse_downsample_mask_area_min_kernel<Pixels><<<grid, block, 0, stream>>>(
                        from, to, src_h, src_w, dst_h, dst_w, scale_y, scale_x);
                    LFS_CUDA_LAUNCH_CHECK(stream, "training.coarse.downsample_mask_area");
                }
                return;
            } else if constexpr (Pixels::ALL_COUNT) {
                if (src_h == dst_h * 2 && src_w == dst_w * 2) {
                    coarse_downsample_exact_box_kernel<Pixels, 2><<<grid, block, 0, stream>>>(
                        from, to, src_h, src_w, dst_h, dst_w);
                    LFS_CUDA_LAUNCH_CHECK(stream, "training.coarse.downsample_exact_2x");
                    return;
                }
                if (src_h == dst_h * 4 && src_w == dst_w * 4) {
                    coarse_downsample_exact_box_kernel<Pixels, 4><<<grid, block, 0, stream>>>(
                        from, to, src_h, src_w, dst_h, dst_w);
                    LFS_CUDA_LAUNCH_CHECK(stream, "training.coarse.downsample_exact_4x");
                    return;
                }
            }
            if constexpr (!Pixels::MINIMUM) {
                coarse_downsample_area_kernel<Pixels><<<grid, block, 0, stream>>>(
                    from, to, src_h, src_w, dst_h, dst_w, scale_y, scale_x);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.coarse.downsample_area");
            }
        }

        template <typename Pixels>
        lfs::core::Tensor downsample(
            const lfs::core::Tensor& src, const int dst_h, const int dst_w, const cudaStream_t stream) {
            LFS_ASSERT_MSG(dst_h > 0 && dst_w > 0, "coarse downsampling needs a positive size");
            auto dims = src.shape().dims();
            dims[dims.size() - 2] = static_cast<size_t>(dst_h);
            dims[dims.size() - 1] = static_cast<size_t>(dst_w);
            auto out = lfs::core::Tensor::empty(lfs::core::TensorShape(dims), lfs::core::Device::CUDA, Pixels::DTYPE);
            out.set_stream(stream);
            downsample_into<Pixels>(src, out, stream);
            return out;
        }

        void renormalize_normals(lfs::core::Tensor& normals, const cudaStream_t stream) {
            const int hw = static_cast<int>(normals.numel() / 3);
            LFS_ASSERT_MSG(normals.ndim() >= 3 && normals.shape()[normals.ndim() - 3] == 3 &&
                               normals.numel() == 3 * normals.shape()[normals.ndim() - 2] * normals.shape()[normals.ndim() - 1],
                           "coarse downsampling of normals needs three planes");
            constexpr int kBlock = 256;
            coarse_renormalize_normals_3chw_kernel<<<(hw + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
                normals.ptr<float>(), hw);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.coarse.renormalize_normals");
        }

    } // namespace

    lfs::core::Tensor coarse_downsample_image(
        const lfs::core::Tensor& src, const int dst_h, const int dst_w, const cudaStream_t stream) {
        if (has_size(src, dst_h, dst_w))
            return src;
        const cudaStream_t s = lfs::resolve_stream(stream);
        return src.dtype() == lfs::core::DataType::UInt8 ? downsample<ImagePixels<uint8_t>>(src, dst_h, dst_w, s)
                                                         : downsample<ImagePixels<float>>(src, dst_h, dst_w, s);
    }

    lfs::core::Tensor coarse_downsample_mask(
        const lfs::core::Tensor& src, const int dst_h, const int dst_w, const cudaStream_t stream) {
        if (has_size(src, dst_h, dst_w))
            return src;
        const cudaStream_t s = lfs::resolve_stream(stream);
        if (src.dtype() == lfs::core::DataType::Bool)
            return downsample<BoolMinPixels>(src, dst_h, dst_w, s);
        if (src.dtype() == lfs::core::DataType::UInt8)
            return downsample<MaskMinPixels<uint8_t>>(src, dst_h, dst_w, s);
        return downsample<MaskMinPixels<float>>(src, dst_h, dst_w, s);
    }

    lfs::core::Tensor coarse_downsample_depth(
        const lfs::core::Tensor& src, const int dst_h, const int dst_w, const cudaStream_t stream) {
        return has_size(src, dst_h, dst_w)
                   ? src
                   : downsample<DepthPixels>(src, dst_h, dst_w, lfs::resolve_stream(stream));
    }

    lfs::core::Tensor coarse_downsample_normals(
        const lfs::core::Tensor& src, const int dst_h, const int dst_w, const cudaStream_t stream) {
        if (has_size(src, dst_h, dst_w))
            return src;
        const cudaStream_t s = lfs::resolve_stream(stream);
        auto out = downsample<ImagePixels<float>>(src, dst_h, dst_w, s);
        renormalize_normals(out, s);
        return out;
    }

    void coarse_downsample_into(const lfs::core::Tensor& src, lfs::core::Tensor& dst,
                                const lfs::gpu_ops::DownsampleKind kind, const cudaStream_t stream) {
        using lfs::core::DataType;
        using lfs::gpu_ops::DownsampleKind;
        const cudaStream_t s = lfs::resolve_stream(stream);
        if (kind == DownsampleKind::Depth)
            downsample_into<DepthPixels>(src, dst, s);
        else if (kind == DownsampleKind::Mask) {
            if (src.dtype() == DataType::Bool)
                downsample_into<BoolMinPixels>(src, dst, s);
            else if (src.dtype() == DataType::UInt8)
                downsample_into<MaskMinPixels<uint8_t>>(src, dst, s);
            else
                downsample_into<MaskMinPixels<float>>(src, dst, s);
        } else if (src.dtype() == DataType::UInt8)
            downsample_into<ImagePixels<uint8_t>>(src, dst, s);
        else
            downsample_into<ImagePixels<float>>(src, dst, s);
        if (kind == DownsampleKind::Normal)
            renormalize_normals(dst, s);
    }

} // namespace lfs::training::kernels
