/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "densification_kernels.hpp"
#include "image_kernels.hpp"

#include "cuda.h"
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <type_traits>

#include "kernel_stream.hpp"

namespace lfs::filters {

    // Adapted from a reference Canny edge filter implementation (Apache-2.0); raw CHW input/output pointers instead of batched HWC.
    __constant__ float CANNY_GAUSSIAN_BLUR_5x5[25] = {
        2.f / 159.f, 4.f / 159.f, 5.f / 159.f, 4.f / 159.f, 2.f / 159.f,
        4.f / 159.f, 9.f / 159.f, 12.f / 159.f, 9.f / 159.f, 4.f / 159.f,
        5.f / 159.f, 12.f / 159.f, 15.f / 159.f, 12.f / 159.f, 5.f / 159.f,
        4.f / 159.f, 9.f / 159.f, 12.f / 159.f, 9.f / 159.f, 4.f / 159.f,
        2.f / 159.f, 4.f / 159.f, 5.f / 159.f, 4.f / 159.f, 2.f / 159.f};

    __constant__ float CANNY_SOBEL_3x3[9] = {
        -1.0f, 0.0f, 1.0f,
        -2.0f, 0.0f, 2.0f,
        -1.0f, 0.0f, 1.0f};
} // namespace lfs::filters

namespace lfs::training::kernels {

    template <typename T>
    __device__ __forceinline__ float canny_input_value(const T* input, const int idx) {
        if constexpr (std::is_same_v<std::remove_cv_t<T>, uint8_t>) {
            return static_cast<float>(input[idx]) * (1.0f / 255.0f);
        } else {
            return static_cast<float>(input[idx]);
        }
    }

    template <typename MaskT>
    __device__ __forceinline__ bool canny_keeps(const MaskT value, const MaskPhotoMode mode) {
        if (mode == MaskPhotoMode::BinaryGt0)
            return value > 0;
        if constexpr (std::is_same_v<MaskT, uint8_t>)
            return value > 250;
        else
            return value > kMaskKeepMin;
    }

    template <typename InputT, typename MaskT>
    __global__ __launch_bounds__(512, 3) void fused_canny_edge_filter_chw_kernel(
        const InputT* __restrict__ input,
        const MaskT* __restrict__ mask,
        float* __restrict__ output,
        const int height,
        const int width,
        const MaskPhotoMode mode) {
        constexpr bool kMasked = !std::is_void_v<MaskT>;
        constexpr int BLOCK_X = 32;
        constexpr int BLOCK_Y = 16;
        constexpr int HALO = 4;
        constexpr int HALO1 = 2;
        constexpr int HALO2 = 1;
        constexpr int PIXELS_W = BLOCK_X + 2 * HALO;    // 40
        constexpr int PIXELS_H = BLOCK_Y + 2 * HALO;    // 24
        constexpr int BLURRED_W = BLOCK_X + 2 * HALO1;  // 36
        constexpr int BLURRED_H = BLOCK_Y + 2 * HALO1;  // 20
        constexpr int FILTERED_W = BLOCK_X + 2 * HALO2; // 34
        constexpr int FILTERED_H = BLOCK_Y + 2 * HALO2; // 18

        // Union stage-0 pixels (3840 B) and stage-2 Sobel gradients (4896 B) -> ~7.8 KB total smem
        // (8.7 KB masked), enabling 3 blocks/SM = 100% occupancy on SM89 with zero integer divs.
        __shared__ union {
            float pixels[PIXELS_H][PIXELS_W];
            float2 filtered[FILTERED_H][FILTERED_W];
        } s_stage;
        __shared__ float shared_blurred[BLURRED_H][BLURRED_W];
        __shared__ std::conditional_t<kMasked, uint8_t[PIXELS_H][PIXELS_W], uint8_t> shared_valid;

        const int tx = static_cast<int>(threadIdx.x);
        const int ty = static_cast<int>(threadIdx.y);
        const int tile_x0 = static_cast<int>(blockIdx.x) * BLOCK_X;
        const int tile_y0 = static_cast<int>(blockIdx.y) * BLOCK_Y;
        const int xid = tile_x0 + tx;
        const int yid = tile_y0 + ty;
        const int plane_size = height * width;

        bool center_kept = false;
        bool all_kept = true;
#pragma unroll
        for (int y = ty; y < PIXELS_H; y += BLOCK_Y) {
            const int yi = min(max(tile_y0 + y - HALO, 0), height - 1);
            const int row_base = yi * width;
#pragma unroll
            for (int x = tx; x < PIXELS_W; x += BLOCK_X) {
                const int xi = min(max(tile_x0 + x - HALO, 0), width - 1);
                const int idx = row_base + xi;
                bool keep = true;
                if constexpr (kMasked) {
                    keep = canny_keeps(mask[idx], mode);
                    shared_valid[y][x] = keep ? uint8_t{1} : uint8_t{0};
                    all_kept &= keep;
                    center_kept |= keep && y >= HALO && y < HALO + BLOCK_Y && x >= HALO && x < HALO + BLOCK_X;
                }
                s_stage.pixels[y][x] = keep
                                           ? 0.299f * canny_input_value(input, idx) +
                                                 0.587f * canny_input_value(input, idx + plane_size) +
                                                 0.114f * canny_input_value(input, idx + 2 * plane_size)
                                           : 0.0f;
            }
        }
        if constexpr (!kMasked) {
            __syncthreads();
        } else if (!__syncthreads_or(center_kept)) {
            if (yid < height && xid < width)
                output[yid * width + xid] = 0.0f;
            return;
        }

        // Stage 1: Exact 5x5 Gaussian blur into shared_blurred (reads s_stage.pixels).
#pragma unroll
        for (int y = ty; y < BLURRED_H; y += BLOCK_Y) {
#pragma unroll
            for (int x = tx; x < BLURRED_W; x += BLOCK_X) {
                float total = 0.0f;
#pragma unroll
                for (int cy = 0; cy < 5; ++cy) {
                    const float* const row_p = &s_stage.pixels[y + cy][x];
                    const int wbase = cy * 5;
                    total += lfs::filters::CANNY_GAUSSIAN_BLUR_5x5[wbase + 0] * row_p[0] +
                             lfs::filters::CANNY_GAUSSIAN_BLUR_5x5[wbase + 1] * row_p[1] +
                             lfs::filters::CANNY_GAUSSIAN_BLUR_5x5[wbase + 2] * row_p[2] +
                             lfs::filters::CANNY_GAUSSIAN_BLUR_5x5[wbase + 3] * row_p[3] +
                             lfs::filters::CANNY_GAUSSIAN_BLUR_5x5[wbase + 4] * row_p[4];
                }
                shared_blurred[y][x] = total;
            }
        }
        if constexpr (!kMasked)
            __syncthreads();
        else
            all_kept = __syncthreads_and(all_kept) != 0;

            // Stage 2: 6-tap Sobel gradient into s_stage.filtered (reusing s_stage.pixels memory).
#pragma unroll
        for (int y = ty; y < FILTERED_H; y += BLOCK_Y) {
#pragma unroll
            for (int x = tx; x < FILTERED_W; x += BLOCK_X) {
                const float b00 = shared_blurred[y][x], b01 = shared_blurred[y][x + 1], b02 = shared_blurred[y][x + 2];
                const float b10 = shared_blurred[y + 1][x], b12 = shared_blurred[y + 1][x + 2];
                const float b20 = shared_blurred[y + 2][x], b21 = shared_blurred[y + 2][x + 1], b22 = shared_blurred[y + 2][x + 2];
                const float total1 = (b02 - b00) + 2.0f * (b12 - b10) + (b22 - b20);
                const float total2 = (b20 - b00) + 2.0f * (b21 - b01) + (b22 - b02);
                s_stage.filtered[y][x] = make_float2(total1, total2);
            }
        }
        __syncthreads();

        if (yid >= height || xid >= width)
            return;
        if constexpr (kMasked) {
            if (!all_kept) {
                for (int dy = -HALO; dy <= HALO; ++dy)
                    for (int dx = -HALO; dx <= HALO; ++dx)
                        if (!shared_valid[ty + HALO + dy][tx + HALO + dx]) {
                            output[yid * width + xid] = 0.0f;
                            return;
                        }
            }
        }
        const float2 gradient = s_stage.filtered[ty + HALO2][tx + HALO2];
        const float mag_sq = __fmaf_rn(gradient.x, gradient.x, gradient.y * gradient.y);
        float mag = 0.0f;
        if (mag_sq > 0.0f) {
            mag = sqrtf(mag_sq);
            const int dx = min(max(static_cast<int>(roundf(gradient.x / mag)), -HALO2), HALO2);
            const int dy = min(max(static_cast<int>(roundf(gradient.y / mag)), -HALO2), HALO2);
            const float2 forward = s_stage.filtered[ty + dy + HALO2][tx + dx + HALO2];
            const float2 backward = s_stage.filtered[ty - dy + HALO2][tx - dx + HALO2];
            const float fwd_sq = __fmaf_rn(forward.x, forward.x, forward.y * forward.y);
            const float bwd_sq = __fmaf_rn(backward.x, backward.x, backward.y * backward.y);
            if (mag_sq < fwd_sq || mag_sq < bwd_sq) {
                mag = 0.0f;
            }
        }

        output[yid * width + xid] = mag;
    }

    __global__ void normalize_by_device_scalar_kernel(
        float* __restrict__ data,
        const std::size_t n,
        const float* __restrict__ scalar,
        const float skip_below,
        const float target_mean) {
        const float value = *scalar;
        if (value <= skip_below) {
            return;
        }
        const float divisor = fmaxf(value, 1e-9f);
        const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
        if (target_mean == 1.0f) {
            for (std::size_t i = idx; i < n; i += stride) {
                data[i] /= divisor;
            }
        } else {
            const float scale = target_mean / divisor;
            for (std::size_t i = idx; i < n; i += stride) {
                data[i] *= scale;
            }
        }
    }

    template <typename InputT>
    __global__ void composite_over_background_kernel(
        const InputT* __restrict__ rgb,
        const float* __restrict__ alpha,
        const float* __restrict__ background_color,
        const float* __restrict__ background_image,
        float* __restrict__ output,
        const std::size_t pixels) {
        const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= pixels) {
            return;
        }
        const float a = fminf(fmaxf(alpha[i], 0.0f), 1.0f);
        for (int c = 0; c < 3; ++c) {
            const std::size_t at = c * pixels + i;
            const float color = std::is_same_v<InputT, uint8_t> ? static_cast<float>(rgb[at]) * (1.0f / 255.0f)
                                                                : static_cast<float>(rgb[at]);
            const float background = background_image ? background_image[at] : background_color[c];
            output[at] = color * a + background * (1.0f - a);
        }
    }

    // ============================================================================
    // Launch functions
    // ============================================================================

    template <typename InputT>
    void launch_composite_over_background_impl(
        const InputT* d_rgb_chw,
        const float* d_alpha_hw,
        const float* d_background_color,
        const float* d_background_image_chw,
        float* d_output_chw,
        const int height,
        const int width,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const std::size_t pixels = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
        if (pixels == 0) {
            return;
        }
        constexpr int block_size = 256;
        const auto blocks = static_cast<unsigned int>((pixels + block_size - 1) / block_size);
        composite_over_background_kernel<<<blocks, block_size, 0, stream>>>(
            d_rgb_chw, d_alpha_hw, d_background_color, d_background_image_chw, d_output_chw, pixels);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.image.composite_over_background");
    }

    void launch_composite_over_background(
        const float* d_rgb_chw, const float* d_alpha_hw, const float* d_background_color,
        const float* d_background_image_chw, float* d_output_chw, const int height, const int width,
        cudaStream_t stream) {
        launch_composite_over_background_impl(d_rgb_chw, d_alpha_hw, d_background_color, d_background_image_chw,
                                              d_output_chw, height, width, stream);
    }

    void launch_composite_over_background(
        const uint8_t* d_rgb_chw, const float* d_alpha_hw, const float* d_background_color,
        const float* d_background_image_chw, float* d_output_chw, const int height, const int width,
        cudaStream_t stream) {
        launch_composite_over_background_impl(d_rgb_chw, d_alpha_hw, d_background_color, d_background_image_chw,
                                              d_output_chw, height, width, stream);
    }

    template <typename InputT, typename MaskT>
    void launch_fused_canny_edge_filter_chw_impl(
        const InputT* d_input_chw,
        const MaskT* d_mask,
        float* d_output_hw,
        const int height,
        const int width,
        const MaskPhotoMode mode,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        dim3 blockDim(32, 16, 1);
        dim3 gridDim((width + blockDim.x - 1) / blockDim.x,
                     (height + blockDim.y - 1) / blockDim.y);

        fused_canny_edge_filter_chw_kernel<InputT, MaskT><<<gridDim, blockDim, 0, stream>>>(
            d_input_chw, d_mask, d_output_hw, height, width, mode);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.image.canny_edge_chw");
    }

    template <typename InputT>
    void launch_fused_canny_edge_filter_chw_impl(
        const InputT* d_input_chw, float* d_output_hw, const int height,
        const int width, cudaStream_t stream) {
        launch_fused_canny_edge_filter_chw_impl<InputT, void>(
            d_input_chw, nullptr, d_output_hw, height, width, MaskPhotoMode::BinaryGt0, stream);
    }

    void launch_fused_canny_edge_filter_chw(
        const float* d_input_chw,
        float* d_output_hw,
        const int height,
        const int width,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        launch_fused_canny_edge_filter_chw_impl(d_input_chw, d_output_hw, height, width, stream);
    }

    void launch_fused_canny_edge_filter_chw(
        const uint8_t* d_input_chw,
        float* d_output_hw,
        const int height,
        const int width,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        launch_fused_canny_edge_filter_chw_impl(d_input_chw, d_output_hw, height, width, stream);
    }

    void compute_edge_weight_map(
        const lfs::core::Tensor& image,
        const lfs::core::Tensor& photometric_mask,
        const MaskPhotoMode mask_mode,
        lfs::core::Tensor& edges,
        cudaStream_t stream,
        const bool normalize_median) {
        LFS_ASSERT_MSG(image.is_valid() && image.device() == lfs::core::Device::CUDA && image.ndim() == 3 &&
                           image.shape()[0] >= 3,
                       "edge-weight input must be CUDA CHW image data");
        const size_t height = image.shape()[1];
        const size_t width = image.shape()[2];
        LFS_ASSERT_MSG(edges.is_valid() && edges.dtype() == lfs::core::DataType::Float32 && edges.ndim() == 2 &&
                           edges.shape()[0] == height && edges.shape()[1] == width,
                       "edge-weight output must be a Float32 [H,W] map");
        const int h = static_cast<int>(height);
        const int w = static_cast<int>(width);
        const lfs::core::Tensor mask = photometric_mask.is_valid() && photometric_mask.numel() > 0
                                           ? (photometric_mask.ndim() == 3 ? photometric_mask.squeeze(0) : photometric_mask)
                                           : lfs::core::Tensor{};
        if (mask.is_valid()) {
            LFS_ASSERT_MSG(mask.ndim() == 2 && mask.shape()[0] == height && mask.shape()[1] == width &&
                               mask.device() == lfs::core::Device::CUDA,
                           "edge-weight mask must be a CUDA [H,W] map matching the image");
            mask.sync_to_stream(stream);
        }

        if (image.dtype() == lfs::core::DataType::UInt8) {
            if (!mask.is_valid())
                launch_fused_canny_edge_filter_chw(image.ptr<uint8_t>(), edges.ptr<float>(), h, w, stream);
            else if (mask.dtype() == lfs::core::DataType::Float32)
                launch_fused_canny_edge_filter_chw_impl<uint8_t, float>(
                    image.ptr<uint8_t>(), mask.ptr<float>(), edges.ptr<float>(), h, w, mask_mode, stream);
            else
                launch_fused_canny_edge_filter_chw_impl<uint8_t, uint8_t>(
                    image.ptr<uint8_t>(), mask.ptr<uint8_t>(), edges.ptr<float>(), h, w, mask_mode, stream);
        } else {
            LFS_ASSERT_MSG(image.dtype() == lfs::core::DataType::Float32, "edge-weight input must be float32 or uint8");
            if (!mask.is_valid())
                launch_fused_canny_edge_filter_chw(image.ptr<float>(), edges.ptr<float>(), h, w, stream);
            else if (mask.dtype() == lfs::core::DataType::Float32)
                launch_fused_canny_edge_filter_chw_impl<float, float>(
                    image.ptr<float>(), mask.ptr<float>(), edges.ptr<float>(), h, w, mask_mode, stream);
            else
                launch_fused_canny_edge_filter_chw_impl<float, uint8_t>(
                    image.ptr<float>(), mask.ptr<uint8_t>(), edges.ptr<float>(), h, w, mask_mode, stream);
        }

        // The masked filter already wrote zero wherever its window, center included, touches an
        // excluded pixel, so the map needs no separate zeroing pass.
        if (normalize_median) {
            launch_normalize_by_positive_median(edges.ptr<float>(), height * width, stream);
        }
    }

    void launch_normalize_by_device_scalar(
        float* d_data,
        const std::size_t n,
        const float* d_scalar,
        const float skip_below,
        cudaStream_t stream,
        const float target_mean) {
        stream = resolve_stream(stream);
        if (n == 0) {
            return;
        }

        constexpr int block_size = 256;
        const int grid_size = static_cast<int>(std::min<std::size_t>((n + block_size - 1) / block_size, 4096));
        normalize_by_device_scalar_kernel<<<grid_size, block_size, 0, stream>>>(
            d_data, n, d_scalar, skip_below, target_mean);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.image.normalize_by_scalar");
    }

    namespace {
        // levels arrives at run time so the division compiles exactly like the tensor library's scalar division,
        // which the saved and evaluated images have always used.
        __global__ void quantize_to_grid_kernel(const float* __restrict__ input, float* __restrict__ output,
                                                const std::size_t n, const float levels) {
            for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
                 i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
                const float clamped = fminf(fmaxf(input[i], 0.0f), 1.0f);
                output[i] = truncf(__fadd_rn(__fmul_rn(clamped, levels), 0.5f)) / levels;
            }
        }
    } // namespace

    lfs::core::Tensor quantize_to_8bit_grid(const lfs::core::Tensor& image) {
        return quantize_to_grid(image, 255.0f);
    }

    lfs::core::Tensor quantize_to_grid(const lfs::core::Tensor& image, const float levels) {
        assert(image.device() == lfs::core::Device::CUDA && image.dtype() == lfs::core::DataType::Float32);
        assert(levels >= 1.0f);
        const cudaStream_t stream = resolve_stream(image.stream());
        const auto source = image.contiguous();
        source.sync_to_stream(stream);
        auto out = lfs::core::Tensor::empty(source.shape(), lfs::core::Device::CUDA, lfs::core::DataType::Float32);
        out.set_stream(stream);
        const std::size_t n = source.numel();
        if (n == 0)
            return out;
        constexpr int block_size = 256;
        const int grid_size = static_cast<int>(std::min<std::size_t>((n + block_size - 1) / block_size, 4096));
        quantize_to_grid_kernel<<<grid_size, block_size, 0, stream>>>(source.ptr<float>(), out.ptr<float>(), n,
                                                                      levels);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.image.quantize_to_grid");
        return out;
    }

    lfs::core::Tensor composite_over_background(const lfs::core::Tensor& rgb,
                                                const lfs::core::Tensor& alpha,
                                                const lfs::core::Tensor& background) {
        using lfs::core::DataType;
        assert(rgb.device() == lfs::core::Device::CUDA && rgb.ndim() == 3 && rgb.shape()[0] == 3);
        assert(rgb.dtype() == DataType::Float32 || rgb.dtype() == DataType::UInt8);
        const size_t height = rgb.shape()[1], width = rgb.shape()[2];
        assert(alpha.dtype() == DataType::Float32 && alpha.numel() == height * width);
        assert(background.dtype() == DataType::Float32 &&
               (background.numel() == 3 || background.numel() == 3 * height * width));
        const cudaStream_t stream = resolve_stream(rgb.stream());
        const auto source = rgb.contiguous();
        const auto coverage = alpha.contiguous();
        const auto backdrop = background.contiguous();
        source.sync_to_stream(stream);
        coverage.sync_to_stream(stream);
        backdrop.sync_to_stream(stream);
        auto out = lfs::core::Tensor::empty(source.shape(), lfs::core::Device::CUDA, DataType::Float32);
        out.set_stream(stream);
        const bool per_pixel = backdrop.numel() != 3;
        const float* color = per_pixel ? nullptr : backdrop.ptr<float>();
        const float* image = per_pixel ? backdrop.ptr<float>() : nullptr;
        if (source.dtype() == DataType::UInt8) {
            launch_composite_over_background(source.ptr<uint8_t>(), coverage.ptr<float>(), color, image, out.ptr<float>(),
                                             static_cast<int>(height), static_cast<int>(width), stream);
        } else {
            launch_composite_over_background(source.ptr<float>(), coverage.ptr<float>(), color, image, out.ptr<float>(),
                                             static_cast<int>(height), static_cast<int>(width), stream);
        }
        return out;
    }
} // namespace lfs::training::kernels
