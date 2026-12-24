/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda_error.hpp"
#include "lfs/core/warp_reduce.cuh"
#include "lfs/kernels/ssim.cuh"
#include "lfs/kernels/ssim_reduction.cuh"
#include <algorithm>
#include <type_traits>

#include "kernel_stream.hpp"

namespace lfs::training::kernels {

    namespace {
        constexpr int REDUCTION_BLOCK_SIZE = 256;
        constexpr float UINT8_TO_FLOAT = 1.0f / 255.0f;

        template <typename T>
        __device__ __forceinline__ float target_value(const T* data, size_t idx) {
            if constexpr (std::is_same_v<std::remove_cv_t<T>, uint8_t>) {
                return static_cast<float>(data[idx]) * UINT8_TO_FLOAT;
            } else {
                return static_cast<float>(data[idx]);
            }
        }

        template <typename T>
        __device__ __forceinline__ float mask_value(const T* data, size_t idx) {
            if constexpr (std::is_same_v<std::remove_cv_t<T>, uint8_t>) {
                return data[idx] != 0 ? 1.0f : 0.0f;
            } else {
                return static_cast<float>(data[idx]);
            }
        }

        inline int reduction_num_blocks(size_t total_items) {
            return static_cast<int>(std::min<size_t>(
                (total_items + REDUCTION_BLOCK_SIZE - 1) / REDUCTION_BLOCK_SIZE,
                size_t{1024}));
        }

        __global__ void fused_ssim_mean_kernel(
            const float* __restrict__ ssim_map,
            float* __restrict__ partial_sums,
            int N, int C, int H, int W,
            bool apply_valid_padding) {

            double local_sum = 0.0;

            const int h_start = apply_valid_padding && H > 10 ? 5 : 0;
            const int h_end = apply_valid_padding && H > 10 ? H - 5 : H;
            const int w_start = apply_valid_padding && W > 10 ? 5 : 0;
            const int w_end = apply_valid_padding && W > 10 ? W - 5 : W;

            for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
                 idx < static_cast<size_t>(N) * C * H * W;
                 idx += blockDim.x * gridDim.x) {
                size_t rem = idx % (static_cast<size_t>(H) * W);
                const int h = static_cast<int>(rem / W);
                const int w = static_cast<int>(rem % W);

                if (h >= h_start && h < h_end && w >= w_start && w < w_end) {
                    local_sum += static_cast<double>(ssim_map[idx]);
                }
            }

            local_sum = lfs::core::warp_ops::block_reduce_sum(local_sum);
            if (threadIdx.x == 0) {
                partial_sums[blockIdx.x] = static_cast<float>(local_sum);
            }
        }

        // Loss of one pixel summed over its channels; Channels 0 takes the count from C.
        // Per-pixel arithmetic stays in FP32 while callers accumulate across pixels in FP64.
        template <int Channels, typename TargetT>
        __device__ __forceinline__ double pixel_loss(
            const FloatImageView img1, const TargetT* __restrict__ img2, const float ssim, const float ssim_weight,
            const size_t image, const size_t pixel, const size_t num_pix, const int C) {
            const int channels = Channels > 0 ? Channels : C;
            const size_t first = image * channels * num_pix + pixel;
            float l1 = 0.0f;
            for (int c = 0; c < channels; ++c) {
                const size_t idx = first + c * num_pix;
                l1 += fabsf(img1.load(idx) - target_value(img2, idx));
            }
            const float w = ssim_weight;
            return static_cast<double>((1.0f - w) * l1 + w * static_cast<float>(channels) * (1.0f - ssim));
        }

        // Pixels within 5 of the border have no loss term under valid padding.
        __device__ __forceinline__ bool in_valid_region(const int h, const int w, const int H, const int W) {
            return (H <= 10 || (h >= 5 && h < H - 5)) && (W <= 10 || (w >= 5 && w < W - 5));
        }

        template <int Channels, typename TargetT>
        __global__ void fused_l1_ssim_sum_kernel(
            FloatImageView img1,
            const TargetT* __restrict__ img2,
            const float* __restrict__ ssim_map,
            float* __restrict__ partial_sums,
            float ssim_weight,
            int N, int C, int H, int W,
            bool apply_valid_padding) {

            double local_sum = 0.0;
            const size_t num_pix = static_cast<size_t>(H) * W;

            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < N * num_pix;
                 idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
                const size_t image = N == 1 ? 0 : idx / num_pix;
                const int pixel = static_cast<int>(idx - image * num_pix);
                if (!apply_valid_padding || in_valid_region(pixel / W, pixel % W, H, W))
                    local_sum += pixel_loss<Channels>(img1, img2, ssim_map[idx], ssim_weight, image, pixel, num_pix, C);
            }

            local_sum = lfs::core::warp_ops::block_reduce_sum(local_sum);
            if (threadIdx.x == 0) {
                partial_sums[blockIdx.x] = static_cast<float>(local_sum);
            }
        }

        template <int Channels, typename TargetT, typename MaskT>
        __global__ void masked_fused_l1_ssim_sum_kernel(
            FloatImageView img1,
            const TargetT* __restrict__ img2,
            const float* __restrict__ ssim_map,
            const MaskT* __restrict__ mask,
            float* __restrict__ partial_sums,
            float ssim_weight,
            int N, int C, int H, int W) {

            double local_sum = 0.0;
            const size_t num_pix = static_cast<size_t>(H) * W;

            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < N * num_pix;
                 idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
                const size_t image = N == 1 ? 0 : idx / num_pix;
                const size_t pixel = idx - image * num_pix;
                local_sum += static_cast<double>(mask_value(mask, pixel)) *
                             pixel_loss<Channels>(img1, img2, ssim_map[idx], ssim_weight, image, pixel, num_pix, C);
            }

            local_sum = lfs::core::warp_ops::block_reduce_sum(local_sum);
            if (threadIdx.x == 0) {
                partial_sums[blockIdx.x] = static_cast<float>(local_sum);
            }
        }

        // Block (split, tile row, image) sums its share of one tile row into its own partial. Without a mask only
        // the valid region counts.
        template <int Channels, bool Masked, typename TargetT, typename MaskT>
        __global__ void l1_ssim_band_sum_kernel(
            const FloatImageView img1,
            const TargetT* __restrict__ img2,
            const float* __restrict__ ssim_map,
            const MaskT* __restrict__ mask,
            float* __restrict__ sums,
            const float ssim_weight,
            const L1SSIMBand band) {
            const int H = band.H, W = band.W, splits = gridDim.x, tile_row = band.first_tile_row + blockIdx.y;
            const int first_row = tile_row * L1_SSIM_TILE_ROWS;
            const int count = min(L1_SSIM_TILE_ROWS, H - first_row) * W;
            const size_t num_pix = static_cast<size_t>(H) * W, image = blockIdx.z;
            const size_t first = static_cast<size_t>(first_row) * W;
            const float* const map = ssim_map + image * band.map_rows * W + static_cast<size_t>(first_row - band.map_first_row) * W;

            double local_sum = 0.0;
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += splits * blockDim.x) {
                const size_t pixel = first + i;
                if constexpr (!Masked)
                    if (!in_valid_region(first_row + i / W, i % W, H, W))
                        continue;
                const double loss = pixel_loss<Channels>(img1, img2, map[i], ssim_weight, image, pixel, num_pix, band.C);
                if constexpr (Masked)
                    local_sum += loss * static_cast<double>(mask_value(mask, pixel));
                else
                    local_sum += loss;
            }

            local_sum = lfs::core::warp_ops::block_reduce_sum(local_sum);
            if (threadIdx.x == 0)
                sums[(image * l1_ssim_tile_rows(H) + tile_row) * splits + blockIdx.x] = static_cast<float>(local_sum);
        }

        // Kernels unroll the usual three channels.
        template <typename Fn>
        void dispatch_channels(const int C, Fn&& fn) {
            if (C == 3)
                fn(std::integral_constant<int, 3>{});
            else
                fn(std::integral_constant<int, 0>{});
        }

        template <typename MaskT>
        __global__ void mask_sum_kernel(
            const MaskT* __restrict__ mask,
            float* __restrict__ partial_sums,
            int H, int W) {

            double local_sum = 0.0;
            const size_t total = static_cast<size_t>(H) * W;

            for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
                 idx < total;
                 idx += blockDim.x * gridDim.x) {
                local_sum += static_cast<double>(mask_value(mask, idx));
            }

            local_sum = lfs::core::warp_ops::block_reduce_sum(local_sum);
            if (threadIdx.x == 0) {
                partial_sums[blockIdx.x] = static_cast<float>(local_sum);
            }
        }

        __global__ void final_mean_reduce_kernel(
            const float* __restrict__ partial_sums,
            float* __restrict__ result,
            int num_blocks,
            size_t total_valid_pixels) {

            double sum = 0.0;
            for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
                sum += static_cast<double>(partial_sums[i]);
            }

            sum = lfs::core::warp_ops::block_reduce_sum(sum);
            if (threadIdx.x == 0) {
                result[0] = static_cast<float>(sum / static_cast<double>(total_valid_pixels));
            }
        }

        __global__ void final_masked_mean_reduce_kernel(
            const float* __restrict__ partial_loss_sums,
            const float* __restrict__ partial_mask_sums,
            float* __restrict__ loss_result,
            float* __restrict__ mask_sum_result,
            int loss_num_blocks,
            int mask_num_blocks,
            int N,
            int C) {

            double loss_sum = 0.0;
            for (int i = threadIdx.x; i < loss_num_blocks; i += blockDim.x) {
                loss_sum += static_cast<double>(partial_loss_sums[i]);
            }

            double mask_sum = 0.0;
            for (int i = threadIdx.x; i < mask_num_blocks; i += blockDim.x) {
                mask_sum += static_cast<double>(partial_mask_sums[i]);
            }

            loss_sum = lfs::core::warp_ops::block_reduce_sum(loss_sum);
            __syncthreads();
            mask_sum = lfs::core::warp_ops::block_reduce_sum(mask_sum);
            if (threadIdx.x == 0) {
                const double normalized_mask_sum =
                    mask_sum * static_cast<double>(N) * static_cast<double>(C) + static_cast<double>(SSIM_EPSILON);
                if (loss_result)
                    loss_result[0] = static_cast<float>(loss_sum / normalized_mask_sum);
                mask_sum_result[0] = static_cast<float>(normalized_mask_sum);
            }
        }
        __global__ void fixed_denominator_mean_kernel(
            const float* __restrict__ partial_sums,
            float* __restrict__ result,
            int blocks,
            float denominator,
            const float* __restrict__ denominator_dev) {
            double sum = 0.0;
            for (int i = threadIdx.x; i < blocks; i += blockDim.x)
                sum += static_cast<double>(partial_sums[i]);
            sum = lfs::core::warp_ops::block_reduce_sum(sum);
            if (threadIdx.x == 0) {
                const double denom = denominator_dev ? static_cast<double>(denominator_dev[0])
                                                     : static_cast<double>(denominator);
                result[0] = static_cast<float>(sum / denom);
            }
        }

        __global__ void fixed_denominator_mean_f64_kernel(
            const double* __restrict__ partial_sums,
            float* __restrict__ result,
            int count,
            double denominator,
            const float* __restrict__ denominator_dev) {
            double sum = 0.0;
            for (int i = threadIdx.x; i < count; i += blockDim.x)
                sum += partial_sums[i];
            sum = lfs::core::warp_ops::block_reduce_sum(sum);
            if (threadIdx.x == 0) {
                const double denom = denominator_dev ? static_cast<double>(denominator_dev[0]) : denominator;
                result[0] = static_cast<float>(sum / denom);
            }
        }
    } // namespace

    template <typename MaskT>
    void launch_ssim_mask_sum(const MaskT* mask, float* temp, float* result,
                              int N, int C, int H, int W, cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int blocks = reduction_num_blocks(static_cast<size_t>(H) * W);
        mask_sum_kernel<<<blocks, REDUCTION_BLOCK_SIZE, 0, stream>>>(mask, temp, H, W);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim_reduction.mask_sum");
        final_masked_mean_reduce_kernel<<<1, REDUCTION_BLOCK_SIZE, 0, stream>>>(
            nullptr, temp, nullptr, result, 0, blocks, N, C);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim_reduction.mask_denominator");
    }

    template void launch_ssim_mask_sum(const float*, float*, float*, int, int, int, int, cudaStream_t);
    template void launch_ssim_mask_sum(const uint8_t*, float*, float*, int, int, int, int, cudaStream_t);

    template <typename TargetT, typename MaskT>
    void launch_l1_ssim_band_sums(FloatImageView img1, const TargetT* img2, const float* ssim_map, const MaskT* mask,
                                  float ssim_weight, float* sums, const L1SSIMBand& band, cudaStream_t stream) {
        stream = resolve_stream(stream);
        const dim3 grid(l1_ssim_tile_row_splits(band.W), band.tile_rows, band.N);
        dispatch_channels(band.C, [&](auto channels) {
            constexpr int Channels = decltype(channels)::value;
            if (mask) {
                l1_ssim_band_sum_kernel<Channels, true, TargetT, MaskT><<<grid, REDUCTION_BLOCK_SIZE, 0, stream>>>(
                    img1, img2, ssim_map, mask, sums, ssim_weight, band);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim_reduction.band_sum");
            } else {
                l1_ssim_band_sum_kernel<Channels, false, TargetT, MaskT><<<grid, REDUCTION_BLOCK_SIZE, 0, stream>>>(
                    img1, img2, ssim_map, mask, sums, ssim_weight, band);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim_reduction.band_sum");
            }
        });
    }

    template void launch_l1_ssim_band_sums(FloatImageView, const float*, const float*, const float*, float, float*, const L1SSIMBand&, cudaStream_t);
    template void launch_l1_ssim_band_sums(FloatImageView, const float*, const float*, const uint8_t*, float, float*, const L1SSIMBand&, cudaStream_t);
    template void launch_l1_ssim_band_sums(FloatImageView, const uint8_t*, const float*, const float*, float, float*, const L1SSIMBand&, cudaStream_t);
    template void launch_l1_ssim_band_sums(FloatImageView, const uint8_t*, const float*, const uint8_t*, float, float*, const L1SSIMBand&, cudaStream_t);

    void launch_l1_ssim_band_mean(const float* sums, float* result, int N, int H, int W, float denominator,
                                  cudaStream_t stream, const float* denominator_dev) {
        stream = resolve_stream(stream);
        fixed_denominator_mean_kernel<<<1, REDUCTION_BLOCK_SIZE, 0, stream>>>(
            sums, result, static_cast<int>(l1_ssim_band_sum_count(N, H, W)), denominator, denominator_dev);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim_reduction.band_mean");
    }

    void launch_l1_ssim_band_mean_f64(const double* sums, float* result, int count, float denominator,
                                      const float* denominator_dev, cudaStream_t stream) {
        stream = resolve_stream(stream);
        fixed_denominator_mean_f64_kernel<<<1, REDUCTION_BLOCK_SIZE, 0, stream>>>(
            sums, result, count, static_cast<double>(denominator), denominator_dev);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim_reduction.band_mean_f64");
    }

    void launch_fused_l1_ssim_mean_f64(const double* sums, float* result, int count, size_t total_valid_pixels,
                                       cudaStream_t stream) {
        stream = resolve_stream(stream);
        fixed_denominator_mean_f64_kernel<<<1, REDUCTION_BLOCK_SIZE, 0, stream>>>(
            sums, result, count, static_cast<double>(total_valid_pixels), nullptr);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim_reduction.fused_mean_f64");
    }

    void launch_fused_ssim_mean_device(
        const float* ssim_map,
        float* temp_buffer,
        float* result_buffer,
        int N, int C, int H, int W,
        bool apply_valid_padding,
        cudaStream_t stream) {
        stream = resolve_stream(stream);

        const size_t total_pixels = static_cast<size_t>(N) * C * H * W;
        const int num_blocks = reduction_num_blocks(total_pixels);

        // Compute number of valid pixels for normalization
        const int h_valid = apply_valid_padding && H > 10 ? H - 10 : H;
        const int w_valid = apply_valid_padding && W > 10 ? W - 10 : W;
        const size_t total_valid_pixels = static_cast<size_t>(N) * C * h_valid * w_valid;

        fused_ssim_mean_kernel<<<num_blocks, REDUCTION_BLOCK_SIZE, 0, stream>>>(
            ssim_map, temp_buffer, N, C, H, W, apply_valid_padding);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim_reduction.fused_mean");

        final_mean_reduce_kernel<<<1, REDUCTION_BLOCK_SIZE, 0, stream>>>(
            temp_buffer, result_buffer, num_blocks, total_valid_pixels);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim_reduction.final_mean");
    }

    template <typename TargetT>
    void launch_fused_l1_ssim_mean_device_impl(
        FloatImageView img1,
        const TargetT* img2,
        const float* ssim_map,
        float ssim_weight,
        float* temp_buffer,
        float* result_buffer,
        int N, int C, int H, int W,
        bool apply_valid_padding,
        cudaStream_t stream) {
        stream = resolve_stream(stream);

        const int num_blocks = reduction_num_blocks(static_cast<size_t>(N) * H * W);

        const int h_valid = apply_valid_padding && H > 10 ? H - 10 : H;
        const int w_valid = apply_valid_padding && W > 10 ? W - 10 : W;
        const size_t total_valid_pixels = static_cast<size_t>(N) * C * h_valid * w_valid;

        dispatch_channels(C, [&](auto channels) {
            fused_l1_ssim_sum_kernel<decltype(channels)::value, TargetT><<<num_blocks, REDUCTION_BLOCK_SIZE, 0, stream>>>(
                img1, img2, ssim_map, temp_buffer, ssim_weight, N, C, H, W, apply_valid_padding);
        });
        LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim_reduction.fused_l1_sum");

        final_mean_reduce_kernel<<<1, REDUCTION_BLOCK_SIZE, 0, stream>>>(
            temp_buffer, result_buffer, num_blocks, total_valid_pixels);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim_reduction.final_mean");
    }

    void launch_fused_l1_ssim_mean_device(
        FloatImageView img1,
        const float* img2,
        const float* ssim_map,
        float ssim_weight,
        float* temp_buffer,
        float* result_buffer,
        int N, int C, int H, int W,
        bool apply_valid_padding,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        launch_fused_l1_ssim_mean_device_impl(
            img1, img2, ssim_map, ssim_weight, temp_buffer, result_buffer,
            N, C, H, W, apply_valid_padding, stream);
    }

    void launch_fused_l1_ssim_mean_device(
        FloatImageView img1,
        const uint8_t* img2,
        const float* ssim_map,
        float ssim_weight,
        float* temp_buffer,
        float* result_buffer,
        int N, int C, int H, int W,
        bool apply_valid_padding,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        launch_fused_l1_ssim_mean_device_impl(
            img1, img2, ssim_map, ssim_weight, temp_buffer, result_buffer,
            N, C, H, W, apply_valid_padding, stream);
    }

    template <typename TargetT, typename MaskT>
    void launch_masked_fused_l1_ssim_mean_device_impl(
        FloatImageView img1,
        const TargetT* img2,
        const float* ssim_map,
        const MaskT* mask,
        float ssim_weight,
        float* temp_buffer,
        float* loss_buffer,
        float* mask_sum_buffer,
        int N, int C, int H, int W,
        cudaStream_t stream, float denominator, const float* denominator_dev) {
        stream = resolve_stream(stream);

        constexpr int MAX_REDUCTION_BLOCKS = 1024;
        float* loss_temp_buffer = temp_buffer;
        float* mask_temp_buffer = temp_buffer + MAX_REDUCTION_BLOCKS;

        const int loss_num_blocks = reduction_num_blocks(static_cast<size_t>(N) * H * W);
        dispatch_channels(C, [&](auto channels) {
            masked_fused_l1_ssim_sum_kernel<decltype(channels)::value, TargetT, MaskT>
                <<<loss_num_blocks, REDUCTION_BLOCK_SIZE, 0, stream>>>(
                    img1, img2, ssim_map, mask, loss_temp_buffer, ssim_weight, N, C, H, W);
        });
        LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim_reduction.masked_l1_sum");

        if (denominator > 0.0f || denominator_dev != nullptr) {
            fixed_denominator_mean_kernel<<<1, REDUCTION_BLOCK_SIZE, 0, stream>>>(
                loss_temp_buffer, loss_buffer, loss_num_blocks, denominator, denominator_dev);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim_reduction.fixed_denominator_mean");
            return;
        }
        const size_t total_mask_pixels = static_cast<size_t>(H) * W;
        const int mask_num_blocks = reduction_num_blocks(total_mask_pixels);
        mask_sum_kernel<MaskT><<<mask_num_blocks, REDUCTION_BLOCK_SIZE, 0, stream>>>(
            mask, mask_temp_buffer, H, W);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim_reduction.mask_sum");

        final_masked_mean_reduce_kernel<<<1, REDUCTION_BLOCK_SIZE, 0, stream>>>(
            loss_temp_buffer,
            mask_temp_buffer,
            loss_buffer,
            mask_sum_buffer,
            loss_num_blocks,
            mask_num_blocks,
            N,
            C);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.ssim_reduction.final_masked_mean");
    }

    void launch_masked_fused_l1_ssim_mean_device(
        FloatImageView img1,
        const float* img2,
        const float* ssim_map,
        const float* mask,
        float ssim_weight,
        float* temp_buffer,
        float* loss_buffer,
        float* mask_sum_buffer,
        int N, int C, int H, int W,
        cudaStream_t stream, float denominator, const float* denominator_dev) {
        stream = resolve_stream(stream);
        launch_masked_fused_l1_ssim_mean_device_impl(
            img1, img2, ssim_map, mask, ssim_weight, temp_buffer, loss_buffer,
            mask_sum_buffer, N, C, H, W, stream, denominator, denominator_dev);
    }

    void launch_masked_fused_l1_ssim_mean_device(
        FloatImageView img1,
        const float* img2,
        const float* ssim_map,
        const uint8_t* mask,
        float ssim_weight,
        float* temp_buffer,
        float* loss_buffer,
        float* mask_sum_buffer,
        int N, int C, int H, int W,
        cudaStream_t stream, float denominator, const float* denominator_dev) {
        stream = resolve_stream(stream);
        launch_masked_fused_l1_ssim_mean_device_impl(
            img1, img2, ssim_map, mask, ssim_weight, temp_buffer, loss_buffer,
            mask_sum_buffer, N, C, H, W, stream, denominator, denominator_dev);
    }

    void launch_masked_fused_l1_ssim_mean_device(
        FloatImageView img1,
        const uint8_t* img2,
        const float* ssim_map,
        const float* mask,
        float ssim_weight,
        float* temp_buffer,
        float* loss_buffer,
        float* mask_sum_buffer,
        int N, int C, int H, int W,
        cudaStream_t stream, float denominator, const float* denominator_dev) {
        stream = resolve_stream(stream);
        launch_masked_fused_l1_ssim_mean_device_impl(
            img1, img2, ssim_map, mask, ssim_weight, temp_buffer, loss_buffer,
            mask_sum_buffer, N, C, H, W, stream, denominator, denominator_dev);
    }

    void launch_masked_fused_l1_ssim_mean_device(
        FloatImageView img1,
        const uint8_t* img2,
        const float* ssim_map,
        const uint8_t* mask,
        float ssim_weight,
        float* temp_buffer,
        float* loss_buffer,
        float* mask_sum_buffer,
        int N, int C, int H, int W,
        cudaStream_t stream, float denominator, const float* denominator_dev) {
        stream = resolve_stream(stream);
        launch_masked_fused_l1_ssim_mean_device_impl(
            img1, img2, ssim_map, mask, ssim_weight, temp_buffer, loss_buffer,
            mask_sum_buffer, N, C, H, W, stream, denominator, denominator_dev);
    }

} // namespace lfs::training::kernels
