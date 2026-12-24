/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "lfs/kernels/float_image_view.hpp"
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::training::kernels {

    // Full-image normalization for banded gradients, using the masked mean reduction order.
    template <typename MaskT>
    void launch_ssim_mask_sum(const MaskT* mask, float* temp, float* result,
                              int N, int C, int H, int W, cudaStream_t stream);

    // L1+SSIM reduced band by band, so the SSIM map need only cover one band. Partial sums belong to fixed parts of
    // each 16-row tile row, never to a band: the loss is the same bit for bit for any split into bands.
    inline constexpr int L1_SSIM_TILE_ROWS = 16;

    __host__ __device__ constexpr int l1_ssim_tile_rows(const int H) {
        return (H + L1_SSIM_TILE_ROWS - 1) / L1_SSIM_TILE_ROWS;
    }
    // Blocks of 256 threads per tile row, 16 pixels or fewer per thread.
    __host__ __device__ constexpr int l1_ssim_tile_row_splits(const int W) { return (W + 255) / 256; }
    __host__ __device__ constexpr size_t l1_ssim_band_sum_count(const int N, const int H, const int W) {
        return static_cast<size_t>(N) * l1_ssim_tile_rows(H) * l1_ssim_tile_row_splits(W);
    }

    struct L1SSIMBand {
        int N, C, H, W;                // the whole images
        int map_first_row, map_rows;   // rows of ssim_map, [N, 1, map_rows, W]
        int first_tile_row, tile_rows; // tile rows to sum; ssim_map must cover them
    };

    // Writes the band's partials into sums[l1_ssim_band_sum_count(N, H, W)]. A null mask means valid padding.
    template <typename TargetT, typename MaskT>
    void launch_l1_ssim_band_sums(FloatImageView img1, const TargetT* img2, const float* ssim_map, const MaskT* mask,
                                  float ssim_weight, float* sums, const L1SSIMBand& band, cudaStream_t stream);
    // result = the sum of all partials / denominator, once every tile row has been summed.
    void launch_l1_ssim_band_mean(const float* sums, float* result, int N, int H, int W, float denominator,
                                  cudaStream_t stream, const float* denominator_dev = nullptr);
    // Reduce `count` FP64 partial sums and divide by `denominator` (or `*denominator_dev` when non-null).
    void launch_l1_ssim_band_mean_f64(const double* sums, float* result, int count, float denominator,
                                      const float* denominator_dev, cudaStream_t stream);
    // Reduce `count` FP64 partial sums and divide by exact integer `total_valid_pixels`.
    void launch_fused_l1_ssim_mean_f64(const double* sums, float* result, int count, size_t total_valid_pixels,
                                       cudaStream_t stream);

    /**
     * @brief Fused mean reduction for SSIM map with optional valid padding
     *
     * Computes mean(ssim_map) with optional cropping (5 pixels from each side)
     * in a single optimized pass without creating an intermediate cropped tensor.
     *
     * @param ssim_map Input SSIM map [N, C, H, W]
     * @param temp_buffer Temporary buffer for partial sums (min(1024, total_pixels/256) elements)
     * @param result_buffer Device buffer for result (1 element)
     * @param N Batch size
     * @param C Number of channels
     * @param H Height
     * @param W Width
     * @param apply_valid_padding If true, crop 5 pixels from each side
     * @param stream CUDA stream
     */
    void launch_fused_ssim_mean_device(
        const float* ssim_map,
        float* temp_buffer,
        float* result_buffer,
        int N, int C, int H, int W,
        bool apply_valid_padding,
        cudaStream_t stream = nullptr);

    /**
     * @brief Reduce fused L1+SSIM loss directly to a scalar mean
     *
     * Computes mean((1-w)*abs(img1-img2) + w*(1-ssim_map)) with optional valid padding
     * without materializing an intermediate full-resolution loss map. `ssim_map`
     * is a channel-mean map with shape [N, 1, H, W].
     */
    void launch_fused_l1_ssim_mean_device(
        FloatImageView img1,
        const float* img2,
        const float* ssim_map,
        float ssim_weight,
        float* temp_buffer,
        float* result_buffer,
        int N, int C, int H, int W,
        bool apply_valid_padding,
        cudaStream_t stream = nullptr);

    void launch_fused_l1_ssim_mean_device(
        FloatImageView img1,
        const uint8_t* img2,
        const float* ssim_map,
        float ssim_weight,
        float* temp_buffer,
        float* result_buffer,
        int N, int C, int H, int W,
        bool apply_valid_padding,
        cudaStream_t stream = nullptr);

    /**
     * @brief Reduce masked fused L1+SSIM directly to a normalized scalar loss
     *
     * Computes the masked numerator and denominator in one pass without a loss map.
     * `ssim_map` is a channel-mean map with shape [N, 1, H, W].
     * `temp_buffer` must provide room for 2 * min(1024, total_pixels/256) floats.
     */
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
        cudaStream_t stream = nullptr, float denominator = 0.0f,
        const float* denominator_dev = nullptr);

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
        cudaStream_t stream = nullptr, float denominator = 0.0f,
        const float* denominator_dev = nullptr);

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
        cudaStream_t stream = nullptr, float denominator = 0.0f,
        const float* denominator_dev = nullptr);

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
        cudaStream_t stream = nullptr, float denominator = 0.0f,
        const float* denominator_dev = nullptr);

} // namespace lfs::training::kernels
