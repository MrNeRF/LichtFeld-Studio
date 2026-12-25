/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"

#include <cuda_runtime.h>

namespace lfs::sfm::cuda {

    [[nodiscard]] lfs::core::Tensor grayscale_from_chw(
        const lfs::core::Tensor& image,
        cudaStream_t stream);

    [[nodiscard]] lfs::core::Tensor grayscale_from_hwc(
        const lfs::core::Tensor& image,
        cudaStream_t stream);

    [[nodiscard]] lfs::core::Tensor lanczos3_resize_grayscale(
        const lfs::core::Tensor& grayscale,
        int output_height,
        int output_width,
        cudaStream_t stream);

    [[nodiscard]] lfs::core::Tensor lanczos3_resize_chw_grayscale(
        const lfs::core::Tensor& image,
        int output_height,
        int output_width,
        cudaStream_t stream);

    [[nodiscard]] lfs::core::Tensor lanczos3_resize_hwc_grayscale(
        const lfs::core::Tensor& image,
        int output_height,
        int output_width,
        cudaStream_t stream);

    void clear_atlas(lfs::core::Tensor& atlas, cudaStream_t stream);

    void pack_grayscale_tile(
        const lfs::core::Tensor& grayscale,
        lfs::core::Tensor& atlas,
        int tile_x,
        int tile_y,
        int tile_width,
        int tile_height,
        int guard,
        cudaStream_t stream);

} // namespace lfs::sfm::cuda
