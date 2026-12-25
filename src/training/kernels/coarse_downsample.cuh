/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"

#include <cuda_runtime.h>

namespace lfs::training::kernels {

    // Box-average the last two dimensions of a CUDA tensor to dst_h x dst_w; every leading dimension counts as a plane.
    // A tensor that already has this size comes back unchanged.

    // Float32 or UInt8.
    [[nodiscard]] lfs::core::Tensor coarse_downsample_image(
        const lfs::core::Tensor& src, int dst_h, int dst_w, cudaStream_t stream = nullptr);

    // Float32, UInt8 or Bool. A Bool pixel is set when at least half of its footprint is.
    [[nodiscard]] lfs::core::Tensor coarse_downsample_mask(
        const lfs::core::Tensor& src, int dst_h, int dst_w, cudaStream_t stream = nullptr);

    // Float32. Averages the finite positive depths of a footprint; without any the pixel is 0.
    [[nodiscard]] lfs::core::Tensor coarse_downsample_depth(
        const lfs::core::Tensor& src, int dst_h, int dst_w, cudaStream_t stream = nullptr);

    // Float32 with three planes. Scales every non-zero normal back to unit length.
    [[nodiscard]] lfs::core::Tensor coarse_downsample_normals(
        const lfs::core::Tensor& src, int dst_h, int dst_w, cudaStream_t stream = nullptr);

} // namespace lfs::training::kernels
