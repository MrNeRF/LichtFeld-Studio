/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"
#include "lfs/training/ops/training_image.hpp"

#include <cuda_runtime.h>

namespace lfs::training::kernels {

    // Box-average (masks: minimum-pool) the last two dimensions of a CUDA tensor to dst_h x dst_w; every leading dimension counts as a plane.
    // A tensor that already has this size comes back unchanged.

    // Float32 or UInt8.
    [[nodiscard]] lfs::core::Tensor coarse_downsample_image(
        const lfs::core::Tensor& src, int dst_h, int dst_w, cudaStream_t stream = nullptr);

    // Float32, UInt8 or Bool. Every pixel gets the smallest value of its footprint, so one masked-out pixel masks all
    // of it; negative and non-finite floats count as 0.
    [[nodiscard]] lfs::core::Tensor coarse_downsample_mask(
        const lfs::core::Tensor& src, int dst_h, int dst_w, cudaStream_t stream = nullptr);

    // Float32. Averages the finite positive depths of a footprint; without any the pixel is 0.
    [[nodiscard]] lfs::core::Tensor coarse_downsample_depth(
        const lfs::core::Tensor& src, int dst_h, int dst_w, cudaStream_t stream = nullptr);

    // Float32 with three planes. Scales every non-zero normal back to unit length.
    [[nodiscard]] lfs::core::Tensor coarse_downsample_normals(
        const lfs::core::Tensor& src, int dst_h, int dst_w, cudaStream_t stream = nullptr);

    // The same into a contiguous tensor of the destination's size and the source's type.
    void coarse_downsample_into(
        const lfs::core::Tensor& src, lfs::core::Tensor& dst, lfs::gpu_ops::DownsampleKind kind,
        cudaStream_t stream = nullptr);

} // namespace lfs::training::kernels
