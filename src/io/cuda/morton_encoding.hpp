/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/cuda/morton.cuh"
#include "core/tensor.hpp"
#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::io {

    using lfs::core::Tensor;

    using lfs::core::morton_coordinate;
    using lfs::core::morton_encode;
    using lfs::core::morton_multiplier;
    using lfs::core::morton_spread;

    /**
     * @brief Compute 63-bit Morton codes and sort indices on the GPU.
     *
     * SOG export uses 21 bits per axis over the global bounds. This finer grid
     * avoids the dense-cell scrambling caused by a single 10-bit pass while
     * retaining the source order for equal keys.
     *
     * @param positions Tensor of shape [N, 3] containing 3D positions (Float32, CUDA)
     * @param sorted_keys Optional output for the correspondingly sorted 63-bit keys.
     * @return Tensor of sorted indices (Int32, CUDA)
     */
    Tensor morton_sort_indices_for_positions(
        const Tensor& positions,
        Tensor* sorted_keys = nullptr,
        cudaStream_t stream = nullptr);

} // namespace lfs::io
