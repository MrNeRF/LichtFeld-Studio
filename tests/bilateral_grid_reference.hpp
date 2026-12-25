/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "training/kernels/bilateral_grid.cuh"

#include <cuda_runtime.h>

namespace lfs::test {

    // One atomicAdd per pixel, corner and coefficient: the slow scatter the tiled production backward must match.
    void launch_bilateral_grid_slice_backward_reference(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream = nullptr, lfs::training::kernels::GridCoordinates coords = {});

    void launch_bilateral_grid_slice_backward_chw_reference(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream = nullptr, lfs::training::kernels::GridCoordinates coords = {});

    void launch_bilateral_grid_slice_backward_exposure_chroma_reference(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream = nullptr, lfs::training::kernels::GridCoordinates coords = {});

    void launch_bilateral_grid_slice_backward_exposure_chroma_chw_reference(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream = nullptr, lfs::training::kernels::GridCoordinates coords = {});

} // namespace lfs::test
