/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cuda_runtime.h>

namespace lfs::training::kernels {

    // How many black pixels run in from each edge of a [channels, height, width] image in [0, 1]: per row from the
    // left and the right edge, per column from the top and the bottom edge. Black is at most half of 1/255 in every
    // channel, below 0 included, where a resampled photo rings inside black. A row or column black all along has
    // both its runs the whole line.
    template <typename Run>
    struct EdgeRuns {
        Run* left = nullptr;   // [height] CUDA
        Run* right = nullptr;  // [height] CUDA
        Run* top = nullptr;    // [width] CUDA
        Run* bottom = nullptr; // [width] CUDA
    };

    void launch_edge_black_runs(
        const float* image,
        int channels,
        int height,
        int width,
        EdgeRuns<int> runs,
        cudaStream_t stream = nullptr);

    // Weight of the window [x0, x0 + width) x [y0, y0 + height) of a full_width x full_height image: 0 on the pixels
    // the runs cover, 1 elsewhere.
    void launch_corner_wedge_weight(
        EdgeRuns<const int> runs,
        int full_height,
        int full_width,
        int x0,
        int y0,
        int width,
        int height,
        float* weight, // [height, width] CUDA
        cudaStream_t stream = nullptr);

} // namespace lfs::training::kernels
