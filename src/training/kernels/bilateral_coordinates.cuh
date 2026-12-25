// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "training/kernels/bilateral_grid.cuh"
namespace lfs::training::kernels {
    template <bool Mapped>
    __device__ inline float2 grid_position(GridCoordinates coords, int wi, int hi, int w, int h, int W, int H) {
        if constexpr (Mapped) {
            const auto uv = coords.uv[hi * w + wi];
            const float x = uv.x * (coords.periodic ? W : W - 1);
            return {coords.periodic && x >= W ? 0.f : x, uv.y * (H - 1)};
        }
        return {w > 1 ? static_cast<float>(wi) / (w - 1) * (W - 1) : 0.f, h > 1 ? static_cast<float>(hi) / (h - 1) * (H - 1) : 0.f};
    }
} // namespace lfs::training::kernels
