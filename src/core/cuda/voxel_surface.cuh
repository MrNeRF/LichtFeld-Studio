/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/voxel_surface.hpp"
namespace lfs::core::voxel {
    __global__ void prepareSurfaces(const float* means, const float* scales, const float* rotations, const float* opacity,
                                    const bool* deleted, const float* dc, glm::mat4 world, float max_area, size_t n, Surface* surfaces, float* bounds, float* log_area);
    __global__ void filterSurfaces(Surface* surfaces, const float* log_area, float* bounds, size_t n, float area_limit);
    __global__ void rasterize(const Surface* surfaces, size_t n, Grid grid, glm::vec4* cells, float* heights);
    __global__ void normalizeCells(glm::vec4* cells, float* heights, size_t n);
} // namespace lfs::core::voxel
