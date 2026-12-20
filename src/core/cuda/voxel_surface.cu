/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "voxel_surface.cuh"
namespace lfs::core::voxel {
    __global__ void prepareSurfaces(const float* means, const float* scales, const float* rotations, const float* opacity,
                                    const bool* deleted, const float* dc, glm::mat4 world, float max_area, size_t n, Surface* surfaces, float* bounds, float* log_area) {
        const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= n)
            return;
        auto vec = [i](const float* p) { return glm::vec3(p[3 * i], p[3 * i + 1], p[3 * i + 2]); };
        const auto r = rotations + 4 * i;
        Surface s = deleted && deleted[i] ? Surface{} : surface(vec(means), vec(scales), glm::quat(r[0], r[1], r[2], r[3]), opacity[i], vec(dc), world, max_area);
        surfaces[i] = s;
        log_area[i] = s.opacity ? logf(glm::length(glm::cross(s.u, s.v))) : NAN;
        for (int a = 0; a < 3; ++a) {
            auto radius = 2 * (fabsf(s.u[a]) + fabsf(s.v[a]));
            bounds[a * n + i] = s.opacity ? s.center[a] - radius : INFINITY;
            bounds[(a + 3) * n + i] = s.opacity ? s.center[a] + radius : -INFINITY;
        }
    }
    __global__ void filterSurfaces(Surface* surfaces, const float* log_area, float* bounds, size_t n, float area_limit) {
        const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= n || !(log_area[i] > area_limit))
            return;
        surfaces[i].opacity = 0;
        for (int a = 0; a < 3; ++a) {
            bounds[a * n + i] = INFINITY;
            bounds[(a + 3) * n + i] = -INFINITY;
        }
    }
    __global__ void rasterize(const Surface* surfaces, size_t n, Grid grid, glm::vec4* cells, float* heights) {
        const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < n)
            deposit(surfaces[i], grid, cells, heights);
    }
    __global__ void normalizeCells(glm::vec4* cells, float* heights, size_t n) {
        const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < n && cells[i].w > 0) {
            heights[i] /= cells[i].w;
            cells[i] = glm::vec4(glm::vec3(cells[i]) / cells[i].w, cells[i].w);
        }
    }
} // namespace lfs::core::voxel
