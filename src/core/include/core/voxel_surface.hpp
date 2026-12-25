/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <climits>
#include <cmath>
#include <cstddef>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define LFS_VOXEL_HD __host__ __device__
#else
#define LFS_VOXEL_HD
#endif
#include <glm/gtc/quaternion.hpp>

namespace lfs::core::voxel {
    struct Surface {
        glm::vec3 center, u, v, rgb;
        float opacity;
    };
    struct Grid {
        glm::vec3 origin;
        glm::ivec3 dims;
        float size;
        LFS_VOXEL_HD size_t count() const { return size_t(dims.x) * dims.y * dims.z; }
    };

    LFS_VOXEL_HD inline float linear(float c) {
        c = fminf(1.f, fmaxf(0.f, c));
        return c <= .04045f ? c / 12.92f : powf((c + .055f) / 1.055f, 2.4f);
    }

    // Project onto the two dominant tangent axes. Sampling the thin surface
    // avoids inflating walls into ellipsoid bounding boxes at coarse resolution.
    LFS_VOXEL_HD inline Surface surface(glm::vec3 p, glm::vec3 scales, glm::quat rotation,
                                        float opacity, glm::vec3 dc, glm::mat4 world, float max_area) {
        auto axes = glm::mat3(world) * glm::mat3_cast(rotation);
        for (int a = 0; a < 3; ++a)
            axes[a] *= scales[a];
        int thin = 0;
        for (int i = 1; i < 3; ++i)
            if (glm::dot(axes[i], axes[i]) < glm::dot(axes[thin], axes[thin]))
                thin = i;
        Surface s{glm::vec3(world * glm::vec4(p, 1)), axes[(thin + 1) % 3], axes[(thin + 2) % 3], glm::vec3(0), opacity};
        float area = 28.274334f * glm::length(glm::cross(s.u, s.v));
        if (!(area > 0 && area <= max_area && opacity > 0 && opacity <= 1))
            return {};
        for (int a = 0; a < 3; ++a) {
            if (!(fabsf(s.center[a]) < 1e30f && fabsf(dc[a]) < 1e30f))
                return {};
            // SH DC predicts display sRGB. Average light, not encoded channels.
            s.rgb[a] = linear(.5f + .2820947918f * dc[a]);
        }
        return s;
    }

    // Normalize each axis before clipping. A Gaussian carries a fixed optical
    // depth budget, independent of the number of taps or its subpixel area.
    LFS_VOXEL_HD inline float tapWeight(int i, int radius) {
        const float a = 2.f * i / (radius + .5f);
        return expf(-.5f * a * a);
    }
    LFS_VOXEL_HD inline float weightSum(int radius) {
        float sum = 1;
        for (int i = 1; i <= radius; ++i)
            sum += 2 * tapWeight(i, radius);
        return sum;
    }

    // Only layers [y_begin, y_end) receive samples.
    LFS_VOXEL_HD inline void deposit(const Surface& s, Grid grid, glm::vec4* cells, float* heights,
                                     int y_begin = 0, int y_end = INT_MAX) {
        if (!s.opacity)
            return;
        auto u = s.u / grid.size, v = s.v / grid.size;
        auto center = (s.center - grid.origin) / grid.size;
        const int nx = int(fminf(32, floorf(2.5f * glm::length(u))));
        const int ny = int(fminf(32, floorf(2.5f * glm::length(v))));
        const float depth = -log1pf(-fminf(s.opacity, 1.f - 1e-6f));
        const float scale = depth / (weightSum(nx) * weightSum(ny));
        for (int j = -ny; j <= ny; ++j)
            for (int i = -nx; i <= nx; ++i) {
                float a = 2.f * i / (nx + .5f), b = 2.f * j / (ny + .5f);
                auto q = center + u * a + v * b;
                if (!(q.x >= 0 && q.y >= 0 && q.z >= 0 && q.x < grid.dims.x && q.y < grid.dims.y && q.z < grid.dims.z))
                    continue;
                auto p = glm::ivec3(q);
                if (p.y < y_begin || p.y >= y_end)
                    continue;
                const auto index = (size_t(p.y) * grid.dims.z + p.z) * grid.dims.x + p.x;
                auto& cell = cells[index];
                const float w = scale * tapWeight(i, nx) * tapWeight(j, ny);
                // The source is Y-down. Convert before averaging.
                const float height = w * (1.f - (q.y - p.y));
                const glm::vec4 sample(s.rgb * w, w);
#ifdef __CUDA_ARCH__
                for (int c = 0; c < 4; ++c)
                    atomicAdd(&cell[c], sample[c]);
                atomicAdd(heights + index, height);
#else
                cell += sample;
                heights[index] += height;
#endif
            }
    }

    // Turns the accumulated light and height of one cell into means.
    LFS_VOXEL_HD inline void normalizeCell(glm::vec4& cell, float& height) {
        if (!(cell.w > 0))
            return;
        height /= cell.w;
        cell = glm::vec4(glm::vec3(cell) / cell.w, cell.w);
    }
} // namespace lfs::core::voxel
#undef LFS_VOXEL_HD
