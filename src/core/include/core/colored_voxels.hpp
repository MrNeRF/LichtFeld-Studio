/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/collision_volume.hpp"
#include "core/progress.hpp"
#include "core/voxel_surface.hpp"
#include <cmath>
#include <cstdint>
namespace lfs::core {
    class SplatData;
    struct SurfaceOptions {
        glm::vec3 low{-INFINITY}, high{INFINITY};
        bool reject_white = false, largest_component = false;
    };
    struct ColoredVoxels {
        voxel::Grid grid;
        // Linear RGB and accumulated density in source axes, X fastest, then Z, Y.
        std::vector<glm::vec4> cells;
        // Mean height from the bottom in Y-up block space. Empty for color-only input.
        std::vector<float> heights;
    };
    // A signed NBT byte array must accommodate two bytes per palette index.
    inline constexpr size_t max_schematic_cells = INT32_MAX / 2;
    // Mask and tile tags plus IDs and encoded bytes or growing component queues.
    inline constexpr size_t schematicScratchPerCell(const SurfaceOptions& options) {
        return 2 + (options.largest_component ? 4 * sizeof(uint32_t) : 4);
    }
    LFS_CORE_API void preflightSurfaceMemory(size_t bytes);
    LFS_CORE_API voxel::Grid surfaceGrid(glm::vec3 low, glm::vec3 high, CollisionSettings settings, SurfaceOptions options = {});
    LFS_CORE_API ColoredVoxels voxelizeColors(const SplatData&, CollisionSettings,
                                              const glm::mat4& world = glm::mat4(1), std::stop_token stop = {}, ProgressCallback progress = {}, SurfaceOptions options = {});
} // namespace lfs::core
