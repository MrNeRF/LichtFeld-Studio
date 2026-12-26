/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/collision.hpp"
#include "io/collision_mesh.hpp"
#include "io/export_progress.hpp"
#include <filesystem>
#include <optional>
#include <vector>
namespace lfs::io {
    // Mixed blocks cannot collapse. An octree with M leaves needs at least
    // ceil((M-1)/7) internal nodes; solid records are intentionally not counted.
    LFS_IO_API void checkCollisionExportMixedBlocks(uint64_t mixed);

    LFS_IO_API core::CollisionSource loadCollisionSource(const std::filesystem::path&,
                                                         std::stop_token = {}, ExportProgressCallback = {});
    // Files that exportCollision writes for a path: the .obj mesh alone, or the voxel pair.
    LFS_IO_API std::vector<std::filesystem::path> collisionOutputFiles(const std::filesystem::path&);
    // Writes a SuperSplat pair (.voxel.json + .voxel.bin) or, for an .obj path, the merged
    // exposed faces of the occupied cells, enclosed cavities included, as a quad mesh in data-world axes.
    // low_poly replaces those faces with a simplified triangle mesh; it requires an .obj path.
    // Callers approve replacement of ALL output files before calling. Pair publication rolls
    // back ordinary failures, but is not crash-atomic or atomic for concurrent readers.
    LFS_IO_API void exportCollision(const core::CollisionVolume&, const std::filesystem::path&,
                                    const glm::mat4& transform = glm::mat4(1),
                                    std::stop_token = {}, ExportProgressCallback = {},
                                    const std::optional<CollisionMeshSettings>& low_poly = {});
    // Writes a mesh that buildCollisionMesh made from this volume, with the same transform rules.
    LFS_IO_API void exportCollisionMesh(const core::CollisionVolume&, const CollisionMesh&, const std::filesystem::path&,
                                        const glm::mat4& transform = glm::mat4(1),
                                        std::stop_token = {}, ExportProgressCallback = {});
} // namespace lfs::io
