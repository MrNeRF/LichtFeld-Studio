/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/collision.hpp"
#include "io/export_progress.hpp"
#include <array>
#include <vector>
namespace lfs::io {
    using core::CollisionMeshSettings;
    // A closed triangle mesh around the occupied cells, wound counterclockwise from outside.
    struct CollisionMesh {
        std::vector<glm::ivec3> vertices; // Half cells from the volume's origin; exact.
        std::vector<std::array<uint32_t, 3>> triangles;
    };
    LFS_IO_API CollisionMesh buildCollisionMesh(const core::CollisionVolume&, const CollisionMeshSettings&,
                                                std::stop_token = {}, ExportProgressCallback = {});
    inline glm::dvec3 collisionMeshPosition(const core::CollisionVolume& v, glm::ivec3 vertex) {
        return glm::dvec3(v.origin) + .5 * double(v.settings.voxel_size) * glm::dvec3(vertex);
    }
} // namespace lfs::io
