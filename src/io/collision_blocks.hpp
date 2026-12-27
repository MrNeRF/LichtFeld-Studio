/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/collision_volume.hpp"
namespace lfs::io {
    // Occupied cells of the 4x4x4 block starting at p, clipped to the logical grid.
    inline uint64_t blockCells(const core::CollisionVolume& v, glm::ivec3 p) {
        if (glm::any(glm::lessThan(p, glm::ivec3(0))) || glm::any(glm::greaterThanEqual(p, v.dimensions)))
            return 0;
        uint32_t value = v.words[0];
        for (int size = v.edge / 2; value > 1 && !(value & core::CollisionVolume::brick_tag); size /= 2)
            value = v.words[value - 2 + bool(p.x & size) + 2 * bool(p.y & size) + 4 * bool(p.z & size)];
        if (value > 1) {
            const auto base = value & ~core::CollisionVolume::brick_tag;
            return v.words[base] | (uint64_t(v.words[base + 1]) << 32);
        }
        if (!value || glm::all(glm::lessThanEqual(p + 4, v.dimensions)))
            return value ? UINT64_MAX : 0;
        uint64_t cells = 0;
        for (int b = 0; b < 64; ++b)
            if (glm::all(glm::lessThan(p + glm::ivec3(b & 3, (b >> 2) & 3, b >> 4), v.dimensions)))
                cells |= uint64_t(1) << b;
        return cells;
    }
} // namespace lfs::io
