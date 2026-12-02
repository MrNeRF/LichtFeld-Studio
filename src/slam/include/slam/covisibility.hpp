/* SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <cstdint>
#include <vector>

namespace lfs::slam {
    struct CovisibilityNeighbour {
        uint64_t pair_index = 0;
        unsigned shared_landmarks = 0;
        bool operator==(const CovisibilityNeighbour&) const = default;
    };
    struct CovisibilityKeyframe {
        uint64_t pair_index = 0;
        double timestamp = 0;
        unsigned slam_keyframe_id = 0;
        std::vector<CovisibilityNeighbour> neighbours;
        bool operator==(const CovisibilityKeyframe&) const = default;
    };

    struct CovisibilityEdgeChanges {
        uint64_t pair_index = 0;
        double timestamp = 0;
        unsigned slam_keyframe_id = 0;
        // Zero shared landmarks removes an edge. Complete is for bulk imports.
        std::vector<CovisibilityNeighbour> neighbours;
        bool complete = false;
    };
} // namespace lfs::slam
