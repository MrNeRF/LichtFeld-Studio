/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstdint>
#include <glm/glm.hpp>
#include <optional>
#include <span>
#include <vector>

namespace lfs::geometry {

    // One photo, in the frame of the points. The axes are those of the photo as a person sees it.
    struct LevelView {
        glm::vec3 center{0.0f};
        glm::vec3 right{1.0f, 0.0f, 0.0f};
        glm::vec3 down{0.0f, 1.0f, 0.0f};
        // False when the file does not say how the photo was held. The axes then assume an upright photo.
        bool orientation_known = true;
    };

    enum class LevelConfidence : std::uint8_t {
        Reliable,
        Uncertain,
        PhotosDisagree, // Part of the photos is upside down against the rest, so no rotation can be right.
    };

    struct LevelEstimate {
        // Unit directions that may point to the floor, best first. The later ones are the other
        // surface directions of the scene, for a person to step through.
        std::vector<glm::vec3> down;
        LevelConfidence confidence = LevelConfidence::Uncertain;
    };

    // Finds which way is down from flat surfaces (floors, ceilings and walls) and from how the photos
    // were held. Returns nothing for too few points.
    [[nodiscard]] std::optional<LevelEstimate> estimateLevel(std::span<const glm::vec3> points,
                                                             std::span<const LevelView> views);

    // Height of the floor along -down: the lowest clear level surface below the photos.
    [[nodiscard]] std::optional<float> estimateFloorHeight(std::span<const glm::vec3> points,
                                                           std::span<const LevelView> views,
                                                           const glm::vec3& down);

} // namespace lfs::geometry
