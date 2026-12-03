/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <glm/glm.hpp>

namespace lfs::slam {
    // Basis vectors of the sensor raster expressed in display coordinates.
    struct DisplayOrientation {
        glm::ivec2 x{1, 0}, y{0, 1};

        explicit DisplayOrientation(int clockwise) {
            switch (clockwise) {
            case 90:
                x = {0, 1};
                y = {-1, 0};
                break;
            case 180:
                x = {-1, 0};
                y = {0, -1};
                break;
            case 270:
                x = {0, -1};
                y = {1, 0};
                break;
            }
        }

        glm::ivec2 size(int w, int h) const { return x.x == 0 ? glm::ivec2(h, w) : glm::ivec2(w, h); }
        glm::ivec2 origin(int w, int h) const {
            return glm::max(-x, glm::ivec2(0)) * (w - 1) + glm::max(-y, glm::ivec2(0)) * (h - 1);
        }
        glm::vec2 point(float u, float v, int w, int h) const {
            return glm::vec2(origin(w, h)) + glm::vec2(x) * u + glm::vec2(y) * v;
        }
        glm::dvec3 displayDownInCamera() const { return {x.y, y.y, 0.0}; }
    };
} // namespace lfs::slam
