/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <glm/glm.hpp>

namespace lfs::slam {
    // Rotate only the network input. Geometry and retained image measurements
    // continue to use the original calibrated perspective camera coordinates.
    inline unsigned mogeUprightQuarterTurn(const glm::dvec3& up_camera) {
        if (!std::isfinite(up_camera.x) || !std::isfinite(up_camera.y) ||
            !std::isfinite(up_camera.z) || std::hypot(up_camera.x, up_camera.y) < 1e-3)
            return 0;
        const std::array<double, 4> down_y{-up_camera.y, up_camera.x, up_camera.y, -up_camera.x};
        unsigned best = 0;
        for (unsigned q = 1; q < 4; ++q)
            if (down_y[q] > down_y[best])
                best = q;
        return best;
    }
    inline size_t mogeRotatedPixel(int x, int y, int square_extent, unsigned quarter) {
        for (unsigned q = 0; q < quarter; ++q) {
            const int previous = x;
            x = y;
            y = square_extent - 1 - previous;
        }
        return size_t(y) * square_extent + x;
    }
    inline void mogeOriginalVectorBasis(float& x, float& y, unsigned quarter) {
        for (unsigned q = 0; q < quarter; ++q) {
            const float previous = x;
            x = -y;
            y = previous;
        }
    }
} // namespace lfs::slam
