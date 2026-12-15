/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <glm/glm.hpp>
#include <slam/display_orientation.hpp>
#include <utility>

namespace lfs::slam {
    // Rotate only the network input. Geometry and retained image measurements
    // continue to use the original calibrated perspective camera coordinates.
    inline unsigned depthUprightQuarterTurn(const glm::dvec3& up_camera) {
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
    inline unsigned depthQuarterTurnsForDisplayRotation(int display_rotation_cw) {
        const int angle = ((display_rotation_cw % 360) + 360) % 360;
        if (angle != 90 && angle != 180 && angle != 270)
            return 0;
        return depthUprightQuarterTurn(-DisplayOrientation(angle).displayDownInCamera());
    }
    inline glm::ivec2 depthRotatedSize(int width, int height, unsigned quarter) {
        return (quarter & 1u) ? glm::ivec2(height, width) : glm::ivec2(width, height);
    }
    inline size_t depthRotatedPixel(int x, int y, int width, int height, unsigned quarter) {
        int u = x, v = y, w = width, h = height;
        for (unsigned q = 0; q < quarter; ++q) {
            const int previous = u;
            u = v;
            v = w - 1 - previous;
            std::swap(w, h);
        }
        return size_t(v) * size_t(w) + size_t(u);
    }
    inline size_t depthRotatedPixel(int x, int y, int square_extent, unsigned quarter) {
        return depthRotatedPixel(x, y, square_extent, square_extent, quarter);
    }
    inline void depthOriginalVectorBasis(float& x, float& y, unsigned quarter) {
        for (unsigned q = 0; q < quarter; ++q) {
            const float previous = x;
            x = -y;
            y = previous;
        }
    }
    struct RotatedIntrinsics {
        float fx = 0.0f;
        float fy = 0.0f;
        float cx = 0.0f;
        float cy = 0.0f;
    };
    // Rotate pinhole intrinsics to match depthRotatedPixel(x, y, width, height, quarter).
    inline RotatedIntrinsics depthRotatedIntrinsics(double fx, double fy, double cx, double cy,
                                                    int width, int height, unsigned quarter) {
        double cur_fx = fx, cur_fy = fy, cur_cx = cx, cur_cy = cy;
        double w = static_cast<double>(width);
        double h = static_cast<double>(height);
        for (unsigned q = 0; q < (quarter & 3u); ++q) {
            const double prev_cx = cur_cx;
            cur_cx = cur_cy;
            cur_cy = w - prev_cx;
            std::swap(cur_fx, cur_fy);
            std::swap(w, h);
        }
        return {static_cast<float>(cur_fx), static_cast<float>(cur_fy),
                static_cast<float>(cur_cx), static_cast<float>(cur_cy)};
    }
} // namespace lfs::slam
