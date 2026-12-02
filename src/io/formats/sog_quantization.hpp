/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/logger.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace lfs::io::sog {
    std::vector<float> cluster_codebook(const float* values, size_t count);

    inline float inverse_log_transform(float value) {
        float sign = value >= 0 ? 1.0f : -1.0f;
        return sign * (std::exp(std::abs(value)) - 1.0f);
    }

    inline std::array<float, 4> unpack_quaternion(
        uint8_t a, uint8_t b, uint8_t c, uint8_t type) {

        // Determine which component was largest during packing
        int largest = type - 252; // 0=w, 1=x, 2=y, 3=z
        if (largest < 0 || largest > 3) {
            LOG_WARN("Invalid quaternion type: {}, defaulting to w", type);
            largest = 0;
        }

        // Unpack the three stored components with sqrt(2) scaling
        constexpr float sqrt2 = 1.41421356237f;
        float v0 = (a / 255.0f - 0.5f) * sqrt2;
        float v1 = (b / 255.0f - 0.5f) * sqrt2;
        float v2 = (c / 255.0f - 0.5f) * sqrt2;

        // Reconstruct the largest component
        float largest_val = std::sqrt(std::clamp(1.0f - (v0 * v0 + v1 * v1 + v2 * v2), 0.0f, 1.0f));

        // Build the quaternion [x, y, z, w] based on what was packed
        std::array<float, 4> quat; // [x, y, z, w]

        if (largest == 0) {
            // w was largest, stored [x, y, z]
            quat[0] = v0;          // x
            quat[1] = v1;          // y
            quat[2] = v2;          // z
            quat[3] = largest_val; // w
        } else if (largest == 1) {
            // x was largest, stored [w, y, z]
            quat[0] = largest_val; // x
            quat[1] = v1;          // y
            quat[2] = v2;          // z
            quat[3] = v0;          // w
        } else if (largest == 2) {
            // y was largest, stored [w, x, z]
            quat[0] = v1;          // x
            quat[1] = largest_val; // y
            quat[2] = v2;          // z
            quat[3] = v0;          // w
        } else {                   // largest == 3
            // z was largest, stored [w, x, y]
            quat[0] = v1;          // x
            quat[1] = v2;          // y
            quat[2] = largest_val; // z
            quat[3] = v0;          // w
        }

        // Normalize quaternion
        float len = std::sqrt(quat[0] * quat[0] + quat[1] * quat[1] +
                              quat[2] * quat[2] + quat[3] * quat[3]);
        if (len > 0) {
            for (auto& v : quat)
                v /= len;
        }

        return quat; // Returns [x, y, z, w]
    }

} // namespace lfs::io::sog
