/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "environment_math.hpp"

#include <algorithm>
#include <optional>

namespace lfs::rendering::envmath {

    // The overlap keeps the equator between the opposed views editable in either well.
    inline constexpr float kVirtualLensHalfFov = kPi * (95.0f / 180.0f);

    inline std::optional<Vec3> virtualLensDirection(const int lens, const float u, const float v) {
        const float x = 2.0f * u - 1.0f;
        const float y = 1.0f - 2.0f * v;
        const float r = std::hypot(x, y);
        if (!std::isfinite(r) || r > 1.0f + 1e-6f || lens < 0 || lens > 1)
            return std::nullopt;
        const float theta = std::min(r, 1.0f) * kVirtualLensHalfFov;
        const float scale = r > 0.0f ? std::sin(theta) / r : 1.0f;
        const float sign = lens == 0 ? 1.0f : -1.0f;
        return Vec3{sign * x * scale, y * scale, -sign * std::cos(theta)};
    }

    inline std::optional<EquirectUv> virtualLensUv(const int lens, const Vec3 direction) {
        const float sign = lens == 0 ? 1.0f : -1.0f;
        const float forward = -sign * direction.z;
        const float radial = std::hypot(direction.x, direction.y);
        const float theta = std::atan2(radial, forward);
        if (theta > kVirtualLensHalfFov + 1e-6f)
            return std::nullopt;
        const float scale = radial > 0.0f ? 0.5f * theta / (radial * kVirtualLensHalfFov) : 0.0f;
        return EquirectUv{0.5f + sign * direction.x * scale, 0.5f - direction.y * scale};
    }

} // namespace lfs::rendering::envmath
