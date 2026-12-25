/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/temporal_splat_row.hpp"

#include <array>
#include <numeric>

namespace lfs::io::asog {
    inline constexpr double opacity_cutoff = 0.05;
    using MotionControl = std::array<double, 3>;

    inline std::array<double, 5> axial_coefficients(const std::array<MotionControl, 3>& angular,
                                                    const std::array<MotionControl, 3>& linear) {
        const auto dot = [](const auto& a, const auto& b) {
            return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
        };
        return {dot(angular[0], linear[0]),
                (dot(angular[0], linear[1]) + dot(angular[1], linear[0])) / 2,
                (dot(angular[0], linear[2]) + dot(angular[2], linear[0]) + 4 * dot(angular[1], linear[1])) / 6,
                (dot(angular[1], linear[2]) + dot(angular[2], linear[1])) / 2,
                dot(angular[2], linear[2])};
    }

    inline core::TemporalSplatRow project_axial_motion(const core::TemporalSplatRow& row) {
        std::array<MotionControl, 3> angular{}, linear{};
        for (size_t j = 0; j < 3; ++j) {
            for (size_t axis = 0; axis < 3; ++axis) {
                angular[j][axis] = row[6 + axis] + row[12 + 6 * j + axis];
                linear[j][axis] = row[9 + axis] + row[15 + 6 * j + axis];
            }
        }
        const auto axial = axial_coefficients(angular, linear);
        auto result = row;
        result[2] = core::axial_quartic_motion_tag;
        for (size_t j = 0; j < axial.size(); ++j)
            result[core::axial_quartic_slots[j]] = axial[j];
        return result;
    }
} // namespace lfs::io::asog
