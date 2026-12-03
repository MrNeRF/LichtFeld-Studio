/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <algorithm>
#include <array>
#include <cmath>

namespace lfs::core {
    // Center and log duration in seconds, static flag, anchor, and the
    // angular and linear components of the base twist and three residuals.
    using TemporalSplatRow = std::array<double, 30>;

    struct TemporalFrameSample {
        int frame_index; // One-based position in the ordered capture times.
        int frame_count;
        double capture_seconds;
    };

    struct TemporalSplatTimeRange {
        double first_seconds;
        double last_seconds;

        [[nodiscard]] bool valid() const noexcept {
            return std::isfinite(first_seconds) && std::isfinite(last_seconds) && first_seconds < last_seconds;
        }
    };

    using PackedTemporalSplatRow = std::array<float, std::tuple_size_v<TemporalSplatRow>>;

    template <typename Scalar>
    [[nodiscard]] inline bool valid_temporal_splat_row(const std::array<Scalar, 30>& row) {
        return (row[2] == 0.0 || row[2] == 1.0) &&
               std::ranges::all_of(row, [](const Scalar value) { return std::isfinite(value); });
    }
} // namespace lfs::core
