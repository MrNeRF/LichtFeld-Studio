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
    namespace temporal_row {
        inline constexpr size_t motion_tag = 2;
        inline constexpr size_t anchor = 3;
        inline constexpr size_t twist_width = 6;
        inline constexpr size_t linear_offset = 3;
        inline constexpr size_t base_twist = anchor + 3;
        inline constexpr size_t first_residual = base_twist + twist_width;
        inline constexpr size_t row_width = std::tuple_size_v<TemporalSplatRow>;
    } // namespace temporal_row

    inline constexpr double axial_quartic_motion_tag = 2.0;
    // Five scalar coefficients in linear slots. Angular slots keep the TRiGS layout.
    inline constexpr std::array<size_t, 5> axial_quartic_slots{
        temporal_row::base_twist + temporal_row::linear_offset,
        temporal_row::base_twist + temporal_row::linear_offset + 1,
        temporal_row::base_twist + temporal_row::linear_offset + 2,
        temporal_row::first_residual + temporal_row::linear_offset,
        temporal_row::first_residual + temporal_row::linear_offset + 1};

    template <typename Scalar>
    [[nodiscard]] inline bool valid_temporal_splat_row(const std::array<Scalar, 30>& row) {
        return (row[2] == 0.0 || row[2] == 1.0) &&
               std::ranges::all_of(row, [](const Scalar value) { return std::isfinite(value); });
    }

    template <typename Scalar>
    [[nodiscard]] inline bool valid_playback_motion_row(const std::array<Scalar, 30>& row, bool allow_quartic) {
        if (allow_quartic && row[2] == axial_quartic_motion_tag)
            return std::ranges::all_of(row, [](Scalar value) { return std::isfinite(value); });
        return valid_temporal_splat_row(row);
    }
} // namespace lfs::core
