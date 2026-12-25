/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/device/portability.cuh"

#include <cmath>
#include <cstdint>

namespace lfs::core {

    // How a mask is resampled: as a continuous weight, or as the ignore, segment and keep bands of a mask
    // whose values are labels, where an average of two bands must not fall into the third.
    enum class MaskSampling : std::uint8_t {
        Continuous,
        ThreeClass,
    };

    inline constexpr std::uint8_t kMaskIgnoreUpperByte = 127;
    inline constexpr std::uint8_t kMaskSegmentUpperByte = 250;
    inline constexpr float kMaskIgnoreSegmentThreshold = 127.5f / 255.0f;
    inline constexpr float kMaskSegmentKeepThreshold = 250.5f / 255.0f;
    inline constexpr float kMaskSegmentCanonical = 128.0f / 255.0f;
    inline constexpr float kMaskKeepCanonical = 1.0f;

    namespace detail {
        template <typename Scalar>
        [[nodiscard]] LFS_HOST_DEVICE inline bool finite_value(const Scalar value) noexcept {
#if LFS_DEVICE_CODE
            return isfinite(value);
#else
            return std::isfinite(value);
#endif
        }
    } // namespace detail

    [[nodiscard]] LFS_HOST_DEVICE inline int classify_three_class(const std::uint8_t value) noexcept {
        if (value <= kMaskIgnoreUpperByte)
            return 0;
        if (value <= kMaskSegmentUpperByte)
            return 1;
        return 2;
    }

    [[nodiscard]] LFS_HOST_DEVICE inline int classify_three_class(const float value) noexcept {
        if (!detail::finite_value(value))
            return -1;
        if (value < kMaskIgnoreSegmentThreshold)
            return 0;
        if (value <= kMaskSegmentKeepThreshold)
            return 1;
        return 2;
    }

    [[nodiscard]] LFS_HOST_DEVICE inline float dominant_three_class(
        const double ignore_mass, const double segment_mass, const double keep_mass) noexcept {
        const double total = ignore_mass + segment_mass + keep_mass;
        if (!(total > 0.0) || !detail::finite_value(total))
            return 0.0f;
        double top_mass = ignore_mass;
        if (segment_mass > top_mass)
            top_mass = segment_mass;
        if (keep_mass > top_mass)
            top_mass = keep_mass;
        // The 8-to-5 error is about 4e-16; 64x64 double taps stay below 1e-9, itself below meaningful mass gaps.
        const double tie_eps = 1.0e-9 * total;
        if (top_mass - ignore_mass <= tie_eps)
            return 0.0f;
        return top_mass - keep_mass <= tie_eps ? kMaskKeepCanonical : kMaskSegmentCanonical;
    }

} // namespace lfs::core
