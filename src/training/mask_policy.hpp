/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/cuda/undistort/undistort.hpp"
#include "core/parameters.hpp"

namespace lfs::training {

    [[nodiscard]] inline constexpr lfs::core::MaskSampling mask_sampling_for(
        const lfs::core::param::MaskMode mode) noexcept {
        return mode == lfs::core::param::MaskMode::SegmentAndIgnore
                   ? lfs::core::MaskSampling::ThreeClass
                   : lfs::core::MaskSampling::Continuous;
    }

    // A threshold of zero keeps Ignore and Segment masks continuous, as the pipelined loader reads mask files.
    [[nodiscard]] inline constexpr bool binarizes_mask(
        const lfs::core::param::MaskMode mode, const float threshold) noexcept {
        return mode != lfs::core::param::MaskMode::SegmentAndIgnore &&
               mode != lfs::core::param::MaskMode::AlphaConsistent && threshold > 0.0f;
    }

    // AlphaConsistent supervises the photograph's own RGB under every alpha, so nothing is filled.
    [[nodiscard]] inline constexpr bool fills_masked_rgb(const lfs::core::param::MaskMode mode) noexcept {
        return mode != lfs::core::param::MaskMode::None && mode != lfs::core::param::MaskMode::AlphaConsistent;
    }

    // Training ignores pixels whose kept mask value is below this level: the Ignore threshold, or 0.5 for a
    // continuous Ignore mask as the SfM sky validity reads it, and the ignore band of SegmentAndIgnore.
    // Zero when the mode ignores no pixel.
    [[nodiscard]] inline constexpr float ignored_below(
        const lfs::core::param::MaskMode mode, const float threshold) noexcept {
        if (mode == lfs::core::param::MaskMode::Ignore)
            return threshold > 0.0f ? threshold : 0.5f;
        return mode == lfs::core::param::MaskMode::SegmentAndIgnore ? lfs::core::kMaskIgnoreSegmentThreshold : 0.0f;
    }

    [[nodiscard]] inline constexpr bool training_inverts_masks(
        const lfs::core::param::MaskMode mode,
        const bool invert) noexcept {
        return invert && mode != lfs::core::param::MaskMode::SegmentAndIgnore;
    }

} // namespace lfs::training
