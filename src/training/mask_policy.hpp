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

    [[nodiscard]] inline constexpr bool binarizes_mask(
        const lfs::core::param::MaskMode mode) noexcept {
        return mode != lfs::core::param::MaskMode::SegmentAndIgnore &&
               mode != lfs::core::param::MaskMode::AlphaConsistent;
    }

    [[nodiscard]] inline constexpr bool training_inverts_masks(
        const lfs::core::param::MaskMode mode,
        const bool invert) noexcept {
        return invert && mode != lfs::core::param::MaskMode::SegmentAndIgnore;
    }

} // namespace lfs::training
