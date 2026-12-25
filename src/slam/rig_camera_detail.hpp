/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "rig_camera.hpp"

namespace lfs::slam::rig::detail {

    // Slam-internal. Not an installed public API.
    //
    // `calibration` and `image` must already have returned true from
    // LensCalibration::valid() and ImageAffine::valid() and must stay
    // immutable for the duration of this call (as in camera::rig::sensors_
    // after construction). This function does not re-run those checks.
    //
    // All per-ray guards remain: finite(ray), ray.norm(), model domain,
    // Newton undistort, inverse round-trip, homogeneous K, affine, and
    // optional output bounds, same order and expressions as public project
    // after the valid() pair.
    [[nodiscard]] std::optional<Eigen::Vector2d> project_assuming_valid(
        const LensCalibration& calibration,
        Eigen::Vector3d ray,
        const ImageAffine& image,
        bool require_output_bounds,
        InverseBranch branch);

    // Cached Newton-accept bracket for Insta360Unified, keyed by the six
    // distortion coefficients. fallback means every q0 must run the original
    // undistort guard. has_outer false means skip-reject is disabled.
    struct UnifiedNewtonDomain {
        double r_inner_sq = 0.0;
        double r_outer_sq = 0.0;
        bool fallback = true;
        bool has_outer = false;
    };

    [[nodiscard]] UnifiedNewtonDomain unified_newton_domain(const LensCalibration& calibration);

} // namespace lfs::slam::rig::detail
