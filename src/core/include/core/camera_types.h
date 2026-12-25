/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

namespace lfs::core {

    enum class CameraModelType {
        PINHOLE = 0,
        ORTHO = 1,
        FISHEYE = 2,
        EQUIRECTANGULAR = 3,
        THIN_PRISM_FISHEYE = 4
    };

    // How FastGS projects a camera: a plain pinhole (or an image undistorted to one), a FISHEYE or THIN_PRISM_FISHEYE
    // through its equidistant base, or a PINHOLE with OpenCV coefficients (SIMPLE_RADIAL, RADIAL, OPENCV and
    // FULL_OPENCV) through its perspective base.
    enum class ProjectionKind : int {
        Pinhole = 0,
        Fisheye = 1,
        DistortedPerspective = 2,
    };

    // The lens of a native FastGS projection. A Fisheye packs its distortion as packCameraDistortion, k1 k2 k3 k4 p1 p2
    // sx1 sx2 sy1 sy2, and projects rays less than domain_limit radians off its axis. A DistortedPerspective packs
    // k1 k2 k3 k4 k5 k6 p1 p2 whatever its coefficient counts, as apply_distortion_pinhole reads eight, and projects
    // points in front of it whose (x / z, y / z) is shorter than domain_limit. Either limit lies below the first fold.
    struct NativeLens {
        ProjectionKind kind = ProjectionKind::Pinhole;
        int num_distortion = 0;
        float distortion[12] = {};
        float domain_limit = 0.0f;
        bool has_prism_or_tangential = false;
        // Optional normalized distorted-coordinate clip box for DistortedPerspective renders.
        // Active when render_max_dx > render_min_dx; zero-initialized (disabled) for raw lens queries.
        float render_min_dx = 0.0f;
        float render_max_dx = 0.0f;
        float render_min_dy = 0.0f;
        float render_max_dy = 0.0f;
    };

} // namespace lfs::core
