/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "engine/camera_model.hpp"
#include "engine/optimizer.hpp"

#include <optional>
#include <stop_token>
#include <vector>

namespace lfs::slam::engine {

    // How well one lens model explains a fixed set of observations.
    struct LensFit {
        double rmse_px = 0.0; // Over all observations, each capped at the 3-sigma error.
        size_t inliers = 0;
        size_t total = 0;
    };

    struct LensComparison {
        bool valid = false;
        bool prefer_fisheye = false;
        LensFit radial;
        LensFit fisheye;
        // Fisheye solution; meaningful when valid.
        CameraModel camera;
        std::vector<BaPose> poses;
        std::vector<BaPoint> points;
    };

    // Barrel distortion below this k1 is strong enough that a two-term radial polynomial may no longer
    // describe the lens.
    inline constexpr double kStrongBarrelK1 = -0.12;

    // An automatically estimated radial lens whose image reaches far enough off axis for the choice between
    // a radial polynomial and an equidistant fisheye to matter. Supplied calibrations are never candidates.
    [[nodiscard]] bool isFisheyeCandidate(const Calibration& calibration);

    // Equidistant fisheye with two distortion terms that bends rays like the given radial lens over the image.
    [[nodiscard]] std::optional<Calibration> equivalentFisheye(const Calibration& radial);

    // A fisheye must explain the same observations clearly better in both error and inlier count.
    [[nodiscard]] bool fisheyeClearlyBetter(const LensFit& radial, const LensFit& fisheye);

    // Refines poses, points and intrinsics under both models from the same start and scores both on every edge.
    [[nodiscard]] LensComparison compareLensModels(const CameraModel& radial_camera,
                                                   const std::vector<BaPose>& poses,
                                                   const std::vector<BaPoint>& points,
                                                   const std::vector<BaEdge>& edges,
                                                   double budget_seconds, std::stop_token stop);

} // namespace lfs::slam::engine
