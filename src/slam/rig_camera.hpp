/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <Eigen/Core>

#include <array>
#include <optional>
#include <string>

namespace lfs::slam::rig {

    enum class LensModel : unsigned char {
        Insta360Unified,
        ThetaPolynomial4,
        // Generic five-term Kannala-Brandt-style radial polynomial followed
        // by Brown-Conrady tangential distortion.  This is a model contract,
        // not a claim that any vendor's model selector has been validated.
        ThetaPolynomial5Tangential,
    };

    // Maps coordinates in the calibration image into a caller-owned image
    // coordinate system. No crop, resize, or stitched-image principal point
    // convention is implied by the rig module.
    struct ImageAffine {
        double scale_x = 1.0;
        double scale_y = 1.0;
        double offset_x = 0.0;
        double offset_y = 0.0;
        int output_width = 0; // zero means that output bounds are unknown
        int output_height = 0;

        [[nodiscard]] bool valid(std::string* reason = nullptr) const;
        [[nodiscard]] Eigen::Vector2d forward(Eigen::Vector2d native) const;
        [[nodiscard]] Eigen::Vector2d inverse(Eigen::Vector2d output) const;
    };

    enum class InverseBranch : unsigned char {
        RejectAmbiguous,
        PlusRoot,
        MinusRoot,
    };

    struct LensCalibration {
        LensModel model = LensModel::Insta360Unified;
        int width = 0;
        int height = 0;
        Eigen::Matrix3d camera_matrix = Eigen::Matrix3d::Identity();

        // Insta360 unified camera model: [k1,k2,k3,p1,p2,xi].
        std::array<double, 6> insta360_distortion{};

        // Theta polynomial: rho(theta) = theta * (1 + k1 theta^2 +
        // k2 theta^4 + k3 theta^6 + k4 theta^8). theta_max is explicit so
        // profiles with less than a hemisphere do not silently become full
        // sphere cameras.
        std::array<double, 4> theta_polynomial{};
        // Generic five-term radial polynomial:
        // rho(theta) = theta * (1 + k1 theta^2 + k2 theta^4 + ...
        //                           + k5 theta^10).
        std::array<double, 5> theta_polynomial5{};
        // Brown-Conrady tangential coefficients applied to the normalized
        // radial point after the theta polynomial: [p1, p2].
        std::array<double, 2> theta_tangential{};
        // Zero forces a caller to declare the valid angular domain before a
        // theta-polynomial profile can be used.
        double theta_max = 0.0;
        std::string provenance;

        [[nodiscard]] bool valid(std::string* reason = nullptr) const;
    };

    // A projected ray must belong to the same declared inverse branch used
    // for feature observations. Ambiguous unified models require an explicit
    // branch, as in unproject below.
    [[nodiscard]] std::optional<Eigen::Vector2d> project(
        const LensCalibration& calibration,
        Eigen::Vector3d ray,
        const ImageAffine& image = {},
        bool require_output_bounds = false,
        InverseBranch branch = InverseBranch::RejectAmbiguous);

    // Derivative of the existing unified projection with respect to a 3D
    // sensor-space point. Call project first to enforce the declared domain.
    [[nodiscard]] std::optional<Eigen::Matrix<double, 2, 3>> unified_projection_jacobian(
        const LensCalibration& calibration, Eigen::Vector3d point,
        const ImageAffine& image = {});

    // Unprojection defaults to fail-closed when a model has more than one
    // mathematically valid inverse. For the unified model, PlusRoot and
    // MinusRoot select the two analytic roots explicitly; root sign is not a
    // sufficient selector when xi > 1 because either root can have z < 0.
    [[nodiscard]] std::optional<Eigen::Vector3d> unproject(
        const LensCalibration& calibration,
        Eigen::Vector2d pixel,
        const ImageAffine& image = {},
        InverseBranch branch = InverseBranch::RejectAmbiguous);

    [[nodiscard]] bool output_inside(const ImageAffine& image,
                                     Eigen::Vector2d pixel,
                                     double margin = 0.0);

} // namespace lfs::slam::rig
