/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "engine/lens_selection.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace lfs::slam::engine {
    namespace {
        constexpr double kInlierChi2 = 5.991;
        constexpr double kCutoffChi2 = 9.0;

        double maxImageAngle(const Calibration& cal) {
            double max_theta = 0.0;
            const double w = std::max(0, cal.width - 1), h = std::max(0, cal.height - 1);
            for (const glm::dvec2 corner : {glm::dvec2(0.0, 0.0), glm::dvec2(w, 0.0), glm::dvec2(0.0, h), glm::dvec2(w, h)}) {
                if (const auto ray = cal.bearing(corner)) {
                    const double theta = std::acos(std::clamp(double(ray->z), -1.0, 1.0));
                    if (std::isfinite(theta))
                        max_theta = std::max(max_theta, theta);
                }
            }
            return max_theta;
        }

        LensFit scoreLens(const CameraModel& camera, const std::vector<BaPose>& poses,
                          const std::vector<BaPoint>& points, const std::vector<BaEdge>& edges) {
            LensFit fit;
            double sum = 0.0;
            for (const auto& edge : edges) {
                double chi2 = kCutoffChi2;
                Eigen::Vector2d pixel;
                const Eigen::Vector3d p = poses.at(size_t(edge.pose_idx)).pose_cw * points.at(size_t(edge.point_idx)).pos;
                if (camera.projectRig(edge.sensor, p, pixel, false) && pixel.allFinite())
                    chi2 = std::min(kCutoffChi2, edge.inv_var * (pixel - edge.pixel).squaredNorm());
                if (chi2 <= kInlierChi2)
                    ++fit.inliers;
                sum += chi2 / std::max(1e-9, edge.inv_var);
                ++fit.total;
            }
            fit.rmse_px = fit.total > 0 ? std::sqrt(sum / double(fit.total)) : std::numeric_limits<double>::infinity();
            return fit;
        }
    } // namespace

    bool isFisheyeCandidate(const Calibration& calibration) {
        constexpr double kMinCornerAngle = 0.70; // 40 deg; below it both models describe the same lens.
        return calibration.model == Calibration::Model::RadialTangential && calibration.isAutoEstimated() &&
               calibration.k[0] < kStrongBarrelK1 && maxImageAngle(calibration) >= kMinCornerAngle;
    }

    std::optional<Calibration> equivalentFisheye(const Calibration& radial) {
        if (radial.model != Calibration::Model::RadialTangential || !(radial.fx > 0.0) || !(radial.fy > 0.0))
            return std::nullopt;
        const double max_theta = std::min(maxImageAngle(radial), 1.35);
        if (!(max_theta > 0.1))
            return std::nullopt;
        // r(theta) = f * theta * (1 + k1 theta^2 + k2 theta^4) is linear in (f, f k1, f k2).
        Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
        Eigen::Vector3d g = Eigen::Vector3d::Zero();
        const double f = 0.5 * (radial.fx + radial.fy);
        constexpr int kSamples = 128;
        for (int i = 1; i <= kSamples; ++i) {
            const double theta = max_theta * double(i) / double(kSamples);
            const double r = std::tan(theta), r2 = r * r;
            const double target = f * r * (1.0 + r2 * (radial.k[0] + r2 * (radial.k[1] + r2 * radial.k[2])));
            const double t2 = theta * theta;
            const Eigen::Vector3d row(theta, theta * t2, theta * t2 * t2);
            // Weight by the image area at this radius.
            H.noalias() += theta * row * row.transpose();
            g.noalias() += theta * target * row;
        }
        const Eigen::Vector3d x = H.ldlt().solve(g);
        if (!x.allFinite() || !(x[0] > 0.2 * f) || !(x[0] < 5.0 * f))
            return std::nullopt;
        Calibration fisheye = radial;
        fisheye.model = Calibration::Model::Fisheye;
        fisheye.fx = x[0] * radial.fx / f;
        fisheye.fy = x[0] * radial.fy / f;
        fisheye.k = {x[1] / x[0], x[2] / x[0], 0.0, 0.0};
        fisheye.p1 = fisheye.p2 = 0.0;
        double previous = 0.0;
        for (int i = 1; i <= kSamples; ++i) {
            const double theta = max_theta * double(i) / double(kSamples), t2 = theta * theta;
            const double r = theta * (1.0 + t2 * (fisheye.k[0] + t2 * fisheye.k[1]));
            if (!(r > previous))
                return std::nullopt;
            previous = r;
        }
        return fisheye;
    }

    bool fisheyeClearlyBetter(const LensFit& radial, const LensFit& fisheye) {
        if (radial.total < 2000 || radial.total != fisheye.total || !std::isfinite(fisheye.rmse_px))
            return false;
        // Both models have five free parameters, so chance differences are a tiny fraction of a percent.
        constexpr double kMinErrorDrop = 0.02;
        constexpr double kMinOutlierDrop = 0.05;
        const size_t radial_outliers = radial.total - radial.inliers;
        const size_t fisheye_outliers = fisheye.total - fisheye.inliers;
        return fisheye.rmse_px <= (1.0 - kMinErrorDrop) * radial.rmse_px && fisheye.inliers > radial.inliers &&
               double(fisheye_outliers) <= (1.0 - kMinOutlierDrop) * double(radial_outliers);
    }

    LensComparison compareLensModels(const CameraModel& radial_camera, const std::vector<BaPose>& poses,
                                     const std::vector<BaPoint>& points, const std::vector<BaEdge>& edges,
                                     const double budget_seconds, const std::stop_token stop) {
        LensComparison result;
        if (radial_camera.isRig() || radial_camera.monoCameraCount() != 1 || poses.size() < 15 || points.size() < 500 ||
            edges.size() < 2000 || !(budget_seconds > 0.0))
            return result;
        const auto fisheye = equivalentFisheye(radial_camera.monoCalibration(0));
        if (!fisheye)
            return result;

        // Same gauge for both arms: the first pose is fixed and its distance to the farthest pose is kept.
        auto start_poses = poses;
        for (auto& pose : start_poses)
            pose.fixed = false;
        start_poses.front().fixed = true;
        const Eigen::Vector3d origin = start_poses.front().pose_cw.center();
        int far_pose = 1;
        double far_distance = 0.0;
        for (size_t i = 1; i < start_poses.size(); ++i) {
            const double d = (start_poses[i].pose_cw.center() - origin).norm();
            if (std::isfinite(d) && d > far_distance) {
                far_distance = d;
                far_pose = int(i);
            }
        }
        if (!(far_distance > 1e-6))
            return result;
        const double sigma = 0.01 * far_distance;
        const std::vector<BaDistPrior> gauge = {{0, far_pose, far_distance, 1.0 / (sigma * sigma)}};

        BaOptions options;
        options.max_iterations = 30;
        options.second_pass_iterations = 0;
        options.reject_outliers = false; // Every edge stays in the comparison.
        options.budget_seconds = 0.5 * budget_seconds;
        options.initial_lambda = 1e-5;
        options.relative_gain_tol = 1e-5;
        options.optimize_mono_intrinsics = true;

        const auto refine = [&](const CameraModel& camera, LensFit& fit, CameraModel& refined,
                                std::vector<BaPose>& out_poses, std::vector<BaPoint>& out_points) {
            refined = camera;
            out_poses = start_poses;
            out_points = points;
            auto arm_edges = edges;
            const auto stats = optimizeBundleAdjustment(camera, out_poses, out_points, arm_edges, {}, options, stop,
                                                        &refined, {}, {}, gauge);
            fit = scoreLens(refined, out_poses, out_points, edges);
            return stats.applied && !stop.stop_requested();
        };

        CameraModel radial_refined;
        std::vector<BaPose> radial_poses;
        std::vector<BaPoint> radial_points;
        const bool radial_ok = refine(radial_camera, result.radial, radial_refined, radial_poses, radial_points);
        // The radial arm starts at its own optimum, so an unchanged start is a valid result for it.
        if (!radial_ok && stop.stop_requested())
            return result;
        const LensFit radial_start = scoreLens(radial_camera, start_poses, points, edges);
        if (radial_start.rmse_px < result.radial.rmse_px)
            result.radial = radial_start;
        if (!refine(CameraModel::fromMono(*fisheye), result.fisheye, result.camera, result.poses, result.points))
            return result;
        result.valid = result.camera.monoCalibration(0).model == Calibration::Model::Fisheye;
        result.prefer_fisheye = result.valid && fisheyeClearlyBetter(result.radial, result.fisheye);
        return result;
    }

} // namespace lfs::slam::engine
