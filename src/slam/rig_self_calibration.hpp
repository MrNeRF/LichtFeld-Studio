/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "engine/geometry.hpp"
#include "recording_metadata.hpp"
#include "rig_frontend.hpp"
#include <Eigen/Core>
#include <array>
#include <core/tensor.hpp>
#include <filesystem>
#include <functional>
#include <nlohmann/json.hpp>
#include <optional>
#include <slam/session.hpp>
#include <stop_token>
#include <string>
#include <vector>

namespace lfs::slam::engine {
    class SlamMap;
}

namespace lfs::slam {

    struct CircularDiskPrior {
        double cx = 0.0;
        double cy = 0.0;
        double radius = 0.0;
        bool from_mask = false;
        bool valid = false;
    };

    // Stage 0: Estimate illuminated/valid fisheye disk (cx, cy, radius) from RGB and optional binary mask.
    [[nodiscard]] CircularDiskPrior detectCircularFisheyeDisk(const core::Tensor& rgb, const core::Tensor& mask = {});

    // Compute strict monotonic theta_max for ThetaPolynomial4 bounded by max normalized radius rho_limit.
    [[nodiscard]] double computeMonotonicThetaMax4(const std::array<double, 4>& k, double rho_limit,
                                                   double hard_max = 1.95);

    // Compute strict monotonic theta_max for ThetaPolynomial5Tangential bounded by max normalized radius rho_limit.
    // Returns 0.0 on monotonicity failure (never an arbitrary fallback).
    [[nodiscard]] double computeMonotonicThetaMax5(const std::array<double, 5>& k, double rho_limit,
                                                   double hard_max = 1.95);

    // Exact projection and analytic Jacobians for ThetaPolynomial5Tangential:
    // J_p: 2x3 d(uv)/d(p_s), J_intr: 2x10 d(uv)/d(fx, fy, cx, cy, k1, k2, k3, k4, p1, p2) holding k5 fixed.
    [[nodiscard]] bool projectTheta5WithJacobians(const rig::RigFrontendCamera& cam,
                                                  const Eigen::Vector3d& p_s,
                                                  Eigen::Vector2d& uv,
                                                  Eigen::Matrix<double, 2, 3>& J_p,
                                                  Eigen::Matrix<double, 2, 10>* J_intr = nullptr);

    struct SelfCalibObservation {
        int pose_index = -1;
        int point_index = -1;
        unsigned lens = 0; // 0 or 1
        Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
        double weight = 1.0;
    };

    struct SelfCalibProblem {
        std::array<rig::RigFrontendCamera, 2> cameras;
        // World-to-rig poses T_rw[i]: p_rig = R_rw * p_world + t_rw.
        std::vector<engine::SE3> poses_rw;
        std::vector<Eigen::Vector3d> points_w;
        std::vector<SelfCalibObservation> observations;
    };

    struct SelfCalibBaOptions {
        bool optimize_intrinsics = true;        // refine (fx, fy, cx, cy, k1, k2) per ThetaPolynomial4 lens
        bool optimize_k3_k4 = false;            // optionally include k3, k4 for ultra-wide circular fisheye
        bool optimize_tangential = false;       // optionally include p1, p2 for ThetaPolynomial5Tangential lenses
        bool optimize_extrinsics = true;        // refine (R_10, t_10) on lens 1 (lens 0 stays rig origin I, 0)
        bool fix_extrinsic_translation = false; // optimize rotation R_10 only while keeping t_10 fixed
        bool optimize_poses = true;
        bool optimize_points = true;
        int max_iterations = 40;
        double huber_delta_px = 3.0;
        double lambda_init = 1e-3;
        double scale_gauge_weight = 1e4;
        double high_order_k_reg = 1e-2;
        // Observation-scaled intrinsic regularization prevents f <-> k2..k4 polynomial ringing
        // and unobservable aspect/twin-lens divergence on short or straight-walk calibration windows.
        bool use_intrinsic_regularization = false;
        // When true, k_prior_sigma anchors radial coefficients k1..k4 toward k_prior_ref[lens]
        // (e.g. factory lens calibration) rather than shrinking toward zero.
        bool use_factory_k_prior = false;
        std::array<std::array<double, 4>, 2> k_prior_ref = {{{0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}}};
        std::array<double, 4> k_prior_sigma = {0.35, 0.08, 0.025, 0.008};
        double tangential_prior_sigma = 0.015;
        double aspect_ratio_sigma_px = 0.5;
        bool use_twin_lens_prior = false;
        double twin_focal_sigma_px = 3.0;
        std::array<double, 4> twin_k_sigma = {0.03, 0.02, 0.01, 0.005};
        bool use_extrinsic_rot_prior = false;
        bool extrinsic_rot_prior_tilt_only = false; // constrain optical-axis tilt only; leave sensor roll free
        Eigen::Matrix3d extrinsic_rot_prior = Eigen::Matrix3d::Identity();
        double extrinsic_rot_prior_sigma_rad = 0.012;
        bool use_extrinsic_trans_prior = false;
        Eigen::Vector3d extrinsic_trans_prior = Eigen::Vector3d::Zero();
        Eigen::Vector3d extrinsic_trans_prior_sigma = Eigen::Vector3d(0.005, 0.005, 0.020);
        double max_extrinsic_trans_norm = 0.0; // > 0 bounds ||t_10|| <= max_extrinsic_trans_norm
        // For back-to-back opposing dual-fisheye rigs (R_10(2,2) < -0.5), Lens 1's optical center
        // in Lens 0's frame (-R_10^T * t_10) must sit behind Lens 0 (z <= 0) within physical housing bounds.
        bool enforce_opposing_lens_halfspace = false;
        double max_opposing_axial_baseline = 0.0;
        double max_opposing_lateral_baseline = 0.0;
        bool use_principal_point_prior = false;
        std::array<Eigen::Vector2d, 2> principal_point_prior = {Eigen::Vector2d::Zero(), Eigen::Vector2d::Zero()};
        double principal_point_prior_sigma_px = 6.0;
        // One-sided hemisphere coverage hinge for back-to-back 360-degree dual-fisheye lenses:
        // penalizes only f * rho(pi/2) > coverage_disk_radius_px (impossible equatorial blind gap).
        bool use_sphere_coverage_prior = false;
        std::array<double, 2> coverage_disk_radius_px = {0.0, 0.0};
        double coverage_sigma_px = 1.0;
    };

    struct SelfCalibBaResult {
        bool converged = false;
        int iterations = 0;
        double initial_rmse_px = 0.0;
        double final_rmse_px = 0.0;
        std::array<double, 2> median_reproj_px{0.0, 0.0};
        std::array<double, 2> p90_reproj_px{0.0, 0.0};
        std::array<size_t, 2> inlier_observations{0, 0};
        std::array<size_t, 2> dropped_observations{0, 0};
    };

    // Joint Levenberg-Marquardt Schur-complement Bundle Adjustment over intrinsics, extrinsics (R_10, t_10),
    // rig poses, and 3D landmarks.
    [[nodiscard]] SelfCalibBaResult optimizeRigSelfCalibrationBA(SelfCalibProblem& problem,
                                                                 const SelfCalibBaOptions& opts = {});

    struct RigSelfCalibrationReport {
        bool performed = false;
        std::string mode; // "image_sequence_fisheye", "dual_fisheye_video", or "osmo360_extrinsics_verify"
        size_t sampled_pairs = 0;
        size_t active_pairs = 0;
        size_t cam0_keyframes = 0;
        size_t cam0_landmarks = 0;
        size_t cam1_localized_frames = 0;
        size_t cross_lens_landmarks = 0;
        size_t cam1_triangulated_landmarks = 0;
        int selected_stream_assignment = 0; // 0 = default, 1 = swapped
        double elapsed_seconds = 0.0;
        std::array<double, 2> median_reproj_px{0.0, 0.0};
        std::array<double, 2> p90_reproj_px{0.0, 0.0};
        double extrinsic_rotation_deg = 0.0;
        double extrinsic_baseline_norm = 0.0;
        double extrinsic_baseline_ratio = 0.0;
        bool baseline_zeroed = false;
        std::filesystem::path written_rig_json;

        [[nodiscard]] nlohmann::json toJson() const;
    };

    struct RigSelfCalibrationResult {
        rig::RigFrontendOptions cameras;
        RigSelfCalibrationReport report;
    };

    struct SelfCalibProgress {
        std::string state;
        std::string message;
        double progress = 0.0;
        core::Tensor preview_left;
        core::Tensor preview_right;
    };
    using SelfCalibProgressCallback = std::function<void(const SelfCalibProgress&)>;

    // Clean-room self-calibration bootstrap for dual-fisheye image sequences without .rig.json
    // and dual-fisheye Osmo 360 captures without validated rig extrinsics.
    [[nodiscard]] RigSelfCalibrationResult selfCalibrateDualFisheyeRig(
        const Options& options,
        const RecordingMetadata& metadata,
        SourceFrameClock clock = {},
        std::stop_token stop = {},
        const SelfCalibProgressCallback& progress_cb = {});

    // Write a reloadable .rig.json file (with inline lens_calibration blocks when needed).
    void writeSelfCalibratedRigJson(const std::filesystem::path& path,
                                    const rig::RigFrontendOptions& cameras,
                                    const RigSelfCalibrationReport& report);

    // Explicit calibration provenance and permitted degrees of freedom for post-SLAM polish (Astra-3 P2).
    enum class RigCalibrationProvenance : uint8_t {
        Unknown,
        SelfCalibratedVisual,
        FactoryVisualInertial,
        OsmoDualFisheye,
        LidarCalibrated, // Hardware/LiDAR-calibrated rig (e.g. Tersus MVP-S1): extrinsics strictly locked!
        FixedExternalRig,
    };

    struct RigCalibrationPolicy {
        RigCalibrationProvenance provenance = RigCalibrationProvenance::Unknown;
        bool allow_intrinsics = false;
        bool allow_extrinsic_rotation = false;
        bool allow_extrinsic_translation = false;
        bool use_factory_priors = false;
        // Original calibrated reference cameras preserved across repeated polish passes.
        std::optional<rig::RigFrontendOptions> reference_prior;
    };

    // Post-SLAM global calibration refinement over a spatially distributed sample of keyframes
    // from the complete SLAM map: polishes permitted rig DOFs across all rooms/loops before final
    // Global BA and COLMAP export, scored on a fixed stratified held-out validation population.
    bool refineRigCalibrationFromSlamMap(const engine::SlamMap& map,
                                         rig::RigFrontendOptions& cameras,
                                         bool optimize_intrinsics,
                                         RigSelfCalibrationReport* report = nullptr,
                                         std::stop_token stop = {},
                                         bool factory_calibrated_priors = false,
                                         uint8_t body_index = 0,
                                         const RigCalibrationPolicy* policy = nullptr);

} // namespace lfs::slam
