/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "engine/camera_model.hpp"
#include "engine/geometry.hpp"

#include <Eigen/Core>
#include <cstdint>
#include <functional>
#include <optional>
#include <stop_token>
#include <vector>

namespace lfs::slam::engine {

    struct PoseOnlyObs {
        static constexpr double kInlierChi2 = 5.991;

        Eigen::Vector3d world = Eigen::Vector3d::Zero();
        Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
        unsigned sensor = 0;
        double inv_var = 1.0;
        bool outlier = false;
    };

    struct RotationPrior {
        Eigen::Matrix3d R_cw_prior = Eigen::Matrix3d::Identity();
        double inv_var = 0.0; // 0 disables
    };

    struct PositionPrior {
        Eigen::Vector3d center_prior = Eigen::Vector3d::Zero();
        double inv_var = 0.0;     // 0 disables (1 / sigma_map^2)
        double huber_delta = 2.5; // Huber threshold in sigma units
    };

    struct PoseOptResult {
        SE3 pose_cw;
        size_t inliers = 0;
        double rmse_px = 0.0;
    };

    [[nodiscard]] PoseOptResult optimizePoseOnly(
        const CameraModel& camera,
        const SE3& initial_pose_cw,
        std::vector<PoseOnlyObs>& observations,
        const std::optional<RotationPrior>& rot_prior = std::nullopt,
        int iterations_per_round = 10,
        const std::optional<PositionPrior>& pos_prior = std::nullopt);

    // Refine Sim(3) / SE(3) loop transform S_a_from_b using bidirectional pixel reprojection.
    [[nodiscard]] size_t optimizeSim3Bidirectional(
        const CameraModel& camera,
        const SE3& T_a_cw,
        const SE3& T_b_cw,
        Sim3& S_a_from_b,
        const std::vector<Sim3Observation>& observations,
        std::vector<uint8_t>& inliers,
        bool fix_scale = false,
        double threshold_px = 4.0,
        int max_iterations = 15);

    struct BaPose {
        uint32_t kf_id = 0;
        SE3 pose_cw;
        bool fixed = false;
    };

    struct BaPoint {
        uint32_t lm_id = 0;
        Eigen::Vector3d pos = Eigen::Vector3d::Zero();
        bool outlier = false;
    };

    struct BaEdge {
        int pose_idx = 0;
        int point_idx = 0;
        uint32_t obs_idx = 0;
        unsigned sensor = 0;
        Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
        double inv_var = 1.0;
        bool outlier = false;
        double depth_prior = 0.0;   // Optional metric depth prior in map units (<= 0 disables).
        double depth_inv_var = 0.0; // 1 / sigma_log_z^2 for Huber log(z / depth_prior) residual.
    };

    double frozenReprojectionCost(const CameraModel& camera, const std::vector<BaPose>& poses,
                                  const std::vector<BaPoint>& points, const std::vector<BaEdge>& observations,
                                  double cutoff_sq, const std::function<bool()>& should_abort = {});

    struct BaRelRotPrior {
        int pose_i = 0;                                          // previous KF
        int pose_j = 0;                                          // next KF
        Eigen::Matrix3d R_ji_meas = Eigen::Matrix3d::Identity(); // R_j * R_i^T
        double inv_var = 0.0;
        double huber_delta = 2.5; // Huber threshold in sigma units (<= 0 disables Huber)
    };

    struct BaPosPrior {
        int pose_idx = 0;
        Eigen::Vector3d center_prior = Eigen::Vector3d::Zero(); // desired camera center in map frame
        double inv_var = 0.0;                                   // 1 / sigma_map^2
        double huber_delta = 2.5;                               // Huber threshold in sigma units
    };

    struct BaAbsRotPrior {
        int pose_idx = 0;
        Eigen::Matrix3d R_cw_prior = Eigen::Matrix3d::Identity(); // desired world-to-camera rotation
        double inv_var = 0.0;                                     // 1 / sigma_rad^2
        double huber_delta = 2.5;                                 // Huber threshold in sigma units
    };

    // 1-DOF scalar baseline distance prior between two camera centers ||c_b - c_a|| = target_distance.
    // Locks monocular scale gauge cleanly without overconstraining relative rotation or direction.
    struct BaDistPrior {
        int pose_a = 0;
        int pose_b = 0;
        double target_distance = 0.0;
        double inv_var = 0.0;
    };

    // Velocity-eliminated 3-pose IMU preintegration factor in metric Z-up world coordinates.
    // Couples consecutive macro-intervals (a->b of dt_ab, b->c of dt_bc) without auxiliary velocity states:
    //   r = alpha_a*c_a + alpha_b*c_b + alpha_c*c_c
    //       + R_a^T*v_a + R_b^T*v_b + R_c^T*v_c - g_term   (m/s)
    // Enforces metric local scale, trajectory smoothness, and 2-DOF gravity roll/pitch simultaneously.
    struct BaImuTripletPrior {
        int pose_a = 0;
        int pose_b = 0;
        int pose_c = 0;
        double alpha_a = 0.0;                             //  1 / dt_ab
        double alpha_b = 0.0;                             // -(1/dt_ab + 1/dt_bc)
        double alpha_c = 0.0;                             //  1 / dt_bc
        Eigen::Vector3d v_a = Eigen::Vector3d::Zero();    // alpha_a * lever_rig - R_ri * (dv_ab - dp_ab/dt_ab)
        Eigen::Vector3d v_b = Eigen::Vector3d::Zero();    // alpha_b * lever_rig - R_ri * (dp_bc/dt_bc)
        Eigen::Vector3d v_c = Eigen::Vector3d::Zero();    // alpha_c * lever_rig
        Eigen::Vector3d g_term = Eigen::Vector3d::Zero(); // 0.5 * g_world * (dt_ab + dt_bc)
        double inv_var = 0.0;                             // 1 / sigma_mps^2
        double huber_delta = 2.5;                         // Huber threshold in sigma units
    };

    struct BaOptions {
        int max_iterations = 12;
        int second_pass_iterations = 6;
        double huber_delta_px = 2.447; // sqrt(5.991)
        double outlier_chi2 = 5.991;
        double budget_seconds = 0.0; // 0 = unbounded
        double initial_lambda = 1e-3;
        double relative_gain_tol = 1e-5; // Early-stop relative cost-gain threshold
        bool reject_outliers = true;
        bool optimize_mono_intrinsics = false;              // Jointly refine monocular (f, k1, k2[, cx, cy]) in Schur LM.
        unsigned optimize_mono_camera_index = 0;            // Single camera slot when optimize_mono_camera_indices is empty.
        std::vector<unsigned> optimize_mono_camera_indices; // Optional camera slots refined jointly in one Schur block.
        bool optimize_focal = true;                         // Refine focal length f when optimize_mono_intrinsics is enabled.
        bool optimize_principal_point = true;               // Refine (cx, cy) when optimize_mono_intrinsics is enabled.
        bool optimize_distortion = true;                    // Refine (k1, k2) when optimize_mono_intrinsics is enabled.
        bool quiet_logs = false;                            // Demote routine BA summaries to LOG_DEBUG (e.g., bootstrap).
    };

    struct BaStats {
        int iterations = 0;
        double initial_cost = 0.0;
        double final_cost = 0.0;
        double final_lambda = 1e-3;
        size_t outlier_edges = 0;
        size_t domain_guarded_steps = 0;
        int pcg_solves = 0;
        int ldlt_solves = 0;
        bool used_blocked_dense_llt = false;
        bool applied = false;
        bool budget_exhausted = false;
    };

    // Native Eigen Schur-Complement Levenberg-Marquardt Bundle Adjuster.
    // Uses dense LDLT for local BA (N_var <= 32) and Sparse SimplicialLDLT for global BA.
    // When options.optimize_mono_intrinsics is set and refined_camera != nullptr on a monocular
    // perspective camera, jointly optimizes (f, cx, cy, k1, k2) via exact block Schur complement.
    BaStats optimizeBundleAdjustment(
        const CameraModel& camera,
        std::vector<BaPose>& poses,
        std::vector<BaPoint>& points,
        std::vector<BaEdge>& edges,
        const std::vector<BaRelRotPrior>& rot_priors = {},
        const BaOptions& options = {},
        std::stop_token stop = {},
        CameraModel* refined_camera = nullptr,
        const std::vector<BaPosPrior>& pos_priors = {},
        const std::vector<BaAbsRotPrior>& abs_rot_priors = {},
        const std::vector<BaDistPrior>& dist_priors = {},
        const std::vector<BaImuTripletPrior>& imu_triplets = {});

    struct PoseGraphNode {
        uint32_t kf_id = 0;
        Sim3 S_cw; // world -> camera similarity transform
        bool fixed = false;
    };

    struct PoseGraphEdge {
        int idx_i = 0;
        int idx_j = 0;
        Sim3 S_ij_meas; // S_i * S_j^{-1}
        double weight = 1.0;
        double scale_weight = 1.0;
    };

    double poseGraphTranslationScale(const std::vector<PoseGraphEdge>& edges);

    bool optimizePoseGraphSim3(
        std::vector<PoseGraphNode>& nodes,
        const std::vector<PoseGraphEdge>& edges,
        bool fix_scale = false,
        int max_iterations = 20);

} // namespace lfs::slam::engine
