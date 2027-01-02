/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "engine/optimizer.hpp"
#include "cuda/ba_pcg_cuda.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <core/logger.hpp>
#include <limits>
#include <new>
#include <optional>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>
#include <unordered_map>

namespace lfs::slam::engine {

    namespace {
        constexpr int kIntrDim = 5;

        inline void huberLoss(double e2, double delta2, double& rho, double& weight) {
            if (e2 <= delta2) {
                rho = e2;
                weight = 1.0;
            } else {
                const double sq = std::sqrt(e2);
                const double d = std::sqrt(delta2);
                rho = 2.0 * d * sq - delta2;
                weight = d / sq;
            }
        }

        // Redescending Cauchy M-estimator: keeps quadratic behavior near zero while
        // suppressing high-residual outliers (which otherwise bias focal self-calibration
        // through Huber's non-decaying linear tail).
        inline void cauchyLoss(double e2, double delta2, double& rho, double& weight) {
            const double s = 1.0 + e2 / delta2;
            rho = delta2 * std::log(s);
            weight = 1.0 / s;
        }

        // Exact inverse of symmetric positive-definite 3x3 matrix.
        inline bool invertSym3x3(const Eigen::Matrix3d& A, Eigen::Matrix3d& A_inv) {
            const double a00 = A(0, 0), a01 = A(0, 1), a02 = A(0, 2);
            const double a11 = A(1, 1), a12 = A(1, 2), a22 = A(2, 2);
            const double c00 = a11 * a22 - a12 * a12;
            const double c01 = a02 * a12 - a01 * a22;
            const double c02 = a01 * a12 - a02 * a11;
            const double det = a00 * c00 + a01 * c01 + a02 * c02;
            const double tr = a00 + a11 + a22;
            const double det_min = std::max(1e-18, 1e-12 * tr * tr * tr);
            if (!std::isfinite(det) || !(tr > 0.0) || det <= det_min)
                return false;
            const double inv_det = 1.0 / det;
            A_inv(0, 0) = c00 * inv_det;
            A_inv(0, 1) = A_inv(1, 0) = c01 * inv_det;
            A_inv(0, 2) = A_inv(2, 0) = c02 * inv_det;
            A_inv(1, 1) = (a00 * a22 - a02 * a02) * inv_det;
            A_inv(1, 2) = A_inv(2, 1) = (a01 * a02 - a00 * a12) * inv_det;
            A_inv(2, 2) = (a00 * a11 - a01 * a01) * inv_det;
            return A_inv.allFinite();
        }

        // TBB-parallel right-looking blocked lower-triangular Cholesky factorization (A = L * L^T).
        // Reads and overwrites only the lower triangle of A; deterministic because each parallel
        // task updates a disjoint (rb, cb) lower-triangular tile with nested Eigen OpenMP disabled.
        bool blockedCholeskyFactorize(Eigen::MatrixXd& A) {
            const int n = static_cast<int>(A.rows());
            if (n <= 0 || A.cols() != n)
                return false;
            struct EigenSingleThreadGuard {
                int prev = Eigen::nbThreads();
                EigenSingleThreadGuard() { Eigen::setNbThreads(1); }
                ~EigenSingleThreadGuard() { Eigen::setNbThreads(prev); }
            } single_thread_guard;

            constexpr int kNb = 128;
            std::vector<std::pair<int, int>> tiles;
            for (int k = 0; k < n; k += kNb) {
                const int b = std::min(kNb, n - k);
                Eigen::LLT<Eigen::MatrixXd> diag_llt(A.block(k, k, b, b));
                if (diag_llt.info() != Eigen::Success)
                    return false;
                A.block(k, k, b, b).triangularView<Eigen::Lower>() = diag_llt.matrixL();
                const int next = k + b;
                const int rem = n - next;
                if (rem <= 0)
                    break;

                const int n_blks = (rem + kNb - 1) / kNb;
                const auto L11 = A.block(k, k, b, b).triangularView<Eigen::Lower>();
                tbb::parallel_for(tbb::blocked_range<int>(0, n_blks, 1), [&](const tbb::blocked_range<int>& r) {
                    for (int rb = r.begin(); rb < r.end(); ++rb) {
                        const int r0 = next + rb * kNb;
                        const int bh = std::min(kNb, n - r0);
                        Eigen::MatrixXd panel_t = A.block(r0, k, bh, b).transpose();
                        L11.solveInPlace(panel_t);
                        A.block(r0, k, bh, b) = panel_t.transpose();
                    }
                });

                tiles.clear();
                tiles.reserve(size_t(n_blks) * size_t(n_blks + 1) / 2);
                for (int cb = 0; cb < n_blks; ++cb) {
                    for (int rb = cb; rb < n_blks; ++rb)
                        tiles.emplace_back(rb, cb);
                }
                const auto L21 = A.block(next, k, rem, b);
                tbb::parallel_for(tbb::blocked_range<size_t>(0, tiles.size(), 1),
                                  [&](const tbb::blocked_range<size_t>& r) {
                                      for (size_t ti = r.begin(); ti < r.end(); ++ti) {
                                          const auto [rb, cb] = tiles[ti];
                                          const int r0 = next + rb * kNb;
                                          const int c0 = next + cb * kNb;
                                          const int bh = std::min(kNb, n - r0);
                                          const int bw = std::min(kNb, n - c0);
                                          if (rb == cb) {
                                              A.block(r0, r0, bh, bh)
                                                  .selfadjointView<Eigen::Lower>()
                                                  .rankUpdate(L21.middleRows(r0 - next, bh), -1.0);
                                          } else {
                                              A.block(r0, c0, bh, bw).noalias() -=
                                                  L21.middleRows(r0 - next, bh) *
                                                  L21.middleRows(c0 - next, bw).transpose();
                                          }
                                      }
                                  });
            }
            return true;
        }

        Eigen::Matrix<double, 7, 7> adjointSim3(const Sim3& S) {
            Eigen::Matrix<double, 7, 7> Ad = Eigen::Matrix<double, 7, 7>::Zero();
            Ad.block<3, 3>(0, 0) = S.R;
            Ad.block<3, 3>(3, 0) = skew(S.t) * S.R;
            Ad.block<3, 3>(3, 3) = S.s * S.R;
            Ad.block<3, 1>(3, 6) = -S.t;
            Ad(6, 6) = 1.0;
            return Ad;
        }
    } // namespace

    PoseOptResult optimizePoseOnly(
        const CameraModel& camera,
        const SE3& initial_pose_cw,
        std::vector<PoseOnlyObs>& observations,
        const std::optional<RotationPrior>& rot_prior,
        const int iterations_per_round,
        const std::optional<PositionPrior>& pos_prior) {
        PoseOptResult result;
        result.pose_cw = initial_pose_cw;
        if (observations.empty())
            return result;

        constexpr std::array<double, 2> kHuberDeltas = {3.5, 2.447};
        constexpr std::array<double, 2> kChi2Cutoffs = {9.210, PoseOnlyObs::kInlierChi2};

        SE3 pose = initial_pose_cw;
        const bool use_rot_prior = rot_prior && rot_prior->inv_var > 0.0 && rot_prior->R_cw_prior.allFinite();
        const bool use_pos_prior = pos_prior && pos_prior->inv_var > 0.0 && pos_prior->center_prior.allFinite();

        for (int round = 0; round < 2; ++round) {
            const double delta2 = kHuberDeltas[round] * kHuberDeltas[round];
            double lambda = 1e-3;

            auto eval_cost = [&](const SE3& T) {
                double cost = 0.0;
                for (const auto& obs : observations) {
                    if (obs.outlier)
                        continue;
                    const Eigen::Vector3d p_rig = T * obs.world;
                    Eigen::Vector2d uv;
                    if (!camera.projectRig(obs.sensor, p_rig, uv, false)) {
                        cost += 25.0 * delta2;
                        continue;
                    }
                    const double e2 = obs.inv_var * (uv - obs.pixel).squaredNorm();
                    double rho = 0.0, w = 1.0;
                    huberLoss(e2, delta2, rho, w);
                    cost += rho;
                }
                if (use_rot_prior) {
                    const Eigen::Vector3d r_rot = logSO3(T.R * rot_prior->R_cw_prior.transpose());
                    cost += rot_prior->inv_var * r_rot.squaredNorm();
                }
                if (use_pos_prior) {
                    const Eigen::Vector3d r_pos = T.center() - pos_prior->center_prior;
                    const double e2 = pos_prior->inv_var * r_pos.squaredNorm();
                    double rho = 0.0, w = 1.0;
                    huberLoss(e2, pos_prior->huber_delta * pos_prior->huber_delta, rho, w);
                    cost += rho;
                }
                return cost;
            };

            double current_cost = eval_cost(pose);
            for (int iter = 0; iter < iterations_per_round; ++iter) {
                Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
                Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
                size_t valid = 0;

                for (const auto& obs : observations) {
                    if (obs.outlier)
                        continue;
                    const Eigen::Vector3d p_rig = pose * obs.world;
                    Eigen::Vector2d uv;
                    Eigen::Matrix<double, 2, 3> J_proj;
                    if (!camera.projectRigWithJacobian(obs.sensor, p_rig, uv, J_proj, false))
                        continue;
                    const Eigen::Vector2d r = uv - obs.pixel;
                    const double e2 = obs.inv_var * r.squaredNorm();
                    double rho = 0.0, w = 1.0;
                    huberLoss(e2, delta2, rho, w);
                    const double wi = w * obs.inv_var;

                    Eigen::Matrix<double, 2, 6> J;
                    J.leftCols<3>() = -J_proj * skew(p_rig);
                    J.rightCols<3>() = J_proj;
                    H.noalias() += wi * (J.transpose() * J);
                    g.noalias() += wi * (J.transpose() * r);
                    ++valid;
                }
                if (valid < 4)
                    break;

                if (use_rot_prior) {
                    const Eigen::Vector3d r_rot = logSO3(pose.R * rot_prior->R_cw_prior.transpose());
                    const Eigen::Matrix3d J_r = Eigen::Matrix3d::Identity() - 0.5 * skew(r_rot);
                    H.topLeftCorner<3, 3>().noalias() += rot_prior->inv_var * (J_r.transpose() * J_r);
                    g.head<3>().noalias() += rot_prior->inv_var * (J_r.transpose() * r_rot);
                }
                if (use_pos_prior) {
                    const Eigen::Vector3d r_pos = pose.center() - pos_prior->center_prior;
                    const double e2 = pos_prior->inv_var * r_pos.squaredNorm();
                    double rho = 0.0, w = 1.0;
                    huberLoss(e2, pos_prior->huber_delta * pos_prior->huber_delta, rho, w);
                    const double wi = w * pos_prior->inv_var;
                    // Under T' = exp([w, v]) * T, C' = C - R^T * v => J = [0, -R^T], J^T J = I, J^T r = -R * r.
                    H.bottomRightCorner<3, 3>().diagonal().array() += wi;
                    g.tail<3>().noalias() -= wi * (pose.R * r_pos);
                }

                bool accepted = false;
                for (int trial = 0; trial < 6; ++trial) {
                    Eigen::Matrix<double, 6, 6> A = H;
                    for (int k = 0; k < 6; ++k)
                        A(k, k) += lambda * std::max(1e-4, H(k, k));
                    Eigen::LDLT<Eigen::Matrix<double, 6, 6>> ldlt(A);
                    if (ldlt.info() != Eigen::Success) {
                        lambda *= 4.0;
                        continue;
                    }
                    const Eigen::Matrix<double, 6, 1> dx = ldlt.solve(-g);
                    if (!dx.allFinite()) {
                        lambda *= 4.0;
                        continue;
                    }
                    const SE3 cand = expSE3(dx) * pose;
                    const double cand_cost = eval_cost(cand);
                    if (std::isfinite(cand_cost) && cand_cost <= current_cost) {
                        pose = cand;
                        const double step_norm = dx.norm();
                        current_cost = cand_cost;
                        lambda = std::max(1e-8, lambda * 0.35);
                        accepted = true;
                        if (step_norm < 1e-6)
                            iter = iterations_per_round;
                        break;
                    }
                    lambda = std::min(1e7, lambda * 4.0);
                }
                if (!accepted)
                    break;
            }

            // Update outlier mask after each round (re-admit previously rejected points if they now fit).
            const double chi2_cut = kChi2Cutoffs[round];
            size_t inlier_count = 0;
            for (auto& obs : observations) {
                const Eigen::Vector3d p_rig = pose * obs.world;
                Eigen::Vector2d uv;
                if (camera.projectRig(obs.sensor, p_rig, uv, true)) {
                    const double e2 = obs.inv_var * (uv - obs.pixel).squaredNorm();
                    obs.outlier = !(e2 < chi2_cut);
                } else {
                    obs.outlier = true;
                }
                if (!obs.outlier)
                    ++inlier_count;
            }
            if (inlier_count < 6)
                break;
        }

        double err_sq_sum = 0.0;
        size_t inliers = 0;
        for (const auto& obs : observations) {
            if (obs.outlier)
                continue;
            const Eigen::Vector3d p_rig = pose * obs.world;
            Eigen::Vector2d uv;
            if (camera.projectRig(obs.sensor, p_rig, uv, true)) {
                err_sq_sum += (uv - obs.pixel).squaredNorm();
                ++inliers;
            }
        }
        result.pose_cw = pose;
        result.inliers = inliers;
        result.rmse_px = inliers > 0 ? std::sqrt(err_sq_sum / double(inliers)) : 0.0;
        return result;
    }

    size_t optimizeSim3Bidirectional(
        const CameraModel& camera,
        const SE3& T_a_cw,
        const SE3& T_b_cw,
        Sim3& S_a_from_b,
        const std::vector<Sim3Observation>& observations,
        std::vector<uint8_t>& inliers,
        const bool fix_scale,
        const double threshold_px,
        const int max_iterations) {
        const size_t n = observations.size();
        if (n < 6 || inliers.size() != n)
            return 0;

        std::vector<Eigen::Vector3d> pa_cam(n), pb_cam(n);
        for (size_t i = 0; i < n; ++i) {
            pa_cam[i] = T_a_cw * observations[i].point_a;
            pb_cam[i] = T_b_cw * observations[i].point_b;
        }

        const int dof = fix_scale ? 6 : 7;
        const double delta2 = threshold_px * threshold_px;
        double lambda = 1e-3;

        auto eval_cost = [&](const Sim3& S) {
            const Sim3 S_inv = S.inverse();
            double cost = 0.0;
            for (size_t i = 0; i < n; ++i) {
                if (!inliers[i])
                    continue;
                Eigen::Vector2d uva, uvb;
                if (camera.projectRig(observations[i].sensor_a, S * pb_cam[i], uva, false)) {
                    double rho = 0.0, w = 1.0;
                    huberLoss((uva - observations[i].pixel_a).squaredNorm(), delta2, rho, w);
                    cost += rho;
                } else {
                    cost += 25.0 * delta2;
                }
                if (camera.projectRig(observations[i].sensor_b, S_inv * pa_cam[i], uvb, false)) {
                    double rho = 0.0, w = 1.0;
                    huberLoss((uvb - observations[i].pixel_b).squaredNorm(), delta2, rho, w);
                    cost += rho;
                } else {
                    cost += 25.0 * delta2;
                }
            }
            return cost;
        };

        double cur_cost = eval_cost(S_a_from_b);
        for (int iter = 0; iter < max_iterations; ++iter) {
            const Sim3 S_inv = S_a_from_b.inverse();
            Eigen::MatrixXd H = Eigen::MatrixXd::Zero(dof, dof);
            Eigen::VectorXd g = Eigen::VectorXd::Zero(dof);

            for (size_t i = 0; i < n; ++i) {
                if (!inliers[i])
                    continue;
                // Forward residual: proj_a(S * pb_cam) - pixel_a
                // Under S -> expSim3(d) * S: p' = S*pb -> p' - [p']_x d_w + d_v + p' * d_s
                {
                    const Eigen::Vector3d p = S_a_from_b * pb_cam[i];
                    Eigen::Vector2d uv;
                    Eigen::Matrix<double, 2, 3> Jp;
                    if (camera.projectRigWithJacobian(observations[i].sensor_a, p, uv, Jp, false)) {
                        const Eigen::Vector2d r = uv - observations[i].pixel_a;
                        double rho = 0.0, w = 1.0;
                        huberLoss(r.squaredNorm(), delta2, rho, w);
                        Eigen::MatrixXd J(2, dof);
                        J.block<2, 3>(0, 0) = -Jp * skew(p);
                        J.block<2, 3>(0, 3) = Jp;
                        if (!fix_scale)
                            J.col(6) = Jp * p;
                        H.noalias() += w * (J.transpose() * J);
                        g.noalias() += w * (J.transpose() * r);
                    }
                }
                // Reverse residual: proj_b(S^{-1} * pa_cam) - pixel_b
                // Under S -> expSim3(d) * S: S^{-1} -> S^{-1} * expSim3(-d)
                // q = S^{-1} * pa; dq = -(1/s)*R^T * (- [pa]_x d_w + d_v + pa * d_s)
                {
                    const Eigen::Vector3d q = S_inv * pa_cam[i];
                    Eigen::Vector2d uv;
                    Eigen::Matrix<double, 2, 3> Jp;
                    if (camera.projectRigWithJacobian(observations[i].sensor_b, q, uv, Jp, false)) {
                        const Eigen::Vector2d r = uv - observations[i].pixel_b;
                        double rho = 0.0, w = 1.0;
                        huberLoss(r.squaredNorm(), delta2, rho, w);
                        const Eigen::Matrix<double, 2, 3> Jq = -(Jp * (S_inv.s * S_inv.R));
                        Eigen::MatrixXd J(2, dof);
                        J.block<2, 3>(0, 0) = -Jq * skew(pa_cam[i]);
                        J.block<2, 3>(0, 3) = Jq;
                        if (!fix_scale)
                            J.col(6) = Jq * pa_cam[i];
                        H.noalias() += w * (J.transpose() * J);
                        g.noalias() += w * (J.transpose() * r);
                    }
                }
            }

            bool accepted = false;
            for (int trial = 0; trial < 6; ++trial) {
                Eigen::MatrixXd A = H;
                for (int k = 0; k < dof; ++k)
                    A(k, k) += lambda * std::max(1e-4, H(k, k));
                Eigen::LDLT<Eigen::MatrixXd> ldlt(A);
                if (ldlt.info() != Eigen::Success) {
                    lambda *= 4.0;
                    continue;
                }
                const Eigen::VectorXd dx = ldlt.solve(-g);
                if (!dx.allFinite()) {
                    lambda *= 4.0;
                    continue;
                }
                Eigen::Matrix<double, 7, 1> xi = Eigen::Matrix<double, 7, 1>::Zero();
                xi.head(dof) = dx;
                Sim3 cand = expSim3(xi) * S_a_from_b;
                if (fix_scale)
                    cand.s = 1.0;
                const double cand_cost = eval_cost(cand);
                if (std::isfinite(cand_cost) && cand_cost <= cur_cost) {
                    S_a_from_b = cand;
                    cur_cost = cand_cost;
                    lambda = std::max(1e-8, lambda * 0.35);
                    accepted = true;
                    if (dx.norm() < 1e-6)
                        iter = max_iterations;
                    break;
                }
                lambda = std::min(1e7, lambda * 4.0);
            }
            if (!accepted)
                break;
        }

        // Reclassify inliers
        const Sim3 S_inv = S_a_from_b.inverse();
        const double thresh2 = threshold_px * threshold_px;
        size_t count = 0;
        for (size_t i = 0; i < n; ++i) {
            Eigen::Vector2d uva, uvb;
            const bool ok_a = camera.projectRig(observations[i].sensor_a, S_a_from_b * pb_cam[i], uva, true);
            const bool ok_b = camera.projectRig(observations[i].sensor_b, S_inv * pa_cam[i], uvb, true);
            inliers[i] = (ok_a && ok_b &&
                          (uva - observations[i].pixel_a).squaredNorm() < thresh2 &&
                          (uvb - observations[i].pixel_b).squaredNorm() < thresh2)
                             ? uint8_t(1)
                             : uint8_t(0);
            if (inliers[i])
                ++count;
        }
        return count;
    }

    double frozenReprojectionCost(const CameraModel& camera, const std::vector<BaPose>& poses,
                                  const std::vector<BaPoint>& points, const std::vector<BaEdge>& observations,
                                  double cutoff_sq, const std::function<bool()>& should_abort) {
        // Compare hypotheses on exactly the original support. A failed projection
        // incurs the saturated loss, never an improvement by dropping an edge.
        double sum = 0.0;
        for (size_t ei = 0; ei < observations.size(); ++ei) {
            if (should_abort && (ei & 1023u) == 0 && should_abort())
                return std::numeric_limits<double>::quiet_NaN();
            const auto& e = observations[ei];
            if (e.outlier)
                continue;
            Eigen::Vector2d pixel;
            const auto p = poses.at(e.pose_idx).pose_cw * points.at(e.point_idx).pos;
            double cost = cutoff_sq;
            if (camera.projectRig(e.sensor, p, pixel, false) && pixel.allFinite())
                cost = std::min(cutoff_sq, e.inv_var * (pixel - e.pixel).squaredNorm());
            sum += cost;
        }
        return sum;
    }

    BaStats optimizeBundleAdjustment(
        const CameraModel& camera,
        std::vector<BaPose>& poses,
        std::vector<BaPoint>& points,
        std::vector<BaEdge>& edges,
        const std::vector<BaRelRotPrior>& rot_priors,
        const BaOptions& options,
        std::stop_token stop,
        CameraModel* refined_camera,
        const std::vector<BaPosPrior>& pos_priors,
        const std::vector<BaAbsRotPrior>& abs_rot_priors,
        const std::vector<BaDistPrior>& dist_priors,
        const std::vector<BaImuTripletPrior>& imu_triplets) {
        BaStats stats;
        const auto start_time = std::chrono::steady_clock::now();
        const auto over_budget = [&] {
            if (stop.stop_requested())
                return true;
            if (options.budget_seconds <= 0.0)
                return false;
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count() >=
                   options.budget_seconds;
        };

        std::vector<int> pose_to_var(poses.size(), -1);
        int n_var = 0;
        for (size_t i = 0; i < poses.size(); ++i) {
            if (!poses[i].fixed)
                pose_to_var[i] = n_var++;
        }
        if (n_var == 0 || points.empty() || edges.empty())
            return stats;

        // Joint monocular intrinsics (f, cx, cy, k1, k2) optimization via exact Schur block
        // (supports both pinhole/radial-tangential and monocular OPENCV_FISHEYE, including one or
        // more camera slots refined simultaneously inside a heterogeneous multi-camera monocular map).
        struct MonoIntrSpec {
            unsigned cam_idx = 0;
            Calibration::Model init_model = Calibration::Model::Pinhole;
            bool is_fisheye = false;
            bool opt_focal = true;
            bool opt_pp = false;
            bool opt_dist = false;
            bool nominal_embedded_fisheye = false;
            double f0 = 500.0;
            double fx_scale0 = 1.0;
            double fy_scale0 = 1.0;
            double cx0 = 0.0;
            double cy0 = 0.0;
            double k1_0 = 0.0;
            double k2_0 = 0.0;
            double nominal_check_max_theta = 1.35;
            Eigen::Matrix<double, kIntrDim, 1> prior_w = Eigen::Matrix<double, kIntrDim, 1>::Ones();
        };

        std::vector<MonoIntrSpec> opt_specs;
        const size_t intr_sensor_slots =
            !camera.isRig() ? camera.monoCameraCount() : (camera.isHybrid() ? size_t(camera.sensorCount()) : size_t(0));
        std::vector<int8_t> sensor_to_intr_slot(intr_sensor_slots, int8_t(-1));
        if (options.optimize_mono_intrinsics && refined_camera != nullptr &&
            (!camera.isRig() || camera.isHybrid()) && camera.monoCameraCount() > 0 &&
            poses.size() >= 6 && points.size() >= 40) {
            constexpr size_t kMaxJointOptMonoCams = 16;
            const bool explicit_multi = !options.optimize_mono_camera_indices.empty();
            std::vector<unsigned> req_cams;
            if (explicit_multi) {
                req_cams = options.optimize_mono_camera_indices;
            } else {
                req_cams.push_back(options.optimize_mono_camera_index);
            }

            const size_t n_mono = camera.monoCameraCount();
            std::vector<size_t> cam_pose_counts(n_mono, 0);
            std::vector<size_t> cam_point_counts(n_mono, 0);
            if (!camera.isHybrid() && n_mono == 1) {
                cam_pose_counts[0] = poses.size();
                cam_point_counts[0] = points.size();
            } else {
                std::vector<uint8_t> pose_seen(n_mono * poses.size(), 0);
                std::vector<uint8_t> point_seen(n_mono * points.size(), 0);
                for (const auto& e : edges) {
                    if (e.outlier || !camera.isMonoSensor(e.sensor))
                        continue;
                    const size_t s = camera.monoSlotForSensor(e.sensor);
                    if (s >= n_mono)
                        continue;
                    if (e.pose_idx >= 0 && size_t(e.pose_idx) < poses.size()) {
                        uint8_t& flag = pose_seen[s * poses.size() + size_t(e.pose_idx)];
                        if (!flag) {
                            flag = 1;
                            ++cam_pose_counts[s];
                        }
                    }
                    if (e.point_idx >= 0 && size_t(e.point_idx) < points.size()) {
                        uint8_t& flag = point_seen[s * points.size() + size_t(e.point_idx)];
                        if (!flag) {
                            flag = 1;
                            ++cam_point_counts[s];
                        }
                    }
                }
            }

            for (const unsigned cam_idx : req_cams) {
                if (opt_specs.size() >= kMaxJointOptMonoCams)
                    break;
                if (cam_idx >= n_mono)
                    continue;
                const unsigned sensor_idx = camera.isHybrid() ? camera.sensorForMonoSlot(cam_idx) : cam_idx;
                if (sensor_idx >= sensor_to_intr_slot.size() || sensor_to_intr_slot[sensor_idx] >= 0)
                    continue;
                if (cam_pose_counts[cam_idx] < 6 || cam_point_counts[cam_idx] < 40)
                    continue;

                const Calibration& cal0 = camera.monoCalibration(cam_idx);
                const bool auto_pinhole_cal = cal0.source.starts_with("Automatic pinhole");
                const bool auto_fisheye_cal = cal0.isAutoCircularFisheye();
                const bool nominal_embedded_fisheye =
                    !auto_pinhole_cal && !auto_fisheye_cal && cal0.isNominalEmbeddedFisheye();
                const Calibration& prior_cal =
                    nominal_embedded_fisheye ? camera.monoInitialCalibration(cam_idx) : cal0;

                MonoIntrSpec spec;
                spec.cam_idx = cam_idx;
                spec.init_model = cal0.model;
                spec.is_fisheye = cal0.model == Calibration::Model::Fisheye;
                spec.nominal_embedded_fisheye = nominal_embedded_fisheye;
                spec.opt_focal = options.optimize_focal;
                spec.opt_pp = options.optimize_principal_point &&
                              (!explicit_multi ||
                               (nominal_embedded_fisheye
                                    ? (cam_pose_counts[cam_idx] >= 10 && cam_point_counts[cam_idx] >= 80)
                                    : (cam_pose_counts[cam_idx] >= 15 && cam_point_counts[cam_idx] >= 500)));
                spec.opt_dist = options.optimize_distortion;

                const double fx0 = std::max(50.0, prior_cal.fx);
                const double fy0 = std::max(50.0, prior_cal.fy);
                spec.f0 = 0.5 * (fx0 + fy0);
                spec.fx_scale0 = fx0 / spec.f0;
                spec.fy_scale0 = fy0 / spec.f0;
                spec.cx0 = auto_pinhole_cal
                               ? 0.5 * double(prior_cal.width)
                               : ((auto_fisheye_cal && prior_cal.detected_cx >= 0.0) ? prior_cal.detected_cx
                                                                                     : prior_cal.cx);
                spec.cy0 = auto_pinhole_cal
                               ? 0.5 * double(prior_cal.height)
                               : ((auto_fisheye_cal && prior_cal.detected_cy >= 0.0) ? prior_cal.detected_cy
                                                                                     : prior_cal.cy);
                spec.k1_0 = (auto_pinhole_cal || auto_fisheye_cal) ? 0.0 : prior_cal.k[0];
                spec.k2_0 = (auto_pinhole_cal || auto_fisheye_cal) ? 0.0 : prior_cal.k[1];
                const double img_dim0 = std::max(100.0, double(std::max(prior_cal.width, prior_cal.height)));
                const double sigma_f = nominal_embedded_fisheye ? (0.03 * spec.f0) : (0.60 * spec.f0);
                const double sigma_c = nominal_embedded_fisheye ? (0.02 * img_dim0) : (0.03 * img_dim0);
                const double sigma_k1 = nominal_embedded_fisheye ? 0.03 : (spec.is_fisheye ? 0.25 : 0.40);
                const double sigma_k2 = nominal_embedded_fisheye ? 0.02 : (spec.is_fisheye ? 0.12 : 0.30);
                spec.prior_w << (spec.opt_focal ? 1.0 / (sigma_f * sigma_f) : 1.0),
                    spec.opt_pp ? 1.0 / (sigma_c * sigma_c) : 1.0,
                    spec.opt_pp ? 1.0 / (sigma_c * sigma_c) : 1.0,
                    spec.opt_dist ? 1.0 / (sigma_k1 * sigma_k1) : 1.0,
                    spec.opt_dist ? 1.0 / (sigma_k2 * sigma_k2) : 1.0;

                if (spec.is_fisheye && !cal0.supportsWideHemisphere()) {
                    double max_corner_theta = 0.0;
                    const std::array<glm::dvec2, 4> corners = {
                        glm::dvec2(0.0, 0.0),
                        glm::dvec2(double(std::max(0, cal0.width - 1)), 0.0),
                        glm::dvec2(0.0, double(std::max(0, cal0.height - 1))),
                        glm::dvec2(double(std::max(0, cal0.width - 1)), double(std::max(0, cal0.height - 1))),
                    };
                    for (const auto& pt : corners) {
                        if (const auto ray = cal0.bearing(pt)) {
                            const double th = std::acos(std::clamp(double(ray->z), -1.0, 1.0));
                            if (std::isfinite(th))
                                max_corner_theta = std::max(max_corner_theta, th);
                        }
                    }
                    const double init_limit = camera.monotonicLimitForSensor(sensor_idx);
                    const double target_theta = max_corner_theta > 0.1 ? (max_corner_theta + 0.04) : 1.35;
                    spec.nominal_check_max_theta = std::clamp(std::min(target_theta, 0.94 * init_limit), 0.5, 1.50);
                }

                sensor_to_intr_slot[sensor_idx] = static_cast<int8_t>(opt_specs.size());
                opt_specs.push_back(spec);
            }
        }
        const bool opt_mono = !opt_specs.empty();
        const int intr_dim = int(opt_specs.size()) * kIntrDim;
        CameraModel active_cam = camera;

        auto intr_delta_from_init = [&](const CameraModel& cam, const MonoIntrSpec& spec) -> Eigen::Matrix<double, kIntrDim, 1> {
            const auto& c = cam.monoCalibration(spec.cam_idx);
            Eigen::Matrix<double, kIntrDim, 1> d;
            d << (spec.opt_focal ? (0.5 * (c.fx + c.fy) - spec.f0) : 0.0), spec.opt_pp ? (c.cx - spec.cx0) : 0.0,
                spec.opt_pp ? (c.cy - spec.cy0) : 0.0, spec.opt_dist ? (c.k[0] - spec.k1_0) : 0.0,
                spec.opt_dist ? (c.k[1] - spec.k2_0) : 0.0;
            return d;
        };

        auto apply_intrinsics_step = [&](const CameraModel& base, const Eigen::VectorXd& di_all) -> CameraModel {
            CameraModel next = base;
            for (size_t slot = 0; slot < opt_specs.size(); ++slot) {
                const auto& spec = opt_specs[slot];
                const auto di = di_all.segment<kIntrDim>(kIntrDim * int(slot));
                Calibration c = base.monoCalibration(spec.cam_idx);
                const double f_min = spec.nominal_embedded_fisheye ? (0.94 * spec.f0)
                                                                   : (spec.is_fisheye ? 0.35 * spec.f0 : 0.32 * spec.f0);
                const double f_max = spec.nominal_embedded_fisheye ? (1.06 * spec.f0)
                                                                   : (spec.is_fisheye ? 3.0 * spec.f0 : 2.5 * spec.f0);
                const double f_new = spec.opt_focal
                                         ? std::clamp(0.5 * (c.fx + c.fy) + di[0], f_min, f_max)
                                         : 0.5 * (c.fx + c.fy);
                const double pp_frac = spec.nominal_embedded_fisheye ? 0.03 : 0.10;
                const double cx_new =
                    spec.opt_pp
                        ? std::clamp(c.cx + di[1], spec.cx0 - pp_frac * double(c.width),
                                     spec.cx0 + pp_frac * double(c.width))
                        : c.cx;
                const double cy_new =
                    spec.opt_pp
                        ? std::clamp(c.cy + di[2], spec.cy0 - pp_frac * double(c.height),
                                     spec.cy0 + pp_frac * double(c.height))
                        : c.cy;
                const double k1_lo = spec.nominal_embedded_fisheye ? (spec.k1_0 - 0.06) : -(spec.is_fisheye ? 0.5 : 0.8);
                const double k1_hi = spec.nominal_embedded_fisheye ? (spec.k1_0 + 0.06) : (spec.is_fisheye ? 0.5 : 0.8);
                const double k2_lo = spec.nominal_embedded_fisheye ? (spec.k2_0 - 0.04) : -(spec.is_fisheye ? 0.35 : 0.8);
                const double k2_hi = spec.nominal_embedded_fisheye ? (spec.k2_0 + 0.04) : (spec.is_fisheye ? 0.35 : 0.8);
                double k1_new = spec.opt_dist ? std::clamp(c.k[0] + di[3], k1_lo, k1_hi) : c.k[0];
                double k2_new = spec.opt_dist ? std::clamp(c.k[1] + di[4], k2_lo, k2_hi) : c.k[1];
                if (spec.is_fisheye && spec.opt_dist) {
                    const double max_r_px = 0.55 * double(std::min(c.width, c.height));
                    const double check_max_theta =
                        c.supportsWideHemisphere()
                            ? std::clamp(max_r_px / std::max(50.0, f_new), 1.65, 1.85)
                            : spec.nominal_check_max_theta;
                    auto is_fisheye_monotonic = [&](double k1, double k2) -> bool {
                        constexpr int kCheckSteps = 37;
                        for (int s = 1; s <= kCheckSteps; ++s) {
                            const double th = check_max_theta * double(s) / double(kCheckSteps);
                            const double th2 = th * th;
                            const double th4 = th2 * th2;
                            const double th6 = th4 * th2;
                            const double th8 = th4 * th4;
                            const double dtd = 1.0 + 3.0 * k1 * th2 + 5.0 * k2 * th4 +
                                               7.0 * c.k[2] * th6 + 9.0 * c.k[3] * th8;
                            if (!std::isfinite(dtd) || dtd <= 0.08)
                                return false;
                        }
                        return true;
                    };
                    if (!is_fisheye_monotonic(k1_new, k2_new)) {
                        double dk1 = k1_new - c.k[0];
                        double dk2 = k2_new - c.k[1];
                        bool ok = false;
                        for (int damp = 0; damp < 8; ++damp) {
                            dk1 *= 0.5;
                            dk2 *= 0.5;
                            if (is_fisheye_monotonic(c.k[0] + dk1, c.k[1] + dk2)) {
                                k1_new = c.k[0] + dk1;
                                k2_new = c.k[1] + dk2;
                                ok = true;
                                break;
                            }
                        }
                        if (!ok) {
                            k1_new = c.k[0];
                            k2_new = c.k[1];
                        }
                    }
                }
                c.fx = f_new * spec.fx_scale0;
                c.fy = f_new * spec.fy_scale0;
                c.cx = cx_new;
                c.cy = cy_new;
                c.k[0] = k1_new;
                c.k[1] = k2_new;
                if (!spec.is_fisheye &&
                    (std::abs(k1_new) > 1e-9 || std::abs(k2_new) > 1e-9 || std::abs(c.k[2]) > 1e-9 ||
                     std::abs(c.p1) > 1e-9 || std::abs(c.p2) > 1e-9)) {
                    c.model = Calibration::Model::RadialTangential;
                }
                next.setMonoCalibration(c, spec.cam_idx);
            }
            return next;
        };

        auto mono_intrinsics_jacobian = [](const CameraModel& cam, const MonoIntrSpec& spec,
                                           const Eigen::Vector3d& p_rig,
                                           Eigen::Matrix<double, 2, kIntrDim>& J_i) -> bool {
            const auto& c = cam.monoCalibration(spec.cam_idx);
            if (c.model == Calibration::Model::Fisheye) {
                const double x = p_rig.x();
                const double y = p_rig.y();
                const double z = p_rig.z();
                const double r_xy2 = x * x + y * y;
                const double norm2 = r_xy2 + z * z;
                if (!std::isfinite(norm2) || !(norm2 > 1e-12))
                    return false;
                if (!c.supportsWideHemisphere() && z <= 1e-6)
                    return false;
                const double r_xy = std::sqrt(r_xy2);
                const double theta = std::atan2(r_xy, z);
                if (!std::isfinite(theta) || theta > cam.monotonicLimitForSensor(spec.cam_idx))
                    return false;
                if (r_xy <= 1e-8 * std::sqrt(norm2)) {
                    if (!(z > 1e-8))
                        return false;
                    const double a = x / z;
                    const double b = y / z;
                    J_i(0, 0) = spec.opt_focal ? (spec.fx_scale0 * a) : 0.0;
                    J_i(0, 1) = spec.opt_pp ? 1.0 : 0.0;
                    J_i(0, 2) = 0.0;
                    J_i(0, 3) = 0.0;
                    J_i(0, 4) = 0.0;
                    J_i(1, 0) = spec.opt_focal ? (spec.fy_scale0 * b) : 0.0;
                    J_i(1, 1) = 0.0;
                    J_i(1, 2) = spec.opt_pp ? 1.0 : 0.0;
                    J_i(1, 3) = 0.0;
                    J_i(1, 4) = 0.0;
                    return J_i.allFinite();
                }
                const double th2 = theta * theta;
                const double th4 = th2 * th2;
                const double th6 = th4 * th2;
                const double th8 = th4 * th4;
                const double td = theta * (1.0 + c.k[0] * th2 + c.k[1] * th4 + c.k[2] * th6 + c.k[3] * th8);
                const double ux = x / r_xy;
                const double uy = y / r_xy;
                const double dx = td * ux;
                const double dy = td * uy;
                const double th3 = theta * th2;
                const double th5 = theta * th4;
                J_i(0, 0) = spec.opt_focal ? (spec.fx_scale0 * dx) : 0.0;
                J_i(0, 1) = spec.opt_pp ? 1.0 : 0.0;
                J_i(0, 2) = 0.0;
                J_i(0, 3) = spec.opt_dist ? (c.fx * ux * th3) : 0.0;
                J_i(0, 4) = spec.opt_dist ? (c.fx * ux * th5) : 0.0;
                J_i(1, 0) = spec.opt_focal ? (spec.fy_scale0 * dy) : 0.0;
                J_i(1, 1) = 0.0;
                J_i(1, 2) = spec.opt_pp ? 1.0 : 0.0;
                J_i(1, 3) = spec.opt_dist ? (c.fy * uy * th3) : 0.0;
                J_i(1, 4) = spec.opt_dist ? (c.fy * uy * th5) : 0.0;
                return J_i.allFinite();
            }
            if (p_rig.z() <= 1e-6)
                return false;
            const double inv_z = 1.0 / p_rig.z();
            const double a = p_rig.x() * inv_z;
            const double b = p_rig.y() * inv_z;
            const double r2 = a * a + b * b;
            if (r2 > 16.0)
                return false;
            const double r4 = r2 * r2;
            const double radial = 1.0 + r2 * (c.k[0] + r2 * (c.k[1] + r2 * c.k[2]));
            const double dx = a * radial + 2.0 * c.p1 * a * b + c.p2 * (r2 + 2.0 * a * a);
            const double dy = b * radial + c.p1 * (r2 + 2.0 * b * b) + 2.0 * c.p2 * a * b;
            J_i(0, 0) = spec.opt_focal ? (spec.fx_scale0 * dx) : 0.0;
            J_i(0, 1) = spec.opt_pp ? 1.0 : 0.0;
            J_i(0, 2) = 0.0;
            J_i(0, 3) = spec.opt_dist ? (c.fx * a * r2) : 0.0;
            J_i(0, 4) = spec.opt_dist ? (c.fx * a * r4) : 0.0;
            J_i(1, 0) = spec.opt_focal ? (spec.fy_scale0 * dy) : 0.0;
            J_i(1, 1) = 0.0;
            J_i(1, 2) = spec.opt_pp ? 1.0 : 0.0;
            J_i(1, 3) = spec.opt_dist ? (c.fy * b * r2) : 0.0;
            J_i(1, 4) = spec.opt_dist ? (c.fy * b * r4) : 0.0;
            return J_i.allFinite();
        };

        // Scale-adaptive minimum valid depth (1e-3 of median landmark depth, clamped to [1e-5, 0.05])
        // used to reject optical-center-collapsed edges when reject_outliers is enabled and to keep
        // back-substituted point steps inside the valid projection domain.
        constexpr double kBacksubDampAlpha = 0.25;
        double min_valid_depth = 1e-5;
        {
            const size_t max_samples = std::min<size_t>(4096, edges.size());
            const size_t stride = std::max<size_t>(1, edges.size() / std::max<size_t>(1, max_samples));
            std::vector<double> dsamples;
            dsamples.reserve((edges.size() + stride - 1) / stride);
            for (size_t ei = 0; ei < edges.size(); ei += stride) {
                const auto& e = edges[ei];
                if (e.outlier || e.point_idx < 0 || size_t(e.point_idx) >= points.size() ||
                    points[e.point_idx].outlier || e.pose_idx < 0 || size_t(e.pose_idx) >= poses.size() ||
                    !camera.usesSensor(e.sensor))
                    continue;
                const Eigen::Vector3d p_rig = poses[e.pose_idx].pose_cw * points[e.point_idx].pos;
                const Eigen::Vector3d p_s =
                    camera.isRig() ? (camera.R_sr(e.sensor) * p_rig + camera.t_sr(e.sensor)) : p_rig;
                const bool sensor_neg_z = camera.isDualFisheyeSensor(e.sensor) || camera.supportsWideHemisphere(e.sensor);
                const bool use_norm = sensor_neg_z || camera.isFisheye(e.sensor);
                const double d = use_norm ? p_s.norm() : p_s.z();
                if (std::isfinite(d) && d > 1e-6 && (sensor_neg_z || p_s.z() > 1e-6))
                    dsamples.push_back(d);
            }
            if (!dsamples.empty()) {
                const size_t mid = dsamples.size() / 2;
                std::nth_element(dsamples.begin(), dsamples.begin() + mid, dsamples.end());
                min_valid_depth = std::clamp(1e-3 * dsamples[mid], 1e-5, 0.05);
            }
        }
        auto is_depth_collapsed = [min_valid_depth](
                                      const CameraModel& cam, unsigned sensor, const Eigen::Vector3d& p_rig) -> bool {
            if (!cam.usesSensor(sensor))
                return true;
            const Eigen::Vector3d p_s =
                cam.isRig() ? (cam.R_sr(sensor) * p_rig + cam.t_sr(sensor)) : p_rig;
            if (!p_s.allFinite())
                return true;
            if (cam.isDualFisheyeSensor(sensor) || cam.supportsWideHemisphere(sensor))
                return !(p_s.norm() > min_valid_depth);
            if (cam.isFisheye(sensor))
                return !(p_s.z() > 1e-6 && p_s.norm() > min_valid_depth);
            return !(p_s.z() > min_valid_depth);
        };

        size_t pre_collapsed_outliers = 0;
        if (options.reject_outliers) {
            for (auto& e : edges) {
                if (e.outlier || e.point_idx < 0 || size_t(e.point_idx) >= points.size() ||
                    points[e.point_idx].outlier || e.pose_idx < 0 || size_t(e.pose_idx) >= poses.size() ||
                    !camera.usesSensor(e.sensor))
                    continue;
                const Eigen::Vector3d p_rig = poses[e.pose_idx].pose_cw * points[e.point_idx].pos;
                if (is_depth_collapsed(active_cam, e.sensor, p_rig)) {
                    e.outlier = true;
                    ++pre_collapsed_outliers;
                }
            }
            stats.outlier_edges = pre_collapsed_outliers;
        }

        // Build per-point and per-variable-camera adjacency lists of edge indices once.
        std::vector<std::vector<size_t>> point_edges(points.size());
        std::vector<std::vector<size_t>> cam_edges(n_var);
        for (size_t ei = 0; ei < edges.size(); ++ei) {
            const auto& e = edges[ei];
            if (e.point_idx >= 0 && size_t(e.point_idx) < points.size()) {
                point_edges[e.point_idx].push_back(ei);
                const int vc = (e.pose_idx >= 0 && size_t(e.pose_idx) < pose_to_var.size())
                                   ? pose_to_var[e.pose_idx]
                                   : -1;
                if (vc >= 0)
                    cam_edges[vc].push_back(ei);
            }
        }

        const double delta2 = options.huber_delta_px * options.huber_delta_px;
        const bool use_dense = (n_var <= 40);
        const int cam_dim = 6 * n_var;
        // During pass 1 of monocular intrinsics self-calibration, use redescending Cauchy loss
        // so high-residual outliers created under an inaccurate initial focal length do not bias f;
        // switch to Huber after outlier rejection for exact unit-weight Gaussian MLE polish on inliers.
        bool use_cauchy = opt_mono;

        auto eval_total_cost = [&](const std::vector<BaPose>& P, const std::vector<BaPoint>& X,
                                   const CameraModel& cam) {
            auto edge_cost_range = [&](size_t begin, size_t end) {
                double sum = 0.0;
                for (size_t ei = begin; ei < end; ++ei) {
                    const auto& e = edges[ei];
                    if (e.outlier || X[e.point_idx].outlier)
                        continue;
                    const Eigen::Vector3d p_rig = P[e.pose_idx].pose_cw * X[e.point_idx].pos;
                    Eigen::Vector2d uv;
                    if (!cam.projectRig(e.sensor, p_rig, uv, false)) {
                        // Penalize out-of-domain projections strongly enough to keep points in front of the
                        // camera without letting a single boundary crossing dominate intrinsics LM steps.
                        sum += 100.0 * delta2;
                        continue;
                    }
                    const double e2 = e.inv_var * (uv - e.pixel).squaredNorm();
                    double rho = 0.0, w = 1.0;
                    if (use_cauchy)
                        cauchyLoss(e2, delta2, rho, w);
                    else
                        huberLoss(e2, delta2, rho, w);
                    sum += rho;
                    if (e.depth_prior > 0.0 && e.depth_inv_var > 0.0 && p_rig.z() > 1e-4) {
                        const double rd = std::log(p_rig.z() / e.depth_prior);
                        double drho = 0.0, dw = 1.0;
                        huberLoss(e.depth_inv_var * rd * rd, 4.0, drho, dw);
                        sum += drho;
                    }
                }
                return sum;
            };
            double total = 0.0;
            if (edges.size() >= 1024) {
                total = tbb::parallel_deterministic_reduce(
                    tbb::blocked_range<size_t>(0, edges.size(), 512), 0.0,
                    [&](const tbb::blocked_range<size_t>& r, double init) {
                        return init + edge_cost_range(r.begin(), r.end());
                    },
                    std::plus<double>{});
            } else {
                total = edge_cost_range(0, edges.size());
            }
            for (const auto& rp : rot_priors) {
                if (!(rp.inv_var > 0.0))
                    continue;
                const Eigen::Matrix3d err_R = P[rp.pose_j].pose_cw.R * P[rp.pose_i].pose_cw.R.transpose() * rp.R_ji_meas.transpose();
                const Eigen::Vector3d r = logSO3(err_R);
                const double e2 = rp.inv_var * r.squaredNorm();
                if (rp.huber_delta > 0.0) {
                    double rho = 0.0, w = 1.0;
                    huberLoss(e2, rp.huber_delta * rp.huber_delta, rho, w);
                    total += rho;
                } else {
                    total += e2;
                }
            }
            for (const auto& pp : pos_priors) {
                if (!(pp.inv_var > 0.0) || pp.pose_idx < 0 || size_t(pp.pose_idx) >= P.size())
                    continue;
                const Eigen::Vector3d r = P[pp.pose_idx].pose_cw.center() - pp.center_prior;
                const double e2 = pp.inv_var * r.squaredNorm();
                double rho = 0.0, w = 1.0;
                huberLoss(e2, pp.huber_delta * pp.huber_delta, rho, w);
                total += rho;
            }
            for (const auto& ap : abs_rot_priors) {
                if (!(ap.inv_var > 0.0) || ap.pose_idx < 0 || size_t(ap.pose_idx) >= P.size())
                    continue;
                const Eigen::Vector3d r = logSO3(P[ap.pose_idx].pose_cw.R * ap.R_cw_prior.transpose());
                const double e2 = ap.inv_var * r.squaredNorm();
                double rho = 0.0, w = 1.0;
                huberLoss(e2, ap.huber_delta * ap.huber_delta, rho, w);
                total += rho;
            }
            for (const auto& dp : dist_priors) {
                if (!(dp.inv_var > 0.0) || !(dp.target_distance > 0.0) ||
                    dp.pose_a < 0 || size_t(dp.pose_a) >= P.size() ||
                    dp.pose_b < 0 || size_t(dp.pose_b) >= P.size() || dp.pose_a == dp.pose_b)
                    continue;
                const double d = (P[dp.pose_b].pose_cw.center() - P[dp.pose_a].pose_cw.center()).norm();
                const double r = d - dp.target_distance;
                total += dp.inv_var * r * r;
            }
            for (const auto& tp : imu_triplets) {
                if (!(tp.inv_var > 0.0) ||
                    tp.pose_a < 0 || size_t(tp.pose_a) >= P.size() ||
                    tp.pose_b < 0 || size_t(tp.pose_b) >= P.size() ||
                    tp.pose_c < 0 || size_t(tp.pose_c) >= P.size())
                    continue;
                const SE3& Ta = P[tp.pose_a].pose_cw;
                const SE3& Tb = P[tp.pose_b].pose_cw;
                const SE3& Tc = P[tp.pose_c].pose_cw;
                const Eigen::Vector3d r =
                    tp.alpha_a * Ta.center() + tp.alpha_b * Tb.center() + tp.alpha_c * Tc.center() +
                    Ta.R.transpose() * tp.v_a + Tb.R.transpose() * tp.v_b + Tc.R.transpose() * tp.v_c -
                    tp.g_term;
                const double e2 = tp.inv_var * r.squaredNorm();
                if (tp.huber_delta > 0.0) {
                    double rho = 0.0, w = 1.0;
                    huberLoss(e2, tp.huber_delta * tp.huber_delta, rho, w);
                    total += rho;
                } else {
                    total += e2;
                }
            }
            if (opt_mono) {
                for (const auto& spec : opt_specs) {
                    const auto d = intr_delta_from_init(cam, spec);
                    total += (spec.prior_w.array() * d.array().square()).sum();
                }
            }
            return total;
        };

        double current_cost = eval_total_cost(poses, points, active_cam);
        if (!imu_triplets.empty() && core::Logger::get().is_enabled(core::LogLevel::Debug)) {
            double c_vis = 0.0, c_rot = 0.0, c_imu = 0.0;
            for (const auto& e : edges) {
                if (e.outlier || points[e.point_idx].outlier)
                    continue;
                Eigen::Vector2d uv;
                if (!active_cam.projectRig(e.sensor, poses[e.pose_idx].pose_cw * points[e.point_idx].pos, uv, false)) {
                    c_vis += std::max(1000.0 * delta2, 1e4);
                    continue;
                }
                double rho = 0.0, w = 1.0;
                huberLoss(e.inv_var * (uv - e.pixel).squaredNorm(), delta2, rho, w);
                c_vis += rho;
            }
            for (const auto& rp : rot_priors) {
                if (!(rp.inv_var > 0.0))
                    continue;
                const Eigen::Vector3d r = logSO3(poses[rp.pose_j].pose_cw.R * poses[rp.pose_i].pose_cw.R.transpose() * rp.R_ji_meas.transpose());
                double rho = 0.0, w = 1.0;
                huberLoss(rp.inv_var * r.squaredNorm(), rp.huber_delta * rp.huber_delta, rho, w);
                c_rot += rho;
            }
            double imu_rmax = 0.0, imu_rsum = 0.0;
            for (const auto& tp : imu_triplets) {
                const SE3& Ta = poses[tp.pose_a].pose_cw;
                const SE3& Tb = poses[tp.pose_b].pose_cw;
                const SE3& Tc = poses[tp.pose_c].pose_cw;
                const Eigen::Vector3d r =
                    tp.alpha_a * Ta.center() + tp.alpha_b * Tb.center() + tp.alpha_c * Tc.center() +
                    Ta.R.transpose() * tp.v_a + Tb.R.transpose() * tp.v_b + Tc.R.transpose() * tp.v_c -
                    tp.g_term;
                imu_rmax = std::max(imu_rmax, r.norm());
                imu_rsum += r.norm();
                double rho = 0.0, w = 1.0;
                huberLoss(tp.inv_var * r.squaredNorm(), tp.huber_delta * tp.huber_delta, rho, w);
                c_imu += rho;
            }
            LOG_DEBUG("BA init breakdown: total={:.0f} vis={:.0f} rot={:.0f} imu={:.0f} (mean_r={:.3f} max_r={:.3f} m/s)",
                      current_cost, c_vis, c_rot, c_imu,
                      imu_rsum / double(imu_triplets.size()), imu_rmax);
        }
        double initial_huber_cost = current_cost;
        if (use_cauchy) {
            use_cauchy = false;
            initial_huber_cost = eval_total_cost(poses, points, active_cam);
            use_cauchy = true;
        }
        stats.initial_cost = current_cost;
        double lambda = std::clamp(options.initial_lambda, 1e-8, 1e3);
        double nu = 2.0;

        // Shared normal-equation and Schur buffers allocated ONCE per BA call (reused across passes).
        std::vector<Eigen::Matrix<double, 6, 6>> H_cc(n_var);
        std::vector<Eigen::Matrix<double, 6, 1>> g_c(n_var);
        Eigen::MatrixXd H_ci = opt_mono ? Eigen::MatrixXd::Zero(cam_dim, intr_dim) : Eigen::MatrixXd();
        Eigen::MatrixXd H_ii = opt_mono ? Eigen::MatrixXd::Zero(intr_dim, intr_dim) : Eigen::MatrixXd();
        Eigen::VectorXd g_i = opt_mono ? Eigen::VectorXd::Zero(intr_dim) : Eigen::VectorXd();
        std::vector<Eigen::Matrix3d> H_pp(points.size());
        std::vector<Eigen::Vector3d> g_p(points.size());
        struct ActiveEdgeBlock {
            int var_c = -1;
            int8_t intr_slot = -1;
            Eigen::Matrix<double, 6, 3> W_cp = Eigen::Matrix<double, 6, 3>::Zero();
        };
        std::vector<ActiveEdgeBlock> edge_blocks(edges.size());
        std::vector<Eigen::Matrix<double, kIntrDim, 3>> edge_W_ip(opt_mono ? edges.size() : size_t(0));
        std::vector<uint8_t> edge_valid_cur(edges.size(), 0);
        std::vector<uint8_t> point_active(points.size(), 0);
        std::vector<Eigen::Matrix3d> H_pp_inv(points.size());
        std::vector<uint8_t> H_pp_ok(points.size(), 0);
        std::vector<Eigen::Matrix<double, 6, 3>> edge_Y(!use_dense ? edges.size() : size_t(0));

        // Precompute sparse Schur complement block layout & 6x6-block CSR ONCE per BA call.
        // Outlier rejection only removes nonzeros, so the superset pattern stays valid across passes.
        auto key_of = [](int a, int b) -> uint64_t {
            return (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
        };
        std::vector<uint64_t> block_keys;
        std::vector<int32_t> pair_to_block_flat;
        std::unordered_map<uint64_t, int32_t> pair_to_block_map;
        const bool use_flat_block_lut = !use_dense && n_var <= 2048;
        std::vector<int32_t> diag_block_idx;
        std::vector<int32_t> csr_row_ptr;
        std::vector<int32_t> csr_col_idx;
        std::vector<int32_t> csr_blk_idx;
        std::vector<uint8_t> csr_blk_trans;

        // Direct sparse LDLT workspace initialized lazily only when direct solve / PCG fallback is needed.
        // Grouped in std::optional so reset() destroys S_sparse, SimplicialLDLT factors, and lookup tables
        // together without allocating (avoiding Eigen::SparseMatrix default-ctor resize under OOM).
        struct SparseLdltWorkspace {
            Eigen::SparseMatrix<double> S_sparse;
            Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
            std::vector<std::array<int32_t, 36>> block_off_a;
            std::vector<std::array<int32_t, 36>> block_off_b;
        };
        std::optional<SparseLdltWorkspace> sparse_ldlt;
        bool sparse_ldlt_built = false;
        bool sparse_ldlt_ready = false;

        auto release_sparse_ldlt = [&]() noexcept {
            sparse_ldlt.reset();
            sparse_ldlt_ready = false;
        };

        auto log_ldlt_oom = [&](const char* stage, const bool fallback_to_pcg) noexcept {
            try {
                LOG_WARN("Global BA sparse LDLT {} exhausted memory ({} KFs, {} blocks); {}",
                         stage, n_var, block_keys.size(),
                         fallback_to_pcg ? "falling back to PCG" : "aborting direct solve");
            } catch (...) {
                // LFS-CENSUS-OK(empty-catch): Best-effort diagnostic under OOM; never abort recovery.
            }
        };

        double t_pattern = 0.0;
        double t_asm = 0.0;
        double t_schur = 0.0;
        double t_solve = 0.0;
        double t_eval = 0.0;
        int total_trials = 0;
        int pcg_solves = 0;
        int ldlt_solves = 0;

        auto lookup_block = [&](int va, int vb) -> int32_t {
            if (use_flat_block_lut)
                return pair_to_block_flat[size_t(va) * size_t(n_var) + size_t(vb)];
            const auto it = pair_to_block_map.find(key_of(va, vb));
            return it != pair_to_block_map.end() ? it->second : -1;
        };

        auto ensure_sparse_ldlt = [&](const bool allow_pcg_fallback) -> bool {
            if (sparse_ldlt_built)
                return sparse_ldlt_ready;
            const auto tp0 = std::chrono::steady_clock::now();
            sparse_ldlt_built = true;
            try {
                auto& ws = sparse_ldlt.emplace();
                {
                    std::vector<Eigen::Triplet<double>> pattern_triplets;
                    pattern_triplets.reserve(block_keys.size() * 72);
                    for (const uint64_t k : block_keys) {
                        const int va = int(uint32_t(k >> 32));
                        const int vb = int(uint32_t(k));
                        for (int r = 0; r < 6; ++r) {
                            for (int c = 0; c < 6; ++c) {
                                if (va == vb && c < r)
                                    continue;
                                pattern_triplets.emplace_back(6 * va + r, 6 * vb + c, 1.0);
                                if (va != vb || r != c)
                                    pattern_triplets.emplace_back(6 * vb + c, 6 * va + r, 1.0);
                            }
                        }
                    }
                    ws.S_sparse.resize(cam_dim, cam_dim);
                    ws.S_sparse.setFromTriplets(pattern_triplets.begin(), pattern_triplets.end());
                }
                ws.S_sparse.makeCompressed();
                ws.solver.analyzePattern(ws.S_sparse);
                if (ws.solver.info() != Eigen::Success) {
                    release_sparse_ldlt();
                } else {
                    const auto* outer = ws.S_sparse.outerIndexPtr();
                    const auto* inner = ws.S_sparse.innerIndexPtr();
                    auto find_csc = [&](int row, int col) -> int32_t {
                        const auto* beg = inner + outer[col];
                        const auto* end = inner + outer[col + 1];
                        const auto* it = std::lower_bound(beg, end, row);
                        return (it != end && *it == row) ? static_cast<int32_t>(it - inner) : -1;
                    };
                    ws.block_off_a.resize(block_keys.size());
                    ws.block_off_b.resize(block_keys.size());
                    for (size_t bi = 0; bi < block_keys.size(); ++bi) {
                        ws.block_off_a[bi].fill(-1);
                        ws.block_off_b[bi].fill(-1);
                        const int va = int(uint32_t(block_keys[bi] >> 32));
                        const int vb = int(uint32_t(block_keys[bi]));
                        for (int r = 0; r < 6; ++r) {
                            for (int c = 0; c < 6; ++c) {
                                if (va == vb && c < r)
                                    continue;
                                const int idx = r * 6 + c;
                                ws.block_off_a[bi][idx] = find_csc(6 * va + r, 6 * vb + c);
                                if (va != vb || r != c)
                                    ws.block_off_b[bi][idx] = find_csc(6 * vb + c, 6 * va + r);
                            }
                        }
                    }
                    sparse_ldlt_ready = true;
                }
            } catch (const std::bad_alloc&) {
                release_sparse_ldlt();
                log_ldlt_oom("pattern analysis", allow_pcg_fallback);
            }
            t_pattern += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
            return sparse_ldlt_ready;
        };

        if (!use_dense) {
            const auto tp0 = std::chrono::steady_clock::now();
            constexpr size_t kBlockKeyCompactMin = size_t(1) << 22; // 4M keys (~32 MB)
            size_t block_key_compact_threshold = kBlockKeyCompactMin;
            auto compact_block_keys = [&] {
                std::sort(block_keys.begin(), block_keys.end());
                block_keys.erase(std::unique(block_keys.begin(), block_keys.end()), block_keys.end());
                const size_t scaled = (block_keys.size() <= (std::numeric_limits<size_t>::max() / 4))
                                          ? (block_keys.size() * 4)
                                          : std::numeric_limits<size_t>::max();
                block_key_compact_threshold = std::max(kBlockKeyCompactMin, scaled);
            };
            block_keys.reserve(std::min(size_t(n_var) * 20, kBlockKeyCompactMin));
            for (int vc = 0; vc < n_var; ++vc)
                block_keys.push_back(key_of(vc, vc));
            for (const auto& rp : rot_priors) {
                if (!(rp.inv_var > 0.0))
                    continue;
                const int vi = pose_to_var[rp.pose_i];
                const int vj = pose_to_var[rp.pose_j];
                if (vi >= 0 && vj >= 0 && vi != vj)
                    block_keys.push_back(key_of(std::min(vi, vj), std::max(vi, vj)));
            }
            for (const auto& dp : dist_priors) {
                if (!(dp.inv_var > 0.0) || !(dp.target_distance > 0.0) ||
                    dp.pose_a < 0 || size_t(dp.pose_a) >= poses.size() ||
                    dp.pose_b < 0 || size_t(dp.pose_b) >= poses.size() || dp.pose_a == dp.pose_b)
                    continue;
                const int va = pose_to_var[dp.pose_a];
                const int vb = pose_to_var[dp.pose_b];
                if (va >= 0 && vb >= 0 && va != vb)
                    block_keys.push_back(key_of(std::min(va, vb), std::max(va, vb)));
            }
            for (const auto& tp : imu_triplets) {
                if (!(tp.inv_var > 0.0) ||
                    tp.pose_a < 0 || size_t(tp.pose_a) >= poses.size() ||
                    tp.pose_b < 0 || size_t(tp.pose_b) >= poses.size() ||
                    tp.pose_c < 0 || size_t(tp.pose_c) >= poses.size())
                    continue;
                const std::array<int, 3> vs{pose_to_var[tp.pose_a], pose_to_var[tp.pose_b], pose_to_var[tp.pose_c]};
                for (int p = 0; p < 3; ++p) {
                    if (vs[p] < 0)
                        continue;
                    for (int q = p + 1; q < 3; ++q) {
                        if (vs[q] >= 0 && vs[p] != vs[q])
                            block_keys.push_back(key_of(std::min(vs[p], vs[q]), std::max(vs[p], vs[q])));
                    }
                }
            }
            std::vector<int> p_vcs;
            p_vcs.reserve(32);
            for (size_t p = 0; p < points.size(); ++p) {
                if (points[p].outlier)
                    continue;
                p_vcs.clear();
                for (const size_t ei : point_edges[p]) {
                    if (edges[ei].outlier)
                        continue;
                    const int vc = pose_to_var[edges[ei].pose_idx];
                    if (vc >= 0)
                        p_vcs.push_back(vc);
                }
                const size_t m = p_vcs.size();
                for (size_t a = 0; a < m; ++a) {
                    for (size_t b = a + 1; b < m; ++b) {
                        const int va = p_vcs[a], vb = p_vcs[b];
                        if (va != vb)
                            block_keys.push_back(key_of(std::min(va, vb), std::max(va, vb)));
                    }
                }
                if (block_keys.size() >= block_key_compact_threshold)
                    compact_block_keys();
            }
            compact_block_keys();
            block_keys.shrink_to_fit();

            if (use_flat_block_lut) {
                pair_to_block_flat.assign(size_t(n_var) * size_t(n_var), -1);
                for (size_t bi = 0; bi < block_keys.size(); ++bi) {
                    const int va = int(uint32_t(block_keys[bi] >> 32));
                    const int vb = int(uint32_t(block_keys[bi]));
                    pair_to_block_flat[size_t(va) * size_t(n_var) + size_t(vb)] = static_cast<int32_t>(bi);
                }
            } else {
                pair_to_block_map.reserve(block_keys.size() * 2);
                for (size_t bi = 0; bi < block_keys.size(); ++bi)
                    pair_to_block_map.emplace(block_keys[bi], static_cast<int32_t>(bi));
            }

            diag_block_idx.assign(n_var, -1);
            std::vector<int32_t> row_counts(n_var, 0);
            for (size_t bi = 0; bi < block_keys.size(); ++bi) {
                const int va = int(uint32_t(block_keys[bi] >> 32));
                const int vb = int(uint32_t(block_keys[bi]));
                if (va == vb) {
                    diag_block_idx[va] = static_cast<int32_t>(bi);
                    ++row_counts[va];
                } else {
                    ++row_counts[va];
                    ++row_counts[vb];
                }
            }
            csr_row_ptr.assign(n_var + 1, 0);
            for (int vc = 0; vc < n_var; ++vc)
                csr_row_ptr[vc + 1] = csr_row_ptr[vc] + row_counts[vc];
            const size_t csr_nnz = size_t(csr_row_ptr[n_var]);
            csr_col_idx.resize(csr_nnz);
            csr_blk_idx.resize(csr_nnz);
            csr_blk_trans.resize(csr_nnz);
            std::vector<int32_t> write_pos = csr_row_ptr;
            for (size_t bi = 0; bi < block_keys.size(); ++bi) {
                const int va = int(uint32_t(block_keys[bi] >> 32));
                const int vb = int(uint32_t(block_keys[bi]));
                const int32_t pa = write_pos[va]++;
                csr_col_idx[pa] = vb;
                csr_blk_idx[pa] = static_cast<int32_t>(bi);
                csr_blk_trans[pa] = 0;
                if (va != vb) {
                    const int32_t pb = write_pos[vb]++;
                    csr_col_idx[pb] = va;
                    csr_blk_idx[pb] = static_cast<int32_t>(bi);
                    csr_blk_trans[pb] = 1;
                }
            }
            t_pattern += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        }

        const bool has_inertial_chain = !rot_priors.empty() || !imu_triplets.empty();
        const double block_density =
            (!use_dense && n_var > 0)
                ? (2.0 * double(block_keys.size())) / (double(n_var) * double(n_var))
                : 0.0;
        const bool tight_live_budget = options.budget_seconds > 0.0 && options.budget_seconds <= 5.0;
        // Above ~800 fixed-intrinsic poses, dense 6N x 6N CPU Cholesky costs >0.5 s/trial
        // while pipelined GPU block-PCG solves the sparse Schur complement in <0.1 s/trial.
        const int max_blocked_dense_vars = opt_mono ? 1200 : 800;
        const bool use_blocked_dense_llt =
            !use_dense &&
            (!tight_live_budget || n_var <= 450) &&
            ((n_var <= max_blocked_dense_vars && block_density >= 0.08) ||
             (n_var <= 650 && block_keys.size() >= 6000));
        const bool use_pcg = !use_dense && !use_blocked_dense_llt && n_var > 120;
        const bool dense_large_schur =
            use_pcg && ((n_var > 800 && block_density >= 0.08) ||
                        n_var > 2000 || block_keys.size() > 150000);
        bool pcg_first_live = use_pcg && ((tight_live_budget && n_var > 400) || dense_large_schur);
        bool pcg_only_live = (use_pcg && tight_live_budget && n_var > 400 && block_density >= 0.08) || dense_large_schur;
        Eigen::MatrixXd S_dense_blocked;
        if (use_blocked_dense_llt)
            S_dense_blocked.resize(cam_dim, cam_dim);
        std::vector<Eigen::Matrix<double, 6, 6>> sparse_blocks(block_keys.size());
        std::vector<Eigen::Matrix<double, 6, 6>> cached_point_blocks(block_keys.size());
        Eigen::VectorXd cached_point_rhs = !use_dense ? Eigen::VectorXd::Zero(cam_dim) : Eigen::VectorXd();
        Eigen::MatrixXd cached_point_S_ci = (!use_dense && opt_mono) ? Eigen::MatrixXd::Zero(cam_dim, intr_dim) : Eigen::MatrixXd();
        Eigen::MatrixXd cached_point_S_ii = (!use_dense && opt_mono) ? Eigen::MatrixXd::Zero(intr_dim, intr_dim) : Eigen::MatrixXd();
        Eigen::VectorXd cached_point_rhs_i = (!use_dense && opt_mono) ? Eigen::VectorXd::Zero(intr_dim) : Eigen::VectorXd();
        std::vector<Eigen::Matrix<double, 6, 6>> pcg_precond(use_pcg ? size_t(n_var) : size_t(0));
        Eigen::VectorXd pcg_x, pcg_r, pcg_z, pcg_p, pcg_Ap;
        GpuBlockPcgWorkspace gpu_pcg_ws;
        static std::atomic<uint64_t> next_gpu_pcg_topo_gen{1};
        const uint64_t csr_topology_gen =
            csr_row_ptr.empty() ? 0u : next_gpu_pcg_topo_gen.fetch_add(1, std::memory_order_relaxed);
        if (use_pcg) {
            pcg_x.resize(cam_dim);
            pcg_r.resize(cam_dim);
            pcg_z.resize(cam_dim);
            pcg_p.resize(cam_dim);
            pcg_Ap.resize(cam_dim);
        }

        // Precompute camera-owned block ranges in block_keys (block_keys is sorted by (va, vb)).
        std::vector<size_t> cam_block_begin(use_dense ? 0 : size_t(n_var + 1), 0);
        if (!use_dense) {
            for (const uint64_t k : block_keys) {
                const int va = int(uint32_t(k >> 32));
                ++cam_block_begin[va + 1];
            }
            for (int vc = 0; vc < n_var; ++vc)
                cam_block_begin[vc + 1] += cam_block_begin[vc];
        }

        struct CamAccum {
            std::vector<Eigen::Matrix<double, 6, 6>> H_cc;
            std::vector<Eigen::Matrix<double, 6, 1>> g_c;
            Eigen::MatrixXd H_ci;
            Eigen::MatrixXd H_ii;
            Eigen::VectorXd g_i;

            void prepareZero(const int n_var_in, const bool opt_mono_in, const int cam_dim_in, const int intr_dim_in) {
                if (static_cast<int>(H_cc.size()) != n_var_in) {
                    H_cc.resize(static_cast<size_t>(n_var_in));
                    g_c.resize(static_cast<size_t>(n_var_in));
                }
                for (int vc = 0; vc < n_var_in; ++vc) {
                    H_cc[vc].setZero();
                    g_c[vc].setZero();
                }
                if (opt_mono_in) {
                    if (H_ci.rows() != cam_dim_in || H_ci.cols() != intr_dim_in)
                        H_ci.resize(cam_dim_in, intr_dim_in);
                    if (H_ii.rows() != intr_dim_in || H_ii.cols() != intr_dim_in)
                        H_ii.resize(intr_dim_in, intr_dim_in);
                    if (g_i.size() != intr_dim_in)
                        g_i.resize(intr_dim_in);
                    H_ci.setZero();
                    H_ii.setZero();
                    g_i.setZero();
                }
            }
        };
        std::vector<CamAccum> partial_pool;
        CamAccum single_accum;

        auto run_pass = [&](int max_iters) {
            int small_gain_streak = 0;
            bool force_exact_next = false;
            for (int iter = 0; iter < max_iters; ++iter) {
                if (over_budget())
                    break;
                if (!use_dense && !use_blocked_dense_llt && !use_pcg && sparse_ldlt_built && !sparse_ldlt_ready)
                    break;
                // Hybrid Inexact-Exact Newton: exact SimplicialLDLT on iter 0, every 8th iter,
                // and before declaring early convergence so low-frequency global scale modes
                // across long weakly-coupled loops always converge, while intermediate steps
                // run fast TBB-parallel 6x6 Block-Jacobi PCG.
                const int exact_period = has_inertial_chain ? 4 : 8;
                bool iter_use_pcg =
                    use_pcg && !force_exact_next && (pcg_first_live || (iter % exact_period != 0));
                force_exact_next = false;
                const auto ta0 = std::chrono::steady_clock::now();
                for (int vc = 0; vc < n_var; ++vc) {
                    H_cc[vc].setZero();
                    g_c[vc].setZero();
                }
                if (opt_mono) {
                    H_ci.setZero();
                    H_ii.setZero();
                    g_i.setZero();
                    for (size_t slot = 0; slot < opt_specs.size(); ++slot) {
                        const auto& spec = opt_specs[slot];
                        const auto d0 = intr_delta_from_init(active_cam, spec);
                        const int off = kIntrDim * int(slot);
                        for (int k = 0; k < kIntrDim; ++k) {
                            H_ii(off + k, off + k) += spec.prior_w[k];
                            g_i[off + k] += spec.prior_w[k] * d0[k];
                        }
                    }
                }

                // Parallel normal-equation assembly over points (each point exclusively owns
                // its H_pp[p], g_p[p], point_active[p], and all edge_blocks[ei] for ei in point_edges[p]).
                auto assemble_point_range = [&](size_t p_begin, size_t p_end, CamAccum& acc) {
                    for (size_t p = p_begin; p < p_end; ++p) {
                        H_pp[p].setZero();
                        g_p[p].setZero();
                        point_active[p] = 0;
                        const bool p_out = points[p].outlier;
                        for (const size_t ei : point_edges[p]) {
                            const auto& e = edges[ei];
                            edge_blocks[ei].var_c = -1;
                            edge_blocks[ei].intr_slot = -1;
                            edge_valid_cur[ei] = 0;
                            if (p_out || e.outlier)
                                continue;
                            const SE3& T = poses[e.pose_idx].pose_cw;
                            const Eigen::Vector3d p_rig = T * points[p].pos;
                            Eigen::Vector2d uv;
                            Eigen::Matrix<double, 2, 3> J_proj;
                            if (!active_cam.projectRigWithJacobian(e.sensor, p_rig, uv, J_proj, false))
                                continue;
                            edge_valid_cur[ei] = is_depth_collapsed(active_cam, e.sensor, p_rig) ? 1 : 2;
                            const Eigen::Vector2d r = uv - e.pixel;
                            const double e2 = e.inv_var * r.squaredNorm();
                            double rho = 0.0, w = 1.0;
                            if (use_cauchy)
                                cauchyLoss(e2, delta2, rho, w);
                            else
                                huberLoss(e2, delta2, rho, w);
                            const double wi = w * e.inv_var;

                            const Eigen::Matrix<double, 2, 3> J_p = J_proj * T.R;
                            H_pp[p].noalias() += wi * (J_p.transpose() * J_p);
                            g_p[p].noalias() += wi * (J_p.transpose() * r);
                            point_active[p] = 1;

                            Eigen::Matrix<double, 2, kIntrDim> J_i;
                            int8_t intr_slot = -1;
                            if (opt_mono && e.sensor < sensor_to_intr_slot.size()) {
                                const int8_t slot = sensor_to_intr_slot[e.sensor];
                                if (slot >= 0 &&
                                    mono_intrinsics_jacobian(active_cam, opt_specs[size_t(slot)], p_rig, J_i)) {
                                    intr_slot = slot;
                                    const int off = kIntrDim * int(slot);
                                    acc.H_ii.block<kIntrDim, kIntrDim>(off, off).noalias() +=
                                        wi * (J_i.transpose() * J_i);
                                    acc.g_i.segment<kIntrDim>(off).noalias() += wi * (J_i.transpose() * r);
                                    edge_blocks[ei].intr_slot = slot;
                                    edge_W_ip[ei].noalias() = wi * (J_i.transpose() * J_p);
                                }
                            }

                            const int vc = pose_to_var[e.pose_idx];
                            if (vc >= 0) {
                                Eigen::Matrix<double, 2, 6> J_c;
                                J_c.leftCols<3>() = -J_proj * skew(p_rig);
                                J_c.rightCols<3>() = J_proj;
                                acc.H_cc[vc].noalias() += wi * (J_c.transpose() * J_c);
                                acc.g_c[vc].noalias() += wi * (J_c.transpose() * r);
                                if (intr_slot >= 0) {
                                    acc.H_ci.block<6, kIntrDim>(6 * vc, kIntrDim * int(intr_slot)).noalias() +=
                                        wi * (J_c.transpose() * J_i);
                                }
                                edge_blocks[ei].var_c = vc;
                                edge_blocks[ei].W_cp.noalias() = wi * (J_c.transpose() * J_p);
                            }
                            if (e.depth_prior > 0.0 && e.depth_inv_var > 0.0 && p_rig.z() > 1e-4) {
                                const double rd = std::log(p_rig.z() / e.depth_prior);
                                double drho = 0.0, dw = 1.0;
                                huberLoss(e.depth_inv_var * rd * rd, 4.0, drho, dw);
                                const double dwi = dw * e.depth_inv_var;
                                const double inv_z = 1.0 / p_rig.z();
                                const Eigen::RowVector3d J_dp = T.R.row(2) * inv_z;
                                H_pp[p].noalias() += dwi * (J_dp.transpose() * J_dp);
                                g_p[p].noalias() += dwi * (J_dp.transpose() * rd);
                                if (vc >= 0) {
                                    Eigen::Matrix<double, 1, 6> J_dc;
                                    J_dc << p_rig.y() * inv_z, -p_rig.x() * inv_z, 0.0, 0.0, 0.0, inv_z;
                                    acc.H_cc[vc].noalias() += dwi * (J_dc.transpose() * J_dc);
                                    acc.g_c[vc].noalias() += dwi * (J_dc.transpose() * rd);
                                    edge_blocks[ei].W_cp.noalias() += dwi * (J_dc.transpose() * J_dp);
                                }
                            }
                        }
                    }
                };

                if (points.size() >= 256) {
                    // Partition by point index. Thread-local sums change the LM step
                    // when the scheduler assigns the same points to different workers.
                    const size_t parts = std::min<size_t>(16, (points.size() + 127) / 128);
                    if (partial_pool.size() < parts)
                        partial_pool.resize(parts);
                    tbb::parallel_for(size_t(0), parts, [&](size_t part) {
                        auto& a = partial_pool[part];
                        a.prepareZero(n_var, opt_mono, cam_dim, intr_dim);
                        assemble_point_range(part * points.size() / parts,
                                             (part + 1) * points.size() / parts, a);
                    });
                    for (size_t part = 0; part < parts; ++part) {
                        const auto& a = partial_pool[part];
                        for (int vc = 0; vc < n_var; ++vc) {
                            H_cc[vc].noalias() += a.H_cc[vc];
                            g_c[vc].noalias() += a.g_c[vc];
                        }
                        if (opt_mono) {
                            H_ci.noalias() += a.H_ci;
                            H_ii.noalias() += a.H_ii;
                            g_i.noalias() += a.g_i;
                        }
                    }
                } else {
                    single_accum.prepareZero(n_var, opt_mono, cam_dim, intr_dim);
                    assemble_point_range(0, points.size(), single_accum);
                    for (int vc = 0; vc < n_var; ++vc) {
                        H_cc[vc].noalias() += single_accum.H_cc[vc];
                        g_c[vc].noalias() += single_accum.g_c[vc];
                    }
                    if (opt_mono) {
                        H_ci.noalias() += single_accum.H_ci;
                        H_ii.noalias() += single_accum.H_ii;
                        g_i.noalias() += single_accum.g_i;
                    }
                }

                // Assemble rotation prior contributions.
                struct RotCrossBlock {
                    int vi, vj;
                    Eigen::Matrix3d H_ij;
                };
                std::vector<RotCrossBlock> rot_cross;
                rot_cross.reserve(rot_priors.size());
                for (const auto& rp : rot_priors) {
                    if (!(rp.inv_var > 0.0))
                        continue;
                    const Eigen::Matrix3d& Ri = poses[rp.pose_i].pose_cw.R;
                    const Eigen::Matrix3d& Rj = poses[rp.pose_j].pose_cw.R;
                    const Eigen::Matrix3d R_ji = Rj * Ri.transpose();
                    const Eigen::Vector3d r = logSO3(R_ji * rp.R_ji_meas.transpose());
                    double wi = rp.inv_var;
                    if (rp.huber_delta > 0.0) {
                        const double e2 = rp.inv_var * r.squaredNorm();
                        double rho = 0.0, w = 1.0;
                        huberLoss(e2, rp.huber_delta * rp.huber_delta, rho, w);
                        wi = w * rp.inv_var;
                    }
                    const Eigen::Matrix3d J_l_inv = Eigen::Matrix3d::Identity() - 0.5 * skew(r);
                    const Eigen::Matrix3d Jj = J_l_inv;
                    const Eigen::Matrix3d Ji = -J_l_inv * R_ji;
                    const int vi = pose_to_var[rp.pose_i];
                    const int vj = pose_to_var[rp.pose_j];
                    if (vi >= 0) {
                        H_cc[vi].topLeftCorner<3, 3>().noalias() += wi * (Ji.transpose() * Ji);
                        g_c[vi].head<3>().noalias() += wi * (Ji.transpose() * r);
                    }
                    if (vj >= 0) {
                        H_cc[vj].topLeftCorner<3, 3>().noalias() += wi * (Jj.transpose() * Jj);
                        g_c[vj].head<3>().noalias() += wi * (Jj.transpose() * r);
                    }
                    if (vi >= 0 && vj >= 0 && vi != vj) {
                        rot_cross.push_back({vi, vj, wi * (Ji.transpose() * Jj)});
                    }
                }

                // Assemble soft camera-center position priors (block-diagonal on translation).
                for (const auto& pp : pos_priors) {
                    if (!(pp.inv_var > 0.0) || pp.pose_idx < 0 || size_t(pp.pose_idx) >= poses.size())
                        continue;
                    const int vc = pose_to_var[pp.pose_idx];
                    if (vc < 0)
                        continue;
                    const SE3& T = poses[pp.pose_idx].pose_cw;
                    const Eigen::Vector3d r = T.center() - pp.center_prior;
                    const double e2 = pp.inv_var * r.squaredNorm();
                    double rho = 0.0, w = 1.0;
                    huberLoss(e2, pp.huber_delta * pp.huber_delta, rho, w);
                    const double wi = w * pp.inv_var;
                    H_cc[vc].bottomRightCorner<3, 3>().diagonal().array() += wi;
                    g_c[vc].tail<3>().noalias() -= wi * (T.R * r);
                }

                // Assemble soft global attitude rotation priors (block-diagonal on rotation).
                for (const auto& ap : abs_rot_priors) {
                    if (!(ap.inv_var > 0.0) || ap.pose_idx < 0 || size_t(ap.pose_idx) >= poses.size())
                        continue;
                    const int vc = pose_to_var[ap.pose_idx];
                    if (vc < 0)
                        continue;
                    const Eigen::Vector3d r = logSO3(poses[ap.pose_idx].pose_cw.R * ap.R_cw_prior.transpose());
                    const double e2 = ap.inv_var * r.squaredNorm();
                    double rho = 0.0, w = 1.0;
                    huberLoss(e2, ap.huber_delta * ap.huber_delta, rho, w);
                    const double wi = w * ap.inv_var;
                    const Eigen::Matrix3d J = Eigen::Matrix3d::Identity() - 0.5 * skew(r);
                    H_cc[vc].topLeftCorner<3, 3>().noalias() += wi * (J.transpose() * J);
                    g_c[vc].head<3>().noalias() += wi * (J.transpose() * r);
                }

                // Assemble 1-DOF scalar baseline distance priors (translation-only, zero rotation constraint).
                struct DistCrossBlock {
                    int va, vb;
                    Eigen::Matrix3d H_ab;
                };
                std::vector<DistCrossBlock> dist_cross;
                dist_cross.reserve(dist_priors.size());
                for (const auto& dp : dist_priors) {
                    if (!(dp.inv_var > 0.0) || !(dp.target_distance > 0.0) ||
                        dp.pose_a < 0 || size_t(dp.pose_a) >= poses.size() ||
                        dp.pose_b < 0 || size_t(dp.pose_b) >= poses.size() || dp.pose_a == dp.pose_b)
                        continue;
                    const SE3& Ta = poses[dp.pose_a].pose_cw;
                    const SE3& Tb = poses[dp.pose_b].pose_cw;
                    const Eigen::Vector3d d_vec = Tb.center() - Ta.center();
                    const double d = d_vec.norm();
                    if (!std::isfinite(d) || d <= 1e-8)
                        continue;
                    const Eigen::Vector3d u = d_vec / d;
                    const double r = d - dp.target_distance;
                    const Eigen::Vector3d j_a = Ta.R * u;
                    const Eigen::Vector3d j_b = -(Tb.R * u);
                    const int va = pose_to_var[dp.pose_a];
                    const int vb = pose_to_var[dp.pose_b];
                    if (va >= 0) {
                        H_cc[va].bottomRightCorner<3, 3>().noalias() += dp.inv_var * (j_a * j_a.transpose());
                        g_c[va].tail<3>().noalias() += (dp.inv_var * r) * j_a;
                    }
                    if (vb >= 0) {
                        H_cc[vb].bottomRightCorner<3, 3>().noalias() += dp.inv_var * (j_b * j_b.transpose());
                        g_c[vb].tail<3>().noalias() += (dp.inv_var * r) * j_b;
                    }
                    if (va >= 0 && vb >= 0 && va != vb) {
                        dist_cross.push_back({va, vb, dp.inv_var * (j_a * j_b.transpose())});
                    }
                }

                // Assemble velocity-eliminated 3-pose IMU preintegration priors (full 6x6 blocks).
                struct ImuCrossBlock {
                    int vp, vq;
                    Eigen::Matrix<double, 6, 6> H_pq;
                };
                std::vector<ImuCrossBlock> imu_cross;
                imu_cross.reserve(imu_triplets.size() * 3);
                for (const auto& tp : imu_triplets) {
                    if (!(tp.inv_var > 0.0) ||
                        tp.pose_a < 0 || size_t(tp.pose_a) >= poses.size() ||
                        tp.pose_b < 0 || size_t(tp.pose_b) >= poses.size() ||
                        tp.pose_c < 0 || size_t(tp.pose_c) >= poses.size())
                        continue;
                    const SE3& Ta = poses[tp.pose_a].pose_cw;
                    const SE3& Tb = poses[tp.pose_b].pose_cw;
                    const SE3& Tc = poses[tp.pose_c].pose_cw;
                    const Eigen::Vector3d r =
                        tp.alpha_a * Ta.center() + tp.alpha_b * Tb.center() + tp.alpha_c * Tc.center() +
                        Ta.R.transpose() * tp.v_a + Tb.R.transpose() * tp.v_b + Tc.R.transpose() * tp.v_c -
                        tp.g_term;
                    double wi = tp.inv_var;
                    if (tp.huber_delta > 0.0) {
                        const double e2 = tp.inv_var * r.squaredNorm();
                        double rho = 0.0, w = 1.0;
                        huberLoss(e2, tp.huber_delta * tp.huber_delta, rho, w);
                        wi = w * tp.inv_var;
                    }
                    const std::array<int, 3> vs{pose_to_var[tp.pose_a], pose_to_var[tp.pose_b], pose_to_var[tp.pose_c]};
                    const std::array<const SE3*, 3> Ts{&Ta, &Tb, &Tc};
                    const std::array<double, 3> alphas{tp.alpha_a, tp.alpha_b, tp.alpha_c};
                    const std::array<Eigen::Vector3d, 3> vecs{tp.v_a, tp.v_b, tp.v_c};
                    std::array<Eigen::Matrix<double, 3, 6>, 3> Js;
                    for (int k = 0; k < 3; ++k) {
                        if (vs[k] < 0)
                            continue;
                        const Eigen::Matrix3d Rt = Ts[k]->R.transpose();
                        Js[k].leftCols<3>() = Rt * skew(vecs[k]);
                        Js[k].rightCols<3>() = -alphas[k] * Rt;
                        H_cc[vs[k]].noalias() += wi * (Js[k].transpose() * Js[k]);
                        g_c[vs[k]].noalias() += wi * (Js[k].transpose() * r);
                    }
                    for (int p = 0; p < 3; ++p) {
                        if (vs[p] < 0)
                            continue;
                        for (int q = p + 1; q < 3; ++q) {
                            if (vs[q] < 0)
                                continue;
                            const Eigen::Matrix<double, 6, 6> H_pq = wi * (Js[p].transpose() * Js[q]);
                            if (vs[p] == vs[q]) {
                                H_cc[vs[p]].noalias() += H_pq + H_pq.transpose();
                            } else {
                                imu_cross.push_back({vs[p], vs[q], H_pq});
                            }
                        }
                    }
                }

                t_asm += std::chrono::duration<double>(std::chrono::steady_clock::now() - ta0).count();

                // LM damping trials
                bool accepted = false;
                bool point_schur_cached = false;
                double cached_point_lambda = lambda;
                auto reject_trial = [&] {
                    lambda = std::min(1e7, std::max(lambda * nu, 1e-5));
                    nu = std::min(64.0, nu * 2.0);
                };

                for (int trial = 0; trial < 12; ++trial) {
                    if (over_budget())
                        break;
                    ++total_trials;
                    bool trial_used_pcg = false;

                    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(cam_dim);
                    for (int vc = 0; vc < n_var; ++vc)
                        rhs.segment<6>(6 * vc) = -g_c[vc];

                    Eigen::MatrixXd S_ci;
                    Eigen::MatrixXd S_ii;
                    Eigen::VectorXd rhs_i;
                    if (opt_mono) {
                        S_ci = H_ci;
                        S_ii = H_ii;
                        rhs_i = -g_i;
                        for (int k = 0; k < intr_dim; ++k)
                            S_ii(k, k) += lambda * std::max(1e-5, S_ii(k, k));
                    }

                    Eigen::VectorXd delta_c;
                    Eigen::VectorXd delta_i = Eigen::VectorXd::Zero(intr_dim);
                    double active_point_lambda = lambda;
                    if (use_dense) {
                        const auto ts0 = std::chrono::steady_clock::now();
                        struct DenseSchurAccum {
                            Eigen::MatrixXd S;
                            Eigen::VectorXd rhs;
                            Eigen::MatrixXd S_ci;
                            Eigen::MatrixXd S_ii;
                            Eigen::VectorXd rhs_i;
                        };
                        auto dense_point_range = [&](size_t p_begin, size_t p_end, DenseSchurAccum& acc) {
                            std::vector<Eigen::Matrix<double, 6, 3>> Y_tmp;
                            std::vector<int> vcs;
                            std::vector<size_t> active_ei;
                            Y_tmp.reserve(16);
                            vcs.reserve(16);
                            active_ei.reserve(16);
                            Eigen::Matrix<double, Eigen::Dynamic, 3> W_ip_sum;
                            Eigen::Matrix<double, Eigen::Dynamic, 3> Y_ip;
                            if (opt_mono) {
                                W_ip_sum.resize(intr_dim, 3);
                                Y_ip.resize(intr_dim, 3);
                            }
                            for (size_t p = p_begin; p < p_end; ++p) {
                                H_pp_ok[p] = 0;
                                if (!point_active[p])
                                    continue;
                                Eigen::Matrix3d D = H_pp[p];
                                D(0, 0) += lambda * std::max(1e-5, D(0, 0));
                                D(1, 1) += lambda * std::max(1e-5, D(1, 1));
                                D(2, 2) += lambda * std::max(1e-5, D(2, 2));
                                if (!invertSym3x3(D, H_pp_inv[p]))
                                    continue;
                                H_pp_ok[p] = 1;

                                const auto& pe = point_edges[p];
                                Y_tmp.clear();
                                vcs.clear();
                                active_ei.clear();
                                if (opt_mono)
                                    W_ip_sum.setZero();
                                bool any_ip = false;
                                for (const size_t ei : pe) {
                                    if (opt_mono && edge_blocks[ei].intr_slot >= 0) {
                                        W_ip_sum.middleRows<kIntrDim>(kIntrDim * int(edge_blocks[ei].intr_slot))
                                            .noalias() += edge_W_ip[ei];
                                        any_ip = true;
                                    }
                                    const int vc = edge_blocks[ei].var_c;
                                    if (vc < 0)
                                        continue;
                                    vcs.push_back(vc);
                                    active_ei.push_back(ei);
                                    Y_tmp.push_back(edge_blocks[ei].W_cp * H_pp_inv[p]);
                                    acc.rhs.segment<6>(6 * vc).noalias() += Y_tmp.back() * g_p[p];
                                }
                                if (any_ip) {
                                    Y_ip.noalias() = W_ip_sum * H_pp_inv[p];
                                    acc.S_ii.noalias() -= Y_ip * W_ip_sum.transpose();
                                    acc.rhs_i.noalias() += Y_ip * g_p[p];
                                    for (size_t a = 0; a < vcs.size(); ++a)
                                        acc.S_ci.middleRows<6>(6 * vcs[a]).noalias() -= Y_tmp[a] * W_ip_sum.transpose();
                                }
                                const size_t m = vcs.size();
                                for (size_t a = 0; a < m; ++a) {
                                    const int va = vcs[a];
                                    for (size_t b = a; b < m; ++b) {
                                        const int vb = vcs[b];
                                        const Eigen::Matrix<double, 6, 6> blk =
                                            Y_tmp[a] * edge_blocks[active_ei[b]].W_cp.transpose();
                                        if (a == b) {
                                            acc.S.block<6, 6>(6 * va, 6 * va).noalias() -= blk;
                                        } else if (va == vb) {
                                            acc.S.block<6, 6>(6 * va, 6 * va).noalias() -= (blk + blk.transpose());
                                        } else {
                                            acc.S.block<6, 6>(6 * va, 6 * vb).noalias() -= blk;
                                            acc.S.block<6, 6>(6 * vb, 6 * va).noalias() -= blk.transpose();
                                        }
                                    }
                                }
                            }
                        };

                        Eigen::MatrixXd S = Eigen::MatrixXd::Zero(cam_dim, cam_dim);
                        for (int vc = 0; vc < n_var; ++vc) {
                            Eigen::Matrix<double, 6, 6> D = H_cc[vc];
                            for (int k = 0; k < 6; ++k)
                                D(k, k) += lambda * std::max(1e-5, D(k, k));
                            S.block<6, 6>(6 * vc, 6 * vc) = D;
                        }
                        for (const auto& rc : rot_cross) {
                            S.block<3, 3>(6 * rc.vi, 6 * rc.vj) += rc.H_ij;
                            S.block<3, 3>(6 * rc.vj, 6 * rc.vi) += rc.H_ij.transpose();
                        }
                        for (const auto& dc : dist_cross) {
                            S.block<3, 3>(6 * dc.va + 3, 6 * dc.vb + 3) += dc.H_ab;
                            S.block<3, 3>(6 * dc.vb + 3, 6 * dc.va + 3) += dc.H_ab.transpose();
                        }
                        for (const auto& ic : imu_cross) {
                            S.block<6, 6>(6 * ic.vp, 6 * ic.vq) += ic.H_pq;
                            S.block<6, 6>(6 * ic.vq, 6 * ic.vp) += ic.H_pq.transpose();
                        }
                        if (points.size() >= 256) {
                            // Partition by point index. Thread-local sums change the LM step
                            // when the scheduler assigns the same points to different workers.
                            const size_t parts = std::min<size_t>(16, (points.size() + 127) / 128);
                            std::vector<DenseSchurAccum> partial(parts);
                            tbb::parallel_for(size_t(0), parts, [&](size_t part) {
                                auto& a = partial[part];
                                a.S = Eigen::MatrixXd::Zero(cam_dim, cam_dim);
                                a.rhs = Eigen::VectorXd::Zero(cam_dim);
                                if (opt_mono) {
                                    a.S_ci = Eigen::MatrixXd::Zero(cam_dim, intr_dim);
                                    a.S_ii = Eigen::MatrixXd::Zero(intr_dim, intr_dim);
                                    a.rhs_i = Eigen::VectorXd::Zero(intr_dim);
                                }
                                dense_point_range(part * points.size() / parts,
                                                  (part + 1) * points.size() / parts, a);
                            });
                            for (const auto& a : partial) {
                                S.noalias() += a.S;
                                rhs.noalias() += a.rhs;
                                if (opt_mono) {
                                    S_ci.noalias() += a.S_ci;
                                    S_ii.noalias() += a.S_ii;
                                    rhs_i.noalias() += a.rhs_i;
                                }
                            }
                        } else {
                            DenseSchurAccum single;
                            single.S = std::move(S);
                            single.rhs = std::move(rhs);
                            if (opt_mono) {
                                single.S_ci = std::move(S_ci);
                                single.S_ii = std::move(S_ii);
                                single.rhs_i = std::move(rhs_i);
                            }
                            dense_point_range(0, points.size(), single);
                            S = std::move(single.S);
                            rhs = std::move(single.rhs);
                            if (opt_mono) {
                                S_ci = std::move(single.S_ci);
                                S_ii = std::move(single.S_ii);
                                rhs_i = std::move(single.rhs_i);
                            }
                        }
                        const auto ts1 = std::chrono::steady_clock::now();
                        t_schur += std::chrono::duration<double>(ts1 - ts0).count();

                        if (opt_mono) {
                            Eigen::MatrixXd S_aug(cam_dim + intr_dim, cam_dim + intr_dim);
                            S_aug.topLeftCorner(cam_dim, cam_dim) = S;
                            S_aug.topRightCorner(cam_dim, intr_dim) = S_ci;
                            S_aug.bottomLeftCorner(intr_dim, cam_dim) = S_ci.transpose();
                            S_aug.bottomRightCorner(intr_dim, intr_dim) = S_ii;
                            Eigen::VectorXd rhs_aug(cam_dim + intr_dim);
                            rhs_aug.head(cam_dim) = rhs;
                            rhs_aug.tail(intr_dim) = rhs_i;
                            Eigen::LDLT<Eigen::MatrixXd> ldlt(S_aug);
                            if (ldlt.info() != Eigen::Success) {
                                t_solve += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts1).count();
                                reject_trial();
                                continue;
                            }
                            const Eigen::VectorXd sol = ldlt.solve(rhs_aug);
                            delta_c = sol.head(cam_dim);
                            delta_i = sol.tail(intr_dim);
                        } else {
                            Eigen::LDLT<Eigen::MatrixXd> ldlt(S);
                            if (ldlt.info() != Eigen::Success) {
                                t_solve += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts1).count();
                                reject_trial();
                                continue;
                            }
                            delta_c = ldlt.solve(rhs);
                        }
                        ++ldlt_solves;
                        t_solve += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts1).count();
                    } else {
                        // Use consistent point damping (point_lambda = lambda at iter start, never 1e-6).
                        // Cache point Schur across small lambda steps, and refresh whenever lambda grows >4x.
                        const bool need_point_schur = !point_schur_cached || lambda > 4.0 * cached_point_lambda;
                        if (need_point_schur) {
                            const auto ts0 = std::chrono::steady_clock::now();
                            cached_point_lambda = lambda;
                            const double point_lambda = cached_point_lambda;

                            // Phase 1: Parallel over points -> H_pp_inv[p] and edge_Y[ei] = W_cp * H_pp_inv[p].
                            struct IntrSchurAccum {
                                Eigen::MatrixXd S_ii;
                                Eigen::VectorXd rhs_i;
                                IntrSchurAccum() = default;
                                explicit IntrSchurAccum(int dim)
                                    : S_ii(Eigen::MatrixXd::Zero(dim, dim)),
                                      rhs_i(Eigen::VectorXd::Zero(dim)) {}
                            };
                            auto phase1_points = [&](size_t p_begin, size_t p_end, IntrSchurAccum* intr_acc) {
                                Eigen::Matrix<double, Eigen::Dynamic, 3> W_ip_sum;
                                Eigen::Matrix<double, Eigen::Dynamic, 3> Y_ip;
                                if (opt_mono) {
                                    W_ip_sum.resize(intr_dim, 3);
                                    Y_ip.resize(intr_dim, 3);
                                }
                                for (size_t p = p_begin; p < p_end; ++p) {
                                    H_pp_ok[p] = 0;
                                    if (!point_active[p])
                                        continue;
                                    Eigen::Matrix3d D = H_pp[p];
                                    D(0, 0) += point_lambda * std::max(1e-5, D(0, 0));
                                    D(1, 1) += point_lambda * std::max(1e-5, D(1, 1));
                                    D(2, 2) += point_lambda * std::max(1e-5, D(2, 2));
                                    if (!invertSym3x3(D, H_pp_inv[p]))
                                        continue;
                                    H_pp_ok[p] = 1;

                                    const auto& pe = point_edges[p];
                                    bool any_ip = false;
                                    if (opt_mono)
                                        W_ip_sum.setZero();
                                    for (const size_t ei : pe) {
                                        if (opt_mono && edge_blocks[ei].intr_slot >= 0) {
                                            W_ip_sum.middleRows<kIntrDim>(kIntrDim * int(edge_blocks[ei].intr_slot))
                                                .noalias() += edge_W_ip[ei];
                                            any_ip = true;
                                        }
                                        if (edge_blocks[ei].var_c >= 0)
                                            edge_Y[ei].noalias() = edge_blocks[ei].W_cp * H_pp_inv[p];
                                    }
                                    if (opt_mono && any_ip && intr_acc) {
                                        Y_ip.noalias() = W_ip_sum * H_pp_inv[p];
                                        intr_acc->S_ii.noalias() -= Y_ip * W_ip_sum.transpose();
                                        intr_acc->rhs_i.noalias() += Y_ip * g_p[p];
                                    }
                                }
                            };

                            if (opt_mono) {
                                cached_point_S_ii.setZero();
                                cached_point_rhs_i.setZero();
                                if (points.size() >= 256) {
                                    const IntrSchurAccum intr_tot = tbb::parallel_deterministic_reduce(
                                        tbb::blocked_range<size_t>(0, points.size(), 128), IntrSchurAccum(intr_dim),
                                        [&](const tbb::blocked_range<size_t>& r, IntrSchurAccum acc) {
                                            phase1_points(r.begin(), r.end(), &acc);
                                            return acc;
                                        },
                                        [](IntrSchurAccum a, const IntrSchurAccum& b) {
                                            a.S_ii.noalias() += b.S_ii;
                                            a.rhs_i.noalias() += b.rhs_i;
                                            return a;
                                        });
                                    cached_point_S_ii = intr_tot.S_ii;
                                    cached_point_rhs_i = intr_tot.rhs_i;
                                } else {
                                    IntrSchurAccum acc(intr_dim);
                                    phase1_points(0, points.size(), &acc);
                                    cached_point_S_ii = acc.S_ii;
                                    cached_point_rhs_i = acc.rhs_i;
                                }
                            } else if (points.size() >= 256) {
                                tbb::parallel_for(tbb::blocked_range<size_t>(0, points.size(), 128),
                                                  [&](const tbb::blocked_range<size_t>& r) {
                                                      phase1_points(r.begin(), r.end(), nullptr);
                                                  });
                            } else {
                                phase1_points(0, points.size(), nullptr);
                            }

                            // Phase 2: Camera-owned deterministic Schur assembly (zero thread-local copies).
                            auto phase2_cameras = [&](int va_begin, int va_end) {
                                Eigen::Matrix<double, 6, Eigen::Dynamic> S_ci_va;
                                if (opt_mono)
                                    S_ci_va.resize(6, intr_dim);
                                for (int va = va_begin; va < va_end; ++va) {
                                    for (size_t bi = cam_block_begin[va]; bi < cam_block_begin[va + 1]; ++bi)
                                        cached_point_blocks[bi].setZero();
                                    Eigen::Matrix<double, 6, 1> rhs_va = Eigen::Matrix<double, 6, 1>::Zero();
                                    if (opt_mono)
                                        S_ci_va.setZero();
                                    for (const size_t ei : cam_edges[va]) {
                                        if (edge_blocks[ei].var_c != va)
                                            continue;
                                        const size_t p = size_t(edges[ei].point_idx);
                                        if (!H_pp_ok[p])
                                            continue;
                                        const auto& Ye = edge_Y[ei];
                                        rhs_va.noalias() += Ye * g_p[p];
                                        for (const size_t fi : point_edges[p]) {
                                            if (opt_mono && edge_blocks[fi].intr_slot >= 0) {
                                                S_ci_va.middleCols<kIntrDim>(kIntrDim * int(edge_blocks[fi].intr_slot))
                                                    .noalias() -= Ye * edge_W_ip[fi].transpose();
                                            }
                                            const int vb = edge_blocks[fi].var_c;
                                            if (vb < va)
                                                continue;
                                            const int32_t bi = lookup_block(va, vb);
                                            if (bi >= 0)
                                                cached_point_blocks[bi].noalias() -= Ye * edge_blocks[fi].W_cp.transpose();
                                        }
                                    }
                                    cached_point_rhs.segment<6>(6 * va) = rhs_va;
                                    if (opt_mono)
                                        cached_point_S_ci.middleRows<6>(6 * va) = S_ci_va;
                                }
                            };
                            if (n_var >= 32) {
                                tbb::parallel_for(tbb::blocked_range<int>(0, n_var, 4),
                                                  [&](const tbb::blocked_range<int>& r) {
                                                      phase2_cameras(r.begin(), r.end());
                                                  });
                            } else {
                                phase2_cameras(0, n_var);
                            }

                            point_schur_cached = true;
                            t_schur += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
                        }
                        active_point_lambda = cached_point_lambda;

                        const auto tsv0 = std::chrono::steady_clock::now();
                        sparse_blocks = cached_point_blocks;
                        rhs.noalias() += cached_point_rhs;
                        if (opt_mono) {
                            S_ci.noalias() += cached_point_S_ci;
                            S_ii.noalias() += cached_point_S_ii;
                            rhs_i.noalias() += cached_point_rhs_i;
                        }
                        for (int vc = 0; vc < n_var; ++vc) {
                            Eigen::Matrix<double, 6, 6> D = H_cc[vc];
                            for (int k = 0; k < 6; ++k)
                                D(k, k) += lambda * std::max(1e-5, D(k, k));
                            const int32_t bi = diag_block_idx[vc];
                            if (bi >= 0)
                                sparse_blocks[bi].noalias() += D;
                        }
                        for (const auto& rc : rot_cross) {
                            const int lo = std::min(rc.vi, rc.vj);
                            const int hi = std::max(rc.vi, rc.vj);
                            const int32_t bi = lookup_block(lo, hi);
                            if (bi >= 0) {
                                if (rc.vi < rc.vj)
                                    sparse_blocks[bi].topLeftCorner<3, 3>().noalias() += rc.H_ij;
                                else
                                    sparse_blocks[bi].topLeftCorner<3, 3>().noalias() += rc.H_ij.transpose();
                            }
                        }
                        for (const auto& dc : dist_cross) {
                            const int lo = std::min(dc.va, dc.vb);
                            const int hi = std::max(dc.va, dc.vb);
                            const int32_t bi = lookup_block(lo, hi);
                            if (bi >= 0) {
                                if (dc.va < dc.vb)
                                    sparse_blocks[bi].bottomRightCorner<3, 3>().noalias() += dc.H_ab;
                                else
                                    sparse_blocks[bi].bottomRightCorner<3, 3>().noalias() += dc.H_ab.transpose();
                            }
                        }
                        for (const auto& ic : imu_cross) {
                            const int lo = std::min(ic.vp, ic.vq);
                            const int hi = std::max(ic.vp, ic.vq);
                            const int32_t bi = lookup_block(lo, hi);
                            if (bi >= 0) {
                                if (ic.vp < ic.vq)
                                    sparse_blocks[bi].noalias() += ic.H_pq;
                                else
                                    sparse_blocks[bi].noalias() += ic.H_pq.transpose();
                            }
                        }

                        bool solved = false;
                        bool reject_indefinite = false;
                        if (iter_use_pcg) {
                            // Build 6x6 Block-Jacobi LLT preconditioner in parallel (plus exact S_ii inverse when opt_mono).
                            std::atomic<bool> diag_spd{true};
                            tbb::parallel_for(tbb::blocked_range<int>(0, n_var, 16),
                                              [&](const tbb::blocked_range<int>& r) {
                                                  const Eigen::Matrix<double, 6, 6> I6 = Eigen::Matrix<double, 6, 6>::Identity();
                                                  for (int vc = r.begin(); vc < r.end(); ++vc) {
                                                      const int32_t bi = diag_block_idx[vc];
                                                      if (bi < 0) {
                                                          diag_spd.store(false, std::memory_order_relaxed);
                                                          continue;
                                                      }
                                                      const Eigen::Matrix<double, 6, 6> A_sym =
                                                          0.5 * (sparse_blocks[bi] + sparse_blocks[bi].transpose());
                                                      Eigen::LLT<Eigen::Matrix<double, 6, 6>> llt(A_sym);
                                                      if (llt.info() != Eigen::Success) {
                                                          diag_spd.store(false, std::memory_order_relaxed);
                                                          continue;
                                                      }
                                                      pcg_precond[vc] = llt.solve(I6);
                                                  }
                                              });

                            Eigen::MatrixXd S_ii_sym;
                            Eigen::MatrixXd intr_precond;
                            if (opt_mono && diag_spd.load(std::memory_order_relaxed)) {
                                S_ii_sym = 0.5 * (S_ii + S_ii.transpose());
                                Eigen::LLT<Eigen::MatrixXd> intr_llt(S_ii_sym);
                                if (intr_llt.info() != Eigen::Success) {
                                    diag_spd.store(false, std::memory_order_relaxed);
                                } else {
                                    intr_precond = intr_llt.solve(Eigen::MatrixXd::Identity(intr_dim, intr_dim));
                                }
                            }

                            if (!diag_spd.load(std::memory_order_relaxed)) {
                                reject_indefinite = true;
                            } else {
                                const double rhs_norm =
                                    opt_mono ? std::hypot(rhs.norm(), rhs_i.norm()) : rhs.norm();
                                if (!(rhs_norm > 1e-15)) {
                                    delta_c = Eigen::VectorXd::Zero(cam_dim);
                                    if (opt_mono)
                                        delta_i = Eigen::VectorXd::Zero(intr_dim);
                                    solved = true;
                                    ++pcg_solves;
                                } else {
                                    Eigen::VectorXd pcg_xi, pcg_ri, pcg_zi, pcg_pi, pcg_Api;
                                    if (opt_mono) {
                                        pcg_xi = Eigen::VectorXd::Zero(intr_dim);
                                        pcg_ri = rhs_i;
                                        pcg_zi.resize(intr_dim);
                                        pcg_pi.resize(intr_dim);
                                        pcg_Api.resize(intr_dim);
                                    }
                                    const double tol = 0.02 * rhs_norm;
                                    const int max_pcg = std::min(600, std::max(200, n_var));
                                    static_assert(sizeof(Eigen::Matrix<double, 6, 6>) == 36 * sizeof(double),
                                                  "Eigen 6x6 double matrix must be tightly packed");
                                    const auto gpu_res = solveBlock6x6PcgCuda(
                                        gpu_pcg_ws,
                                        n_var,
                                        opt_mono ? intr_dim : 0,
                                        csr_row_ptr.data(),
                                        csr_col_idx.data(),
                                        csr_blk_idx.data(),
                                        csr_blk_trans.data(),
                                        csr_col_idx.size(),
                                        sparse_blocks.empty() ? nullptr : sparse_blocks.front().data(),
                                        sparse_blocks.size(),
                                        pcg_precond.empty() ? nullptr : pcg_precond.front().data(),
                                        rhs.data(),
                                        opt_mono ? S_ci.data() : nullptr,
                                        opt_mono ? S_ii_sym.data() : nullptr,
                                        opt_mono ? intr_precond.data() : nullptr,
                                        opt_mono ? rhs_i.data() : nullptr,
                                        rhs_norm,
                                        tol,
                                        max_pcg,
                                        over_budget,
                                        pcg_x.data(),
                                        opt_mono ? pcg_xi.data() : nullptr,
                                        64,
                                        csr_topology_gen);
                                    if (gpu_res.used_gpu) {
                                        if (gpu_res.reject_indefinite) {
                                            reject_indefinite = true;
                                        } else {
                                            const bool all_fin =
                                                pcg_x.allFinite() && (!opt_mono || pcg_xi.allFinite());
                                            if ((gpu_res.converged || gpu_res.partial_ok) && all_fin) {
                                                delta_c = pcg_x;
                                                if (opt_mono)
                                                    delta_i = pcg_xi;
                                                solved = true;
                                                trial_used_pcg = true;
                                                ++pcg_solves;
                                            }
                                        }
                                    } else {
                                        auto apply_precond = [&](const Eigen::VectorXd& in_c, const Eigen::VectorXd& in_i,
                                                                 Eigen::VectorXd& out_c, Eigen::VectorXd& out_i) {
                                            tbb::parallel_for(tbb::blocked_range<int>(0, n_var, 16),
                                                              [&](const tbb::blocked_range<int>& r) {
                                                                  for (int vc = r.begin(); vc < r.end(); ++vc)
                                                                      out_c.segment<6>(6 * vc).noalias() =
                                                                          pcg_precond[vc] * in_c.segment<6>(6 * vc);
                                                              });
                                            if (opt_mono)
                                                out_i.noalias() = intr_precond * in_i;
                                        };
                                        auto spmv = [&](const Eigen::VectorXd& in_c, const Eigen::VectorXd& in_i,
                                                        Eigen::VectorXd& out_c, Eigen::VectorXd& out_i) {
                                            tbb::parallel_for(tbb::blocked_range<int>(0, n_var, 8),
                                                              [&](const tbb::blocked_range<int>& r) {
                                                                  for (int va = r.begin(); va < r.end(); ++va) {
                                                                      Eigen::Matrix<double, 6, 1> acc =
                                                                          Eigen::Matrix<double, 6, 1>::Zero();
                                                                      const int32_t end_k = csr_row_ptr[va + 1];
                                                                      for (int32_t k = csr_row_ptr[va]; k < end_k; ++k) {
                                                                          const auto& blk = sparse_blocks[csr_blk_idx[k]];
                                                                          const auto x_vb = in_c.segment<6>(6 * csr_col_idx[k]);
                                                                          if (csr_blk_trans[k])
                                                                              acc.noalias() += blk.transpose() * x_vb;
                                                                          else
                                                                              acc.noalias() += blk * x_vb;
                                                                      }
                                                                      if (opt_mono)
                                                                          acc.noalias() += S_ci.middleRows<6>(6 * va) * in_i;
                                                                      out_c.segment<6>(6 * va) = acc;
                                                                  }
                                                              });
                                            if (opt_mono)
                                                out_i.noalias() = S_ci.transpose() * in_c + S_ii_sym * in_i;
                                        };

                                        pcg_x.setZero();
                                        pcg_r = rhs;
                                        apply_precond(pcg_r, pcg_ri, pcg_z, pcg_zi);
                                        pcg_p = pcg_z;
                                        if (opt_mono)
                                            pcg_pi = pcg_zi;
                                        double rz = pcg_r.dot(pcg_z) + (opt_mono ? pcg_ri.dot(pcg_zi) : 0.0);
                                        const double rz0 = rz;
                                        bool pcg_converged = false;
                                        if (!std::isfinite(rz) || rz <= 0.0) {
                                            reject_indefinite = true;
                                        } else {
                                            for (int cg = 0; cg < max_pcg; ++cg) {
                                                if ((cg & 15) == 15 && over_budget())
                                                    break;
                                                spmv(pcg_p, pcg_pi, pcg_Ap, pcg_Api);
                                                const double pAp =
                                                    pcg_p.dot(pcg_Ap) + (opt_mono ? pcg_pi.dot(pcg_Api) : 0.0);
                                                const double p_norm_sq =
                                                    pcg_p.squaredNorm() + (opt_mono ? pcg_pi.squaredNorm() : 0.0);
                                                if (!std::isfinite(pAp) || pAp <= 1e-30 * p_norm_sq) {
                                                    reject_indefinite = true;
                                                    break;
                                                }
                                                const double alpha = rz / pAp;
                                                pcg_x.noalias() += alpha * pcg_p;
                                                pcg_r.noalias() -= alpha * pcg_Ap;
                                                if (opt_mono) {
                                                    pcg_xi.noalias() += alpha * pcg_pi;
                                                    pcg_ri.noalias() -= alpha * pcg_Api;
                                                } else if (pcg_r.norm() <= tol) {
                                                    pcg_converged = true;
                                                    break;
                                                }
                                                apply_precond(pcg_r, pcg_ri, pcg_z, pcg_zi);
                                                const double rz_new =
                                                    pcg_r.dot(pcg_z) + (opt_mono ? pcg_ri.dot(pcg_zi) : 0.0);
                                                if (!std::isfinite(rz_new) || rz_new <= 0.0)
                                                    break;
                                                if (opt_mono && rz_new <= 4e-4 * rz0) {
                                                    rz = rz_new;
                                                    pcg_converged = true;
                                                    break;
                                                }
                                                const double beta = rz_new / rz;
                                                pcg_p = pcg_z + beta * pcg_p;
                                                if (opt_mono)
                                                    pcg_pi = pcg_zi + beta * pcg_pi;
                                                rz = rz_new;
                                            }
                                        }
                                        const double x_dot_rhs =
                                            pcg_x.dot(rhs) + (opt_mono ? pcg_xi.dot(rhs_i) : 0.0);
                                        const bool partial_ok =
                                            opt_mono ? (rz <= 0.0625 * rz0 && x_dot_rhs > 0.0)
                                                     : (pcg_r.norm() <= 0.25 * rhs_norm && x_dot_rhs > 0.0);
                                        const bool all_fin = pcg_x.allFinite() && (!opt_mono || pcg_xi.allFinite());
                                        if (!reject_indefinite && (pcg_converged || partial_ok) && all_fin) {
                                            delta_c = pcg_x;
                                            if (opt_mono)
                                                delta_i = pcg_xi;
                                            solved = true;
                                            trial_used_pcg = true;
                                            ++pcg_solves;
                                        }
                                    }
                                }
                            }
                        }

                        if (reject_indefinite) {
                            if (pcg_only_live) {
                                t_solve += std::chrono::duration<double>(std::chrono::steady_clock::now() - tsv0).count();
                                reject_trial();
                                continue;
                            }
                            // If PCG hit an indefinite/poorly preconditioned direction, retry exact LDLT at same lambda.
                            iter_use_pcg = false;
                            reject_indefinite = false;
                        }

                        if (!solved && over_budget()) {
                            t_solve += std::chrono::duration<double>(std::chrono::steady_clock::now() - tsv0).count();
                            break;
                        }

                        if (!solved && pcg_only_live) {
                            t_solve += std::chrono::duration<double>(std::chrono::steady_clock::now() - tsv0).count();
                            reject_trial();
                            continue;
                        }

                        if (!solved) {
                            if (use_blocked_dense_llt) {
                                // Populate lower triangle of S_dense_blocked in parallel (each block (vb, va) is disjoint).
                                tbb::parallel_for(tbb::blocked_range<int>(0, cam_dim, 64),
                                                  [&](const tbb::blocked_range<int>& r) {
                                                      for (int c = r.begin(); c < r.end(); ++c)
                                                          S_dense_blocked.col(c).tail(cam_dim - c).setZero();
                                                  });
                                tbb::parallel_for(tbb::blocked_range<size_t>(0, sparse_blocks.size(), 256),
                                                  [&](const tbb::blocked_range<size_t>& r) {
                                                      for (size_t bi = r.begin(); bi < r.end(); ++bi) {
                                                          const int va = int(uint32_t(block_keys[bi] >> 32));
                                                          const int vb = int(uint32_t(block_keys[bi]));
                                                          const auto& blk = sparse_blocks[bi];
                                                          if (va == vb) {
                                                              S_dense_blocked.block<6, 6>(6 * va, 6 * va) =
                                                                  0.5 * (blk + blk.transpose());
                                                          } else {
                                                              S_dense_blocked.block<6, 6>(6 * vb, 6 * va) =
                                                                  blk.transpose();
                                                          }
                                                      }
                                                  });
                                if (!blockedCholeskyFactorize(S_dense_blocked)) {
                                    t_solve += std::chrono::duration<double>(std::chrono::steady_clock::now() - tsv0).count();
                                    reject_trial();
                                    continue;
                                }
                                const auto L_view = S_dense_blocked.triangularView<Eigen::Lower>();
                                const auto Lt_view = S_dense_blocked.triangularView<Eigen::Lower>().transpose();
                                if (opt_mono) {
                                    // Solve L * [Y, w] = [S_ci, rhs] in parallel, then form the symmetric
                                    // Schur complement M = S_ii - Y^T Y and do a single L^T back-substitution.
                                    Eigen::MatrixXd YW(cam_dim, intr_dim + 1);
                                    YW.leftCols(intr_dim) = S_ci;
                                    YW.col(intr_dim) = rhs;
                                    tbb::parallel_for(0, intr_dim + 1, [&](int col) {
                                        L_view.solveInPlace(YW.col(col));
                                    });
                                    if (!YW.allFinite()) {
                                        t_solve += std::chrono::duration<double>(std::chrono::steady_clock::now() - tsv0).count();
                                        reject_trial();
                                        continue;
                                    }
                                    const auto Y = YW.leftCols(intr_dim);
                                    const auto w = YW.col(intr_dim);
                                    Eigen::MatrixXd M = 0.5 * (S_ii + S_ii.transpose());
                                    M.noalias() -= Y.transpose() * Y;
                                    Eigen::LDLT<Eigen::MatrixXd> m_ldlt(M);
                                    if (m_ldlt.info() != Eigen::Success) {
                                        t_solve += std::chrono::duration<double>(std::chrono::steady_clock::now() - tsv0).count();
                                        reject_trial();
                                        continue;
                                    }
                                    delta_i = m_ldlt.solve(rhs_i - Y.transpose() * w);
                                    delta_c = w - Y * delta_i;
                                    Lt_view.solveInPlace(delta_c);
                                } else {
                                    delta_c = rhs;
                                    L_view.solveInPlace(delta_c);
                                    Lt_view.solveInPlace(delta_c);
                                }
                                ++ldlt_solves;
                            } else {
                                const bool can_fallback_pcg = use_pcg && !pcg_only_live;
                                if (!ensure_sparse_ldlt(can_fallback_pcg) || !sparse_ldlt) {
                                    t_solve += std::chrono::duration<double>(std::chrono::steady_clock::now() - tsv0).count();
                                    if (can_fallback_pcg) {
                                        pcg_first_live = true;
                                        pcg_only_live = true;
                                        iter_use_pcg = true;
                                        continue;
                                    }
                                    break;
                                }
                                auto& ws = *sparse_ldlt;
                                // Scatter directly into the pre-analyzed CSC sparse value array (zero triplets/re-ordering).
                                double* val_ptr = ws.S_sparse.valuePtr();
                                std::fill_n(val_ptr, ws.S_sparse.nonZeros(), 0.0);
                                for (size_t bi = 0; bi < sparse_blocks.size(); ++bi) {
                                    const auto& blk = sparse_blocks[bi];
                                    const auto& oa = ws.block_off_a[bi];
                                    const auto& ob = ws.block_off_b[bi];
                                    for (int r = 0; r < 6; ++r) {
                                        for (int c = 0; c < 6; ++c) {
                                            const int idx = r * 6 + c;
                                            const int32_t pa = oa[idx];
                                            if (pa < 0)
                                                continue;
                                            const double val = blk(r, c);
                                            val_ptr[pa] = val;
                                            const int32_t pb = ob[idx];
                                            if (pb >= 0)
                                                val_ptr[pb] = val;
                                        }
                                    }
                                }
                                try {
                                    ws.solver.factorize(ws.S_sparse);
                                    if (ws.solver.info() != Eigen::Success) {
                                        t_solve += std::chrono::duration<double>(std::chrono::steady_clock::now() - tsv0).count();
                                        reject_trial();
                                        continue;
                                    }
                                    if (opt_mono) {
                                        // Exact block Schur complement solve for 5 global intrinsics (zero sparse fill-in!).
                                        const Eigen::MatrixXd U = ws.solver.solve(S_ci);
                                        const Eigen::VectorXd v = ws.solver.solve(rhs);
                                        if (ws.solver.info() != Eigen::Success || !U.allFinite() || !v.allFinite()) {
                                            t_solve += std::chrono::duration<double>(std::chrono::steady_clock::now() - tsv0).count();
                                            reject_trial();
                                            continue;
                                        }
                                        const Eigen::MatrixXd M = S_ii - S_ci.transpose() * U;
                                        Eigen::LDLT<Eigen::MatrixXd> m_ldlt(M);
                                        if (m_ldlt.info() != Eigen::Success) {
                                            t_solve += std::chrono::duration<double>(std::chrono::steady_clock::now() - tsv0).count();
                                            reject_trial();
                                            continue;
                                        }
                                        delta_i = m_ldlt.solve(rhs_i - S_ci.transpose() * v);
                                        delta_c = v - U * delta_i;
                                    } else {
                                        delta_c = ws.solver.solve(rhs);
                                    }
                                    ++ldlt_solves;
                                } catch (const std::bad_alloc&) {
                                    release_sparse_ldlt();
                                    t_solve += std::chrono::duration<double>(std::chrono::steady_clock::now() - tsv0).count();
                                    if (can_fallback_pcg) {
                                        pcg_first_live = true;
                                        pcg_only_live = true;
                                        iter_use_pcg = true;
                                    }
                                    log_ldlt_oom("solve", can_fallback_pcg);
                                    if (can_fallback_pcg)
                                        continue;
                                    break;
                                }
                            }
                        }
                        t_solve += std::chrono::duration<double>(std::chrono::steady_clock::now() - tsv0).count();
                    }

                    if (!delta_c.allFinite() || !delta_i.allFinite()) {
                        reject_trial();
                        continue;
                    }

                    const auto te0 = std::chrono::steady_clock::now();
                    // Candidate intrinsics, poses, back-substituted points, and exact model predicted reduction.
                    const CameraModel cand_cam = opt_mono ? apply_intrinsics_step(active_cam, delta_i) : active_cam;
                    std::vector<BaPose> cand_poses = poses;
                    double pred_cam = 0.0;
                    for (size_t i = 0; i < poses.size(); ++i) {
                        const int vc = pose_to_var[i];
                        if (vc >= 0) {
                            const auto dc = delta_c.segment<6>(6 * vc);
                            cand_poses[i].pose_cw = expSE3(dc) * poses[i].pose_cw;
                            for (int k = 0; k < 6; ++k)
                                pred_cam += dc[k] * (lambda * std::max(1e-5, H_cc[vc](k, k)) * dc[k] - g_c[vc][k]);
                        }
                    }
                    if (opt_mono) {
                        for (int k = 0; k < intr_dim; ++k)
                            pred_cam += delta_i[k] * (lambda * std::max(1e-5, H_ii(k, k)) * delta_i[k] - g_i[k]);
                    }
                    std::vector<BaPoint> cand_points = points;
                    struct BacksubAccum {
                        double pred_pts = 0.0;
                        size_t guarded = 0;
                    };
                    auto backsub_range = [&](size_t p_begin, size_t p_end) -> BacksubAccum {
                        BacksubAccum acc;
                        for (size_t p = p_begin; p < p_end; ++p) {
                            if (!H_pp_ok[p])
                                continue;
                            Eigen::Vector3d b_p = -g_p[p];
                            for (const size_t ei : point_edges[p]) {
                                const int vc = edge_blocks[ei].var_c;
                                if (vc >= 0)
                                    b_p.noalias() -= edge_blocks[ei].W_cp.transpose() * delta_c.segment<6>(6 * vc);
                                if (opt_mono && edge_blocks[ei].intr_slot >= 0) {
                                    b_p.noalias() -=
                                        edge_W_ip[ei].transpose() *
                                        delta_i.segment<kIntrDim>(kIntrDim * int(edge_blocks[ei].intr_slot));
                                }
                            }
                            const Eigen::Vector3d dp = H_pp_inv[p] * b_p;
                            if (dp.allFinite()) {
                                auto pos_keeps_domain = [&](const Eigen::Vector3d& cand_pos) -> bool {
                                    for (const size_t ei : point_edges[p]) {
                                        const uint8_t cur_state = edge_valid_cur[ei];
                                        if (cur_state == 0)
                                            continue;
                                        const auto& e = edges[ei];
                                        const Eigen::Vector3d p_rig = cand_poses[e.pose_idx].pose_cw * cand_pos;
                                        if (cand_cam.isMonoSensor(e.sensor) &&
                                            cand_cam.monoCalibrationForSensor(e.sensor).model == Calibration::Model::Pinhole) {
                                            const double z_min = (cur_state == 2) ? min_valid_depth : 1e-6;
                                            if (!p_rig.allFinite() || !(p_rig.z() > z_min))
                                                return false;
                                            continue;
                                        }
                                        Eigen::Vector2d uv_chk;
                                        if ((cur_state == 2 && is_depth_collapsed(cand_cam, e.sensor, p_rig)) ||
                                            !cand_cam.projectRig(e.sensor, p_rig, uv_chk, false))
                                            return false;
                                    }
                                    return true;
                                };
                                for (int k = 0; k < 3; ++k)
                                    acc.pred_pts += dp[k] * (active_point_lambda * std::max(1e-5, H_pp[p](k, k)) * dp[k] - g_p[p][k]);

                                double alpha = 1.0;
                                Eigen::Vector3d cand_pos = points[p].pos + dp;
                                if (!pos_keeps_domain(cand_pos)) {
                                    alpha = kBacksubDampAlpha;
                                    cand_pos = points[p].pos + alpha * dp;
                                    if (!pos_keeps_domain(cand_pos)) {
                                        alpha = 0.0;
                                        cand_pos = points[p].pos;
                                    }
                                    ++acc.guarded;
                                    // Exact quadratic-model adjustment when replacing dp with alpha * dp
                                    // while keeping the coupled Schur camera/intrinsics step unchanged:
                                    // delta_pred = (alpha - 1) * (2 * b_p^T dp - (alpha + 1) * dp^T H_pp dp).
                                    const double b_dot_dp = b_p.dot(dp);
                                    const double dp_H_dp = dp.dot(H_pp[p] * dp);
                                    acc.pred_pts += (alpha - 1.0) * (2.0 * b_dot_dp - (alpha + 1.0) * dp_H_dp);
                                }
                                if (alpha > 0.0)
                                    cand_points[p].pos = cand_pos;
                            }
                        }
                        return acc;
                    };
                    BacksubAccum backsub;
                    if (points.size() >= 512) {
                        backsub = tbb::parallel_deterministic_reduce(
                            tbb::blocked_range<size_t>(0, points.size(), 256), BacksubAccum{},
                            [&](const tbb::blocked_range<size_t>& r, BacksubAccum init) {
                                const auto part = backsub_range(r.begin(), r.end());
                                init.pred_pts += part.pred_pts;
                                init.guarded += part.guarded;
                                return init;
                            },
                            [](BacksubAccum a, const BacksubAccum& b) {
                                a.pred_pts += b.pred_pts;
                                a.guarded += b.guarded;
                                return a;
                            });
                    } else {
                        backsub = backsub_range(0, points.size());
                    }
                    const double pred_pts = backsub.pred_pts;
                    stats.domain_guarded_steps += backsub.guarded;

                    const double cand_cost = eval_total_cost(cand_poses, cand_points, cand_cam);
                    t_eval += std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();
                    if (std::isfinite(cand_cost) && cand_cost <= current_cost) {
                        const double actual_gain = current_cost - cand_cost;
                        const double rel_gain = actual_gain / std::max(1.0, current_cost);
                        const double pred = std::max(pred_cam + pred_pts, 1e-30);
                        const double rho = std::clamp(actual_gain / pred, 0.0, 2.0);
                        const double f = 2.0 * rho - 1.0;
                        lambda = std::clamp(lambda * std::max(1.0 / 3.0, 1.0 - f * f * f), 1e-8, 1e7);
                        nu = 2.0;
                        poses = std::move(cand_poses);
                        points = std::move(cand_points);
                        if (opt_mono)
                            active_cam = cand_cam;
                        current_cost = cand_cost;
                        ++stats.iterations;
                        stats.applied = true;
                        accepted = true;
                        const bool tight_mono_tol = options.relative_gain_tol < 1e-5;
                        const double f_move_tol = tight_mono_tol ? 0.02 : 0.05;
                        const double c_move_tol = tight_mono_tol ? 0.02 : 0.05;
                        const double k_move_tol = tight_mono_tol ? 5e-5 : 1e-4;
                        const bool intr_moving = opt_mono && [&]() {
                            for (size_t slot = 0; slot < opt_specs.size(); ++slot) {
                                const auto di = delta_i.segment<kIntrDim>(kIntrDim * int(slot));
                                if (std::abs(di[0]) > f_move_tol || std::hypot(di[1], di[2]) > c_move_tol ||
                                    std::hypot(di[3], di[4]) > k_move_tol)
                                    return true;
                            }
                            return false;
                        }();
                        const double small_gain_thresh = options.relative_gain_tol;
                        if (rel_gain < small_gain_thresh && !intr_moving) {
                            ++small_gain_streak;
                        } else {
                            small_gain_streak = 0;
                        }
                        if (small_gain_streak >= 3 ||
                            (rel_gain < 1e-6 && delta_c.norm() < 1e-5 && delta_i.norm() < 1e-5)) {
                            if (iter_use_pcg && !pcg_only_live && iter + 1 < max_iters) {
                                // Confirm convergence with one exact LDLT solve before terminating,
                                // ensuring no low-frequency global scale mode remains stalled in PCG.
                                force_exact_next = true;
                                small_gain_streak = 2;
                            } else {
                                iter = max_iters;
                            }
                        }
                        break;
                    }
                    if (trial_used_pcg && !pcg_only_live) {
                        // Inexact PCG step did not decrease cost; retry exact LDLT at the same lambda before damping.
                        iter_use_pcg = false;
                        continue;
                    }
                    reject_trial();
                }
                if (!accepted)
                    break;
            }
        };

        run_pass(options.max_iterations);

        // Outlier rejection + second polish pass.
        if (options.reject_outliers && !over_budget()) {
            size_t newly_rejected = 0;
            for (auto& e : edges) {
                if (e.outlier || e.point_idx < 0 || size_t(e.point_idx) >= points.size() ||
                    points[e.point_idx].outlier || e.pose_idx < 0 || size_t(e.pose_idx) >= poses.size() ||
                    !active_cam.usesSensor(e.sensor))
                    continue;
                const Eigen::Vector3d p_rig = poses[e.pose_idx].pose_cw * points[e.point_idx].pos;
                Eigen::Vector2d uv;
                if (is_depth_collapsed(active_cam, e.sensor, p_rig) ||
                    !active_cam.projectRig(e.sensor, p_rig, uv, true) ||
                    e.inv_var * (uv - e.pixel).squaredNorm() > options.outlier_chi2) {
                    e.outlier = true;
                    ++newly_rejected;
                }
            }
            stats.outlier_edges = pre_collapsed_outliers + newly_rejected;
            if ((newly_rejected > 0 || use_cauchy) && options.second_pass_iterations > 0) {
                use_cauchy = false;
                stats.initial_cost = initial_huber_cost;
                current_cost = eval_total_cost(poses, points, active_cam);
                run_pass(options.second_pass_iterations);
            }
        }

        if (opt_mono && stats.applied) {
            if (refined_camera->monoCameraCount() == 0)
                *refined_camera = camera;
            for (const auto& spec : opt_specs) {
                Calibration c = active_cam.monoCalibration(spec.cam_idx);
                if (spec.init_model == Calibration::Model::Pinhole &&
                    std::abs(c.k[0]) <= 1e-4 && std::abs(c.k[1]) <= 1e-4 && std::abs(c.k[2]) <= 1e-4 &&
                    std::abs(c.p1) <= 1e-4 && std::abs(c.p2) <= 1e-4) {
                    c.k[0] = 0.0;
                    c.k[1] = 0.0;
                    c.model = Calibration::Model::Pinhole;
                    active_cam.setMonoCalibration(c, spec.cam_idx);
                }
                refined_camera->setMonoCalibration(c, spec.cam_idx);
            }
        }

        stats.final_cost = current_cost;
        stats.final_lambda = lambda;
        stats.pcg_solves = pcg_solves;
        stats.ldlt_solves = ldlt_solves;
        stats.used_blocked_dense_llt = use_blocked_dense_llt;
        stats.budget_exhausted = over_budget();
        if (n_var >= 80) {
            const double t_tot = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
            if (options.quiet_logs) {
                LOG_DEBUG("Global BA summary: {} KFs, {} pts, {} blocks, {} iters ({} trials, pcg={} ldlt={}), "
                          "cost {:.0f}->{:.0f}, lam={:.2e}, t={:.2f}s (pat={:.2f} asm={:.2f} schur={:.2f} solve={:.2f} eval={:.2f}){}",
                          n_var, points.size(), block_keys.size(), stats.iterations, total_trials, pcg_solves, ldlt_solves,
                          stats.initial_cost, stats.final_cost, stats.final_lambda, t_tot,
                          t_pattern, t_asm, t_schur, t_solve, t_eval,
                          stats.budget_exhausted ? " [budget_exhausted]" : "");
            } else {
                LOG_INFO("Global BA summary: {} KFs, {} pts, {} blocks, {} iters ({} trials, pcg={} ldlt={}), "
                         "cost {:.0f}->{:.0f}, lam={:.2e}, t={:.2f}s (pat={:.2f} asm={:.2f} schur={:.2f} solve={:.2f} eval={:.2f}){}",
                         n_var, points.size(), block_keys.size(), stats.iterations, total_trials, pcg_solves, ldlt_solves,
                         stats.initial_cost, stats.final_cost, stats.final_lambda, t_tot,
                         t_pattern, t_asm, t_schur, t_solve, t_eval,
                         stats.budget_exhausted ? " [budget_exhausted]" : "");
            }
        }
        return stats;
    }

    double poseGraphTranslationScale(const std::vector<PoseGraphEdge>& edges) {
        // Normalize pose-graph translation residuals by the median edge translation length so
        // rotation (rad) and translation stiffness stay consistent across arbitrary and metric map scales.
        double median_edge_len = 1.0;
        {
            std::vector<double> lens;
            lens.reserve(edges.size());
            for (const auto& e : edges) {
                const double len = e.S_ij_meas.t.norm();
                if (std::isfinite(len) && len > 1e-4)
                    lens.push_back(len);
            }
            if (!lens.empty()) {
                const size_t mid = lens.size() / 2;
                std::nth_element(lens.begin(), lens.begin() + ptrdiff_t(mid), lens.end());
                median_edge_len = std::max(1e-3, lens[mid]);
            }
        }
        return median_edge_len;
    }

    bool optimizePoseGraphSim3(
        std::vector<PoseGraphNode>& nodes,
        const std::vector<PoseGraphEdge>& edges,
        const bool fix_scale,
        const int max_iterations) {
        std::vector<int> node_to_var(nodes.size(), -1);
        int n_var = 0;
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (!nodes[i].fixed)
                node_to_var[i] = n_var++;
        }
        if (n_var == 0 || edges.empty())
            return false;

        const int dof = fix_scale ? 6 : 7;
        const int total_dim = dof * n_var;
        double lambda = 1e-3;

        const double median_edge_len = poseGraphTranslationScale(edges);
        const double inv_t_var = 1.0 / (median_edge_len * median_edge_len);

        auto eval_cost = [&](const std::vector<PoseGraphNode>& state) {
            double cost = 0.0;
            for (const auto& e : edges) {
                const Sim3 err_S = e.S_ij_meas.inverse() * (state[e.idx_i].S_cw * state[e.idx_j].S_cw.inverse());
                const Eigen::Matrix<double, 7, 1> r = logSim3(err_S);
                cost += e.weight * (r.head<3>().squaredNorm() + inv_t_var * r.segment<3>(3).squaredNorm());
                if (!fix_scale) {
                    const double ws = (e.scale_weight > 0.0) ? e.scale_weight : e.weight;
                    cost += ws * r[6] * r[6];
                }
            }
            return cost;
        };

        // Precompute the fixed block sparsity pattern and analyze the sparse Cholesky graph once.
        auto key_of = [](int a, int b) -> uint64_t {
            return (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
        };
        std::vector<uint64_t> block_keys;
        block_keys.reserve(size_t(n_var) + edges.size());
        for (int v = 0; v < n_var; ++v)
            block_keys.push_back(key_of(v, v));
        for (const auto& e : edges) {
            const int vi = node_to_var[e.idx_i];
            const int vj = node_to_var[e.idx_j];
            if (vi >= 0 && vj >= 0 && vi != vj)
                block_keys.push_back(vi < vj ? key_of(vi, vj) : key_of(vj, vi));
        }
        std::sort(block_keys.begin(), block_keys.end());
        block_keys.erase(std::unique(block_keys.begin(), block_keys.end()), block_keys.end());

        std::unordered_map<uint64_t, size_t> block_lookup;
        block_lookup.reserve(block_keys.size() * 2 + 16);
        for (size_t bi = 0; bi < block_keys.size(); ++bi)
            block_lookup.emplace(block_keys[bi], bi);

        Eigen::SparseMatrix<double> H_sparse(total_dim, total_dim);
        {
            std::vector<Eigen::Triplet<double>> pat;
            pat.reserve(block_keys.size() * size_t(dof * dof) * 2);
            for (const uint64_t k : block_keys) {
                const int va = int(uint32_t(k >> 32));
                const int vb = int(uint32_t(k));
                for (int r = 0; r < dof; ++r) {
                    for (int c = 0; c < dof; ++c) {
                        if (va == vb && c < r)
                            continue;
                        pat.emplace_back(dof * va + r, dof * vb + c, 1.0);
                        if (va != vb || r != c)
                            pat.emplace_back(dof * vb + c, dof * va + r, 1.0);
                    }
                }
            }
            H_sparse.setFromTriplets(pat.begin(), pat.end());
            H_sparse.makeCompressed();
        }

        // Precompute direct value-array offsets for every block entry so numerical updates are O(nnz) with zero allocations.
        struct BlockOffsets {
            int va = 0;
            int vb = 0;
            std::array<int, 49> upper_idx{};
            std::array<int, 49> lower_idx{};
        };
        std::vector<BlockOffsets> blk_offsets(block_keys.size());
        auto find_sparse_offset = [&](int row, int col) -> int {
            const int start = H_sparse.outerIndexPtr()[col];
            const int end = H_sparse.outerIndexPtr()[col + 1];
            const int* rows = H_sparse.innerIndexPtr();
            const int* it = std::lower_bound(rows + start, rows + end, row);
            return (it != rows + end && *it == row) ? int(it - rows) : -1;
        };
        for (size_t bi = 0; bi < block_keys.size(); ++bi) {
            auto& bo = blk_offsets[bi];
            bo.va = int(uint32_t(block_keys[bi] >> 32));
            bo.vb = int(uint32_t(block_keys[bi]));
            bo.upper_idx.fill(-1);
            bo.lower_idx.fill(-1);
            for (int r = 0; r < dof; ++r) {
                for (int c = 0; c < dof; ++c) {
                    if (bo.va == bo.vb && c < r)
                        continue;
                    bo.upper_idx[size_t(r * 7 + c)] = find_sparse_offset(dof * bo.va + r, dof * bo.vb + c);
                    if (bo.va != bo.vb || r != c)
                        bo.lower_idx[size_t(r * 7 + c)] = find_sparse_offset(dof * bo.vb + c, dof * bo.va + r);
                }
            }
        }

        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
        solver.analyzePattern(H_sparse);

        std::vector<Eigen::Matrix<double, 7, 7>> blocks(block_keys.size());
        Eigen::VectorXd g(total_dim);
        double cur_cost = eval_cost(nodes);
        bool any_applied = false;

        for (int iter = 0; iter < max_iterations; ++iter) {
            for (auto& blk : blocks)
                blk.setZero();
            g.setZero();

            for (const auto& e : edges) {
                const Sim3 E = e.S_ij_meas.inverse() * (nodes[e.idx_i].S_cw * nodes[e.idx_j].S_cw.inverse());
                const Eigen::Matrix<double, 7, 1> r7 = logSim3(E);

                Eigen::Matrix<double, 7, 7> Ji7 = adjointSim3(e.S_ij_meas.inverse());
                Eigen::Matrix<double, 7, 7> Jj7 = -adjointSim3(E);
                // Include the exact Sim(3) inverse left Jacobian J_l^{-1}(r7) whenever an edge
                // carries a non-trivial residual (e.g. large-scale or wide-gap loop closures) so
                // the Gauss-Newton gradient and Hessian remain exact far from the identity.
                const bool large_residual =
                    std::abs(r7[6]) > 0.05 || r7.head<3>().squaredNorm() > 0.0025 ||
                    r7.segment<3>(3).squaredNorm() > 0.25 * median_edge_len * median_edge_len;
                if (large_residual) {
                    constexpr double kEps = 1e-6;
                    Eigen::Matrix<double, 7, 7> Jlinv = Eigen::Matrix<double, 7, 7>::Identity();
                    for (int k = 0; k < 7; ++k) {
                        Eigen::Matrix<double, 7, 1> d = Eigen::Matrix<double, 7, 1>::Zero();
                        d[k] = kEps;
                        const Eigen::Matrix<double, 7, 1> rp = logSim3(expSim3(d) * E);
                        const Eigen::Matrix<double, 7, 1> rm = logSim3(expSim3(-d) * E);
                        Jlinv.col(k) = (rp - rm) / (2.0 * kEps);
                    }
                    if (Jlinv.allFinite()) {
                        Ji7 = Jlinv * Ji7;
                        Jj7 = Jlinv * Jj7;
                    }
                }
                Eigen::Matrix<double, 7, 1> w7 = Eigen::Matrix<double, 7, 1>::Zero();
                w7.head<3>().setConstant(e.weight);
                w7.segment<3>(3).setConstant(e.weight * inv_t_var);
                if (!fix_scale)
                    w7[6] = (e.scale_weight > 0.0) ? e.scale_weight : e.weight;
                const auto W = w7.asDiagonal();

                const int vi = node_to_var[e.idx_i];
                const int vj = node_to_var[e.idx_j];
                if (vi >= 0) {
                    const size_t bii = block_lookup.at(key_of(vi, vi));
                    blocks[bii].noalias() += Ji7.transpose() * W * Ji7;
                    const Eigen::Matrix<double, 7, 1> gi = Ji7.transpose() * (W * r7);
                    g.segment(dof * vi, dof).noalias() += gi.head(dof);
                }
                if (vj >= 0) {
                    const size_t bjj = block_lookup.at(key_of(vj, vj));
                    blocks[bjj].noalias() += Jj7.transpose() * W * Jj7;
                    const Eigen::Matrix<double, 7, 1> gj = Jj7.transpose() * (W * r7);
                    g.segment(dof * vj, dof).noalias() += gj.head(dof);
                }
                if (vi >= 0 && vj >= 0 && vi != vj) {
                    const Eigen::Matrix<double, 7, 7> Hij = Ji7.transpose() * W * Jj7;
                    if (vi < vj) {
                        blocks[block_lookup.at(key_of(vi, vj))].noalias() += Hij;
                    } else {
                        blocks[block_lookup.at(key_of(vj, vi))].noalias() += Hij.transpose();
                    }
                }
            }

            bool accepted = false;
            double* h_vals = H_sparse.valuePtr();
            for (int trial = 0; trial < 14; ++trial) {
                for (size_t bi = 0; bi < blocks.size(); ++bi) {
                    const auto& bo = blk_offsets[bi];
                    const auto& blk = blocks[bi];
                    for (int r = 0; r < dof; ++r) {
                        for (int c = 0; c < dof; ++c) {
                            if (bo.va == bo.vb && c < r)
                                continue;
                            double val = blk(r, c);
                            if (bo.va == bo.vb && r == c)
                                val += lambda * std::max(1e-4, std::abs(val));
                            const int uo = bo.upper_idx[size_t(r * 7 + c)];
                            if (uo >= 0)
                                h_vals[uo] = val;
                            const int lo = bo.lower_idx[size_t(r * 7 + c)];
                            if (lo >= 0)
                                h_vals[lo] = val;
                        }
                    }
                }
                solver.factorize(H_sparse);
                if (solver.info() != Eigen::Success) {
                    lambda = std::min(1e8, lambda * 4.0);
                    continue;
                }
                const Eigen::VectorXd dx = solver.solve(-g);
                if (!dx.allFinite()) {
                    lambda = std::min(1e8, lambda * 4.0);
                    continue;
                }
                // Trust-region guard: reject explosive single-step rotation/scale jumps so LM damps
                // into the quadratic basin instead of collapsing node scales on wide loop closures.
                bool step_too_large = false;
                for (int vi = 0; vi < n_var; ++vi) {
                    if (dx.segment<3>(dof * vi).squaredNorm() > 0.64 ||
                        (!fix_scale && std::abs(dx[dof * vi + 6]) > 0.75)) {
                        step_too_large = true;
                        break;
                    }
                }
                if (step_too_large) {
                    lambda = std::min(1e8, lambda * 4.0);
                    continue;
                }
                std::vector<PoseGraphNode> cand = nodes;
                for (size_t i = 0; i < nodes.size(); ++i) {
                    const int vi = node_to_var[i];
                    if (vi < 0)
                        continue;
                    Eigen::Matrix<double, 7, 1> xi = Eigen::Matrix<double, 7, 1>::Zero();
                    xi.head(dof) = dx.segment(dof * vi, dof);
                    cand[i].S_cw = expSim3(xi) * nodes[i].S_cw;
                    if (fix_scale)
                        cand[i].S_cw.s = 1.0;
                }
                const double cand_cost = eval_cost(cand);
                if (std::isfinite(cand_cost) && cand_cost <= cur_cost) {
                    const double rel = (cur_cost - cand_cost) / std::max(1.0, cur_cost);
                    nodes = std::move(cand);
                    cur_cost = cand_cost;
                    lambda = std::max(1e-8, lambda * 0.35);
                    any_applied = true;
                    accepted = true;
                    if (rel < 1e-6 || (rel < 1e-5 && dx.norm() < 1e-4))
                        iter = max_iterations;
                    break;
                }
                lambda = std::min(1e8, lambda * 4.0);
            }
            if (!accepted)
                break;
        }
        return any_applied;
    }

} // namespace lfs::slam::engine
