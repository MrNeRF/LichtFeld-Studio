/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "lidar/loop_closure.hpp"

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <numbers>

namespace lfs::slam::lidar {

    namespace {
        // Exact inverse right Jacobian of SO(3): d/d(dth) Log(Exp(phi) * Exp(dth)) = J_r^{-1}(phi).
        Eigen::Matrix3d rightJacobianInverseSO3(const Eigen::Vector3d& phi) noexcept {
            const double theta2 = phi.squaredNorm();
            const Eigen::Matrix3d K = engine::skew(phi);
            double coeff = 1.0 / 12.0;
            if (theta2 > 1e-8) {
                const double theta = std::sqrt(theta2);
                const double half = 0.5 * theta;
                const double cot_half = std::cos(half) / std::max(std::sin(half), 1e-12);
                coeff = (1.0 / theta2) - (0.5 * cot_half / theta);
            } else {
                coeff = (1.0 / 12.0) + theta2 / 720.0;
            }
            return Eigen::Matrix3d::Identity() + 0.5 * K + coeff * (K * K);
        }

        // Exact left Jacobian of SO(3): J_l(phi) = J_r(-phi).
        Eigen::Matrix3d leftJacobianSO3(const Eigen::Vector3d& phi) noexcept {
            const double theta2 = phi.squaredNorm();
            const Eigen::Matrix3d K = engine::skew(phi);
            double a = 0.5;
            double b = 1.0 / 6.0;
            if (theta2 > 1e-8) {
                const double theta = std::sqrt(theta2);
                a = (1.0 - std::cos(theta)) / theta2;
                b = (theta - std::sin(theta)) / (theta2 * theta);
            } else {
                a = 0.5 - theta2 / 24.0;
                b = (1.0 / 6.0) - theta2 / 120.0;
            }
            return Eigen::Matrix3d::Identity() + a * K + b * (K * K);
        }

        // Exact inverse left Jacobian of SO(3): J_l^{-1}(phi) = J_r^{-1}(-phi).
        Eigen::Matrix3d leftJacobianInverseSO3(const Eigen::Vector3d& phi) noexcept {
            return rightJacobianInverseSO3(-phi);
        }
    } // namespace

    IcpResult runPointToPlaneIcp(
        const VoxelSurfelMap& target_map,
        const std::vector<Eigen::Vector3d>& src_pts,
        const Eigen::Matrix3d& init_R,
        const Eigen::Vector3d& init_t,
        const double max_trans_corr_m,
        const double max_rot_corr_rad,
        const std::vector<uint8_t>* src_reflectivity) {
        IcpResult out;
        out.R_target_from_src = engine::orthonormalizeSO3(init_R);
        out.t_target_from_src = init_t;
        if (src_pts.size() < 200 || target_map.voxelCount() < 80)
            return out;

        const bool has_src_refl =
            (src_reflectivity != nullptr && src_reflectivity->size() == src_pts.size());
        constexpr double kIcpReflSigma = 40.0;

        std::vector<double> stages;
        if (max_trans_corr_m > 4.0)
            stages = {3.00, 1.50, 0.75, 0.45};
        else
            stages = {1.20, 0.50};
        std::vector<double> abs_res;
        abs_res.reserve(src_pts.size());

        struct IcpAccum {
            Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
            Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
            size_t cnt = 0;
        };
        const size_t n_src = src_pts.size();

        for (const double max_dist : stages) {
            const double max_dist_sq = max_dist * max_dist;
            const double huber = 0.25 * max_dist;
            const int search_rad = (max_dist > target_map.voxelSize() * 1.2)
                                       ? (max_trans_corr_m > 4.0 ? 4 : 3)
                                       : 1;
            for (int iter = 0; iter < 10; ++iter) {
                const Eigen::Matrix3d R_cur = out.R_target_from_src;
                const Eigen::Matrix3d R_cur_T = R_cur.transpose();
                const Eigen::Vector3d t_cur = out.t_target_from_src;

                auto evalRange = [&](const size_t begin, const size_t end, IcpAccum& acc) {
                    for (size_t i = begin; i < end; ++i) {
                        const Eigen::Vector3d& pb = src_pts[i];
                        const Eigen::Vector3d pw = R_cur * pb + t_cur;
                        Eigen::Vector3d c, n;
                        float w_surf = 1.0f;
                        float tgt_refl = 0.0f;
                        bool has_tgt_refl = false;
                        if (!target_map.findNearestPlane(pw, max_dist_sq, c, n, search_rad,
                                                         &w_surf,
                                                         has_src_refl ? &tgt_refl : nullptr,
                                                         has_src_refl ? &has_tgt_refl : nullptr))
                            continue;
                        const double r = n.dot(pw - c);
                        const double ar = std::abs(r);
                        if (ar > max_dist)
                            continue;
                        double w = (ar <= huber ? 1.0 : (huber / ar)) * double(w_surf);
                        if (has_src_refl && has_tgt_refl) {
                            const double dr = (double((*src_reflectivity)[i]) - double(tgt_refl)) / kIcpReflSigma;
                            w *= 1.0 / (1.0 + dr * dr);
                        }
                        Eigen::Matrix<double, 6, 1> J;
                        J.head<3>() = pb.cross(R_cur_T * n);
                        J.tail<3>() = n;
                        acc.H.noalias() += w * (J * J.transpose());
                        acc.g.noalias() += (w * r) * J;
                        ++acc.cnt;
                    }
                };

                IcpAccum total;
                if (n_src >= 512) {
                    total = tbb::parallel_reduce(
                        tbb::blocked_range<size_t>(0, n_src, 256),
                        IcpAccum{},
                        [&](const tbb::blocked_range<size_t>& r, IcpAccum acc) {
                            evalRange(r.begin(), r.end(), acc);
                            return acc;
                        },
                        [](const IcpAccum& a, const IcpAccum& b) {
                            IcpAccum merged;
                            merged.H = a.H + b.H;
                            merged.g = a.g + b.g;
                            merged.cnt = a.cnt + b.cnt;
                            return merged;
                        });
                } else {
                    evalRange(0, n_src, total);
                }

                if (total.cnt < 250)
                    return out;
                Eigen::Matrix<double, 6, 6> H = total.H;
                H.diagonal().array() += 1e-3;
                const Eigen::Matrix<double, 6, 1> dx = -H.ldlt().solve(total.g);
                if (!dx.allFinite())
                    return out;
                out.R_target_from_src = engine::orthonormalizeSO3(out.R_target_from_src * engine::expSO3(dx.head<3>()));
                out.t_target_from_src += dx.tail<3>();
                if (dx.norm() < 1e-4)
                    break;
            }
        }

        // Strict verification pass (0.20 m tight plane residual + 6-DOF geometric conditioning + reflectivity).
        abs_res.clear();
        size_t tight_inliers = 0;
        Eigen::Matrix<double, 6, 6> H_verify = Eigen::Matrix<double, 6, 6>::Zero();
        const Eigen::Matrix3d R_final_T = out.R_target_from_src.transpose();
        std::vector<double> refl_diffs;
        if (has_src_refl)
            refl_diffs.reserve(src_pts.size());
        double refl_sum_s = 0.0;
        double refl_sum_t = 0.0;
        double refl_sum_ss = 0.0;
        double refl_sum_tt = 0.0;
        double refl_sum_st = 0.0;
        for (size_t i = 0; i < src_pts.size(); ++i) {
            const Eigen::Vector3d& pb = src_pts[i];
            const Eigen::Vector3d pw = out.R_target_from_src * pb + out.t_target_from_src;
            Eigen::Vector3d c, n;
            float w_surf = 1.0f;
            float tgt_refl = 0.0f;
            bool has_tgt_refl = false;
            if (!target_map.findNearestPlane(pw, 0.45 * 0.45, c, n, 1, &w_surf,
                                             has_src_refl ? &tgt_refl : nullptr,
                                             has_src_refl ? &has_tgt_refl : nullptr))
                continue;
            const double ar = std::abs(n.dot(pw - c));
            if (ar < 0.20) {
                abs_res.push_back(ar);
                ++tight_inliers;
                Eigen::Matrix<double, 6, 1> J;
                J.head<3>() = pb.cross(R_final_T * n);
                J.tail<3>() = n;
                H_verify.noalias() += J * J.transpose();
                if (has_src_refl && has_tgt_refl) {
                    const double rs = double((*src_reflectivity)[i]);
                    const double rt = double(tgt_refl);
                    refl_diffs.push_back(std::abs(rs - rt));
                    refl_sum_s += rs;
                    refl_sum_t += rt;
                    refl_sum_ss += rs * rs;
                    refl_sum_tt += rt * rt;
                    refl_sum_st += rs * rt;
                }
            }
        }
        if (abs_res.size() < 350)
            return out;
        std::nth_element(abs_res.begin(), abs_res.begin() + ptrdiff_t(abs_res.size() / 2), abs_res.end());
        out.median_res = abs_res[abs_res.size() / 2];
        out.inliers = tight_inliers;
        out.inlier_ratio = double(tight_inliers) / double(src_pts.size());

        const double rot_corr = engine::logSO3(init_R.transpose() * out.R_target_from_src).norm();
        const double trans_corr = (out.t_target_from_src - init_t).norm();
        // Coupled 6-DOF conditioning on verified geometric inliers (decoupled from intensity weights).
        const Eigen::Matrix3d H_RR = H_verify.topLeftCorner<3, 3>();
        const Eigen::Matrix3d H_Rt = H_verify.topRightCorner<3, 3>();
        const Eigen::Matrix3d H_tt = H_verify.bottomRightCorner<3, 3>();
        Eigen::Matrix3d Lambda_t =
            H_tt - H_Rt.transpose() * (H_RR + Eigen::Matrix3d::Identity() * 1e-3).ldlt().solve(H_Rt);
        Lambda_t = 0.5 * (Lambda_t + Lambda_t.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_t(Lambda_t);
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_r(H_RR);
        const double min_t_eig = eig_t.info() == Eigen::Success ? eig_t.eigenvalues()(0) : 0.0;
        const double max_t_eig = eig_t.info() == Eigen::Success ? eig_t.eigenvalues()(2) : 0.0;
        const double min_r_eig = eig_r.info() == Eigen::Success ? eig_r.eigenvalues()(0) : 0.0;

        out.accepted = (out.inliers >= 400 &&
                        out.inlier_ratio >= 0.32 &&
                        out.median_res <= 0.055 &&
                        trans_corr < max_trans_corr_m &&
                        rot_corr < max_rot_corr_rad &&
                        min_r_eig > 5.0 &&
                        min_t_eig > 35.0 &&
                        min_t_eig > 0.03 * std::max(max_t_eig, 1.0));

        // Intensity-assisted false-loop discrimination: reject geometrically ambiguous twin
        // loops only when reflectivity mismatch is stark and statistically well-supported,
        // never when reflectivity is uniform or absent.
        out.reflectivity_inliers = refl_diffs.size();
        if (refl_diffs.size() >= 150) {
            const double n_rp = double(refl_diffs.size());
            const double mean_s = refl_sum_s / n_rp;
            const double mean_t = refl_sum_t / n_rp;
            const double var_s = std::max(0.0, refl_sum_ss / n_rp - mean_s * mean_s);
            const double var_t = std::max(0.0, refl_sum_tt / n_rp - mean_t * mean_t);
            const double std_s = std::sqrt(var_s);
            const double std_t = std::sqrt(var_t);
            const bool both_textured = (std_s >= 15.0 && std_t >= 15.0);
            if (both_textured) {
                const double cov = refl_sum_st / n_rp - mean_s * mean_t;
                out.reflectivity_corr = std::clamp(cov / (std_s * std_t), -1.0, 1.0);
            }
            std::nth_element(refl_diffs.begin(),
                             refl_diffs.begin() + ptrdiff_t(refl_diffs.size() / 2),
                             refl_diffs.end());
            out.reflectivity_mad = refl_diffs[refl_diffs.size() / 2];

            if (out.accepted) {
                const bool stark_level_mismatch = (out.reflectivity_mad > 65.0);
                const bool stark_pattern_mismatch =
                    (both_textured && out.reflectivity_corr < 0.15 && out.reflectivity_mad > 40.0);
                const bool marginal_geom = (out.inlier_ratio < 0.50 || out.median_res > 0.035);
                const bool marginal_refl_mismatch =
                    marginal_geom && ((both_textured && out.reflectivity_corr < 0.25 && out.reflectivity_mad > 35.0) ||
                                      out.reflectivity_mad > 50.0);
                if (stark_level_mismatch || stark_pattern_mismatch || marginal_refl_mismatch) {
                    out.accepted = false;
                    out.rejected_by_reflectivity = true;
                }
            }
        }
        return out;
    }

    std::optional<PoseGraphEdge> tryLoopClosure(
        const std::vector<LidarKeyframe>& lidar_kfs,
        const size_t cur_id,
        const size_t min_kf_gap,
        const double max_xy_radius_m,
        IcpResult* icp_out,
        bool* had_candidate_out,
        const double max_dz_m,
        const double max_trans_corr_m,
        const std::vector<std::pair<size_t, size_t>>* existing_loops,
        const std::vector<uint8_t>* query_reflectivity) {
        if (had_candidate_out)
            *had_candidate_out = false;
        if (cur_id < min_kf_gap || cur_id >= lidar_kfs.size())
            return std::nullopt;

        auto isAlreadyLinked = [&](const size_t cand_j) -> bool {
            if (!existing_loops)
                return false;
            for (const auto& [a, b] : *existing_loops) {
                const size_t da = a > cand_j ? (a - cand_j) : (cand_j - a);
                const size_t db = b > cur_id ? (b - cur_id) : (cur_id - b);
                if (da <= 10 && db <= 4)
                    return true;
                const size_t da2 = a > cur_id ? (a - cur_id) : (cur_id - a);
                const size_t db2 = b > cand_j ? (b - cand_j) : (cand_j - b);
                if (da2 <= 4 && db2 <= 10)
                    return true;
            }
            return false;
        };

        const double max_d2 = max_xy_radius_m * max_xy_radius_m;
        std::vector<std::pair<double, size_t>> nearby;
        nearby.reserve(64);
        for (size_t j = 0; j + min_kf_gap <= cur_id; ++j) {
            if (isAlreadyLinked(j))
                continue;
            const Eigen::Vector3d d = lidar_kfs[cur_id].p_WI - lidar_kfs[j].p_WI;
            if (std::abs(d.z()) > max_dz_m)
                continue;
            const double d2 = d.x() * d.x() + d.y() * d.y();
            if (d2 < max_d2)
                nearby.emplace_back(d2, j);
        }
        if (nearby.empty())
            return std::nullopt;
        if (had_candidate_out)
            *had_candidate_out = true;
        std::sort(nearby.begin(), nearby.end());

        // Select up to 3 temporally separated candidate clusters (>= 15 KFs apart), reserving slots
        // for long-range revisits (gap >= 60 KFs) so local turnaround loops never crowd out true
        // global loop closures while keeping global sweep latency tight (~5-8 s).
        constexpr size_t kMaxCandidates = 3;
        constexpr size_t kClusterSepKf = 15;
        constexpr size_t kLongRangeGapKf = 60;
        std::vector<size_t> cand_js;
        cand_js.reserve(kMaxCandidates);

        auto tryAddCluster = [&](const size_t j) {
            for (const size_t prev : cand_js) {
                const size_t gap = j > prev ? (j - prev) : (prev - j);
                if (gap < kClusterSepKf)
                    return;
            }
            cand_js.push_back(j);
        };

        // Prioritize up to 2 nearest long-range clusters first.
        for (const auto& [d2, j] : nearby) {
            if (cur_id >= j + kLongRangeGapKf) {
                tryAddCluster(j);
                if (cand_js.size() >= 2)
                    break;
            }
        }
        // Fill remaining slots with nearest temporally distinct clusters overall.
        for (const auto& [d2, j] : nearby) {
            if (cand_js.size() >= kMaxCandidates)
                break;
            tryAddCluster(j);
        }

        std::optional<PoseGraphEdge> best_edge;
        IcpResult best_icp;
        IcpResult last_icp;
        for (const size_t cand_j : cand_js) {
            // Build local fine (0.25 m) and optional coarse (1.0 m) target submaps in cand_j's IMU frame.
            VoxelSurfelMap submap(0.25, 20, 0.08, 120'000);
            std::optional<VoxelSurfelMap> coarse_submap;
            if (max_trans_corr_m > 4.0)
                coarse_submap.emplace(1.0, 40, 0.15, 30'000);
            const Eigen::Matrix3d Rj_T = lidar_kfs[cand_j].R_WI.transpose();
            const Eigen::Vector3d& pj = lidar_kfs[cand_j].p_WI;
            const size_t j0 = cand_j > 5 ? cand_j - 5 : 0;
            const size_t j1 = std::min(lidar_kfs.size() - 1, cand_j + 5);
            double submap_z_sum = 0.0;
            size_t submap_z_cnt = 0;
            for (size_t k = j0; k <= j1; ++k) {
                const Eigen::Matrix3d R_jk = Rj_T * lidar_kfs[k].R_WI;
                const Eigen::Vector3d t_jk = Rj_T * (lidar_kfs[k].p_WI - pj);
                std::vector<Eigen::Vector3d> pts_j;
                pts_j.reserve(lidar_kfs[k].scan_imu_icp.size());
                for (const auto& pt : lidar_kfs[k].scan_imu_icp) {
                    const Eigen::Vector3d q = R_jk * pt + t_jk;
                    pts_j.push_back(q);
                    submap_z_sum += (lidar_kfs[k].R_WI * pt + lidar_kfs[k].p_WI).z();
                    ++submap_z_cnt;
                }
                const std::vector<uint8_t>* kf_refl =
                    (!lidar_kfs[k].scan_imu_icp_refl.empty() &&
                     lidar_kfs[k].scan_imu_icp_refl.size() == pts_j.size())
                        ? &lidar_kfs[k].scan_imu_icp_refl
                        : nullptr;
                submap.insert(pts_j, kf_refl);
                if (coarse_submap)
                    coarse_submap->insert(pts_j, kf_refl);
            }
            submap.finalizePlanes();
            if (coarse_submap)
                coarse_submap->finalizePlanes();

            const std::vector<uint8_t>* cur_refl =
                (query_reflectivity != nullptr &&
                 query_reflectivity->size() == lidar_kfs[cur_id].scan_imu_icp.size())
                    ? query_reflectivity
                    : ((!lidar_kfs[cur_id].scan_imu_icp_refl.empty() &&
                        lidar_kfs[cur_id].scan_imu_icp_refl.size() == lidar_kfs[cur_id].scan_imu_icp.size())
                           ? &lidar_kfs[cur_id].scan_imu_icp_refl
                           : nullptr);

            const Eigen::Matrix3d init_R = Rj_T * lidar_kfs[cur_id].R_WI;
            const Eigen::Vector3d init_t = Rj_T * (lidar_kfs[cur_id].p_WI - pj);
            const double rot_gate = max_trans_corr_m > 4.0 ? 0.35 : 0.28;

            auto attemptIcpFrom = [&](const Eigen::Matrix3d& start_R, const Eigen::Vector3d& start_t) -> IcpResult {
                Eigen::Matrix3d seed_R = start_R;
                Eigen::Vector3d seed_t = start_t;
                bool coarse_seeded = false;
                if (coarse_submap && coarse_submap->voxelCount() >= 40) {
                    const auto coarse = runPointToPlaneIcp(
                        *coarse_submap, lidar_kfs[cur_id].scan_imu_icp, start_R, start_t,
                        max_trans_corr_m, rot_gate, cur_refl);
                    if (coarse.t_target_from_src.allFinite() &&
                        (coarse.t_target_from_src - init_t).norm() < max_trans_corr_m &&
                        engine::logSO3(init_R.transpose() * coarse.R_target_from_src).norm() < rot_gate) {
                        seed_R = coarse.R_target_from_src;
                        seed_t = coarse.t_target_from_src;
                        coarse_seeded = true;
                    }
                }
                const double fine_trans_gate = coarse_seeded ? std::min(max_trans_corr_m, 4.0) : max_trans_corr_m;
                auto res = runPointToPlaneIcp(
                    submap, lidar_kfs[cur_id].scan_imu_icp, seed_R, seed_t,
                    fine_trans_gate, rot_gate, cur_refl);
                // Enforce total displacement gate relative to original odometry init_R/init_t.
                if (res.accepted) {
                    const double tot_t = (res.t_target_from_src - init_t).norm();
                    const double tot_r = engine::logSO3(init_R.transpose() * res.R_target_from_src).norm();
                    if (tot_t >= max_trans_corr_m || tot_r >= rot_gate)
                        res.accepted = false;
                }
                return res;
            };

            auto icp = attemptIcpFrom(init_R, init_t);

            // If vertical drift exceeds the coarse ICP capture radius (~3 m), retry once with a
            // Z-centroid-aligned seed while still enforcing the strict total displacement and
            // tight verification gates relative to original (init_R, init_t).
            if (!icp.accepted && max_trans_corr_m > 4.0 && submap_z_cnt > 100 &&
                !lidar_kfs[cur_id].scan_imu_icp.empty()) {
                double src_z_sum = 0.0;
                for (const auto& pt : lidar_kfs[cur_id].scan_imu_icp)
                    src_z_sum += (lidar_kfs[cur_id].R_WI * pt + lidar_kfs[cur_id].p_WI).z();
                const double submap_z_mean = submap_z_sum / double(submap_z_cnt);
                const double src_z_mean = src_z_sum / double(lidar_kfs[cur_id].scan_imu_icp.size());
                const double dz_world = std::clamp(submap_z_mean - src_z_mean, -max_dz_m, max_dz_m);
                if (std::abs(dz_world) > 1.2) {
                    const Eigen::Vector3d shifted_t = init_t + Rj_T * Eigen::Vector3d(0.0, 0.0, dz_world);
                    const auto retry = attemptIcpFrom(init_R, shifted_t);
                    if (retry.accepted)
                        icp = retry;
                }
            }

            last_icp = icp;
            if (!icp.accepted)
                continue;
            if (!best_edge ||
                icp.inlier_ratio > best_icp.inlier_ratio + 1e-4 ||
                (std::abs(icp.inlier_ratio - best_icp.inlier_ratio) <= 1e-4 && icp.median_res < best_icp.median_res)) {
                PoseGraphEdge le;
                le.from = cand_j;
                le.to = cur_id;
                le.R_from_to = icp.R_target_from_src;
                le.t_from_to = icp.t_target_from_src;
                le.info_r = 1.0 / (0.006 * 0.006);
                le.info_t = 1.0 / (0.020 * 0.020);
                le.is_loop = true;
                best_edge = le;
                best_icp = icp;
            }
        }
        if (icp_out)
            *icp_out = best_edge ? best_icp : last_icp;
        return best_edge;
    }

    PoseGraphEdge makeOdometryEdge(
        const LidarKeyframe& prev,
        const LidarKeyframe& cur) {
        PoseGraphEdge oe;
        oe.from = prev.id;
        oe.to = cur.id;
        oe.R_from_to = prev.R_WI.transpose() * cur.R_WI;
        oe.t_from_to = prev.R_WI.transpose() * (cur.p_WI - prev.p_WI);
        const double step_dist = oe.t_from_to.norm();
        const double step_rot = engine::logSO3(oe.R_from_to).norm();
        const bool span_degen = cur.has_degenerate_scan;
        const double span_rmse = cur.span_mean_rmse_m > 0.0 ? cur.span_mean_rmse_m : 0.065;
        const double rmse_scale = std::clamp(span_rmse / 0.065, 0.75, 2.5);
        const double overlap_scale =
            (cur.span_min_inlier_ratio > 0.0 && cur.span_min_inlier_ratio < 0.45)
                ? std::clamp(0.45 / std::max(cur.span_min_inlier_ratio, 0.15), 1.0, 2.5)
                : 1.0;
        const double qual = rmse_scale * overlap_scale;
        const double sigma_r =
            std::max(0.0022, 0.0018 * step_dist + 0.0025 * step_rot) * qual * (span_degen ? 2.5 : 1.0);
        const double sigma_t = std::max(0.012, 0.010 * step_dist) * qual * (span_degen ? 4.0 : 1.0);
        oe.info_r = 1.0 / (sigma_r * sigma_r);
        oe.info_t = 1.0 / (sigma_t * sigma_t);

        if (cur.has_rel_cov && cur.rel_cov_6x6.allFinite()) {
            // Combine calibrated baseline floor with directional IESKF state-clone relative
            // covariance so weak axes absorb drift while well-constrained indoor axes stay rigid.
            constexpr double kIeskfCovScale = 1.0;
            Eigen::Matrix<double, 6, 6> Sigma_total = Eigen::Matrix<double, 6, 6>::Zero();
            Sigma_total.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * (sigma_r * sigma_r);
            Sigma_total.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * (sigma_t * sigma_t);
            Sigma_total += kIeskfCovScale * 0.5 * (cur.rel_cov_6x6 + cur.rel_cov_6x6.transpose());
            Sigma_total = 0.5 * (Sigma_total + Sigma_total.transpose());
            const Eigen::Matrix<double, 6, 6> I6 = Eigen::Matrix<double, 6, 6>::Identity();
            const Eigen::Matrix<double, 6, 6> info = Sigma_total.ldlt().solve(I6);
            if (info.allFinite()) {
                oe.info_6x6 = 0.5 * (info + info.transpose());
                oe.use_info_6x6 = true;
            }
        }
        oe.is_loop = false;
        return oe;
    }

    size_t pruneInconsistentLoopEdges(
        const std::vector<Eigen::Matrix3d>& R_list,
        const std::vector<Eigen::Vector3d>& p_list,
        std::vector<PoseGraphEdge>& edges,
        const double max_trans_err_m,
        const double max_rot_err_rad) {
        const size_t N = R_list.size();
        size_t pruned = 0;
        edges.erase(
            std::remove_if(edges.begin(), edges.end(), [&](const PoseGraphEdge& e) {
                if (!e.is_loop || e.from >= N || e.to >= N)
                    return false;
                const Eigen::Matrix3d RiT = R_list[e.from].transpose();
                const Eigen::Vector3d er = engine::logSO3(e.R_from_to.transpose() * RiT * R_list[e.to]);
                const Eigen::Vector3d et = RiT * (p_list[e.to] - p_list[e.from]) - e.t_from_to;
                if (et.norm() > max_trans_err_m || er.norm() > max_rot_err_rad) {
                    ++pruned;
                    return true;
                }
                return false;
            }),
            edges.end());
        return pruned;
    }

    size_t pruneInconsistentGnssPriors(
        const std::vector<Eigen::Matrix3d>& R_list,
        const std::vector<Eigen::Vector3d>& p_list,
        std::vector<GnssPriorFactor>& gnss_priors,
        const double max_horiz_err_m,
        const double max_vert_err_m,
        const double max_sigma_mult,
        const size_t min_remaining) {
        const size_t N = R_list.size();
        if (gnss_priors.size() <= min_remaining || N == 0)
            return 0;

        std::vector<GnssPriorFactor> kept;
        kept.reserve(gnss_priors.size());
        size_t pruned = 0;
        for (const auto& g : gnss_priors) {
            if (g.kf_id >= N || !g.p_world_target.allFinite() || !g.R_enu_from_world.allFinite()) {
                ++pruned;
                continue;
            }
            const bool has_lever = g.lever_arm_imu.squaredNorm() > 1e-12;
            const Eigen::Vector3d p_ant_w =
                has_lever ? Eigen::Vector3d(p_list[g.kf_id] + R_list[g.kf_id] * g.lever_arm_imu)
                          : p_list[g.kf_id];
            const Eigen::Vector3d err_enu = g.R_enu_from_world * (p_ant_w - g.p_world_target);
            const double se_raw = g.sigma_e_m > 0.0 ? g.sigma_e_m : g.sigma_h_m;
            const double sn_raw = g.sigma_n_m > 0.0 ? g.sigma_n_m : g.sigma_h_m;
            const double se = std::hypot(se_raw, 0.020);
            const double sn = std::hypot(sn_raw, 0.020);
            const double sv = std::hypot(g.sigma_v_m, 0.035);
            const double horiz_tol = std::max(max_horiz_err_m, max_sigma_mult * std::max(se, sn));
            const double vert_tol = std::max(max_vert_err_m, max_sigma_mult * sv);
            const bool bad_h = err_enu.head<2>().norm() > horiz_tol;
            const bool bad_v = g.use_vertical && g.sigma_v_m > 0.0 && std::abs(err_enu.z()) > vert_tol;
            if (bad_h || bad_v) {
                ++pruned;
                continue;
            }
            kept.push_back(g);
        }
        if (pruned == 0 || kept.size() < min_remaining)
            return 0;
        gnss_priors.swap(kept);
        return pruned;
    }

    void optimizePoseGraph(
        std::vector<Eigen::Matrix3d>& R_list,
        std::vector<Eigen::Vector3d>& p_list,
        const std::vector<PoseGraphEdge>& edges,
        const std::vector<Eigen::Vector3d>& gravity_body_down,
        const std::vector<uint8_t>* has_gravity_obs,
        const std::vector<GnssPriorFactor>* gnss_priors,
        const bool warm_start) {
        const size_t N = R_list.size();
        if (N < 3 || edges.empty())
            return;
        const int dim = int(6 * N);

        size_t valid_gnss_count = 0;
        bool any_gnss_vertical = false;
        if (gnss_priors != nullptr) {
            for (const auto& g : *gnss_priors) {
                const double se = g.sigma_e_m > 0.0 ? g.sigma_e_m : g.sigma_h_m;
                const double sn = g.sigma_n_m > 0.0 ? g.sigma_n_m : g.sigma_h_m;
                if (g.kf_id < N && se > 0.0 && sn > 0.0 && g.p_world_target.allFinite() &&
                    g.R_enu_from_world.allFinite()) {
                    ++valid_gnss_count;
                    if (g.use_vertical && g.sigma_v_m > 0.0)
                        any_gnss_vertical = true;
                }
            }
        }
        bool any_gravity_obs = false;
        for (size_t i = 0; i < N; ++i) {
            if (has_gravity_obs && (i >= has_gravity_obs->size() || (*has_gravity_obs)[i] == 0))
                continue;
            if (i < gravity_body_down.size() && gravity_body_down[i].squaredNorm() >= 0.5) {
                any_gravity_obs = true;
                break;
            }
        }

        const Eigen::Matrix3d R0_anchor = R_list[0];
        const Eigen::Vector3d p0_anchor = p_list[0];
        const Eigen::Vector3d u0_world_up_body = R0_anchor.transpose() * Eigen::Vector3d::UnitZ();
        std::vector<Eigen::Vector3d> init_body_up(N);
        for (size_t i = 0; i < N; ++i)
            init_body_up[i] = R_list[i].transpose() * Eigen::Vector3d::UnitZ();

        constexpr double kWGravBase = 1.0 / (0.02 * 0.02);
        constexpr double kGravCauchy = 0.05 * 0.05;
        const size_t grav_start = (valid_gnss_count < 3) ? 1 : 0;

        auto evalObjective = [&](const std::vector<Eigen::Matrix3d>& R_cur,
                                 const std::vector<Eigen::Vector3d>& p_cur,
                                 const double loop_cauchy,
                                 const double gnss_cauchy,
                                 const double w_tilt_init) -> double {
            double cost = 0.0;
            if (valid_gnss_count < 3) {
                const Eigen::Vector3d er0 = engine::logSO3(R0_anchor.transpose() * R_cur[0]);
                const Eigen::Vector3d ep0 = p_cur[0] - p0_anchor;
                cost += 0.5 * 1e9 * (er0.squaredNorm() + ep0.squaredNorm());
            } else {
                if (!any_gravity_obs) {
                    const Eigen::Vector3d e_tilt = R_cur[0] * u0_world_up_body - Eigen::Vector3d::UnitZ();
                    cost += 0.5 * 1e6 * e_tilt.squaredNorm();
                }
                if (!any_gnss_vertical) {
                    const double ez0 = p_cur[0].z() - p0_anchor.z();
                    cost += 0.5 * 1e9 * ez0 * ez0;
                }
                const Eigen::Vector3d er0 = engine::logSO3(R0_anchor.transpose() * R_cur[0]);
                const Eigen::Vector3d ep0 = p_cur[0] - p0_anchor;
                cost += 0.5 * 1e-3 * (er0.squaredNorm() + ep0.squaredNorm());
            }
            if (w_tilt_init > 0.0) {
                for (size_t i = 0; i < N; ++i) {
                    const Eigen::Vector3d et = R_cur[i] * init_body_up[i] - Eigen::Vector3d::UnitZ();
                    cost += 0.5 * w_tilt_init * et.squaredNorm();
                }
            }

            for (size_t i = grav_start; i < N; ++i) {
                if (has_gravity_obs && (i >= has_gravity_obs->size() || (*has_gravity_obs)[i] == 0))
                    continue;
                if (i >= gravity_body_down.size() || gravity_body_down[i].squaredNorm() < 0.5)
                    continue;
                const Eigen::Vector3d err = R_cur[i] * gravity_body_down[i] - Eigen::Vector3d(0.0, 0.0, -1.0);
                cost += 0.5 * kWGravBase * kGravCauchy * std::log1p(err.squaredNorm() / kGravCauchy);
            }

            if (gnss_priors != nullptr && valid_gnss_count > 0) {
                for (const auto& g : *gnss_priors) {
                    const double se_raw = g.sigma_e_m > 0.0 ? g.sigma_e_m : g.sigma_h_m;
                    const double sn_raw = g.sigma_n_m > 0.0 ? g.sigma_n_m : g.sigma_h_m;
                    if (g.kf_id >= N || !(se_raw > 0.0) || !(sn_raw > 0.0) || !g.p_world_target.allFinite() ||
                        !g.R_enu_from_world.allFinite()) {
                        continue;
                    }
                    const double se = std::hypot(se_raw, 0.020);
                    const double sn = std::hypot(sn_raw, 0.020);
                    const double sv = std::hypot(g.sigma_v_m, 0.035);
                    const double we = 1.0 / (se * se);
                    const double wn = 1.0 / (sn * sn);
                    const double wv = (g.use_vertical && g.sigma_v_m > 0.0) ? (1.0 / (sv * sv)) : 0.0;
                    const bool has_lever = g.lever_arm_imu.squaredNorm() > 1e-12;
                    const Eigen::Vector3d p_ant_w = has_lever
                                                        ? Eigen::Vector3d(p_cur[g.kf_id] + R_cur[g.kf_id] * g.lever_arm_imu)
                                                        : p_cur[g.kf_id];
                    const Eigen::Vector3d err_enu = g.R_enu_from_world * (p_ant_w - g.p_world_target);
                    const double chi2 = we * err_enu.x() * err_enu.x() + wn * err_enu.y() * err_enu.y() +
                                        wv * err_enu.z() * err_enu.z();
                    cost += 0.5 * gnss_cauchy * std::log1p(chi2 / gnss_cauchy);
                }
            }

            for (const auto& e : edges) {
                const Eigen::Matrix3d RiT = R_cur[e.from].transpose();
                const Eigen::Vector3d er = engine::logSO3(e.R_from_to.transpose() * RiT * R_cur[e.to]);
                const Eigen::Vector3d et = RiT * (p_cur[e.to] - p_cur[e.from]) - e.t_from_to;
                double n2 = 0.0;
                if (e.use_info_6x6) {
                    Eigen::Matrix<double, 6, 1> err;
                    err.head<3>() = er;
                    err.tail<3>() = et;
                    n2 = std::max(0.0, double(err.transpose() * e.info_6x6 * err));
                } else {
                    n2 = e.info_r * er.squaredNorm() + e.info_t * et.squaredNorm();
                }
                if (e.is_loop)
                    cost += 0.5 * loop_cauchy * std::log1p(n2 / loop_cauchy);
                else
                    cost += 0.5 * n2;
            }
            return cost;
        };

        // Progressive gravity-constrained GNC stages: on fresh GNSS-anchored solves, first align
        // global (x, y, z, yaw) while holding initial world roll/pitch softly, then release full
        // 6-DOF refinement governed by odometry covariance, static gravity, loops, and RTK.
        struct GncStage {
            double loop_cauchy;
            double gnss_cauchy;
            double w_tilt_init;
            int max_iters;
        };
        const double init_tilt_w = (!warm_start && valid_gnss_count >= 3) ? 1e4 : 0.0;
        const std::vector<GncStage> stages = warm_start
                                                 ? std::vector<GncStage>{{100.0, 36.0, 0.0, 10},
                                                                         {25.0, 9.0, 0.0, 14}}
                                                 : std::vector<GncStage>{{1e5, 1e5, init_tilt_w, 8},
                                                                         {2500.0, 400.0, 0.0, 8},
                                                                         {100.0, 36.0, 0.0, 10},
                                                                         {25.0, 9.0, 0.0, 14}};

        std::vector<Eigen::Triplet<double>> triplets;
        triplets.reserve(edges.size() * 144 + N * 36 + valid_gnss_count * 36 + 36);
        std::vector<Eigen::Matrix3d> R_trial(N);
        std::vector<Eigen::Vector3d> p_trial(N);

        for (const auto& stage : stages) {
            const double loop_cauchy = stage.loop_cauchy;
            const double gnss_cauchy = stage.gnss_cauchy;
            const double w_tilt_init = stage.w_tilt_init;
            double cur_cost = evalObjective(R_list, p_list, loop_cauchy, gnss_cauchy, w_tilt_init);
            double lambda = 1e-4;

            for (int iter = 0; iter < stage.max_iters; ++iter) {
                triplets.clear();
                Eigen::VectorXd b = Eigen::VectorXd::Zero(dim);

                auto addBlock = [&](const int bi, const int bj, const Eigen::Matrix<double, 6, 6>& M) {
                    for (int r = 0; r < 6; ++r)
                        for (int c = 0; c < 6; ++c)
                            if (M(r, c) != 0.0)
                                triplets.emplace_back(bi + r, bj + c, M(r, c));
                };

                if (valid_gnss_count < 3) {
                    // Anchor keyframe 0 tightly when no absolute RTK position gauge is active.
                    const Eigen::Vector3d er0 = engine::logSO3(R0_anchor.transpose() * R_list[0]);
                    const Eigen::Matrix3d Jr0 = rightJacobianInverseSO3(er0);
                    const Eigen::Matrix3d Hr0 = 1e9 * (Jr0.transpose() * Jr0);
                    const Eigen::Vector3d gr0 = 1e9 * (Jr0.transpose() * er0);
                    for (int r = 0; r < 3; ++r) {
                        b(r) += gr0(r);
                        for (int c = 0; c < 3; ++c)
                            if (Hr0(r, c) != 0.0)
                                triplets.emplace_back(r, c, Hr0(r, c));
                    }
                    const Eigen::Vector3d ep0 = p_list[0] - p0_anchor;
                    for (int k = 0; k < 3; ++k) {
                        triplets.emplace_back(3 + k, 3 + k, 1e9);
                        b(3 + k) += 1e9 * ep0(k);
                    }
                } else {
                    // RTK position priors constrain global translation and yaw; keep rank-aware world-frame
                    // gauge anchors only for unconstrained DOFs (world tilt if no gravity obs, world Z if 2D).
                    if (!any_gravity_obs) {
                        const Eigen::Vector3d e_tilt = R_list[0] * u0_world_up_body - Eigen::Vector3d::UnitZ();
                        const Eigen::Matrix3d J_t = -R_list[0] * engine::skew(u0_world_up_body);
                        const Eigen::Matrix3d H_t = 1e6 * (J_t.transpose() * J_t);
                        const Eigen::Vector3d g_t = 1e6 * (J_t.transpose() * e_tilt);
                        for (int r = 0; r < 3; ++r) {
                            b(r) += g_t(r);
                            for (int c = 0; c < 3; ++c)
                                if (H_t(r, c) != 0.0)
                                    triplets.emplace_back(r, c, H_t(r, c));
                        }
                    }
                    if (!any_gnss_vertical) {
                        triplets.emplace_back(5, 5, 1e9);
                        b(5) += 1e9 * (p_list[0].z() - p0_anchor.z());
                    }
                    const Eigen::Vector3d er0 = engine::logSO3(R0_anchor.transpose() * R_list[0]);
                    const Eigen::Vector3d ep0 = p_list[0] - p0_anchor;
                    for (int k = 0; k < 3; ++k) {
                        triplets.emplace_back(k, k, 1e-3);
                        b(k) += 1e-3 * er0(k);
                        triplets.emplace_back(3 + k, 3 + k, 1e-3);
                        b(3 + k) += 1e-3 * ep0(k);
                    }
                }

                if (w_tilt_init > 0.0) {
                    for (size_t i = 0; i < N; ++i) {
                        const Eigen::Vector3d et = R_list[i] * init_body_up[i] - Eigen::Vector3d::UnitZ();
                        const Eigen::Matrix3d J_t = -R_list[i] * engine::skew(init_body_up[i]);
                        const Eigen::Matrix3d H_t = w_tilt_init * (J_t.transpose() * J_t);
                        const Eigen::Vector3d g_t = w_tilt_init * (J_t.transpose() * et);
                        const int bi = int(6 * i);
                        for (int r = 0; r < 3; ++r) {
                            b(bi + r) += g_t(r);
                            for (int c = 0; c < 3; ++c) {
                                if (H_t(r, c) != 0.0)
                                    triplets.emplace_back(bi + r, bi + c, H_t(r, c));
                            }
                        }
                    }
                }

                // Gravity tilt anchor preserving Z-up leveling on keyframes with genuinely calm IMU gravity.
                for (size_t i = grav_start; i < N; ++i) {
                    if (has_gravity_obs && (i >= has_gravity_obs->size() || (*has_gravity_obs)[i] == 0))
                        continue;
                    if (i >= gravity_body_down.size() || gravity_body_down[i].squaredNorm() < 0.5)
                        continue;
                    const Eigen::Vector3d z_w = R_list[i] * gravity_body_down[i];
                    const Eigen::Vector3d err = z_w - Eigen::Vector3d(0.0, 0.0, -1.0);
                    const double w_rob = kGravCauchy / (kGravCauchy + err.squaredNorm());
                    const double w_grav = kWGravBase * w_rob;
                    const Eigen::Matrix3d J_r = -R_list[i] * engine::skew(gravity_body_down[i]);
                    const Eigen::Matrix3d H_rr = w_grav * (J_r.transpose() * J_r);
                    const Eigen::Vector3d g_r = w_grav * (J_r.transpose() * err);
                    const int bi = int(6 * i);
                    for (int r = 0; r < 3; ++r) {
                        b(bi + r) += g_r(r);
                        for (int c = 0; c < 3; ++c)
                            if (H_rr(r, c) != 0.0)
                                triplets.emplace_back(bi + r, bi + c, H_rr(r, c));
                    }
                }

                // Optional RTK GNSS antenna-phase-center priors with lever arm, anisotropic ENU diagonal
                // information (we, wn, wv), and graduated Cauchy GNC reweighting.
                if (gnss_priors != nullptr && valid_gnss_count > 0) {
                    for (const auto& g : *gnss_priors) {
                        const double se_raw = g.sigma_e_m > 0.0 ? g.sigma_e_m : g.sigma_h_m;
                        const double sn_raw = g.sigma_n_m > 0.0 ? g.sigma_n_m : g.sigma_h_m;
                        if (g.kf_id >= N || !(se_raw > 0.0) || !(sn_raw > 0.0) || !g.p_world_target.allFinite() ||
                            !g.R_enu_from_world.allFinite()) {
                            continue;
                        }
                        const double se = std::hypot(se_raw, 0.020);
                        const double sn = std::hypot(sn_raw, 0.020);
                        const double sv = std::hypot(g.sigma_v_m, 0.035);
                        const double we = 1.0 / (se * se);
                        const double wn = 1.0 / (sn * sn);
                        const double wv = (g.use_vertical && g.sigma_v_m > 0.0) ? (1.0 / (sv * sv)) : 0.0;
                        const Eigen::Matrix3d& Ri = R_list[g.kf_id];
                        const bool has_lever = g.lever_arm_imu.squaredNorm() > 1e-12;
                        const Eigen::Vector3d p_ant_w = has_lever
                                                            ? Eigen::Vector3d(p_list[g.kf_id] + Ri * g.lever_arm_imu)
                                                            : p_list[g.kf_id];
                        const Eigen::Vector3d err_w = p_ant_w - g.p_world_target;
                        const Eigen::Vector3d err_enu = g.R_enu_from_world * err_w;
                        const double chi2 = we * err_enu.x() * err_enu.x() + wn * err_enu.y() * err_enu.y() +
                                            wv * err_enu.z() * err_enu.z();
                        const double w_gnc = gnss_cauchy / (gnss_cauchy + chi2);

                        Eigen::Matrix3d W_enu = Eigen::Matrix3d::Zero();
                        W_enu(0, 0) = we * w_gnc;
                        W_enu(1, 1) = wn * w_gnc;
                        W_enu(2, 2) = wv * w_gnc;
                        const Eigen::Matrix3d W_w = g.R_enu_from_world.transpose() * W_enu * g.R_enu_from_world;
                        const int bi = int(6 * g.kf_id);
                        if (!has_lever) {
                            const Eigen::Vector3d g_p = W_w * err_w;
                            for (int r = 0; r < 3; ++r) {
                                b(bi + 3 + r) += g_p(r);
                                for (int c = 0; c < 3; ++c) {
                                    if (W_w(r, c) != 0.0)
                                        triplets.emplace_back(bi + 3 + r, bi + 3 + c, W_w(r, c));
                                }
                            }
                        } else {
                            Eigen::Matrix<double, 3, 6> J_g;
                            J_g.block<3, 3>(0, 0) = -Ri * engine::skew(g.lever_arm_imu);
                            J_g.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity();
                            const Eigen::Matrix<double, 6, 6> H_g = J_g.transpose() * W_w * J_g;
                            const Eigen::Matrix<double, 6, 1> grad_g = J_g.transpose() * (W_w * err_w);
                            addBlock(bi, bi, H_g);
                            b.segment<6>(bi) += grad_g;
                        }
                    }
                }

                for (const auto& e : edges) {
                    const Eigen::Matrix3d& Ri = R_list[e.from];
                    const Eigen::Vector3d& pi = p_list[e.from];
                    const Eigen::Matrix3d& Rj = R_list[e.to];
                    const Eigen::Vector3d& pj = p_list[e.to];

                    const Eigen::Matrix3d RiT = Ri.transpose();
                    const Eigen::Matrix3d dR = e.R_from_to.transpose() * RiT * Rj;
                    const Eigen::Vector3d er = engine::logSO3(dR);
                    const Eigen::Vector3d dp_local = RiT * (pj - pi);
                    const Eigen::Vector3d et = dp_local - e.t_from_to;

                    Eigen::Matrix<double, 6, 1> err;
                    err.head<3>() = er;
                    err.tail<3>() = et;

                    double robust_w = 1.0;
                    if (e.is_loop) {
                        const double n2 =
                            e.use_info_6x6 ? std::max(0.0, double(err.transpose() * e.info_6x6 * err))
                                           : (e.info_r * er.squaredNorm() + e.info_t * et.squaredNorm());
                        robust_w = loop_cauchy / (loop_cauchy + n2);
                    }

                    // Exact SO(3) right-Jacobian inverse for rotational residuals.
                    const Eigen::Matrix3d Jr_inv = rightJacobianInverseSO3(er);
                    Eigen::Matrix<double, 6, 6> Ji = Eigen::Matrix<double, 6, 6>::Zero();
                    Eigen::Matrix<double, 6, 6> Jj = Eigen::Matrix<double, 6, 6>::Zero();
                    Ji.block<3, 3>(0, 0) = -Jr_inv * (Rj.transpose() * Ri);
                    Ji.block<3, 3>(3, 0) = engine::skew(dp_local);
                    Ji.block<3, 3>(3, 3) = -RiT;
                    Jj.block<3, 3>(0, 0) = Jr_inv;
                    Jj.block<3, 3>(3, 3) = RiT;

                    Eigen::Matrix<double, 6, 6> W = Eigen::Matrix<double, 6, 6>::Zero();
                    if (e.use_info_6x6) {
                        W = e.info_6x6 * robust_w;
                    } else {
                        W.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * (e.info_r * robust_w);
                        W.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * (e.info_t * robust_w);
                    }

                    const Eigen::Matrix<double, 6, 6> Hii = Ji.transpose() * W * Ji;
                    const Eigen::Matrix<double, 6, 6> Hij = Ji.transpose() * W * Jj;
                    const Eigen::Matrix<double, 6, 6> Hjj = Jj.transpose() * W * Jj;
                    const Eigen::Matrix<double, 6, 1> gi = Ji.transpose() * W * err;
                    const Eigen::Matrix<double, 6, 1> gj = Jj.transpose() * W * err;

                    const int bi = int(6 * e.from);
                    const int bj = int(6 * e.to);
                    addBlock(bi, bi, Hii);
                    addBlock(bi, bj, Hij);
                    addBlock(bj, bi, Hij.transpose());
                    addBlock(bj, bj, Hjj);
                    b.segment<6>(bi) += gi;
                    b.segment<6>(bj) += gj;
                }

                Eigen::SparseMatrix<double> H_base(dim, dim);
                H_base.setFromTriplets(triplets.begin(), triplets.end());
                Eigen::VectorXd diag_scale(dim);
                for (int k = 0; k < dim; ++k)
                    diag_scale(k) = std::max(1.0, H_base.coeff(k, k));

                // Levenberg-Marquardt backtracking with strict objective-descent verification.
                bool accepted = false;
                double max_step = 0.0;
                for (int lm_try = 0; lm_try < 6; ++lm_try) {
                    Eigen::SparseMatrix<double> H_lm = H_base;
                    for (int k = 0; k < dim; ++k)
                        H_lm.coeffRef(k, k) += lambda * diag_scale(k) + 1e-6;

                    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
                    solver.compute(H_lm);
                    if (solver.info() != Eigen::Success) {
                        lambda = std::min(1e7, lambda * 10.0);
                        continue;
                    }
                    const Eigen::VectorXd dx = solver.solve(-b);
                    if (solver.info() != Eigen::Success || !dx.allFinite()) {
                        lambda = std::min(1e7, lambda * 10.0);
                        continue;
                    }

                    max_step = 0.0;
                    for (size_t i = 0; i < N; ++i) {
                        const Eigen::Vector3d dth = dx.segment<3>(int(6 * i));
                        const Eigen::Vector3d dp = dx.segment<3>(int(6 * i + 3));
                        R_trial[i] = engine::orthonormalizeSO3(R_list[i] * engine::expSO3(dth));
                        p_trial[i] = p_list[i] + dp;
                        max_step = std::max(max_step, std::max(dth.norm(), dp.norm()));
                    }

                    const double trial_cost = evalObjective(R_trial, p_trial, loop_cauchy, gnss_cauchy, w_tilt_init);
                    if (std::isfinite(trial_cost) && trial_cost <= cur_cost + 1e-9) {
                        R_list.swap(R_trial);
                        p_list.swap(p_trial);
                        cur_cost = trial_cost;
                        lambda = std::max(1e-6, lambda * 0.35);
                        accepted = true;
                        break;
                    }
                    lambda = std::min(1e7, lambda * 5.0);
                }

                if (!accepted || max_step < 1e-5)
                    break;
            }
        }
    }

    void warpPoseWithKeyframeCorrections(
        const std::vector<LidarKeyframe>& lidar_kfs,
        const std::vector<Eigen::Matrix3d>& R_orig,
        const std::vector<Eigen::Vector3d>& p_orig,
        const std::vector<Eigen::Matrix3d>& R_opt,
        const std::vector<Eigen::Vector3d>& p_opt,
        const uint64_t t_ns,
        Eigen::Matrix3d& R_io,
        Eigen::Vector3d& p_io) {
        if (lidar_kfs.empty())
            return;
        const auto it = std::lower_bound(lidar_kfs.begin(), lidar_kfs.end(), t_ns,
                                         [](const LidarKeyframe& k, uint64_t t) { return k.t_ns < t; });
        size_t i0 = 0, i1 = 0;
        double alpha = 0.0;
        if (it == lidar_kfs.begin()) {
            i0 = i1 = 0;
        } else if (it == lidar_kfs.end()) {
            i0 = i1 = lidar_kfs.size() - 1;
        } else {
            i1 = size_t(it - lidar_kfs.begin());
            i0 = i1 - 1;
            const double den = double(lidar_kfs[i1].t_ns - lidar_kfs[i0].t_ns);
            alpha = den > 0.0 ? std::clamp(double(t_ns - lidar_kfs[i0].t_ns) / den, 0.0, 1.0) : 0.0;
        }
        const Eigen::Matrix3d dR0 = R_opt[i0] * R_orig[i0].transpose();
        const Eigen::Vector3d dt0 = p_opt[i0] - dR0 * p_orig[i0];
        if (i0 == i1 || alpha <= 1e-12) {
            R_io = engine::orthonormalizeSO3(dR0 * R_io);
            p_io = dR0 * p_io + dt0;
            return;
        }
        const Eigen::Matrix3d dR1 = R_opt[i1] * R_orig[i1].transpose();
        const Eigen::Vector3d dt1 = p_opt[i1] - dR1 * p_orig[i1];
        if (alpha >= 1.0 - 1e-12) {
            R_io = engine::orthonormalizeSO3(dR1 * R_io);
            p_io = dR1 * p_io + dt1;
            return;
        }

        // Exact SE(3) geodesic interpolation: C(alpha) = C_0 * Exp(alpha * Log(C_0^{-1} * C_1)).
        const Eigen::Matrix3d R_rel = dR0.transpose() * dR1;
        const Eigen::Vector3d t_rel = dR0.transpose() * (dt1 - dt0);
        const Eigen::Vector3d omega = engine::logSO3(R_rel);
        const Eigen::Vector3d v = leftJacobianInverseSO3(omega) * t_rel;

        const Eigen::Vector3d a_omega = alpha * omega;
        const Eigen::Matrix3d R_step = engine::expSO3(a_omega);
        const Eigen::Vector3d t_step = leftJacobianSO3(a_omega) * (alpha * v);

        const Eigen::Matrix3d dR = engine::orthonormalizeSO3(dR0 * R_step);
        const Eigen::Vector3d dt = dR0 * t_step + dt0;
        R_io = engine::orthonormalizeSO3(dR * R_io);
        p_io = dR * p_io + dt;
    }

    void accumulateKeyframeGravity(
        LidarKeyframe& kf,
        const Eigen::Matrix3d& scan_R_WI,
        const Eigen::Vector3d& scan_body_up) {
        const double norm = scan_body_up.norm();
        if (!(norm > 1e-3) || !scan_body_up.allFinite() || !scan_R_WI.allFinite())
            return;
        const Eigen::Vector3d g_kf_down = kf.R_WI.transpose() * (scan_R_WI * (-scan_body_up / norm));
        if (!g_kf_down.allFinite())
            return;
        kf.gravity_body_down_sum += g_kf_down;
        ++kf.gravity_obs_count;
        const double sum_norm = kf.gravity_body_down_sum.norm();
        if (sum_norm > 1e-3) {
            kf.gravity_body_down = kf.gravity_body_down_sum / sum_norm;
            kf.has_gravity_obs = true;
        }
    }

    GravityLevelingResult applyGlobalGravityLeveling(
        const std::vector<CalmImuGravitySample>& calm_samples,
        std::vector<TimedPose>& continuous_poses,
        std::vector<LidarKeyframe>& lidar_kfs,
        std::vector<CapturedRigPair>& rig_pairs,
        const uint64_t pose_interp_tolerance_ns) {
        GravityLevelingResult res;
        if (calm_samples.size() < 20 || continuous_poses.empty())
            return res;

        Eigen::Vector3d g_up_sum = Eigen::Vector3d::Zero();
        size_t g_used = 0;
        for (const auto& gs : calm_samples) {
            Eigen::Matrix3d R_w;
            Eigen::Vector3d p_w;
            if (!interpolatePose(continuous_poses, gs.t_ns, R_w, p_w, pose_interp_tolerance_ns))
                continue;
            const Eigen::Vector3d u_w = R_w * gs.body_up;
            if (u_w.allFinite()) {
                g_up_sum += u_w;
                ++g_used;
            }
        }
        res.samples_used = g_used;
        if (g_used < 20 || g_up_sum.norm() <= 1.0)
            return res;

        const Eigen::Vector3d g_up = g_up_sum.normalized();
        const double tilt_rad = std::acos(std::clamp(g_up.z(), -1.0, 1.0));
        res.tilt_deg = tilt_rad * (180.0 / std::numbers::pi);
        if (!(tilt_rad > 1e-3 && tilt_rad < 0.35))
            return res;

        const Eigen::Matrix3d R_level =
            Eigen::Quaterniond::FromTwoVectors(g_up, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        for (auto& tp : continuous_poses) {
            tp.R = engine::orthonormalizeSO3(R_level * tp.R);
            tp.p = R_level * tp.p;
        }
        for (auto& kf : lidar_kfs) {
            kf.R_WI = engine::orthonormalizeSO3(R_level * kf.R_WI);
            kf.p_WI = R_level * kf.p_WI;
        }
        for (auto& rp : rig_pairs) {
            rp.R_WI_lidar = engine::orthonormalizeSO3(R_level * rp.R_WI_lidar);
            rp.p_WI_lidar = R_level * rp.p_WI_lidar;
            rp.R_WI = rp.R_WI_lidar;
            rp.p_WI = rp.p_WI_lidar;
        }
        res.applied = true;
        return res;
    }

    KeyframeDenseAccumulator::KeyframeDenseAccumulator(
        const double near_voxel_m,
        const double far_voxel_m,
        const size_t max_active_voxels,
        const size_t max_flushed_pts,
        const double far_preserve_range_m)
        : inv_near_voxel_(near_voxel_m > 1e-4 ? (1.0 / near_voxel_m) : 25.0),
          inv_far_voxel_(far_voxel_m > 1e-4 ? (1.0 / far_voxel_m) : 12.5),
          max_near_active_(std::max<size_t>(1, (max_active_voxels * 7) / 10)),
          max_far_active_(std::max<size_t>(1, max_active_voxels - max_near_active_)),
          max_flushed_pts_(std::max<size_t>(1, max_flushed_pts)),
          far_preserve_range_m_(std::max(0.0, far_preserve_range_m)) {
        const size_t near_hint = std::min<size_t>(max_near_active_, 49152);
        const size_t far_hint = std::min<size_t>(max_far_active_, 16384);
        near_index_.reserve(near_hint);
        far_index_.reserve(far_hint);
        near_voxels_.reserve(near_hint);
        far_voxels_.reserve(far_hint);
    }

    void KeyframeDenseAccumulator::reset(const Eigen::Matrix3d& kf_R_WI, const Eigen::Vector3d& kf_p_WI) {
        near_index_.clear();
        far_index_.clear();
        near_voxels_.clear();
        far_voxels_.clear();
        kf_R_WI_ = kf_R_WI;
        kf_p_WI_ = kf_p_WI;
        last_scan_t_ns_ = 0;
        active_ = true;
    }

    void KeyframeDenseAccumulator::accumulate(
        const std::vector<Eigen::Vector3d>& scan_imu,
        const Eigen::Matrix3d& scan_R_WI,
        const Eigen::Vector3d& scan_p_WI,
        const uint64_t scan_t_ns,
        const std::vector<uint8_t>* scan_reflectivity) {
        if (!active_ || scan_imu.empty())
            return;
        if (scan_t_ns > last_scan_t_ns_)
            last_scan_t_ns_ = scan_t_ns;

        const bool has_refl = (scan_reflectivity != nullptr && scan_reflectivity->size() == scan_imu.size());
        const Eigen::Matrix3d R_kf_scan = kf_R_WI_.transpose() * scan_R_WI;
        const Eigen::Vector3d t_kf_scan = kf_R_WI_.transpose() * (scan_p_WI - kf_p_WI_);
        const double far_r2_thresh = far_preserve_range_m_ * far_preserve_range_m_;

        for (size_t i = 0; i < scan_imu.size(); ++i) {
            const auto& pb = scan_imu[i];
            if (!pb.allFinite())
                continue;
            const double r2 = pb.squaredNorm();
            if (!(r2 > 1e-8))
                continue;
            const double range = std::sqrt(r2);
            const Eigen::Vector3d p_kf = R_kf_scan * pb + t_kf_scan;
            const bool is_far = (r2 >= far_r2_thresh);
            auto& target_index = is_far ? far_index_ : near_index_;
            auto& target_voxels = is_far ? far_voxels_ : near_voxels_;
            const double inv_v = is_far ? inv_far_voxel_ : inv_near_voxel_;
            const size_t cap = is_far ? max_far_active_ : max_near_active_;

            const uint64_t key = voxelKeyFor(p_kf, inv_v);
            uint32_t idx = target_index.find(key);
            if (idx == FlatVoxelIndex::kNotFound) {
                if (target_voxels.size() >= cap)
                    continue;
                idx = static_cast<uint32_t>(target_voxels.size());
                target_index.emplace(key, idx);
                target_voxels.emplace_back();
            }
            auto& v = target_voxels[idx];
            v.pos_sum += p_kf.cast<float>();
            v.view_sum += (R_kf_scan * (-pb / range)).cast<float>();
            const float range_f = static_cast<float>(range);
            if (range_f < v.min_range)
                v.min_range = range_f;
            if (has_refl) {
                v.refl_sum += static_cast<float>((*scan_reflectivity)[i]);
                ++v.refl_count;
            }
            ++v.count;
        }
    }

    void KeyframeDenseAccumulator::flushTo(LidarKeyframe& kf, const VoxelSurfelMap* surfel_map) {
        if (!active_)
            return;
        if (last_scan_t_ns_ > kf.end_t_ns)
            kf.end_t_ns = last_scan_t_ns_;
        if (kf.end_t_ns < kf.t_ns)
            kf.end_t_ns = kf.t_ns;

        if (near_voxels_.empty() && far_voxels_.empty()) {
            active_ = false;
            return;
        }

        // Guarantee neither tier starves the other when capped: if total exceeds max_flushed_pts_,
        // far keeps up to 45% (all of far if smaller) and near gets the remaining >= 55%.
        size_t keep_far = far_voxels_.size();
        size_t keep_near = near_voxels_.size();
        if (keep_far + keep_near > max_flushed_pts_) {
            const size_t max_far = std::max<size_t>(1, (max_flushed_pts_ * 45) / 100);
            keep_far = std::min(far_voxels_.size(), max_far);
            keep_near = std::min(near_voxels_.size(), max_flushed_pts_ - keep_far);
            if (keep_far + keep_near < max_flushed_pts_) {
                keep_far = std::min(far_voxels_.size(), max_flushed_pts_ - keep_near);
            }
        }

        bool any_refl = false;
        for (const auto& v : near_voxels_) {
            if (v.refl_count > 0u) {
                any_refl = true;
                break;
            }
        }
        if (!any_refl) {
            for (const auto& v : far_voxels_) {
                if (v.refl_count > 0u) {
                    any_refl = true;
                    break;
                }
            }
        }

        const size_t total_keep = keep_far + keep_near;
        kf.scan_imu_dense.clear();
        kf.scan_imu_nrm.clear();
        kf.scan_imu_is_far.clear();
        kf.scan_imu_dense_refl.clear();
        kf.scan_imu_dense.reserve(total_keep);
        kf.scan_imu_nrm.resize(total_keep);
        kf.scan_imu_is_far.reserve(total_keep);
        if (any_refl)
            kf.scan_imu_dense_refl.reserve(total_keep);

        auto pushVoxel = [&](const LocalVoxel& v, const uint8_t is_far_flag) {
            const float inv_c = 1.0f / static_cast<float>(std::max<uint32_t>(1, v.count));
            const Eigen::Vector3f p_kf = v.pos_sum * inv_c;
            const size_t out_i = kf.scan_imu_dense.size();
            kf.scan_imu_dense.push_back(p_kf);
            kf.scan_imu_is_far.push_back(is_far_flag);
            if (any_refl) {
                const uint8_t r_u8 =
                    v.refl_count > 0u
                        ? static_cast<uint8_t>(std::clamp<long>(
                              std::lround(double(v.refl_sum) / double(v.refl_count)), 0L, 255L))
                        : 0u;
                kf.scan_imu_dense_refl.push_back(r_u8);
            }
            kf.scan_imu_nrm[out_i] =
                v.view_sum.squaredNorm() > 1e-8f
                    ? Eigen::Vector3f(v.view_sum.normalized())
                    : (p_kf.squaredNorm() > 1e-8f ? Eigen::Vector3f(-p_kf.normalized())
                                                  : Eigen::Vector3f::UnitZ());
        };

        auto emitList = [&](const std::vector<LocalVoxel>& list, const size_t keep, const uint8_t is_far_flag) {
            if (keep == 0 || list.empty())
                return;
            if (list.size() <= keep) {
                for (const auto& v : list) {
                    if (v.count > 0)
                        pushVoxel(v, is_far_flag);
                }
            } else {
                for (size_t k = 0; k < keep; ++k) {
                    const size_t idx = std::min(
                        list.size() - 1,
                        static_cast<size_t>((static_cast<double>(k) * static_cast<double>(list.size())) /
                                            static_cast<double>(keep)));
                    if (list[idx].count > 0)
                        pushVoxel(list[idx], is_far_flag);
                }
            }
        };

        emitList(near_voxels_, keep_near, 0);
        emitList(far_voxels_, keep_far, 1);
        const size_t emitted = kf.scan_imu_dense.size();
        kf.scan_imu_nrm.resize(emitted);

        if (surfel_map != nullptr && emitted > 0) {
            const Eigen::Matrix3d R_WI = kf.R_WI;
            const Eigen::Vector3d p_WI = kf.p_WI;
            const Eigen::Matrix3d R_IW = R_WI.transpose();
            tbb::parallel_for(tbb::blocked_range<size_t>(0, emitted, 512), [&](const tbb::blocked_range<size_t>& r) {
                for (size_t i = r.begin(); i < r.end(); ++i) {
                    const Eigen::Vector3d pw = R_WI * kf.scan_imu_dense[i].cast<double>() + p_WI;
                    Eigen::Vector3d c_pln, n_pln;
                    if (surfel_map->findNearestPlane(pw, 0.45 * 0.45, c_pln, n_pln)) {
                        Eigen::Vector3f n_kf = (R_IW * n_pln).cast<float>();
                        if (n_kf.dot(kf.scan_imu_nrm[i]) < 0.0f)
                            n_kf = -n_kf;
                        const float nn = n_kf.norm();
                        if (nn > 1e-6f)
                            kf.scan_imu_nrm[i] = n_kf / nn;
                    }
                }
            });
        }

        near_index_.clear();
        far_index_.clear();
        near_voxels_.clear();
        far_voxels_.clear();
        active_ = false;
    }

    void KeyframeDenseAccumulator::release() {
        near_index_.release();
        far_index_.release();
        std::vector<LocalVoxel>().swap(near_voxels_);
        std::vector<LocalVoxel>().swap(far_voxels_);
        active_ = false;
        last_scan_t_ns_ = 0;
    }

    void StationarySubmapBuilder::feedScan(
        const uint64_t scan_t_ns,
        const std::vector<Eigen::Vector3d>& deskewed_imu,
        const Eigen::Matrix3d& scan_R_WI,
        const Eigen::Vector3d& scan_p_WI,
        const uint32_t static_imu_streak,
        const size_t calm_accel_count,
        const Eigen::Vector3d& calm_accel_body_sum,
        const LidarKeyframe& anchor_kf) {
        constexpr uint32_t kMinStreakToAccum = 6u;
        constexpr size_t kMaxScansPerSubmap = 48u;
        constexpr double kMaxRangeSq = 45.0 * 45.0;
        constexpr double kMinRangeSq = 0.5 * 0.5;

        if (static_imu_streak < kMinStreakToAccum) {
            if (active_)
                flush();
            return;
        }

        if (!active_) {
            active_ = true;
            anchor_kf_id_ = anchor_kf.id;
            anchor_R_WI_ = anchor_kf.R_WI;
            anchor_p_WI_ = anchor_kf.p_WI;
            start_t_ns_ = scan_t_ns;
            end_t_ns_ = scan_t_ns;
            scan_count_ = 0;
            grav_sum_.setZero();
            grav_cnt_ = 0;
            even_pts_.clear();
            odd_pts_.clear();
        }

        end_t_ns_ = scan_t_ns;

        if (calm_accel_count >= 5 && calm_accel_body_sum.norm() > 1e-3) {
            const Eigen::Vector3d g_world_down = -(scan_R_WI * calm_accel_body_sum.normalized());
            const Eigen::Vector3d g_anchor_down = anchor_R_WI_.transpose() * g_world_down;
            if (g_anchor_down.allFinite()) {
                grav_sum_ += g_anchor_down;
                ++grav_cnt_;
            }
        }

        if (scan_count_ >= kMaxScansPerSubmap || deskewed_imu.empty())
            return;

        const Eigen::Matrix3d R_anchor_from_scan = anchor_R_WI_.transpose() * scan_R_WI;
        const Eigen::Vector3d t_anchor_from_scan = anchor_R_WI_.transpose() * (scan_p_WI - anchor_p_WI_);
        const auto ds = voxelDownsample(deskewed_imu, 0.10);
        auto& dst = (scan_count_ % 2u == 0u) ? even_pts_ : odd_pts_;
        dst.reserve(dst.size() + ds.size());
        for (const auto& p : ds) {
            const double r2 = p.squaredNorm();
            if (r2 < kMinRangeSq || r2 > kMaxRangeSq || !p.allFinite())
                continue;
            dst.push_back(R_anchor_from_scan * p + t_anchor_from_scan);
        }
        ++scan_count_;
    }

    void StationarySubmapBuilder::flush() {
        if (!active_)
            return;
        active_ = false;

        constexpr size_t kMinScansForSubmap = 12u;
        constexpr size_t kMinPointsForSubmap = 500u;
        if (scan_count_ >= kMinScansForSubmap && !even_pts_.empty() && !odd_pts_.empty()) {
            std::vector<Eigen::Vector3d> all_pts;
            all_pts.reserve(even_pts_.size() + odd_pts_.size());
            all_pts.insert(all_pts.end(), even_pts_.begin(), even_pts_.end());
            all_pts.insert(all_pts.end(), odd_pts_.begin(), odd_pts_.end());

            StationarySubmap sm;
            sm.kf_id = anchor_kf_id_;
            sm.start_t_ns = start_t_ns_;
            sm.end_t_ns = end_t_ns_;
            sm.scan_count = scan_count_;
            if (grav_cnt_ > 0 && grav_sum_.norm() > 1e-3) {
                sm.gravity_body_down = grav_sum_.normalized();
                sm.has_gravity = true;
            }
            sm.points_kf = voxelDownsample(all_pts, 0.09);
            sm.points_even_kf = voxelDownsample(even_pts_, 0.20);
            sm.points_odd_kf = voxelDownsample(odd_pts_, 0.20);

            if (sm.points_kf.size() >= kMinPointsForSubmap &&
                sm.points_even_kf.size() >= 200u && sm.points_odd_kf.size() >= 200u) {
                // Deduplicate micro-splits of the same physical stationary pause (< 0.5 m apart).
                if (has_emitted_ && !submaps_.empty() &&
                    (anchor_p_WI_ - last_emitted_p_WI_).norm() < 0.50) {
                    if (sm.points_kf.size() > submaps_.back().points_kf.size()) {
                        submaps_.back() = std::move(sm);
                        last_emitted_p_WI_ = anchor_p_WI_;
                    }
                } else {
                    submaps_.push_back(std::move(sm));
                    last_emitted_p_WI_ = anchor_p_WI_;
                    has_emitted_ = true;
                }
            }
        }

        even_pts_.clear();
        odd_pts_.clear();
        scan_count_ = 0;
        grav_sum_.setZero();
        grav_cnt_ = 0;
    }

    std::vector<PoseGraphEdge> registerStationarySubmaps(
        const std::vector<LidarKeyframe>& lidar_kfs,
        const std::vector<StationarySubmap>& submaps,
        const std::vector<std::pair<size_t, size_t>>* existing_loops) {
        if (submaps.size() < 2 || lidar_kfs.empty())
            return {};

        const size_t S = submaps.size();
        std::vector<std::unique_ptr<VoxelSurfelMap>> maps(S);
        std::vector<std::vector<Eigen::Vector3d>> queries(S);
        tbb::parallel_for(tbb::blocked_range<size_t>(0, S), [&](const tbb::blocked_range<size_t>& r) {
            for (size_t i = r.begin(); i < r.end(); ++i) {
                if (submaps[i].kf_id >= lidar_kfs.size() || submaps[i].points_kf.size() < 500)
                    continue;
                auto m = std::make_unique<VoxelSurfelMap>(0.40, 20, 0.06, 120'000);
                m->insert(submaps[i].points_kf);
                m->finalizePlanes();
                maps[i] = std::move(m);
                queries[i] = voxelDownsample(submaps[i].points_kf, 0.20);
            }
        });

        struct CandPair {
            size_t a = 0;
            size_t b = 0;
            double d_odom = 0.0;
        };
        std::vector<CandPair> cands;
        for (size_t a = 0; a < S; ++a) {
            if (!maps[a] || queries[a].size() < 200)
                continue;
            const size_t kf_a = submaps[a].kf_id;
            for (size_t b = a + 1; b < S; ++b) {
                if (!maps[b] || queries[b].size() < 200)
                    continue;
                const size_t kf_b = submaps[b].kf_id;
                if (kf_a == kf_b)
                    continue;
                const double d_odom = (lidar_kfs[kf_b].p_WI - lidar_kfs[kf_a].p_WI).norm();
                if (d_odom < 2.0 || d_odom > 28.0)
                    continue;
                const bool near_seq = (b <= a + 2);
                if (!near_seq && d_odom > 20.0)
                    continue;
                if (existing_loops != nullptr) {
                    bool dup = false;
                    for (const auto& [ef, et] : *existing_loops) {
                        const size_t lo = std::min(kf_a, kf_b);
                        const size_t hi = std::max(kf_a, kf_b);
                        if (std::abs(int64_t(ef) - int64_t(lo)) <= 2 &&
                            std::abs(int64_t(et) - int64_t(hi)) <= 2) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup)
                        continue;
                }
                cands.push_back({a, b, d_odom});
            }
        }
        if (cands.empty())
            return {};

        struct RegMode {
            bool use_fwd = true;
            bool use_rev = true;
            bool use_grav = true;
            int iters = 16;
            bool fine_only = false;
        };

        auto runSymReg = [](const VoxelSurfelMap& map_a,
                            const VoxelSurfelMap& map_b,
                            const std::vector<Eigen::Vector3d>& q_a,
                            const std::vector<Eigen::Vector3d>& q_b,
                            const Eigen::Vector3d& g_a,
                            const Eigen::Vector3d& g_b,
                            const bool has_grav,
                            const Eigen::Matrix3d& R_seed,
                            const Eigen::Vector3d& t_seed,
                            const RegMode& mode,
                            Eigen::Matrix3d& R_out,
                            Eigen::Vector3d& t_out) -> bool {
            Eigen::Matrix3d R = R_seed;
            Eigen::Vector3d t = t_seed;
            bool ok_any = false;
            for (int iter = 0; iter < mode.iters; ++iter) {
                const bool coarse = !mode.fine_only && (iter < 5);
                const double search_r = coarse ? 0.90 : 0.50;
                const double search_r2 = search_r * search_r;
                const double max_ar = coarse ? 0.45 : 0.22;
                const double delta = coarse ? 0.12 : 0.06;
                const int vox_rad = coarse ? 2 : 1;

                const Eigen::Matrix3d RT = R.transpose();
                Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
                Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
                size_t obs = 0;

                if (mode.use_fwd) {
                    for (const auto& p : q_b) {
                        const Eigen::Vector3d pw = R * p + t;
                        Eigen::Vector3d c_pln, n_pln;
                        float ws = 1.0f;
                        if (!map_a.findNearestPlane(pw, search_r2, c_pln, n_pln, vox_rad, &ws))
                            continue;
                        const double r = n_pln.dot(pw - c_pln);
                        const double ar = std::abs(r);
                        if (ar > max_ar)
                            continue;
                        const double rob = coarse ? (ar <= delta ? 1.0 : (delta / ar))
                                                  : (1.0 / (1.0 + (ar / delta) * (ar / delta)));
                        const double sig = 0.04 + 0.001 * p.norm();
                        const double w = rob * double(ws) / (sig * sig);
                        Eigen::Matrix<double, 6, 1> J;
                        J.head<3>() = p.cross(RT * n_pln);
                        J.tail<3>() = n_pln;
                        H.noalias() += w * (J * J.transpose());
                        g.noalias() += (w * r) * J;
                        ++obs;
                    }
                }
                if (mode.use_rev) {
                    for (const auto& q : q_a) {
                        const Eigen::Vector3d u = RT * (q - t);
                        Eigen::Vector3d c_pln, n_pln;
                        float ws = 1.0f;
                        if (!map_b.findNearestPlane(u, search_r2, c_pln, n_pln, vox_rad, &ws))
                            continue;
                        const double r = n_pln.dot(u - c_pln);
                        const double ar = std::abs(r);
                        if (ar > max_ar)
                            continue;
                        const double rob = coarse ? (ar <= delta ? 1.0 : (delta / ar))
                                                  : (1.0 / (1.0 + (ar / delta) * (ar / delta)));
                        const double sig = 0.04 + 0.001 * q.norm();
                        const double w = rob * double(ws) / (sig * sig);
                        Eigen::Matrix<double, 6, 1> J;
                        J.head<3>() = n_pln.cross(u);
                        J.tail<3>() = -(R * n_pln);
                        H.noalias() += w * (J * J.transpose());
                        g.noalias() += (w * r) * J;
                        ++obs;
                    }
                }
                if (obs < 80)
                    return false;

                if (mode.use_grav && has_grav) {
                    const Eigen::Vector3d err_g = R * g_b - g_a;
                    const Eigen::Matrix3d J_g = -R * engine::skew(g_b);
                    constexpr double kWGrav = 1.0 / (0.035 * 0.035);
                    H.block<3, 3>(0, 0).noalias() += kWGrav * (J_g.transpose() * J_g);
                    g.head<3>().noalias() += kWGrav * (J_g.transpose() * err_g);
                }

                // Mild LM damping preserving conditioning on weak corridor modes.
                H = 0.5 * (H + H.transpose());
                for (int k = 0; k < 6; ++k)
                    H(k, k) += std::max(1.0, 1e-3 * H(k, k));
                const Eigen::Matrix<double, 6, 1> dx = H.ldlt().solve(-g);
                if (!dx.allFinite())
                    return false;
                if (dx.head<3>().norm() > 0.25 || dx.tail<3>().norm() > 1.5)
                    return false;
                R = engine::orthonormalizeSO3(R * engine::expSO3(dx.head<3>()));
                t += dx.tail<3>();
                ok_any = true;
                if (!coarse && dx.norm() < 1e-4)
                    break;
            }
            if (!ok_any)
                return false;
            R_out = R;
            t_out = t;
            return true;
        };

        std::vector<std::optional<PoseGraphEdge>> out_edges(cands.size());
        tbb::parallel_for(tbb::blocked_range<size_t>(0, cands.size()), [&](const tbb::blocked_range<size_t>& r) {
            for (size_t ci = r.begin(); ci < r.end(); ++ci) {
                const auto& c = cands[ci];
                const auto& sm_a = submaps[c.a];
                const auto& sm_b = submaps[c.b];
                const auto& kf_a = lidar_kfs[sm_a.kf_id];
                const auto& kf_b = lidar_kfs[sm_b.kf_id];

                const Eigen::Matrix3d R_init = kf_a.R_WI.transpose() * kf_b.R_WI;
                const Eigen::Vector3d t_init = kf_a.R_WI.transpose() * (kf_b.p_WI - kf_a.p_WI);
                const bool both_grav = sm_a.has_gravity && sm_b.has_gravity;

                Eigen::Matrix3d R_sym = R_init;
                Eigen::Vector3d t_sym = t_init;
                if (!runSymReg(*maps[c.a], *maps[c.b], queries[c.a], queries[c.b],
                               sm_a.gravity_body_down, sm_b.gravity_body_down, both_grav,
                               R_init, t_init, {true, true, true, 16, false}, R_sym, t_sym)) {
                    continue;
                }

                // Displacement & rotation sanity relative to odometry (prevents false periodic/zero snaps).
                const double max_dt_corr = std::max(1.5, 0.15 * c.d_odom);
                const double dt_corr = (t_sym - t_init).norm();
                const double dr_corr = engine::logSO3(R_init.transpose() * R_sym).norm();
                if (dt_corr > max_dt_corr || dr_corr > 0.15)
                    continue;
                if (both_grav) {
                    const double tilt_err = (R_sym * sm_b.gravity_body_down - sm_a.gravity_body_down).norm();
                    if (tilt_err > 0.06)
                        continue;
                }

                // Tight bidirectional coverage (conditioned on the mutually overlapping surfel region
                // so occluded non-overlapping walls/foliage at 15-45 m do not penalize true overlap),
                // median residual check, and observable-mode 6x6 Hessian.
                const Eigen::Matrix3d RT = R_sym.transpose();
                std::vector<double> fwd_res, rev_res;
                fwd_res.reserve(queries[c.b].size());
                rev_res.reserve(queries[c.a].size());
                size_t fwd_overlap = 0;
                size_t rev_overlap = 0;
                Eigen::Matrix<double, 6, 6> H_ver = Eigen::Matrix<double, 6, 6>::Zero();
                for (const auto& p : queries[c.b]) {
                    const Eigen::Vector3d pw = R_sym * p + t_sym;
                    Eigen::Vector3d c_pln, n_pln;
                    if (!maps[c.a]->findNearestPlane(pw, 0.40 * 0.40, c_pln, n_pln, 1))
                        continue;
                    ++fwd_overlap;
                    const double ar = std::abs(n_pln.dot(pw - c_pln));
                    if (ar <= 0.15) {
                        fwd_res.push_back(ar);
                        const double sig = 0.045 + 0.001 * p.norm();
                        Eigen::Matrix<double, 6, 1> J;
                        J.head<3>() = p.cross(RT * n_pln);
                        J.tail<3>() = n_pln;
                        H_ver.noalias() += (1.0 / (sig * sig)) * (J * J.transpose());
                    }
                }
                for (const auto& q : queries[c.a]) {
                    const Eigen::Vector3d u = RT * (q - t_sym);
                    Eigen::Vector3d c_pln, n_pln;
                    if (!maps[c.b]->findNearestPlane(u, 0.40 * 0.40, c_pln, n_pln, 1))
                        continue;
                    ++rev_overlap;
                    const double ar = std::abs(n_pln.dot(u - c_pln));
                    if (ar <= 0.15) {
                        rev_res.push_back(ar);
                        const double sig = 0.045 + 0.001 * q.norm();
                        Eigen::Matrix<double, 6, 1> J;
                        J.head<3>() = n_pln.cross(u);
                        J.tail<3>() = -(R_sym * n_pln);
                        H_ver.noalias() += (1.0 / (sig * sig)) * (J * J.transpose());
                    }
                }
                const double fwd_ratio = double(fwd_res.size()) / double(queries[c.b].size());
                const double rev_ratio = double(rev_res.size()) / double(queries[c.a].size());
                const double fwd_ov_ratio = fwd_overlap > 0 ? (double(fwd_res.size()) / double(fwd_overlap)) : 0.0;
                const double rev_ov_ratio = rev_overlap > 0 ? (double(rev_res.size()) / double(rev_overlap)) : 0.0;
                if (fwd_res.size() < 350 || rev_res.size() < 350 || fwd_ratio < 0.06 || rev_ratio < 0.06 ||
                    fwd_ov_ratio < 0.70 || rev_ov_ratio < 0.70) {
                    continue;
                }
                std::nth_element(fwd_res.begin(), fwd_res.begin() + fwd_res.size() / 2, fwd_res.end());
                std::nth_element(rev_res.begin(), rev_res.begin() + rev_res.size() / 2, rev_res.end());
                if (fwd_res[fwd_res.size() / 2] > 0.07 || rev_res[rev_res.size() / 2] > 0.07)
                    continue;

                // Independent even/odd split-scan consistency check.
                Eigen::Matrix3d R_even, R_odd;
                Eigen::Vector3d t_even, t_odd;
                if (!runSymReg(*maps[c.a], *maps[c.b], sm_a.points_even_kf, sm_b.points_even_kf,
                               sm_a.gravity_body_down, sm_b.gravity_body_down, both_grav,
                               R_sym, t_sym, {true, true, true, 8, true}, R_even, t_even)) {
                    continue;
                }
                if (!runSymReg(*maps[c.a], *maps[c.b], sm_a.points_odd_kf, sm_b.points_odd_kf,
                               sm_a.gravity_body_down, sm_b.gravity_body_down, both_grav,
                               R_sym, t_sym, {true, true, true, 8, true}, R_odd, t_odd)) {
                    continue;
                }
                if ((t_even - t_odd).norm() > 0.12 ||
                    engine::logSO3(R_even.transpose() * R_odd).norm() > 0.025) {
                    continue;
                }

                // Directional one-way consistency check (catches corridor/periodic ambiguities).
                Eigen::Matrix3d R_fwd, R_rev;
                Eigen::Vector3d t_fwd, t_rev;
                if (!runSymReg(*maps[c.a], *maps[c.b], queries[c.a], queries[c.b],
                               sm_a.gravity_body_down, sm_b.gravity_body_down, both_grav,
                               R_sym, t_sym, {true, false, true, 6, true}, R_fwd, t_fwd)) {
                    continue;
                }
                if (!runSymReg(*maps[c.a], *maps[c.b], queries[c.a], queries[c.b],
                               sm_a.gravity_body_down, sm_b.gravity_body_down, both_grav,
                               R_sym, t_sym, {false, true, true, 6, true}, R_rev, t_rev)) {
                    continue;
                }
                if ((t_fwd - t_rev).norm() > 0.35 ||
                    engine::logSO3(R_fwd.transpose() * R_rev).norm() > 0.04) {
                    continue;
                }

                // Construct PSD observable-mode directional 6x6 information matrix via exact Schur
                // factorization: unobservable corridor translation modes are cleanly projected to 0.
                const double total_obs = double(fwd_res.size() + rev_res.size());
                const double eff_scale = 0.5 * std::min(1.0, 120.0 / std::max(total_obs, 1.0));
                H_ver = 0.5 * eff_scale * (H_ver + H_ver.transpose());

                Eigen::Matrix3d H_RR = 0.5 * (H_ver.block<3, 3>(0, 0) + H_ver.block<3, 3>(0, 0).transpose());
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_r(H_RR);
                if (eig_r.info() != Eigen::Success || eig_r.eigenvalues()(0) < 10.0)
                    continue;

                const Eigen::Matrix3d H_Rt = H_ver.block<3, 3>(0, 3);
                const Eigen::Matrix3d H_tR = H_Rt.transpose();
                const Eigen::Matrix3d H_RR_inv_Rt = H_RR.ldlt().solve(H_Rt);
                if (!H_RR_inv_Rt.allFinite())
                    continue;
                Eigen::Matrix3d Lambda_t = H_ver.block<3, 3>(3, 3) - H_tR * H_RR_inv_Rt;
                Lambda_t = 0.5 * (Lambda_t + Lambda_t.transpose());
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_t(Lambda_t);
                if (eig_t.info() != Eigen::Success)
                    continue;
                const Eigen::Vector3d ev_t = eig_t.eigenvalues().cwiseMax(0.0);
                if (ev_t(2) < 50.0 || ev_t(1) < 20.0)
                    continue;

                constexpr double kMaxInfoR = 1.0 / (0.005 * 0.005);
                constexpr double kMaxInfoT = 1.0 / (0.015 * 0.015);
                Eigen::Vector3d ev_r_c = eig_r.eigenvalues().cwiseMax(0.0).cwiseMin(kMaxInfoR);
                Eigen::Vector3d ev_t_c = Eigen::Vector3d::Zero();
                const double t_obs_thresh = std::max(0.005 * ev_t(2), 15.0);
                int obs_t_modes = 0;
                for (int k = 0; k < 3; ++k) {
                    if (ev_t(k) >= t_obs_thresh) {
                        ev_t_c(k) = std::min(ev_t(k), kMaxInfoT);
                        ++obs_t_modes;
                    }
                }
                if (obs_t_modes < 2)
                    continue;

                const Eigen::Matrix3d H_RR_c =
                    eig_r.eigenvectors() * ev_r_c.asDiagonal() * eig_r.eigenvectors().transpose();
                const Eigen::Matrix3d Lambda_t_c =
                    eig_t.eigenvectors() * ev_t_c.asDiagonal() * eig_t.eigenvectors().transpose();
                const Eigen::Matrix3d L_tr = H_RR_inv_Rt.transpose();

                Eigen::Matrix<double, 6, 6> info_clean = Eigen::Matrix<double, 6, 6>::Zero();
                info_clean.block<3, 3>(0, 0) = H_RR_c;
                info_clean.block<3, 3>(0, 3) = H_RR_c * L_tr.transpose();
                info_clean.block<3, 3>(3, 0) = L_tr * H_RR_c;
                info_clean.block<3, 3>(3, 3) = L_tr * H_RR_c * L_tr.transpose() + Lambda_t_c;
                info_clean = 0.5 * (info_clean + info_clean.transpose());
                if (!info_clean.allFinite())
                    continue;

                PoseGraphEdge edge;
                edge.from = sm_a.kf_id;
                edge.to = sm_b.kf_id;
                edge.R_from_to = R_sym;
                edge.t_from_to = t_sym;
                edge.info_r = ev_r_c.mean();
                edge.info_t = ev_t_c.mean();
                edge.info_6x6 = info_clean;
                edge.use_info_6x6 = true;
                edge.is_loop = true;
                out_edges[ci] = edge;
            }
        });

        std::vector<PoseGraphEdge> edges;
        for (auto& e : out_edges) {
            if (e)
                edges.push_back(*e);
        }
        return edges;
    }

} // namespace lfs::slam::lidar
