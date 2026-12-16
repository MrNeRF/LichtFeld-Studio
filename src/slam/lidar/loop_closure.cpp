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
#include <numbers>

namespace lfs::slam::lidar {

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
        Eigen::Matrix<double, 6, 6> last_H = Eigen::Matrix<double, 6, 6>::Zero();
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
                        float tgt_refl = 0.0f;
                        bool has_tgt_refl = false;
                        if (!target_map.findNearestPlane(pw, max_dist_sq, c, n, search_rad,
                                                         nullptr,
                                                         has_src_refl ? &tgt_refl : nullptr,
                                                         has_src_refl ? &has_tgt_refl : nullptr))
                            continue;
                        const double r = n.dot(pw - c);
                        const double ar = std::abs(r);
                        if (ar > max_dist)
                            continue;
                        double w = ar <= huber ? 1.0 : (huber / ar);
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
                last_H = H;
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

        // Strict verification pass (0.20 m tight plane residual + optional reflectivity consistency).
        abs_res.clear();
        size_t tight_inliers = 0;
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
            float tgt_refl = 0.0f;
            bool has_tgt_refl = false;
            if (!target_map.findNearestPlane(pw, 0.45 * 0.45, c, n, 1, nullptr,
                                             has_src_refl ? &tgt_refl : nullptr,
                                             has_src_refl ? &has_tgt_refl : nullptr))
                continue;
            const double ar = std::abs(n.dot(pw - c));
            if (ar < 0.20) {
                abs_res.push_back(ar);
                ++tight_inliers;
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
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_t(last_H.bottomRightCorner<3, 3>());
        const double min_t_eig = eig_t.info() == Eigen::Success ? eig_t.eigenvalues()(0) : 0.0;
        const double max_t_eig = eig_t.info() == Eigen::Success ? eig_t.eigenvalues()(2) : 0.0;

        out.accepted = (out.inliers >= 400 &&
                        out.inlier_ratio >= 0.32 &&
                        out.median_res <= 0.055 &&
                        trans_corr < max_trans_corr_m &&
                        rot_corr < max_rot_corr_rad &&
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
                    submap_z_sum += q.z();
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
                    src_z_sum += (init_R * pt + init_t).z();
                const double submap_z_mean = submap_z_sum / double(submap_z_cnt);
                const double src_z_mean = src_z_sum / double(lidar_kfs[cur_id].scan_imu_icp.size());
                const double dz_shift = std::clamp(submap_z_mean - src_z_mean, -max_dz_m, max_dz_m);
                if (std::abs(dz_shift) > 1.2) {
                    Eigen::Vector3d shifted_t = init_t;
                    shifted_t.z() += dz_shift;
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

    void optimizePoseGraph(
        std::vector<Eigen::Matrix3d>& R_list,
        std::vector<Eigen::Vector3d>& p_list,
        const std::vector<PoseGraphEdge>& edges,
        const std::vector<Eigen::Vector3d>& gravity_body_down,
        const std::vector<uint8_t>* has_gravity_obs,
        const std::vector<GnssPriorFactor>* gnss_priors) {
        const size_t N = R_list.size();
        if (N < 3 || edges.empty())
            return;
        const int dim = int(6 * N);

        size_t valid_gnss_count = 0;
        bool any_gnss_vertical = false;
        if (gnss_priors != nullptr) {
            for (const auto& g : *gnss_priors) {
                if (g.kf_id < N && g.sigma_h_m > 0.0 && g.p_world_target.allFinite() &&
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

        for (int iter = 0; iter < 35; ++iter) {
            // Graduated non-convexity Cauchy scale: lets valid meter-scale loops pull the graph
            // together in early iterations before tightening to reject inconsistent outliers.
            const double loop_cauchy = (iter < 8) ? 1e6 : ((iter < 16) ? 2500.0 : ((iter < 24) ? 100.0 : 25.0));
            std::vector<Eigen::Triplet<double>> triplets;
            triplets.reserve(edges.size() * 144 + N * 36 + valid_gnss_count * 9);
            Eigen::VectorXd b = Eigen::VectorXd::Zero(dim);

            auto addBlock = [&](const int bi, const int bj, const Eigen::Matrix<double, 6, 6>& M) {
                for (int r = 0; r < 6; ++r)
                    for (int c = 0; c < 6; ++c)
                        if (M(r, c) != 0.0)
                            triplets.emplace_back(bi + r, bj + c, M(r, c));
            };

            if (valid_gnss_count < 3) {
                // Anchor keyframe 0 tightly when no absolute RTK position gauge is active.
                for (int k = 0; k < 6; ++k)
                    triplets.emplace_back(k, k, 1e9);
            } else {
                // RTK position priors constrain global translation and yaw; keep minimal gauge anchors
                // only for any unconstrained DOFs (vertical if 2D-only, roll/pitch if no gravity obs).
                if (!any_gravity_obs) {
                    triplets.emplace_back(0, 0, 1e6);
                    triplets.emplace_back(1, 1, 1e6);
                }
                if (!any_gnss_vertical)
                    triplets.emplace_back(5, 5, 1e9);
                for (int k = 0; k < 6; ++k)
                    triplets.emplace_back(k, k, 1e-3);
            }

            // Gravity tilt anchor preserving Z-up leveling on keyframes with calm IMU gravity.
            const size_t grav_start = (valid_gnss_count < 3) ? 1 : 0;
            for (size_t i = grav_start; i < N; ++i) {
                if (has_gravity_obs && (i >= has_gravity_obs->size() || (*has_gravity_obs)[i] == 0))
                    continue;
                if (i >= gravity_body_down.size() || gravity_body_down[i].squaredNorm() < 0.5)
                    continue;
                const Eigen::Vector3d z_w = R_list[i] * gravity_body_down[i];
                const Eigen::Vector3d err = z_w - Eigen::Vector3d(0.0, 0.0, -1.0);
                const Eigen::Matrix3d J_r = -R_list[i] * engine::skew(gravity_body_down[i]);
                constexpr double kWGrav = 1.0 / (0.02 * 0.02);
                const Eigen::Matrix3d H_rr = kWGrav * (J_r.transpose() * J_r);
                const Eigen::Vector3d g_r = kWGrav * (J_r.transpose() * err);
                const int bi = int(6 * i);
                for (int r = 0; r < 3; ++r) {
                    b(bi + r) += g_r(r);
                    for (int c = 0; c < 3; ++c)
                        if (H_rr(r, c) != 0.0)
                            triplets.emplace_back(bi + r, bi + c, H_rr(r, c));
                }
            }

            // Optional RTK GNSS position priors with ENU-rotated diagonal information and Huber reweighting.
            if (gnss_priors != nullptr && valid_gnss_count > 0) {
                constexpr double kGnssHuberChi = 3.0;
                for (const auto& g : *gnss_priors) {
                    if (g.kf_id >= N || !(g.sigma_h_m > 0.0) || !g.p_world_target.allFinite() ||
                        !g.R_enu_from_world.allFinite()) {
                        continue;
                    }
                    const double sh = std::max(0.02, g.sigma_h_m);
                    const double sv = std::max(0.05, g.sigma_v_m);
                    const double wh = 1.0 / (sh * sh);
                    const double wv = (g.use_vertical && g.sigma_v_m > 0.0) ? (1.0 / (sv * sv)) : 0.0;
                    const Eigen::Vector3d err_w = p_list[g.kf_id] - g.p_world_target;
                    const Eigen::Vector3d err_enu = g.R_enu_from_world * err_w;
                    const double chi2 =
                        wh * (err_enu.x() * err_enu.x() + err_enu.y() * err_enu.y()) +
                        wv * (err_enu.z() * err_enu.z());
                    const double chi = std::sqrt(std::max(0.0, chi2));
                    const double w_huber = (chi <= kGnssHuberChi) ? 1.0 : (kGnssHuberChi / chi);

                    Eigen::Matrix3d W_enu = Eigen::Matrix3d::Zero();
                    W_enu(0, 0) = wh * w_huber;
                    W_enu(1, 1) = wh * w_huber;
                    W_enu(2, 2) = wv * w_huber;
                    const Eigen::Matrix3d H_pp = g.R_enu_from_world.transpose() * W_enu * g.R_enu_from_world;
                    const Eigen::Vector3d g_p = H_pp * err_w;
                    const int bp = int(6 * g.kf_id + 3);
                    for (int r = 0; r < 3; ++r) {
                        b(bp + r) += g_p(r);
                        for (int c = 0; c < 3; ++c) {
                            if (H_pp(r, c) != 0.0)
                                triplets.emplace_back(bp + r, bp + c, H_pp(r, c));
                        }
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
                    const double n2 = e.info_r * er.squaredNorm() + e.info_t * et.squaredNorm();
                    robust_w = loop_cauchy / (loop_cauchy + n2);
                }

                Eigen::Matrix<double, 6, 6> Ji = Eigen::Matrix<double, 6, 6>::Zero();
                Eigen::Matrix<double, 6, 6> Jj = Eigen::Matrix<double, 6, 6>::Zero();
                Ji.block<3, 3>(0, 0) = -Rj.transpose() * Ri;
                Ji.block<3, 3>(3, 0) = engine::skew(dp_local);
                Ji.block<3, 3>(3, 3) = -RiT;
                Jj.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
                Jj.block<3, 3>(3, 3) = RiT;

                Eigen::Matrix<double, 6, 6> W = Eigen::Matrix<double, 6, 6>::Zero();
                W.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * (e.info_r * robust_w);
                W.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * (e.info_t * robust_w);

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

            Eigen::SparseMatrix<double> H(dim, dim);
            H.setFromTriplets(triplets.begin(), triplets.end());
            for (int k = 0; k < dim; ++k)
                H.coeffRef(k, k) += 1e-4;

            Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
            solver.compute(H);
            if (solver.info() != Eigen::Success)
                break;
            const Eigen::VectorXd dx = solver.solve(-b);
            if (solver.info() != Eigen::Success || !dx.allFinite())
                break;

            double max_step = 0.0;
            for (size_t i = 0; i < N; ++i) {
                const Eigen::Vector3d dth = dx.segment<3>(int(6 * i));
                const Eigen::Vector3d dp = dx.segment<3>(int(6 * i + 3));
                R_list[i] = engine::orthonormalizeSO3(R_list[i] * engine::expSO3(dth));
                p_list[i] += dp;
                max_step = std::max(max_step, std::max(dth.norm(), dp.norm()));
            }
            if (iter >= 24 && max_step < 1e-5)
                break;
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
        const Eigen::Matrix3d dR1 = R_opt[i1] * R_orig[i1].transpose();
        const Eigen::Vector3d dt1 = p_opt[i1] - dR1 * p_orig[i1];

        const Eigen::Matrix3d dR = Eigen::Quaterniond(dR0).slerp(alpha, Eigen::Quaterniond(dR1)).toRotationMatrix();
        const Eigen::Vector3d dt = (1.0 - alpha) * dt0 + alpha * dt1;
        R_io = engine::orthonormalizeSO3(dR * R_io);
        p_io = dR * p_io + dt;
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

} // namespace lfs::slam::lidar
