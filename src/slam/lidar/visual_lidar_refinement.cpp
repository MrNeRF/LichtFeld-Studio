/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "lidar/visual_lidar_refinement.hpp"

#include "tensor_sift.hpp"

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <core/image_io.hpp>
#include <core/logger.hpp>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numbers>
#include <numeric>
#include <unordered_map>

namespace lfs::slam::lidar {
    namespace {
        using Clock = std::chrono::steady_clock;

        struct ScopedTrackingExtractConfig {
            TrackingExtractConfig saved;
            explicit ScopedTrackingExtractConfig(const TrackingExtractConfig& next)
                : saved(trackingExtractConfig()) {
                setTrackingExtractConfig(next);
            }
            ~ScopedTrackingExtractConfig() { setTrackingExtractConfig(saved); }
            ScopedTrackingExtractConfig(const ScopedTrackingExtractConfig&) = delete;
            ScopedTrackingExtractConfig& operator=(const ScopedTrackingExtractConfig&) = delete;
        };

        [[nodiscard]] double huberCost(const double e, const double delta) noexcept {
            return e <= delta ? (0.5 * e * e) : (delta * (e - 0.5 * delta));
        }

        // Grid key for O(N) spatial neighbor candidate lookup during match graph construction.
        [[nodiscard]] uint64_t gridCellKey2D(const double x, const double y, const double inv_cell) noexcept {
            const auto ix = static_cast<int32_t>(std::floor(x * inv_cell));
            const auto iy = static_cast<int32_t>(std::floor(y * inv_cell));
            return (uint64_t(uint32_t(ix)) << 32) | uint64_t(uint32_t(iy));
        }

        // [0..5] ext0, [6..11] ext1, [12..19] intr0, [20..27] intr1
        constexpr int kGlobDim = 28;

        struct StagedTrackObs {
            uint32_t b_rig = 0;
            int ext_off = 0;
            int intr_off = 0;
            double w = 1.0;
            Eigen::Vector2d res = Eigen::Vector2d::Zero();
            Eigen::Matrix<double, 2, 6> Jrig = Eigen::Matrix<double, 2, 6>::Zero();
            Eigen::Matrix<double, 2, 6> Jext = Eigen::Matrix<double, 2, 6>::Zero();
            Eigen::Matrix<double, 2, 8> J_intr = Eigen::Matrix<double, 2, 8>::Zero();
        };
    } // namespace

    VisualRefinementStats optimizeVisualLidarBa(
        std::vector<CapturedRigPair>& rig_pairs,
        const std::vector<TersusCameraCalibration>& factory_cameras,
        std::vector<VisualTrack>& tracks,
        const std::stop_token stop,
        const VoxelSurfelMap* global_surfel_map) {
        VisualRefinementStats stats;
        if (rig_pairs.empty() || factory_cameras.size() < 2 || tracks.empty())
            return stats;

        const size_t Np = rig_pairs.size();
        const int glob_base = int(6 * Np);
        const int cam_dim = glob_base + kGlobDim;
        const size_t num_chunks = std::clamp<size_t>(tracks.size() / 512, 1, 32);

        std::array<TersusCameraCalibration, 2> opt_cams = {factory_cameras[0], factory_cameras[1]};
        const std::array<TersusCameraCalibration, 2> fac_cams = {factory_cameras[0], factory_cameras[1]};
        stats.refined_cameras = fac_cams;
        stats.refined_R_cam_imu = {fac_cams[0].R_cam_imu, fac_cams[1].R_cam_imu};
        stats.refined_t_cam_imu = {fac_cams[0].t_cam_imu, fac_cams[1].t_cam_imu};

        size_t init_active = 0;
        for (const auto& tr : tracks)
            if (tr.active)
                ++init_active;
        const bool refine_intrinsics = (init_active >= 200 && Np >= 10);
        stats.intrinsics_refined = refine_intrinsics;

        auto attachLidarSurfelPriors = [&]() -> size_t {
            if (!global_surfel_map || global_surfel_map->voxelCount() < 50) {
                for (auto& tr : tracks)
                    tr.has_lidar_plane = false;
                return 0;
            }
            std::vector<size_t> chunk_hits(num_chunks, 0);
            tbb::parallel_for(size_t(0), num_chunks, [&](const size_t ci) {
                const size_t t0 = (ci * tracks.size()) / num_chunks;
                const size_t t1 = ((ci + 1) * tracks.size()) / num_chunks;
                size_t hits = 0;
                for (size_t ti = t0; ti < t1; ++ti) {
                    auto& tr = tracks[ti];
                    tr.has_lidar_plane = false;
                    if (!tr.active || !tr.X.allFinite())
                        continue;
                    Eigen::Vector3d c, n;
                    if (global_surfel_map->findNearestPlane(tr.X, 0.45 * 0.45, c, n) &&
                        std::abs(n.dot(tr.X - c)) < 0.25) {
                        tr.has_lidar_plane = true;
                        tr.lidar_c = c;
                        tr.lidar_n = n;
                        ++hits;
                    }
                }
                chunk_hits[ci] = hits;
            });
            size_t total = 0;
            for (const size_t h : chunk_hits)
                total += h;
            return total;
        };

        auto computeReprojStats = [&](double& median_out, double& p95_out, double& rmse_out, size_t& count_out) {
            std::vector<double> errs;
            errs.reserve(tracks.size() * 4);
            double sq_sum = 0.0;
            for (const auto& tr : tracks) {
                if (!tr.active)
                    continue;
                for (const auto& o : tr.obs) {
                    if (o.pair_idx >= Np || o.lens_idx >= 2)
                        continue;
                    const auto& rp = rig_pairs[o.pair_idx];
                    const auto& cam = opt_cams[o.lens_idx];
                    const Eigen::Vector3d p_I_pair = rp.R_WI.transpose() * (tr.X - rp.p_WI);
                    const Eigen::Vector3d p_I_f =
                        rp.frame_dR[o.lens_idx].transpose() * (p_I_pair - rp.frame_dp[o.lens_idx]);
                    const Eigen::Vector3d p_C = cam.R_cam_imu * p_I_f + cam.t_cam_imu;
                    double u = 0.0, v = 0.0;
                    if (!projectFisheyeWithJacobian(cam, p_C, u, v, nullptr))
                        continue;
                    const double e = std::hypot(u - o.uv.x(), v - o.uv.y());
                    errs.push_back(e);
                    sq_sum += e * e;
                }
            }
            count_out = errs.size();
            if (errs.empty()) {
                median_out = 0.0;
                p95_out = 0.0;
                rmse_out = 0.0;
                return;
            }
            rmse_out = std::sqrt(sq_sum / double(errs.size()));
            const size_t p50_idx = errs.size() / 2;
            std::nth_element(errs.begin(), errs.begin() + ptrdiff_t(p50_idx), errs.end());
            median_out = errs[p50_idx];
            const size_t p95_idx = std::min(errs.size() - 1, size_t(std::floor(0.95 * double(errs.size() - 1))));
            std::nth_element(errs.begin(), errs.begin() + ptrdiff_t(p95_idx), errs.end());
            p95_out = errs[p95_idx];
        };

        double med_init = 0.0, p95_init = 0.0, rmse_init = 0.0;
        size_t obs_init = 0;
        computeReprojStats(med_init, p95_init, rmse_init, obs_init);
        stats.reproj_before_median_px = med_init;

        double lambda = 1e-2;
        constexpr double kHuberPx = 1.5;
        constexpr double kGatePx = 12.0;
        constexpr double kCappedObsCost = kHuberPx * (kGatePx - 0.5 * kHuberPx);
        constexpr double kPriorSigmaT = 0.030;       // 3 cm metric LiDAR rig prior
        constexpr double kPriorSigmaR = 0.006;       // 0.34 deg metric LiDAR rig prior
        constexpr double kExtSigmaT = 0.006;         // 6 mm factory extrinsic prior
        constexpr double kExtSigmaR = 0.005;         // 0.29 deg factory extrinsic prior
        constexpr double kSurfelSigmaM = 0.075;      // 0.25 * 0.30 m surfel voxel resolution
        constexpr double kSurfelHuberSigma = 1.3333; // 0.10 m / 0.075 m
        const double wr_rig = 1.0 / (kPriorSigmaR * kPriorSigmaR);
        const double wt_rig = 1.0 / (kPriorSigmaT * kPriorSigmaT);
        const double wr_ext = 1.0 / (kExtSigmaR * kExtSigmaR);
        const double wt_ext = 1.0 / (kExtSigmaT * kExtSigmaT);
        const double inv_surfel_var = 1.0 / (kSurfelSigmaM * kSurfelSigmaM);

        std::array<std::array<double, 8>, 2> intr_inv_var{};
        std::array<double, 2> asp_inv_var{};
        for (size_t l = 0; l < 2; ++l) {
            const double sf_x = std::max(5.0, 0.015 * fac_cams[l].fx);
            const double sf_y = std::max(5.0, 0.015 * fac_cams[l].fy);
            const double s_asp = std::max(1.0, 0.003 * fac_cams[l].fx);
            const std::array<double, 8> sigmas{sf_x, sf_y, 10.0, 10.0, 0.03, 0.02, 0.01, 0.005};
            for (size_t j = 0; j < 8; ++j)
                intr_inv_var[l][j] = 1.0 / (sigmas[j] * sigmas[j]);
            asp_inv_var[l] = 1.0 / (s_asp * s_asp);
        }

        auto intrDelta = [&](const size_t l) -> Eigen::Matrix<double, 8, 1> {
            Eigen::Matrix<double, 8, 1> d;
            d << (opt_cams[l].fx - fac_cams[l].fx),
                (opt_cams[l].fy - fac_cams[l].fy),
                (opt_cams[l].cx - fac_cams[l].cx),
                (opt_cams[l].cy - fac_cams[l].cy),
                (opt_cams[l].k[0] - fac_cams[l].k[0]),
                (opt_cams[l].k[1] - fac_cams[l].k[1]),
                (opt_cams[l].k[2] - fac_cams[l].k[2]),
                (opt_cams[l].k[3] - fac_cams[l].k[3]);
            return d;
        };

        auto evaluateObjective = [&]() -> double {
            double prior_cost = 0.0;
            for (size_t k = 0; k < Np; ++k) {
                const Eigen::Vector3d er = engine::logSO3(rig_pairs[k].R_WI_lidar.transpose() * rig_pairs[k].R_WI);
                const Eigen::Vector3d et = rig_pairs[k].p_WI - rig_pairs[k].p_WI_lidar;
                prior_cost += 0.5 * (wr_rig * er.squaredNorm() + wt_rig * et.squaredNorm());
            }
            for (size_t l = 0; l < 2; ++l) {
                const Eigen::Vector3d er = engine::logSO3(opt_cams[l].R_cam_imu * fac_cams[l].R_cam_imu.transpose());
                const Eigen::Vector3d et = opt_cams[l].t_cam_imu - fac_cams[l].t_cam_imu;
                prior_cost += 0.5 * (wr_ext * er.squaredNorm() + wt_ext * et.squaredNorm());
                if (refine_intrinsics) {
                    const auto di = intrDelta(l);
                    for (int j = 0; j < 8; ++j)
                        prior_cost += 0.5 * intr_inv_var[l][size_t(j)] * di(j) * di(j);
                    const double dasp = di(0) - di(1);
                    prior_cost += 0.5 * asp_inv_var[l] * dasp * dasp;
                }
            }
            std::vector<double> chunk_costs(num_chunks, 0.0);
            tbb::parallel_for(size_t(0), num_chunks, [&](const size_t ci) {
                const size_t t0 = (ci * tracks.size()) / num_chunks;
                const size_t t1 = ((ci + 1) * tracks.size()) / num_chunks;
                double c = 0.0;
                for (size_t ti = t0; ti < t1; ++ti) {
                    const auto& tr = tracks[ti];
                    if (!tr.active)
                        continue;
                    if (tr.has_lidar_plane) {
                        const double e_s = std::abs(tr.lidar_n.dot(tr.X - tr.lidar_c)) / kSurfelSigmaM;
                        c += huberCost(e_s, kSurfelHuberSigma);
                    }
                    for (const auto& o : tr.obs) {
                        if (o.pair_idx >= Np || o.lens_idx >= 2)
                            continue;
                        const auto& rp = rig_pairs[o.pair_idx];
                        const auto& cam = opt_cams[o.lens_idx];
                        const Eigen::Vector3d p_I_pair = rp.R_WI.transpose() * (tr.X - rp.p_WI);
                        const Eigen::Vector3d p_I_f =
                            rp.frame_dR[o.lens_idx].transpose() * (p_I_pair - rp.frame_dp[o.lens_idx]);
                        const Eigen::Vector3d p_C = cam.R_cam_imu * p_I_f + cam.t_cam_imu;
                        double u = 0.0, v = 0.0;
                        if (!projectFisheyeWithJacobian(cam, p_C, u, v, nullptr)) {
                            c += kCappedObsCost;
                            continue;
                        }
                        const double e = std::hypot(u - o.uv.x(), v - o.uv.y());
                        c += e > kGatePx ? kCappedObsCost : huberCost(e, kHuberPx);
                    }
                }
                chunk_costs[ci] = c;
            });
            double total = prior_cost;
            for (const double c : chunk_costs)
                total += c;
            return total;
        };

        struct TrackCache {
            Eigen::Matrix3d Hpp_inv = Eigen::Matrix3d::Zero();
            Eigen::Vector3d gp = Eigen::Vector3d::Zero();
            Eigen::Matrix<double, kGlobDim, 3> Hgp = Eigen::Matrix<double, kGlobDim, 3>::Zero();
            std::vector<std::pair<uint32_t, Eigen::Matrix<double, 6, 3>>> Jcp;
            bool valid = false;
        };

        struct ChunkAccum {
            std::unordered_map<uint64_t, Eigen::Matrix<double, 6, 6>> rig_upper;
            std::vector<Eigen::Matrix<double, 6, kGlobDim>> rig_glob;
            Eigen::Matrix<double, kGlobDim, kGlobDim> glob_glob = Eigen::Matrix<double, kGlobDim, kGlobDim>::Zero();
            Eigen::VectorXd g_cam;
        };

        auto runBaStage = [&](const int max_iters) {
            std::vector<TrackCache> caches(tracks.size());
            std::vector<ChunkAccum> chunks(num_chunks);
            for (auto& ch : chunks) {
                ch.rig_glob.resize(Np, Eigen::Matrix<double, 6, kGlobDim>::Zero());
                ch.g_cam = Eigen::VectorXd::Zero(cam_dim);
            }

            for (int iter = 0; iter < max_iters; ++iter) {
                if (stop.stop_requested())
                    return;

                const double total_cost = evaluateObjective();

                tbb::parallel_for(size_t(0), num_chunks, [&](const size_t ci) {
                    auto& ch = chunks[ci];
                    ch.rig_upper.clear();
                    if (ch.rig_upper.bucket_count() < Np * 2)
                        ch.rig_upper.reserve(Np * 4);
                    for (auto& rg : ch.rig_glob)
                        rg.setZero();
                    ch.glob_glob.setZero();
                    ch.g_cam.setZero();

                    auto addRigUpper = [&](const uint32_t bi, const uint32_t bj, const Eigen::Matrix<double, 6, 6>& M) {
                        const uint64_t key = (uint64_t(bi) << 32) | uint64_t(bj);
                        ch.rig_upper.try_emplace(key, Eigen::Matrix<double, 6, 6>::Zero()).first->second.noalias() += M;
                    };

                    const size_t t0 = (ci * tracks.size()) / num_chunks;
                    const size_t t1 = ((ci + 1) * tracks.size()) / num_chunks;

                    std::vector<uint32_t> blk_ids;
                    std::vector<Eigen::Matrix<double, 6, 3>> blk_Hcp;
                    std::vector<StagedTrackObs> track_obs;
                    blk_ids.reserve(16);
                    blk_Hcp.reserve(16);
                    track_obs.reserve(16);

                    for (size_t ti = t0; ti < t1; ++ti) {
                        caches[ti].valid = false;
                        caches[ti].Jcp.clear();
                        const auto& tr = tracks[ti];
                        if (!tr.active)
                            continue;

                        Eigen::Matrix3d Hpp = Eigen::Matrix3d::Zero();
                        Eigen::Vector3d gp = Eigen::Vector3d::Zero();
                        Eigen::Matrix<double, kGlobDim, 3> Hgp = Eigen::Matrix<double, kGlobDim, 3>::Zero();
                        blk_ids.clear();
                        blk_Hcp.clear();
                        track_obs.clear();

                        auto findOrAdd = [&](const uint32_t bid) -> size_t {
                            for (size_t i = 0; i < blk_ids.size(); ++i)
                                if (blk_ids[i] == bid)
                                    return i;
                            blk_ids.push_back(bid);
                            blk_Hcp.push_back(Eigen::Matrix<double, 6, 3>::Zero());
                            return blk_ids.size() - 1;
                        };

                        for (const auto& o : tr.obs) {
                            if (o.pair_idx >= Np || o.lens_idx >= 2)
                                continue;
                            const auto& rp = rig_pairs[o.pair_idx];
                            const auto& cam = opt_cams[o.lens_idx];
                            const Eigen::Matrix3d dR_T = rp.frame_dR[o.lens_idx].transpose();
                            const Eigen::Vector3d p_I_pair = rp.R_WI.transpose() * (tr.X - rp.p_WI);
                            const Eigen::Vector3d p_I_f = dR_T * (p_I_pair - rp.frame_dp[o.lens_idx]);
                            const Eigen::Vector3d p_C = cam.R_cam_imu * p_I_f + cam.t_cam_imu;
                            double u = 0.0, v = 0.0;
                            Eigen::Matrix<double, 2, 3> J_proj;
                            Eigen::Matrix<double, 2, 8> J_intr = Eigen::Matrix<double, 2, 8>::Zero();
                            if (!projectFisheyeWithJacobian(cam, p_C, u, v, &J_proj,
                                                            refine_intrinsics ? &J_intr : nullptr))
                                continue;
                            const Eigen::Vector2d res(u - o.uv.x(), v - o.uv.y());
                            const double e = res.norm();
                            if (e > kGatePx)
                                continue;
                            const double w = e <= kHuberPx ? 1.0 : (kHuberPx / e);

                            const Eigen::Matrix3d R_eff = cam.R_cam_imu * dR_T;
                            const Eigen::Matrix3d dpc_dX = R_eff * rp.R_WI.transpose();
                            const Eigen::Matrix<double, 2, 3> Jp = J_proj * dpc_dX;

                            Eigen::Matrix<double, 2, 6> Jrig;
                            Jrig.leftCols<3>() = J_proj * (R_eff * engine::skew(p_I_pair));
                            Jrig.rightCols<3>() = -Jp;

                            const Eigen::Vector3d RpI = cam.R_cam_imu * p_I_f;
                            Eigen::Matrix<double, 2, 6> Jext;
                            Jext.leftCols<3>() = -J_proj * engine::skew(RpI);
                            Jext.rightCols<3>() = J_proj;

                            const uint32_t b_rig = uint32_t(o.pair_idx);
                            const int ext_off = int(6 * o.lens_idx);
                            const int intr_off = int(12 + 8 * o.lens_idx);

                            Hpp.noalias() += w * (Jp.transpose() * Jp);
                            gp.noalias() += w * (Jp.transpose() * res);
                            const size_t ir = findOrAdd(b_rig);
                            blk_Hcp[ir].noalias() += w * (Jrig.transpose() * Jp);
                            Hgp.middleRows<6>(ext_off).noalias() += w * (Jext.transpose() * Jp);
                            if (refine_intrinsics)
                                Hgp.middleRows<8>(intr_off).noalias() += w * (J_intr.transpose() * Jp);

                            track_obs.push_back({b_rig, ext_off, intr_off, w, res, Jrig, Jext, J_intr});
                        }

                        if (track_obs.size() < 2)
                            continue;

                        if (tr.has_lidar_plane) {
                            const double r_s = tr.lidar_n.dot(tr.X - tr.lidar_c);
                            const double e_s = std::abs(r_s) / kSurfelSigmaM;
                            const double hw = e_s <= kSurfelHuberSigma ? 1.0 : (kSurfelHuberSigma / e_s);
                            const double ws = hw * inv_surfel_var;
                            Hpp.noalias() += ws * (tr.lidar_n * tr.lidar_n.transpose());
                            gp.noalias() += (ws * r_s) * tr.lidar_n;
                        }

                        Hpp.diagonal().array() += lambda + 1e-4;
                        Eigen::LLT<Eigen::Matrix3d> llt(Hpp);
                        if (llt.info() != Eigen::Success)
                            continue;
                        const Eigen::Matrix3d Hpp_inv = llt.solve(Eigen::Matrix3d::Identity());
                        const Eigen::Vector3d Hpp_inv_gp = Hpp_inv * gp;

                        // Commit camera normal equations only once the track has >= 2 valid observations
                        // and an invertible 3x3 point Hessian so single-view/degenerate tracks never enter
                        // the Schur complement as un-eliminated fixed 3D points.
                        for (const auto& so : track_obs) {
                            addRigUpper(so.b_rig, so.b_rig, so.w * (so.Jrig.transpose() * so.Jrig));
                            ch.rig_glob[so.b_rig].middleCols<6>(so.ext_off).noalias() +=
                                so.w * (so.Jrig.transpose() * so.Jext);
                            ch.glob_glob.block<6, 6>(so.ext_off, so.ext_off).noalias() +=
                                so.w * (so.Jext.transpose() * so.Jext);
                            ch.g_cam.segment<6>(int(6 * so.b_rig)).noalias() += so.w * (so.Jrig.transpose() * so.res);
                            ch.g_cam.segment<6>(glob_base + so.ext_off).noalias() +=
                                so.w * (so.Jext.transpose() * so.res);
                            if (refine_intrinsics) {
                                ch.rig_glob[so.b_rig].middleCols<8>(so.intr_off).noalias() +=
                                    so.w * (so.Jrig.transpose() * so.J_intr);
                                ch.glob_glob.block<8, 8>(so.intr_off, so.intr_off).noalias() +=
                                    so.w * (so.J_intr.transpose() * so.J_intr);
                                const Eigen::Matrix<double, 6, 8> H_ei = so.w * (so.Jext.transpose() * so.J_intr);
                                ch.glob_glob.block<6, 8>(so.ext_off, so.intr_off).noalias() += H_ei;
                                ch.glob_glob.block<8, 6>(so.intr_off, so.ext_off).noalias() += H_ei.transpose();
                                ch.g_cam.segment<8>(glob_base + so.intr_off).noalias() +=
                                    so.w * (so.J_intr.transpose() * so.res);
                            }
                        }

                        for (size_t a = 0; a < blk_ids.size(); ++a) {
                            const uint32_t ba = blk_ids[a];
                            const Eigen::Matrix<double, 6, 3> Ha_inv = blk_Hcp[a] * Hpp_inv;
                            ch.g_cam.segment<6>(int(6 * ba)).noalias() -= blk_Hcp[a] * Hpp_inv_gp;
                            ch.rig_glob[ba].noalias() -= Ha_inv * Hgp.transpose();
                            for (size_t b = a; b < blk_ids.size(); ++b) {
                                const uint32_t bb = blk_ids[b];
                                const Eigen::Matrix<double, 6, 6> sub = Ha_inv * blk_Hcp[b].transpose();
                                if (ba <= bb)
                                    addRigUpper(ba, bb, -sub);
                                else
                                    addRigUpper(bb, ba, -sub.transpose());
                            }
                        }
                        ch.g_cam.segment<kGlobDim>(glob_base).noalias() -= Hgp * Hpp_inv_gp;
                        ch.glob_glob.noalias() -= (Hgp * Hpp_inv) * Hgp.transpose();

                        caches[ti].Hpp_inv = Hpp_inv;
                        caches[ti].gp = gp;
                        caches[ti].Hgp = Hgp;
                        caches[ti].Jcp.reserve(blk_ids.size());
                        for (size_t a = 0; a < blk_ids.size(); ++a)
                            caches[ti].Jcp.emplace_back(blk_ids[a], blk_Hcp[a]);
                        caches[ti].valid = true;
                    }
                });

                // Deterministic sequential merge of fixed chunks.
                std::unordered_map<uint64_t, Eigen::Matrix<double, 6, 6>> S_rig_upper;
                S_rig_upper.reserve(Np * 10);
                std::vector<Eigen::Matrix<double, 6, kGlobDim>> S_rig_glob(
                    Np, Eigen::Matrix<double, 6, kGlobDim>::Zero());
                Eigen::Matrix<double, kGlobDim, kGlobDim> S_glob_glob =
                    Eigen::Matrix<double, kGlobDim, kGlobDim>::Zero();
                Eigen::VectorXd g_cam = Eigen::VectorXd::Zero(cam_dim);

                for (size_t ci = 0; ci < num_chunks; ++ci) {
                    const auto& ch = chunks[ci];
                    for (const auto& [key, M] : ch.rig_upper)
                        S_rig_upper.try_emplace(key, Eigen::Matrix<double, 6, 6>::Zero()).first->second.noalias() += M;
                    for (size_t k = 0; k < Np; ++k)
                        S_rig_glob[k].noalias() += ch.rig_glob[k];
                    S_glob_glob.noalias() += ch.glob_glob;
                    g_cam.noalias() += ch.g_cam;
                }

                // 1. Metric LiDAR rig pose priors.
                for (size_t k = 0; k < Np; ++k) {
                    const Eigen::Vector3d er = engine::logSO3(rig_pairs[k].R_WI_lidar.transpose() * rig_pairs[k].R_WI);
                    const Eigen::Vector3d et = rig_pairs[k].p_WI - rig_pairs[k].p_WI_lidar;
                    const uint64_t dkey = (uint64_t(uint32_t(k)) << 32) | uint64_t(uint32_t(k));
                    auto& B = S_rig_upper.try_emplace(dkey, Eigen::Matrix<double, 6, 6>::Zero()).first->second;
                    B.topLeftCorner<3, 3>().diagonal().array() += wr_rig;
                    B.bottomRightCorner<3, 3>().diagonal().array() += wt_rig;
                    g_cam.segment<3>(int(6 * k)) += wr_rig * er;
                    g_cam.segment<3>(int(6 * k + 3)) += wt_rig * et;
                }

                // 2. Factory camera-to-IMU extrinsic and OPENCV_FISHEYE intrinsic priors.
                for (size_t l = 0; l < 2; ++l) {
                    const int ext_off = int(6 * l);
                    const Eigen::Vector3d er = engine::logSO3(opt_cams[l].R_cam_imu * fac_cams[l].R_cam_imu.transpose());
                    const Eigen::Vector3d et = opt_cams[l].t_cam_imu - fac_cams[l].t_cam_imu;
                    S_glob_glob.block<3, 3>(ext_off, ext_off).diagonal().array() += wr_ext;
                    S_glob_glob.block<3, 3>(ext_off + 3, ext_off + 3).diagonal().array() += wt_ext;
                    g_cam.segment<3>(glob_base + ext_off) += wr_ext * er;
                    g_cam.segment<3>(glob_base + ext_off + 3) += wt_ext * et;

                    const int intr_off = int(12 + 8 * l);
                    if (refine_intrinsics) {
                        const auto di = intrDelta(l);
                        for (int j = 0; j < 8; ++j) {
                            S_glob_glob(intr_off + j, intr_off + j) += intr_inv_var[l][size_t(j)];
                            g_cam(glob_base + intr_off + j) += intr_inv_var[l][size_t(j)] * di(j);
                        }
                        const double dasp = di(0) - di(1);
                        const double wa = asp_inv_var[l];
                        S_glob_glob(intr_off + 0, intr_off + 0) += wa;
                        S_glob_glob(intr_off + 1, intr_off + 1) += wa;
                        S_glob_glob(intr_off + 0, intr_off + 1) -= wa;
                        S_glob_glob(intr_off + 1, intr_off + 0) -= wa;
                        g_cam(glob_base + intr_off + 0) += wa * dasp;
                        g_cam(glob_base + intr_off + 1) -= wa * dasp;
                    } else {
                        for (int j = 0; j < 8; ++j)
                            S_glob_glob(intr_off + j, intr_off + j) = 1e12;
                    }
                }

                // Assemble strictly upper-triangular sparse matrix for fast Eigen CPU SimplicialLDLT<Upper>.
                std::vector<Eigen::Triplet<double>> triplets;
                triplets.reserve(S_rig_upper.size() * 36 + Np * 6 * kGlobDim + kGlobDim * kGlobDim);
                for (const auto& [key, M] : S_rig_upper) {
                    const uint32_t ui = uint32_t(key >> 32);
                    const uint32_t uj = uint32_t(key & 0xffffffffu);
                    const int bi = int(6 * ui);
                    const int bj = int(6 * uj);
                    for (int r = 0; r < 6; ++r) {
                        const int c0 = (ui == uj) ? r : 0;
                        for (int c = c0; c < 6; ++c) {
                            double val = M(r, c);
                            if (ui == uj && r == c)
                                val += lambda * std::max(1.0, std::abs(val)) + 1e-4;
                            if (val != 0.0)
                                triplets.emplace_back(bi + r, bj + c, val);
                        }
                    }
                }
                for (size_t k = 0; k < Np; ++k) {
                    const int bi = int(6 * k);
                    const auto& RG = S_rig_glob[k];
                    for (int r = 0; r < 6; ++r)
                        for (int c = 0; c < kGlobDim; ++c)
                            if (RG(r, c) != 0.0)
                                triplets.emplace_back(bi + r, glob_base + c, RG(r, c));
                }
                for (int r = 0; r < kGlobDim; ++r) {
                    for (int c = r; c < kGlobDim; ++c) {
                        double val = S_glob_glob(r, c);
                        if (r == c)
                            val += lambda * std::max(1.0, std::abs(val)) + 1e-4;
                        if (val != 0.0)
                            triplets.emplace_back(glob_base + r, glob_base + c, val);
                    }
                }

                Eigen::SparseMatrix<double> S_mat(cam_dim, cam_dim);
                S_mat.setFromTriplets(triplets.begin(), triplets.end());
                Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>, Eigen::Upper> solver;
                solver.compute(S_mat);
                if (solver.info() != Eigen::Success) {
                    lambda = std::min(lambda * 10.0, 1e4);
                    continue;
                }
                const Eigen::VectorXd dx_cam = -solver.solve(g_cam);
                if (solver.info() != Eigen::Success || !dx_cam.allFinite()) {
                    lambda = std::min(lambda * 10.0, 1e4);
                    continue;
                }

                // Validate proposed intrinsics & lens monotonicity before mutating poses/points.
                std::array<TersusCameraCalibration, 2> cand_cams = opt_cams;
                bool intr_ok = true;
                for (size_t l = 0; l < 2; ++l) {
                    const int ext_off = glob_base + int(6 * l);
                    cand_cams[l].R_cam_imu =
                        engine::orthonormalizeSO3(engine::expSO3(dx_cam.segment<3>(ext_off)) * opt_cams[l].R_cam_imu);
                    cand_cams[l].t_cam_imu = opt_cams[l].t_cam_imu + dx_cam.segment<3>(ext_off + 3);
                    if (refine_intrinsics) {
                        const int intr_off = glob_base + int(12 + 8 * l);
                        cand_cams[l].fx += dx_cam(intr_off + 0);
                        cand_cams[l].fy += dx_cam(intr_off + 1);
                        cand_cams[l].cx += dx_cam(intr_off + 2);
                        cand_cams[l].cy += dx_cam(intr_off + 3);
                        for (int j = 0; j < 4; ++j)
                            cand_cams[l].k[size_t(j)] += dx_cam(intr_off + 4 + j);
                        if (!(cand_cams[l].fx > 0.6 * fac_cams[l].fx && cand_cams[l].fx < 1.4 * fac_cams[l].fx) ||
                            !(cand_cams[l].fy > 0.6 * fac_cams[l].fy && cand_cams[l].fy < 1.4 * fac_cams[l].fy) ||
                            std::abs(cand_cams[l].cx - fac_cams[l].cx) > 35.0 ||
                            std::abs(cand_cams[l].cy - fac_cams[l].cy) > 35.0) {
                            intr_ok = false;
                            break;
                        }
                        cand_cams[l].theta_max = cand_cams[l].computeDomainThetaMax(
                            cand_cams[l].k, std::min(cand_cams[l].fx, cand_cams[l].fy));
                        const double min_theta_ok = std::min(1.35, 0.85 * fac_cams[l].theta_max);
                        if (!(cand_cams[l].theta_max >= min_theta_ok) || !std::isfinite(cand_cams[l].theta_max) ||
                            !rig::unproject(cand_cams[l].toRigLensCalibration(),
                                            Eigen::Vector2d(cand_cams[l].cx, cand_cams[l].cy))
                                 .has_value()) {
                            intr_ok = false;
                            break;
                        }
                    }
                }
                if (!intr_ok) {
                    lambda = std::min(lambda * 10.0, 1e4);
                    continue;
                }

                std::vector<Eigen::Matrix3d> R_bak(Np);
                std::vector<Eigen::Vector3d> p_bak(Np);
                for (size_t k = 0; k < Np; ++k) {
                    R_bak[k] = rig_pairs[k].R_WI;
                    p_bak[k] = rig_pairs[k].p_WI;
                    rig_pairs[k].R_WI =
                        engine::orthonormalizeSO3(rig_pairs[k].R_WI * engine::expSO3(dx_cam.segment<3>(int(6 * k))));
                    rig_pairs[k].p_WI += dx_cam.segment<3>(int(6 * k + 3));
                }
                const auto cams_bak = opt_cams;
                opt_cams = cand_cams;

                std::vector<Eigen::Vector3d> X_bak(tracks.size());
                const Eigen::Matrix<double, kGlobDim, 1> dx_glob = dx_cam.segment<kGlobDim>(glob_base);
                tbb::parallel_for(size_t(0), num_chunks, [&](const size_t ci) {
                    const size_t t0 = (ci * tracks.size()) / num_chunks;
                    const size_t t1 = ((ci + 1) * tracks.size()) / num_chunks;
                    for (size_t ti = t0; ti < t1; ++ti) {
                        X_bak[ti] = tracks[ti].X;
                        if (!caches[ti].valid)
                            continue;
                        Eigen::Vector3d rhs = caches[ti].gp + caches[ti].Hgp.transpose() * dx_glob;
                        for (const auto& [bid, Hcp] : caches[ti].Jcp)
                            rhs.noalias() += Hcp.transpose() * dx_cam.segment<6>(int(6 * bid));
                        const Eigen::Vector3d dX = -(caches[ti].Hpp_inv * rhs);
                        if (dX.allFinite() && dX.norm() < 5.0)
                            tracks[ti].X += dX;
                    }
                });

                const double new_cost = evaluateObjective();
                if (new_cost < total_cost) {
                    lambda = std::max(lambda * 0.35, 1e-5);
                    if ((total_cost - new_cost) / std::max(total_cost, 1.0) < 1e-4)
                        break;
                } else {
                    for (size_t k = 0; k < Np; ++k) {
                        rig_pairs[k].R_WI = R_bak[k];
                        rig_pairs[k].p_WI = p_bak[k];
                    }
                    opt_cams = cams_bak;
                    for (size_t ti = 0; ti < tracks.size(); ++ti)
                        tracks[ti].X = X_bak[ti];
                    lambda = std::min(lambda * 5.0, 1e4);
                }
            }
        };

        (void)attachLidarSurfelPriors();
        runBaStage(10);

        // Outlier pruning (> 3.0 px) followed by surfel re-attachment and a polish stage.
        for (auto& tr : tracks) {
            if (!tr.active)
                continue;
            std::vector<VisualTrackObs> kept_obs;
            kept_obs.reserve(tr.obs.size());
            for (const auto& o : tr.obs) {
                if (o.pair_idx >= Np || o.lens_idx >= 2)
                    continue;
                const auto& rp = rig_pairs[o.pair_idx];
                const auto& cam = opt_cams[o.lens_idx];
                const Eigen::Vector3d p_I_pair = rp.R_WI.transpose() * (tr.X - rp.p_WI);
                const Eigen::Vector3d p_I_f =
                    rp.frame_dR[o.lens_idx].transpose() * (p_I_pair - rp.frame_dp[o.lens_idx]);
                const Eigen::Vector3d p_C = cam.R_cam_imu * p_I_f + cam.t_cam_imu;
                double u = 0.0, v = 0.0;
                if (projectFisheyeWithJacobian(cam, p_C, u, v, nullptr) &&
                    std::hypot(u - o.uv.x(), v - o.uv.y()) < 3.0) {
                    kept_obs.push_back(o);
                }
            }
            if (kept_obs.size() >= 2)
                tr.obs = std::move(kept_obs);
            else
                tr.active = false;
        }
        stats.lidar_surfel_priors = attachLidarSurfelPriors();
        runBaStage(8);

        double med_after = 0.0, p95_after = 0.0, rmse_after = 0.0;
        size_t obs_after = 0;
        computeReprojStats(med_after, p95_after, rmse_after, obs_after);

        double max_shift_mm = 0.0;
        for (const auto& rp : rig_pairs)
            max_shift_mm = std::max(max_shift_mm, (rp.p_WI - rp.p_WI_lidar).norm() * 1000.0);

        size_t active_tracks = 0;
        for (const auto& tr : tracks)
            if (tr.active)
                ++active_tracks;

        for (size_t l = 0; l < 2; ++l) {
            stats.refined_cameras[l] = opt_cams[l];
            stats.refined_R_cam_imu[l] = opt_cams[l].R_cam_imu;
            stats.refined_t_cam_imu[l] = opt_cams[l].t_cam_imu;
            stats.extrinsic_shift_mm[l] = (opt_cams[l].t_cam_imu - fac_cams[l].t_cam_imu).norm() * 1000.0;
            stats.extrinsic_rot_deg[l] =
                engine::logSO3(opt_cams[l].R_cam_imu * fac_cams[l].R_cam_imu.transpose()).norm() * (180.0 / std::numbers::pi);
            stats.intrinsics_dfx_pct[l] =
                fac_cams[l].fx > 0.0 ? 100.0 * (opt_cams[l].fx - fac_cams[l].fx) / fac_cams[l].fx : 0.0;
            stats.intrinsics_dcx_px[l] = opt_cams[l].cx - fac_cams[l].cx;
            stats.intrinsics_dcy_px[l] = opt_cams[l].cy - fac_cams[l].cy;
        }
        stats.reproj_after_median_px = med_after;
        stats.reproj_after_p95_px = p95_after;
        stats.reproj_after_rmse_px = rmse_after;
        stats.num_tracks = active_tracks;
        stats.num_observations = obs_after;
        stats.max_rig_shift_mm = max_shift_mm;
        return stats;
    }

    std::vector<VisualTrackObs> filterTrackObservationsAtExposure(
        const std::vector<VisualTrackObs>& obs,
        const Eigen::Vector3d& X,
        const std::vector<CapturedRigPair>& rig_pairs,
        const std::vector<TersusCameraCalibration>& cameras,
        const double max_reproj_px) {
        std::vector<VisualTrackObs> inlier_obs;
        inlier_obs.reserve(obs.size());
        for (const auto& o : obs) {
            if (o.pair_idx >= rig_pairs.size() || o.lens_idx >= cameras.size())
                continue;
            const auto& rp = rig_pairs[o.pair_idx];
            const auto& cam = cameras[o.lens_idx];
            Eigen::Matrix3d R_WC;
            Eigen::Vector3d C_W;
            computeLensPoseWorld(rp, o.lens_idx, cam, R_WC, C_W);
            const Eigen::Vector3d p_C = R_WC.transpose() * (X - C_W);
            const double dist = p_C.norm();
            if (dist < 0.5 || dist > 250.0)
                continue;
            double u = 0.0, v = 0.0;
            if (projectFisheyeWithJacobian(cam, p_C, u, v, nullptr) &&
                std::hypot(u - o.uv.x(), v - o.uv.y()) < max_reproj_px) {
                inlier_obs.push_back(o);
            }
        }
        return inlier_obs;
    }

    void collectRefinedVisualLandmarks(
        const std::vector<VisualTrack>& tracks,
        const std::vector<CapturedRigPair>& rig_pairs,
        const std::array<TersusCameraCalibration, 2>& cameras,
        std::vector<Eigen::Vector3f>& visual_points_out,
        std::vector<std::array<uint8_t, 3>>& visual_colors_out) {
        constexpr double kMaxCosParallaxMid = 0.9996573249755573; // cos(1.5 deg)
        constexpr double kMaxCosParallaxFar = 0.9999619230641713; // cos(0.5 deg)
        visual_points_out.reserve(visual_points_out.size() + tracks.size());
        visual_colors_out.reserve(visual_colors_out.size() + tracks.size());
        for (const auto& tr : tracks) {
            if (!tr.active || tr.obs.size() < 3 || !tr.X.allFinite())
                continue;
            double min_dist = 1e9;
            double err_sum = 0.0;
            size_t valid_obs = 0;
            std::vector<Eigen::Vector3d> rays_w;
            rays_w.reserve(tr.obs.size());
            for (const auto& o : tr.obs) {
                if (o.pair_idx >= rig_pairs.size() || o.lens_idx >= cameras.size())
                    continue;
                const auto& rp = rig_pairs[o.pair_idx];
                const auto& cam = cameras[o.lens_idx];
                Eigen::Matrix3d R_WC;
                Eigen::Vector3d C_W;
                computeLensPoseWorld(rp, o.lens_idx, cam, R_WC, C_W);
                const Eigen::Vector3d p_C = R_WC.transpose() * (tr.X - C_W);
                const double d = p_C.norm();
                if (!(d >= 0.5 && d <= 250.0))
                    continue;
                double u = 0.0, v = 0.0;
                if (!projectFisheyeWithJacobian(cam, p_C, u, v, nullptr))
                    continue;
                const double e = std::hypot(u - o.uv.x(), v - o.uv.y());
                if (e > 4.0)
                    continue;
                min_dist = std::min(min_dist, d);
                err_sum += e;
                ++valid_obs;
                const Eigen::Vector3d r = tr.X - C_W;
                const double rn = r.norm();
                if (rn > 1e-6)
                    rays_w.push_back(r / rn);
            }
            const double mean_err = (valid_obs > 0) ? (err_sum / double(valid_obs)) : 1e9;
            const bool is_far = (min_dist >= 20.0);
            const double max_err = is_far ? 2.0 : 3.0;
            const double max_cos_parallax = is_far ? kMaxCosParallaxFar : kMaxCosParallaxMid;
            if (valid_obs < 3 || min_dist < 6.0 || min_dist > 250.0 || mean_err >= max_err)
                continue;
            bool parallax_ok = false;
            for (size_t a = 0; a < rays_w.size() && !parallax_ok; ++a) {
                for (size_t b = a + 1; b < rays_w.size(); ++b) {
                    if (rays_w[a].dot(rays_w[b]) <= max_cos_parallax) {
                        parallax_ok = true;
                        break;
                    }
                }
            }
            if (!parallax_ok)
                continue;
            visual_points_out.push_back(tr.X.cast<float>());
            visual_colors_out.push_back(tr.rgb);
        }
    }

    VisualRefinementStats runVisualLidarRefinement(
        std::vector<CapturedRigPair>& rig_pairs,
        std::vector<CapturedCameraFrame>& cam_frames,
        const TersusMvpS1Capture& cap,
        const std::vector<TimedPose>& continuous_poses,
        const std::array<std::vector<uint8_t>, 2>& lowres_masks,
        const std::array<int, 2>& mask_w,
        const std::array<int, 2>& mask_h,
        const LioParams& params,
        const std::stop_token stop,
        const CaptureMaskSpec* capture_masks,
        const VoxelSurfelMap* global_surfel_map) {
        VisualRefinementStats stats;
        if (rig_pairs.size() < 4 || cam_frames.size() < 4 || cap.cameras.size() < 2)
            return stats;

        const auto t_start = Clock::now();
        LOG_INFO("LiDAR-Visual refinement: starting GPU PopSIFT calibration and BA on {} frames",
                 cam_frames.size());

        const std::array<rig::LensCalibration, 2> rig_cals = {
            cap.cameras[0].toRigLensCalibration(),
            cap.cameras[1].toRigLensCalibration(),
        };

        // 1. Extract GPU PopSIFT features using an RAII-scoped extraction config.
        {
            TrackingExtractConfig cfg = trackingExtractConfig();
            cfg.feature_extract_width = 1456;
            cfg.sift_filter_max_extrema = 3500;
            ScopedTrackingExtractConfig config_guard(cfg);
            TensorSift sift;

            constexpr size_t kDecodeBatch = 24;
            for (size_t batch_start = 0; batch_start < cam_frames.size(); batch_start += kDecodeBatch) {
                if (stop.stop_requested())
                    return stats;
                const size_t batch_end = std::min(cam_frames.size(), batch_start + kDecodeBatch);
                const size_t batch_n = batch_end - batch_start;
                std::vector<core::Tensor> decoded_imgs(batch_n);
                std::vector<int> dec_w(batch_n, 0), dec_h(batch_n, 0);

                tbb::parallel_for(size_t(0), batch_n, [&](const size_t bi) {
                    if (stop.stop_requested())
                        return;
                    const auto& cf = cam_frames[batch_start + bi];
                    if (cf.staged_jpg_path.empty())
                        return;
                    auto [raw_ptr, dw, dh, dc] = core::load_image_dct_preview(cf.staged_jpg_path, 1456);
                    if (!raw_ptr || dw <= 0 || dh <= 0 || dc < 3) {
                        if (raw_ptr)
                            core::free_image(raw_ptr);
                        return;
                    }
                    auto img_cpu =
                        core::Tensor::empty({size_t(dh), size_t(dw), 3}, core::Device::CPU, core::DataType::UInt8);
                    if (dc == 3) {
                        std::memcpy(img_cpu.ptr<uint8_t>(), raw_ptr, size_t(dw) * size_t(dh) * 3);
                    } else {
                        uint8_t* dst = img_cpu.ptr<uint8_t>();
                        for (size_t i = 0, n = size_t(dw) * size_t(dh); i < n; ++i) {
                            dst[3 * i + 0] = raw_ptr[dc * i + 0];
                            dst[3 * i + 1] = raw_ptr[dc * i + 1];
                            dst[3 * i + 2] = raw_ptr[dc * i + 2];
                        }
                    }
                    core::free_image(raw_ptr);
                    decoded_imgs[bi] = std::move(img_cpu);
                    dec_w[bi] = dw;
                    dec_h[bi] = dh;
                });

                for (size_t bi = 0; bi < batch_n; ++bi) {
                    if (stop.stop_requested())
                        return stats;
                    if (!decoded_imgs[bi].is_valid())
                        continue;
                    auto& cf = cam_frames[batch_start + bi];
                    const auto& cam = cap.cameras[cf.lens_index];
                    const auto& rcal = rig_cals[cf.lens_index];
                    const int dw = dec_w[bi];
                    const int dh = dec_h[bi];

                    std::vector<Keypoint> raw_kps;
                    DescriptorMatrix raw_desc;
                    sift.extract(decoded_imgs[bi], raw_kps, raw_desc, false, nullptr);

                    const double sx = double(cam.width) / double(dw);
                    const double sy = double(cam.height) / double(dh);
                    const bool has_frame_lowres = !cf.unified_lowres_mask.empty() &&
                                                  cf.unified_mask_w > 0 && cf.unified_mask_h > 0;
                    const auto& lmask = has_frame_lowres ? cf.unified_lowres_mask : lowres_masks[cf.lens_index];
                    const int mw = has_frame_lowres ? cf.unified_mask_w : mask_w[cf.lens_index];
                    const int mh = has_frame_lowres ? cf.unified_mask_h : mask_h[cf.lens_index];

                    std::vector<size_t> kept;
                    kept.reserve(raw_kps.size());
                    for (size_t k = 0; k < raw_kps.size(); ++k) {
                        const double u = double(raw_kps[k].pt.x) * sx;
                        const double v = double(raw_kps[k].pt.y) * sy;
                        const double u_norm = u / double(cam.width);
                        const double v_norm = v / double(cam.height);
                        bool masked_out = false;
                        if (capture_masks) {
                            if (!capture_masks->isPixelValid(
                                    cf.lens_index, cf.source_frame_index, u_norm, v_norm,
                                    lmask.empty() ? nullptr : lmask.data(), mw, mh, 2)) {
                                masked_out = true;
                            }
                        } else if (!lmask.empty() && mw > 0 && mh > 0) {
                            const int mx = std::clamp(int(u * double(mw) / double(cam.width)), 0, mw - 1);
                            const int my = std::clamp(int(v * double(mh) / double(cam.height)), 0, mh - 1);
                            if (lmask[size_t(my) * size_t(mw) + size_t(mx)] == 0)
                                masked_out = true;
                        }
                        if (masked_out) {
                            ++stats.masked_keypoints_rejected;
                            continue;
                        }
                        Eigen::Vector3d ray;
                        if (!unprojectFisheyeRay(rcal, u, v, ray))
                            continue;
                        const double kp_theta_limit =
                            cam.cropped_rectangular_fisheye ? std::min(cam.theta_max - 0.08, 1.80) : 1.48;
                        if (std::acos(std::clamp(ray.z(), -1.0, 1.0)) > kp_theta_limit)
                            continue;
                        if (capture_masks &&
                            !capture_masks->isPixelValid(cf.lens_index, cf.source_frame_index, u_norm, v_norm,
                                                         lmask.empty() ? nullptr : lmask.data(), mw, mh, 0)) {
                            ++stats.masked_keypoints_in_mask;
                        }
                        kept.push_back(k);
                    }

                    cf.kp_xy.resize(kept.size());
                    cf.kp_rgb.resize(kept.size());
                    std::vector<uint8_t> qbytes(kept.size() * kRootSiftDim);
                    raw_desc.ensureQuantized();
                    const uint8_t* img_rgb = decoded_imgs[bi].ptr<uint8_t>();
                    for (size_t i = 0; i < kept.size(); ++i) {
                        const size_t k = kept[i];
                        cf.kp_xy[i] = Eigen::Vector2d(double(raw_kps[k].pt.x) * sx, double(raw_kps[k].pt.y) * sy);
                        const int ix = std::clamp(static_cast<int>(std::lround(raw_kps[k].pt.x)), 0, dw - 1);
                        const int iy = std::clamp(static_cast<int>(std::lround(raw_kps[k].pt.y)), 0, dh - 1);
                        const size_t pix = (static_cast<size_t>(iy) * static_cast<size_t>(dw) + static_cast<size_t>(ix)) * 3;
                        cf.kp_rgb[i] = {img_rgb[pix + 0], img_rgb[pix + 1], img_rgb[pix + 2]};
                        std::memcpy(qbytes.data() + i * kRootSiftDim, raw_desc.uint8Row(k), kRootSiftDim);
                    }
                    cf.descriptors.setQuantizedOnly(kept.size(), std::move(qbytes));
                }
            }
        }

        if (stop.stop_requested())
            return stats;

        // 2. Build temporal + spatial-hashed revisit + cross-lens matching pairs.
        std::vector<DescriptorBatchItem> items;
        items.reserve(cam_frames.size());
        for (size_t i = 0; i < cam_frames.size(); ++i) {
            items.push_back({cam_frames[i].descriptors.uint8Bytes(), static_cast<uint32_t>(cam_frames[i].descriptors.rows)});
        }

        std::vector<DescriptorBatchPair> match_pairs;
        match_pairs.reserve(rig_pairs.size() * 8);

        for (size_t p = 0; p < rig_pairs.size(); ++p) {
            for (size_t l = 0; l < 2; ++l) {
                if (!rig_pairs[p].cam_frame_idx[l])
                    continue;
                const uint32_t fa = static_cast<uint32_t>(*rig_pairs[p].cam_frame_idx[l]);
                for (size_t step : {size_t(1), size_t(2), size_t(4)}) {
                    if (p + step < rig_pairs.size() && rig_pairs[p + step].cam_frame_idx[l]) {
                        const uint32_t fb = static_cast<uint32_t>(*rig_pairs[p + step].cam_frame_idx[l]);
                        match_pairs.push_back({fa, fb});
                    }
                }
            }
            if (rig_pairs[p].cam_frame_idx[0] && rig_pairs[p].cam_frame_idx[1]) {
                match_pairs.push_back(
                    {static_cast<uint32_t>(*rig_pairs[p].cam_frame_idx[0]),
                     static_cast<uint32_t>(*rig_pairs[p].cam_frame_idx[1])});
            }
        }

        // O(N) spatial hash over XY rig positions for revisit pairs.
        constexpr double kRevisitCellM = 3.5;
        constexpr double kInvRevisitCell = 1.0 / kRevisitCellM;
        std::unordered_map<uint64_t, std::vector<size_t>> pos_grid;
        pos_grid.reserve(rig_pairs.size());
        for (size_t p = 0; p < rig_pairs.size(); ++p) {
            const auto& pos = rig_pairs[p].p_WI_lidar;
            pos_grid[gridCellKey2D(pos.x(), pos.y(), kInvRevisitCell)].push_back(p);
        }

        for (size_t p = 0; p < rig_pairs.size(); p += 2) {
            const auto& pos = rig_pairs[p].p_WI_lidar;
            const auto cx = static_cast<int32_t>(std::floor(pos.x() * kInvRevisitCell));
            const auto cy = static_cast<int32_t>(std::floor(pos.y() * kInvRevisitCell));
            size_t added_for_p = 0;
            for (int32_t dx = -1; dx <= 1 && added_for_p < 4; ++dx) {
                for (int32_t dy = -1; dy <= 1 && added_for_p < 4; ++dy) {
                    const uint64_t key = (uint64_t(uint32_t(cx + dx)) << 32) | uint64_t(uint32_t(cy + dy));
                    const auto it = pos_grid.find(key);
                    if (it == pos_grid.end())
                        continue;
                    for (const size_t q : it->second) {
                        if (q < p + 20 || (q & 1U) != 0)
                            continue;
                        if ((rig_pairs[q].p_WI_lidar - pos).squaredNorm() >= 3.5 * 3.5)
                            continue;
                        const Eigen::Vector3d f1 = rig_pairs[p].R_WI_lidar.col(0);
                        const Eigen::Vector3d f2 = rig_pairs[q].R_WI_lidar.col(0);
                        const bool same_dir = f1.dot(f2) > 0.35;
                        for (size_t l = 0; l < 2; ++l) {
                            const size_t l_other = same_dir ? l : (1 - l);
                            if (rig_pairs[p].cam_frame_idx[l] && rig_pairs[q].cam_frame_idx[l_other]) {
                                match_pairs.push_back(
                                    {static_cast<uint32_t>(*rig_pairs[p].cam_frame_idx[l]),
                                     static_cast<uint32_t>(*rig_pairs[q].cam_frame_idx[l_other])});
                            }
                        }
                        if (++added_for_p >= 4)
                            break;
                    }
                }
            }
        }

        if (stop.stop_requested())
            return stats;

        SiftMatchConfig mcfg;
        mcfg.max_ratio = 0.78f;
        mcfg.max_distance = 0.65f;
        mcfg.cross_check = true;
        const auto all_matches = matchSiftGpuBatch(items, match_pairs, mcfg);

        // Free descriptor matrices right after GPU matching completes to bound host RAM.
        for (auto& cf : cam_frames)
            cf.descriptors = DescriptorMatrix{};

        if (stop.stop_requested())
            return stats;

        // 3. Calibrate sub-millisecond camera-to-LiDAR time offset dt in [-80 ms, +80 ms].
        auto evalTimeOffset = [&](const double dt_s) -> double {
            std::vector<double> errs;
            errs.reserve(10000);
            const int64_t dt_ns = static_cast<int64_t>(std::llround(dt_s * 1e9));
            const size_t stride = std::max<size_t>(1, match_pairs.size() / 220);

            for (size_t mi = 0; mi < match_pairs.size(); mi += stride) {
                const auto& pr = match_pairs[mi];
                const auto& mlist = all_matches[mi];
                if (mlist.size() < 15)
                    continue;
                const auto& fa = cam_frames[pr.first];
                const auto& fb = cam_frames[pr.second];
                if (fa.lens_index != fb.lens_index)
                    continue;
                uint64_t ta_shifted = 0;
                uint64_t tb_shifted = 0;
                if (!checkedAddSignedNs(fa.timestamp_ns, dt_ns, ta_shifted) ||
                    !checkedAddSignedNs(fb.timestamp_ns, dt_ns, tb_shifted)) {
                    continue;
                }

                Eigen::Matrix3d Ra, Rb;
                Eigen::Vector3d pa, pb;
                if (!interpolatePose(continuous_poses, ta_shifted, Ra, pa, params.pose_interp_tolerance_ns) ||
                    !interpolatePose(continuous_poses, tb_shifted, Rb, pb, params.pose_interp_tolerance_ns)) {
                    continue;
                }
                const auto& cam = cap.cameras[fa.lens_index];
                const auto& rcal = rig_cals[fa.lens_index];
                const Eigen::Matrix3d R_wca = Ra * cam.R_cam_imu.transpose();
                const Eigen::Vector3d C_a = pa - R_wca * cam.t_cam_imu;
                const Eigen::Matrix3d R_wcb = Rb * cam.R_cam_imu.transpose();
                const Eigen::Vector3d C_b = pb - R_wcb * cam.t_cam_imu;
                if ((C_b - C_a).norm() < 0.25)
                    continue;

                const Eigen::Matrix3d R_caw = R_wca.transpose();
                const Eigen::Matrix3d R_cbw = R_wcb.transpose();
                for (const auto& [ka, kb] : mlist) {
                    if (ka < 0 || size_t(ka) >= fa.kp_xy.size() || kb < 0 || size_t(kb) >= fb.kp_xy.size())
                        continue;
                    Eigen::Vector3d ray_a, ray_b;
                    if (!unprojectFisheyeRay(rcal, fa.kp_xy[size_t(ka)].x(), fa.kp_xy[size_t(ka)].y(), ray_a) ||
                        !unprojectFisheyeRay(rcal, fb.kp_xy[size_t(kb)].x(), fb.kp_xy[size_t(kb)].y(), ray_b)) {
                        continue;
                    }
                    const Eigen::Vector3d da = (R_wca * ray_a).normalized();
                    const Eigen::Vector3d db = (R_wcb * ray_b).normalized();
                    const auto tri = engine::triangulateRays(C_a, da, C_b, db);
                    if (!tri.valid || tri.cos_parallax > 0.9994)
                        continue;
                    const Eigen::Vector3d X = tri.position;
                    const Eigen::Vector3d p_ca = R_caw * (X - C_a);
                    const Eigen::Vector3d p_cb = R_cbw * (X - C_b);
                    if (p_ca.norm() < 0.6 || p_ca.norm() > 45.0 || p_cb.norm() < 0.6 || p_cb.norm() > 45.0)
                        continue;
                    double ua = 0.0, va = 0.0, ub = 0.0, vb = 0.0;
                    if (!projectFisheyeWithJacobian(cam, p_ca, ua, va, nullptr) ||
                        !projectFisheyeWithJacobian(cam, p_cb, ub, vb, nullptr)) {
                        continue;
                    }
                    const double err = 0.5 * (std::hypot(ua - fa.kp_xy[size_t(ka)].x(), va - fa.kp_xy[size_t(ka)].y()) +
                                              std::hypot(ub - fb.kp_xy[size_t(kb)].x(), vb - fb.kp_xy[size_t(kb)].y()));
                    if (err < 25.0)
                        errs.push_back(err);
                }
            }
            if (errs.size() < 200)
                return 1e9;
            std::nth_element(errs.begin(), errs.begin() + ptrdiff_t(errs.size() / 2), errs.end());
            return errs[errs.size() / 2];
        };

        double best_dt = 0.0;
        double best_err = evalTimeOffset(0.0);
        const double err_at_zero = best_err;
        for (int ms = -80; ms <= 80; ms += 10) {
            if (stop.stop_requested())
                return stats;
            if (ms == 0)
                continue;
            const double e = evalTimeOffset(double(ms) * 1e-3);
            if (e < best_err) {
                best_err = e;
                best_dt = double(ms) * 1e-3;
            }
        }
        const int center_ms = int(std::lround(best_dt * 1000.0));
        for (int ms = center_ms - 8; ms <= center_ms + 8; ms += 1) {
            if (stop.stop_requested())
                return stats;
            const double e = evalTimeOffset(double(ms) * 1e-3);
            if (e < best_err) {
                best_err = e;
                best_dt = double(ms) * 1e-3;
            }
        }
        if (err_at_zero - best_err < 0.05)
            best_dt = 0.0;
        stats.optimal_dt_ms = best_dt * 1000.0;
        LOG_INFO("LiDAR-Visual time-offset calibration: dt={:.2f} ms (2-view median {:.3f} px -> {:.3f} px)",
                 stats.optimal_dt_ms, err_at_zero, best_err);

        const int64_t opt_dt_ns = static_cast<int64_t>(std::llround(best_dt * 1e9));
        for (auto& rp : rig_pairs) {
            uint64_t ts = 0;
            if (checkedAddSignedNs(rp.timestamp_ns, opt_dt_ns, ts) &&
                interpolatePose(continuous_poses, ts, rp.R_WI_lidar, rp.p_WI_lidar,
                                params.pose_interp_tolerance_ns)) {
                rp.R_WI = rp.R_WI_lidar;
                rp.p_WI = rp.p_WI_lidar;
            }
        }
        updateRigPairFrameOffsets(rig_pairs, cam_frames, continuous_poses, opt_dt_ns, params.pose_interp_tolerance_ns);

        if (stop.stop_requested())
            return stats;

        // 4. Build multi-view visual tracks via flat union-find, allocating only tracks with >= 2 obs.
        std::vector<size_t> kp_offset(cam_frames.size() + 1, 0);
        for (size_t i = 0; i < cam_frames.size(); ++i)
            kp_offset[i + 1] = kp_offset[i] + cam_frames[i].kp_xy.size();
        const size_t total_kps = kp_offset.back();
        if (total_kps == 0)
            return stats;

        std::vector<uint32_t> parent(total_kps);
        std::iota(parent.begin(), parent.end(), 0u);
        std::vector<uint32_t> comp_size(total_kps, 1u);
        auto findRoot = [&](uint32_t x) {
            while (parent[x] != x) {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        };
        auto unite = [&](uint32_t a, uint32_t b) {
            a = findRoot(a);
            b = findRoot(b);
            if (a != b) {
                if (comp_size[a] < comp_size[b])
                    std::swap(a, b);
                parent[b] = a;
                comp_size[a] += comp_size[b];
            }
        };

        std::vector<Eigen::Matrix3d> frame_R_wc(cam_frames.size());
        std::vector<Eigen::Vector3d> frame_C_w(cam_frames.size());
        for (size_t i = 0; i < cam_frames.size(); ++i) {
            const auto& cf = cam_frames[i];
            const auto& rp = rig_pairs[cf.pair_index];
            const auto& cam = cap.cameras[cf.lens_index];
            computeLensPoseWorld(rp, cf.lens_index, cam, frame_R_wc[i], frame_C_w[i]);
        }

        for (size_t mi = 0; mi < match_pairs.size(); ++mi) {
            if (stop.stop_requested())
                return stats;
            const auto& pr = match_pairs[mi];
            const auto& mlist = all_matches[mi];
            if (mlist.empty())
                continue;
            const auto& fa = cam_frames[pr.first];
            const auto& fb = cam_frames[pr.second];
            const auto& cam_a = cap.cameras[fa.lens_index];
            const auto& cam_b = cap.cameras[fb.lens_index];
            const auto& rcal_a = rig_cals[fa.lens_index];
            const auto& rcal_b = rig_cals[fb.lens_index];
            const Eigen::Matrix3d& R_wca = frame_R_wc[pr.first];
            const Eigen::Vector3d& C_a = frame_C_w[pr.first];
            const Eigen::Matrix3d& R_wcb = frame_R_wc[pr.second];
            const Eigen::Vector3d& C_b = frame_C_w[pr.second];
            const Eigen::Matrix3d R_caw = R_wca.transpose();
            const Eigen::Matrix3d R_cbw = R_wcb.transpose();

            for (const auto& [ka, kb] : mlist) {
                if (ka < 0 || size_t(ka) >= fa.kp_xy.size() || kb < 0 || size_t(kb) >= fb.kp_xy.size())
                    continue;
                Eigen::Vector3d ra, rb;
                if (!unprojectFisheyeRay(rcal_a, fa.kp_xy[size_t(ka)].x(), fa.kp_xy[size_t(ka)].y(), ra) ||
                    !unprojectFisheyeRay(rcal_b, fb.kp_xy[size_t(kb)].x(), fb.kp_xy[size_t(kb)].y(), rb)) {
                    continue;
                }
                const Eigen::Vector3d da = (R_wca * ra).normalized();
                const Eigen::Vector3d db = (R_wcb * rb).normalized();
                const auto tri = engine::triangulateRays(C_a, da, C_b, db);
                if (!tri.valid || tri.cos_parallax > 0.99992)
                    continue;
                const Eigen::Vector3d X = tri.position;
                const Eigen::Vector3d p_ca = R_caw * (X - C_a);
                const Eigen::Vector3d p_cb = R_cbw * (X - C_b);
                if (p_ca.norm() < 0.5 || p_ca.norm() > 250.0 || p_cb.norm() < 0.5 || p_cb.norm() > 250.0)
                    continue;
                double ua = 0.0, va = 0.0, ub = 0.0, vb = 0.0;
                if (!projectFisheyeWithJacobian(cam_a, p_ca, ua, va, nullptr) ||
                    !projectFisheyeWithJacobian(cam_b, p_cb, ub, vb, nullptr)) {
                    continue;
                }
                if (std::hypot(ua - fa.kp_xy[size_t(ka)].x(), va - fa.kp_xy[size_t(ka)].y()) < 8.0 &&
                    std::hypot(ub - fb.kp_xy[size_t(kb)].x(), vb - fb.kp_xy[size_t(kb)].y()) < 8.0) {
                    unite(static_cast<uint32_t>(kp_offset[pr.first] + size_t(ka)),
                          static_cast<uint32_t>(kp_offset[pr.second] + size_t(kb)));
                }
            }
        }

        // Group only non-singleton roots (comp_size >= 2) into compact buckets.
        std::unordered_map<uint32_t, std::vector<std::pair<uint32_t, uint32_t>>> multi_tracks;
        multi_tracks.reserve(65536);
        for (size_t fi = 0; fi < cam_frames.size(); ++fi) {
            const size_t base = kp_offset[fi];
            const size_t n_kps = cam_frames[fi].kp_xy.size();
            for (size_t k = 0; k < n_kps; ++k) {
                const uint32_t root = findRoot(static_cast<uint32_t>(base + k));
                if (comp_size[root] >= 2)
                    multi_tracks[root].emplace_back(static_cast<uint32_t>(fi), static_cast<uint32_t>(k));
            }
        }
        parent.clear();
        parent.shrink_to_fit();
        comp_size.clear();
        comp_size.shrink_to_fit();

        std::vector<VisualTrack> tracks;
        tracks.reserve(35000);
        std::vector<Eigen::Vector3d> origins, dirs;
        for (const auto& [root, obs_list] : multi_tracks) {
            if (obs_list.size() < 2 || obs_list.size() > 60)
                continue;
            origins.clear();
            dirs.clear();
            std::vector<VisualTrackObs> cleaned;
            cleaned.reserve(obs_list.size());
            std::vector<uint32_t> seen_frames;
            seen_frames.reserve(obs_list.size());

            std::array<uint32_t, 3> rgb_sum{0, 0, 0};
            uint32_t rgb_cnt = 0;
            for (const auto& [fi, ki] : obs_list) {
                if (std::find(seen_frames.begin(), seen_frames.end(), fi) != seen_frames.end())
                    continue;
                seen_frames.push_back(fi);
                const auto& cf = cam_frames[fi];
                Eigen::Vector3d ray;
                if (!unprojectFisheyeRay(rig_cals[cf.lens_index], cf.kp_xy[ki].x(), cf.kp_xy[ki].y(), ray))
                    continue;
                origins.push_back(frame_C_w[fi]);
                dirs.push_back((frame_R_wc[fi] * ray).normalized());
                cleaned.push_back({cf.pair_index, cf.lens_index, cf.kp_xy[ki]});
                if (ki < cf.kp_rgb.size()) {
                    rgb_sum[0] += cf.kp_rgb[ki][0];
                    rgb_sum[1] += cf.kp_rgb[ki][1];
                    rgb_sum[2] += cf.kp_rgb[ki][2];
                    ++rgb_cnt;
                }
            }
            if (cleaned.size() < 2)
                continue;
            Eigen::Vector3d X;
            if (!triangulateMultiView(origins, dirs, X))
                continue;

            std::vector<VisualTrackObs> inlier_obs =
                filterTrackObservationsAtExposure(cleaned, X, rig_pairs, cap.cameras, 8.0);
            if (inlier_obs.size() >= 2) {
                VisualTrack tr;
                tr.X = X;
                tr.obs = std::move(inlier_obs);
                if (rgb_cnt > 0) {
                    tr.rgb = {
                        static_cast<uint8_t>(rgb_sum[0] / rgb_cnt),
                        static_cast<uint8_t>(rgb_sum[1] / rgb_cnt),
                        static_cast<uint8_t>(rgb_sum[2] / rgb_cnt),
                    };
                }
                tracks.push_back(std::move(tr));
            }
        }
        multi_tracks.clear();

        // Free keypoint storage before BA solver runs.
        for (auto& cf : cam_frames) {
            cf.kp_xy.clear();
            cf.kp_xy.shrink_to_fit();
            cf.kp_rgb.clear();
            cf.kp_rgb.shrink_to_fit();
        }

        if (tracks.size() < 50) {
            LOG_WARN("LiDAR-Visual BA skipped: insufficient multi-view tracks ({})", tracks.size());
            return stats;
        }

        // Cap tracks at 40,000 keeping longest multi-view tracks first.
        if (tracks.size() > 40000) {
            std::nth_element(tracks.begin(), tracks.begin() + 40000, tracks.end(),
                             [](const VisualTrack& a, const VisualTrack& b) { return a.obs.size() > b.obs.size(); });
            tracks.resize(40000);
        }

        // 5. Run LiDAR-anchored split-Schur fisheye BA with optional surfel plane priors.
        auto ba_stats = optimizeVisualLidarBa(rig_pairs, cap.cameras, tracks, stop, global_surfel_map);
        ba_stats.optimal_dt_ms = stats.optimal_dt_ms;
        ba_stats.masked_keypoints_rejected = stats.masked_keypoints_rejected;
        ba_stats.masked_keypoints_in_mask = stats.masked_keypoints_in_mask;

        // Retain well-conditioned BA-refined visual landmarks (>=3 views, range 6..250 m,
        // parallax >= 1.5 deg for mid-field and >= 0.5 deg with < 2.0 px reproj for far-field > 20 m)
        // for optional Zone-B sidecar export so distant buildings and skylines are seeded cleanly.
        collectRefinedVisualLandmarks(tracks, rig_pairs, ba_stats.refined_cameras,
                                      ba_stats.visual_points, ba_stats.visual_colors);

        const double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
        LOG_INFO("LiDAR-Visual BA complete in {:.2f}s: {} tracks ({} obs, {} surfel priors), "
                 "median reproj {:.3f} px -> {:.3f} px (p95 {:.3f} px, RMSE {:.3f} px), max rig shift {:.1f} mm, "
                 "ext delta L=({:.1f}mm, {:.3f}deg) R=({:.1f}mm, {:.3f}deg), "
                 "intr L=(dfx={:+.2f}%,dcx={:+.2f},dcy={:+.2f}) R=(dfx={:+.2f}%,dcx={:+.2f},dcy={:+.2f})",
                 elapsed, ba_stats.num_tracks, ba_stats.num_observations, ba_stats.lidar_surfel_priors,
                 ba_stats.reproj_before_median_px, ba_stats.reproj_after_median_px,
                 ba_stats.reproj_after_p95_px, ba_stats.reproj_after_rmse_px, ba_stats.max_rig_shift_mm,
                 ba_stats.extrinsic_shift_mm[0], ba_stats.extrinsic_rot_deg[0],
                 ba_stats.extrinsic_shift_mm[1], ba_stats.extrinsic_rot_deg[1],
                 ba_stats.intrinsics_dfx_pct[0], ba_stats.intrinsics_dcx_px[0], ba_stats.intrinsics_dcy_px[0],
                 ba_stats.intrinsics_dfx_pct[1], ba_stats.intrinsics_dcx_px[1], ba_stats.intrinsics_dcy_px[1]);
        return ba_stats;
    }

} // namespace lfs::slam::lidar
