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
    } // namespace

    VisualRefinementStats optimizeVisualLidarBa(
        std::vector<CapturedRigPair>& rig_pairs,
        const std::vector<TersusCameraCalibration>& factory_cameras,
        std::vector<VisualTrack>& tracks,
        const std::stop_token stop) {
        VisualRefinementStats stats;
        if (rig_pairs.empty() || factory_cameras.size() < 2 || tracks.empty())
            return stats;

        const size_t Np = rig_pairs.size();
        const int cam_dim = int(6 * (Np + 2));

        std::array<TersusCameraCalibration, 2> opt_cams = {factory_cameras[0], factory_cameras[1]};
        const std::array<Eigen::Matrix3d, 2> R_ci_factory = {factory_cameras[0].R_cam_imu, factory_cameras[1].R_cam_imu};
        const std::array<Eigen::Vector3d, 2> t_ci_factory = {factory_cameras[0].t_cam_imu, factory_cameras[1].t_cam_imu};
        stats.refined_R_cam_imu = R_ci_factory;
        stats.refined_t_cam_imu = t_ci_factory;

        auto computeReprojStats = [&](double& median_out, double& rmse_out, size_t& count_out) {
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
                    const Eigen::Vector3d p_C =
                        cam.R_cam_imu * (rp.R_WI.transpose() * (tr.X - rp.p_WI)) + cam.t_cam_imu;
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
                rmse_out = 0.0;
                return;
            }
            rmse_out = std::sqrt(sq_sum / double(errs.size()));
            std::nth_element(errs.begin(), errs.begin() + ptrdiff_t(errs.size() / 2), errs.end());
            median_out = errs[errs.size() / 2];
        };

        double med_init = 0.0, rmse_init = 0.0;
        size_t obs_init = 0;
        computeReprojStats(med_init, rmse_init, obs_init);
        stats.reproj_before_median_px = med_init;

        double lambda = 1e-2;
        constexpr double kHuberPx = 1.5;
        constexpr double kGatePx = 12.0;
        constexpr double kCappedObsCost = kHuberPx * (kGatePx - 0.5 * kHuberPx);
        constexpr double kPriorSigmaT = 0.030; // 3 cm metric LiDAR rig prior
        constexpr double kPriorSigmaR = 0.006; // 0.34 deg metric LiDAR rig prior
        constexpr double kExtSigmaT = 0.006;   // 6 mm factory extrinsic prior
        constexpr double kExtSigmaR = 0.005;   // 0.29 deg factory extrinsic prior
        const double wr_rig = 1.0 / (kPriorSigmaR * kPriorSigmaR);
        const double wt_rig = 1.0 / (kPriorSigmaT * kPriorSigmaT);
        const double wr_ext = 1.0 / (kExtSigmaR * kExtSigmaR);
        const double wt_ext = 1.0 / (kExtSigmaT * kExtSigmaT);

        auto evaluateObjective = [&]() -> double {
            double cost = 0.0;
            for (size_t k = 0; k < Np; ++k) {
                const Eigen::Vector3d er = engine::logSO3(rig_pairs[k].R_WI_lidar.transpose() * rig_pairs[k].R_WI);
                const Eigen::Vector3d et = rig_pairs[k].p_WI - rig_pairs[k].p_WI_lidar;
                cost += 0.5 * (wr_rig * er.squaredNorm() + wt_rig * et.squaredNorm());
            }
            for (size_t l = 0; l < 2; ++l) {
                const Eigen::Vector3d er = engine::logSO3(opt_cams[l].R_cam_imu * R_ci_factory[l].transpose());
                const Eigen::Vector3d et = opt_cams[l].t_cam_imu - t_ci_factory[l];
                cost += 0.5 * (wr_ext * er.squaredNorm() + wt_ext * et.squaredNorm());
            }
            for (const auto& tr : tracks) {
                if (!tr.active)
                    continue;
                for (const auto& o : tr.obs) {
                    if (o.pair_idx >= Np || o.lens_idx >= 2)
                        continue;
                    const auto& rp = rig_pairs[o.pair_idx];
                    const auto& cam = opt_cams[o.lens_idx];
                    const Eigen::Vector3d p_C =
                        cam.R_cam_imu * (rp.R_WI.transpose() * (tr.X - rp.p_WI)) + cam.t_cam_imu;
                    double u = 0.0, v = 0.0;
                    if (!projectFisheyeWithJacobian(cam, p_C, u, v, nullptr)) {
                        cost += kCappedObsCost;
                        continue;
                    }
                    const double e = std::hypot(u - o.uv.x(), v - o.uv.y());
                    cost += e > kGatePx ? kCappedObsCost : huberCost(e, kHuberPx);
                }
            }
            return cost;
        };

        auto runBaStage = [&](const int max_iters) {
            for (int iter = 0; iter < max_iters; ++iter) {
                if (stop.stop_requested())
                    return;

                struct BlockKey {
                    uint32_t i, j;
                    bool operator==(const BlockKey& o) const noexcept { return i == o.i && j == o.j; }
                };
                struct BlockHash {
                    size_t operator()(const BlockKey& k) const noexcept {
                        return std::hash<uint64_t>{}((uint64_t(k.i) << 32) | k.j);
                    }
                };
                std::unordered_map<BlockKey, Eigen::Matrix<double, 6, 6>, BlockHash> S_blocks;
                S_blocks.reserve(Np * 16);
                auto getSBlock = [&](const uint32_t bi, const uint32_t bj) -> Eigen::Matrix<double, 6, 6>& {
                    return S_blocks.try_emplace(BlockKey{bi, bj}, Eigen::Matrix<double, 6, 6>::Zero()).first->second;
                };
                Eigen::VectorXd g_cam = Eigen::VectorXd::Zero(cam_dim);

                struct TrackCache {
                    Eigen::Matrix3d Hpp_inv = Eigen::Matrix3d::Zero();
                    Eigen::Vector3d gp = Eigen::Vector3d::Zero();
                    std::vector<std::pair<uint32_t, Eigen::Matrix<double, 6, 3>>> Jcp;
                    bool valid = false;
                };
                std::vector<TrackCache> caches(tracks.size());

                const double total_cost = evaluateObjective();

                // 1. Metric LiDAR rig pose priors.
                for (size_t k = 0; k < Np; ++k) {
                    const Eigen::Vector3d er = engine::logSO3(rig_pairs[k].R_WI_lidar.transpose() * rig_pairs[k].R_WI);
                    const Eigen::Vector3d et = rig_pairs[k].p_WI - rig_pairs[k].p_WI_lidar;
                    auto& B = getSBlock(uint32_t(k), uint32_t(k));
                    B.topLeftCorner<3, 3>().diagonal().array() += wr_rig;
                    B.bottomRightCorner<3, 3>().diagonal().array() += wt_rig;
                    g_cam.segment<3>(int(6 * k)) += wr_rig * er;
                    g_cam.segment<3>(int(6 * k + 3)) += wt_rig * et;
                }

                // 2. Factory camera-to-IMU extrinsic priors.
                for (size_t l = 0; l < 2; ++l) {
                    const uint32_t blk = uint32_t(Np + l);
                    const Eigen::Vector3d er = engine::logSO3(opt_cams[l].R_cam_imu * R_ci_factory[l].transpose());
                    const Eigen::Vector3d et = opt_cams[l].t_cam_imu - t_ci_factory[l];
                    auto& B = getSBlock(blk, blk);
                    B.topLeftCorner<3, 3>().diagonal().array() += wr_ext;
                    B.bottomRightCorner<3, 3>().diagonal().array() += wt_ext;
                    g_cam.segment<3>(int(6 * blk)) += wr_ext * er;
                    g_cam.segment<3>(int(6 * blk + 3)) += wt_ext * et;
                }

                // 3. Visual reprojection factors with Schur-complement landmark elimination.
                for (size_t ti = 0; ti < tracks.size(); ++ti) {
                    const auto& tr = tracks[ti];
                    if (!tr.active)
                        continue;

                    Eigen::Matrix3d Hpp = Eigen::Matrix3d::Zero();
                    Eigen::Vector3d gp = Eigen::Vector3d::Zero();
                    std::vector<uint32_t> blk_ids;
                    std::vector<Eigen::Matrix<double, 6, 3>> blk_Hcp;
                    blk_ids.reserve(tr.obs.size() + 2);
                    blk_Hcp.reserve(tr.obs.size() + 2);

                    auto findOrAddBlk = [&](const uint32_t bid) -> size_t {
                        for (size_t i = 0; i < blk_ids.size(); ++i)
                            if (blk_ids[i] == bid)
                                return i;
                        blk_ids.push_back(bid);
                        blk_Hcp.push_back(Eigen::Matrix<double, 6, 3>::Zero());
                        return blk_ids.size() - 1;
                    };

                    size_t valid_obs = 0;
                    for (const auto& o : tr.obs) {
                        if (o.pair_idx >= Np || o.lens_idx >= 2)
                            continue;
                        const auto& rp = rig_pairs[o.pair_idx];
                        const auto& cam = opt_cams[o.lens_idx];
                        const Eigen::Vector3d p_I = rp.R_WI.transpose() * (tr.X - rp.p_WI);
                        const Eigen::Vector3d p_C = cam.R_cam_imu * p_I + cam.t_cam_imu;
                        double u = 0.0, v = 0.0;
                        Eigen::Matrix<double, 2, 3> J_proj;
                        if (!projectFisheyeWithJacobian(cam, p_C, u, v, &J_proj))
                            continue;
                        const Eigen::Vector2d res(u - o.uv.x(), v - o.uv.y());
                        const double e = res.norm();
                        if (e > kGatePx)
                            continue;
                        const double w = e <= kHuberPx ? 1.0 : (kHuberPx / e);

                        const Eigen::Matrix3d dpc_dX = cam.R_cam_imu * rp.R_WI.transpose();
                        const Eigen::Matrix<double, 2, 3> Jp = J_proj * dpc_dX;

                        Eigen::Matrix<double, 2, 6> Jrig;
                        Jrig.leftCols<3>() = J_proj * (cam.R_cam_imu * engine::skew(p_I));
                        Jrig.rightCols<3>() = -Jp;

                        const Eigen::Vector3d RpI = cam.R_cam_imu * p_I;
                        Eigen::Matrix<double, 2, 6> Jext;
                        Jext.leftCols<3>() = -J_proj * engine::skew(RpI);
                        Jext.rightCols<3>() = J_proj;

                        const uint32_t b_rig = uint32_t(o.pair_idx);
                        const uint32_t b_ext = uint32_t(Np + o.lens_idx);

                        getSBlock(b_rig, b_rig).noalias() += w * (Jrig.transpose() * Jrig);
                        getSBlock(b_ext, b_ext).noalias() += w * (Jext.transpose() * Jext);
                        const Eigen::Matrix<double, 6, 6> H_re = w * (Jrig.transpose() * Jext);
                        getSBlock(b_rig, b_ext).noalias() += H_re;
                        getSBlock(b_ext, b_rig).noalias() += H_re.transpose();

                        g_cam.segment<6>(int(6 * b_rig)).noalias() += w * (Jrig.transpose() * res);
                        g_cam.segment<6>(int(6 * b_ext)).noalias() += w * (Jext.transpose() * res);

                        Hpp.noalias() += w * (Jp.transpose() * Jp);
                        gp.noalias() += w * (Jp.transpose() * res);

                        const size_t ir = findOrAddBlk(b_rig);
                        const size_t ie = findOrAddBlk(b_ext);
                        blk_Hcp[ir].noalias() += w * (Jrig.transpose() * Jp);
                        blk_Hcp[ie].noalias() += w * (Jext.transpose() * Jp);
                        ++valid_obs;
                    }

                    if (valid_obs < 2)
                        continue;
                    Hpp.diagonal().array() += lambda + 1e-4;
                    Eigen::LLT<Eigen::Matrix3d> llt(Hpp);
                    if (llt.info() != Eigen::Success)
                        continue;
                    const Eigen::Matrix3d Hpp_inv = llt.solve(Eigen::Matrix3d::Identity());

                    const Eigen::Vector3d Hpp_inv_gp = Hpp_inv * gp;
                    for (size_t a = 0; a < blk_ids.size(); ++a) {
                        const uint32_t ba = blk_ids[a];
                        const Eigen::Matrix<double, 6, 3> Ha_inv = blk_Hcp[a] * Hpp_inv;
                        g_cam.segment<6>(int(6 * ba)).noalias() -= blk_Hcp[a] * Hpp_inv_gp;
                        for (size_t b = a; b < blk_ids.size(); ++b) {
                            const uint32_t bb = blk_ids[b];
                            const Eigen::Matrix<double, 6, 6> sub = Ha_inv * blk_Hcp[b].transpose();
                            getSBlock(ba, bb).noalias() -= sub;
                            if (a != b)
                                getSBlock(bb, ba).noalias() -= sub.transpose();
                        }
                    }

                    caches[ti].Hpp_inv = Hpp_inv;
                    caches[ti].gp = gp;
                    caches[ti].Jcp.reserve(blk_ids.size());
                    for (size_t a = 0; a < blk_ids.size(); ++a)
                        caches[ti].Jcp.emplace_back(blk_ids[a], blk_Hcp[a]);
                    caches[ti].valid = true;
                }

                std::vector<Eigen::Triplet<double>> triplets;
                triplets.reserve(S_blocks.size() * 36);
                for (const auto& [key, M] : S_blocks) {
                    const int bi = int(6 * key.i);
                    const int bj = int(6 * key.j);
                    for (int r = 0; r < 6; ++r) {
                        for (int c = 0; c < 6; ++c) {
                            double val = M(r, c);
                            if (key.i == key.j && r == c)
                                val += lambda * std::max(1.0, std::abs(val)) + 1e-4;
                            if (val != 0.0)
                                triplets.emplace_back(bi + r, bj + c, val);
                        }
                    }
                }

                Eigen::SparseMatrix<double> S_mat(cam_dim, cam_dim);
                S_mat.setFromTriplets(triplets.begin(), triplets.end());
                Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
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

                std::vector<Eigen::Matrix3d> R_bak(Np);
                std::vector<Eigen::Vector3d> p_bak(Np);
                for (size_t k = 0; k < Np; ++k) {
                    R_bak[k] = rig_pairs[k].R_WI;
                    p_bak[k] = rig_pairs[k].p_WI;
                    rig_pairs[k].R_WI =
                        engine::orthonormalizeSO3(rig_pairs[k].R_WI * engine::expSO3(dx_cam.segment<3>(int(6 * k))));
                    rig_pairs[k].p_WI += dx_cam.segment<3>(int(6 * k + 3));
                }
                const std::array<Eigen::Matrix3d, 2> R_ext_bak = {opt_cams[0].R_cam_imu, opt_cams[1].R_cam_imu};
                const std::array<Eigen::Vector3d, 2> t_ext_bak = {opt_cams[0].t_cam_imu, opt_cams[1].t_cam_imu};
                for (size_t l = 0; l < 2; ++l) {
                    const int off = int(6 * (Np + l));
                    opt_cams[l].R_cam_imu =
                        engine::orthonormalizeSO3(engine::expSO3(dx_cam.segment<3>(off)) * opt_cams[l].R_cam_imu);
                    opt_cams[l].t_cam_imu += dx_cam.segment<3>(off + 3);
                }

                std::vector<Eigen::Vector3d> X_bak(tracks.size());
                for (size_t ti = 0; ti < tracks.size(); ++ti) {
                    X_bak[ti] = tracks[ti].X;
                    if (!caches[ti].valid)
                        continue;
                    Eigen::Vector3d rhs = caches[ti].gp;
                    for (const auto& [bid, Hcp] : caches[ti].Jcp)
                        rhs.noalias() += Hcp.transpose() * dx_cam.segment<6>(int(6 * bid));
                    const Eigen::Vector3d dX = -(caches[ti].Hpp_inv * rhs);
                    if (dX.allFinite() && dX.norm() < 5.0)
                        tracks[ti].X += dX;
                }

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
                    for (size_t l = 0; l < 2; ++l) {
                        opt_cams[l].R_cam_imu = R_ext_bak[l];
                        opt_cams[l].t_cam_imu = t_ext_bak[l];
                    }
                    for (size_t ti = 0; ti < tracks.size(); ++ti)
                        tracks[ti].X = X_bak[ti];
                    lambda = std::min(lambda * 5.0, 1e4);
                }
            }
        };

        runBaStage(10);

        // Outlier pruning (> 3.0 px) followed by a polish stage.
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
                const Eigen::Vector3d p_C =
                    cam.R_cam_imu * (rp.R_WI.transpose() * (tr.X - rp.p_WI)) + cam.t_cam_imu;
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
        runBaStage(8);

        double med_after = 0.0, rmse_after = 0.0;
        size_t obs_after = 0;
        computeReprojStats(med_after, rmse_after, obs_after);

        double max_shift_mm = 0.0;
        for (const auto& rp : rig_pairs)
            max_shift_mm = std::max(max_shift_mm, (rp.p_WI - rp.p_WI_lidar).norm() * 1000.0);

        size_t active_tracks = 0;
        for (const auto& tr : tracks)
            if (tr.active)
                ++active_tracks;

        for (size_t l = 0; l < 2; ++l) {
            stats.refined_R_cam_imu[l] = opt_cams[l].R_cam_imu;
            stats.refined_t_cam_imu[l] = opt_cams[l].t_cam_imu;
            stats.extrinsic_shift_mm[l] = (opt_cams[l].t_cam_imu - t_ci_factory[l]).norm() * 1000.0;
            stats.extrinsic_rot_deg[l] =
                engine::logSO3(opt_cams[l].R_cam_imu * R_ci_factory[l].transpose()).norm() * (180.0 / std::numbers::pi);
        }
        stats.reproj_after_median_px = med_after;
        stats.reproj_after_rmse_px = rmse_after;
        stats.num_tracks = active_tracks;
        stats.num_observations = obs_after;
        stats.max_rig_shift_mm = max_shift_mm;
        return stats;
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
        const CaptureMaskSpec* capture_masks) {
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
                        if (std::acos(std::clamp(ray.z(), -1.0, 1.0)) > 1.48)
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
                const int64_t ta_signed = int64_t(fa.timestamp_ns) + dt_ns;
                const int64_t tb_signed = int64_t(fb.timestamp_ns) + dt_ns;
                if (ta_signed < 0 || tb_signed < 0)
                    continue;

                Eigen::Matrix3d Ra, Rb;
                Eigen::Vector3d pa, pb;
                if (!interpolatePose(continuous_poses, uint64_t(ta_signed), Ra, pa, params.pose_interp_tolerance_ns) ||
                    !interpolatePose(continuous_poses, uint64_t(tb_signed), Rb, pb, params.pose_interp_tolerance_ns)) {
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
            const int64_t ts = int64_t(rp.timestamp_ns) + opt_dt_ns;
            if (ts >= 0 &&
                interpolatePose(continuous_poses, uint64_t(ts), rp.R_WI_lidar, rp.p_WI_lidar,
                                params.pose_interp_tolerance_ns)) {
                rp.R_WI = rp.R_WI_lidar;
                rp.p_WI = rp.p_WI_lidar;
            }
        }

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
            frame_R_wc[i] = rp.R_WI * cam.R_cam_imu.transpose();
            frame_C_w[i] = rp.p_WI - frame_R_wc[i] * cam.t_cam_imu;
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
                if (!tri.valid || tri.cos_parallax > 0.9997)
                    continue;
                const Eigen::Vector3d X = tri.position;
                const Eigen::Vector3d p_ca = R_caw * (X - C_a);
                const Eigen::Vector3d p_cb = R_cbw * (X - C_b);
                if (p_ca.norm() < 0.5 || p_ca.norm() > 50.0 || p_cb.norm() < 0.5 || p_cb.norm() > 50.0)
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

            std::vector<VisualTrackObs> inlier_obs;
            inlier_obs.reserve(cleaned.size());
            for (const auto& o : cleaned) {
                const auto& rp = rig_pairs[o.pair_idx];
                const auto& cam = cap.cameras[o.lens_idx];
                const Eigen::Vector3d p_C =
                    cam.R_cam_imu * (rp.R_WI.transpose() * (X - rp.p_WI)) + cam.t_cam_imu;
                const double dist = p_C.norm();
                if (dist < 0.5 || dist > 120.0)
                    continue;
                double u = 0.0, v = 0.0;
                if (projectFisheyeWithJacobian(cam, p_C, u, v, nullptr) &&
                    std::hypot(u - o.uv.x(), v - o.uv.y()) < 8.0) {
                    inlier_obs.push_back(o);
                }
            }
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

        // Cap tracks at 25,000 keeping longest multi-view tracks first.
        if (tracks.size() > 25000) {
            std::nth_element(tracks.begin(), tracks.begin() + 25000, tracks.end(),
                             [](const VisualTrack& a, const VisualTrack& b) { return a.obs.size() > b.obs.size(); });
            tracks.resize(25000);
        }

        // 5. Run LiDAR-anchored Schur-complement fisheye BA.
        auto ba_stats = optimizeVisualLidarBa(rig_pairs, cap.cameras, tracks, stop);
        ba_stats.optimal_dt_ms = stats.optimal_dt_ms;
        ba_stats.masked_keypoints_rejected = stats.masked_keypoints_rejected;
        ba_stats.masked_keypoints_in_mask = stats.masked_keypoints_in_mask;

        // Retain well-conditioned BA-refined visual landmarks (>=3 views, parallax >= 1.5 deg,
        // range 6..120 m, mean reprojection < 3.0 px) for optional Zone-B sidecar export.
        constexpr double kMaxCosParallax = 0.9996573249755573; // cos(1.5 deg)
        ba_stats.visual_points.reserve(tracks.size());
        ba_stats.visual_colors.reserve(tracks.size());
        for (const auto& tr : tracks) {
            if (!tr.active || tr.obs.size() < 3 || !tr.X.allFinite())
                continue;
            double min_dist = 1e9;
            double err_sum = 0.0;
            size_t valid_obs = 0;
            std::vector<Eigen::Vector3d> rays_w;
            rays_w.reserve(tr.obs.size());
            for (const auto& o : tr.obs) {
                const auto& rp = rig_pairs[o.pair_idx];
                const auto& cam_base = cap.cameras[o.lens_idx];
                auto cam = cam_base;
                cam.R_cam_imu = ba_stats.refined_R_cam_imu[o.lens_idx];
                cam.t_cam_imu = ba_stats.refined_t_cam_imu[o.lens_idx];
                const Eigen::Vector3d p_C =
                    cam.R_cam_imu * (rp.R_WI.transpose() * (tr.X - rp.p_WI)) + cam.t_cam_imu;
                const double d = p_C.norm();
                if (!(d >= 0.5 && d <= 150.0))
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
                const Eigen::Matrix3d R_WC = rp.R_WI * cam.R_cam_imu.transpose();
                const Eigen::Vector3d C_W = rp.p_WI - R_WC * cam.t_cam_imu;
                const Eigen::Vector3d r = tr.X - C_W;
                const double rn = r.norm();
                if (rn > 1e-6)
                    rays_w.push_back(r / rn);
            }
            if (valid_obs < 3 || min_dist < 6.0 || min_dist > 120.0 || (err_sum / double(valid_obs)) >= 3.0)
                continue;
            bool parallax_ok = false;
            for (size_t a = 0; a < rays_w.size() && !parallax_ok; ++a) {
                for (size_t b = a + 1; b < rays_w.size(); ++b) {
                    if (rays_w[a].dot(rays_w[b]) <= kMaxCosParallax) {
                        parallax_ok = true;
                        break;
                    }
                }
            }
            if (!parallax_ok)
                continue;
            ba_stats.visual_points.push_back(tr.X.cast<float>());
            ba_stats.visual_colors.push_back(tr.rgb);
        }

        const double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
        LOG_INFO("LiDAR-Visual BA complete in {:.2f}s: {} tracks ({} obs), "
                 "median reproj {:.3f} px -> {:.3f} px (RMSE {:.3f} px), max rig shift {:.1f} mm, "
                 "ext delta L=({:.1f}mm, {:.3f}deg) R=({:.1f}mm, {:.3f}deg)",
                 elapsed, ba_stats.num_tracks, ba_stats.num_observations,
                 ba_stats.reproj_before_median_px, ba_stats.reproj_after_median_px,
                 ba_stats.reproj_after_rmse_px, ba_stats.max_rig_shift_mm,
                 ba_stats.extrinsic_shift_mm[0], ba_stats.extrinsic_rot_deg[0],
                 ba_stats.extrinsic_shift_mm[1], ba_stats.extrinsic_rot_deg[1]);
        return ba_stats;
    }

} // namespace lfs::slam::lidar
