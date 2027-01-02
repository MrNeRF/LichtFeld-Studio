/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "submap_merge.hpp"

#include "calibration.hpp"
#include "capture_motion.hpp"
#include "colmap_export.hpp"
#include "depth_orientation.hpp"
#include "engine/geometry.hpp"
#include "engine/optimizer.hpp"
#include "engine/slam_engine.hpp"
#include "gpmf_metadata.hpp"
#include "gpu_service.hpp"
#include "image_sequence.hpp"
#include "operator_mask.hpp"
#include "osmo_metadata.hpp"
#include "preview.hpp"
#include "recording_calibration.hpp"
#include "recording_metadata.hpp"
#include "rig_frontend.hpp"
#include "rig_self_calibration.hpp"
#include "rig_video.hpp"
#include "sift_matcher.hpp"
#include "sky_mask_tracker.hpp"
#include "srt_metadata.hpp"
#include "tensor_sift.hpp"
#include "video.hpp"

#include <Eigen/Cholesky>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <core/image_io.hpp>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/nn/models/anycalib_default.hpp>
#include <core/path_utils.hpp>
#include <core/uuid.hpp>
#include <cstdio>
#include <format>
#include <limits>
#include <map>
#include <mutex>
#include <numbers>
#include <numeric>
#include <random>
#include <slam/capture_mask.hpp>
#include <slam/gravity_alignment.hpp>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>

extern "C" {
#include <libavformat/avformat.h>
}

namespace lfs::slam {
    namespace {
        constexpr int32_t kFuseMatchDot = 195000; // ~0.744 cosine on 512-scaled uint8 RootSIFT

        // Portable UTC ISO-8601 (YYYY-MM-DD[T ]HH:MM:SS[.sss]) parser to Unix epoch seconds.
        double parseIso8601EpochSeconds(const char* text) {
            if (!text)
                return -1.0;
            int y = 0, mo = 0, d = 0, h = 0, mi = 0;
            double sec = 0.0;
            if (std::sscanf(text, "%d-%d-%dT%d:%d:%lf", &y, &mo, &d, &h, &mi, &sec) < 6 &&
                std::sscanf(text, "%d-%d-%d %d:%d:%lf", &y, &mo, &d, &h, &mi, &sec) < 6) {
                return -1.0;
            }
            if (y < 1970 || mo < 1 || mo > 12 || d < 1 || d > 31)
                return -1.0;
            // Howard Hinnant civil-to-days algorithm (UTC, zero locale/OS dependence).
            const int64_t yr = int64_t(y) - (mo <= 2 ? 1 : 0);
            const int64_t era = (yr >= 0 ? yr : yr - 399) / 400;
            const uint64_t yoe = static_cast<uint64_t>(yr - era * 400);
            const uint64_t doy = (153 * static_cast<uint64_t>(mo + (mo > 2 ? -3 : 9)) + 2) / 5 + static_cast<uint64_t>(d) - 1;
            const uint64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
            const int64_t days = era * 146097 + static_cast<int64_t>(doe) - 719468;
            return double(days) * 86400.0 + double(h) * 3600.0 + double(mi) * 60.0 + sec;
        }

        double probeContainerCreationEpoch(const std::filesystem::path& path) {
            AVFormatContext* fmt = nullptr;
            const std::string utf8 = core::path_to_utf8(path);
            if (avformat_open_input(&fmt, utf8.c_str(), nullptr, nullptr) != 0 || !fmt)
                return -1.0;
            double epoch = -1.0;
            if (const AVDictionaryEntry* tag = av_dict_get(fmt->metadata, "creation_time", nullptr, 0)) {
                epoch = parseIso8601EpochSeconds(tag->value);
            }
            if (epoch < 0.0) {
                for (unsigned i = 0; i < fmt->nb_streams; ++i) {
                    if (!fmt->streams[i] || !fmt->streams[i]->metadata)
                        continue;
                    if (const AVDictionaryEntry* tag = av_dict_get(fmt->streams[i]->metadata, "creation_time", nullptr, 0)) {
                        epoch = parseIso8601EpochSeconds(tag->value);
                        if (epoch >= 0.0)
                            break;
                    }
                }
            }
            avformat_close_input(&fmt);
            return epoch;
        }

        CameraSample makeCameraSampleFromSE3(const engine::SE3& pose_cw, const double timestamp, const uint32_t id) {
            CameraSample c;
            c.id = id;
            c.timestamp = timestamp;
            const Eigen::Matrix3d R_wc = pose_cw.R.transpose();
            const Eigen::Vector3d center = pose_cw.center();
            for (int col = 0; col < 3; ++col)
                for (int row = 0; row < 3; ++row)
                    c.rotation[col][row] = R_wc(row, col);
            c.center = {center.x(), center.y(), center.z()};
            return c;
        }

        float signatureCosine(const engine::PlaceDatabase::Signature& a,
                              const engine::PlaceDatabase::Signature& b) {
            float dot = 0.0f;
            for (size_t i = 0; i < a.size(); ++i)
                dot += a[i] * b[i];
            return dot;
        }

        engine::SE3 transformPoseBySim3(const engine::SE3& pose_cw_sub, const engine::Sim3& S_target_from_sub) {
            const Eigen::Matrix3d R_cw_target = engine::orthonormalizeSO3(pose_cw_sub.R * S_target_from_sub.R.transpose());
            const Eigen::Vector3d center_sub = pose_cw_sub.center();
            const Eigen::Vector3d center_target = S_target_from_sub * center_sub;
            return engine::SE3{R_cw_target, -(R_cw_target * center_target)};
        }

        struct SeamAlignment {
            bool valid = false;
            uint32_t target_kf_id = 0;
            uint32_t sub_kf_id = 0;
            engine::Sim3 S_target_from_sub;
            size_t inliers = 0;
            double median_err_px = 1e9;
            std::vector<std::pair<uint32_t, uint32_t>> matched_obs; // (sub_obs_idx, target_obs_idx)
        };

        struct SeamReprojObs {
            Eigen::Vector3d p_sub;
            Eigen::Vector3d p_target;
            Eigen::Vector2d uv_sub;
            Eigen::Vector2d uv_target;
            const engine::SE3* pose_sub = nullptr;
            const engine::SE3* pose_target = nullptr;
            unsigned sensor_sub = 0;
            unsigned sensor_target = 0;
        };

        struct SeamReprojScore {
            size_t inliers = 0;
            double err_sum = std::numeric_limits<double>::infinity();
        };

        SeamReprojScore evaluateSeamSim3Reproj(const engine::CameraModel& target_cam,
                                               const engine::CameraModel& sub_cam,
                                               const std::span<const SeamReprojObs> obs,
                                               const engine::Sim3& S,
                                               const double thresh_sq) {
            SeamReprojScore score;
            if (!S.finite())
                return score;
            const engine::Sim3 inv_S = S.inverse();
            score.err_sum = 0.0;
            for (const auto& o : obs) {
                if (!o.pose_sub || !o.pose_target)
                    continue;
                Eigen::Vector2d uv_t, uv_s;
                if (!target_cam.projectRig(o.sensor_target, (*o.pose_target) * (S * o.p_sub), uv_t, true) ||
                    !sub_cam.projectRig(o.sensor_sub, (*o.pose_sub) * (inv_S * o.p_target), uv_s, true))
                    continue;
                const double e1 = (uv_t - o.uv_target).squaredNorm();
                const double e2 = (uv_s - o.uv_sub).squaredNorm();
                if (e1 <= thresh_sq && e2 <= thresh_sq) {
                    ++score.inliers;
                    score.err_sum += 0.5 * (e1 + e2);
                }
            }
            return score;
        }

        // Refine a Sim(3)/SE(3) seam transform directly on Huber-weighted bidirectional 2D pixel
        // reprojection error so noisy far-field 3D triangulation depth errors cannot hijack translation
        // away from crisp foreground correspondences. Strictly non-regressing on strict inlier score.
        engine::Sim3 refineSeamSim3Reprojection(const engine::CameraModel& target_cam,
                                                const engine::CameraModel& sub_cam,
                                                const std::span<const SeamReprojObs> obs,
                                                const engine::Sim3& initial_S,
                                                const bool fix_scale,
                                                const double reproj_thresh_px,
                                                const double max_scale_ratio = 20.0,
                                                const int max_iters = 10) {
            const auto valid_scale = [max_scale_ratio](const double s) {
                return std::isfinite(s) && s >= 1.0 / max_scale_ratio && s <= max_scale_ratio;
            };
            if (obs.size() < 4 || !initial_S.finite() ||
                !(reproj_thresh_px > 0.0) || !std::isfinite(reproj_thresh_px) ||
                !(max_scale_ratio >= 1.0) || !std::isfinite(max_scale_ratio) ||
                !valid_scale(initial_S.s))
                return initial_S;

            const double thresh_sq = reproj_thresh_px * reproj_thresh_px;
            const double soft_thresh_sq = 4.0 * thresh_sq;
            const double huber_delta = std::max(1.5, 0.5 * reproj_thresh_px);
            const double huber_sq = huber_delta * huber_delta;
            const auto huber_loss = [huber_delta, huber_sq](const double e2) {
                return (e2 <= huber_sq) ? e2 : (2.0 * huber_delta * std::sqrt(e2) - huber_sq);
            };
            const double outlier_cap = huber_loss(soft_thresh_sq);
            const int dim = fix_scale ? 6 : 7;

            auto apply_delta = [dim](const engine::Sim3& base, const Eigen::Matrix<double, 7, 1>& step) -> engine::Sim3 {
                Eigen::Matrix<double, 7, 1> xi = Eigen::Matrix<double, 7, 1>::Zero();
                xi.head(dim) = step.head(dim);
                engine::Sim3 out = (engine::expSim3(xi) * base).normalized();
                if (dim == 6)
                    out.s = base.s;
                return out;
            };

            auto eval_robust_cost = [&](const engine::Sim3& S) -> double {
                const engine::Sim3 inv_S = S.inverse();
                double cost = 0.0;
                for (const auto& o : obs) {
                    if (!o.pose_sub || !o.pose_target)
                        continue;
                    Eigen::Vector2d uv_t, uv_s;
                    const bool ok_t = target_cam.projectRig(o.sensor_target, (*o.pose_target) * (S * o.p_sub), uv_t, true);
                    const bool ok_s = sub_cam.projectRig(o.sensor_sub, (*o.pose_sub) * (inv_S * o.p_target), uv_s, true);
                    if (ok_t) {
                        const double e1 = (uv_t - o.uv_target).squaredNorm();
                        cost += (e1 <= soft_thresh_sq) ? huber_loss(e1) : outlier_cap;
                    } else {
                        cost += outlier_cap;
                    }
                    if (ok_s) {
                        const double e2 = (uv_s - o.uv_sub).squaredNorm();
                        cost += (e2 <= soft_thresh_sq) ? huber_loss(e2) : outlier_cap;
                    } else {
                        cost += outlier_cap;
                    }
                }
                return cost;
            };

            const SeamReprojScore base_score = evaluateSeamSim3Reproj(target_cam, sub_cam, obs, initial_S, thresh_sq);
            engine::Sim3 cur_S = initial_S;
            double cur_cost = eval_robust_cost(cur_S);
            double lambda = 1e-3;
            constexpr double kEps = 1e-6;

            std::array<engine::Sim3, 7> S_plus, S_minus, inv_plus, inv_minus;
            for (int iter = 0; iter < max_iters; ++iter) {
                const engine::Sim3 cur_inv = cur_S.inverse();
                for (int d = 0; d < dim; ++d) {
                    Eigen::Matrix<double, 7, 1> dp = Eigen::Matrix<double, 7, 1>::Zero();
                    dp[d] = kEps;
                    S_plus[size_t(d)] = apply_delta(cur_S, dp);
                    inv_plus[size_t(d)] = S_plus[size_t(d)].inverse();
                    dp[d] = -kEps;
                    S_minus[size_t(d)] = apply_delta(cur_S, dp);
                    inv_minus[size_t(d)] = S_minus[size_t(d)].inverse();
                }

                Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> H =
                    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>::Zero(dim, dim);
                Eigen::Matrix<double, Eigen::Dynamic, 1> g =
                    Eigen::Matrix<double, Eigen::Dynamic, 1>::Zero(dim);
                size_t active_residuals = 0;

                for (const auto& o : obs) {
                    if (!o.pose_sub || !o.pose_target)
                        continue;
                    Eigen::Vector2d uv_t, uv_s;
                    const bool ok_t = target_cam.projectRig(o.sensor_target, (*o.pose_target) * (cur_S * o.p_sub), uv_t, true);
                    const bool ok_s = sub_cam.projectRig(o.sensor_sub, (*o.pose_sub) * (cur_inv * o.p_target), uv_s, true);
                    if (ok_t) {
                        const Eigen::Vector2d r = uv_t - o.uv_target;
                        const double e2 = r.squaredNorm();
                        if (e2 <= soft_thresh_sq) {
                            const double w = (e2 <= huber_sq) ? 1.0 : (huber_delta / std::sqrt(e2));
                            Eigen::Matrix<double, 2, Eigen::Dynamic> J(2, dim);
                            bool j_ok = true;
                            for (int d = 0; d < dim; ++d) {
                                Eigen::Vector2d up, um;
                                if (!target_cam.projectRig(o.sensor_target, (*o.pose_target) * (S_plus[size_t(d)] * o.p_sub), up, true) ||
                                    !target_cam.projectRig(o.sensor_target, (*o.pose_target) * (S_minus[size_t(d)] * o.p_sub), um, true)) {
                                    j_ok = false;
                                    break;
                                }
                                J.col(d) = (up - um) * (0.5 / kEps);
                            }
                            if (j_ok && J.allFinite()) {
                                H.noalias() += w * (J.transpose() * J);
                                g.noalias() += w * (J.transpose() * r);
                                ++active_residuals;
                            }
                        }
                    }
                    if (ok_s) {
                        const Eigen::Vector2d r = uv_s - o.uv_sub;
                        const double e2 = r.squaredNorm();
                        if (e2 <= soft_thresh_sq) {
                            const double w = (e2 <= huber_sq) ? 1.0 : (huber_delta / std::sqrt(e2));
                            Eigen::Matrix<double, 2, Eigen::Dynamic> J(2, dim);
                            bool j_ok = true;
                            for (int d = 0; d < dim; ++d) {
                                Eigen::Vector2d up, um;
                                if (!sub_cam.projectRig(o.sensor_sub, (*o.pose_sub) * (inv_plus[size_t(d)] * o.p_target), up, true) ||
                                    !sub_cam.projectRig(o.sensor_sub, (*o.pose_sub) * (inv_minus[size_t(d)] * o.p_target), um, true)) {
                                    j_ok = false;
                                    break;
                                }
                                J.col(d) = (up - um) * (0.5 / kEps);
                            }
                            if (j_ok && J.allFinite()) {
                                H.noalias() += w * (J.transpose() * J);
                                g.noalias() += w * (J.transpose() * r);
                                ++active_residuals;
                            }
                        }
                    }
                }

                if (active_residuals < 6 || g.squaredNorm() < 1e-18)
                    break;

                bool accepted = false;
                for (int trial = 0; trial < 5; ++trial) {
                    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> A = H;
                    for (int d = 0; d < dim; ++d)
                        A(d, d) += lambda * std::max(1.0, H(d, d)) + 1e-9;
                    const Eigen::Matrix<double, Eigen::Dynamic, 1> dx = A.ldlt().solve(-g);
                    if (!dx.allFinite()) {
                        lambda = std::min(1e6, lambda * 10.0);
                        continue;
                    }
                    Eigen::Matrix<double, 7, 1> step = Eigen::Matrix<double, 7, 1>::Zero();
                    step.head(dim) = dx;
                    const engine::Sim3 cand_S = apply_delta(cur_S, step);
                    if (!cand_S.finite() || !valid_scale(cand_S.s)) {
                        lambda = std::min(1e6, lambda * 10.0);
                        continue;
                    }
                    const double cand_cost = eval_robust_cost(cand_S);
                    if (cand_cost + 1e-9 < cur_cost) {
                        cur_S = cand_S;
                        cur_cost = cand_cost;
                        lambda = std::max(1e-7, lambda * 0.35);
                        accepted = true;
                        if (dx.norm() < 1e-7)
                            iter = max_iters; // Converged
                        break;
                    }
                    lambda = std::min(1e6, lambda * 5.0);
                }
                if (!accepted)
                    break;
            }

            const SeamReprojScore ref_score = evaluateSeamSim3Reproj(target_cam, sub_cam, obs, cur_S, thresh_sq);
            if (ref_score.inliers > base_score.inliers ||
                (ref_score.inliers == base_score.inliers && ref_score.err_sum < base_score.err_sum)) {
                return cur_S;
            }
            return initial_S;
        }

        // 6-DoF Huber-LM polish for raw P3P RANSAC camera poses. Strictly non-regressing on inlier score.
        engine::SE3 polishPnpPoseReprojection(const engine::CameraModel& camera,
                                              const std::span<const engine::PnpObservation> observations,
                                              const engine::SE3& initial_pose,
                                              const double reproj_thresh_px,
                                              const int max_iters = 8) {
            if (observations.size() < 4 || !initial_pose.finite() ||
                !(reproj_thresh_px > 0.0) || !std::isfinite(reproj_thresh_px))
                return initial_pose;

            const double thresh_sq = reproj_thresh_px * reproj_thresh_px;
            const double soft_thresh_sq = 4.0 * thresh_sq;
            const double huber_delta = std::max(1.5, 0.5 * reproj_thresh_px);
            const double huber_sq = huber_delta * huber_delta;
            const auto huber_loss = [huber_delta, huber_sq](const double e2) {
                return (e2 <= huber_sq) ? e2 : (2.0 * huber_delta * std::sqrt(e2) - huber_sq);
            };
            const double outlier_cap = huber_loss(soft_thresh_sq);

            auto eval_score = [&](const engine::SE3& pose) -> SeamReprojScore {
                SeamReprojScore sc;
                sc.err_sum = 0.0;
                for (const auto& o : observations) {
                    Eigen::Vector2d uv;
                    if (!camera.projectRig(o.sensor, pose * o.world, uv, true))
                        continue;
                    const double e2 = (uv - o.pixel).squaredNorm();
                    if (e2 <= thresh_sq) {
                        ++sc.inliers;
                        sc.err_sum += e2;
                    }
                }
                return sc;
            };
            auto eval_cost = [&](const engine::SE3& pose) -> double {
                double cost = 0.0;
                for (const auto& o : observations) {
                    Eigen::Vector2d uv;
                    if (camera.projectRig(o.sensor, pose * o.world, uv, true)) {
                        const double e2 = (uv - o.pixel).squaredNorm();
                        cost += (e2 <= soft_thresh_sq) ? huber_loss(e2) : outlier_cap;
                    } else {
                        cost += outlier_cap;
                    }
                }
                return cost;
            };

            const SeamReprojScore base_sc = eval_score(initial_pose);
            engine::SE3 cur = initial_pose;
            double cur_cost = eval_cost(cur);
            double lambda = 1e-3;
            constexpr double kEps = 1e-6;
            std::array<engine::SE3, 6> p_plus, p_minus;

            for (int iter = 0; iter < max_iters; ++iter) {
                for (int d = 0; d < 6; ++d) {
                    Eigen::Matrix<double, 6, 1> dp = Eigen::Matrix<double, 6, 1>::Zero();
                    dp[d] = kEps;
                    p_plus[size_t(d)] = (engine::expSE3(dp) * cur).normalized();
                    dp[d] = -kEps;
                    p_minus[size_t(d)] = (engine::expSE3(dp) * cur).normalized();
                }

                Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
                Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
                size_t active = 0;
                for (const auto& o : observations) {
                    Eigen::Vector2d uv;
                    if (!camera.projectRig(o.sensor, cur * o.world, uv, true))
                        continue;
                    const Eigen::Vector2d r = uv - o.pixel;
                    const double e2 = r.squaredNorm();
                    if (e2 > soft_thresh_sq)
                        continue;
                    const double w = (e2 <= huber_sq) ? 1.0 : (huber_delta / std::sqrt(e2));
                    Eigen::Matrix<double, 2, 6> J;
                    bool j_ok = true;
                    for (int d = 0; d < 6; ++d) {
                        Eigen::Vector2d up, um;
                        if (!camera.projectRig(o.sensor, p_plus[size_t(d)] * o.world, up, true) ||
                            !camera.projectRig(o.sensor, p_minus[size_t(d)] * o.world, um, true)) {
                            j_ok = false;
                            break;
                        }
                        J.col(d) = (up - um) * (0.5 / kEps);
                    }
                    if (j_ok && J.allFinite()) {
                        H.noalias() += w * (J.transpose() * J);
                        g.noalias() += w * (J.transpose() * r);
                        ++active;
                    }
                }
                if (active < 4 || g.squaredNorm() < 1e-18)
                    break;

                bool accepted = false;
                for (int trial = 0; trial < 5; ++trial) {
                    Eigen::Matrix<double, 6, 6> A = H;
                    for (int d = 0; d < 6; ++d)
                        A(d, d) += lambda * std::max(1.0, H(d, d)) + 1e-9;
                    const Eigen::Matrix<double, 6, 1> dx = A.ldlt().solve(-g);
                    if (!dx.allFinite()) {
                        lambda = std::min(1e6, lambda * 10.0);
                        continue;
                    }
                    const engine::SE3 cand = (engine::expSE3(dx) * cur).normalized();
                    if (!cand.finite()) {
                        lambda = std::min(1e6, lambda * 10.0);
                        continue;
                    }
                    const double cand_cost = eval_cost(cand);
                    if (cand_cost + 1e-9 < cur_cost) {
                        cur = cand;
                        cur_cost = cand_cost;
                        lambda = std::max(1e-7, lambda * 0.35);
                        accepted = true;
                        if (dx.norm() < 1e-7)
                            iter = max_iters;
                        break;
                    }
                    lambda = std::min(1e6, lambda * 5.0);
                }
                if (!accepted)
                    break;
            }

            const SeamReprojScore ref_sc = eval_score(cur);
            if (ref_sc.inliers > base_sc.inliers ||
                (ref_sc.inliers == base_sc.inliers && ref_sc.err_sum < base_sc.err_sum)) {
                return cur;
            }
            return initial_pose;
        }

        SeamAlignment verifySeamPair(const engine::CameraModel& target_cam,
                                     const engine::CameraModel& sub_cam,
                                     const engine::Keyframe& target_kf,
                                     const engine::Keyframe& sub_kf,
                                     const engine::SlamMap& target_map,
                                     const engine::SlamMap& sub_map,
                                     const std::vector<std::pair<int, int>>& raw_matches,
                                     const SubmapMergeOptions& opts) {
            SeamAlignment out;
            struct Corr3D {
                Eigen::Vector3d p_sub;
                Eigen::Vector3d p_target;
                Eigen::Vector2d uv_sub;
                Eigen::Vector2d uv_target;
                unsigned sensor_sub = 0;
                unsigned sensor_target = 0;
                uint32_t obs_sub = 0;
                uint32_t obs_target = 0;
            };
            std::vector<Corr3D> corrs;
            corrs.reserve(raw_matches.size());
            for (const auto& [sub_i, tgt_i] : raw_matches) {
                if (sub_i < 0 || tgt_i < 0 ||
                    size_t(sub_i) >= sub_kf.landmark_ids.size() ||
                    size_t(tgt_i) >= target_kf.landmark_ids.size())
                    continue;
                const uint32_t sub_lm_id = sub_kf.landmark_ids[size_t(sub_i)];
                const uint32_t tgt_lm_id = target_kf.landmark_ids[size_t(tgt_i)];
                if (sub_lm_id == 0 || tgt_lm_id == 0)
                    continue;
                const auto sub_lm = sub_map.getLandmark(sub_lm_id);
                const auto tgt_lm = target_map.getLandmark(tgt_lm_id);
                if (!sub_lm || !tgt_lm || !sub_lm->position.allFinite() || !tgt_lm->position.allFinite())
                    continue;
                const auto& os = sub_kf.observations[size_t(sub_i)];
                const auto& ot = target_kf.observations[size_t(tgt_i)];
                corrs.push_back({
                    sub_lm->position,
                    tgt_lm->position,
                    os.pixel,
                    ot.pixel,
                    sub_cam.isRig() ? unsigned(os.sensor) : unsigned(sub_kf.mono_camera_index),
                    target_cam.isRig() ? unsigned(ot.sensor) : unsigned(target_kf.mono_camera_index),
                    uint32_t(sub_i),
                    uint32_t(tgt_i),
                });
            }
            if (corrs.size() < std::max<size_t>(4, opts.min_inliers))
                return out;

            const double thresh_sq = opts.reprojection_threshold_px * opts.reprojection_threshold_px;
            std::mt19937_64 rng(0x5355424D4150ULL ^ (uint64_t(sub_kf.id) << 32) ^ target_kf.id);
            std::uniform_int_distribution<size_t> pick(0, corrs.size() - 1);

            engine::Sim3 best_S;
            size_t best_inliers = 0;
            double best_err_sum = std::numeric_limits<double>::infinity();
            std::vector<uint8_t> best_mask(corrs.size(), 0);
            std::vector<uint8_t> cur_mask(corrs.size(), 0);

            constexpr int kMaxIters = 300;
            for (int iter = 0; iter < kMaxIters; ++iter) {
                const size_t i0 = pick(rng);
                const size_t i1 = pick(rng);
                const size_t i2 = pick(rng);
                if (i0 == i1 || i1 == i2 || i0 == i2)
                    continue;
                const std::array<Eigen::Vector3d, 3> src = {corrs[i0].p_sub, corrs[i1].p_sub, corrs[i2].p_sub};
                const std::array<Eigen::Vector3d, 3> dst = {corrs[i0].p_target, corrs[i1].p_target, corrs[i2].p_target};
                const auto cand = engine::solveUmeyamaSim3(src, dst, opts.fix_scale);
                if (!cand || !std::isfinite(cand->s) || cand->s < 0.05 || cand->s > 20.0)
                    continue;
                const engine::Sim3 inv_cand = cand->inverse();

                size_t inlier_cnt = 0;
                double err_sum = 0.0;
                std::fill(cur_mask.begin(), cur_mask.end(), uint8_t(0));
                for (size_t k = 0; k < corrs.size(); ++k) {
                    const Eigen::Vector3d p_in_tgt = (*cand) * corrs[k].p_sub;
                    const Eigen::Vector3d p_in_sub = inv_cand * corrs[k].p_target;
                    Eigen::Vector2d uv_t, uv_s;
                    if (!target_cam.projectRig(corrs[k].sensor_target, target_kf.pose_cw * p_in_tgt, uv_t, true) ||
                        !sub_cam.projectRig(corrs[k].sensor_sub, sub_kf.pose_cw * p_in_sub, uv_s, true))
                        continue;
                    const double e1 = (uv_t - corrs[k].uv_target).squaredNorm();
                    const double e2 = (uv_s - corrs[k].uv_sub).squaredNorm();
                    if (e1 <= thresh_sq && e2 <= thresh_sq) {
                        cur_mask[k] = 1;
                        ++inlier_cnt;
                        err_sum += 0.5 * (e1 + e2);
                    }
                }
                if (inlier_cnt > best_inliers || (inlier_cnt == best_inliers && err_sum < best_err_sum)) {
                    best_inliers = inlier_cnt;
                    best_err_sum = err_sum;
                    best_S = *cand;
                    best_mask = cur_mask;
                }
            }

            if (best_inliers < opts.min_inliers)
                return out;

            // Refit Umeyama over all consensus inliers (only accept if it does not degrade pixel score),
            // then refine directly on Huber-weighted bidirectional 2D pixel reprojection error.
            std::vector<SeamReprojObs> reproj_obs;
            reproj_obs.reserve(corrs.size());
            std::vector<Eigen::Vector3d> inl_src;
            std::vector<Eigen::Vector3d> inl_dst;
            inl_src.reserve(best_inliers);
            inl_dst.reserve(best_inliers);
            for (size_t k = 0; k < corrs.size(); ++k) {
                reproj_obs.push_back({
                    corrs[k].p_sub,
                    corrs[k].p_target,
                    corrs[k].uv_sub,
                    corrs[k].uv_target,
                    &sub_kf.pose_cw,
                    &target_kf.pose_cw,
                    corrs[k].sensor_sub,
                    corrs[k].sensor_target,
                });
                if (best_mask[k]) {
                    inl_src.push_back(corrs[k].p_sub);
                    inl_dst.push_back(corrs[k].p_target);
                }
            }
            if (const auto refined = engine::solveUmeyamaSim3(inl_src, inl_dst, opts.fix_scale);
                refined && std::isfinite(refined->s) && refined->s >= 0.05 && refined->s <= 20.0) {
                const auto cur_sc = evaluateSeamSim3Reproj(target_cam, sub_cam, reproj_obs, best_S, thresh_sq);
                const auto ref_sc = evaluateSeamSim3Reproj(target_cam, sub_cam, reproj_obs, *refined, thresh_sq);
                if (ref_sc.inliers > cur_sc.inliers ||
                    (ref_sc.inliers == cur_sc.inliers && ref_sc.err_sum < cur_sc.err_sum)) {
                    best_S = *refined;
                }
            }
            best_S = refineSeamSim3Reprojection(
                target_cam, sub_cam, reproj_obs, best_S, opts.fix_scale, opts.reprojection_threshold_px, 20.0);
            const engine::Sim3 inv_best = best_S.inverse();
            std::vector<double> final_errs;
            final_errs.reserve(corrs.size());
            out.matched_obs.reserve(corrs.size());
            for (size_t k = 0; k < corrs.size(); ++k) {
                const Eigen::Vector3d p_in_tgt = best_S * corrs[k].p_sub;
                const Eigen::Vector3d p_in_sub = inv_best * corrs[k].p_target;
                Eigen::Vector2d uv_t, uv_s;
                if (!target_cam.projectRig(corrs[k].sensor_target, target_kf.pose_cw * p_in_tgt, uv_t, true) ||
                    !sub_cam.projectRig(corrs[k].sensor_sub, sub_kf.pose_cw * p_in_sub, uv_s, true))
                    continue;
                const double e1 = (uv_t - corrs[k].uv_target).squaredNorm();
                const double e2 = (uv_s - corrs[k].uv_sub).squaredNorm();
                if (e1 <= thresh_sq && e2 <= thresh_sq) {
                    final_errs.push_back(0.5 * (std::sqrt(e1) + std::sqrt(e2)));
                    out.matched_obs.emplace_back(corrs[k].obs_sub, corrs[k].obs_target);
                }
            }
            if (out.matched_obs.size() < opts.min_inliers)
                return out;

            std::sort(final_errs.begin(), final_errs.end());
            out.valid = true;
            out.target_kf_id = target_kf.id;
            out.sub_kf_id = sub_kf.id;
            out.S_target_from_sub = best_S;
            out.inliers = out.matched_obs.size();
            out.median_err_px = final_errs[final_errs.size() / 2];
            return out;
        }

        struct PooledSeamPairInput {
            const engine::Keyframe* target_kf = nullptr;
            const engine::Keyframe* sub_kf = nullptr;
            const std::vector<std::pair<int, int>>* raw_matches = nullptr;
        };

        // Pools 3D-3D correspondences across multiple candidate (sub_kf, target_kf) pairs into one
        // global Sim(3)/SE(3) RANSAC model verified by bidirectional pixel reprojection in each pair's
        // own cameras. Rescues wide-baseline multi-pass seams where no single keyframe pair clears
        // min_inliers alone, while gating false positives via multi-keyframe consensus.
        std::vector<SeamAlignment> verifyPooledSeam(const engine::CameraModel& target_cam,
                                                    const engine::CameraModel& sub_cam,
                                                    const engine::SlamMap& target_map,
                                                    const engine::SlamMap& sub_map,
                                                    const std::vector<PooledSeamPairInput>& pairs,
                                                    const SubmapMergeOptions& opts,
                                                    const double reproj_thresh_px,
                                                    const double max_scale_ratio = 20.0,
                                                    const engine::Sim3* initial_hint = nullptr) {
            const auto valid_scale = [max_scale_ratio](const double scale) {
                return scale >= 1.0 / max_scale_ratio && scale <= max_scale_ratio;
            };
            struct PooledCorr3D {
                size_t pair_idx = 0;
                uint32_t sub_lm_id = 0;
                uint32_t tgt_lm_id = 0;
                Eigen::Vector3d p_sub;
                Eigen::Vector3d p_target;
                Eigen::Vector2d uv_sub;
                Eigen::Vector2d uv_target;
                unsigned sensor_sub = 0;
                unsigned sensor_target = 0;
                uint32_t obs_sub = 0;
                uint32_t obs_target = 0;
            };
            struct PairSpan {
                size_t begin = 0;
                size_t end = 0;
            };

            std::vector<PooledCorr3D> corrs;
            std::vector<PairSpan> pair_spans(pairs.size());
            std::vector<size_t> intra_pair_pool;
            for (size_t pi = 0; pi < pairs.size(); ++pi) {
                pair_spans[pi].begin = corrs.size();
                const auto& p = pairs[pi];
                if (!p.target_kf || !p.sub_kf || !p.raw_matches || p.raw_matches->empty()) {
                    pair_spans[pi].end = corrs.size();
                    continue;
                }
                const auto& tkf = *p.target_kf;
                const auto& skf = *p.sub_kf;
                for (const auto& [sub_i, tgt_i] : *p.raw_matches) {
                    if (sub_i < 0 || tgt_i < 0 ||
                        size_t(sub_i) >= skf.landmark_ids.size() ||
                        size_t(tgt_i) >= tkf.landmark_ids.size())
                        continue;
                    const uint32_t sub_lm_id = skf.landmark_ids[size_t(sub_i)];
                    const uint32_t tgt_lm_id = tkf.landmark_ids[size_t(tgt_i)];
                    if (sub_lm_id == 0 || tgt_lm_id == 0)
                        continue;
                    const auto sub_lm = sub_map.getLandmark(sub_lm_id);
                    const auto tgt_lm = target_map.getLandmark(tgt_lm_id);
                    if (!sub_lm || !tgt_lm || !sub_lm->position.allFinite() || !tgt_lm->position.allFinite())
                        continue;
                    const auto& os = skf.observations[size_t(sub_i)];
                    const auto& ot = tkf.observations[size_t(tgt_i)];
                    corrs.push_back({
                        pi,
                        sub_lm_id,
                        tgt_lm_id,
                        sub_lm->position,
                        tgt_lm->position,
                        os.pixel,
                        ot.pixel,
                        sub_cam.isRig() ? unsigned(os.sensor) : unsigned(skf.mono_camera_index),
                        target_cam.isRig() ? unsigned(ot.sensor) : unsigned(tkf.mono_camera_index),
                        uint32_t(sub_i),
                        uint32_t(tgt_i),
                    });
                }
                pair_spans[pi].end = corrs.size();
                const size_t cnt = pair_spans[pi].end - pair_spans[pi].begin;
                if (cnt >= 3) {
                    const size_t weight = std::min<size_t>(cnt / 2, 12);
                    for (size_t w = 0; w < weight; ++w)
                        intra_pair_pool.push_back(pi);
                }
            }

            const size_t min_total_inliers = std::max<size_t>(opts.min_inliers + 4, 18);
            if (corrs.size() < min_total_inliers)
                return {};

            const double thresh_sq = reproj_thresh_px * reproj_thresh_px;
            uint64_t seed = 0x504F4F4C4544534DULL ^ uint64_t(corrs.size());
            if (!pairs.empty() && pairs.front().sub_kf && pairs.front().target_kf) {
                seed ^= (uint64_t(pairs.front().sub_kf->id) << 32) ^ pairs.front().target_kf->id;
            }
            std::mt19937_64 rng(seed);
            std::uniform_int_distribution<size_t> pick_all(0, corrs.size() - 1);
            std::uniform_int_distribution<size_t> pick_pair(
                0, intra_pair_pool.empty() ? 0 : (intra_pair_pool.size() - 1));

            struct PooledScore {
                size_t unique_landmarks = 0;
                size_t obs_inliers = 0;
                size_t distinct_sub_kfs = 0;
                size_t distinct_tgt_kfs = 0;
                double robust_loss = std::numeric_limits<double>::infinity();
            };

            std::unordered_set<uint32_t> distinct_sub;
            std::unordered_set<uint32_t> distinct_tgt;
            std::unordered_set<uint64_t> unique_lms;
            distinct_sub.reserve(32);
            distinct_tgt.reserve(32);
            unique_lms.reserve(corrs.size() * 2);

            auto score_pooled_sim3 = [&](const engine::Sim3& cand,
                                         std::vector<uint8_t>* out_mask) -> PooledScore {
                PooledScore sc;
                if (!cand.finite() || !valid_scale(cand.s))
                    return sc;
                const engine::Sim3 inv_cand = cand.inverse();
                if (!inv_cand.finite())
                    return sc;
                if (out_mask)
                    out_mask->assign(corrs.size(), uint8_t(0));
                distinct_sub.clear();
                distinct_tgt.clear();
                unique_lms.clear();
                double loss = 0.0;
                for (size_t k = 0; k < corrs.size(); ++k) {
                    const auto& c = corrs[k];
                    const auto& p = pairs[c.pair_idx];
                    const Eigen::Vector3d p_in_tgt = cand * c.p_sub;
                    const Eigen::Vector3d p_in_sub = inv_cand * c.p_target;
                    Eigen::Vector2d uv_t, uv_s;
                    if (!target_cam.projectRig(c.sensor_target, p.target_kf->pose_cw * p_in_tgt, uv_t, true) ||
                        !sub_cam.projectRig(c.sensor_sub, p.sub_kf->pose_cw * p_in_sub, uv_s, true)) {
                        loss += thresh_sq;
                        continue;
                    }
                    const double e1 = (uv_t - c.uv_target).squaredNorm();
                    const double e2 = (uv_s - c.uv_sub).squaredNorm();
                    if (e1 <= thresh_sq && e2 <= thresh_sq) {
                        if (out_mask)
                            (*out_mask)[k] = 1;
                        ++sc.obs_inliers;
                        loss += 0.5 * (e1 + e2);
                        distinct_sub.insert(p.sub_kf->id);
                        distinct_tgt.insert(p.target_kf->id);
                        unique_lms.insert((uint64_t(c.sub_lm_id) << 32) | uint64_t(c.tgt_lm_id));
                    } else {
                        loss += thresh_sq;
                    }
                }
                sc.unique_landmarks = unique_lms.size();
                sc.distinct_sub_kfs = distinct_sub.size();
                sc.distinct_tgt_kfs = distinct_tgt.size();
                sc.robust_loss = loss;
                return sc;
            };

            auto better_pooled_score = [](const PooledScore& a, const PooledScore& b) -> bool {
                if (a.unique_landmarks != b.unique_landmarks)
                    return a.unique_landmarks > b.unique_landmarks;
                if (a.robust_loss != b.robust_loss)
                    return a.robust_loss < b.robust_loss;
                return a.obs_inliers > b.obs_inliers;
            };

            engine::Sim3 best_S;
            PooledScore best_score;
            std::vector<uint8_t> best_mask(corrs.size(), 0);
            std::vector<uint8_t> cur_mask(corrs.size(), 0);

            auto evaluate_pooled_candidate = [&](const engine::Sim3& cand) {
                const PooledScore sc = score_pooled_sim3(cand, &cur_mask);
                if (sc.distinct_sub_kfs >= 2 && sc.distinct_tgt_kfs >= 2 &&
                    better_pooled_score(sc, best_score)) {
                    best_score = sc;
                    best_S = cand;
                    best_mask = cur_mask;
                }
            };

            PooledScore hint_score;
            bool have_hint_score = false;
            if (initial_hint && initial_hint->finite() && valid_scale(initial_hint->s)) {
                hint_score = score_pooled_sim3(*initial_hint, nullptr);
                have_hint_score = std::isfinite(hint_score.robust_loss);
                evaluate_pooled_candidate(*initial_hint);
            }

            constexpr int kMaxPooledIters = 800;
            for (int iter = 0; iter < kMaxPooledIters; ++iter) {
                size_t i0 = 0, i1 = 0, i2 = 0;
                if ((iter & 1) == 0 && !intra_pair_pool.empty()) {
                    const size_t pi = intra_pair_pool[pick_pair(rng)];
                    const auto& sp = pair_spans[pi];
                    std::uniform_int_distribution<size_t> pick_in(sp.begin, sp.end - 1);
                    i0 = pick_in(rng);
                    i1 = pick_in(rng);
                    i2 = pick_in(rng);
                } else {
                    i0 = pick_all(rng);
                    i1 = pick_all(rng);
                    i2 = pick_all(rng);
                }
                if (i0 == i1 || i1 == i2 || i0 == i2)
                    continue;
                if (corrs[i0].sub_lm_id == corrs[i1].sub_lm_id || corrs[i1].sub_lm_id == corrs[i2].sub_lm_id ||
                    corrs[i0].sub_lm_id == corrs[i2].sub_lm_id || corrs[i0].tgt_lm_id == corrs[i1].tgt_lm_id ||
                    corrs[i1].tgt_lm_id == corrs[i2].tgt_lm_id || corrs[i0].tgt_lm_id == corrs[i2].tgt_lm_id)
                    continue;

                const std::array<Eigen::Vector3d, 3> src = {corrs[i0].p_sub, corrs[i1].p_sub, corrs[i2].p_sub};
                const std::array<Eigen::Vector3d, 3> dst = {corrs[i0].p_target, corrs[i1].p_target, corrs[i2].p_target};
                const auto cand = engine::solveUmeyamaSim3(src, dst, opts.fix_scale);
                if (!cand || !valid_scale(cand->s))
                    continue;
                evaluate_pooled_candidate(*cand);
            }

            if (best_score.obs_inliers < min_total_inliers ||
                best_score.unique_landmarks < std::max<size_t>(opts.min_inliers, 12)) {
                return {};
            }

            // Refit Umeyama over deduplicated (sub_lm, tgt_lm) landmark pairs (only accepting if
            // deduplicated landmark support / robust pixel loss does not degrade), then refine
            // directly in 2D pixel space.
            std::vector<SeamReprojObs> reproj_obs;
            reproj_obs.reserve(corrs.size());
            std::vector<Eigen::Vector3d> inl_src;
            std::vector<Eigen::Vector3d> inl_dst;
            std::unordered_set<uint64_t> seen_lm_pairs;
            inl_src.reserve(best_score.unique_landmarks);
            inl_dst.reserve(best_score.unique_landmarks);
            seen_lm_pairs.reserve(best_score.unique_landmarks * 2);
            for (size_t k = 0; k < corrs.size(); ++k) {
                const auto& c = corrs[k];
                const auto& p = pairs[c.pair_idx];
                reproj_obs.push_back({
                    c.p_sub,
                    c.p_target,
                    c.uv_sub,
                    c.uv_target,
                    &p.sub_kf->pose_cw,
                    &p.target_kf->pose_cw,
                    c.sensor_sub,
                    c.sensor_target,
                });
                if (!best_mask[k])
                    continue;
                const uint64_t lm_key = (uint64_t(c.sub_lm_id) << 32) | uint64_t(c.tgt_lm_id);
                if (!seen_lm_pairs.insert(lm_key).second)
                    continue;
                inl_src.push_back(c.p_sub);
                inl_dst.push_back(c.p_target);
            }
            if (inl_src.size() >= 3) {
                if (const auto refined = engine::solveUmeyamaSim3(inl_src, inl_dst, opts.fix_scale);
                    refined && valid_scale(refined->s)) {
                    const PooledScore ref_sc = score_pooled_sim3(*refined, nullptr);
                    if (ref_sc.distinct_sub_kfs >= 2 && ref_sc.distinct_tgt_kfs >= 2 &&
                        better_pooled_score(ref_sc, best_score)) {
                        best_S = *refined;
                        best_score = ref_sc;
                    }
                }
            }
            const engine::Sim3 lm_refined = refineSeamSim3Reprojection(
                target_cam, sub_cam, reproj_obs, best_S, opts.fix_scale, reproj_thresh_px, max_scale_ratio, 8);
            const PooledScore lm_score = score_pooled_sim3(lm_refined, nullptr);
            if (lm_score.distinct_sub_kfs >= 2 && lm_score.distinct_tgt_kfs >= 2 &&
                lm_score.unique_landmarks >= best_score.unique_landmarks &&
                lm_score.robust_loss <= best_score.robust_loss + 1e-6) {
                best_S = lm_refined;
                best_score = lm_score;
            }

            // When refining a valid single seam, compare best_S and *initial_hint on the exact
            // same pooled correspondence set using deduplicated landmark support and robust loss.
            // Require strong independent support before replacing a valid single seam with a
            // materially different transform so a repetitive subset cannot outvote a stronger seam.
            if (have_hint_score) {
                constexpr double kRadToDeg = 180.0 / std::numbers::pi;
                const double d_rot_deg =
                    Eigen::AngleAxisd(best_S.R * initial_hint->R.transpose()).angle() * kRadToDeg;
                const double s_ratio = best_S.s / std::max(1e-6, initial_hint->s);
                std::vector<double> kf_disps;
                std::unordered_set<uint32_t> seen_sub_kfs;
                kf_disps.reserve(pairs.size());
                for (const auto& p : pairs) {
                    if (!p.sub_kf || !seen_sub_kfs.insert(p.sub_kf->id).second)
                        continue;
                    const Eigen::Vector3d c_sub = p.sub_kf->pose_cw.center();
                    const double disp = (best_S * c_sub - (*initial_hint) * c_sub).norm();
                    if (std::isfinite(disp))
                        kf_disps.push_back(disp);
                }
                double med_kf_disp = 0.0;
                if (!kf_disps.empty()) {
                    const size_t mid = kf_disps.size() / 2;
                    std::nth_element(kf_disps.begin(), kf_disps.begin() + mid, kf_disps.end());
                    med_kf_disp = kf_disps[mid];
                }
                std::vector<double> tgt_depths;
                tgt_depths.reserve(std::min<size_t>(corrs.size(), 512));
                const size_t dstep = std::max<size_t>(1, corrs.size() / 512);
                for (size_t k = 0; k < corrs.size(); k += dstep) {
                    const auto& c = corrs[k];
                    const double d = (pairs[c.pair_idx].target_kf->pose_cw * c.p_target).norm();
                    if (std::isfinite(d) && d > 1e-3)
                        tgt_depths.push_back(d);
                }
                double med_depth = 3.0;
                if (!tgt_depths.empty()) {
                    const size_t mid = tgt_depths.size() / 2;
                    std::nth_element(tgt_depths.begin(), tgt_depths.begin() + mid, tgt_depths.end());
                    med_depth = std::max(0.25, tgt_depths[mid]);
                }
                const bool materially_different =
                    !(d_rot_deg <= 5.0) ||
                    !(s_ratio >= 0.92 && s_ratio <= 1.08) ||
                    !(med_kf_disp <= 0.15 * med_depth);
                if (materially_different) {
                    const size_t req_unique = std::max<size_t>(
                        {std::max<size_t>(opts.min_inliers, 18),
                         hint_score.unique_landmarks + 6,
                         (hint_score.unique_landmarks * 5 + 3) / 4});
                    if (best_score.unique_landmarks < req_unique ||
                        !(best_score.robust_loss < hint_score.robust_loss)) {
                        return {};
                    }
                } else {
                    if (best_score.unique_landmarks < hint_score.unique_landmarks ||
                        !(best_score.robust_loss <= hint_score.robust_loss + 1e-6)) {
                        return {};
                    }
                }
            }

            // Re-score every correspondence under the refitted Sim(3) and group surviving inliers by pair.
            const engine::Sim3 inv_best = best_S.inverse();
            std::vector<double> all_errs;
            std::unordered_map<size_t, std::vector<std::pair<uint32_t, uint32_t>>> per_pair_obs;
            std::unordered_map<size_t, std::vector<double>> per_pair_errs;
            std::unordered_set<uint32_t> final_sub_kfs;
            std::unordered_set<uint32_t> final_tgt_kfs;
            std::unordered_set<uint64_t> unique_landmarks;
            for (size_t k = 0; k < corrs.size(); ++k) {
                const auto& c = corrs[k];
                const auto& p = pairs[c.pair_idx];
                const Eigen::Vector3d p_in_tgt = best_S * c.p_sub;
                const Eigen::Vector3d p_in_sub = inv_best * c.p_target;
                Eigen::Vector2d uv_t, uv_s;
                if (!target_cam.projectRig(c.sensor_target, p.target_kf->pose_cw * p_in_tgt, uv_t, true) ||
                    !sub_cam.projectRig(c.sensor_sub, p.sub_kf->pose_cw * p_in_sub, uv_s, true))
                    continue;
                const double e1 = (uv_t - c.uv_target).squaredNorm();
                const double e2 = (uv_s - c.uv_sub).squaredNorm();
                if (e1 <= thresh_sq && e2 <= thresh_sq) {
                    const double err = 0.5 * (std::sqrt(e1) + std::sqrt(e2));
                    all_errs.push_back(err);
                    per_pair_obs[c.pair_idx].emplace_back(c.obs_sub, c.obs_target);
                    per_pair_errs[c.pair_idx].push_back(err);
                    final_sub_kfs.insert(p.sub_kf->id);
                    final_tgt_kfs.insert(p.target_kf->id);
                    unique_landmarks.insert((uint64_t(c.sub_lm_id) << 32) | uint64_t(c.tgt_lm_id));
                }
            }

            if (all_errs.size() < min_total_inliers ||
                unique_landmarks.size() < std::max<size_t>(opts.min_inliers, 12) ||
                final_sub_kfs.size() < 2 || final_tgt_kfs.size() < 2) {
                return {};
            }
            std::sort(all_errs.begin(), all_errs.end());
            const double global_med_err = all_errs[all_errs.size() / 2];
            if (!std::isfinite(global_med_err) || global_med_err > 0.85 * reproj_thresh_px)
                return {};

            std::vector<SeamAlignment> result;
            result.reserve(per_pair_obs.size());
            for (auto& [pi, obs_list] : per_pair_obs) {
                if (obs_list.size() < 2)
                    continue;
                auto& errs = per_pair_errs[pi];
                std::sort(errs.begin(), errs.end());
                SeamAlignment seam;
                seam.valid = true;
                seam.target_kf_id = pairs[pi].target_kf->id;
                seam.sub_kf_id = pairs[pi].sub_kf->id;
                seam.S_target_from_sub = best_S;
                seam.inliers = obs_list.size();
                seam.median_err_px = errs[errs.size() / 2];
                seam.matched_obs = std::move(obs_list);
                result.push_back(std::move(seam));
            }
            if (result.size() < 2)
                return {};
            std::sort(result.begin(), result.end(), [](const SeamAlignment& a, const SeamAlignment& b) {
                if (a.inliers != b.inliers)
                    return a.inliers > b.inliers;
                if (a.median_err_px != b.median_err_px)
                    return a.median_err_px < b.median_err_px;
                return std::tie(a.sub_kf_id, a.target_kf_id) < std::tie(b.sub_kf_id, b.target_kf_id);
            });
            LOG_INFO("Merged multi-video pooled seam {}: {} inliers ({} unique landmarks) across {} pairs "
                     "({} sub KFs, {} tgt KFs), med={:.2f}px, scale={:.3f}",
                     initial_hint ? "refinement" : "rescue",
                     all_errs.size(), unique_landmarks.size(), result.size(),
                     final_sub_kfs.size(), final_tgt_kfs.size(), global_med_err, best_S.s);
            return result;
        }

        bool hasUnrefinedAutoMonoCamera(const engine::CameraModel& cam) {
            if (cam.isRig() && !cam.isHybrid())
                return false;
            for (unsigned ci = 0; ci < cam.monoCameraCount(); ++ci) {
                if (cam.monoCalibration(ci).isAutoEstimated())
                    return true;
            }
            return false;
        }

        int searchGridForDescriptor(const engine::Keyframe& kf,
                                    const unsigned grid_slot,
                                    const Eigen::Vector2d& uv,
                                    const double radius,
                                    const uint8_t* query_desc,
                                    const int32_t min_dot,
                                    const double max_ratio) {
            if (grid_slot >= kf.grids.size())
                return -1;
            int best_idx = -1;
            int32_t best_dot = min_dot;
            int32_t second_dot = 0;
            const double r2 = radius * radius;
            kf.grids[grid_slot].queryRadius(uv.x(), uv.y(), radius, [&](const uint32_t idx) {
                if ((kf.observations[idx].pixel - uv).squaredNorm() > r2)
                    return;
                const int32_t dot = dotUint8x128(query_desc, kf.descRow(idx));
                if (dot > best_dot) {
                    second_dot = best_dot;
                    best_dot = dot;
                    best_idx = int(idx);
                } else if (dot > second_dot) {
                    second_dot = dot;
                }
            });
            if (best_idx < 0)
                return -1;
            if (second_dot > 0) {
                const float d1 = l2DistanceFromUint8Dot(best_dot);
                const float d2 = l2DistanceFromUint8Dot(second_dot);
                if (d2 > 1e-4f && double(d1 / d2) > max_ratio)
                    return -1;
            }
            return best_idx;
        }

        void reprojectKeyframeBearings(engine::SlamMap& map, const engine::CameraModel& camera) {
            for (const uint32_t kid : map.keyframe_order) {
                const auto kf = map.getKeyframe(kid);
                if (!kf || kf->erased)
                    continue;
                for (auto& obs : kf->observations) {
                    const unsigned s = camera.isRig() ? unsigned(obs.sensor) : unsigned(kf->mono_camera_index);
                    const auto b = camera.unprojectSensor(s, obs.pixel);
                    if (!b)
                        continue;
                    obs.bearing_sensor = *b;
                    obs.rig_origin = camera.sensorOriginInRig(s);
                    obs.rig_dir = camera.isRig() ? (camera.R_sr(s).transpose() * (*b)).normalized() : *b;
                }
            }
        }

        bool addObservationIfNotDuplicate(engine::SlamMap& map,
                                          const engine::CameraModel& camera,
                                          const engine::Keyframe& kf,
                                          const uint32_t obs_idx,
                                          const uint32_t lm_id) {
            if (obs_idx >= kf.landmark_ids.size() || obs_idx >= kf.observations.size() ||
                kf.landmark_ids[obs_idx] != 0)
                return false;
            const auto lm = map.getLandmark(lm_id);
            if (!lm || lm->erased)
                return false;
            const uint8_t target_sensor = camera.isRig() ? kf.observations[obs_idx].sensor : uint8_t(0);
            for (const auto& [okf, oidx] : lm->observations) {
                if (okf != kf.id)
                    continue;
                if (!camera.isRig())
                    return false;
                if (oidx < kf.observations.size() && kf.observations[oidx].sensor == target_sensor)
                    return false;
            }
            map.addObservation(kf.id, obs_idx, lm_id);
            return kf.landmark_ids[obs_idx] == lm_id;
        }

        // Unify compatible clusters of auto-estimated monocular cameras (auto pinhole or auto circular
        // fisheye) grouped by (auto_circular_fisheye, width, height, source) within 8% focal spread,
        // even inside heterogeneous captures that also contain calibrated or fisheye cameras.
        // Auto-pinhole clips that converged to RadialTangential and shorter clips that stayed Pinhole
        // share the same profile and unify onto the best-supported member, while calibrated cameras
        // and distinct-FOV lenses remain untouched.
        void unifyAutoEstimatedCameras(engine::SlamMap& target_map, engine::CameraModel& target_camera) {
            if (target_camera.isRig() || target_camera.monoCameraCount() <= 1)
                return;
            const size_t n_cams = target_camera.monoCameraCount();
            constexpr double kMaxAutoFocalSpread = 1.08;

            std::vector<size_t> kf_counts(n_cams, 0);
            {
                std::lock_guard lock(target_map.mutex);
                for (const uint32_t kid : target_map.keyframe_order) {
                    if (const auto kf = target_map.getKeyframe(kid); kf && !kf->erased) {
                        if (kf->mono_camera_index < n_cams)
                            ++kf_counts[kf->mono_camera_index];
                    }
                }
            }

            struct AutoGroupKey {
                bool is_fisheye = false;
                int width = 0;
                int height = 0;
                std::string source;
                std::string device_serial;
                bool operator==(const AutoGroupKey&) const = default;
            };
            std::vector<std::pair<AutoGroupKey, std::vector<size_t>>> groups;
            for (size_t i = 0; i < n_cams; ++i) {
                const Calibration& ci = target_camera.monoCalibration(unsigned(i));
                if (!ci.isAutoEstimated() ||
                    !std::isfinite(ci.fx) || !std::isfinite(ci.fy) ||
                    !(ci.fx > 50.0) || !(ci.fy > 50.0)) {
                    continue;
                }
                const AutoGroupKey key{
                    ci.model == Calibration::Model::Fisheye, ci.width, ci.height, ci.source, ci.device_serial};
                auto it = std::find_if(groups.begin(), groups.end(),
                                       [&](const auto& g) { return g.first == key; });
                if (it == groups.end()) {
                    groups.push_back({key, {i}});
                } else {
                    it->second.push_back(i);
                }
            }

            // Form compatible clusters within each (is_fisheye, width, height, source, device_serial)
            // group seeded by the best-supported converged members. Seeding per-cluster prevents a
            // single un-converged short clip or distinct focal-length lens from blocking unification
            // of the remaining compatible clips.
            std::vector<size_t> merged_rep(n_cams);
            std::iota(merged_rep.begin(), merged_rep.end(), size_t(0));
            bool any_merged = false;
            struct MergeLogEntry {
                size_t count = 0;
                Calibration rep;
                double min_fx = 0.0;
                double max_fx = 0.0;
            };
            std::vector<MergeLogEntry> merge_logs;

            auto focal_ratio = [](const double a, const double b) {
                return std::max(a, b) / std::max(1e-9, std::min(a, b));
            };

            for (const auto& [key, members] : groups) {
                if (members.size() < 2)
                    continue;

                // Prioritize converged calibration models (with distortion estimated) and larger
                // keyframe counts as cluster seeds so locked clips supersede short un-locked clips.
                std::vector<size_t> ordered = members;
                std::stable_sort(ordered.begin(), ordered.end(), [&](size_t a, size_t b) {
                    const Calibration& ca = target_camera.monoCalibration(unsigned(a));
                    const Calibration& cb = target_camera.monoCalibration(unsigned(b));
                    const bool conv_a = key.is_fisheye || ca.model != Calibration::Model::Pinhole;
                    const bool conv_b = key.is_fisheye || cb.model != Calibration::Model::Pinhole;
                    if (conv_a != conv_b)
                        return conv_a > conv_b;
                    return kf_counts[a] > kf_counts[b];
                });

                std::vector<uint8_t> assigned(ordered.size(), 0);
                for (size_t si = 0; si < ordered.size(); ++si) {
                    if (assigned[si])
                        continue;
                    assigned[si] = 1;
                    const size_t seed_idx = ordered[si];
                    const Calibration& c_seed = target_camera.monoCalibration(unsigned(seed_idx));
                    const bool seed_conv = key.is_fisheye || c_seed.model != Calibration::Model::Pinhole;
                    const double max_center_delta = 0.02 * double(std::min(c_seed.width, c_seed.height));
                    const double cx_seed = c_seed.detected_cx >= 0.0 ? c_seed.detected_cx : c_seed.cx;
                    const double cy_seed = c_seed.detected_cy >= 0.0 ? c_seed.detected_cy : c_seed.cy;

                    std::vector<size_t> cluster = {seed_idx};
                    double min_fx = c_seed.fx;
                    double max_fx = c_seed.fx;
                    for (size_t oi = si + 1; oi < ordered.size(); ++oi) {
                        if (assigned[oi])
                            continue;
                        const size_t idx = ordered[oi];
                        const Calibration& ci = target_camera.monoCalibration(unsigned(idx));
                        if (key.is_fisheye) {
                            const double cx_i = ci.detected_cx >= 0.0 ? ci.detected_cx : ci.cx;
                            const double cy_i = ci.detected_cy >= 0.0 ? ci.detected_cy : ci.cy;
                            if (std::hypot(cx_i - cx_seed, cy_i - cy_seed) > max_center_delta ||
                                std::abs(ci.k[0] - c_seed.k[0]) > 0.08 ||
                                std::abs(ci.k[1] - c_seed.k[1]) > 0.08 ||
                                focal_ratio(ci.fx, c_seed.fx) > kMaxAutoFocalSpread ||
                                focal_ratio(ci.fy, c_seed.fy) > kMaxAutoFocalSpread) {
                                continue;
                            }
                        } else {
                            const bool ci_conv = ci.model != Calibration::Model::Pinhole;
                            const double max_ratio =
                                (seed_conv && !ci_conv)
                                    ? (key.device_serial.empty() ? 1.20 : 1.25)
                                    : ((!seed_conv && !ci_conv && !key.device_serial.empty()) ? 1.15
                                                                                              : kMaxAutoFocalSpread);
                            if (focal_ratio(ci.fx, c_seed.fx) > max_ratio ||
                                focal_ratio(ci.fy, c_seed.fy) > max_ratio) {
                                continue;
                            }
                        }
                        assigned[oi] = 1;
                        cluster.push_back(idx);
                        min_fx = std::min(min_fx, ci.fx);
                        max_fx = std::max(max_fx, ci.fx);
                    }
                    if (cluster.size() < 2)
                        continue;

                    // Pick the best-supported converged member (closest to converged median fx on ties).
                    std::vector<double> ref_fxs;
                    ref_fxs.reserve(cluster.size());
                    for (const size_t idx : cluster) {
                        const Calibration& c = target_camera.monoCalibration(unsigned(idx));
                        if (key.is_fisheye || !seed_conv || c.model != Calibration::Model::Pinhole)
                            ref_fxs.push_back(c.fx);
                    }
                    std::sort(ref_fxs.begin(), ref_fxs.end());
                    const double med_fx = ref_fxs[ref_fxs.size() / 2];

                    size_t best_idx = cluster.front();
                    for (const size_t idx : cluster) {
                        const Calibration& ca = target_camera.monoCalibration(unsigned(idx));
                        const Calibration& cb = target_camera.monoCalibration(unsigned(best_idx));
                        const bool ka_dist = ca.model != Calibration::Model::Pinhole;
                        const bool kb_dist = cb.model != Calibration::Model::Pinhole;
                        const double da = std::abs(ca.fx - med_fx);
                        const double db = std::abs(cb.fx - med_fx);
                        if (ka_dist != kb_dist) {
                            if (ka_dist)
                                best_idx = idx;
                        } else if (kf_counts[idx] != kf_counts[best_idx]) {
                            if (kf_counts[idx] > kf_counts[best_idx])
                                best_idx = idx;
                        } else if (da < db) {
                            best_idx = idx;
                        }
                    }
                    for (const size_t idx : cluster)
                        merged_rep[idx] = best_idx;
                    any_merged = true;
                    merge_logs.push_back(
                        {cluster.size(), target_camera.monoCalibration(unsigned(best_idx)), min_fx, max_fx});
                }
            }

            if (!any_merged)
                return;

            // Rebuild compacted CameraModel preserving first-appearance slot ordering.
            std::vector<uint8_t> old_to_new(n_cams, 0);
            std::unordered_map<size_t, uint8_t> rep_to_new;
            std::vector<Calibration> compacted;
            compacted.reserve(n_cams);
            for (size_t i = 0; i < n_cams; ++i) {
                const size_t rep = merged_rep[i];
                auto [it, inserted] = rep_to_new.emplace(rep, uint8_t(compacted.size()));
                if (inserted)
                    compacted.push_back(target_camera.monoCalibration(unsigned(rep)));
                old_to_new[i] = it->second;
            }

            {
                std::lock_guard lock(target_map.mutex);
                engine::CameraModel new_camera = engine::CameraModel::fromMono(compacted.front());
                for (size_t k = 1; k < compacted.size(); ++k)
                    (void)new_camera.addMonoCalibration(compacted[k]);
                target_camera = std::move(new_camera);
                for (const uint32_t kid : target_map.keyframe_order) {
                    if (const auto kf = target_map.getKeyframe(kid); kf && !kf->erased) {
                        const uint8_t remapped =
                            kf->mono_camera_index < n_cams ? old_to_new[kf->mono_camera_index] : uint8_t(0);
                        kf->mono_camera_index = remapped;
                        // Keep mono obs.sensor synchronized with mono_camera_index; mono keyframes
                        // always index their spatial lookup table through grids[0].
                        for (auto& obs : kf->observations)
                            obs.sensor = remapped;
                    }
                }
                for (auto& rec : target_map.trajectory) {
                    const uint8_t remapped =
                        rec.mono_camera_index < n_cams ? old_to_new[rec.mono_camera_index] : uint8_t(0);
                    rec.mono_camera_index = remapped;
                    for (auto& a : rec.anchors)
                        a.sensor = remapped;
                }
                reprojectKeyframeBearings(target_map, target_camera);
                target_map.bumpGeometryVersion();
            }
            for (const auto& entry : merge_logs) {
                LOG_INFO("Merged multi-video unified {} auto-estimated cameras ({}x{}) -> fx={:.1f} fy={:.1f} (spread {:.1f}..{:.1f})",
                         entry.count, entry.rep.width, entry.rep.height, entry.rep.fx, entry.rep.fy,
                         entry.min_fx, entry.max_fx);
            }
        }

        engine::BaStats runMergedGlobalBaPass(engine::SlamMap& target_map,
                                              engine::CameraModel& target_camera,
                                              const SubmapMergeOptions& options,
                                              const std::unordered_map<uint32_t, uint32_t>& kf_to_submap,
                                              const double budget_seconds,
                                              const int max_iterations,
                                              const int second_pass_iterations,
                                              const std::vector<unsigned>& opt_mono_cam_indices,
                                              const std::stop_token stop,
                                              std::vector<unsigned>* rejected_cam_indices = nullptr,
                                              bool* solver_ran = nullptr) {
            if (rejected_cam_indices)
                rejected_cam_indices->clear();
            if (solver_ran)
                *solver_ran = false;
            engine::BaStats stats;
            if (!(budget_seconds > 0.2) || stop.stop_requested())
                return stats;

            std::vector<engine::BaPose> ba_poses;
            std::vector<uint32_t> pose_submaps;
            std::vector<engine::BaPoint> ba_points;
            std::vector<engine::BaEdge> ba_edges;
            std::unordered_map<uint32_t, int> kf_to_idx;
            {
                std::lock_guard lock(target_map.mutex);
                ba_poses.reserve(target_map.keyframes.size());
                pose_submaps.reserve(target_map.keyframes.size());
                for (const uint32_t kid : target_map.keyframe_order) {
                    const auto kf = target_map.getKeyframe(kid);
                    if (!kf || kf->erased)
                        continue;
                    const int idx = int(ba_poses.size());
                    kf_to_idx[kid] = idx;
                    const auto sit = kf_to_submap.find(kid);
                    const uint32_t submap_id = (sit != kf_to_submap.end()) ? sit->second : kf->clip_id;
                    pose_submaps.push_back(submap_id);
                    ba_poses.push_back({kid, kf->pose_cw, idx == 0});
                }
                ba_points.reserve(target_map.landmarks.size());
                size_t estimated_edges = 0;
                for (const auto& [lm_id, lm] : target_map.landmarks) {
                    if (lm && !lm->erased && lm->observations.size() >= 2 && lm->position.allFinite())
                        estimated_edges += lm->observations.size();
                }
                ba_edges.reserve(estimated_edges);
                for (const auto& [lm_id, lm] : target_map.landmarks) {
                    if (!lm || lm->erased || lm->observations.size() < 2 || !lm->position.allFinite())
                        continue;
                    const int pidx = int(ba_points.size());
                    ba_points.push_back({lm_id, lm->position, false});
                    for (const auto& [okf_id, obs_idx] : lm->observations) {
                        const auto kit = kf_to_idx.find(okf_id);
                        if (kit == kf_to_idx.end())
                            continue;
                        const auto okf = target_map.getKeyframe(okf_id);
                        if (!okf || okf->erased || obs_idx >= okf->observations.size())
                            continue;
                        const auto& obs = okf->observations[obs_idx];
                        const unsigned sensor =
                            target_camera.isRig() ? unsigned(obs.sensor) : unsigned(okf->mono_camera_index);
                        const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
                        ba_edges.push_back({kit->second, pidx, obs_idx, sensor, obs.pixel, iv, false});
                    }
                }
            }
            if (ba_poses.size() < 2 || ba_points.size() < 10 || ba_edges.size() < 20)
                return stats;

            std::vector<unsigned> active_opt_cams;
            if (!opt_mono_cam_indices.empty() && (!target_camera.isRig() || target_camera.isHybrid()) &&
                target_camera.monoCameraCount() > 0) {
                const size_t n_mono = target_camera.monoCameraCount();
                std::vector<size_t> cam_poses(n_mono, 0);
                std::vector<size_t> cam_points(n_mono, 0);
                if (!target_camera.isHybrid() && n_mono == 1) {
                    cam_poses[0] = ba_poses.size();
                    cam_points[0] = ba_points.size();
                } else {
                    std::vector<uint8_t> pose_seen(n_mono * ba_poses.size(), 0);
                    std::vector<uint8_t> point_seen(n_mono * ba_points.size(), 0);
                    for (const auto& e : ba_edges) {
                        if (!target_camera.isMonoSensor(e.sensor))
                            continue;
                        const size_t s = target_camera.monoSlotForSensor(e.sensor);
                        if (s >= n_mono)
                            continue;
                        uint8_t& pf = pose_seen[s * ba_poses.size() + size_t(e.pose_idx)];
                        if (!pf) {
                            pf = 1;
                            ++cam_poses[s];
                        }
                        uint8_t& lf = point_seen[s * ba_points.size() + size_t(e.point_idx)];
                        if (!lf) {
                            lf = 1;
                            ++cam_points[s];
                        }
                    }
                }
                std::unordered_set<unsigned> added;
                for (const unsigned ci : opt_mono_cam_indices) {
                    if (ci < n_mono && added.insert(ci).second && cam_poses[ci] >= 6 && cam_points[ci] >= 40)
                        active_opt_cams.push_back(ci);
                }
            }
            const bool actual_opt_mono = !active_opt_cams.empty();

            std::vector<engine::BaDistPrior> dist_priors;
            if (!options.fix_scale) {
                // Pin only the 1-DOF scale gauge via a scalar baseline distance prior to a nearby
                // keyframe with healthy baseline in pose 0's submap (falling back to any submap),
                // avoiding both noise-sized pure-rotation baselines and 6-DOF drift lock-in.
                int anchor_b = -1;
                double d_ab = 0.0;
                const Eigen::Vector3d c0 = ba_poses[0].pose_cw.center();
                for (int pass = 0; pass < 2 && anchor_b < 0; ++pass) {
                    std::vector<std::pair<double, int>> cands;
                    for (size_t i = 1; i < ba_poses.size(); ++i) {
                        if (pass == 0 && pose_submaps[i] != pose_submaps[0])
                            continue;
                        const double d = (ba_poses[i].pose_cw.center() - c0).norm();
                        if (std::isfinite(d) && d > 1e-5)
                            cands.emplace_back(d, int(i));
                    }
                    if (cands.empty())
                        continue;
                    std::vector<double> dists;
                    dists.reserve(cands.size());
                    for (const auto& [d, idx] : cands)
                        dists.push_back(d);
                    const size_t mid = dists.size() / 2;
                    std::nth_element(dists.begin(), dists.begin() + mid, dists.end());
                    const double min_target_d = std::max(1e-3, 0.5 * dists[mid]);
                    for (const auto& [d, idx] : cands) {
                        if (d >= min_target_d) {
                            anchor_b = idx;
                            d_ab = d;
                            break;
                        }
                    }
                    if (anchor_b < 0) {
                        const auto best = std::max_element(cands.begin(), cands.end());
                        anchor_b = best->second;
                        d_ab = best->first;
                    }
                }
                if (anchor_b >= 0) {
                    const double sigma_d = std::max(1e-4, 0.01 * d_ab);
                    dist_priors.push_back({0, anchor_b, d_ab, 1.0 / (sigma_d * sigma_d)});
                }
            }

            std::vector<engine::BaPosPrior> pos_priors;
            {
                const auto gps_rep = engine::SlamEngine::fitGpsSim3OnMap(target_map);
                const double max_gps_err = std::min(4.0, 0.06 * gps_rep.span_m);
                if (gps_rep.valid && gps_rep.span_m >= 15.0 && gps_rep.inliers >= 15 &&
                    gps_rep.median_err_m <= max_gps_err && gps_rep.scale > 1e-6) {
                    const double eff_sigma_m = std::max(2.0, 1.5 * gps_rep.median_err_m);
                    const double sigma_map = gps_rep.scale * eff_sigma_m;
                    const double inv_var = 1.0 / std::max(1e-8, sigma_map * sigma_map);
                    std::lock_guard lock(target_map.mutex);
                    for (size_t i = 0; i < ba_poses.size(); ++i) {
                        const auto kf = target_map.getKeyframe(ba_poses[i].kf_id);
                        if (!kf || kf->erased)
                            continue;
                        double dt = 0.0;
                        if (kf->motion.gps_track) {
                            if (const auto it = gps_rep.clip_time_offsets.find(kf->clip_id);
                                it != gps_rep.clip_time_offsets.end()) {
                                dt = it->second;
                            } else {
                                dt = gps_rep.time_offset_s;
                            }
                        }
                        const auto p_enu = engine::framePositionEnu(kf->motion, dt, true);
                        if (!p_enu || !p_enu->allFinite())
                            continue;
                        const Eigen::Vector3d target_c =
                            gps_rep.scale * (gps_rep.R_map_from_enu * (*p_enu)) + gps_rep.t_map;
                        if (target_c.allFinite())
                            pos_priors.push_back({int(i), target_c, inv_var, 2.5});
                    }
                    if (pos_priors.size() >= 10) {
                        ba_poses[0].fixed = false;
                        dist_priors.clear();
                    } else {
                        pos_priors.clear();
                    }
                }
            }

            engine::BaOptions ba_opts;
            ba_opts.max_iterations = max_iterations;
            ba_opts.second_pass_iterations = second_pass_iterations;
            ba_opts.budget_seconds = budget_seconds;
            ba_opts.reject_outliers = true;
            ba_opts.optimize_mono_intrinsics = actual_opt_mono;
            ba_opts.optimize_mono_camera_indices = active_opt_cams;
            if (!active_opt_cams.empty())
                ba_opts.optimize_mono_camera_index = active_opt_cams.front();
            ba_opts.optimize_principal_point = actual_opt_mono;
            ba_opts.optimize_distortion = actual_opt_mono;

            engine::CameraModel refined_cam = target_camera;
            if (solver_ran)
                *solver_ran = true;
            stats = engine::optimizeBundleAdjustment(
                target_camera, ba_poses, ba_points, ba_edges, {}, ba_opts, stop,
                actual_opt_mono ? &refined_cam : nullptr, pos_priors, {}, dist_priors);
            if (!stats.applied)
                return stats;

            std::lock_guard lock(target_map.mutex);
            if (actual_opt_mono) {
                std::vector<unsigned> bad_cams;
                for (const unsigned opt_cam_idx : active_opt_cams) {
                    const Calibration& before = target_camera.monoCalibration(opt_cam_idx);
                    const Calibration& init = target_camera.monoInitialCalibration(opt_cam_idx);
                    const Calibration& after = refined_cam.monoCalibration(opt_cam_idx);
                    const bool opt_nominal_embedded = before.isNominalEmbeddedFisheye();
                    const double w = double(std::max(1, before.width));
                    const double h = double(std::max(1, before.height));
                    const bool sane_intrinsics =
                        std::isfinite(after.fx) && std::isfinite(after.fy) &&
                        std::isfinite(after.cx) && std::isfinite(after.cy) &&
                        std::isfinite(after.k[0]) && std::isfinite(after.k[1]) &&
                        (opt_nominal_embedded
                             ? (after.fx >= 0.93 * init.fx && after.fx <= 1.07 * init.fx &&
                                after.fy >= 0.93 * init.fy && after.fy <= 1.07 * init.fy &&
                                std::abs(after.cx - init.cx) <= 0.035 * w &&
                                std::abs(after.cy - init.cy) <= 0.035 * h &&
                                std::abs(after.k[0] - init.k[0]) <= 0.065 &&
                                std::abs(after.k[1] - init.k[1]) <= 0.045)
                             : (after.fx >= 0.75 * before.fx && after.fx <= 1.35 * before.fx &&
                                after.fy >= 0.75 * before.fy && after.fy <= 1.35 * before.fy &&
                                after.cx >= 0.15 * w && after.cx <= 0.85 * w &&
                                after.cy >= 0.15 * h && after.cy <= 0.85 * h &&
                                std::abs(after.k[0]) <= 0.6 && std::abs(after.k[1]) <= 0.6));
                    if (!sane_intrinsics) {
                        LOG_WARN("Merged multi-video BA rejected out-of-range intrinsics (cam {} fx {:.1f} -> {:.1f}); falling back",
                                 opt_cam_idx, before.fx, after.fx);
                        bad_cams.push_back(opt_cam_idx);
                    }
                }
                if (!bad_cams.empty()) {
                    if (rejected_cam_indices)
                        *rejected_cam_indices = std::move(bad_cams);
                    return engine::BaStats{};
                }
                for (const unsigned opt_cam_idx : active_opt_cams) {
                    const Calibration& before = target_camera.monoCalibration(opt_cam_idx);
                    const Calibration& after = refined_cam.monoCalibration(opt_cam_idx);
                    if (std::abs(after.fx - before.fx) > 0.2 || std::abs(after.cx - before.cx) > 0.2 ||
                        std::abs(after.cy - before.cy) > 0.2 || std::abs(after.k[0] - before.k[0]) > 1e-4) {
                        LOG_INFO("Merged multi-video BA intrinsics (cam {}): f {:.1f} -> {:.1f}, cx {:.1f} -> {:.1f}, cy {:.1f} -> {:.1f}, k1 {:.4f} -> {:.4f}, k2 {:.4f} -> {:.4f}",
                                 opt_cam_idx, before.fx, after.fx, before.cx, after.cx, before.cy, after.cy,
                                 before.k[0], after.k[0], before.k[1], after.k[1]);
                    }
                }
                target_camera = refined_cam;
                reprojectKeyframeBearings(target_map, target_camera);
            }
            for (const auto& bp : ba_poses) {
                if (bp.fixed)
                    continue;
                if (auto kf = target_map.getKeyframe(bp.kf_id)) {
                    kf->pose_cw = bp.pose_cw;
                    target_map.markKeyframePoseDirty(kf->id);
                }
            }
            for (const auto& xp : ba_points) {
                if (auto lm = target_map.getLandmark(xp.lm_id); lm && xp.pos.allFinite()) {
                    lm->position = xp.pos;
                    target_map.dirty_landmarks.insert(lm->id);
                }
            }
            for (const auto& e : ba_edges) {
                if (e.outlier)
                    target_map.removeObservation(ba_poses[size_t(e.pose_idx)].kf_id, e.obs_idx);
            }
            for (const auto& xp : ba_points) {
                if (auto lm = target_map.getLandmark(xp.lm_id)) {
                    if (lm->observations.size() < 2)
                        target_map.eraseLandmark(xp.lm_id, 2);
                    else
                        target_map.updateLandmarkGeometry(*lm);
                }
            }
            target_map.advanceWarpEpoch();
            target_map.bumpGeometryVersion();
            return stats;
        }

        struct CrossClipEnrichStats {
            size_t pairs_matched = 0;
            size_t pairs_verified = 0;
            size_t landmarks_fused = 0;
            size_t landmarks_created = 0;
        };

        // Discover spatially nearby and PlaceDB-overlapping cross-submap keyframe pairs across the
        // merged map, run one batched GPU SIFT match, verify cross-submap geometry with multi-pair
        // consistency for large-drift snaps, fuse duplicate landmarks, and optionally triangulate
        // strict cross-submap landmarks on tightly aligned poses.
        CrossClipEnrichStats enrichCrossClipCovisibility(
            engine::SlamMap& target_map,
            const engine::CameraModel& target_camera,
            const SubmapMergeOptions& options,
            const std::unordered_map<uint32_t, uint32_t>& kf_to_submap,
            const size_t max_pairs,
            const bool allow_triangulate,
            const std::stop_token stop) {
            CrossClipEnrichStats stats;
            if (max_pairs == 0 || stop.stop_requested())
                return stats;

            constexpr size_t kMaxDepthSamples = 4000;
            constexpr size_t kMaxSpatialCov = 60;
            constexpr size_t kMaxPlaceCov = 40;
            constexpr size_t kMaxPerKf = 12;
            constexpr size_t kMinDirectInliers = 10;
            constexpr size_t kMinPlaceOnlyInliers = 24;
            constexpr size_t kLargeDriftSinglePairInliers = 24;
            constexpr size_t kMinTriangulatePairInliers = 15;
            constexpr double kMonoMinViewCos = 0.30;
            constexpr double kRigMaxDistFactor = 3.5;
            constexpr double kMonoMaxDistFactor = 1.6;
            constexpr double kMaxPlaceOnlyMedianErrPx = 2.5;
            constexpr double kMaxSnapRotDeg = 18.0;
            constexpr double kMinSnapScale = 0.80;
            constexpr double kMaxSnapScale = 1.25;
            constexpr double kMaxSnapDispFactor = 0.50;
            constexpr double kTightRotDeg = 5.0;
            constexpr double kTightScaleRatio = 1.06;
            constexpr double kTightDispFactor = 0.08;
            constexpr double kConsistencyRotDeg = 10.0;
            constexpr double kConsistencyScaleRatio = 1.10;
            constexpr double kConsistencyDispFactor = 0.15;
            constexpr double kMaxDirectReprojSq = 20.25;    // 4.5 px
            constexpr double kMaxAttachReprojSq = 25.0;     // 5.0 px
            constexpr double kMaxTriangulateReprojSq = 4.0; // 2.0 px
            constexpr double kMinTriangulateParallaxDeg = 2.5;
            constexpr double kMaxTriangulateParallaxDeg = 165.0;
            constexpr double kMaxTriangulateDepthFactor = 40.0;
            constexpr double kRadToDeg = 180.0 / std::numbers::pi;

            struct KfEntry {
                uint32_t id = 0;
                uint32_t submap_id = 0;
                engine::SE3 pose_cw;
                Eigen::Vector3d center = Eigen::Vector3d::Zero();
                Eigen::Vector3d z_dir = Eigen::Vector3d::UnitZ();
                std::shared_ptr<engine::Keyframe> kf;
            };
            std::vector<KfEntry> kfs;
            std::unordered_map<uint32_t, size_t> id_to_idx;
            double median_depth = 3.0;
            std::unordered_set<uint32_t> distinct_submaps;
            {
                std::lock_guard lock(target_map.mutex);
                kfs.reserve(target_map.keyframe_order.size());
                id_to_idx.reserve(target_map.keyframe_order.size());
                for (const uint32_t id : target_map.keyframe_order) {
                    const auto kf = target_map.getKeyframe(id);
                    if (!kf || kf->erased || kf->observations.empty() ||
                        kf->descriptors.size() != kf->observations.size() * kRootSiftDim)
                        continue;
                    const auto sit = kf_to_submap.find(id);
                    const uint32_t submap_id = (sit != kf_to_submap.end()) ? sit->second : kf->clip_id;
                    distinct_submaps.insert(submap_id);
                    id_to_idx[id] = kfs.size();
                    kfs.push_back({id, submap_id, kf->pose_cw, kf->pose_cw.center(),
                                   kf->pose_cw.R.row(2).transpose(), kf});
                }
                // Sample landmark depths evenly across all keyframes so thresholds are not biased
                // toward the first submap's scale.
                if (!kfs.empty()) {
                    std::vector<double> depths;
                    depths.reserve(kMaxDepthSamples);
                    const size_t per_kf_cap = std::max<size_t>(4, kMaxDepthSamples / kfs.size());
                    for (const auto& entry : kfs) {
                        const auto& kf = entry.kf;
                        if (kf->landmark_ids.empty())
                            continue;
                        const size_t step = std::max<size_t>(1, kf->landmark_ids.size() / per_kf_cap);
                        size_t taken = 0;
                        for (size_t i = 0; i < kf->landmark_ids.size() && taken < per_kf_cap; i += step) {
                            if (const uint32_t lid = kf->landmark_ids[i]; lid != 0) {
                                if (const auto lm = target_map.getLandmark(lid); lm && !lm->erased) {
                                    const double d = (kf->pose_cw * lm->position).norm();
                                    if (std::isfinite(d) && d > 1e-3) {
                                        depths.push_back(d);
                                        ++taken;
                                    }
                                }
                            }
                        }
                    }
                    if (!depths.empty()) {
                        const size_t mid = depths.size() / 2;
                        std::nth_element(depths.begin(), depths.begin() + mid, depths.end());
                        median_depth = std::max(0.25, depths[mid]);
                    }
                }
            }
            if (distinct_submaps.size() < 2 || kfs.size() < 2 || stop.stop_requested())
                return stats;

            struct CandPair {
                size_t a = 0;
                size_t b = 0;
                size_t cov = 0;
                double dist = 0.0;
                double view_cos = 1.0;
                float place_score = 0.0f;
                bool spatial_candidate = false;
            };
            std::vector<CandPair> raw_cands;
            std::unordered_map<uint64_t, size_t> seen_pairs;
            {
                std::lock_guard lock(target_map.mutex);
                for (size_t i = 0; i < kfs.size(); ++i) {
                    const auto& ka = kfs[i];
                    const bool ka_rig = target_camera.bodyIsDualFisheye(ka.kf->mono_camera_index);
                    for (size_t j = i + 1; j < kfs.size(); ++j) {
                        const auto& kb = kfs[j];
                        if (ka.submap_id == kb.submap_id)
                            continue;
                        const bool kb_rig = target_camera.bodyIsDualFisheye(kb.kf->mono_camera_index);
                        const bool pair_has_360 = ka_rig || kb_rig || (target_camera.isRig() && !target_camera.isHybrid());
                        const double pair_max_dist =
                            (pair_has_360 ? kRigMaxDistFactor : kMonoMaxDistFactor) * median_depth;
                        const double d = (ka.center - kb.center).norm();
                        if (!(d <= pair_max_dist))
                            continue;
                        const double view_cos =
                            pair_has_360 ? 1.0 : std::clamp(ka.z_dir.dot(kb.z_dir), -1.0, 1.0);
                        if (!pair_has_360 && view_cos < kMonoMinViewCos)
                            continue;
                        size_t cov = 0;
                        if (const auto cit = ka.kf->covisibility.find(kb.id); cit != ka.kf->covisibility.end())
                            cov = cit->second;
                        if (cov >= kMaxSpatialCov)
                            continue;
                        const uint64_t key = (uint64_t(i) << 32) | uint64_t(j);
                        if (seen_pairs.emplace(key, raw_cands.size()).second)
                            raw_cands.push_back({i, j, cov, d, view_cos, 0.0f, true});
                    }
                    // Pose-independent PlaceDB candidates catch drifted overlaps beyond max_dist
                    // and are verified under stricter inlier and reprojection thresholds below.
                    const auto hits = target_map.place_db.query(ka.kf->place_sig, 4, 0.14f);
                    for (const auto& h : hits) {
                        const auto it = id_to_idx.find(h.keyframe_id);
                        if (it == id_to_idx.end())
                            continue;
                        const size_t j = it->second;
                        if (kfs[j].submap_id == ka.submap_id)
                            continue;
                        const size_t a = std::min(i, j);
                        const size_t b = std::max(i, j);
                        size_t cov = 0;
                        if (const auto cit = kfs[a].kf->covisibility.find(kfs[b].id); cit != kfs[a].kf->covisibility.end())
                            cov = cit->second;
                        if (cov >= kMaxPlaceCov)
                            continue;
                        const uint64_t key = (uint64_t(a) << 32) | uint64_t(b);
                        const float safe_score = std::isfinite(h.score) ? std::max(0.0f, h.score) : 0.0f;
                        if (const auto sit = seen_pairs.find(key); sit != seen_pairs.end()) {
                            raw_cands[sit->second].place_score =
                                std::max(raw_cands[sit->second].place_score, safe_score);
                        } else {
                            const double dist = (kfs[a].center - kfs[b].center).norm();
                            if (!std::isfinite(dist))
                                continue;
                            const bool pair_has_360 =
                                target_camera.bodyIsDualFisheye(kfs[a].kf->mono_camera_index) ||
                                target_camera.bodyIsDualFisheye(kfs[b].kf->mono_camera_index) ||
                                (target_camera.isRig() && !target_camera.isHybrid());
                            const double raw_cos = kfs[a].z_dir.dot(kfs[b].z_dir);
                            const double view_cos =
                                pair_has_360 ? 1.0
                                             : (std::isfinite(raw_cos) ? std::clamp(raw_cos, -1.0, 1.0) : -1.0);
                            seen_pairs.emplace(key, raw_cands.size());
                            raw_cands.push_back({a, b, cov, dist, view_cos, safe_score, false});
                        }
                    }
                }
            }
            if (raw_cands.empty() || stop.stop_requested())
                return stats;

            // Prioritize visually confirmed PlaceDB pairs and tight same-heading overlaps (~<= 45 deg)
            // ahead of wide-angle (45-72.5 deg) zero-covisibility spatial pairs so non-overlapping
            // wide-angle pairs on 360-degree orbits cannot starve out real cross-clip overlaps.
            constexpr double kHighOverlapMinCos = 0.70;
            const bool is_rig = target_camera.isRig();
            const double inv_depth = 1.0 / std::max(0.25, median_depth);
            auto pair_priority_score = [is_rig, inv_depth](const CandPair& c) -> double {
                return (c.dist * inv_depth) +
                       (is_rig ? 0.0 : 2.5 * (1.0 - c.view_cos)) +
                       0.02 * double(c.cov) -
                       1.0 * double(c.place_score);
            };
            std::sort(raw_cands.begin(), raw_cands.end(), [&](const CandPair& x, const CandPair& y) {
                const bool x_high = (x.place_score > 0.0f) || is_rig || (x.view_cos >= kHighOverlapMinCos);
                const bool y_high = (y.place_score > 0.0f) || is_rig || (y.view_cos >= kHighOverlapMinCos);
                if (x_high != y_high)
                    return x_high > y_high;
                const bool x_low = x.cov < 10;
                const bool y_low = y.cov < 10;
                if (x_low != y_low)
                    return x_low > y_low;
                const double sx = pair_priority_score(x);
                const double sy = pair_priority_score(y);
                if (sx != sy)
                    return sx < sy;
                return std::tie(x.a, x.b) < std::tie(y.a, y.b);
            });
            std::vector<CandPair> chosen;
            chosen.reserve(std::min(max_pairs, raw_cands.size()));
            std::vector<size_t> per_kf_count(kfs.size(), 0);
            for (const auto& c : raw_cands) {
                if (chosen.size() >= max_pairs)
                    break;
                if (per_kf_count[c.a] >= kMaxPerKf || per_kf_count[c.b] >= kMaxPerKf)
                    continue;
                ++per_kf_count[c.a];
                ++per_kf_count[c.b];
                chosen.push_back(c);
            }
            if (chosen.empty())
                return stats;

            std::vector<DescriptorBatchItem> batch_items;
            std::unordered_map<size_t, uint32_t> idx_to_item;
            std::vector<DescriptorBatchPair> batch_pairs;
            batch_pairs.reserve(chosen.size());
            auto reg_kf = [&](const size_t kidx) -> uint32_t {
                if (const auto it = idx_to_item.find(kidx); it != idx_to_item.end())
                    return it->second;
                const uint32_t slot = uint32_t(batch_items.size());
                batch_items.push_back({kfs[kidx].kf->descriptors, uint32_t(kfs[kidx].kf->observations.size())});
                idx_to_item[kidx] = slot;
                return slot;
            };
            for (const auto& c : chosen) {
                // Pair order (b, a) matches verifySeamPair(target=a, sub=b, raw_matches=(sub_i, tgt_i)).
                const uint32_t ib = reg_kf(c.b);
                const uint32_t ia = reg_kf(c.a);
                batch_pairs.push_back({ib, ia});
            }

            SiftMatchConfig mcfg;
            mcfg.max_ratio = 0.80f;
            mcfg.max_distance = 0.72f;
            mcfg.cross_check = true;
            mcfg.min_num_matches = kMinDirectInliers;
            const auto matches = matchSiftGpuBatch(batch_items, batch_pairs, mcfg);
            stats.pairs_matched = chosen.size();
            if (stop.stop_requested())
                return stats;

            std::lock_guard lock(target_map.mutex);
            struct VerifiedCorr {
                uint32_t obs_b = 0;
                uint32_t obs_a = 0;
                uint32_t lm_b = 0; // Landmark ID on kfb verified in Phase 1 (0 = unmapped)
                uint32_t lm_a = 0; // Landmark ID on kfa verified in Phase 1 (0 = unmapped)
            };
            struct VerifiedPair {
                size_t ci = 0;
                uint32_t submap_a = 0;
                uint32_t submap_b = 0;
                std::shared_ptr<engine::Keyframe> kfa;
                std::shared_ptr<engine::Keyframe> kfb;
                engine::Sim3 S_ab;
                bool poses_tight = false;
                size_t inlier_count = 0;
                std::vector<VerifiedCorr> matched_obs;
            };
            std::vector<VerifiedPair> verified_pairs;
            verified_pairs.reserve(chosen.size());

            // Verify transformed 3D and relative-depth consistency for mapped-to-mapped landmark
            // correspondences so near-pure-rotation / small-baseline pairs cannot fuse landmarks
            // whose independent depths disagree (even when 2D reprojection error is near zero).
            auto mapped_landmarks_depth_consistent =
                [&](const Eigen::Vector3d& p_ref,
                    const Eigen::Vector3d& p_other_in_ref,
                    const Eigen::Vector3d& cam_ref_center,
                    const Eigen::Vector3d& cam_est_center,
                    const Eigen::Vector3d& p_est_ref,
                    const Eigen::Vector3d& p_est_other) -> bool {
                const Eigen::Vector3d v_ref = p_ref - cam_ref_center;
                const Eigen::Vector3d v_other = p_other_in_ref - cam_ref_center;
                const double d_ref_in_ref = v_ref.norm();
                const double d_other_in_ref = v_other.norm();
                const double d_ref_in_est = p_est_ref.norm();
                const double d_other_in_est = p_est_other.norm();
                if (!std::isfinite(d_ref_in_ref) || !std::isfinite(d_other_in_ref) ||
                    !std::isfinite(d_ref_in_est) || !std::isfinite(d_other_in_est) ||
                    d_ref_in_ref <= 1e-3 || d_other_in_ref <= 1e-3 ||
                    d_ref_in_est <= 1e-3 || d_other_in_est <= 1e-3) {
                    return false;
                }
                const Eigen::Vector3d v_est = p_ref - cam_est_center;
                const double d_est_vec = v_est.norm();
                if (!std::isfinite(d_est_vec) || d_est_vec <= 1e-3)
                    return false;
                const double cos_par = std::clamp((v_ref / d_ref_in_ref).dot(v_est / d_est_vec), -1.0, 1.0);
                // < 3 deg parallax => near-pure-rotation / tiny baseline where 2D error is depth-blind.
                const bool low_parallax = cos_par > 0.9986295;
                const double min_ratio = low_parallax ? 0.87 : kMinSnapScale;
                const double max_ratio = low_parallax ? 1.15 : kMaxSnapScale;
                const double max_rel_3d = low_parallax ? 0.15 : 0.25;
                const double ratio_ref = d_other_in_ref / d_ref_in_ref;
                const double ratio_est = d_other_in_est / d_ref_in_est;
                if (!(ratio_ref >= min_ratio && ratio_ref <= max_ratio) ||
                    !(ratio_est >= min_ratio && ratio_est <= max_ratio)) {
                    return false;
                }
                const double dist_3d = (p_ref - p_other_in_ref).norm();
                const double mean_d = 0.5 * (d_ref_in_ref + d_other_in_ref);
                return std::isfinite(dist_3d) && (dist_3d <= max_rel_3d * mean_d);
            };

            // Phase 1: Geometrically verify every candidate before mutating any landmarks.
            for (size_t ci = 0; ci < chosen.size() && ci < matches.size(); ++ci) {
                if (stop.stop_requested())
                    return stats;
                const auto& raw = matches[ci];
                if (raw.size() < kMinDirectInliers)
                    continue;
                const auto& cand = chosen[ci];
                const auto& kfa = kfs[cand.a].kf;
                const auto& kfb = kfs[cand.b].kf;
                if (!kfa || !kfb || kfa->erased || kfb->erased)
                    continue;

                SubmapMergeOptions vopts = options;
                vopts.min_inliers = cand.spatial_candidate
                                        ? std::max<size_t>(12, options.min_inliers)
                                        : std::max<size_t>(kMinPlaceOnlyInliers, options.min_inliers);

                bool pair_verified = false;
                VerifiedPair vp;
                vp.ci = ci;
                vp.submap_a = kfs[cand.a].submap_id;
                vp.submap_b = kfs[cand.b].submap_id;
                vp.kfa = kfa;
                vp.kfb = kfb;

                if (raw.size() >= vopts.min_inliers) {
                    auto seam = verifySeamPair(target_camera, target_camera, *kfa, *kfb,
                                               target_map, target_map, raw, vopts);
                    if (seam.valid &&
                        (cand.spatial_candidate || seam.median_err_px <= kMaxPlaceOnlyMedianErrPx)) {
                        const double rot_deg =
                            Eigen::AngleAxisd(seam.S_target_from_sub.R).angle() * kRadToDeg;
                        const double s_val = seam.S_target_from_sub.s;
                        const double disp =
                            (seam.S_target_from_sub * kfb->pose_cw.center() - kfb->pose_cw.center()).norm();
                        if (std::isfinite(rot_deg) && rot_deg <= kMaxSnapRotDeg &&
                            std::isfinite(s_val) && s_val >= kMinSnapScale && s_val <= kMaxSnapScale &&
                            std::isfinite(disp) && disp <= kMaxSnapDispFactor * median_depth) {
                            pair_verified = true;
                            vp.S_ab = seam.S_target_from_sub;
                            vp.poses_tight = rot_deg <= kTightRotDeg &&
                                             std::abs(std::log(s_val)) <= std::log(kTightScaleRatio) &&
                                             disp <= kTightDispFactor * median_depth;
                            vp.inlier_count = seam.inliers;
                            vp.matched_obs.reserve(seam.matched_obs.size());
                            for (const auto& [obs_b, obs_a] : seam.matched_obs) {
                                if (obs_a < kfa->landmark_ids.size() && obs_b < kfb->landmark_ids.size()) {
                                    vp.matched_obs.push_back(
                                        {obs_b, obs_a, kfb->landmark_ids[obs_b], kfa->landmark_ids[obs_a]});
                                }
                            }
                        }
                    }
                }

                if (!pair_verified) {
                    const size_t min_dir = cand.spatial_candidate ? kMinDirectInliers : kMinPlaceOnlyInliers;
                    std::vector<VerifiedCorr> direct_inliers;
                    const Eigen::Vector3d ca = kfa->pose_cw.center();
                    const Eigen::Vector3d cb = kfb->pose_cw.center();
                    for (const auto& [ib, ia] : raw) {
                        if (ia < 0 || ib < 0 ||
                            size_t(ia) >= kfa->landmark_ids.size() ||
                            size_t(ib) >= kfb->landmark_ids.size())
                            continue;
                        const uint32_t lm_a = kfa->landmark_ids[size_t(ia)];
                        const uint32_t lm_b = kfb->landmark_ids[size_t(ib)];
                        // Skip unmapped pairs and already-shared landmarks so pre-existing
                        // covisibility cannot trivially re-verify a pair.
                        if ((lm_a == 0 && lm_b == 0) || lm_a == lm_b)
                            continue;
                        const auto& oa = kfa->observations[size_t(ia)];
                        const auto& ob = kfb->observations[size_t(ib)];
                        const unsigned sa = target_camera.isRig() ? unsigned(oa.sensor) : unsigned(kfa->mono_camera_index);
                        const unsigned sb = target_camera.isRig() ? unsigned(ob.sensor) : unsigned(kfb->mono_camera_index);
                        bool ok = true;
                        std::shared_ptr<engine::Landmark> ptr_a, ptr_b;
                        if (lm_a != 0) {
                            ptr_a = target_map.getLandmark(lm_a);
                            Eigen::Vector2d uv_b;
                            ok = ok && ptr_a && !ptr_a->erased && ptr_a->position.allFinite() &&
                                 target_camera.projectRig(sb, kfb->pose_cw * ptr_a->position, uv_b, true) &&
                                 (uv_b - ob.pixel).squaredNorm() <= kMaxDirectReprojSq;
                        }
                        if (ok && lm_b != 0) {
                            ptr_b = target_map.getLandmark(lm_b);
                            Eigen::Vector2d uv_a;
                            ok = ok && ptr_b && !ptr_b->erased && ptr_b->position.allFinite() &&
                                 target_camera.projectRig(sa, kfa->pose_cw * ptr_b->position, uv_a, true) &&
                                 (uv_a - oa.pixel).squaredNorm() <= kMaxDirectReprojSq;
                        }
                        if (ok && ptr_a && ptr_b) {
                            ok = mapped_landmarks_depth_consistent(
                                ptr_a->position, ptr_b->position, ca, cb,
                                kfb->pose_cw * ptr_a->position, kfb->pose_cw * ptr_b->position);
                        }
                        if (ok)
                            direct_inliers.push_back({uint32_t(ib), uint32_t(ia), lm_b, lm_a});
                    }
                    if (direct_inliers.size() >= min_dir) {
                        pair_verified = true;
                        vp.S_ab = engine::Sim3{};
                        vp.poses_tight = true;
                        vp.inlier_count = direct_inliers.size();
                        vp.matched_obs = std::move(direct_inliers);
                    }
                }

                // 2D-3D PnP fallback: rescues wide-baseline or translated cross-clip pairs where
                // one submap has 3D foreground landmarks that the other observes in 2D, even if
                // fewer than min_inliers mutual 3D-3D matches exist or foreground error exceeds 4.5px.
                if (!pair_verified) {
                    const size_t min_pnp = cand.spatial_candidate
                                               ? std::max<size_t>(14, options.min_inliers)
                                               : std::max<size_t>(kMinPlaceOnlyInliers, options.min_inliers);
                    if (raw.size() >= min_pnp) {
                        struct PnpCand {
                            engine::PnpObservation obs;
                            uint32_t obs_b = 0;
                            uint32_t obs_a = 0;
                            uint32_t lm_b = 0;
                            uint32_t lm_a = 0;
                        };
                        std::vector<PnpCand> a_to_b, b_to_a;
                        std::unordered_set<uint32_t> seen_a, seen_b;
                        a_to_b.reserve(raw.size());
                        b_to_a.reserve(raw.size());
                        for (const auto& [ib, ia] : raw) {
                            if (ia < 0 || ib < 0 ||
                                size_t(ia) >= kfa->landmark_ids.size() ||
                                size_t(ib) >= kfb->landmark_ids.size() ||
                                size_t(ia) >= kfa->observations.size() ||
                                size_t(ib) >= kfb->observations.size())
                                continue;
                            const uint32_t lm_a = kfa->landmark_ids[size_t(ia)];
                            const uint32_t lm_b = kfb->landmark_ids[size_t(ib)];
                            if (lm_a == lm_b)
                                continue;
                            const auto& oa = kfa->observations[size_t(ia)];
                            const auto& ob = kfb->observations[size_t(ib)];
                            const unsigned sa = target_camera.isRig() ? unsigned(oa.sensor) : unsigned(kfa->mono_camera_index);
                            const unsigned sb = target_camera.isRig() ? unsigned(ob.sensor) : unsigned(kfb->mono_camera_index);
                            if (lm_a != 0 && ob.rig_dir.allFinite() && seen_a.insert(lm_a).second) {
                                if (const auto lm = target_map.getLandmark(lm_a);
                                    lm && !lm->erased && lm->position.allFinite()) {
                                    a_to_b.push_back(
                                        {{lm->position, ob.rig_dir, ob.pixel, sb, ib}, uint32_t(ib), uint32_t(ia), lm_b, lm_a});
                                }
                            }
                            if (lm_b != 0 && oa.rig_dir.allFinite() && seen_b.insert(lm_b).second) {
                                if (const auto lm = target_map.getLandmark(lm_b);
                                    lm && !lm->erased && lm->position.allFinite()) {
                                    b_to_a.push_back(
                                        {{lm->position, oa.rig_dir, oa.pixel, sa, ia}, uint32_t(ib), uint32_t(ia), lm_b, lm_a});
                                }
                            }
                        }

                        struct PnpDirectionResult {
                            bool valid = false;
                            engine::Sim3 S_ab;
                            bool poses_tight = false;
                            double med_err = 1e9;
                            std::vector<VerifiedCorr> inliers;
                        };

                        auto try_pnp_direction = [&](const std::vector<PnpCand>& chosen_pnp,
                                                     const bool use_a_to_b) -> PnpDirectionResult {
                            PnpDirectionResult res;
                            if (chosen_pnp.size() < min_pnp)
                                return res;
                            std::vector<engine::PnpObservation> pnp_obs;
                            pnp_obs.reserve(chosen_pnp.size());
                            for (const auto& pc : chosen_pnp)
                                pnp_obs.push_back(pc.obs);
                            const uint64_t pnp_seed =
                                (use_a_to_b ? 0x454E5249434850ULL : 0x524556504E5045ULL) ^
                                (uint64_t(kfa->id) << 32) ^ uint64_t(kfb->id);
                            const auto pnp = engine::solvePnpRansac(
                                target_camera, pnp_obs, options.reprojection_threshold_px, 250, pnp_seed);
                            if (!pnp.success || pnp.inlier_count < min_pnp || !pnp.pose_cw.finite())
                                return res;
                            const engine::SE3 polished = polishPnpPoseReprojection(
                                target_camera, pnp_obs, pnp.pose_cw, options.reprojection_threshold_px);
                            if (!polished.finite())
                                return res;
                            const engine::SE3 T_ab = use_a_to_b
                                                         ? (polished.inverse() * kfb->pose_cw)
                                                         : (kfa->pose_cw.inverse() * polished);
                            engine::Sim3 S_ab;
                            S_ab.s = 1.0;
                            S_ab.R = T_ab.R;
                            S_ab.t = T_ab.t;
                            if (!S_ab.finite())
                                return res;
                            const double rot_deg = Eigen::AngleAxisd(S_ab.R).angle() * kRadToDeg;
                            const auto& estimated_kf = use_a_to_b ? *kfb : *kfa;
                            const double disp = (polished.center() - estimated_kf.pose_cw.center()).norm();
                            if (!std::isfinite(rot_deg) || rot_deg > kMaxSnapRotDeg ||
                                !std::isfinite(disp) || disp > kMaxSnapDispFactor * median_depth) {
                                return res;
                            }

                            const engine::Sim3 S_ba = S_ab.inverse();
                            if (!S_ba.finite())
                                return res;
                            const auto& other_kf = use_a_to_b ? *kfa : *kfb;
                            const Eigen::Vector3d cam_ref_center = other_kf.pose_cw.center();
                            const Eigen::Vector3d cam_est_center = polished.center();
                            const double thresh_sq =
                                options.reprojection_threshold_px * options.reprojection_threshold_px;
                            std::vector<VerifiedCorr> pnp_inliers;
                            std::vector<double> pnp_errs;
                            pnp_inliers.reserve(chosen_pnp.size());
                            pnp_errs.reserve(chosen_pnp.size());
                            size_t mapped_depth_accepted = 0;
                            size_t mapped_depth_rejected = 0;
                            for (const auto& pc : chosen_pnp) {
                                const Eigen::Vector3d p_est_ref = polished * pc.obs.world;
                                Eigen::Vector2d uv_fwd;
                                if (!target_camera.projectRig(pc.obs.sensor, p_est_ref, uv_fwd, true))
                                    continue;
                                const double e_fwd_sq = (uv_fwd - pc.obs.pixel).squaredNorm();
                                if (!(e_fwd_sq <= thresh_sq))
                                    continue;

                                // If the matched counterpart is also mapped to a 3D landmark, verify
                                // BOTH reverse reprojection AND transformed 3D / relative-depth
                                // consistency under S_ab / S_ba so Phase 2 never fuses scale- or
                                // depth-incompatible landmarks; keep one-sided rescue when unmapped.
                                const uint32_t other_lm_id = use_a_to_b ? pc.lm_b : pc.lm_a;
                                double pair_err = std::sqrt(e_fwd_sq);
                                if (other_lm_id != 0) {
                                    const auto other_lm = target_map.getLandmark(other_lm_id);
                                    if (!other_lm || other_lm->erased || !other_lm->position.allFinite())
                                        continue;
                                    const uint32_t other_obs_idx = use_a_to_b ? pc.obs_a : pc.obs_b;
                                    const auto& other_obs = other_kf.observations[other_obs_idx];
                                    const unsigned other_sensor =
                                        target_camera.isRig() ? unsigned(other_obs.sensor)
                                                              : unsigned(other_kf.mono_camera_index);
                                    const Eigen::Vector3d p_other_world =
                                        use_a_to_b ? (S_ab * other_lm->position) : (S_ba * other_lm->position);
                                    Eigen::Vector2d uv_rev;
                                    if (!target_camera.projectRig(other_sensor, other_kf.pose_cw * p_other_world, uv_rev, true))
                                        continue;
                                    const double e_rev_sq = (uv_rev - other_obs.pixel).squaredNorm();
                                    if (!(e_rev_sq <= thresh_sq))
                                        continue;
                                    if (!mapped_landmarks_depth_consistent(
                                            pc.obs.world, p_other_world, cam_ref_center, cam_est_center,
                                            p_est_ref, estimated_kf.pose_cw * other_lm->position)) {
                                        ++mapped_depth_rejected;
                                        continue;
                                    }
                                    ++mapped_depth_accepted;
                                    pair_err = 0.5 * (pair_err + std::sqrt(e_rev_sq));
                                }

                                pnp_inliers.push_back({pc.obs_b, pc.obs_a, pc.lm_b, pc.lm_a});
                                pnp_errs.push_back(pair_err);
                            }
                            if (mapped_depth_rejected >= 6 && mapped_depth_rejected > mapped_depth_accepted)
                                return res;
                            if (pnp_inliers.size() < min_pnp)
                                return res;
                            std::sort(pnp_errs.begin(), pnp_errs.end());
                            const double med_err = pnp_errs[pnp_errs.size() / 2];
                            if (!cand.spatial_candidate && !(med_err <= kMaxPlaceOnlyMedianErrPx))
                                return res;

                            res.valid = true;
                            res.S_ab = S_ab;
                            res.poses_tight = rot_deg <= kTightRotDeg &&
                                              disp <= kTightDispFactor * median_depth;
                            res.med_err = med_err;
                            res.inliers = std::move(pnp_inliers);
                            return res;
                        };

                        if (kfa->pose_cw.finite() && kfb->pose_cw.finite()) {
                            PnpDirectionResult best_pnp;
                            for (const bool dir_a_to_b : {a_to_b.size() >= b_to_a.size(), !(a_to_b.size() >= b_to_a.size())}) {
                                const auto& cand_vec = dir_a_to_b ? a_to_b : b_to_a;
                                auto cur = try_pnp_direction(cand_vec, dir_a_to_b);
                                if (cur.valid &&
                                    (!best_pnp.valid ||
                                     cur.inliers.size() > best_pnp.inliers.size() ||
                                     (cur.inliers.size() == best_pnp.inliers.size() && cur.med_err < best_pnp.med_err))) {
                                    best_pnp = std::move(cur);
                                }
                            }
                            if (best_pnp.valid) {
                                pair_verified = true;
                                vp.S_ab = best_pnp.S_ab;
                                vp.poses_tight = best_pnp.poses_tight;
                                vp.inlier_count = best_pnp.inliers.size();
                                vp.matched_obs = std::move(best_pnp.inliers);
                            }
                        }
                    }
                }

                if (pair_verified)
                    verified_pairs.push_back(std::move(vp));
            }

            // Phase 2: Gate large-drift snaps on strong inlier count or multi-pair submap agreement,
            // then commit landmark fusion, one-sided attachment, and strict 2D-2D triangulation.
            std::unordered_set<uint32_t> touched_kfs;
            std::unordered_set<uint32_t> modified_lms;

            auto fuse_pair_obs = [&](const std::shared_ptr<engine::Keyframe>& kfa,
                                     const std::shared_ptr<engine::Keyframe>& kfb,
                                     const VerifiedCorr& corr) {
                if (corr.obs_a >= kfa->landmark_ids.size() || corr.obs_b >= kfb->landmark_ids.size())
                    return;
                const uint32_t lm_a = kfa->landmark_ids[corr.obs_a];
                const uint32_t lm_b = kfb->landmark_ids[corr.obs_b];
                if (lm_a == lm_b)
                    return;
                // Skip if landmark ownership changed since Phase 1 verification so an earlier
                // Phase 2 attachment cannot silently upgrade a one-sided unmapped observation
                // into an unverified replaceLandmark() merge.
                if (lm_a != corr.lm_a || lm_b != corr.lm_b)
                    return;
                if (lm_a != 0 && lm_b != 0) {
                    if (target_map.getLandmark(lm_a) && target_map.getLandmark(lm_b)) {
                        target_map.replaceLandmark(lm_b, lm_a);
                        ++stats.landmarks_fused;
                    }
                } else if (lm_a != 0 && lm_b == 0) {
                    if (addObservationIfNotDuplicate(target_map, target_camera, *kfb, corr.obs_b, lm_a)) {
                        modified_lms.insert(lm_a);
                        ++stats.landmarks_fused;
                    }
                } else if (lm_b != 0 && lm_a == 0) {
                    if (addObservationIfNotDuplicate(target_map, target_camera, *kfa, corr.obs_a, lm_b)) {
                        modified_lms.insert(lm_b);
                        ++stats.landmarks_fused;
                    }
                }
            };

            auto canonical_sub_pair = [](uint32_t sa, uint32_t sb) -> uint64_t {
                return (uint64_t(std::min(sa, sb)) << 32) | uint64_t(std::max(sa, sb));
            };

            for (size_t vi = 0; vi < verified_pairs.size(); ++vi) {
                const auto& vp = verified_pairs[vi];
                if (!vp.poses_tight && vp.inlier_count < kLargeDriftSinglePairInliers) {
                    const uint64_t pair_key = canonical_sub_pair(vp.submap_a, vp.submap_b);
                    bool supported = false;
                    for (size_t vj = 0; vj < verified_pairs.size(); ++vj) {
                        if (vj == vi)
                            continue;
                        const auto& other = verified_pairs[vj];
                        if (canonical_sub_pair(other.submap_a, other.submap_b) != pair_key)
                            continue;
                        if (other.kfa->id == vp.kfa->id || other.kfb->id == vp.kfb->id)
                            continue;
                        if (!other.poses_tight && other.inlier_count < kLargeDriftSinglePairInliers)
                            continue;
                        const engine::Sim3 S_other_ab =
                            (other.submap_a == vp.submap_a) ? other.S_ab : other.S_ab.inverse();
                        const double d_rot =
                            Eigen::AngleAxisd(vp.S_ab.R * S_other_ab.R.transpose()).angle() * kRadToDeg;
                        const double s_ratio =
                            vp.S_ab.s / std::max(1e-6, S_other_ab.s);
                        const double d_center_b =
                            (vp.S_ab * vp.kfb->pose_cw.center() - S_other_ab * vp.kfb->pose_cw.center()).norm();
                        const double d_center_a =
                            (vp.S_ab.inverse() * vp.kfa->pose_cw.center() -
                             S_other_ab.inverse() * vp.kfa->pose_cw.center())
                                .norm();
                        const double d_center = std::max(d_center_a, d_center_b);
                        if (std::isfinite(d_rot) && d_rot <= kConsistencyRotDeg &&
                            std::isfinite(s_ratio) &&
                            std::abs(std::log(s_ratio)) <= std::log(kConsistencyScaleRatio) &&
                            std::isfinite(d_center) && d_center <= kConsistencyDispFactor * median_depth) {
                            supported = true;
                            break;
                        }
                    }
                    if (!supported)
                        continue;
                }

                const auto& kfa = vp.kfa;
                const auto& kfb = vp.kfb;
                for (const auto& corr : vp.matched_obs)
                    fuse_pair_obs(kfa, kfb, corr);

                ++stats.pairs_verified;
                kfa->loop_edges.insert(kfb->id);
                kfb->loop_edges.insert(kfa->id);
                touched_kfs.insert(kfa->id);
                touched_kfs.insert(kfb->id);

                const auto& raw = matches[vp.ci];
                const engine::Sim3 S_ba = vp.S_ab.inverse();
                const bool can_triangulate =
                    allow_triangulate && vp.poses_tight && vp.inlier_count >= kMinTriangulatePairInliers;
                for (const auto& [ib, ia] : raw) {
                    if (ia < 0 || ib < 0 ||
                        size_t(ia) >= kfa->landmark_ids.size() ||
                        size_t(ib) >= kfb->landmark_ids.size())
                        continue;
                    const uint32_t lm_a = kfa->landmark_ids[size_t(ia)];
                    const uint32_t lm_b = kfb->landmark_ids[size_t(ib)];
                    const auto& oa = kfa->observations[size_t(ia)];
                    const auto& ob = kfb->observations[size_t(ib)];
                    const unsigned sa = target_camera.isRig() ? unsigned(oa.sensor) : unsigned(kfa->mono_camera_index);
                    const unsigned sb = target_camera.isRig() ? unsigned(ob.sensor) : unsigned(kfb->mono_camera_index);
                    if (lm_a != 0 && lm_b == 0) {
                        const auto lm = target_map.getLandmark(lm_a);
                        Eigen::Vector2d uv_b;
                        if (lm && !lm->erased &&
                            target_camera.projectRig(sb, kfb->pose_cw * (S_ba * lm->position), uv_b, true) &&
                            (uv_b - ob.pixel).squaredNorm() <= kMaxAttachReprojSq) {
                            if (addObservationIfNotDuplicate(target_map, target_camera, *kfb, uint32_t(ib), lm_a)) {
                                modified_lms.insert(lm_a);
                                ++stats.landmarks_fused;
                            }
                        }
                    } else if (lm_b != 0 && lm_a == 0) {
                        const auto lm = target_map.getLandmark(lm_b);
                        Eigen::Vector2d uv_a;
                        if (lm && !lm->erased &&
                            target_camera.projectRig(sa, kfa->pose_cw * (vp.S_ab * lm->position), uv_a, true) &&
                            (uv_a - oa.pixel).squaredNorm() <= kMaxAttachReprojSq) {
                            if (addObservationIfNotDuplicate(target_map, target_camera, *kfa, uint32_t(ia), lm_b)) {
                                modified_lms.insert(lm_b);
                                ++stats.landmarks_fused;
                            }
                        }
                    } else if (can_triangulate && lm_a == 0 && lm_b == 0) {
                        if (dotUint8x128(kfa->descRow(size_t(ia)), kfb->descRow(size_t(ib))) < kFuseMatchDot)
                            continue;
                        const auto tri = engine::triangulateRigObservations(
                            kfa->pose_cw, oa.rig_origin, oa.rig_dir,
                            kfb->pose_cw, ob.rig_origin, ob.rig_dir);
                        if (!tri.valid || !tri.position.allFinite() ||
                            tri.depth1 > kMaxTriangulateDepthFactor * median_depth ||
                            tri.depth2 > kMaxTriangulateDepthFactor * median_depth)
                            continue;
                        const double p_deg = std::acos(std::clamp(tri.cos_parallax, -1.0, 1.0)) * kRadToDeg;
                        if (p_deg < kMinTriangulateParallaxDeg || p_deg > kMaxTriangulateParallaxDeg)
                            continue;
                        const Eigen::Vector3d p_ca = kfa->pose_cw * tri.position;
                        const Eigen::Vector3d p_cb = kfb->pose_cw * tri.position;
                        Eigen::Vector2d uv_a, uv_b;
                        if (!target_camera.projectRig(sa, p_ca, uv_a, true) ||
                            !target_camera.projectRig(sb, p_cb, uv_b, true))
                            continue;
                        if ((uv_a - oa.pixel).squaredNorm() > kMaxTriangulateReprojSq ||
                            (uv_b - ob.pixel).squaredNorm() > kMaxTriangulateReprojSq)
                            continue;
                        auto lm = target_map.createLandmark(tri.position, kfa->id, oa.color);
                        target_map.addObservation(kfa->id, uint32_t(ia), lm->id);
                        target_map.addObservation(kfb->id, uint32_t(ib), lm->id);
                        target_map.updateLandmarkGeometry(*lm);
                        ++stats.landmarks_created;
                    }
                }
            }

            for (const uint32_t lid : modified_lms) {
                if (const auto lm = target_map.getLandmark(lid); lm && !lm->erased)
                    target_map.updateLandmarkGeometry(*lm);
            }
            for (const uint32_t kid : touched_kfs)
                target_map.updateCovisibility(kid);
            if (stats.landmarks_fused > 0 || stats.landmarks_created > 0)
                target_map.bumpGeometryVersion();
            return stats;
        }

        struct LivePreviewFrameMeta {
            double timestamp = 0.0;
            int display_rotation = 0;
            uint64_t source_frame = 0;
            size_t feature_count = 0;
            std::vector<engine::Observation> observations;
            std::vector<uint32_t> landmark_ids;
        };

        void stripPreviewCameraSample(CameraSample& c) {
            c.source_video_path.clear();
            c.source_image_path.clear();
            c.source_mask_path.clear();
            c.image_path.clear();
            c.depth_image_path.clear();
            c.depth_fusion_image_path.clear();
            c.image_rgb = {};
            c.physical_rgb = {};
            c.native_valid_mask = {};
            c.depth_valid_mask = {};
            c.depth_anchors = {};
            c.capture_masks.reset();
            c.depth_observations.reset();
            c.projected_depth_anchors.reset();
        }

        void decimateTrajectoryForPreview(std::vector<CameraSample>& traj, const size_t max_poses) {
            if (traj.size() > max_poses && max_poses >= 2) {
                const size_t n = traj.size();
                std::vector<CameraSample> kept;
                kept.reserve(max_poses);
                const double step = double(n - 1) / double(max_poses - 1);
                size_t last_idx = SIZE_MAX;
                for (size_t k = 0; k < max_poses; ++k) {
                    const size_t idx = (k + 1 == max_poses)
                                           ? (n - 1)
                                           : std::min(n - 1, static_cast<size_t>(std::llround(double(k) * step)));
                    if (idx == last_idx)
                        continue;
                    bool had_break = false;
                    if (last_idx != SIZE_MAX) {
                        for (size_t j = last_idx + 1; j <= idx; ++j)
                            had_break = had_break || traj[j].starts_segment;
                    }
                    auto sample = std::move(traj[idx]);
                    if (had_break)
                        sample.starts_segment = true;
                    kept.push_back(std::move(sample));
                    last_idx = idx;
                }
                traj = std::move(kept);
            } else if (max_poses == 0) {
                traj.clear();
            }
            for (auto& c : traj)
                stripPreviewCameraSample(c);
            traj.shrink_to_fit();
        }

        void decimateCamerasForPreview(std::vector<CameraSample>& cams, const size_t max_cams) {
            if (cams.size() > max_cams) {
                if (max_cams == 0) {
                    cams.clear();
                } else {
                    std::optional<CameraSample> live_cam;
                    std::vector<CameraSample> kfs;
                    kfs.reserve(cams.size());
                    for (auto& c : cams) {
                        if (c.id == UINT32_MAX || c.id == UINT32_MAX - 1)
                            live_cam = std::move(c);
                        else
                            kfs.push_back(std::move(c));
                    }
                    const size_t kf_budget = live_cam ? (max_cams > 1 ? max_cams - 1 : 0) : max_cams;
                    std::vector<CameraSample> kept;
                    kept.reserve(max_cams);
                    if (kf_budget > 0 && !kfs.empty()) {
                        if (kfs.size() <= kf_budget) {
                            kept = std::move(kfs);
                        } else if (kf_budget == 1) {
                            kept.push_back(std::move(kfs.back()));
                        } else {
                            const double step = double(kfs.size() - 1) / double(kf_budget - 1);
                            size_t last_idx = SIZE_MAX;
                            for (size_t k = 0; k < kf_budget; ++k) {
                                const size_t idx = (k + 1 == kf_budget)
                                                       ? (kfs.size() - 1)
                                                       : std::min(kfs.size() - 1,
                                                                  static_cast<size_t>(std::llround(double(k) * step)));
                                if (idx == last_idx)
                                    continue;
                                kept.push_back(std::move(kfs[idx]));
                                last_idx = idx;
                            }
                        }
                    }
                    if (live_cam)
                        kept.push_back(std::move(*live_cam));
                    cams = std::move(kept);
                }
            }
            for (auto& c : cams)
                stripPreviewCameraSample(c);
            cams.shrink_to_fit();
        }

        void decimatePointsForPreview(Snapshot& snap, const size_t max_points) {
            if (max_points == 0) {
                snap.points = core::Tensor::empty({0, 3}, core::Device::CPU);
                snap.colors = core::Tensor::empty({0, 3}, core::Device::CPU);
                snap.map_points = 0;
                return;
            }
            if (snap.map_points > max_points && snap.points.is_valid() && snap.colors.is_valid() &&
                snap.points.device() == core::Device::CPU && snap.colors.device() == core::Device::CPU) {
                const size_t stride = (snap.map_points + max_points - 1) / max_points;
                const size_t kept = (snap.map_points + stride - 1) / stride;
                auto p_sub = core::Tensor::empty({kept, 3}, core::Device::CPU);
                auto c_sub = core::Tensor::empty({kept, 3}, core::Device::CPU);
                const float* sp = snap.points.ptr<float>();
                const float* sc = snap.colors.ptr<float>();
                float* dp = p_sub.ptr<float>();
                float* dc = c_sub.ptr<float>();
                size_t w = 0;
                for (size_t i = 0; i < snap.map_points && w < kept; i += stride, ++w) {
                    dp[3 * w + 0] = sp[3 * i + 0];
                    dp[3 * w + 1] = sp[3 * i + 1];
                    dp[3 * w + 2] = sp[3 * i + 2];
                    dc[3 * w + 0] = sc[3 * i + 0];
                    dc[3 * w + 1] = sc[3 * i + 1];
                    dc[3 * w + 2] = sc[3 * i + 2];
                }
                snap.points = std::move(p_sub);
                snap.colors = std::move(c_sub);
                snap.map_points = w;
            }
        }

        Snapshot buildWorkerLiveSnapshot(
            const engine::SlamEngine& eng,
            const VideoChunkPlan& chunk,
            const core::Tensor& thumb_rgb,
            const LivePreviewFrameMeta& fmeta,
            const engine::TrackingMetrics& tm,
            const std::map<double, core::Tensor>& local_ref_thumbs,
            const Options& options,
            const size_t local_frames,
            const size_t local_tracked,
            const size_t sky_rejected,
            const float sky_fraction,
            size_t& out_keyframes,
            size_t& out_orphan_submaps,
            const double chunk_duration_s = 0.0,
            const bool has_last_valid_pose = false,
            const engine::SE3& last_valid_pose_cw = {}) {
            Snapshot snap;
            const auto& map = eng.map();
            const auto& cam = eng.camera();
            const Calibration cal0 = cam.monoCalibration(0);
            const double chunk_time_origin_s = chunk.global_offset_s + chunk.local_start_s;
            snap.image_width = cal0.width;
            snap.image_height = cal0.height;
            snap.fx = cal0.fx;
            snap.fy = cal0.fy;
            snap.cx = cal0.cx;
            snap.cy = cal0.cy;
            snap.fisheye = cal0.model == Calibration::Model::Fisheye;
            snap.radial_distortion = cal0.k;
            snap.tangential_distortion = {cal0.p1, cal0.p2};
            snap.centered_principal_point = cal0.centered_principal_point;
            snap.lens_count = 1;
            snap.display_rotation = fmeta.display_rotation;
            snap.source_video_path = chunk.path;
            snap.active_video_index = static_cast<uint32_t>(chunk.clip_index);
            snap.timestamp = std::max(0.0, fmeta.timestamp - chunk_time_origin_s);
            snap.duration = std::max(0.0, chunk_duration_s);
            snap.frames = local_frames;
            snap.tracked_frames = local_tracked;
            snap.features = fmeta.feature_count;
            snap.inliers = tm.inliers;
            snap.rmse = tm.rmse_px;
            snap.reprojection_median_px = tm.rmse_px;
            snap.image_rmse = tm.rmse_px;
            snap.sky_masked_keypoints = sky_rejected;
            snap.sky_fraction = sky_fraction;
            snap.loop_detection_enabled = true;
            snap.loop_closures = eng.loopClosures();
            for (const auto& r : eng.loopReceipts()) {
                if (r.applied) {
                    const double t0 = std::max(0.0, std::min(r.candidate_timestamp, r.current_timestamp) - chunk_time_origin_s);
                    const double t1 = std::max(0.0, std::max(r.candidate_timestamp, r.current_timestamp) - chunk_time_origin_s);
                    snap.loop_arcs.emplace_back(t0, t1);
                }
            }
            snap.state = tm.status == engine::TrackingStatus::Tracking ? "Tracking"
                         : tm.status == engine::TrackingStatus::Lost   ? "Lost"
                                                                       : "Initializing";

            std::vector<float> pts, cols, nrms, pars;
            std::vector<int32_t> tracks;
            std::unordered_set<uint32_t> spanning_roots;
            {
                std::lock_guard lock(map.mutex);
                snap.map_version = map.geometry_version;
                snap.map_warp_epoch = map.warp_epoch;

                pts.reserve(map.landmarks.size() * 3);
                cols.reserve(map.landmarks.size() * 3);
                nrms.reserve(map.landmarks.size() * 3);
                pars.reserve(map.landmarks.size());
                tracks.reserve(map.landmarks.size());
                for (const auto& [id, lm] : map.landmarks) {
                    (void)id;
                    if (!lm || lm->erased || !lm->position.allFinite())
                        continue;
                    pts.push_back(float(lm->position.x()));
                    pts.push_back(float(lm->position.y()));
                    pts.push_back(float(lm->position.z()));
                    cols.push_back(lm->color[0]);
                    cols.push_back(lm->color[1]);
                    cols.push_back(lm->color[2]);
                    if (lm->mean_normal.allFinite() && lm->mean_normal.squaredNorm() > 1e-8) {
                        const Eigen::Vector3d out_n = (-lm->mean_normal).normalized();
                        nrms.push_back(float(out_n.x()));
                        nrms.push_back(float(out_n.y()));
                        nrms.push_back(float(out_n.z()));
                    } else {
                        nrms.push_back(0.0f);
                        nrms.push_back(0.0f);
                        nrms.push_back(0.0f);
                    }
                    tracks.push_back(int32_t(std::min<size_t>(lm->observations.size(), size_t(INT32_MAX))));
                    pars.push_back(lm->max_parallax_deg);
                }

                snap.cameras.reserve(map.keyframe_order.size() + 1);
                for (const uint32_t kid : map.keyframe_order) {
                    const auto kf = map.getKeyframe(kid);
                    if (!kf || kf->erased)
                        continue;
                    spanning_roots.insert(kf->spanning_root);
                    auto c = makeCameraSampleFromSE3(kf->pose_cw, kf->timestamp, kf->id);
                    c.is_slam_keyframe = true;
                    c.source_video_index = static_cast<uint32_t>(chunk.clip_index);
                    c.source_video_path = chunk.path;
                    c.source_display_rotation = kf->display_rotation;
                    c.spanning_root_id = kf->spanning_root;
                    c.map_version = snap.map_version;
                    snap.cameras.push_back(std::move(c));
                }
                out_keyframes = snap.cameras.size();
                out_orphan_submaps = spanning_roots.size() > 1 ? (spanning_roots.size() - 1) : 0;

                const auto resolved_poses = map.resolveTrajectoryPoses();
                snap.trajectory.reserve(map.trajectory.size());
                bool pending_break = false;
                for (size_t ti = 0; ti < map.trajectory.size(); ++ti) {
                    const auto& rec = map.trajectory[ti];
                    if (rec.pruned) {
                        pending_break = pending_break || rec.starts_segment;
                        continue;
                    }
                    auto c = makeCameraSampleFromSE3(
                        resolved_poses[ti], std::max(0.0, rec.timestamp - chunk_time_origin_s),
                        uint32_t(rec.frame_id & 0xFFFFFFFFULL));
                    c.source_video_index = static_cast<uint32_t>(chunk.clip_index);
                    c.source_frame_uid = rec.frame_id;
                    c.source_display_rotation = rec.display_rotation;
                    c.starts_segment = pending_break || rec.starts_segment;
                    pending_break = false;
                    snap.trajectory.push_back(std::move(c));
                }

                if (tm.pose_valid && !fmeta.landmark_ids.empty()) {
                    constexpr size_t kMaxActiveTracked = 128;
                    const size_t n_obs = fmeta.landmark_ids.size();
                    const size_t obs_stride = std::max<size_t>(1, n_obs / (kMaxActiveTracked * 2));
                    snap.active_tracked_landmarks.reserve(std::min(n_obs, kMaxActiveTracked));
                    for (size_t i = 0; i < n_obs && snap.active_tracked_landmarks.size() < kMaxActiveTracked;
                         i += obs_stride) {
                        const uint32_t lm_id = fmeta.landmark_ids[i];
                        if (lm_id == 0)
                            continue;
                        const auto lm = map.getLandmark(lm_id);
                        if (!lm || lm->erased || !lm->position.allFinite())
                            continue;
                        snap.active_tracked_landmarks.push_back({
                            .id = lm_id,
                            .position = {static_cast<float>(lm->position.x()),
                                         static_cast<float>(lm->position.y()),
                                         static_cast<float>(lm->position.z())},
                            .lens_index = 0u,
                            .track_length = static_cast<uint16_t>(
                                std::min<size_t>(lm->observations.size(), size_t(UINT16_MAX))),
                            .parallax_deg = lm->max_parallax_deg,
                        });
                    }
                }
            }

            if (tm.pose_valid) {
                auto live_cam = makeCameraSampleFromSE3(tm.pose_cw, snap.timestamp, UINT32_MAX);
                live_cam.source_video_index = static_cast<uint32_t>(chunk.clip_index);
                live_cam.source_display_rotation = fmeta.display_rotation;
                snap.cameras.push_back(std::move(live_cam));
                snap.live_camera_is_ghost = false;
            } else if (has_last_valid_pose) {
                auto ghost_cam = makeCameraSampleFromSE3(last_valid_pose_cw, snap.timestamp, UINT32_MAX);
                ghost_cam.source_video_index = static_cast<uint32_t>(chunk.clip_index);
                ghost_cam.source_display_rotation = fmeta.display_rotation;
                snap.cameras.push_back(std::move(ghost_cam));
                snap.live_camera_is_ghost = true;
            }
            snap.keyframes = out_keyframes;
            snap.map_points = pts.size() / 3;
            snap.points = core::Tensor::empty({snap.map_points, 3}, core::Device::CPU);
            snap.colors = core::Tensor::empty({snap.map_points, 3}, core::Device::CPU);
            snap.point_normals = core::Tensor::empty({snap.map_points, 3}, core::Device::CPU);
            snap.point_track_lengths = core::Tensor::empty({snap.map_points}, core::Device::CPU, core::DataType::Int32);
            snap.point_parallax_deg = core::Tensor::empty({snap.map_points}, core::Device::CPU);
            if (!pts.empty()) {
                std::copy(pts.begin(), pts.end(), snap.points.ptr<float>());
                std::copy(cols.begin(), cols.end(), snap.colors.ptr<float>());
                std::copy(nrms.begin(), nrms.end(), snap.point_normals.ptr<float>());
                std::copy(tracks.begin(), tracks.end(), snap.point_track_lengths.ptr<int32_t>());
                std::copy(pars.begin(), pars.end(), snap.point_parallax_deg.ptr<float>());
            }

            if (options.render_live_preview && thumb_rgb.is_valid() && thumb_rgb.ndim() == 3 &&
                thumb_rgb.shape()[2] == 3 && thumb_rgb.dtype() == core::DataType::UInt8) {
                // Materialize the overlay only for published frames.
                std::vector<DisplayPoint> display_points;
                display_points.reserve(fmeta.observations.size());
                for (size_t i = 0; i < fmeta.observations.size(); ++i) {
                    const auto& pixel = fmeta.observations[i].pixel;
                    const bool mapped = i < fmeta.landmark_ids.size() && fmeta.landmark_ids[i] != 0;
                    display_points.push_back({{float(pixel.x()), float(pixel.y())}, mapped});
                }
                const auto live_matches = eng.liveMatches();
                MatchPreviewInput mi;
                mi.ref_width = cal0.width;
                mi.ref_height = cal0.height;
                // Zero is a valid reference timestamp, even when the current frame isn't the first.
                if (live_matches.curr_timestamp == fmeta.timestamp) {
                    mi.ref_keyframe_id = live_matches.ref_keyframe_id;
                    if (const auto it = local_ref_thumbs.find(live_matches.ref_timestamp); it != local_ref_thumbs.end())
                        mi.ref_rgb = it->second;
                    mi.matches.reserve(live_matches.pairs.size());
                    for (const auto& mp : live_matches.pairs) {
                        mi.matches.push_back({{mp.ref_x, mp.ref_y}, {mp.curr_x, mp.curr_y}, 0, mp.inlier, mp.depth});
                    }
                }
                snap.preview = renderLiveFlowPreview(thumb_rgb, display_points, mi, snap);
                snap.preview_ref = mi.ref_rgb.is_valid()
                                       ? renderRefPreview(mi.ref_rgb, snap)
                                       : renderRefPreview(thumb_rgb, snap);
                snap.preview_source_frame_left = fmeta.source_frame;
                snap.has_preview_source_frame_left = true;
                snap.preview_source_lens_left = 0;
                snap.lens_features = {display_points.size(), 0};
                snap.lens_inliers = {tm.inliers, 0};
            }
            return snap;
        }
    } // namespace

    size_t estimatePreviewSnapshotBytes(const Snapshot& snap) {
        size_t bytes = sizeof(Snapshot);
        auto add_tensor = [&](const core::Tensor& t) {
            if (t.is_valid())
                bytes += t.bytes();
        };
        auto add_sample_blobs = [&](const CameraSample& c) {
            add_tensor(c.image_rgb);
            add_tensor(c.physical_rgb);
            add_tensor(c.native_valid_mask);
            add_tensor(c.depth_valid_mask);
            add_tensor(c.depth_anchors);
            bytes += c.source_video_path.native().size();
            bytes += c.source_image_path.native().size();
            bytes += c.source_mask_path.native().size();
            bytes += c.image_path.native().size();
            bytes += c.depth_image_path.native().size();
            bytes += c.depth_fusion_image_path.native().size();
            bytes += c.colmap_params.size() * sizeof(double);
            if (c.projected_depth_anchors)
                bytes += c.projected_depth_anchors->size() * sizeof(ProjectedDepthAnchor);
        };
        add_tensor(snap.points);
        add_tensor(snap.colors);
        add_tensor(snap.point_normals);
        add_tensor(snap.point_track_lengths);
        add_tensor(snap.point_parallax_deg);
        add_tensor(snap.depth_points);
        add_tensor(snap.depth_colors);
        add_tensor(snap.depth_normals);
        add_tensor(snap.depth_reflectivity);
        add_tensor(snap.visual_points);
        add_tensor(snap.visual_colors);
        add_tensor(snap.preview);
        add_tensor(snap.preview_right);
        add_tensor(snap.preview_ref);
        add_tensor(snap.preview_ref_right);
        if (const auto& timeline = snap.followed_submap_timeline) {
            bytes += sizeof(SubmapTimeline);
            bytes += timeline->keyframe_timestamps.capacity() * sizeof(double);
            bytes += timeline->fit_trace.capacity() * sizeof(std::pair<double, double>);
        }
        bytes += snap.cameras.size() * sizeof(CameraSample);
        for (const auto& c : snap.cameras)
            add_sample_blobs(c);
        bytes += snap.trajectory.size() * sizeof(CameraSample);
        for (const auto& c : snap.trajectory)
            add_sample_blobs(c);
        bytes += snap.observation_links.size() * sizeof(ObservationLink);
        bytes += snap.active_tracked_landmarks.size() * sizeof(ActiveLandmarkSample);
        return bytes;
    }

    void compactCompletedPreviewSnapshot(Snapshot& snap, const size_t max_bytes) {
        snap.point_normals = {};
        snap.point_track_lengths = {};
        snap.point_parallax_deg = {};
        snap.depth_points = {};
        snap.depth_colors = {};
        snap.depth_normals = {};
        snap.depth_reflectivity = {};
        snap.visual_points = {};
        snap.visual_colors = {};
        snap.preview_right = {};
        snap.preview_ref_right = {};
        snap.observation_links.clear();
        snap.observation_links.shrink_to_fit();
        snap.active_tracked_landmarks.clear();
        snap.active_tracked_landmarks.shrink_to_fit();
        snap.trajectory_history.reset();
        snap.keyframe_samples.reset();
        snap.covisibility.reset();

        decimatePointsForPreview(snap, 40000);
        decimateTrajectoryForPreview(snap.trajectory, 2000);
        decimateCamerasForPreview(snap.cameras, 512);

        if (max_bytes == 0 || estimatePreviewSnapshotBytes(snap) <= max_bytes)
            return;

        // Progressive fallback compaction so an individual cached snapshot never exceeds max_bytes.
        snap.preview_ref = {};
        if (estimatePreviewSnapshotBytes(snap) <= max_bytes)
            return;
        for (size_t lim_pts = 20000, lim_traj = 1000, lim_cam = 256;
             estimatePreviewSnapshotBytes(snap) > max_bytes && (lim_pts > 0 || lim_traj > 0 || lim_cam > 0);
             lim_pts /= 2, lim_traj /= 2, lim_cam /= 2) {
            decimatePointsForPreview(snap, lim_pts);
            decimateTrajectoryForPreview(snap.trajectory, lim_traj);
            decimateCamerasForPreview(snap.cameras, lim_cam);
            if (lim_pts < 256)
                lim_pts = 0;
            if (lim_traj < 64)
                lim_traj = 0;
            if (lim_cam < 16)
                lim_cam = 0;
        }
        if (estimatePreviewSnapshotBytes(snap) > max_bytes)
            snap.preview = {};
        if (estimatePreviewSnapshotBytes(snap) > max_bytes)
            snap.followed_submap_timeline.reset();
    }

    std::string formatEpochHourMinuteUtc(const double epoch_s) {
        if (!std::isfinite(epoch_s) || epoch_s <= 0.0)
            return {};
        int64_t sec_of_day = static_cast<int64_t>(std::floor(epoch_s)) % 86400;
        if (sec_of_day < 0)
            sec_of_day += 86400;
        const int hh = static_cast<int>(sec_of_day / 3600);
        const int mm = static_cast<int>((sec_of_day % 3600) / 60);
        return std::format("{:02d}:{:02d}", hh, mm);
    }

    // DJI timestamps in original filenames are local civil time. Only trust a zone
    // when every clip in this stream independently agrees with its MP4 clock.
    static std::optional<double> recordingZone(const std::vector<TakeGroupClipInput>& clips,
                                               const std::vector<size_t>& ids) {
        std::optional<double> zone;
        for (const size_t i : ids) {
            const std::string_view name = clips[i].label;
            if (!name.starts_with("DJI_") || name.size() <= 18 || name[18] != '_' ||
                name.substr(4, 14).find_first_not_of("0123456789") != std::string_view::npos)
                return std::nullopt;
            const auto iso = std::format("{}-{}-{}T{}:{}:{}", name.substr(4, 4), name.substr(8, 2),
                                         name.substr(10, 2), name.substr(12, 2), name.substr(14, 2), name.substr(16, 2));
            const double local = parseIso8601EpochSeconds(iso.c_str());
            // Reject invalid civil dates or times that the container parser normalizes.
            const std::chrono::sys_seconds time{std::chrono::seconds{static_cast<int64_t>(local)}};
            if (local <= 0 || std::format("{:%Y%m%d%H%M%S}", time) != name.substr(4, 14))
                return std::nullopt;
            const double offset = local - clips[i].start_epoch_s;
            const double rounded = std::round(offset / 3600.0) * 3600.0;
            if (rounded < -12 * 3600 || rounded > 14 * 3600 ||
                std::abs(offset - rounded) > 2.0 || (zone && *zone != rounded))
                return std::nullopt;
            zone = rounded;
        }
        return zone;
    }

    std::vector<double> takeClockShifts(const std::vector<TakeGroupClipInput>& clips,
                                        const std::vector<std::string>& sources) {
        std::vector<double> shifts(clips.size(), 0.0);
        if (sources.size() != clips.size())
            return shifts;
        std::map<std::string, std::vector<size_t>> streams;
        for (size_t i = 0; i < clips.size(); ++i) {
            const auto& c = clips[i];
            if (sources[i].empty() || !std::isfinite(c.start_epoch_s) || c.start_epoch_s <= 0 ||
                !std::isfinite(c.duration_s) || c.duration_s <= 0)
                return shifts;
            streams[sources[i]].push_back(i);
        }
        if (streams.size() < 2)
            return shifts;

        for (auto& [source, ids] : streams) {
            std::sort(ids.begin(), ids.end(), [&](size_t i, size_t j) {
                return clips[i].start_epoch_s < clips[j].start_epoch_s;
            });
            for (size_t k = 1; k < ids.size(); ++k) {
                const auto& prev = clips[ids[k - 1]];
                if (prev.start_epoch_s + prev.duration_s > clips[ids[k]].start_epoch_s + 1.0)
                    return shifts; // Multiple cameras or duplicates in a single stream.
            }
        }

        // Stable reference independent of selection order. Anchors longer than twice the
        // search radius cannot have two candidates in a non-overlapping stream.
        constexpr double radius = 30.0;
        const auto& reference = streams.begin()->second;
        for (const auto& [source, ids] : streams) {
            if (source == streams.begin()->first)
                continue;
            std::vector<double> deltas;
            double shortest = std::numeric_limits<double>::infinity();
            double longest = 0.0;
            for (const size_t i : reference) {
                const auto& a = clips[i];
                if (a.duration_s <= 2 * radius)
                    continue;
                for (const size_t j : ids) {
                    const auto& b = clips[j];
                    const double delta = a.start_epoch_s - b.start_epoch_s;
                    if (b.duration_s <= 2 * radius || std::abs(delta) > radius ||
                        std::abs(a.duration_s - b.duration_s) > 0.25)
                        continue;
                    deltas.push_back(delta);
                    shortest = std::min(shortest, a.duration_s);
                    longest = std::max(longest, a.duration_s);
                }
            }
            if (deltas.empty() && streams.size() == 2 && reference.size() == ids.size() && ids.size() >= 2) {
                // A timezone discrepancy can put the entire shoot outside the search radius.
                // Require a complete sequence of long, distinct takes in the same order.
                const auto a_zone = recordingZone(clips, reference);
                const auto b_zone = recordingZone(clips, ids);
                if (!a_zone || !b_zone || *a_zone == *b_zone)
                    return shifts;
                for (size_t k = 0; k < ids.size(); ++k) {
                    const auto& a = clips[reference[k]];
                    const auto& b = clips[ids[k]];
                    const double delta = a.start_epoch_s - b.start_epoch_s;
                    if (std::min(a.duration_s, b.duration_s) <= 2 * radius ||
                        std::abs(a.duration_s - b.duration_s) > 2.0 ||
                        std::abs(delta + *a_zone - *b_zone) > 15 * 60)
                        return shifts;
                    for (size_t j = 0; j < ids.size(); ++j) {
                        const auto& other = clips[ids[j]];
                        if ((j != k && std::abs(a.duration_s - other.duration_s) <= 2.0) ||
                            (a.start_epoch_s < other.start_epoch_s + other.duration_s &&
                             other.start_epoch_s < a.start_epoch_s + a.duration_s))
                            return shifts;
                    }
                    deltas.push_back(delta);
                }
                std::sort(deltas.begin(), deltas.end());
                if (deltas.back() - deltas.front() > 10.0)
                    return shifts;
            } else {
                if (deltas.size() < 3 || longest - shortest < 1.0)
                    return std::vector<double>(clips.size(), 0.0);
                std::sort(deltas.begin(), deltas.end());
                if (deltas.back() - deltas.front() > 1.0 + 1e-3)
                    return std::vector<double>(clips.size(), 0.0);
            }
            const double median = (deltas[(deltas.size() - 1) / 2] + deltas[deltas.size() / 2]) * 0.5;
            for (const size_t j : ids)
                shifts[j] = median;
        }
        return shifts;
    }

    // A short clip contained in a much longer take can overlap its entire duration.
    static bool comparableTakeDurations(const double a, const double b) {
        return std::min(a, b) >= 0.5 * std::max(a, b);
    }

    TakeGroupResult computeSimultaneousTakeGroups(const std::vector<TakeGroupClipInput>& clips) {
        TakeGroupResult result;
        const size_t n = clips.size();
        result.clip_group_index.assign(n, -1);
        if (n < 2)
            return result;

        auto has_valid_time = [&](const size_t i) -> bool {
            return std::isfinite(clips[i].start_epoch_s) && clips[i].start_epoch_s > 0.0 &&
                   std::isfinite(clips[i].duration_s) && clips[i].duration_s > 0.0;
        };
        auto overlap_ratio = [&](const size_t i, const size_t j) -> double {
            if (!has_valid_time(i) || !has_valid_time(j) ||
                !comparableTakeDurations(clips[i].duration_s, clips[j].duration_s))
                return -1.0;
            const double a0 = clips[i].start_epoch_s;
            const double a1 = a0 + clips[i].duration_s;
            const double b0 = clips[j].start_epoch_s;
            const double b1 = b0 + clips[j].duration_s;
            const double ov = std::min(a1, b1) - std::max(a0, b0);
            const double min_dur = std::min(clips[i].duration_s, clips[j].duration_s);
            if (!(ov > 0.0) || !(min_dur > 0.0))
                return -1.0;
            const double start_diff = std::abs(a0 - b0);
            const double max_start_diff = std::max(10.0, 0.50 * min_dur);
            if (ov < 0.50 * min_dur || start_diff > max_start_diff)
                return -1.0;
            return ov / min_dur;
        };

        std::vector<size_t> valid_order;
        std::vector<size_t> untimed;
        valid_order.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            if (has_valid_time(i))
                valid_order.push_back(i);
            else
                untimed.push_back(i);
        }
        if (valid_order.size() < 2)
            return result;

        std::sort(valid_order.begin(), valid_order.end(), [&](const size_t a, const size_t b) {
            if (clips[a].start_epoch_s != clips[b].start_epoch_s)
                return clips[a].start_epoch_s < clips[b].start_epoch_s;
            return a < b;
        });

        // Complete-linkage clustering: a clip joins a take group only if it satisfies the
        // strict simultaneous overlap threshold with EVERY existing clip in that group
        // (prevents single-link chaining across adjacent sequential takes).
        std::vector<std::vector<size_t>> clusters;
        for (const size_t idx : valid_order) {
            int best_cluster = -1;
            double best_min_ratio = -1.0;
            for (size_t ci = 0; ci < clusters.size(); ++ci) {
                double min_r = std::numeric_limits<double>::infinity();
                bool fits_all = true;
                for (const size_t member : clusters[ci]) {
                    const double r = overlap_ratio(idx, member);
                    if (r < 0.0) {
                        fits_all = false;
                        break;
                    }
                    min_r = std::min(min_r, r);
                }
                if (fits_all && min_r > best_min_ratio) {
                    best_min_ratio = min_r;
                    best_cluster = static_cast<int>(ci);
                }
            }
            if (best_cluster >= 0)
                clusters[static_cast<size_t>(best_cluster)].push_back(idx);
            else
                clusters.push_back({idx});
        }

        const bool any_multi = std::any_of(clusters.begin(), clusters.end(),
                                           [](const auto& c) { return c.size() >= 2; });
        if (!any_multi)
            return result;

        result.has_simultaneous_groups = true;
        result.groups.reserve(clusters.size());
        for (size_t gi = 0; gi < clusters.size(); ++gi) {
            auto& members = clusters[gi];
            std::sort(members.begin(), members.end());
            double start_ep = std::numeric_limits<double>::infinity();
            double end_ep = 0.0;
            for (const size_t m : members) {
                start_ep = std::min(start_ep, clips[m].start_epoch_s);
                end_ep = std::max(end_ep, clips[m].start_epoch_s + clips[m].duration_s);
                result.clip_group_index[m] = static_cast<int>(gi);
            }
            TakeGroupInfo info;
            info.group_index = static_cast<int>(gi);
            info.start_epoch_s = std::isfinite(start_ep) ? start_ep : 0.0;
            info.end_epoch_s = end_ep;
            info.start_label = formatEpochHourMinuteUtc(info.start_epoch_s);
            info.clip_indices = std::move(members);
            result.groups.push_back(std::move(info));
        }
        return result;
    }

    ClipPreScanResult preScanClips(const std::vector<ClipPreScanInput>& clips) {
        ClipPreScanResult result;
        const size_t n = clips.size();
        if (n == 0)
            return result;
        if (n == 1) {
            result.ordered_indices = {0};
            return result;
        }

        std::vector<std::vector<double>> adj(n, std::vector<double>(n, 0.0));
        std::vector<std::vector<size_t>> sim_adj(n);

        for (size_t i = 0; i < n; ++i) {
            for (size_t j = i + 1; j < n; ++j) {
                ClipOverlapEdge edge;
                edge.clip_a = i;
                edge.clip_b = j;

                // 1. Visual similarity via max PlaceDB signature cosine across sampled frames.
                float best_vis = 0.0f;
                for (const auto& sa : clips[i].visual_signatures) {
                    for (const auto& sb : clips[j].visual_signatures) {
                        best_vis = std::max(best_vis, signatureCosine(sa, sb));
                    }
                }
                edge.visual_score = std::max(0.0f, best_vis);

                // 2. GPS spatial proximity (meters).
                double gps_score = 0.0;
                if (clips[i].gps_enu_anchor && clips[j].gps_enu_anchor) {
                    const double dist = (*clips[i].gps_enu_anchor - *clips[j].gps_enu_anchor).norm();
                    if (std::isfinite(dist)) {
                        edge.gps_distance_m = dist;
                        gps_score = std::exp(-(dist * dist) / (2.0 * 25.0 * 25.0));
                    }
                }

                // 3. Temporal overlap / proximity from wall-clock recording timestamps.
                double temporal_score = 0.0;
                if (clips[i].start_epoch_s >= 0.0 && clips[j].start_epoch_s >= 0.0 &&
                    clips[i].duration_s > 0.0 && clips[j].duration_s > 0.0) {
                    const double a0 = clips[i].start_epoch_s;
                    const double a1 = a0 + clips[i].duration_s;
                    const double b0 = clips[j].start_epoch_s;
                    const double b1 = b0 + clips[j].duration_s;
                    const double overlap = std::min(a1, b1) - std::max(a0, b0);
                    const double min_dur = std::min(clips[i].duration_s, clips[j].duration_s);
                    const double shift = clips[j].take_clock_shift_s - clips[i].take_clock_shift_s;
                    const double take_overlap = std::min(a1, b1 + shift) - std::max(a0, b0 + shift);
                    if (take_overlap >= std::min(2.0, 0.25 * min_dur) &&
                        comparableTakeDurations(clips[i].duration_s, clips[j].duration_s)) {
                        edge.simultaneous = true;
                        sim_adj[i].push_back(j);
                        sim_adj[j].push_back(i);
                    }
                    if (overlap > 0.0) {
                        edge.temporal_overlap_s = overlap;
                        temporal_score = 1.0;
                    } else {
                        const double gap_s = -overlap;
                        temporal_score = std::exp(-gap_s / 300.0);
                    }
                }

                edge.combined_score = 0.65 * double(edge.visual_score) + 0.25 * gps_score + 0.10 * temporal_score;
                adj[i][j] = adj[j][i] = edge.combined_score;
                if (edge.combined_score > 0.05 || edge.simultaneous)
                    result.overlap_edges.push_back(edge);
            }
        }

        // Connected components of simultaneous camera clips.
        std::vector<uint8_t> sim_visited(n, 0);
        for (size_t i = 0; i < n; ++i) {
            if (sim_visited[i] || sim_adj[i].empty())
                continue;
            std::vector<size_t> group;
            std::vector<size_t> stack = {i};
            sim_visited[i] = 1;
            while (!stack.empty()) {
                const size_t cur = stack.back();
                stack.pop_back();
                group.push_back(cur);
                for (const size_t nb : sim_adj[cur]) {
                    if (!sim_visited[nb]) {
                        sim_visited[nb] = 1;
                        stack.push_back(nb);
                    }
                }
            }
            std::sort(group.begin(), group.end());
            if (group.size() >= 2)
                result.simultaneous_groups.push_back(std::move(group));
        }

        // Pick anchor clip with highest total overlap connectivity (ties broken by earliest timestamp, then index).
        size_t start_idx = 0;
        double best_degree = -1.0;
        for (size_t i = 0; i < n; ++i) {
            double deg = 0.0;
            for (size_t j = 0; j < n; ++j)
                deg += adj[i][j];
            if (deg > best_degree + 1e-9 ||
                (std::abs(deg - best_degree) <= 1e-9 &&
                 clips[i].start_epoch_s >= 0.0 && clips[start_idx].start_epoch_s >= 0.0 &&
                 clips[i].start_epoch_s < clips[start_idx].start_epoch_s)) {
                best_degree = deg;
                start_idx = i;
            }
        }

        // Greedy maximum-overlap spanning order (Prim-like walk) so each clip attaches with highest overlap.
        std::vector<uint8_t> chosen(n, 0);
        result.ordered_indices.reserve(n);
        result.ordered_indices.push_back(start_idx);
        chosen[start_idx] = 1;
        while (result.ordered_indices.size() < n) {
            size_t best_next = n;
            double best_link = -1.0;
            for (size_t cand = 0; cand < n; ++cand) {
                if (chosen[cand])
                    continue;
                double max_to_picked = 0.0;
                for (const size_t picked : result.ordered_indices)
                    max_to_picked = std::max(max_to_picked, adj[cand][picked]);
                if (max_to_picked > best_link + 1e-9 ||
                    (std::abs(max_to_picked - best_link) <= 1e-9 && best_next == n)) {
                    best_link = max_to_picked;
                    best_next = cand;
                }
            }
            if (best_next == n) {
                for (size_t cand = 0; cand < n; ++cand) {
                    if (!chosen[cand]) {
                        best_next = cand;
                        break;
                    }
                }
            }
            chosen[best_next] = 1;
            result.ordered_indices.push_back(best_next);
        }

        std::sort(result.overlap_edges.begin(), result.overlap_edges.end(),
                  [](const ClipOverlapEdge& a, const ClipOverlapEdge& b) {
                      return a.combined_score > b.combined_score;
                  });
        return result;
    }

    std::vector<ClipPreScanInput> buildClipPreScanInputs(
        const std::vector<std::filesystem::path>& clip_paths,
        const Options& options,
        const std::stop_token stop,
        const size_t samples_per_clip,
        std::shared_ptr<const io::video::VideoStreamColorTable> resolved_video_colors) {
        std::vector<ClipPreScanInput> inputs(clip_paths.size());
        if (clip_paths.empty())
            return inputs;

        const auto lease = SlamGpuService::instance().acquireSiftLease();
        engine::PlaceDatabase place_db;

        VideoOptions vopts;
        vopts.decoder = options.decoder == "software" ? VideoDecoder::Software
                        : options.decoder == "nvdec"  ? VideoDecoder::NVDEC
                                                      : VideoDecoder::Auto;
        vopts.allow_cpu_fallback = options.decoder != "nvdec";
        vopts.causal_replay = false;
        vopts.sequence_fps = std::max(1.0, options.target_fps);
        vopts.color = options.color;
        vopts.resolved_colors = std::move(resolved_video_colors);

        const size_t probe_width = static_cast<size_t>(std::clamp(options.processing_width / 2, 480, 960));
        std::optional<std::array<double, 3>> prescan_gps_origin;
        for (size_t i = 0; i < clip_paths.size() && !stop.stop_requested(); ++i) {
            inputs[i].path = clip_paths[i];
            inputs[i].start_epoch_s = probeContainerCreationEpoch(clip_paths[i]);
            if (auto srt = readSrtMetadata(clip_paths[i], stop); srt && !srt->gps.empty()) {
                const auto& g0 = srt->gps.front();
                if (!prescan_gps_origin)
                    prescan_gps_origin = std::array<double, 3>{g0.lat_deg, g0.lon_deg, g0.alt_m};
                constexpr double kDeg2Rad = std::numbers::pi / 180.0;
                constexpr double kA = 6378137.0;
                constexpr double kF = 1.0 / 298.257223563;
                constexpr double kE2 = kF * (2.0 - kF);
                const double lat0 = (*prescan_gps_origin)[0] * kDeg2Rad;
                const double sl = std::sin(lat0);
                const double cl = std::cos(lat0);
                const double rn = kA / std::sqrt(1.0 - kE2 * sl * sl);
                const double rm = rn * (1.0 - kE2) / (1.0 - kE2 * sl * sl);
                double dlon = g0.lon_deg - (*prescan_gps_origin)[1];
                if (dlon > 180.0)
                    dlon -= 360.0;
                else if (dlon < -180.0)
                    dlon += 360.0;
                inputs[i].gps_enu_anchor = Eigen::Vector3d(
                    dlon * kDeg2Rad * rn * cl,
                    (g0.lat_deg - (*prescan_gps_origin)[0]) * kDeg2Rad * rm,
                    g0.alt_m - (*prescan_gps_origin)[2]);
            }
            try {
                Video video(clip_paths[i], static_cast<int>(probe_width), stop, vopts);
                inputs[i].duration_s = video.duration();
                const size_t n_samples = std::max<size_t>(1, samples_per_clip);
                std::vector<SiftExtractRequest> batch;
                batch.reserve(n_samples);
                for (size_t s = 0; s < n_samples && !stop.stop_requested(); ++s) {
                    const double frac = (double(s) + 0.5) / double(n_samples);
                    const double t = inputs[i].duration_s > 0.2 ? (frac * inputs[i].duration_s) : 0.0;
                    if (t > 0.1)
                        video.seek(t);
                    VideoFrame vf;
                    if (!video.next(vf, t))
                        break;
                    if (vf.gps_position_enu && !inputs[i].gps_enu_anchor) {
                        inputs[i].gps_enu_anchor = Eigen::Vector3d(
                            vf.gps_position_enu->x, vf.gps_position_enu->y, vf.gps_position_enu->z);
                    }
                    if (vf.rgb.is_valid()) {
                        batch.push_back(SiftExtractRequest{vf.rgb, true, false, false});
                    }
                }
                if (!batch.empty()) {
                    const auto extracted = SlamGpuService::instance().extractSiftBatch(std::move(batch));
                    inputs[i].visual_signatures.reserve(extracted.size());
                    for (const auto& res : extracted) {
                        if (!res.descriptors.empty()) {
                            inputs[i].visual_signatures.push_back(place_db.computeSignature(res.descriptors));
                        }
                    }
                }
            } catch (const std::exception& e) {
                LOG_WARN("Multi-video pre-scan skipped visual probe for {}: {}",
                         clip_paths[i].filename().string(), e.what());
            }
        }
        return inputs;
    }

    constexpr double kSubmapTimestampTolerance = 0.001;

    // Use the same timestamp tolerance for the worker and its frame-budget estimate.
    [[nodiscard]] static double nextSubmapSampleTime(double timestamp, double target_fps) {
        return timestamp + 1.0 / std::max(1.0, target_fps) - kSubmapTimestampTolerance;
    }

    size_t VideoChunkPlan::estimatedSamples(const size_t source_frames, const double target_fps) const {
        // Count source frame indices, not rounded durations. Interior ends are inclusive,
        // but even the terminal split cannot sample the frame past EOF.
        const double fps = clock.fps;
        const double step = nextSubmapSampleTime(0.0, target_fps);
        if (!source_frames || !(fps > 0.0 && std::isfinite(fps) && step > 0.0))
            return std::numeric_limits<size_t>::max();
        constexpr double decode_tolerance = 1e-6; // Video::next minimum timestamp comparison.
        const auto bounded = [source_frames](double index) {
            return index >= double(source_frames) ? source_frames : static_cast<size_t>(index);
        };
        const size_t first = bounded(std::ceil(std::max(0.0, local_start_s - decode_tolerance) * fps));
        const size_t end = local_end_s > 0.0
                               ? bounded(1.0 + std::floor((local_end_s + kSubmapTimestampTolerance) * fps))
                               : source_frames;
        const size_t stride = bounded(std::max(1.0, std::ceil((step - decode_tolerance) * fps)));
        return first < end ? 1 + (end - first - 1) / stride : 0;
    }

    std::vector<VideoChunkPlan> planOverlappingChunks(
        const std::filesystem::path& video_path,
        const double total_duration_s,
        const int worker_count,
        const double overlap_seconds) {
        const int workers = std::clamp(worker_count, 2, 4);
        std::vector<VideoChunkPlan> plans;
        if (!std::isfinite(total_duration_s) || total_duration_s <= 0.0) {
            plans.push_back({0, 0, video_path, 0.0, 0.0, 0.0, 0.0, 0.0});
            return plans;
        }
        const double safe_overlap = std::clamp(overlap_seconds, 0.5, 0.25 * total_duration_s);
        const double core_span = total_duration_s / double(workers);
        plans.reserve(static_cast<size_t>(workers));
        for (int i = 0; i < workers; ++i) {
            const double core_start = double(i) * core_span;
            const double core_end = (i + 1 == workers) ? total_duration_s : double(i + 1) * core_span;
            const double lead = (i > 0) ? std::min(0.5 * safe_overlap, core_start) : 0.0;
            const double tail = (i + 1 < workers) ? std::min(0.5 * safe_overlap, total_duration_s - core_end) : 0.0;
            plans.push_back(VideoChunkPlan{
                static_cast<size_t>(i),
                0,
                video_path,
                core_start - lead,
                core_end + tail,
                0.0,
                lead,
                tail,
            });
        }
        return plans;
    }

    namespace {
        SubmapMergeReport mergeSubmapsImpl(
            engine::SlamMap& target_map,
            engine::CameraModel& target_camera,
            std::vector<TrackedSubmap>& submaps,
            const SubmapMergeOptions& options,
            const std::stop_token stop,
            const bool allow_cluster_rescue,
            const bool start_relaxed,
            std::unordered_map<uint32_t, uint32_t>* out_kf_to_submap,
            std::vector<uint8_t>* out_merged_flags,
            const bool release_merged_submaps) {
            const auto merge_start = std::chrono::steady_clock::now();
            SubmapMergeReport report;
            if (submaps.empty())
                return report;
            report.submaps_total = submaps.size();
            std::vector<uint8_t> empty_flags(submaps.size(), 0);
            for (size_t si = 0; si < submaps.size(); ++si) {
                if (!submaps[si].map || submaps[si].map->numKeyframes() == 0) {
                    empty_flags[si] = 1;
                    ++report.submaps_empty;
                    report.empty_clip_ids.push_back(submaps[si].clip_id);
                }
            }

            std::vector<uint8_t> merged_flags(submaps.size(), 0);
            std::unordered_map<uint32_t, uint32_t> kf_to_submap;
            {
                std::lock_guard lock(target_map.mutex);
                for (const uint32_t kid : target_map.keyframe_order) {
                    if (out_kf_to_submap) {
                        if (const auto it = out_kf_to_submap->find(kid); it != out_kf_to_submap->end()) {
                            kf_to_submap[kid] = it->second;
                            continue;
                        }
                    }
                    kf_to_submap[kid] = UINT32_MAX;
                }
            }
            // Merge in greedy passes so submaps that connect indirectly through another submap also align.
            // If strict PlaceDB retrieval stalls with submaps still unmerged (for example cross-FOV
            // fisheye vs rectilinear seams with depressed global BoW cosine), run a relaxed retrieval
            // rescue pass under the exact same geometric Sim(3)/SE(3) RANSAC verification gate plus
            // pooled multi-pair Sim(3) consensus verification for wide-baseline multi-pass seams.
            // Build a deterministic merge visit order that prefers calibrated dual-fisheye rig
            // submaps first when anchoring a hybrid rig + mono session so metric rig scale and
            // 360-degree coverage form the target anchor before monocular Sim(3) clips attach.
            std::vector<size_t> visit_order(submaps.size());
            std::iota(visit_order.begin(), visit_order.end(), 0u);
            std::stable_sort(visit_order.begin(), visit_order.end(), [&](const size_t a, const size_t b) {
                const bool a_rig = submaps[a].camera.isRig() && !submaps[a].camera.isMultiCameraRig();
                const bool b_rig = submaps[b].camera.isRig() && !submaps[b].camera.isMultiCameraRig();
                return a_rig > b_rig;
            });

            bool relaxed_retrieval = start_relaxed;
            while (!stop.stop_requested()) {
                bool progress = false;
                for (const size_t si : visit_order) {
                    if (stop.stop_requested())
                        break;
                    if (merged_flags[si] || empty_flags[si] || !submaps[si].map)
                        continue;
                    auto& sub = submaps[si];
                    auto& sub_map = *sub.map;
                    if (sub_map.numKeyframes() == 0) {
                        empty_flags[si] = 1;
                        continue;
                    }

                    // If target_map is currently empty, adopt the first non-empty submap directly.
                    const bool target_empty = [&] {
                        std::lock_guard lock(target_map.mutex);
                        return target_map.numKeyframes() == 0;
                    }();
                    // Never fix scale when aligning a monocular submap (arbitrary scale) onto a rig/hybrid map.
                    SubmapMergeOptions pair_opts = options;
                    if (!target_camera.isRig() || !sub.camera.isRig())
                        pair_opts.fix_scale = false;

                    SeamAlignment best_seam;
                    std::vector<SeamAlignment> all_seams;
                    bool gps_seeded = false;
                    engine::Sim3 S_gps_ts;
                    if (!target_empty) {
                        // Check whether both target_map and sub_map have verified GPS fits in the same
                        // shared ENU frame: this gives a hard geometric sanity gate against false
                        // visual seams (e.g. near-planar ground homography flips) and a clean fallback
                        // alignment when steep viewpoint changes reduce PlaceDB visual overlap.
                        bool have_gps_prior = false;
                        Eigen::Vector3d sub_centroid = Eigen::Vector3d::Zero();
                        double gps_max_disp = 0.0;
                        {
                            const auto tgt_gps = engine::SlamEngine::fitGpsSim3OnMap(target_map);
                            const auto sub_gps = engine::SlamEngine::fitGpsSim3OnMap(sub_map);
                            const bool tgt_ok = tgt_gps.valid && tgt_gps.has_enu_orientation &&
                                                tgt_gps.span_m >= 15.0 && tgt_gps.inliers >= 15 &&
                                                tgt_gps.median_err_m <= std::min(4.0, 0.06 * tgt_gps.span_m) &&
                                                tgt_gps.scale > 1e-6;
                            const bool sub_ok = sub_gps.valid && sub_gps.has_enu_orientation &&
                                                sub_gps.span_m >= 15.0 && sub_gps.inliers >= 15 &&
                                                sub_gps.median_err_m <= std::min(4.0, 0.06 * sub_gps.span_m) &&
                                                sub_gps.scale > 1e-6;
                            if (tgt_ok && sub_ok) {
                                const double s_rel = tgt_gps.scale / sub_gps.scale;
                                const Eigen::Matrix3d R_rel =
                                    tgt_gps.R_map_from_enu * sub_gps.R_map_from_enu.transpose();
                                const Eigen::Vector3d t_rel =
                                    tgt_gps.t_map - s_rel * (R_rel * sub_gps.t_map);
                                if (std::isfinite(s_rel) && s_rel >= 0.02 && s_rel <= 50.0 &&
                                    R_rel.allFinite() && t_rel.allFinite()) {
                                    S_gps_ts.s = s_rel;
                                    S_gps_ts.R = R_rel;
                                    S_gps_ts.t = t_rel;
                                    have_gps_prior = true;
                                    gps_max_disp = std::max(25.0, 0.25 * sub_gps.span_m) * tgt_gps.scale;
                                    std::lock_guard lock(sub_map.mutex);
                                    size_t cnt = 0;
                                    for (const uint32_t kid : sub_map.keyframe_order) {
                                        if (const auto kf = sub_map.getKeyframe(kid); kf && !kf->erased) {
                                            sub_centroid += kf->pose_cw.center();
                                            ++cnt;
                                        }
                                    }
                                    if (cnt > 0)
                                        sub_centroid /= double(cnt);
                                }
                            }
                        }
                        auto seam_consistent_with_gps = [&](const SeamAlignment& seam) -> bool {
                            if (!have_gps_prior)
                                return true;
                            constexpr double kRadToDeg = 180.0 / std::numbers::pi;
                            const double d_rot =
                                Eigen::AngleAxisd(seam.S_target_from_sub.R * S_gps_ts.R.transpose()).angle() *
                                kRadToDeg;
                            const double s_ratio = seam.S_target_from_sub.s / std::max(1e-6, S_gps_ts.s);
                            const double disp =
                                ((seam.S_target_from_sub * sub_centroid) - (S_gps_ts * sub_centroid)).norm();
                            return std::isfinite(d_rot) && d_rot <= 20.0 &&
                                   std::isfinite(s_ratio) && s_ratio >= 0.68 && s_ratio <= 1.47 &&
                                   std::isfinite(disp) && disp <= gps_max_disp;
                        };

                        // 1. PlaceDB retrieval across submap keyframes -> target_map keyframes.
                        struct CandPair {
                            uint32_t sub_kf = 0;
                            uint32_t tgt_kf = 0;
                            float score = 0.0f;
                            size_t sub_ord = 0;
                        };
                        std::vector<CandPair> raw_candidates;
                        size_t sub_kf_count = 0;
                        const size_t query_k = relaxed_retrieval
                                                   ? std::max<size_t>(16, options.max_place_candidates * 2)
                                                   : options.max_place_candidates;
                        const float query_min_score = relaxed_retrieval ? 0.0f : options.min_place_score;
                        {
                            std::scoped_lock lock(target_map.mutex, sub_map.mutex);
                            sub_kf_count = sub_map.keyframe_order.size();
                            for (size_t ord = 0; ord < sub_map.keyframe_order.size(); ++ord) {
                                const uint32_t sub_id = sub_map.keyframe_order[ord];
                                const auto skf = sub_map.getKeyframe(sub_id);
                                if (!skf || skf->observations.empty())
                                    continue;
                                const auto hits = target_map.place_db.query(
                                    skf->place_sig, query_k, query_min_score);
                                for (const auto& hit : hits) {
                                    raw_candidates.push_back({sub_id, hit.keyframe_id, hit.score, ord});
                                }
                            }
                        }
                        // Enforce per-keyframe diversity and blend global top scores with temporally
                        // stratified candidates so repetitive facades never starve clip-boundary seams.
                        const bool large_cluster = relaxed_retrieval && sub_kf_count >= 40;
                        const size_t max_per_sub = large_cluster ? 6 : (relaxed_retrieval ? 4 : 2);
                        const size_t max_per_tgt = large_cluster ? 12 : (relaxed_retrieval ? 8 : 4);
                        const size_t max_global = large_cluster ? 256 : (relaxed_retrieval ? 128 : 64);
                        const size_t max_total = large_cluster ? 512 : (relaxed_retrieval ? 256 : 96);
                        const size_t max_per_bin = large_cluster ? 16 : (relaxed_retrieval ? 8 : 2);
                        std::sort(raw_candidates.begin(), raw_candidates.end(),
                                  [](const CandPair& a, const CandPair& b) {
                                      if (a.score != b.score)
                                          return a.score > b.score;
                                      return std::tie(a.sub_kf, a.tgt_kf) < std::tie(b.sub_kf, b.tgt_kf);
                                  });
                        std::vector<CandPair> diverse;
                        diverse.reserve(raw_candidates.size());
                        std::unordered_map<uint32_t, size_t> per_sub_count;
                        std::unordered_map<uint32_t, size_t> per_tgt_count;
                        for (const auto& c : raw_candidates) {
                            if (per_sub_count[c.sub_kf] >= max_per_sub || per_tgt_count[c.tgt_kf] >= max_per_tgt)
                                continue;
                            ++per_sub_count[c.sub_kf];
                            ++per_tgt_count[c.tgt_kf];
                            diverse.push_back(c);
                        }
                        std::vector<CandPair> candidates;
                        candidates.reserve(max_total);
                        std::unordered_set<uint64_t> chosen_pairs;
                        auto add_cand = [&](const CandPair& c) {
                            const uint64_t key = (uint64_t(c.sub_kf) << 32) | uint64_t(c.tgt_kf);
                            if (chosen_pairs.insert(key).second)
                                candidates.push_back(c);
                        };
                        for (size_t i = 0; i < diverse.size() && candidates.size() < max_global; ++i)
                            add_cand(diverse[i]);
                        if (diverse.size() > max_global && sub_kf_count > 0) {
                            constexpr size_t kBins = 16;
                            std::array<std::vector<size_t>, kBins> bins;
                            for (size_t i = max_global; i < diverse.size(); ++i) {
                                const size_t b = std::min(kBins - 1, (diverse[i].sub_ord * kBins) / sub_kf_count);
                                if (bins[b].size() < max_per_bin)
                                    bins[b].push_back(i);
                            }
                            for (const auto& bin : bins) {
                                for (const size_t idx : bin) {
                                    if (candidates.size() >= max_total)
                                        break;
                                    add_cand(diverse[idx]);
                                }
                            }
                        }

                        if (!candidates.empty()) {
                            // 2. Single batched GPU SIFT match across all candidate seam pairs.
                            std::vector<DescriptorBatchItem> batch_items;
                            std::unordered_map<uint64_t, uint32_t> item_index;
                            std::vector<DescriptorBatchPair> batch_pairs;
                            std::vector<std::shared_ptr<engine::Keyframe>> sub_kfs_kept;
                            std::vector<std::shared_ptr<engine::Keyframe>> tgt_kfs_kept;

                            {
                                std::scoped_lock lock(target_map.mutex, sub_map.mutex);
                                auto register_kf = [&](uint64_t key, const std::shared_ptr<engine::Keyframe>& kf,
                                                       std::vector<std::shared_ptr<engine::Keyframe>>& keep) -> uint32_t {
                                    if (auto it = item_index.find(key); it != item_index.end())
                                        return it->second;
                                    const uint32_t idx = uint32_t(batch_items.size());
                                    batch_items.push_back({kf->descriptors, uint32_t(kf->observations.size())});
                                    item_index[key] = idx;
                                    keep.push_back(kf);
                                    return idx;
                                };
                                for (const auto& c : candidates) {
                                    const auto skf = sub_map.getKeyframe(c.sub_kf);
                                    const auto tkf = target_map.getKeyframe(c.tgt_kf);
                                    if (!skf || !tkf || skf->observations.empty() || tkf->observations.empty() ||
                                        skf->descriptors.size() != skf->observations.size() * kRootSiftDim ||
                                        tkf->descriptors.size() != tkf->observations.size() * kRootSiftDim)
                                        continue;
                                    const uint32_t a = register_kf((1ULL << 63) | c.sub_kf, skf, sub_kfs_kept);
                                    const uint32_t b = register_kf(uint64_t(c.tgt_kf), tkf, tgt_kfs_kept);
                                    batch_pairs.push_back({a, b});
                                }
                            }

                            SiftMatchConfig mcfg;
                            mcfg.max_ratio = relaxed_retrieval ? 0.85f : 0.80f;
                            mcfg.max_distance = relaxed_retrieval ? 0.78f : 0.72f;
                            mcfg.cross_check = true;
                            mcfg.min_num_matches = relaxed_retrieval ? 4 : 6;
                            const auto matches = matchSiftGpuBatch(batch_items, batch_pairs, mcfg);

                            // 3. Geometric Sim(3)/SE(3) verification over candidate pairs.
                            std::scoped_lock lock(target_map.mutex, sub_map.mutex);
                            std::vector<PooledSeamPairInput> pooled_inputs;
                            pooled_inputs.reserve(candidates.size());
                            size_t pair_cursor = 0;
                            for (const auto& c : candidates) {
                                const auto skf = sub_map.getKeyframe(c.sub_kf);
                                const auto tkf = target_map.getKeyframe(c.tgt_kf);
                                if (!skf || !tkf || skf->observations.empty() || tkf->observations.empty() ||
                                    skf->descriptors.size() != skf->observations.size() * kRootSiftDim ||
                                    tkf->descriptors.size() != tkf->observations.size() * kRootSiftDim)
                                    continue;
                                if (pair_cursor >= matches.size())
                                    break;
                                const auto& raw = matches[pair_cursor++];
                                if (raw.size() >= 3)
                                    pooled_inputs.push_back({tkf.get(), skf.get(), &raw});
                                if (raw.size() < options.min_inliers)
                                    continue;
                                auto seam = verifySeamPair(target_camera, sub.camera, *tkf, *skf,
                                                           target_map, sub_map, raw, pair_opts);
                                if (seam.valid && seam_consistent_with_gps(seam)) {
                                    if (!best_seam.valid || seam.inliers > best_seam.inliers ||
                                        (seam.inliers == best_seam.inliers && seam.median_err_px < best_seam.median_err_px)) {
                                        best_seam = seam;
                                    }
                                    all_seams.push_back(std::move(seam));
                                }
                            }
                            if (!best_seam.valid && relaxed_retrieval && pooled_inputs.size() >= 2) {
                                const bool auto_intr =
                                    hasUnrefinedAutoMonoCamera(target_camera) || hasUnrefinedAutoMonoCamera(sub.camera);
                                const double pooled_thresh =
                                    auto_intr ? std::max(pair_opts.reprojection_threshold_px, 10.0)
                                              : std::max(pair_opts.reprojection_threshold_px, 7.5);
                                auto pooled_seams = verifyPooledSeam(
                                    target_camera, sub.camera, target_map, sub_map,
                                    pooled_inputs, pair_opts, pooled_thresh);
                                // Independent monocular initializations can use very different units.
                                // Only retry failed multi-view consensus, with the strict pixel gate.
                                if (pooled_seams.empty() && !pair_opts.fix_scale && !have_gps_prior &&
                                    (!target_camera.isRig() || !sub.camera.isRig())) {
                                    pooled_seams = verifyPooledSeam(
                                        target_camera, sub.camera, target_map, sub_map,
                                        pooled_inputs, pair_opts, pair_opts.reprojection_threshold_px, 50.0);
                                }
                                if (!pooled_seams.empty() && seam_consistent_with_gps(pooled_seams.front())) {
                                    best_seam = pooled_seams.front();
                                    all_seams = std::move(pooled_seams);
                                }
                            } else if (best_seam.valid && pooled_inputs.size() >= 2) {
                                // Pool correspondences across all candidate pairs around the orbit and refine
                                // S_ts in bidirectional 2D pixel space so a single background-dominated seam
                                // cannot lock in a rigid foreground translation bias. verifyPooledSeam compares
                                // the pooled candidate against best_seam.S_target_from_sub on the same pooled
                                // correspondence set using deduplicated landmark support + robust pixel loss.
                                auto pooled_seams = verifyPooledSeam(
                                    target_camera, sub.camera, target_map, sub_map,
                                    pooled_inputs, pair_opts, pair_opts.reprojection_threshold_px,
                                    20.0, &best_seam.S_target_from_sub);
                                if (!pooled_seams.empty() && seam_consistent_with_gps(pooled_seams.front())) {
                                    best_seam = pooled_seams.front();
                                    all_seams = std::move(pooled_seams);
                                }
                            }
                        }
                        if (!best_seam.valid) {
                            if (have_gps_prior) {
                                gps_seeded = true;
                                LOG_INFO("Merged multi-video submap {} using GPS ENU alignment prior (scale={:.3f}); cross-clip visual enrichment will refine seam",
                                         si, S_gps_ts.s);
                            } else {
                                continue; // Retry in a later pass after other submaps attach!
                            }
                        }
                    }

                    // 4. Fuse submap into target_map under lock: remap IDs, warp poses & landmarks, fuse duplicates.
                    // Keep the scoped_lock in its own block so sub_map.mutex is unlocked before
                    // releasing sub.map below.
                    const engine::Sim3 S_ts =
                        best_seam.valid ? best_seam.S_target_from_sub : (gps_seeded ? S_gps_ts : engine::Sim3{});
                    {
                        std::scoped_lock lock(target_map.mutex, sub_map.mutex);

                        // Register submap's calibrations/rig bodies into target_camera.
                        std::unordered_map<uint8_t, uint8_t> cam_idx_remap;
                        std::unordered_map<uint8_t, uint8_t> sensor_idx_remap;
                        if (target_empty) {
                            target_camera = sub.camera;
                        } else if (!target_camera.isRig() && !sub.camera.isRig()) {
                            for (unsigned m = 0; m < sub.camera.monoCameraCount(); ++m) {
                                cam_idx_remap[uint8_t(m)] = target_camera.addMonoCalibration(sub.camera.monoCalibration(m));
                            }
                        } else if ((target_camera.isHybrid() || sub.camera.isHybrid() ||
                                    target_camera.isRig() != sub.camera.isRig()) &&
                                   !target_camera.isMultiCameraRig() && !sub.camera.isMultiCameraRig()) {
                            // Hybrid rig + mono or multi-body dual-fisheye merge: promote target_camera
                            // to hybrid mode so each 360 rig keeps its rigid 2-lens body and each mono
                            // camera registers as a 1-sensor body with identity extrinsics.
                            const bool target_was_mono = !target_camera.isRig();
                            if (!target_camera.isHybrid()) {
                                target_camera = target_camera.toHybrid();
                                if (target_was_mono) {
                                    // Existing pure-mono keyframes stored spatial lookup in grids[0];
                                    // rebuild per-sensor grids so hybrid sensor lookups always match.
                                    for (const uint32_t tkid : target_map.keyframe_order) {
                                        const auto tkf = target_map.getKeyframe(tkid);
                                        if (!tkf || tkf->erased)
                                            continue;
                                        const unsigned ns = target_camera.sensorForMonoSlot(tkf->mono_camera_index);
                                        for (auto& obs : tkf->observations)
                                            obs.sensor = static_cast<uint8_t>(ns);
                                        tkf->grids.clear();
                                        tkf->ensureGridCount(size_t(ns) + 1);
                                        tkf->grids[ns].build(tkf->observations, ns, target_camera.width(ns),
                                                             target_camera.height(ns));
                                    }
                                    for (auto& trec : target_map.trajectory) {
                                        const unsigned ns = target_camera.sensorForMonoSlot(trec.mono_camera_index);
                                        for (auto& anc : trec.anchors)
                                            anc.sensor = static_cast<uint8_t>(ns);
                                    }
                                }
                            }
                            if (!sub.camera.isRig()) {
                                for (unsigned m = 0; m < sub.camera.monoCameraCount(); ++m) {
                                    const auto [nb, ns] = target_camera.addHybridMonoCamera(
                                        sub.camera.monoCalibration(m), &sub.camera.monoInitialCalibration(m));
                                    cam_idx_remap[uint8_t(m)] = nb;
                                    sensor_idx_remap[uint8_t(m)] = static_cast<uint8_t>(ns);
                                }
                            } else if (!sub.camera.isHybrid()) {
                                for (size_t b = 0; b < sub.camera.rigBodyCount(); ++b) {
                                    const auto [nb, ns0] = target_camera.addHybridRigBody(sub.camera.rigBodyOptions(b));
                                    cam_idx_remap[static_cast<uint8_t>(b)] = nb;
                                    sensor_idx_remap[static_cast<uint8_t>(2 * b)] = static_cast<uint8_t>(ns0);
                                    sensor_idx_remap[static_cast<uint8_t>(2 * b + 1)] = static_cast<uint8_t>(ns0 + 1);
                                }
                            } else {
                                for (size_t b = 0; b < sub.camera.bodyCount(); ++b) {
                                    const uint8_t old_b = static_cast<uint8_t>(b);
                                    const auto [os_begin, os_end] = sub.camera.activeSensorRange(old_b);
                                    if (sub.camera.bodyIsDualFisheye(old_b)) {
                                        const auto [nb, ns0] = target_camera.addHybridRigBody(
                                            sub.camera.rigBodyOptions(sub.camera.bodyRigIndex(old_b)));
                                        cam_idx_remap[old_b] = nb;
                                        for (unsigned os = os_begin; os < os_end; ++os)
                                            sensor_idx_remap[static_cast<uint8_t>(os)] =
                                                static_cast<uint8_t>(ns0 + (os - os_begin));
                                    } else {
                                        const unsigned mslot = static_cast<unsigned>(sub.camera.bodyMonoSlot(old_b));
                                        const auto [nb, ns] = target_camera.addHybridMonoCamera(
                                            sub.camera.monoCalibration(mslot),
                                            &sub.camera.monoInitialCalibration(mslot));
                                        cam_idx_remap[old_b] = nb;
                                        for (unsigned os = os_begin; os < os_end; ++os)
                                            sensor_idx_remap[static_cast<uint8_t>(os)] = static_cast<uint8_t>(ns);
                                    }
                                }
                            }
                        }

                        std::unordered_map<uint32_t, uint32_t> kf_id_remap;
                        kf_id_remap.reserve(sub_map.keyframes.size());
                        uint32_t merged_root = 1;
                        if (best_seam.valid) {
                            if (const auto tkf = target_map.getKeyframe(best_seam.target_kf_id))
                                merged_root = tkf->spanning_root;
                        } else if (gps_seeded && !target_map.keyframe_order.empty()) {
                            if (const auto tkf = target_map.getKeyframe(target_map.keyframe_order.front()))
                                merged_root = tkf->spanning_root;
                        }

                        // Clone & add keyframes with transformed poses.
                        for (const uint32_t old_kf_id : sub_map.keyframe_order) {
                            const auto old_kf = sub_map.getKeyframe(old_kf_id);
                            if (!old_kf)
                                continue;
                            auto new_kf = std::make_shared<engine::Keyframe>(*old_kf);
                            new_kf->pose_cw = transformPoseBySim3(old_kf->pose_cw, S_ts);
                            if (!target_camera.isRig()) {
                                if (auto it = cam_idx_remap.find(old_kf->mono_camera_index); it != cam_idx_remap.end())
                                    new_kf->mono_camera_index = it->second;
                                // Keep mono obs.sensor synchronized with mono_camera_index; mono keyframes
                                // keep their prebuilt spatial grid in grids[0].
                                for (auto& obs : new_kf->observations)
                                    obs.sensor = new_kf->mono_camera_index;
                            } else if (target_camera.isHybrid() && !cam_idx_remap.empty()) {
                                if (auto it = cam_idx_remap.find(old_kf->mono_camera_index); it != cam_idx_remap.end())
                                    new_kf->mono_camera_index = it->second;
                                for (auto& obs : new_kf->observations) {
                                    const uint8_t old_s =
                                        sub.camera.isRig() ? obs.sensor : old_kf->mono_camera_index;
                                    if (auto sit = sensor_idx_remap.find(old_s); sit != sensor_idx_remap.end())
                                        obs.sensor = sit->second;
                                }
                                const auto [s_begin, s_end] =
                                    target_camera.activeSensorRange(new_kf->mono_camera_index);
                                new_kf->grids.clear();
                                new_kf->ensureGridCount(s_end);
                                for (unsigned s = s_begin; s < s_end; ++s) {
                                    if (target_camera.usesSensor(s)) {
                                        new_kf->grids[s].build(new_kf->observations, s, target_camera.width(s),
                                                               target_camera.height(s));
                                    }
                                }
                            }
                            new_kf->landmark_ids.assign(old_kf->observations.size(), 0);
                            new_kf->covisibility.clear();
                            new_kf->ordered_covisibles.clear();
                            new_kf->spanning_children.clear();
                            new_kf->loop_edges.clear();
                            new_kf->spanning_parent = 0;
                            new_kf->spanning_root = merged_root;
                            new_kf->compacted = false;
                            auto added = target_map.addKeyframe(new_kf);
                            kf_id_remap[old_kf_id] = added->id;
                            const uint32_t sub_tag =
                                out_kf_to_submap ? (0x40000000u ^ uint32_t(new_kf->clip_id)) : uint32_t(si);
                            kf_to_submap[added->id] = sub_tag;
                            if (out_kf_to_submap)
                                (*out_kf_to_submap)[added->id] = sub_tag;
                        }

                        // Reconstruct internal spanning tree, re-rooting at the matched seam keyframe
                        // when attaching to a non-empty target map so the unified spanning tree stays
                        // fully connected and acyclic even when the seam hits a non-root submap keyframe.
                        std::unordered_map<uint32_t, uint32_t> remapped_parent;
                        remapped_parent.reserve(kf_id_remap.size());
                        for (const uint32_t old_kf_id : sub_map.keyframe_order) {
                            const auto old_kf = sub_map.getKeyframe(old_kf_id);
                            const auto it_new = kf_id_remap.find(old_kf_id);
                            if (!old_kf || it_new == kf_id_remap.end())
                                continue;
                            uint32_t parent_new = 0;
                            if (old_kf->spanning_parent != 0) {
                                if (const auto pit = kf_id_remap.find(old_kf->spanning_parent); pit != kf_id_remap.end())
                                    parent_new = pit->second;
                            }
                            remapped_parent[it_new->second] = parent_new;
                        }
                        if (best_seam.valid) {
                            if (const auto sit = kf_id_remap.find(best_seam.sub_kf_id); sit != kf_id_remap.end()) {
                                std::vector<uint32_t> chain;
                                std::unordered_set<uint32_t> seen;
                                uint32_t cur = sit->second;
                                while (cur != 0 && seen.insert(cur).second) {
                                    chain.push_back(cur);
                                    const auto pit = remapped_parent.find(cur);
                                    cur = (pit != remapped_parent.end()) ? pit->second : 0;
                                }
                                for (size_t ci = chain.size(); ci-- > 1;) {
                                    remapped_parent[chain[ci]] = chain[ci - 1];
                                }
                                remapped_parent[sit->second] = best_seam.target_kf_id;
                            }
                        }
                        for (const auto& [new_id, parent_id] : remapped_parent) {
                            if (parent_id == 0)
                                continue;
                            auto new_kf = target_map.getKeyframe(new_id);
                            auto parent_kf = target_map.getKeyframe(parent_id);
                            if (!new_kf || !parent_kf)
                                continue;
                            new_kf->spanning_parent = parent_id;
                            parent_kf->spanning_children.insert(new_id);
                        }

                        // Clone & transform landmarks and attach observations.
                        std::unordered_map<uint32_t, uint32_t> lm_id_remap;
                        lm_id_remap.reserve(sub_map.landmarks.size());
                        for (const auto& [old_lm_id, old_lm] : sub_map.landmarks) {
                            if (!old_lm || old_lm->erased || !old_lm->position.allFinite())
                                continue;
                            const Eigen::Vector3d new_pos = S_ts * old_lm->position;
                            if (!new_pos.allFinite())
                                continue;
                            uint32_t new_creator = 0;
                            if (const auto cit = kf_id_remap.find(old_lm->created_kf_id); cit != kf_id_remap.end())
                                new_creator = cit->second;
                            auto new_lm = target_map.createLandmark(new_pos, new_creator, old_lm->color);
                            new_lm->descriptor = old_lm->descriptor;
                            lm_id_remap[old_lm_id] = new_lm->id;
                            for (const auto& [okf, oidx] : old_lm->observations) {
                                const auto kit = kf_id_remap.find(okf);
                                if (kit != kf_id_remap.end())
                                    target_map.addObservation(kit->second, oidx, new_lm->id);
                            }
                            target_map.updateLandmarkGeometry(*new_lm);
                        }

                        // Append transformed trajectory records with remapped tracking anchors.
                        const auto sub_resolved = sub_map.resolveTrajectoryPoses();
                        bool pending_segment_break = true;
                        for (size_t ti = 0; ti < sub_map.trajectory.size(); ++ti) {
                            const auto& rec = sub_map.trajectory[ti];
                            if (rec.pruned) {
                                pending_segment_break = pending_segment_break || rec.starts_segment;
                                continue;
                            }
                            const bool starts_seg = pending_segment_break || rec.starts_segment;
                            pending_segment_break = false;
                            const engine::SE3 world_pose = transformPoseBySim3(sub_resolved[ti], S_ts);
                            uint32_t new_ref = 0;
                            if (const auto rit = kf_id_remap.find(rec.ref_kf_id); rit != kf_id_remap.end())
                                new_ref = rit->second;
                            uint8_t new_cam = rec.mono_camera_index;
                            if (!target_camera.isRig() || (target_camera.isHybrid() && !cam_idx_remap.empty())) {
                                if (const auto cit = cam_idx_remap.find(rec.mono_camera_index); cit != cam_idx_remap.end())
                                    new_cam = cit->second;
                            }
                            std::vector<engine::TrackedPoseAnchor> remapped_anchors;
                            if (!rec.anchors.empty()) {
                                remapped_anchors.reserve(rec.anchors.size());
                                for (const auto& a : rec.anchors) {
                                    uint32_t lid = a.lm_id;
                                    for (int hop = 0; hop < 32; ++hop) {
                                        const auto rep = sub_map.landmark_replacements.find(lid);
                                        if (rep == sub_map.landmark_replacements.end() || rep->second == lid)
                                            break;
                                        lid = rep->second;
                                    }
                                    if (const auto lit = lm_id_remap.find(lid); lit != lm_id_remap.end()) {
                                        auto copy = a;
                                        copy.lm_id = lit->second;
                                        if (!target_camera.isRig()) {
                                            copy.sensor = new_cam;
                                        } else if (target_camera.isHybrid() && !sensor_idx_remap.empty()) {
                                            const uint8_t old_s =
                                                sub.camera.isRig() ? a.sensor : rec.mono_camera_index;
                                            if (const auto sit = sensor_idx_remap.find(old_s);
                                                sit != sensor_idx_remap.end())
                                                copy.sensor = sit->second;
                                        }
                                        remapped_anchors.push_back(copy);
                                    }
                                }
                            }
                            const engine::TrackedPoseMeta meta{rec.source_local_timestamp, rec.source_pts,
                                                               rec.source_image_width, rec.source_image_height,
                                                               rec.display_rotation, rec.sharpness,
                                                               rec.source_image_path, rec.source_mask_path};
                            target_map.recordTrackedPose(rec.frame_id, rec.timestamp, new_ref, world_pose,
                                                         starts_seg, rec.clip_id, new_cam, &meta,
                                                         std::move(remapped_anchors));
                        }

                        // Append internal provenance links.
                        for (const auto& prov : sub_map.provenance) {
                            const auto ita = kf_id_remap.find(prov.kf_a);
                            const auto itb = kf_id_remap.find(prov.kf_b);
                            if (ita != kf_id_remap.end() && itb != kf_id_remap.end()) {
                                target_map.recordProvenance(ita->second, prov.obs_a, itb->second, prov.obs_b,
                                                            prov.origin, prov.sigma_a, prov.sigma_b);
                            }
                        }

                        // Fuse duplicate landmarks across verified seam pairs and nearby projected landmarks.
                        std::unordered_set<uint32_t> touched_kfs;
                        std::unordered_set<uint32_t> seam_modified_lms;
                        for (const auto& [old_id, new_id] : kf_id_remap)
                            touched_kfs.insert(new_id);

                        // Compute submap anchor center in target frame so secondary seams in all_seams
                        // are checked for geometric consistency against best_seam before fusing landmarks.
                        Eigen::Vector3d best_seam_sub_center_tgt = Eigen::Vector3d::Zero();
                        double sub_depth_scale_tgt = 3.0;
                        if (best_seam.valid) {
                            if (const auto bkf = sub_map.getKeyframe(best_seam.sub_kf_id))
                                best_seam_sub_center_tgt = S_ts * bkf->pose_cw.center();
                            std::vector<double> dsamples;
                            dsamples.reserve(256);
                            for (const uint32_t old_kf_id : sub_map.keyframe_order) {
                                const auto okf = sub_map.getKeyframe(old_kf_id);
                                if (!okf || okf->erased)
                                    continue;
                                for (size_t i = 0; i < okf->landmark_ids.size() && dsamples.size() < 256; i += 16) {
                                    if (const uint32_t lid = okf->landmark_ids[i]; lid != 0) {
                                        if (const auto lm = sub_map.getLandmark(lid); lm && !lm->erased) {
                                            const double d = (okf->pose_cw * lm->position).norm() * S_ts.s;
                                            if (std::isfinite(d) && d > 1e-3)
                                                dsamples.push_back(d);
                                        }
                                    }
                                }
                                if (dsamples.size() >= 256)
                                    break;
                            }
                            if (!dsamples.empty()) {
                                const size_t mid = dsamples.size() / 2;
                                std::nth_element(dsamples.begin(), dsamples.begin() + mid, dsamples.end());
                                sub_depth_scale_tgt = std::max(0.25, dsamples[mid]);
                            }
                        }

                        for (const auto& seam : all_seams) {
                            const auto skf_it = kf_id_remap.find(seam.sub_kf_id);
                            if (skf_it == kf_id_remap.end())
                                continue;
                            const uint32_t new_sub_kf_id = skf_it->second;
                            const auto skf = target_map.getKeyframe(new_sub_kf_id);
                            const auto tkf = target_map.getKeyframe(seam.target_kf_id);
                            if (!skf || !tkf)
                                continue;
                            if (best_seam.valid &&
                                (seam.sub_kf_id != best_seam.sub_kf_id || seam.target_kf_id != best_seam.target_kf_id)) {
                                constexpr double kRadToDeg = 180.0 / std::numbers::pi;
                                const double d_rot =
                                    Eigen::AngleAxisd(seam.S_target_from_sub.R * S_ts.R.transpose()).angle() * kRadToDeg;
                                const double s_ratio = seam.S_target_from_sub.s / std::max(1e-6, S_ts.s);
                                if (!std::isfinite(d_rot) || d_rot > 25.0 ||
                                    !std::isfinite(s_ratio) || s_ratio < 0.75 || s_ratio > 1.35) {
                                    continue;
                                }
                                if (const auto old_skf = sub_map.getKeyframe(seam.sub_kf_id)) {
                                    const Eigen::Vector3d c_sub = old_skf->pose_cw.center();
                                    const Eigen::Vector3d c_by_best = S_ts * c_sub;
                                    const Eigen::Vector3d c_by_seam = seam.S_target_from_sub * c_sub;
                                    const double span = (c_by_best - best_seam_sub_center_tgt).norm();
                                    const double max_disp = std::max(0.5 * sub_depth_scale_tgt, 0.35 * span);
                                    const double disp = (c_by_seam - c_by_best).norm();
                                    if (!std::isfinite(disp) || disp > max_disp)
                                        continue;
                                }
                            }
                            skf->loop_edges.insert(tkf->id);
                            tkf->loop_edges.insert(skf->id);
                            skf->loop_anchor = true;
                            tkf->loop_anchor = true;
                            touched_kfs.insert(tkf->id);

                            for (const auto& [sub_obs, tgt_obs] : seam.matched_obs) {
                                if (sub_obs >= skf->landmark_ids.size() || tgt_obs >= tkf->landmark_ids.size())
                                    continue;
                                const uint32_t sub_lm = skf->landmark_ids[sub_obs];
                                const uint32_t tgt_lm = tkf->landmark_ids[tgt_obs];
                                if (tgt_lm != 0 && sub_lm != 0 && tgt_lm != sub_lm) {
                                    if (target_map.getLandmark(sub_lm) && target_map.getLandmark(tgt_lm)) {
                                        target_map.replaceLandmark(sub_lm, tgt_lm);
                                        ++report.landmarks_fused;
                                    }
                                } else if (tgt_lm != 0 && sub_lm == 0) {
                                    if (addObservationIfNotDuplicate(target_map, target_camera, *skf, sub_obs, tgt_lm)) {
                                        seam_modified_lms.insert(tgt_lm);
                                        ++report.landmarks_fused;
                                    }
                                }
                                target_map.recordProvenance(tkf->id, tgt_obs, skf->id, sub_obs,
                                                            engine::LinkOrigin::Loop,
                                                            tkf->observations[tgt_obs].sigma_px,
                                                            skf->observations[sub_obs].sigma_px);
                            }

                            // Projection-guided landmark fusion across the seam keyframe.
                            for (size_t oi = 0; oi < tkf->landmark_ids.size(); ++oi) {
                                const uint32_t tgt_lm_id = tkf->landmark_ids[oi];
                                if (tgt_lm_id == 0)
                                    continue;
                                const auto lm = target_map.getLandmark(tgt_lm_id);
                                if (!lm)
                                    continue;
                                const Eigen::Vector3d p_rig = skf->pose_cw * lm->position;
                                const auto [s_begin, s_end] = target_camera.activeSensorRange(skf->mono_camera_index);
                                for (unsigned s = s_begin; s < s_end; ++s) {
                                    if (!target_camera.usesSensor(s))
                                        continue;
                                    Eigen::Vector2d uv;
                                    if (!target_camera.projectRig(s, p_rig, uv, true, 3.0))
                                        continue;
                                    const int hit = searchGridForDescriptor(
                                        *skf, target_camera.isRig() ? s : 0u, uv, options.fuse_radius_px,
                                        lm->descriptor.data(), kFuseMatchDot, 0.85);
                                    if (hit < 0)
                                        continue;
                                    const uint32_t cur_lm = skf->landmark_ids[size_t(hit)];
                                    if (cur_lm == 0) {
                                        if (addObservationIfNotDuplicate(target_map, target_camera, *skf, uint32_t(hit), tgt_lm_id)) {
                                            seam_modified_lms.insert(tgt_lm_id);
                                            ++report.landmarks_fused;
                                        }
                                    } else if (cur_lm != tgt_lm_id) {
                                        if (target_map.getLandmark(cur_lm) && target_map.getLandmark(tgt_lm_id)) {
                                            target_map.replaceLandmark(cur_lm, tgt_lm_id);
                                            ++report.landmarks_fused;
                                        }
                                    }
                                    break;
                                }
                            }
                            ++report.seam_matches;
                        }

                        for (const uint32_t lid : seam_modified_lms) {
                            if (const auto lm = target_map.getLandmark(lid); lm && !lm->erased)
                                target_map.updateLandmarkGeometry(*lm);
                        }

                        for (const uint32_t kid : touched_kfs)
                            target_map.updateCovisibility(kid);
                        target_map.advanceWarpEpoch();
                        target_map.bumpGeometryVersion();
                    }

                    if (release_merged_submaps)
                        sub.map.reset();

                    merged_flags[si] = 1;
                    ++report.submaps_merged;
                    progress = true;
                }
                if (progress) {
                    relaxed_retrieval = false;
                    continue;
                }
                if (relaxed_retrieval)
                    break;
                bool any_remaining = false;
                for (size_t si = 0; si < submaps.size(); ++si) {
                    if (!merged_flags[si] && submaps[si].map && submaps[si].map->numKeyframes() > 0) {
                        any_remaining = true;
                        break;
                    }
                }
                if (!any_remaining)
                    break;
                relaxed_retrieval = true;
            }

            if (out_merged_flags)
                *out_merged_flags = merged_flags;

            // Collect any submaps that did not attach individually to target_map.
            std::vector<size_t> disconnected_indices;
            for (size_t si = 0; si < submaps.size(); ++si) {
                if (!merged_flags[si] && submaps[si].map && submaps[si].map->numKeyframes() > 0)
                    disconnected_indices.push_back(si);
            }

            // 4b. Secondary cluster consolidation and cluster-to-target bridge.
            // Multi-camera or multi-pass captures with wide lateral baseline between passes often merge
            // cleanly within each pass while individual clips fail to clear single-pair seam thresholds
            // across passes (especially before auto-estimated intrinsics converge). Consolidating
            // disconnected submaps into coherent secondary clusters and refining auto-estimated
            // intrinsics on both sides unlocks cluster-to-cluster pooled multi-pair alignment.
            if (allow_cluster_rescue && !disconnected_indices.empty() && report.submaps_merged > 0 &&
                !stop.stop_requested()) {
                const bool target_has_auto = hasUnrefinedAutoMonoCamera(target_camera);
                if (disconnected_indices.size() >= 2 || (options.run_global_ba && target_has_auto)) {
                    const double pre_ba_budget = std::min(2.5, 0.15 * options.global_ba_budget_seconds);
                    bool target_pre_ba_ran = false;
                    if (options.run_global_ba && target_has_auto && pre_ba_budget > 0.25) {
                        unifyAutoEstimatedCameras(target_map, target_camera);
                        std::vector<unsigned> pre_auto_cams;
                        const size_t n_cams = target_camera.monoCameraCount();
                        std::vector<size_t> kf_counts(n_cams, 0);
                        {
                            std::lock_guard lock(target_map.mutex);
                            for (const uint32_t kid : target_map.keyframe_order) {
                                if (const auto kf = target_map.getKeyframe(kid);
                                    kf && !kf->erased && !target_camera.bodyIsDualFisheye(kf->mono_camera_index)) {
                                    const size_t mslot = target_camera.bodyMonoSlot(kf->mono_camera_index);
                                    if (mslot < n_cams)
                                        ++kf_counts[mslot];
                                }
                            }
                        }
                        for (unsigned ci = 0; ci < unsigned(n_cams); ++ci) {
                            if (target_camera.monoCalibration(ci).isAutoEstimated() && kf_counts[ci] >= 6)
                                pre_auto_cams.push_back(ci);
                        }
                        if (!pre_auto_cams.empty()) {
                            const auto pre_st = runMergedGlobalBaPass(
                                target_map, target_camera, options, kf_to_submap,
                                pre_ba_budget, 20, 6, pre_auto_cams, stop);
                            target_pre_ba_ran = pre_st.applied;
                        }
                    }

                    // Partition disconnected submaps into internally merged secondary clusters.
                    std::vector<size_t> pool_indices = disconnected_indices;
                    std::vector<TrackedSubmap> secondary_clusters;
                    std::vector<std::vector<size_t>> cluster_members;
                    std::vector<size_t> cluster_kf_counts;
                    while (!pool_indices.empty() && !stop.stop_requested()) {
                        std::vector<TrackedSubmap> pool;
                        pool.reserve(pool_indices.size());
                        for (const size_t idx : pool_indices)
                            pool.push_back(std::move(submaps[idx]));

                        TrackedSubmap cluster;
                        cluster.submap_id = pool.front().submap_id;
                        cluster.clip_id = pool.front().clip_id;
                        cluster.camera = pool.front().camera;
                        cluster.map = std::make_unique<engine::SlamMap>();

                        SubmapMergeOptions c_opts = options;
                        c_opts.run_global_ba = options.run_global_ba && pre_ba_budget > 0.25 && pool.size() >= 2 &&
                                               hasUnrefinedAutoMonoCamera(cluster.camera);
                        c_opts.global_ba_budget_seconds = pre_ba_budget;
                        std::vector<uint8_t> c_flags;
                        // Keep source submaps intact until the secondary cluster actually bridges into target_map.
                        (void)mergeSubmapsImpl(
                            *cluster.map, cluster.camera, pool, c_opts, stop,
                            /*allow_cluster_rescue=*/false, /*start_relaxed=*/false, nullptr, &c_flags,
                            /*release_merged_submaps=*/false);

                        std::vector<size_t> next_pool_indices;
                        std::vector<size_t> members;
                        for (size_t k = 0; k < pool.size(); ++k) {
                            const size_t orig_idx = pool_indices[k];
                            submaps[orig_idx] = std::move(pool[k]);
                            if (k < c_flags.size() && c_flags[k])
                                members.push_back(orig_idx);
                            else
                                next_pool_indices.push_back(orig_idx);
                        }
                        if (members.empty())
                            break;
                        const size_t cluster_kfs = cluster.map ? cluster.map->numKeyframes() : 0;
                        if (cluster_kfs > 0 && (members.size() >= 2 || target_pre_ba_ran)) {
                            secondary_clusters.push_back(std::move(cluster));
                            cluster_members.push_back(std::move(members));
                            cluster_kf_counts.push_back(cluster_kfs);
                        }
                        pool_indices = std::move(next_pool_indices);
                    }

                    if (!secondary_clusters.empty() && !stop.stop_requested()) {
                        SubmapMergeOptions bridge_opts = options;
                        bridge_opts.run_global_ba = false;
                        std::vector<uint8_t> bridged_flags;
                        const auto bridge_rep = mergeSubmapsImpl(
                            target_map, target_camera, secondary_clusters, bridge_opts, stop,
                            /*allow_cluster_rescue=*/false, /*start_relaxed=*/true, &kf_to_submap, &bridged_flags,
                            /*release_merged_submaps=*/true);
                        report.seam_matches += bridge_rep.seam_matches;
                        report.landmarks_fused += bridge_rep.landmarks_fused;
                        for (size_t ci = 0; ci < secondary_clusters.size(); ++ci) {
                            if (ci < bridged_flags.size() && bridged_flags[ci]) {
                                for (const size_t orig_idx : cluster_members[ci]) {
                                    if (release_merged_submaps)
                                        submaps[orig_idx].map.reset();
                                    merged_flags[orig_idx] = 1;
                                    ++report.submaps_merged;
                                }
                                LOG_INFO("Merged multi-video secondary cluster ({} submap(s), {} KFs) into primary map",
                                         cluster_members[ci].size(), cluster_kf_counts[ci]);
                            }
                        }
                    }
                }
            }

            // Count any submaps that still shared zero geometric overlap with the merged map.
            // Never classify unattempted merges on cancellation as geometrically disconnected.
            for (size_t si = 0; si < submaps.size(); ++si) {
                if (!merged_flags[si] && !empty_flags[si]) {
                    if (stop.stop_requested()) {
                        ++report.submaps_cancelled;
                    } else {
                        ++report.submaps_disconnected;
                        report.disconnected_clip_ids.push_back(submaps[si].clip_id);
                        report.disconnected_submap_ids.push_back(submaps[si].submap_id);
                    }
                }
            }

            // 5. Joint multi-pass Global BA and cross-submap covisibility enrichment across the unified map.
            if (options.run_global_ba && report.submaps_merged > 0 && !stop.stop_requested()) {
                const size_t total_merged_kfs = [&] {
                    std::lock_guard lock(target_map.mutex);
                    return target_map.numKeyframes();
                }();
                const double total_budget = computeAdaptiveMergedBaBudgetSeconds(
                    total_merged_kfs, options.global_ba_budget_seconds);
                // Track strictly BA solver wall-clock time so cross-clip SIFT/PnP enrichment never
                // steals time from Global BA passes 2 and 3.
                double ba_solver_elapsed_s = 0.0;
                auto remaining_budget = [&] {
                    return std::max(0.0, total_budget - ba_solver_elapsed_s);
                };
                if (total_budget > options.global_ba_budget_seconds + 0.5) {
                    LOG_INFO("Merged multi-video Global BA adaptive budget: {:.1f}s for {} keyframes (base {:.1f}s)",
                             total_budget, total_merged_kfs, options.global_ba_budget_seconds);
                }
                unifyAutoEstimatedCameras(target_map, target_camera);
                std::vector<unsigned> auto_cam_indices;
                std::vector<unsigned> embedded_cam_indices;
                if ((!target_camera.isRig() || target_camera.isHybrid()) && target_camera.monoCameraCount() > 0) {
                    const size_t n_cams = target_camera.monoCameraCount();
                    std::vector<size_t> kf_counts(n_cams, 0);
                    {
                        std::lock_guard lock(target_map.mutex);
                        for (const uint32_t kid : target_map.keyframe_order) {
                            if (const auto kf = target_map.getKeyframe(kid);
                                kf && !kf->erased && !target_camera.bodyIsDualFisheye(kf->mono_camera_index)) {
                                const size_t mslot = target_camera.bodyMonoSlot(kf->mono_camera_index);
                                if (mslot < n_cams)
                                    ++kf_counts[mslot];
                            }
                        }
                    }
                    for (unsigned ci = 0; ci < unsigned(n_cams); ++ci) {
                        const Calibration& cal = target_camera.monoCalibration(ci);
                        if (cal.isAutoEstimated() && kf_counts[ci] >= 6)
                            auto_cam_indices.push_back(ci);
                        else if (cal.isNominalEmbeddedFisheye() && kf_counts[ci] >= 10)
                            embedded_cam_indices.push_back(ci);
                    }
                    std::stable_sort(auto_cam_indices.begin(), auto_cam_indices.end(),
                                     [&](unsigned a, unsigned b) { return kf_counts[a] > kf_counts[b]; });
                    std::stable_sort(embedded_cam_indices.begin(), embedded_cam_indices.end(),
                                     [&](unsigned a, unsigned b) { return kf_counts[a] > kf_counts[b]; });
                }
                std::unordered_set<unsigned> rejected_intr_cams;
                const bool ba_budget_enabled = total_budget > 0.0;

                struct BaFallbackResult {
                    engine::BaStats stats;
                    MergedBaPassOutcome outcome;
                };

                auto run_ba_with_fallback = [&](double pass_budget, int max_iters, int second_iters,
                                                const std::vector<unsigned>& try_cams) -> BaFallbackResult {
                    BaFallbackResult res;
                    if (stop.stop_requested())
                        return res;
                    if (!(pass_budget > 0.2)) {
                        res.outcome.skipped_for_budget = ba_budget_enabled;
                        return res;
                    }
                    std::vector<unsigned> filtered;
                    filtered.reserve(try_cams.size());
                    for (const unsigned ci : try_cams) {
                        if (!rejected_intr_cams.contains(ci))
                            filtered.push_back(ci);
                    }
                    std::vector<unsigned> rejected;
                    bool solver_ran = false;
                    const auto pass_t0 = std::chrono::steady_clock::now();
                    res.stats = runMergedGlobalBaPass(
                        target_map, target_camera, options, kf_to_submap,
                        pass_budget, max_iters, second_iters, filtered, stop, &rejected, &solver_ran);
                    if (solver_ran) {
                        ba_solver_elapsed_s +=
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - pass_t0).count();
                    }
                    if (!rejected.empty() && !stop.stop_requested()) {
                        for (const unsigned ci : rejected)
                            rejected_intr_cams.insert(ci);
                        std::vector<unsigned> retry_cams;
                        for (const unsigned ci : filtered) {
                            if (!rejected_intr_cams.contains(ci))
                                retry_cams.push_back(ci);
                        }
                        const double retry_budget = std::min(pass_budget, remaining_budget());
                        if (retry_budget > 0.2) {
                            std::vector<unsigned> retry_rejected;
                            bool retry_solver_ran = false;
                            const auto retry_t0 = std::chrono::steady_clock::now();
                            res.stats = runMergedGlobalBaPass(
                                target_map, target_camera, options, kf_to_submap,
                                retry_budget, max_iters, second_iters, retry_cams, stop, &retry_rejected, &retry_solver_ran);
                            if (retry_solver_ran) {
                                ba_solver_elapsed_s +=
                                    std::chrono::duration<double>(std::chrono::steady_clock::now() - retry_t0).count();
                            }
                            for (const unsigned ci : retry_rejected)
                                rejected_intr_cams.insert(ci);
                            res.outcome.ran = retry_solver_ran && retry_rejected.empty();
                            res.outcome.budget_exhausted = res.outcome.ran && res.stats.budget_exhausted;
                        } else {
                            res.outcome.skipped_for_budget = true;
                        }
                    } else {
                        res.outcome.ran = solver_ran;
                        res.outcome.budget_exhausted = solver_ran && res.stats.budget_exhausted;
                    }
                    return res;
                };

                bool enrichment_skipped_for_budget = false;

                const auto pass1 = run_ba_with_fallback(total_budget * 0.35, 25, 8, auto_cam_indices);
                report.initial_ba_cost = pass1.stats.initial_cost;
                report.final_ba_cost = pass1.stats.final_cost;
                report.ba_applied = pass1.stats.applied;

                CrossClipEnrichStats enr1;
                if (!stop.stop_requested()) {
                    if (remaining_budget() > 0.25) {
                        enr1 = enrichCrossClipCovisibility(
                            target_map, target_camera, options, kf_to_submap,
                            /*max_pairs=*/768, /*allow_triangulate=*/false, stop);
                        report.landmarks_fused += enr1.landmarks_fused;
                        if (enr1.pairs_matched >= 32 && enr1.pairs_verified * 20 < enr1.pairs_matched) {
                            LOG_WARN("Merged multi-video cross-clip enrichment pass 1 had low verification: {}/{} verified pairs, +{} fused landmarks",
                                     enr1.pairs_verified, enr1.pairs_matched, enr1.landmarks_fused);
                        } else if (enr1.pairs_verified > 0) {
                            LOG_INFO("Merged multi-video cross-clip enrichment pass 1: {}/{} verified pairs, +{} fused landmarks",
                                     enr1.pairs_verified, enr1.pairs_matched, enr1.landmarks_fused);
                        }
                    } else if (ba_budget_enabled) {
                        enrichment_skipped_for_budget = true;
                    }
                }

                // Jointly optimize all auto-estimated cameras and per-body nominal embedded fisheye
                // cameras in one coupled Schur block after cross-clip fusion locks cross-body tracks.
                std::vector<unsigned> pass2_cams = auto_cam_indices;
                pass2_cams.insert(pass2_cams.end(), embedded_cam_indices.begin(), embedded_cam_indices.end());
                bool any_unrejected_pass2 = false;
                for (const unsigned ci : pass2_cams) {
                    if (!rejected_intr_cams.contains(ci)) {
                        any_unrejected_pass2 = true;
                        break;
                    }
                }
                BaFallbackResult pass2;
                if ((enr1.landmarks_fused > 0 || any_unrejected_pass2) && !stop.stop_requested()) {
                    if (remaining_budget() > 0.25) {
                        pass2 = run_ba_with_fallback(remaining_budget() * 0.65, 25, 8, pass2_cams);
                        if (pass2.stats.applied) {
                            report.final_ba_cost = pass2.stats.final_cost;
                            report.ba_applied = true;
                        }
                    } else if (ba_budget_enabled) {
                        pass2.outcome.skipped_for_budget = true;
                    }
                }

                BaFallbackResult pass3;
                if (!stop.stop_requested()) {
                    if (remaining_budget() > 0.25) {
                        const auto enr2 = enrichCrossClipCovisibility(
                            target_map, target_camera, options, kf_to_submap,
                            /*max_pairs=*/400, /*allow_triangulate=*/true, stop);
                        report.landmarks_fused += enr2.landmarks_fused;
                        if (enr2.landmarks_fused > 0 || enr2.landmarks_created > 0) {
                            LOG_INFO("Merged multi-video cross-clip enrichment pass 2: {}/{} verified pairs, +{} fused, +{} triangulated",
                                     enr2.pairs_verified, enr2.pairs_matched, enr2.landmarks_fused, enr2.landmarks_created);
                            const double rem = remaining_budget();
                            if (!stop.stop_requested()) {
                                if (rem > 0.25) {
                                    pass3 = run_ba_with_fallback(rem, 15, 6, {});
                                    if (pass3.stats.applied) {
                                        report.final_ba_cost = pass3.stats.final_cost;
                                        report.ba_applied = true;
                                    }
                                } else if (ba_budget_enabled) {
                                    pass3.outcome.skipped_for_budget = true;
                                }
                            }
                        }
                    } else if (ba_budget_enabled) {
                        enrichment_skipped_for_budget = true;
                    }
                }

                report.ba_budget_exhausted = summarizeMergedBaBudgetExhausted(
                    pass1.outcome, pass2.outcome, pass3.outcome,
                    enrichment_skipped_for_budget, stop.stop_requested());

                if (!stop.stop_requested()) {
                    std::lock_guard lock(target_map.mutex);
                    const auto rstats = target_map.refineTrajectoryAgainstMap(target_camera);
                    if (rstats.total_non_kf > 0) {
                        LOG_INFO("Merged multi-video non-KF refinement: refined {}/{} (fallback {}), median anchor error {:.2f}px -> {:.2f}px",
                                 rstats.refined, rstats.total_non_kf, rstats.fallback,
                                 rstats.median_err_before_px, rstats.median_err_after_px);
                    }
                }
            }

            report.merge_seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - merge_start).count();
            return report;
        }
    } // namespace

    double computeAdaptiveSubmapBaBudgetSeconds(const size_t keyframe_count,
                                                const double session_budget_seconds) noexcept {
        if (!std::isfinite(session_budget_seconds) || session_budget_seconds <= 0.0)
            return 0.0;
        const double max_submap = std::min(25.0, session_budget_seconds * 0.35);
        if (keyframe_count <= 150)
            return std::min(3.5, max_submap);
        const double scaled = 3.5 + 0.02 * double(keyframe_count - 150);
        return std::min(scaled, max_submap);
    }

    double computeAdaptiveMergedBaBudgetSeconds(const size_t total_keyframes,
                                                const double requested_budget_seconds) noexcept {
        constexpr double kAdaptiveMergedBaCapSeconds = 900.0;
        if (!std::isfinite(requested_budget_seconds) || requested_budget_seconds <= 0.0)
            return 0.0;
        if (total_keyframes <= 400 || requested_budget_seconds < 30.0)
            return requested_budget_seconds;
        const double scaled = requested_budget_seconds + 0.08 * double(total_keyframes - 400);
        return std::max(requested_budget_seconds, std::min(kAdaptiveMergedBaCapSeconds, scaled));
    }

    bool summarizeMergedBaBudgetExhausted(
        const MergedBaPassOutcome& pass1,
        const MergedBaPassOutcome& pass2,
        const MergedBaPassOutcome& pass3,
        const bool enrichment_skipped_for_budget,
        const bool cancelled) noexcept {
        if (cancelled)
            return false;
        if (enrichment_skipped_for_budget ||
            pass1.skipped_for_budget ||
            pass2.skipped_for_budget ||
            pass3.skipped_for_budget) {
            return true;
        }
        bool exhausted = false;
        for (const auto& pass : {pass1, pass2, pass3}) {
            if (pass.ran)
                exhausted = pass.budget_exhausted;
        }
        return exhausted;
    }

    SubmapMergeReport mergeSubmaps(
        engine::SlamMap& target_map,
        engine::CameraModel& target_camera,
        std::vector<TrackedSubmap>& submaps,
        const SubmapMergeOptions& options,
        const std::stop_token stop) {
        return mergeSubmapsImpl(
            target_map, target_camera, submaps, options, stop,
            /*allow_cluster_rescue=*/true, /*start_relaxed=*/false, nullptr, nullptr,
            /*release_merged_submaps=*/true);
    }

    ParallelSubmapResult runParallelSubmapTracking(
        const std::vector<VideoChunkPlan>& chunks,
        const Options& options,
        const int worker_count,
        const std::stop_token stop,
        const std::function<void(size_t, size_t, const std::string&)>& on_progress,
        std::shared_ptr<const io::video::VideoStreamColorTable> resolved_video_colors,
        const ParallelSubmapLiveCallbacks* live) {
        ParallelSubmapResult out;
        out.merged_map = std::make_unique<engine::SlamMap>();
        if (chunks.empty())
            return out;

        const size_t workers = static_cast<size_t>(std::clamp(worker_count, 1, std::min<int>(4, int(chunks.size()))));
        out.workers_used = workers;

        std::vector<TrackedSubmap> submaps(chunks.size());
        std::vector<std::unordered_map<uint64_t, core::Tensor>> worker_thumbs(chunks.size());
        std::vector<std::unordered_map<uint64_t, core::Tensor>> worker_masks(chunks.size());
        std::vector<ParallelSubmapResult::ImagePaths> worker_img_paths(chunks.size());
        // Declared before the worker threads so unwinding joins them before cleanup.
        // Never sweep the caller's directory, even when it was empty on entry.
        struct WorkerImages {
            std::filesystem::path directory;
            ~WorkerImages() {
                if (directory.empty())
                    return;
                try {
                    std::error_code ec;
                    core::native_fs::remove_all(directory, ec);
                    if (ec)
                        LOG_WARN("Cannot discard provisional SLAM images in {}: {}", core::path_to_utf8(directory), ec.message());
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): report to stderr if cleanup or logging throws during unwinding.
                    (void)std::fputs("Cannot discard provisional SLAM images\n", stderr);
                }
            }
        } images;
        if (!options.camera_image_directory.empty()) {
            core::native_fs::create_directories(options.camera_image_directory);
            auto dir = options.camera_image_directory / ("parallel-" + core::generate_uuid_v4().to_string());
            if (!core::native_fs::create_directory(dir))
                throw std::filesystem::filesystem_error("create_directory", dir, std::make_error_code(std::errc::file_exists));
            images.directory = std::move(dir);
        }
        std::atomic<size_t> next_chunk{0};
        std::mutex progress_mutex;
        size_t completed_chunks = 0;
        std::atomic<size_t> frame_attempts{0};
        std::atomic<size_t> total_sky_rejected{0};
        std::mutex err_mutex;
        std::mutex diag_mutex;
        bool any_chunk_diag = false;
        bool all_chunks_hw = true;
        std::exception_ptr first_error;

        const bool live_preview_enabled = live != nullptr && live->preview_enabled && options.render_live_preview;

        // Shared lifetime-managed live follow/status state so async UI follow clicks can NEVER
        // use-after-free stack locals during teardown, cancellation, or exceptions — and external
        // callbacks ALWAYS run with zero locks held so re-entrant setFollowedSubmap() cannot deadlock.
        struct ParallelFollowState {
            std::mutex mutex;
            std::condition_variable drain_cv;
            size_t active_dispatches = 0;
            bool closed = false;
            bool preview_enabled = false;
            size_t completed_count = 0;
            std::vector<SubmapWorkerStatus> statuses;
            std::vector<std::optional<Snapshot>> completed_previews;
            std::vector<size_t> completed_preview_bytes;
            std::vector<uint64_t> completed_preview_order;
            size_t total_preview_bytes = 0;
            uint64_t preview_order_seq = 0;
            int auto_followed_chunk = -1;
            int requested_chunk = -1;
            int displayed_chunk = -1;
            bool pinned_completed_click = false;
            uint64_t follow_generation = 0;
            uint64_t preview_publish_seq = 0;
            uint64_t status_publish_seq = 0;
            std::function<void(const std::vector<SubmapWorkerStatus>&, int, int, const std::string&, double,
                               const std::string&, uint64_t, uint64_t)>
                on_status;
            std::function<void(int, int, const std::string&, const Snapshot&, uint64_t, uint64_t)> on_live_preview;

            struct DispatchGuard {
                std::shared_ptr<ParallelFollowState> state;
                bool active = false;
                ~DispatchGuard() {
                    if (!active || !state)
                        return;
                    std::lock_guard lock(state->mutex);
                    if (state->active_dispatches > 0)
                        --state->active_dispatches;
                    if (state->active_dispatches == 0)
                        state->drain_cv.notify_all();
                }
            };

            [[nodiscard]] std::string formatLabelLocked(const int chunk_idx) const {
                if (chunk_idx < 0 || static_cast<size_t>(chunk_idx) >= statuses.size())
                    return {};
                const auto& st = statuses[static_cast<size_t>(chunk_idx)];
                if (!st.take_label.empty())
                    return st.take_label + " · " + st.clip_label;
                if (st.take_group_index >= 0)
                    return std::format("Group {} · {}", st.take_group_index + 1, st.clip_label);
                return st.clip_label;
            }

            [[nodiscard]] double computeOverallProgressLocked() const {
                if (statuses.empty())
                    return 0.0;
                double sum = 0.0;
                for (const auto& st : statuses)
                    sum += double(std::clamp(st.progress, 0.0f, 1.0f));
                return 0.92 * (sum / double(statuses.size()));
            }

            // Resolves which chunk index should actively stream live updates right now.
            [[nodiscard]] int resolveTargetChunkLocked() {
                if (requested_chunk >= 0 && static_cast<size_t>(requested_chunk) < statuses.size()) {
                    const auto st = statuses[static_cast<size_t>(requested_chunk)].state;
                    if (st == SubmapWorkerState::Tracking || st == SubmapWorkerState::Queued ||
                        pinned_completed_click) {
                        return requested_chunk;
                    }
                    // Requested active worker finished without an explicit post-completion pin:
                    // auto-advance to another Tracking worker if available.
                    for (size_t i = 0; i < statuses.size(); ++i) {
                        if (statuses[i].state == SubmapWorkerState::Tracking) {
                            requested_chunk = -1;
                            auto_followed_chunk = int(i);
                            ++follow_generation;
                            return auto_followed_chunk;
                        }
                    }
                    return requested_chunk;
                }
                if (auto_followed_chunk >= 0 && static_cast<size_t>(auto_followed_chunk) < statuses.size() &&
                    statuses[static_cast<size_t>(auto_followed_chunk)].state == SubmapWorkerState::Tracking) {
                    return auto_followed_chunk;
                }
                for (size_t i = 0; i < statuses.size(); ++i) {
                    if (statuses[i].state == SubmapWorkerState::Tracking) {
                        if (auto_followed_chunk != int(i)) {
                            auto_followed_chunk = int(i);
                            ++follow_generation;
                        }
                        return auto_followed_chunk;
                    }
                }
                if (displayed_chunk >= 0 && static_cast<size_t>(displayed_chunk) < statuses.size())
                    return displayed_chunk;
                for (size_t i = statuses.size(); i-- > 0;) {
                    if (statuses[i].state == SubmapWorkerState::Done ||
                        statuses[i].state == SubmapWorkerState::Merging) {
                        if (auto_followed_chunk != int(i)) {
                            auto_followed_chunk = int(i);
                            ++follow_generation;
                        }
                        return auto_followed_chunk;
                    }
                }
                return -1;
            }

            void storeCompletedPreviewLocked(const size_t idx, Snapshot snap) {
                if (!preview_enabled || idx >= completed_previews.size())
                    return;
                constexpr size_t kMaxCompletedPreviewBytes = 48u * 1024u * 1024u;
                constexpr size_t kMaxSinglePreviewBytes = 16u * 1024u * 1024u;
                compactCompletedPreviewSnapshot(snap, kMaxSinglePreviewBytes);
                const size_t sz = estimatePreviewSnapshotBytes(snap);
                if (completed_previews[idx].has_value()) {
                    total_preview_bytes =
                        total_preview_bytes >= completed_preview_bytes[idx]
                            ? (total_preview_bytes - completed_preview_bytes[idx])
                            : 0;
                    completed_previews[idx].reset();
                    completed_preview_bytes[idx] = 0;
                }
                if (sz > kMaxCompletedPreviewBytes)
                    return;

                // Strictly enforce total_preview_bytes <= kMaxCompletedPreviewBytes:
                // evict oldest non-displayed entries first, then displayed entry if still over budget.
                auto evict_oldest = [&](const bool allow_displayed) -> bool {
                    size_t victim = SIZE_MAX;
                    uint64_t oldest = UINT64_MAX;
                    for (size_t i = 0; i < completed_previews.size(); ++i) {
                        if (i == idx || !completed_previews[i].has_value())
                            continue;
                        if (!allow_displayed && int(i) == displayed_chunk)
                            continue;
                        if (completed_preview_order[i] < oldest) {
                            oldest = completed_preview_order[i];
                            victim = i;
                        }
                    }
                    if (victim == SIZE_MAX)
                        return false;
                    total_preview_bytes =
                        total_preview_bytes >= completed_preview_bytes[victim]
                            ? (total_preview_bytes - completed_preview_bytes[victim])
                            : 0;
                    completed_previews[victim].reset();
                    completed_preview_bytes[victim] = 0;
                    return true;
                };
                while (total_preview_bytes + sz > kMaxCompletedPreviewBytes) {
                    if (!evict_oldest(/*allow_displayed=*/false) && !evict_oldest(/*allow_displayed=*/true))
                        return;
                }

                completed_previews[idx] = std::move(snap);
                completed_preview_bytes[idx] = sz;
                completed_preview_order[idx] = ++preview_order_seq;
                total_preview_bytes += sz;
            }
        };

        auto follow_state = std::make_shared<ParallelFollowState>();
        follow_state->preview_enabled = live_preview_enabled;
        follow_state->statuses.resize(chunks.size());
        follow_state->completed_previews.resize(chunks.size());
        follow_state->completed_preview_bytes.assign(chunks.size(), 0);
        follow_state->completed_preview_order.assign(chunks.size(), 0);
        if (live) {
            follow_state->on_status = live->on_status;
            follow_state->on_live_preview = live_preview_enabled ? live->on_live_preview : nullptr;
            if (live->get_followed_submap)
                follow_state->requested_chunk = live->get_followed_submap();
        }
        for (size_t i = 0; i < chunks.size(); ++i) {
            auto& st = follow_state->statuses[i];
            st.clip_index = static_cast<uint32_t>(chunks[i].clip_index);
            st.chunk_index = static_cast<uint32_t>(chunks[i].chunk_index);
            st.clip_label = !chunks[i].clip_label.empty()
                                ? chunks[i].clip_label
                                : core::path_to_utf8(chunks[i].path.filename());
            st.take_group_index = chunks[i].take_group_index;
            st.take_label = chunks[i].take_label;
            st.state = SubmapWorkerState::Queued;
        }

        auto emit_status_snapshot = [follow_state](const std::string& msg) {
            std::vector<SubmapWorkerStatus> copy;
            int displayed_idx = -1;
            int requested_idx = -1;
            std::string displayed_label;
            double prog = 0.0;
            uint64_t st_gen = 0;
            uint64_t st_seq = 0;
            std::function<void(const std::vector<SubmapWorkerStatus>&, int, int, const std::string&, double,
                               const std::string&, uint64_t, uint64_t)>
                cb;
            ParallelFollowState::DispatchGuard guard{follow_state, false};
            {
                std::lock_guard lock(follow_state->mutex);
                if (follow_state->closed || !follow_state->on_status)
                    return;
                ++follow_state->active_dispatches;
                guard.active = true;
                (void)follow_state->resolveTargetChunkLocked();
                displayed_idx = follow_state->displayed_chunk;
                requested_idx = follow_state->requested_chunk;
                displayed_label = follow_state->formatLabelLocked(displayed_idx);
                prog = follow_state->computeOverallProgressLocked();
                copy = follow_state->statuses;
                st_gen = follow_state->follow_generation;
                st_seq = ++follow_state->status_publish_seq;
                cb = follow_state->on_status;
            }
            cb(copy, displayed_idx, requested_idx, displayed_label, prog, msg, st_gen, st_seq);
        };

        if (live && live->set_completed_follow_handler) {
            std::weak_ptr<ParallelFollowState> weak_state = follow_state;
            live->set_completed_follow_handler([weak_state](const int requested_chunk) {
                auto fs = weak_state.lock();
                if (!fs)
                    return;
                std::optional<Snapshot> cached;
                std::vector<SubmapWorkerStatus> copy;
                int displayed_idx = -1;
                int effective_req = -1;
                std::string displayed_label;
                double prog = 0.0;
                uint64_t pub_gen = 0;
                uint64_t pub_preview_seq = 0;
                uint64_t pub_status_seq = 0;
                std::function<void(int, int, const std::string&, const Snapshot&, uint64_t, uint64_t)> preview_cb;
                std::function<void(const std::vector<SubmapWorkerStatus>&, int, int, const std::string&, double,
                                   const std::string&, uint64_t, uint64_t)>
                    status_cb;
                ParallelFollowState::DispatchGuard guard{fs, false};
                {
                    std::lock_guard lock(fs->mutex);
                    if (fs->closed)
                        return;
                    ++fs->active_dispatches;
                    guard.active = true;
                    ++fs->follow_generation;
                    if (requested_chunk < 0) {
                        fs->requested_chunk = -1;
                        fs->pinned_completed_click = false;
                    } else if (static_cast<size_t>(requested_chunk) < fs->statuses.size()) {
                        fs->requested_chunk = requested_chunk;
                        const auto wst = fs->statuses[static_cast<size_t>(requested_chunk)].state;
                        const bool has_completed_preview =
                            (wst == SubmapWorkerState::Done || wst == SubmapWorkerState::Merging) &&
                            fs->completed_previews[static_cast<size_t>(requested_chunk)].has_value();
                        fs->pinned_completed_click = has_completed_preview;
                        if (has_completed_preview) {
                            cached = fs->completed_previews[static_cast<size_t>(requested_chunk)];
                            fs->displayed_chunk = requested_chunk;
                        }
                        // Note: if the clicked chunk is Queued (no geometry yet), do NOT overwrite
                        // displayed_chunk or displayed_label until that worker actually publishes geometry!
                    }
                    displayed_idx = fs->displayed_chunk;
                    effective_req = fs->requested_chunk;
                    displayed_label = fs->formatLabelLocked(displayed_idx);
                    prog = fs->computeOverallProgressLocked();
                    copy = fs->statuses;
                    pub_gen = fs->follow_generation;
                    preview_cb = fs->on_live_preview;
                    status_cb = fs->on_status;
                    if (cached && preview_cb)
                        pub_preview_seq = ++fs->preview_publish_seq;
                    if (status_cb)
                        pub_status_seq = ++fs->status_publish_seq;
                }
                if (cached && preview_cb)
                    preview_cb(displayed_idx, effective_req, displayed_label, *cached, pub_gen, pub_preview_seq);
                if (status_cb)
                    status_cb(copy, displayed_idx, effective_req, displayed_label, prog, {}, pub_gen, pub_status_seq);
            });
        }
        struct ClearFollowHandlerGuard {
            const ParallelSubmapLiveCallbacks* cb = nullptr;
            std::shared_ptr<ParallelFollowState> state;
            ~ClearFollowHandlerGuard() {
                // 1. Unregister handler so no new clicks start.
                if (cb && cb->set_completed_follow_handler)
                    cb->set_completed_follow_handler({});
                // 2. Mark closed, wait for any in-flight lock-free callback dispatch to drain,
                //    then drop callbacks and cached previews safely.
                if (state) {
                    std::unique_lock lock(state->mutex);
                    state->closed = true;
                    state->drain_cv.wait(lock, [&] { return state->active_dispatches == 0; });
                    state->on_status = {};
                    state->on_live_preview = {};
                    state->completed_previews.clear();
                    state->total_preview_bytes = 0;
                }
            }
        } clear_follow_handler_guard{live, follow_state};

        emit_status_snapshot(std::format("Tracking {} submaps across {} workers", chunks.size(), workers));

        VideoOptions base_vopts;
        base_vopts.decoder = options.decoder == "software" ? VideoDecoder::Software
                             : options.decoder == "nvdec"  ? VideoDecoder::NVDEC
                                                           : VideoDecoder::Auto;
        base_vopts.allow_cpu_fallback = options.decoder != "nvdec";
        base_vopts.color_matrix = options.color_matrix == "bt709"   ? VideoColorMatrix::BT709
                                  : options.color_matrix == "bt601" ? VideoColorMatrix::BT601
                                                                    : VideoColorMatrix::SoftwareDefault;
        base_vopts.causal_replay = false;
        base_vopts.color = options.color;
        base_vopts.resolved_colors = std::move(resolved_video_colors);
        base_vopts.sequence_fps = std::max(1.0, options.target_fps);

        struct ClipFisheyeProbeCache {
            std::once_flag once;
            std::optional<AutoCircularFisheyeProbeResult> result;
            std::optional<Calibration> anycalib_calibration;
        };
        std::unordered_map<size_t, std::unique_ptr<ClipFisheyeProbeCache>> clip_fisheye_probes;
        struct ClipTelemetry {
            std::shared_ptr<const GpmfMetadata> gpmf;
            std::shared_ptr<const SrtMetadata> srt;
        };
        std::unordered_map<size_t, ClipTelemetry> clip_telemetry;
        std::optional<CaptureMotion::GpsOrigin> shared_gps_origin;
        bool has_rig_chunks = false;
        bool has_mono_chunks = false;
        for (const auto& ch : chunks) {
            if (ch.track_count >= 2)
                has_rig_chunks = true;
            else
                has_mono_chunks = true;
            if (ch.track_count < 2 && !clip_fisheye_probes.contains(ch.clip_index))
                clip_fisheye_probes.emplace(ch.clip_index, std::make_unique<ClipFisheyeProbeCache>());
            if (options.use_orientation && ch.track_count < 2 && !clip_telemetry.contains(ch.clip_index)) {
                ClipTelemetry tel;
                if (auto gpmf = readGpmfMetadata(ch.path, stop))
                    tel.gpmf = std::make_shared<const GpmfMetadata>(std::move(*gpmf));
                if (!tel.gpmf || tel.gpmf->gps.size() < 2) {
                    if (auto srt = readSrtMetadata(ch.path, stop))
                        tel.srt = std::make_shared<const SrtMetadata>(std::move(*srt));
                }
                if (!shared_gps_origin) {
                    if (tel.gpmf && tel.gpmf->gps.size() >= 2) {
                        for (const auto& g : tel.gpmf->gps) {
                            if (g.fix >= 2 && g.dop <= 15.0 && std::isfinite(g.lat_deg) && std::isfinite(g.lon_deg) &&
                                std::isfinite(g.alt_m) && std::abs(g.lat_deg) <= 90.0 && std::abs(g.lon_deg) <= 180.0 &&
                                (std::abs(g.lat_deg) > 1e-6 || std::abs(g.lon_deg) > 1e-6)) {
                                shared_gps_origin = CaptureMotion::GpsOrigin{g.lat_deg, g.lon_deg, g.alt_m};
                                break;
                            }
                        }
                    } else if (tel.srt && tel.srt->gps.size() >= 2) {
                        const auto& g = tel.srt->gps.front();
                        shared_gps_origin = CaptureMotion::GpsOrigin{g.lat_deg, g.lon_deg, g.alt_m};
                    }
                }
                clip_telemetry.emplace(ch.clip_index, std::move(tel));
            }
        }
        out.has_hybrid_clips = has_rig_chunks && has_mono_chunks;

        // Prepare shared CaptureMaskSpec for hybrid/rig chunks (running automatic operator masking
        // upfront on 2-track dual-fisheye clips when not already precomputed in Step 3).
        std::shared_ptr<const CaptureMaskSpec> effective_capture_masks =
            (options.capture_masks && !options.capture_masks->isFrozen())
                ? options.capture_masks->snapshot()
                : options.capture_masks;
        if (effective_capture_masks && effective_capture_masks->hasAutomaticMasks()) {
            out.operator_mask_status = effective_capture_masks->automatic_masks_partial
                                           ? OperatorMaskStatus::Partial
                                           : OperatorMaskStatus::Masked;
        }
        if (has_rig_chunks && options.operator_mask && !options.realtime &&
            !(effective_capture_masks && effective_capture_masks->hasAutomaticMasks()) &&
            !stop.stop_requested()) {
            emit_status_snapshot("Masking operator on 360° clips…");
            const double target_fps =
                (std::isfinite(options.target_fps) && options.target_fps > 0.0) ? options.target_fps : 30.0;
            std::vector<RigClipTimelineInfo> rig_timelines(chunks.size());
            std::vector<RigVideoOptions> rig_readers(chunks.size());
            double total_dur = 0.0;
            for (size_t ci = 0; ci < chunks.size() && !stop.stop_requested(); ++ci) {
                const auto& ch = chunks[ci];
                rig_timelines[ci].start_offset = ch.global_offset_s;
                rig_timelines[ci].start_frame = ch.clock.start_frame;
                rig_timelines[ci].fps = ch.clock.fps > 0.0 ? ch.clock.fps : target_fps;
                if (ch.track_count < 2) {
                    rig_timelines[ci].duration = 0.0;
                    rig_timelines[ci].frame_count = 0;
                    continue;
                }
                const auto clip_meta = readRecordingMetadata(ch.path, options.camera_vendor, stop);
                const auto& tracks = clip_meta.report.at("video_tracks");
                if (tracks.size() != 2)
                    continue;
                RigVideoOptions ropts;
                ropts.decoding = base_vopts;
                ropts.decoding.retain_cpu_preview = false;
                ropts.decoding.read_motion_metadata = false;
                if (options.packed_fisheye) {
                    ropts.packed_layout = options.packed_fisheye->layout;
                    ropts.reverse_packed_lenses = options.packed_fisheye->reverse_lenses;
                }
                configureRecordingRigInputs(ropts, clip_meta, ch.path, {0, 1});
                rig_readers[ci] = ropts;
                const double cdur = std::max(0.0, tracks[0].value("duration_seconds", clip_meta.report.value("duration_seconds", 0.0)));
                rig_timelines[ci].duration = cdur;
                rig_timelines[ci].frame_count = tracks[0].value("frame_count", size_t(0));
                if (cdur > 0.0)
                    rig_timelines[ci].frame_times = readRigPresentationTimes(ropts, stop);
                total_dur = std::max(total_dur, ch.global_offset_s + cdur);
            }
            const auto planned = planOperatorMaskSpans(
                rig_timelines, options.range, total_dur,
                std::max(0.0, options.range.in_time), target_fps, options.maximum_frames, nullptr);
            std::array<std::vector<CaptureMaskSpec::AutomaticMask>, 2> collected;
            size_t masked_clips = 0, partial_clips = 0, failed_clips = 0, missing_clips = 0, attempted_clips = 0;
            bool any_cancelled = false;
            for (size_t ci = 0; ci < chunks.size() && !stop.stop_requested(); ++ci) {
                if (chunks[ci].track_count < 2 || rig_timelines[ci].duration <= 0.0 ||
                    planned[ci].eligible_frames.empty())
                    continue;
                ++attempted_clips;
                auto found = findOperatorMasks(
                    rig_readers[ci], chunks[ci].clock, planned[ci], {true, true}, stop,
                    std::function<void(const OperatorMaskProgress&)>{});
                if (found.status == OperatorMaskStatus::Masked || found.status == OperatorMaskStatus::Partial) {
                    ++masked_clips;
                    if (found.status == OperatorMaskStatus::Partial)
                        ++partial_clips;
                    for (size_t l = 0; l < 2; ++l)
                        std::ranges::move(found.lenses[l], std::back_inserter(collected[l]));
                } else if (found.status == OperatorMaskStatus::Cancelled) {
                    any_cancelled = true;
                } else if (found.status == OperatorMaskStatus::MissingWeights) {
                    ++missing_clips;
                    break;
                } else if (found.status == OperatorMaskStatus::Failed) {
                    ++failed_clips;
                }
            }
            if (stop.stop_requested() || any_cancelled) {
                out.operator_mask_status = OperatorMaskStatus::Cancelled;
            } else if (masked_clips > 0) {
                auto masks = effective_capture_masks
                                 ? std::make_shared<CaptureMaskSpec>(*effective_capture_masks)
                                 : std::make_shared<CaptureMaskSpec>();
                if (!effective_capture_masks)
                    masks->lens_circle_radius_fraction = 0.0;
                masks->ensureLensCount(2);
                for (size_t l = 0; l < 2; ++l) {
                    std::ranges::move(collected[l], std::back_inserter(masks->automatic_masks[l]));
                    std::ranges::stable_sort(masks->automatic_masks[l], {}, &CaptureMaskSpec::AutomaticMask::frame);
                }
                masks->automatic_masks_in_calibrated_order = true;
                masks->automatic_masks_partial = (failed_clips > 0 || missing_clips > 0 || partial_clips > 0);
                masks->markFrozen();
                effective_capture_masks = std::move(masks);
                out.operator_mask_status = (failed_clips > 0 || missing_clips > 0 || partial_clips > 0)
                                               ? OperatorMaskStatus::Partial
                                               : OperatorMaskStatus::Masked;
            } else if (failed_clips > 0) {
                out.operator_mask_status = OperatorMaskStatus::Failed;
            } else if (missing_clips > 0) {
                out.operator_mask_status = OperatorMaskStatus::MissingWeights;
            } else if (attempted_clips > 0) {
                out.operator_mask_status = OperatorMaskStatus::NotFound;
            }
        }
        out.effective_capture_masks = effective_capture_masks;

        std::vector<std::optional<RigClipExportMeta>> worker_rig_meta(chunks.size());
        std::vector<std::unordered_map<uint64_t, std::array<int64_t, 2>>> worker_rig_pts(chunks.size());
        std::vector<std::unordered_map<uint64_t, uint64_t>> worker_rig_src_idx(chunks.size());

        auto probe_anycalib_for_clip = [&](const std::filesystem::path& clip_path, Calibration& cal) {
            if (!options.calibration.empty() || stop.stop_requested())
                return;
            if (!cal.source.starts_with("Automatic pinhole") || cal.isAutoCircularFisheye())
                return;
            if (cal.width < 64 || cal.height < 64)
                return;
            const double aspect =
                std::max(double(cal.width) / double(cal.height), double(cal.height) / double(cal.width));
            if (aspect > 2.15)
                return;
            std::filesystem::path calib_weights = options.calib_weights;
            if (calib_weights.empty())
                calib_weights = core::nn::models::defaultAnyCalibWeightsPath();
            std::error_code wec;
            if (calib_weights.empty() || !core::native_fs::is_regular_file(calib_weights, wec))
                return;
            try {
                VideoOptions probe_opts = base_vopts;
                probe_opts.causal_replay = false;
                probe_opts.retain_cpu_preview = false;
                probe_opts.color = io::video::VideoColorOptions::original();
                probe_opts.resolved_colors.reset();
                probe_opts.read_motion_metadata = false;
                Video probe(clip_path, /*max_width=*/512, stop, probe_opts);
                if (probe.width() < 64 || probe.height() < 64)
                    return;
                std::vector<VideoFrame> sample_frames;
                sample_frames.reserve(5);
                VideoFrame first_f;
                if (probe.next(first_f, 0.0) && first_f.rgb.is_valid())
                    sample_frames.push_back(std::move(first_f));
                const double dur = probe.duration();
                if (!stop.stop_requested() && std::isfinite(dur) && dur > 1.5) {
                    for (const double frac : {0.20, 0.40, 0.60, 0.80}) {
                        if (stop.stop_requested())
                            break;
                        try {
                            const double target_t = dur * frac;
                            probe.seek(target_t);
                            VideoFrame sf;
                            if (probe.next(sf, std::max(0.0, target_t - 0.1)) && sf.rgb.is_valid())
                                sample_frames.push_back(std::move(sf));
                        } catch (...) {
                            // LFS-CENSUS-OK(empty-catch): stop sampling optional probe frames if seeking fails on this container
                            break;
                        }
                    }
                }
                if (sample_frames.empty())
                    return;
                std::vector<core::Tensor> probe_chw_frames;
                probe_chw_frames.reserve(sample_frames.size());
                for (const auto& sf : sample_frames) {
                    if (stop.stop_requested())
                        break;
                    core::Tensor rgb_cpu = sf.rgb.device() == core::Device::CPU
                                               ? sf.rgb.contiguous()
                                               : sf.rgb.to(core::Device::CPU).contiguous();
                    if (rgb_cpu.ndim() != 3 || rgb_cpu.shape()[2] != 3 || rgb_cpu.dtype() != core::DataType::UInt8)
                        continue;
                    const int h = static_cast<int>(rgb_cpu.shape()[0]);
                    const int w = static_cast<int>(rgb_cpu.shape()[1]);
                    if (w < 64 || h < 64)
                        continue;
                    const unsigned quarter = depthQuarterTurnsForDisplayRotation(sf.display_rotation);
                    const glm::ivec2 rot_sz = depthRotatedSize(w, h, quarter);
                    const int rot_w = rot_sz.x, rot_h = rot_sz.y;
                    auto chw = core::Tensor::empty(
                        core::TensorShape{3, static_cast<size_t>(rot_h), static_cast<size_t>(rot_w)},
                        core::Device::CPU, core::DataType::Float32);
                    const auto* src = rgb_cpu.ptr<uint8_t>();
                    float* dst = chw.ptr<float>();
                    const size_t plane = static_cast<size_t>(rot_w) * static_cast<size_t>(rot_h);
                    constexpr float kInv255 = 1.0f / 255.0f;
                    for (int y = 0; y < h; ++y) {
                        for (int x = 0; x < w; ++x) {
                            const size_t si = (static_cast<size_t>(y) * size_t(w) + size_t(x)) * 3;
                            const size_t di = (quarter == 0)
                                                  ? (static_cast<size_t>(y) * size_t(w) + size_t(x))
                                                  : depthRotatedPixel(x, y, w, h, quarter);
                            dst[di] = float(src[si + 0]) * kInv255;
                            dst[plane + di] = float(src[si + 1]) * kInv255;
                            dst[2 * plane + di] = float(src[si + 2]) * kInv255;
                        }
                    }
                    probe_chw_frames.push_back(std::move(chw));
                }
                if (probe_chw_frames.empty())
                    return;
                const auto est = SlamGpuService::instance().estimateCalibration(
                    CalibProbeRequest{calib_weights, std::move(probe_chw_frames),
                                      /*fix_principal_point=*/true,
                                      stop,
                                      {}});
                if (est.valid && std::isfinite(est.focal_over_diag)) {
                    const double diag = std::hypot(double(cal.width), double(cal.height));
                    const double f_med = est.focal_over_diag * diag;
                    if (std::isfinite(f_med) && f_med >= 0.25 * diag && f_med <= 2.5 * diag) {
                        const double old_f = cal.fx;
                        cal.fx = f_med;
                        cal.fy = f_med;
                        if (est.has_radial_prior && std::isfinite(est.radial_k1)) {
                            cal.model = Calibration::Model::RadialTangential;
                            cal.k[0] = est.radial_k1;
                        }
                        cal.source =
                            "Automatic pinhole estimate (AnyCalib focal prior; provide calibration JSON for exact intrinsics)";
                        LOG_INFO("Multi-video AnyCalib auto-pinhole focal prior ({}x{}, {} view(s)): f {:.1f} -> {:.1f} px, k1={:.3f}",
                                 cal.width, cal.height, est.views_used, old_f, f_med,
                                 est.has_radial_prior ? est.radial_k1 : 0.0);
                    }
                }
            } catch (const std::exception& e) {
                LOG_DEBUG("Multi-video AnyCalib focal probe skipped: {}", e.what());
            }
        };

        auto remember_error = [&] {
            std::lock_guard lock(err_mutex);
            if (!first_error)
                first_error = std::current_exception();
        };
        auto worker_fn = [&] {
            TensorSift sift; // Lightweight SiftLease on shared SlamGpuService (zero VRAM duplication!)
            SkyMaskTracker sky_tracker(
                SkyMaskConfig{
                    .enabled = options.ignore_sky,
                    .cache_only = true,
                    .expected_lens_count = 1,
                    .weights = options.depth_weights,
                },
                stop);
            for (;;) {
                if (stop.stop_requested())
                    break;
                const size_t idx = next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (idx >= chunks.size())
                    break;
                const auto& chunk = chunks[idx];
                try {
                    sky_tracker.resetForClip();
                    {
                        std::lock_guard lock(follow_state->mutex);
                        follow_state->statuses[idx].state = SubmapWorkerState::Tracking;
                        follow_state->statuses[idx].progress = 0.01f;
                    }
                    emit_status_snapshot(std::format("Tracking {} submaps across {} workers", chunks.size(), workers));
                    if (chunk.track_count >= 2) {
                        // Dual-fisheye 360° rig submap worker (native RigVideo + RigFrontend + SlamEngine).
                        const auto clip_meta = readRecordingMetadata(chunk.path, options.camera_vendor, stop);
                        const auto& tracks = clip_meta.report.at("video_tracks");
                        if (tracks.size() != 2) {
                            throw std::runtime_error(std::format(
                                "Dual-fisheye submap worker expected 2 video tracks in '{}'",
                                core::path_to_utf8(chunk.path.filename())));
                        }
                        const auto sidecar = recordingRigSidecar(chunk.path);
                        std::error_code rig_ec;
                        const bool has_rig_file =
                            !sidecar.empty() && core::native_fs::is_regular_file(sidecar, rig_ec);
                        const std::filesystem::path calib_path =
                            !options.calibration.empty() ? options.calibration : sidecar;

                        rig::RigFrontendOptions rig_opts;
                        RigSelfCalibrationReport self_calib_report;
                        bool self_calibrated = false;
                        if (options.calibration.empty() && !has_rig_file) {
                            Options cal_opts = options;
                            cal_opts.video = chunk.path;
                            cal_opts.videos = {chunk.path};
                            cal_opts.capture_masks = effective_capture_masks;
                            cal_opts.start_timestamp = 0.0;
                            cal_opts.range = {};
                            auto sc = selfCalibrateDualFisheyeRig(cal_opts, clip_meta, chunk.clock, stop);
                            rig_opts = std::move(sc.cameras);
                            self_calib_report = std::move(sc.report);
                            self_calibrated = true;
                        } else {
                            rig_opts = loadRecordingRigConfiguration(clip_meta, calib_path, options.processing_width);
                        }

                        const auto track_indices = recordingRigTrackIndices(
                            clip_meta,
                            {rig_opts.cameras[0].video_stream_index, rig_opts.cameras[1].video_stream_index});
                        RigClipExportMeta rig_meta;
                        rig_meta.clock = chunk.clock;
                        rig_meta.tracks_swapped = (track_indices == std::array<size_t, 2>{1, 0});
                        rig_meta.operator_status = out.operator_mask_status;
                        for (unsigned lens = 0; lens < 2; ++lens) {
                            const auto& tr = tracks.at(track_indices[lens]);
                            rig_meta.stream_indices[lens] = tr.at("stream_index").get<int>();
                            rig_meta.track_paths[lens] = recordingTrackPath(tr, chunk.path);
                            rig_meta.source_width[lens] = tr.value("width", rig_opts.cameras[lens].calibration.width);
                            rig_meta.source_height[lens] = tr.value("height", rig_opts.cameras[lens].calibration.height);
                        }
                        rig_meta.frame_count = tracks[0].value("frame_count", size_t(0));
                        const double rig_dur_est = std::max(
                            0.0, tracks[0].value("duration_seconds", clip_meta.report.value("duration_seconds", 0.0)));

                        std::shared_ptr<const CaptureMaskSpec> clip_masks = effective_capture_masks;
                        if (rig_meta.tracks_swapped && clip_masks) {
                            auto remapped = std::make_shared<CaptureMaskSpec>(*clip_masks);
                            remapped->swapped_dual_lens_spans.push_back(
                                {chunk.clock.start_frame, chunk.clock.start_frame + rig_meta.frame_count});
                            remapped->markFrozen();
                            clip_masks = std::move(remapped);
                        }

                        RigVideoOptions reader_opts;
                        reader_opts.processing_width_per_camera = options.processing_width;
                        reader_opts.decoding = base_vopts;
                        if (options.packed_fisheye) {
                            reader_opts.packed_layout = options.packed_fisheye->layout;
                            reader_opts.reverse_packed_lenses = options.packed_fisheye->reverse_lenses;
                        }
                        configureRecordingRigInputs(reader_opts, clip_meta, chunk.path, track_indices);

                        RigVideo rig_video(reader_opts, stop);
                        rig::RigFrontend frontend(rig_opts);
                        engine::CameraModel cam_model = engine::CameraModel::fromRig(rig_opts);
                        engine::EngineConfig ecfg;
                        ecfg.enable_loop_closure = true;
                        ecfg.deterministic_ordered_mapping = true;
                        ecfg.final_global_ba_budget_seconds =
                            options.final_sparse_ba_budget_seconds > 0.0
                                ? std::min(3.5, options.final_sparse_ba_budget_seconds * 0.35)
                                : 0.0;
                        engine::SlamEngine eng(cam_model, ecfg, stop);

                        const double target_step = 1.0 / std::max(1.0, options.target_fps);
                        double next_t = chunk.local_start_s;
                        size_t local_frames = 0;
                        SubmapTrackingCounts counts;
                        SubmapTimeline timeline;
                        std::vector<double> local_rmse_samples;
                        local_rmse_samples.reserve(256);
                        std::array<core::Tensor, 2> sample_rgb_for_mask;
                        std::array<core::Tensor, 2> last_rig_preview;
                        uint64_t last_rig_src_frame = 0;
                        double last_rig_local_ts = 0.0;
                        std::array<size_t, 2> last_rig_lens_feats{0, 0};
                        engine::TrackingMetrics last_rig_tm;
                        auto last_live_pub = std::chrono::steady_clock::time_point{};
                        uint64_t last_follow_seq = 0;
                        auto build_rig_worker_snapshot = [&]() -> Snapshot {
                            Snapshot ws;
                            const auto& map = eng.map();
                            const double time_origin = chunk.global_offset_s + chunk.local_start_s;
                            ws.lens_count = 2;
                            ws.fisheye = true;
                            ws.active_video_index = chunk.clip_index;
                            ws.source_video_path = chunk.path;
                            ws.image_width = cam_model.width(0);
                            ws.image_height = cam_model.height(0);
                            ws.fx = cam_model.focal(0);
                            ws.fy = cam_model.focal(0);
                            ws.cx = 0.5 * double(ws.image_width);
                            ws.cy = 0.5 * double(ws.image_height);
                            ws.timestamp = std::max(0.0, last_rig_local_ts);
                            ws.duration = rig_dur_est;
                            ws.frames = local_frames;
                            ws.tracked_frames = counts.tracked;
                            ws.state = last_rig_tm.status == engine::TrackingStatus::Tracking ? "Tracking"
                                       : last_rig_tm.status == engine::TrackingStatus::Lost   ? "Lost"
                                                                                              : "Initializing";
                            ws.features = last_rig_lens_feats[0] + last_rig_lens_feats[1];
                            ws.lens_features = {uint64_t(last_rig_lens_feats[0]), uint64_t(last_rig_lens_feats[1])};
                            ws.inliers = last_rig_tm.inliers;
                            ws.lens_inliers = {uint64_t(last_rig_tm.inliers / 2),
                                               uint64_t(last_rig_tm.inliers - last_rig_tm.inliers / 2)};
                            ws.rmse = last_rig_tm.rmse_px;
                            ws.reprojection_median_px = last_rig_tm.rmse_px;
                            ws.image_rmse = last_rig_tm.rmse_px;
                            ws.loop_detection_enabled = true;
                            ws.loop_closures = eng.loopClosures();
                            for (const auto& r : eng.loopReceipts()) {
                                if (r.applied) {
                                    const double t0 = std::max(0.0, std::min(r.candidate_timestamp, r.current_timestamp) - time_origin);
                                    const double t1 = std::max(0.0, std::max(r.candidate_timestamp, r.current_timestamp) - time_origin);
                                    ws.loop_arcs.emplace_back(t0, t1);
                                }
                            }
                            ws.followed_submap_timeline = std::make_shared<const SubmapTimeline>(timeline);
                            ws.preview_source_frame_left = last_rig_src_frame;
                            ws.has_preview_source_frame_left = last_rig_preview[0].is_valid();
                            ws.preview_source_lens_left = 0;
                            ws.preview_source_frame_right = last_rig_src_frame;
                            ws.has_preview_source_frame_right = last_rig_preview[1].is_valid();
                            ws.preview_source_lens_right = 1;
                            if (last_rig_preview[0].is_valid())
                                ws.preview = last_rig_preview[0];
                            if (last_rig_preview[1].is_valid())
                                ws.preview_right = last_rig_preview[1];

                            std::vector<float> pts, cols;
                            {
                                std::lock_guard lock(map.mutex);
                                ws.map_version = map.geometry_version;
                                ws.map_warp_epoch = map.warp_epoch;
                                pts.reserve(map.landmarks.size() * 3);
                                cols.reserve(map.landmarks.size() * 3);
                                for (const auto& [lid, lm] : map.landmarks) {
                                    (void)lid;
                                    if (!lm || lm->erased || !lm->position.allFinite())
                                        continue;
                                    pts.push_back(float(lm->position.x()));
                                    pts.push_back(float(lm->position.y()));
                                    pts.push_back(float(lm->position.z()));
                                    cols.push_back(lm->color[0]);
                                    cols.push_back(lm->color[1]);
                                    cols.push_back(lm->color[2]);
                                }
                                ws.cameras.reserve(map.keyframe_order.size() + 2);
                                for (const uint32_t kid : map.keyframe_order) {
                                    const auto kf = map.getKeyframe(kid);
                                    if (!kf || kf->erased)
                                        continue;
                                    auto c = makeCameraSampleFromSE3(kf->pose_cw, kf->timestamp, kf->id);
                                    c.is_slam_keyframe = true;
                                    c.source_video_index = static_cast<uint32_t>(chunk.clip_index);
                                    c.source_video_path = chunk.path;
                                    c.spanning_root_id = kf->spanning_root;
                                    c.map_version = ws.map_version;
                                    ws.cameras.push_back(std::move(c));
                                }
                                ws.keyframes = ws.cameras.size();
                                const auto resolved = map.resolveTrajectoryPoses();
                                ws.trajectory.reserve(map.trajectory.size());
                                bool pending_break = false;
                                for (size_t ti = 0; ti < map.trajectory.size(); ++ti) {
                                    const auto& rec = map.trajectory[ti];
                                    if (rec.pruned) {
                                        pending_break = pending_break || rec.starts_segment;
                                        continue;
                                    }
                                    auto c = makeCameraSampleFromSE3(
                                        resolved[ti], std::max(0.0, rec.timestamp - time_origin),
                                        uint32_t(rec.frame_id & 0xFFFFFFFFULL));
                                    c.source_video_index = static_cast<uint32_t>(chunk.clip_index);
                                    c.starts_segment = pending_break || rec.starts_segment;
                                    pending_break = false;
                                    ws.trajectory.push_back(std::move(c));
                                }
                            }
                            if (last_rig_tm.pose_valid) {
                                auto live_c0 = makeCameraSampleFromSE3(last_rig_tm.pose_cw, ws.timestamp, UINT32_MAX);
                                live_c0.lens_index = 0;
                                ws.cameras.push_back(std::move(live_c0));
                            }
                            ws.map_points = pts.size() / 3;
                            ws.points = core::Tensor::empty({ws.map_points, 3}, core::Device::CPU);
                            ws.colors = core::Tensor::empty({ws.map_points, 3}, core::Device::CPU);
                            if (!pts.empty()) {
                                std::copy(pts.begin(), pts.end(), ws.points.ptr<float>());
                                std::copy(cols.begin(), cols.end(), ws.colors.ptr<float>());
                            }
                            return ws;
                        };
                        RigVideoFrame rvf;
                        while (!stop.stop_requested() && rig_video.next(rvf, next_t)) {
                            const double fts = chunk.global_offset_s + rvf.timestamp;
                            if (!std::isfinite(fts))
                                continue;
                            if (chunk.local_end_s > 0.0 && rvf.timestamp > chunk.local_end_s + kSubmapTimestampTolerance)
                                break;
                            if (options.maximum_frames &&
                                frame_attempts.fetch_add(1, std::memory_order_relaxed) >= options.maximum_frames)
                                break;
                            next_t = rvf.timestamp + target_step - 1e-4;
                            const uint64_t src_frame_idx =
                                rvf.reader_source_frame_index
                                    ? (chunk.clock.start_frame + *rvf.reader_source_frame_index)
                                    : (chunk.clock.start_frame +
                                       static_cast<uint64_t>(std::max<double>(
                                           0.0, std::llround(rvf.timestamp * std::max(1.0, chunk.clock.fps)))));
                            rvf.source_frame_index = src_frame_idx;

                            for (unsigned lens = 0; lens < 2; ++lens) {
                                auto& cam = rvf.cameras[lens];
                                if (!cam.rgb.is_valid() || cam.rgb.ndim() < 2)
                                    continue;
                                if (!sample_rgb_for_mask[lens].is_valid())
                                    sample_rgb_for_mask[lens] = cam.rgb.cpu().contiguous().clone();
                                if (clip_masks && clip_masks->hasExternalMasksForLens(lens)) {
                                    const int mh = static_cast<int>(cam.rgb.shape()[0]);
                                    const int mw = static_cast<int>(cam.rgb.shape()[1]);
                                    cam.mask = clip_masks->composeNativeValidMask(lens, src_frame_idx, mw, mh, cam.mask);
                                }
                            }

                            const auto rff = frontend.extract(rvf, stop);
                            engine::FrameData fd;
                            fd.frame_id = (uint64_t(idx) << 32) | uint64_t(local_frames);
                            fd.clip_id = uint32_t(chunk.clip_index);
                            fd.mono_camera_index = 0;
                            fd.timestamp = fts;
                            fd.source_local_timestamp = rvf.timestamp;
                            fd.source_pts = rvf.cameras[0].source_pts;
                            fd.video_stream_index = rig_meta.stream_indices[0];
                            fd.source_video_path = chunk.path;
                            fd.source_image_width = rig_meta.source_width[0];
                            fd.source_image_height = rig_meta.source_height[0];
                            fd.display_rotation = 0;
                            fd.ensureGridCount(2);

                            size_t total_obs = 0;
                            for (unsigned l = 0; l < 2; ++l)
                                total_obs += rff.lenses[l].observations.size();
                            fd.observations.reserve(total_obs);
                            fd.descriptors.resize(total_obs * kRootSiftDim);
                            size_t desc_write = 0;

                            for (unsigned lens = 0; lens < 2; ++lens) {
                                if (!cam_model.usesSensor(lens))
                                    continue;
                                const auto& lf = rff.lenses[lens];
                                const auto desc_bytes = lf.descriptors.uint8Bytes();
                                for (size_t i = 0; i < lf.observations.size(); ++i) {
                                    const auto& src = lf.observations[i];
                                    if (!src.calibration_valid)
                                        continue;
                                    engine::Observation obs;
                                    obs.pixel = src.pixel;
                                    obs.bearing_sensor = src.sensor_bearing;
                                    obs.rig_origin = src.rig_origin;
                                    obs.rig_dir = src.rig_direction;
                                    obs.octave = i < lf.keypoints.size() ? lf.keypoints[i].octave : 0;
                                    obs.sigma_px = 1.0f + 0.08f * float(std::clamp(obs.octave, 0, 9));
                                    obs.angle_deg = i < lf.keypoints.size() ? lf.keypoints[i].angle : 0.0f;
                                    obs.sensor = static_cast<uint8_t>(lens);
                                    obs.physical_group = src.physical_keypoint_index;
                                    obs.raw_index = uint32_t(i);
                                    obs.color = src.color;
                                    fd.observations.push_back(obs);
                                    std::memcpy(fd.descriptors.data() + desc_write * kRootSiftDim,
                                                desc_bytes.data() + src.descriptor_index * kRootSiftDim,
                                                kRootSiftDim);
                                    ++desc_write;
                                }
                                fd.grids[lens].build(fd.observations, lens, cam_model.width(lens), cam_model.height(lens));
                            }
                            fd.descriptors.resize(desc_write * kRootSiftDim);

                            const uint64_t fid = fd.frame_id;
                            const auto tm = eng.processFrame(fd);
                            counts.record(tm.status);
                            worker_rig_pts[idx][fid] = {rvf.cameras[0].source_pts, rvf.cameras[1].source_pts};
                            worker_rig_src_idx[idx][fid] = src_frame_idx;
                            last_rig_tm = tm;
                            last_rig_src_frame = src_frame_idx;
                            last_rig_local_ts = std::max(0.0, rvf.timestamp - chunk.local_start_s);
                            last_rig_lens_feats = {rff.lenses[0].observations.size(), rff.lenses[1].observations.size()};
                            if (live_preview_enabled) {
                                if (rvf.cameras[0].rgb.is_valid())
                                    last_rig_preview[0] = rvf.cameras[0].rgb.cpu().contiguous();
                                if (rvf.cameras[1].rgb.is_valid())
                                    last_rig_preview[1] = rvf.cameras[1].rgb.cpu().contiguous();
                            }
                            if (tm.pose_valid && std::isfinite(tm.rmse_px) && tm.rmse_px > 0.0) {
                                local_rmse_samples.push_back(tm.rmse_px);
                                if (local_rmse_samples.size() > 512)
                                    local_rmse_samples.erase(local_rmse_samples.begin());
                                if (timeline.fit_trace.empty() || last_rig_local_ts >= timeline.fit_trace.back().first + 0.20)
                                    timeline.fit_trace.emplace_back(last_rig_local_ts, tm.rmse_px);
                            }
                            if (tm.inserted_keyframe) {
                                if (tm.inserted_reference_timestamp && std::isfinite(*tm.inserted_reference_timestamp))
                                    timeline.keyframe_timestamps.push_back(
                                        std::max(0.0, *tm.inserted_reference_timestamp - (chunk.global_offset_s + chunk.local_start_s)));
                                timeline.keyframe_timestamps.push_back(last_rig_local_ts);
                            }
                            ++local_frames;

                            if (live) {
                                const auto now_tp = std::chrono::steady_clock::now();
                                const uint64_t cur_seq =
                                    live->get_follow_change_seq ? live->get_follow_change_seq() : 0;
                                const bool follow_switched = (cur_seq != last_follow_seq);
                                const double since_pub =
                                    last_live_pub == std::chrono::steady_clock::time_point{}
                                        ? 1e9
                                        : std::chrono::duration<double>(now_tp - last_live_pub).count();
                                const bool due = follow_switched || since_pub >= 0.50 ||
                                                 (tm.inserted_keyframe && since_pub >= 0.25);
                                if (due) {
                                    last_live_pub = now_tp;
                                    last_follow_seq = cur_seq;
                                    const double frac =
                                        rig_dur_est > 1e-3
                                            ? std::clamp(last_rig_local_ts / rig_dur_est, 0.01, 0.99)
                                            : 0.5;
                                    bool followed = false;
                                    uint64_t expected_gen = 0;
                                    {
                                        std::lock_guard lock(follow_state->mutex);
                                        auto& st = follow_state->statuses[idx];
                                        st.progress = float(frac);
                                        st.frames_processed = local_frames;
                                        st.keyframes = eng.map().numKeyframes();
                                        if (!local_rmse_samples.empty()) {
                                            auto tmp = local_rmse_samples;
                                            const size_t mid = tmp.size() / 2;
                                            std::nth_element(tmp.begin(), tmp.begin() + mid, tmp.end());
                                            st.median_reproj_px = tmp[mid];
                                            st.high_reproj_warning = (st.median_reproj_px > 2.5);
                                        }
                                        const int target_chunk = follow_state->resolveTargetChunkLocked();
                                        followed = live_preview_enabled && (target_chunk == int(idx));
                                        expected_gen = follow_state->follow_generation;
                                    }
                                    if (followed) {
                                        Snapshot ws = build_rig_worker_snapshot();
                                        int req_idx = -1;
                                        std::string label;
                                        uint64_t pub_gen = 0, pub_seq = 0;
                                        std::function<void(int, int, const std::string&, const Snapshot&, uint64_t, uint64_t)> cb;
                                        ParallelFollowState::DispatchGuard guard{follow_state, false};
                                        {
                                            std::lock_guard lock(follow_state->mutex);
                                            if (!follow_state->closed &&
                                                follow_state->follow_generation == expected_gen &&
                                                follow_state->resolveTargetChunkLocked() == int(idx) &&
                                                follow_state->on_live_preview) {
                                                follow_state->displayed_chunk = int(idx);
                                                req_idx = follow_state->requested_chunk;
                                                label = follow_state->formatLabelLocked(int(idx));
                                                pub_gen = follow_state->follow_generation;
                                                pub_seq = ++follow_state->preview_publish_seq;
                                                cb = follow_state->on_live_preview;
                                                ++follow_state->active_dispatches;
                                                guard.active = true;
                                            }
                                        }
                                        if (cb)
                                            cb(int(idx), req_idx, label, ws, pub_gen, pub_seq);
                                    }
                                    emit_status_snapshot(
                                        std::format("Tracking {} submaps across {} workers", chunks.size(), workers));
                                }
                            }
                        }

                        if (!stop.stop_requested()) {
                            const size_t pre_final_kfs = [&] {
                                std::lock_guard lock(eng.map().mutex);
                                return eng.map().numKeyframes();
                            }();
                            eng.setFinalGlobalBaBudgetSeconds(
                                computeAdaptiveSubmapBaBudgetSeconds(pre_final_kfs, options.final_sparse_ba_budget_seconds));
                            (void)eng.finish();
                        }
                        eng.stopWorkers();
                        if (!stop.stop_requested() && self_calibrated && eng.map().numKeyframes() >= 8) {
                            const bool opt_intr =
                                self_calib_report.mode == "image_sequence_fisheye" ||
                                self_calib_report.mode == "dual_fisheye_video";
                            if (refineRigCalibrationFromSlamMap(eng.map(), rig_opts, opt_intr, &self_calib_report,
                                                                stop, false, 0)) {
                                cam_model = engine::CameraModel::fromRig(rig_opts);
                            }
                        }

                        rig_meta.rig_options = rig_opts;
                        for (unsigned lens = 0; lens < 2; ++lens) {
                            if (!rig_opts.uses_camera(lens))
                                continue;
                            rig_meta.native_colmap[lens] = rigLensToNativeColmapCamera(
                                rig_opts.cameras[lens], rig_meta.source_width[lens], rig_meta.source_height[lens]);
                            rig_meta.native_valid_masks[lens] = buildNativeLensValidMask(
                                rig_opts.cameras[lens], rig_meta.source_width[lens], rig_meta.source_height[lens],
                                sample_rgb_for_mask[lens], clip_masks.get(), lens);
                        }
                        worker_rig_meta[idx] = std::move(rig_meta);

                        std::optional<Snapshot> completed_rig_snap;
                        if (live_preview_enabled && local_frames > 0 && eng.map().numKeyframes() > 0)
                            completed_rig_snap = build_rig_worker_snapshot();

                        auto smap = std::make_unique<engine::SlamMap>();
                        {
                            std::lock_guard lock(eng.map().mutex);
                            smap->moveDataFrom(std::move(eng.map()));
                        }
                        const size_t final_kfs = smap->numKeyframes();
                        double final_med_reproj = 0.0;
                        if (!local_rmse_samples.empty()) {
                            auto tmp = local_rmse_samples;
                            const size_t mid = tmp.size() / 2;
                            std::nth_element(tmp.begin(), tmp.begin() + mid, tmp.end());
                            final_med_reproj = tmp[mid];
                        }
                        {
                            std::lock_guard lock(diag_mutex);
                            out.addChunkCounts(local_frames, counts);
                            const auto diag = rig_video.diagnostics();
                            for (unsigned lens = 0; lens < 2; ++lens) {
                                if (diag.cameras[lens].video_stream_index >= 0) {
                                    const auto& lp = worker_rig_meta[idx]->track_paths[lens].empty()
                                                         ? chunk.path
                                                         : worker_rig_meta[idx]->track_paths[lens];
                                    out.resolved_streams.insert_or_assign(
                                        io::video::VideoColorStreamKey::make(lp, diag.cameras[lens].video_stream_index),
                                        diag.cameras[lens].resolved_color);
                                }
                                out.video_counters.absorb(diag.cameras[lens]);
                                any_chunk_diag = true;
                                all_chunks_hw = all_chunks_hw && diag.cameras[lens].hardware_active;
                                out.decoder_fallback = out.decoder_fallback || diag.cameras[lens].cpu_fallback;
                            }
                        }
                        submaps[idx].submap_id = uint32_t(idx);
                        submaps[idx].clip_id = uint32_t(chunk.clip_index);
                        submaps[idx].camera = cam_model;
                        submaps[idx].map = std::move(smap);
                        if (live) {
                            const bool cancelled = stop.stop_requested();
                            const bool empty_submap = (final_kfs == 0);
                            std::optional<Snapshot> to_publish;
                            int pub_chunk = -1;
                            std::string pub_label;
                            std::vector<SubmapWorkerStatus> status_copy;
                            int disp_idx = -1, req_idx = -1;
                            std::string disp_label;
                            double overall_prog = 0.0;
                            size_t done = 0;
                            uint64_t pub_gen = 0, pub_preview_seq = 0, pub_status_seq = 0;
                            std::function<void(int, int, const std::string&, const Snapshot&, uint64_t, uint64_t)> preview_cb;
                            std::function<void(const std::vector<SubmapWorkerStatus>&, int, int, const std::string&,
                                               double, const std::string&, uint64_t, uint64_t)>
                                status_cb;
                            ParallelFollowState::DispatchGuard guard{follow_state, false};
                            {
                                std::lock_guard lock(follow_state->mutex);
                                done = ++follow_state->completed_count;
                                auto& st = follow_state->statuses[idx];
                                st.state = cancelled      ? SubmapWorkerState::Cancelled
                                           : empty_submap ? SubmapWorkerState::Failed
                                                          : SubmapWorkerState::Done;
                                st.progress = cancelled ? std::min(st.progress, 0.99f) : 1.0f;
                                st.frames_processed = local_frames;
                                st.keyframes = final_kfs;
                                st.median_reproj_px = final_med_reproj;
                                st.empty_warning = (!cancelled && empty_submap);
                                st.high_reproj_warning = (!cancelled && !empty_submap && final_med_reproj > 2.5);
                                const bool was_followed_active =
                                    (!follow_state->pinned_completed_click) &&
                                    (follow_state->displayed_chunk == int(idx) ||
                                     follow_state->requested_chunk == int(idx) ||
                                     follow_state->auto_followed_chunk == int(idx));
                                if (!cancelled && completed_rig_snap)
                                    follow_state->storeCompletedPreviewLocked(idx, std::move(*completed_rig_snap));
                                if (!cancelled && was_followed_active) {
                                    int next_active = -1;
                                    for (size_t i = 0; i < follow_state->statuses.size(); ++i) {
                                        if (follow_state->statuses[i].state == SubmapWorkerState::Tracking) {
                                            next_active = int(i);
                                            break;
                                        }
                                    }
                                    if (next_active >= 0) {
                                        if (follow_state->requested_chunk == int(idx))
                                            follow_state->requested_chunk = -1;
                                        if (follow_state->auto_followed_chunk != next_active) {
                                            follow_state->auto_followed_chunk = next_active;
                                            ++follow_state->follow_generation;
                                        }
                                    } else if (!follow_state->closed &&
                                               follow_state->completed_previews[idx].has_value() &&
                                               follow_state->on_live_preview) {
                                        follow_state->displayed_chunk = int(idx);
                                        pub_chunk = int(idx);
                                        req_idx = follow_state->requested_chunk;
                                        pub_label = follow_state->formatLabelLocked(int(idx));
                                        to_publish = follow_state->completed_previews[idx];
                                        preview_cb = follow_state->on_live_preview;
                                    }
                                }
                                if (!follow_state->closed) {
                                    (void)follow_state->resolveTargetChunkLocked();
                                    pub_gen = follow_state->follow_generation;
                                    if (to_publish && preview_cb)
                                        pub_preview_seq = ++follow_state->preview_publish_seq;
                                    disp_idx = follow_state->displayed_chunk;
                                    req_idx = follow_state->requested_chunk;
                                    disp_label = follow_state->formatLabelLocked(disp_idx);
                                    overall_prog = follow_state->computeOverallProgressLocked();
                                    status_copy = follow_state->statuses;
                                    status_cb = follow_state->on_status;
                                    if (status_cb)
                                        pub_status_seq = ++follow_state->status_publish_seq;
                                    if ((to_publish && preview_cb) || status_cb) {
                                        ++follow_state->active_dispatches;
                                        guard.active = true;
                                    }
                                }
                            }
                            if (to_publish && preview_cb)
                                preview_cb(pub_chunk, req_idx, pub_label, *to_publish, pub_gen, pub_preview_seq);
                            if (status_cb) {
                                status_cb(status_copy, disp_idx, req_idx, disp_label, overall_prog,
                                          cancelled
                                              ? std::format("Cancelled submap {}/{}", done, chunks.size())
                                              : std::format("Tracked 360° submap {}/{} ({} pairs)", done, chunks.size(),
                                                            local_frames),
                                          pub_gen, pub_status_seq);
                            }
                        } else if (on_progress) {
                            std::lock_guard lock(progress_mutex);
                            const size_t done = ++completed_chunks;
                            on_progress(done, chunks.size(),
                                        std::format("Tracked 360° submap {}/{} ({} pairs)", done, chunks.size(),
                                                    local_frames));
                        }
                        continue;
                    }
                    Video video(chunk.path, options.processing_width, stop, base_vopts);
                    if (chunk.local_start_s > 0.05)
                        video.seek(chunk.local_start_s);
                    const double chunk_dur_est =
                        chunk.local_end_s > chunk.local_start_s
                            ? (chunk.local_end_s - chunk.local_start_s)
                            : std::max(0.0, video.duration() - chunk.local_start_s);
                    auto cal_raw = loadCalibration(chunk.path, options.calibration,
                                                   video.sourceWidth(), video.sourceHeight(),
                                                   options.camera_vendor, stop);
                    core::Tensor tracking_aperture_mask;
                    if (options.calibration.empty()) {
                        auto& entry = *clip_fisheye_probes.at(chunk.clip_index);
                        std::call_once(entry.once, [&] {
                            entry.result = probeVideoAutoCircularFisheye(
                                chunk.path, base_vopts, cal_raw, video.width(), video.height(), stop);
                            if (!entry.result) {
                                Calibration probed = cal_raw;
                                probe_anycalib_for_clip(chunk.path, probed);
                                if (probed.source.starts_with("Automatic pinhole")) {
                                    if (auto verified = verifyInsta360SingleLensFisheyeForVideo(
                                            chunk.path, base_vopts, probed, stop)) {
                                        probed = verified->calibration;
                                    }
                                }
                                entry.anycalib_calibration = std::move(probed);
                            }
                        });
                        if (entry.result) {
                            cal_raw = entry.result->calibration;
                            tracking_aperture_mask = entry.result->tracking_mask;
                        } else if (entry.anycalib_calibration) {
                            cal_raw = *entry.anycalib_calibration;
                        }
                    }
                    const Calibration cal = cal_raw.scaled(video.width(), video.height());
                    engine::CameraModel cam_model = engine::CameraModel::fromMono(cal);

                    engine::EngineConfig ecfg;
                    ecfg.enable_loop_closure = true;
                    ecfg.deterministic_ordered_mapping = true; // Deterministic per-submap mapping on worker thread
                    ecfg.final_global_ba_budget_seconds =
                        options.final_sparse_ba_budget_seconds > 0.0
                            ? std::min(3.5, options.final_sparse_ba_budget_seconds * 0.35)
                            : 0.0;
                    engine::SlamEngine eng(cam_model, ecfg, stop);

                    double next_t = chunk.local_start_s;
                    size_t local_frames = 0;
                    SubmapTrackingCounts counts;
                    size_t local_keyframes = 0;
                    size_t local_rot_priors = 0;
                    bool local_has_attitude = false;
                    uint64_t last_sky_warp_epoch = 0;
                    SubmapTimeline timeline;
                    const double chunk_time_origin_s = chunk.global_offset_s + chunk.local_start_s;
                    std::vector<double> local_rmse_samples;
                    local_rmse_samples.reserve(256);
                    std::map<double, core::Tensor> local_ref_thumbs;
                    auto last_live_pub = std::chrono::steady_clock::time_point{};
                    uint64_t last_follow_seq = 0;
                    core::Tensor last_thumb_rgb;
                    LivePreviewFrameMeta last_preview_meta;
                    engine::TrackingMetrics last_tm;
                    bool has_last_valid_pose = false;
                    engine::SE3 last_valid_pose_cw;
                    AutoDynamicMasker auto_masker;
                    CaptureMotion clip_motion(options.use_orientation);
                    if (options.use_orientation) {
                        if (shared_gps_origin) {
                            clip_motion.setGpsOrigin(shared_gps_origin->lat_deg,
                                                     shared_gps_origin->lon_deg,
                                                     shared_gps_origin->alt_m);
                        }
                        if (const auto it = clip_telemetry.find(chunk.clip_index); it != clip_telemetry.end()) {
                            if (it->second.gpmf) {
                                clip_motion.setGpmfSource(
                                    it->second.gpmf, Eigen::Matrix3d::Identity(), chunk.global_offset_s);
                                if (it->second.gpmf->usableGyro())
                                    local_has_attitude = true;
                            }
                            if (!clip_motion.hasGpsTrack() && it->second.srt) {
                                clip_motion.setSrtSource(it->second.srt, chunk.global_offset_s);
                            }
                        }
                    }
                    VideoFrame vf;
                    while (!stop.stop_requested() && video.next(vf, next_t)) {
                        const double fts = chunk.global_offset_s + vf.timestamp;
                        if (!std::isfinite(fts))
                            continue;
                        if (chunk.local_end_s > 0.0 && vf.timestamp > chunk.local_end_s + kSubmapTimestampTolerance)
                            break;
                        // Metadata can underestimate the length. Never merge a race-dependent prefix.
                        if (options.maximum_frames &&
                            frame_attempts.fetch_add(1, std::memory_order_relaxed) >= options.maximum_frames)
                            break;
                        next_t = nextSubmapSampleTime(vf.timestamp, options.target_fps);
                        if (vf.orientation.has_value())
                            local_has_attitude = true;

                        const uint64_t source_frame =
                            vf.reader_source_frame_index
                                ? chunk.clock.start_frame + *vf.reader_source_frame_index
                                : chunk.clock.at(vf.timestamp);
                        if (!out.has_hybrid_clips && options.capture_masks &&
                            options.capture_masks->hasExternalMasksForLens(0) &&
                            vf.rgb.is_valid() && vf.rgb.ndim() >= 2) {
                            const int fh = static_cast<int>(vf.rgb.shape()[0]);
                            const int fw = static_cast<int>(vf.rgb.shape()[1]);
                            vf.mask = options.capture_masks->composeNativeValidMask(
                                0, source_frame, fw, fh, vf.mask);
                        }
                        if (options.auto_dynamic_mask && vf.rgb.is_valid()) {
                            vf.mask = auto_masker.processFrame(0, vf.rgb, vf.mask);
                        }

                        std::vector<Keypoint> kps;
                        DescriptorMatrix descs;
                        sift.extract(vf.rgb, kps, descs, true);

                        engine::FrameData fd;
                        fd.frame_id = (uint64_t(chunk.chunk_index) << 32) | uint64_t(local_frames);
                        fd.clip_id = static_cast<uint32_t>(chunk.clip_index);
                        fd.mono_camera_index = 0;
                        fd.timestamp = fts;
                        fd.source_local_timestamp = vf.timestamp;
                        fd.source_pts = vf.source_pts;
                        fd.source_video_path = chunk.path;
                        fd.video_stream_index = vf.source_stream_index;
                        fd.source_image_path = vf.source_image_path;
                        fd.source_mask_path = vf.source_mask_path;
                        fd.display_rotation = vf.display_rotation;
                        fd.source_image_width = vf.source_image_width > 0 ? vf.source_image_width : video.sourceWidth();
                        fd.source_image_height = vf.source_image_height > 0 ? vf.source_image_height : video.sourceHeight();
                        fd.motion = clip_motion.frame(fd.timestamp, vf.orientation, vf.gps_position_enu,
                                                      vf.attitude_is_gimbal, vf.attitude_is_stabilized);
                        if (live_preview_enabled) {
                            // Reuse the previous frame's storage once a new frame is admitted.
                            fd.observations.swap(last_preview_meta.observations);
                            fd.landmark_ids.swap(last_preview_meta.landmark_ids);
                            fd.observations.clear();
                            fd.landmark_ids.clear();
                        }
                        fd.observations.reserve(kps.size());
                        fd.descriptors.reserve(kps.size() * kRootSiftDim);

                        const core::Tensor thumb_rgb =
                            vf.preview_rgb.is_valid() ? vf.preview_rgb.cpu().contiguous()
                                                      : vf.rgb.cpu().contiguous();
                        const bool has_rgb = thumb_rgb.is_valid() && thumb_rgb.ndim() == 3 &&
                                             thumb_rgb.shape()[2] == 3 &&
                                             thumb_rgb.dtype() == core::DataType::UInt8 &&
                                             thumb_rgb.shape()[0] > 0 && thumb_rgb.shape()[1] > 0;
                        const int rw = has_rgb ? int(thumb_rgb.shape()[1]) : 0;
                        const int rh = has_rgb ? int(thumb_rgb.shape()[0]) : 0;
                        const uint8_t* rptr = has_rgb ? thumb_rgb.ptr<uint8_t>() : nullptr;
                        const bool has_mask = vf.mask.is_valid() && vf.mask.device() == core::Device::CPU &&
                                              vf.mask.dtype() == core::DataType::UInt8 && vf.mask.ndim() == 2 &&
                                              vf.mask.shape()[0] > 0 && vf.mask.shape()[1] > 0;
                        const uint8_t* mptr = has_mask ? vf.mask.ptr<uint8_t>() : nullptr;
                        const int mh = has_mask ? int(vf.mask.shape()[0]) : 0;
                        const int mw = has_mask ? int(vf.mask.shape()[1]) : 0;
                        {
                            // Score sharpness on working-resolution vf.rgb (never tiny preview thumbnails
                            // where motion blur aliases away), falling back to thumb_rgb only if unavailable.
                            const core::Tensor& sharp_src =
                                (vf.rgb.is_valid() && vf.rgb.ndim() == 3 && vf.rgb.shape()[2] == 3 &&
                                 vf.rgb.dtype() == core::DataType::UInt8 &&
                                 vf.rgb.shape()[1] >= 3 && vf.rgb.shape()[0] >= 3)
                                    ? vf.rgb
                                    : thumb_rgb;
                            if (sharp_src.is_valid() && sharp_src.ndim() == 3 && sharp_src.shape()[2] == 3 &&
                                sharp_src.dtype() == core::DataType::UInt8 &&
                                sharp_src.shape()[1] >= 3 && sharp_src.shape()[0] >= 3) {
                                const float score = computeOpticalSharpness(sharp_src);
                                if (std::isfinite(score) && score >= 0.0f)
                                    fd.sharpness = score;
                            }
                        }
                        const bool has_aperture =
                            tracking_aperture_mask.is_valid() && tracking_aperture_mask.device() == core::Device::CPU &&
                            tracking_aperture_mask.dtype() == core::DataType::UInt8 && tracking_aperture_mask.ndim() == 2 &&
                            tracking_aperture_mask.shape()[0] > 0 && tracking_aperture_mask.shape()[1] > 0;
                        const uint8_t* aptr = has_aperture ? tracking_aperture_mask.ptr<uint8_t>() : nullptr;
                        const int ah = has_aperture ? int(tracking_aperture_mask.shape()[0]) : 0;
                        const int aw = has_aperture ? int(tracking_aperture_mask.shape()[1]) : 0;
                        const Calibration cur_cal = eng.camera().monoCalibration(0);
                        const uint64_t pre_warp = eng.mapWarpEpoch();
                        if (pre_warp != last_sky_warp_epoch) {
                            sky_tracker.invalidateAllReferences();
                            last_sky_warp_epoch = pre_warp;
                        }
                        const auto& prev_curr = eng.currentFrame();
                        const bool sky_initialized = (local_keyframes >= 2) || prev_curr.pose_valid;
                        const std::optional<Eigen::Matrix3d> sky_R_est =
                            eng.predictCurrentRotation(fd.timestamp, fd.clip_id, fd.motion);
                        bool sky_probed_before = false;
                        if (sky_tracker.enabled() &&
                            sky_tracker.shouldProbe(0, sky_initialized, /*is_new_keyframe=*/false,
                                                    fd.timestamp, local_frames, sky_R_est)) {
                            const core::Tensor& probe_rgb = has_rgb ? thumb_rgb : vf.rgb;
                            if (probe_rgb.is_valid()) {
                                sky_probed_before = sky_tracker.probeFrame(
                                    0, probe_rgb, cur_cal.width, cur_cal.height,
                                    vf.display_rotation, fd.timestamp, local_frames, sky_R_est);
                            }
                        }

                        struct WorkerCand {
                            size_t raw_idx = 0;
                            Eigen::Vector3d bearing = Eigen::Vector3d::UnitZ();
                        };
                        std::vector<WorkerCand> candidates;
                        candidates.reserve(kps.size());
                        for (size_t i = 0; i < kps.size(); ++i) {
                            if (aptr && cur_cal.width > 0 && cur_cal.height > 0) {
                                const int ax = std::clamp(
                                    int(std::lround((kps[i].pt.x + 0.5) * double(aw) / double(cur_cal.width) - 0.5)),
                                    0, aw - 1);
                                const int ay = std::clamp(
                                    int(std::lround((kps[i].pt.y + 0.5) * double(ah) / double(cur_cal.height) - 0.5)),
                                    0, ah - 1);
                                if (!maskSquareClear(aptr, aw, ah, ax, ay, 7))
                                    continue;
                            }
                            if (mptr && cur_cal.width > 0 && cur_cal.height > 0) {
                                const int mx = std::clamp(
                                    int(std::lround((kps[i].pt.x + 0.5) * double(mw) / double(cur_cal.width) - 0.5)),
                                    0, mw - 1);
                                const int my = std::clamp(
                                    int(std::lround((kps[i].pt.y + 0.5) * double(mh) / double(cur_cal.height) - 0.5)),
                                    0, mh - 1);
                                if (!maskSquareClear(mptr, mw, mh, mx, my, 7))
                                    continue;
                            }
                            const auto b = cur_cal.bearing({kps[i].pt.x, kps[i].pt.y});
                            if (!b || !std::isfinite(b->x) || !std::isfinite(b->y) || !std::isfinite(b->z))
                                continue;
                            candidates.push_back({i, Eigen::Vector3d(b->x, b->y, b->z).normalized()});
                        }

                        std::vector<uint8_t> sky_keep;
                        if (sky_tracker.hasActiveSkyMask(0) && !candidates.empty()) {
                            std::vector<Eigen::Vector3d> cand_bearings;
                            cand_bearings.reserve(candidates.size());
                            for (const auto& c : candidates)
                                cand_bearings.push_back(c.bearing);
                            const auto sky_res = sky_tracker.filterBearings(
                                0, cand_bearings, sky_R_est, eng.camera(), 0);
                            if (sky_res.rejected_count > 0 && !sky_res.fallback_triggered) {
                                sky_tracker.recordRejections(sky_res.rejected_count);
                                total_sky_rejected.fetch_add(sky_res.rejected_count, std::memory_order_relaxed);
                                sky_keep = sky_res.keep;
                            }
                        }

                        for (size_t ci = 0; ci < candidates.size(); ++ci) {
                            if (!sky_keep.empty() && !sky_keep[ci])
                                continue;
                            const size_t i = candidates[ci].raw_idx;
                            engine::Observation obs;
                            obs.pixel = {kps[i].pt.x, kps[i].pt.y};
                            obs.bearing_sensor = candidates[ci].bearing;
                            obs.rig_dir = obs.bearing_sensor;
                            obs.sigma_px = 1.0f + 0.08f * float(std::clamp(kps[i].octave, 0, 9));
                            obs.angle_deg = kps[i].angle;
                            obs.octave = kps[i].octave;
                            obs.sensor = 0;
                            obs.physical_group = uint32_t(kps[i].class_id >= 0 ? kps[i].class_id : int(i));
                            obs.raw_index = uint32_t(i);
                            if (rptr && cur_cal.width > 0 && cur_cal.height > 0) {
                                const int px = std::clamp(int(kps[i].pt.x * rw / cur_cal.width), 0, rw - 1);
                                const int py = std::clamp(int(kps[i].pt.y * rh / cur_cal.height), 0, rh - 1);
                                const uint8_t* c = rptr + 3 * (size_t(py) * size_t(rw) + size_t(px));
                                obs.color = {c[0] / 255.0f, c[1] / 255.0f, c[2] / 255.0f};
                            }
                            fd.observations.push_back(obs);
                            const uint8_t* row = descs.uint8Row(i);
                            fd.descriptors.insert(fd.descriptors.end(), row, row + kRootSiftDim);
                        }
                        fd.grids[0].build(fd.observations, 0, cur_cal.width, cur_cal.height);
                        const uint64_t fid = fd.frame_id;
                        const uint32_t fclip = fd.clip_id;
                        const auto tm = eng.processFrame(fd);
                        if (sky_tracker.enabled()) {
                            const uint64_t post_warp = eng.mapWarpEpoch();
                            const bool warped = (post_warp != last_sky_warp_epoch);
                            last_sky_warp_epoch = post_warp;
                            if (tm.status == engine::TrackingStatus::Lost) {
                                sky_tracker.invalidateReference(0);
                            } else if (tm.pose_valid) {
                                const std::optional<Eigen::Matrix3d> exact_R(tm.pose_cw.R);
                                if (warped && !sky_probed_before)
                                    sky_tracker.invalidateReference(0);
                                if (tm.inserted_keyframe) {
                                    sky_tracker.notifyKeyframeInserted();
                                    if (!sky_probed_before &&
                                        sky_tracker.shouldProbe(0, true, /*is_new_keyframe=*/true,
                                                                fd.timestamp, local_frames, exact_R)) {
                                        const core::Tensor& probe_rgb = has_rgb ? thumb_rgb : vf.rgb;
                                        if (probe_rgb.is_valid()) {
                                            (void)sky_tracker.probeFrame(
                                                0, probe_rgb, cur_cal.width, cur_cal.height,
                                                vf.display_rotation, fd.timestamp, local_frames, exact_R);
                                        }
                                    } else if (sky_probed_before) {
                                        sky_tracker.updateReferenceRotation(0, *exact_R);
                                    }
                                } else if (sky_probed_before) {
                                    sky_tracker.updateReferenceRotation(0, *exact_R);
                                }
                            }
                        }
                        clip_motion.observe(
                            fd.motion, tm.pose_cw.R,
                            tm.pose_valid && tm.status == engine::TrackingStatus::Tracking);
                        counts.record(tm.status);
                        if (tm.pose_valid) {
                            has_last_valid_pose = true;
                            last_valid_pose_cw = tm.pose_cw;
                        }
                        if (tm.imu_prior_used)
                            ++local_rot_priors;
                        // Sample in capture time, before the preview throttle and follow check.
                        const double local_time = std::max(0.0, fts - chunk_time_origin_s);
                        if (tm.pose_valid && std::isfinite(tm.rmse_px) && tm.rmse_px > 0.0) {
                            if (live_preview_enabled && (timeline.fit_trace.empty() || local_time >= timeline.fit_trace.back().first + 0.20))
                                timeline.fit_trace.emplace_back(local_time, tm.rmse_px);
                            if (local_rmse_samples.size() < 256)
                                local_rmse_samples.push_back(tm.rmse_px);
                            else
                                local_rmse_samples[local_frames % 256] = tm.rmse_px;
                        }
                        if (has_rgb && live_preview_enabled) {
                            local_ref_thumbs[fts] = thumb_rgb;
                            while (local_ref_thumbs.size() > 16)
                                local_ref_thumbs.erase(local_ref_thumbs.begin());
                        }
                        if (tm.inserted_keyframe) {
                            ++local_keyframes;
                            if (live_preview_enabled) {
                                // Keep both initialization frames, even if mapping later culls a view.
                                if (tm.inserted_reference_timestamp && std::isfinite(*tm.inserted_reference_timestamp))
                                    timeline.keyframe_timestamps.push_back(std::max(0.0, *tm.inserted_reference_timestamp - chunk_time_origin_s));
                                timeline.keyframe_timestamps.push_back(local_time);
                            }
                            if (!options.no_dense && thumb_rgb.is_valid()) {
                                worker_thumbs[idx][fid] = thumb_rgb.clone();
                            }
                            if (has_mask) {
                                worker_masks[idx][fid] = vf.mask.clone();
                            }
                            if (!images.directory.empty() && vf.rgb.is_valid()) {
                                const auto full_rgb = vf.rgb.cpu().contiguous();
                                const auto img_path =
                                    images.directory /
                                    std::format("clip{:02}_sub{:02}_frame_{:012}.jpg",
                                                fclip, idx, std::llround(fts * 1e6));
                                try {
                                    core::save_image_u8(img_path, full_rgb, 92);
                                    worker_img_paths[idx][fid] = img_path;
                                } catch (const std::exception& e) {
                                    std::error_code ec;
                                    core::native_fs::remove(img_path, ec);
                                    LOG_WARN("Parallel submap JPEG write failed for {}: {}",
                                             core::path_to_utf8(img_path), e.what());
                                }
                            }
                        }
                        ++local_frames;

                        if (live) {
                            const auto now = std::chrono::steady_clock::now();
                            const uint64_t cur_seq = live->get_follow_change_seq ? live->get_follow_change_seq() : 0;
                            const bool follow_switched = (cur_seq != last_follow_seq);
                            const double since_pub =
                                last_live_pub == std::chrono::steady_clock::time_point{}
                                    ? 1e9
                                    : std::chrono::duration<double>(now - last_live_pub).count();
                            const bool due = follow_switched || since_pub >= 0.50 ||
                                             (tm.inserted_keyframe && since_pub >= 0.25);
                            // EOF can follow any frame, including a loss between preview ticks.
                            if (live_preview_enabled) {
                                last_thumb_rgb = thumb_rgb;
                                // Keep this frame even if a concurrent map warp prevented the
                                // engine from adopting it as current. No descriptor or image copy.
                                last_preview_meta = {fts, fd.display_rotation, source_frame, kps.size(),
                                                     std::move(fd.observations), std::move(fd.landmark_ids)};
                                last_tm = tm;
                            }
                            if (due) {
                                last_live_pub = now;
                                last_follow_seq = cur_seq;
                                double med_reproj = 0.0;
                                if (!local_rmse_samples.empty()) {
                                    auto sorted = local_rmse_samples;
                                    const size_t mid = sorted.size() / 2;
                                    std::nth_element(sorted.begin(), sorted.begin() + mid, sorted.end());
                                    med_reproj = sorted[mid];
                                }
                                const float local_prog = static_cast<float>(
                                    chunk_dur_est > 0.1
                                        ? std::clamp((vf.timestamp - chunk.local_start_s) / chunk_dur_est, 0.01, 0.99)
                                        : std::min(0.99, double(local_frames) / 300.0));

                                bool is_followed = false;
                                uint64_t expected_gen = 0;
                                {
                                    std::lock_guard lock(follow_state->mutex);
                                    auto& st = follow_state->statuses[idx];
                                    st.progress = local_prog;
                                    st.frames_processed = local_frames;
                                    st.keyframes = local_keyframes;
                                    st.median_reproj_px = med_reproj;
                                    st.rot_priors = local_rot_priors;
                                    st.has_attitude = local_has_attitude;
                                    st.high_reproj_warning = (med_reproj > 2.5);
                                    const int target_chunk = follow_state->resolveTargetChunkLocked();
                                    is_followed = live_preview_enabled && (target_chunk == int(idx));
                                    expected_gen = follow_state->follow_generation;
                                }
                                if (is_followed) {
                                    size_t exact_kfs = local_keyframes;
                                    size_t orphans = 0;
                                    auto live_snap = buildWorkerLiveSnapshot(
                                        eng, chunk, thumb_rgb, last_preview_meta, tm, local_ref_thumbs, options,
                                        local_frames, counts.tracked,
                                        total_sky_rejected.load(std::memory_order_relaxed),
                                        sky_tracker.lastSkyFraction(), exact_kfs, orphans,
                                        chunk_dur_est, has_last_valid_pose, last_valid_pose_cw);
                                    live_snap.followed_submap_timeline = std::make_shared<const SubmapTimeline>(timeline);
                                    bool still_followed = false;
                                    int req_idx = -1;
                                    std::string disp_label;
                                    uint64_t pub_gen = 0;
                                    uint64_t pub_seq = 0;
                                    std::function<void(int, int, const std::string&, const Snapshot&, uint64_t, uint64_t)> preview_cb;
                                    ParallelFollowState::DispatchGuard guard{follow_state, false};
                                    {
                                        std::lock_guard lock(follow_state->mutex);
                                        if (!follow_state->closed) {
                                            auto& st = follow_state->statuses[idx];
                                            st.keyframes = exact_kfs;
                                            st.orphan_submaps = orphans;
                                            st.high_reproj_warning = (med_reproj > 2.5);
                                            // Re-verify follow generation immediately before publication and stamp a
                                            // monotonic sequence so an in-flight worker can never overwrite a newer UI selection.
                                            if (follow_state->follow_generation == expected_gen &&
                                                follow_state->resolveTargetChunkLocked() == int(idx) &&
                                                follow_state->on_live_preview) {
                                                ++follow_state->active_dispatches;
                                                guard.active = true;
                                                follow_state->displayed_chunk = int(idx);
                                                still_followed = true;
                                                req_idx = follow_state->requested_chunk;
                                                disp_label = follow_state->formatLabelLocked(int(idx));
                                                pub_gen = follow_state->follow_generation;
                                                pub_seq = ++follow_state->preview_publish_seq;
                                                preview_cb = follow_state->on_live_preview;
                                            }
                                        }
                                    }
                                    if (still_followed && preview_cb)
                                        preview_cb(int(idx), req_idx, disp_label, live_snap, pub_gen, pub_seq);
                                }
                                emit_status_snapshot(
                                    std::format("Tracking {} submaps across {} workers", chunks.size(), workers));
                            }
                        }
                    }
                    {
                        std::lock_guard lock(diag_mutex);
                        out.addChunkCounts(local_frames, counts);
                    }

                    // Polish each submap (loop closure, bounded Global BA, GPS metric alignment)
                    // before moving map data out into multi-video submap merge.
                    if (!stop.stop_requested()) {
                        const size_t submap_kfs = [&] {
                            std::lock_guard lock(eng.map().mutex);
                            return eng.map().numKeyframes();
                        }();
                        eng.setFinalGlobalBaBudgetSeconds(
                            computeAdaptiveSubmapBaBudgetSeconds(submap_kfs, options.final_sparse_ba_budget_seconds));
                        (void)eng.finish();
                    }
                    eng.stopWorkers();

                    size_t final_kfs = local_keyframes;
                    size_t final_orphans = 0;
                    double final_med_reproj = 0.0;
                    if (!local_rmse_samples.empty()) {
                        auto sorted = local_rmse_samples;
                        const size_t mid = sorted.size() / 2;
                        std::nth_element(sorted.begin(), sorted.begin() + mid, sorted.end());
                        final_med_reproj = sorted[mid];
                    }
                    std::optional<Snapshot> completed_snap;
                    if (live_preview_enabled && local_frames > 0 && eng.map().numKeyframes() > 0) {
                        completed_snap = buildWorkerLiveSnapshot(
                            eng, chunk, last_thumb_rgb, last_preview_meta, last_tm, local_ref_thumbs, options,
                            local_frames, counts.tracked,
                            total_sky_rejected.load(std::memory_order_relaxed),
                            sky_tracker.lastSkyFraction(), final_kfs, final_orphans,
                            chunk_dur_est, has_last_valid_pose, last_valid_pose_cw);
                        completed_snap->followed_submap_timeline = std::make_shared<const SubmapTimeline>(std::move(timeline));
                    } else {
                        std::lock_guard lock(eng.map().mutex);
                        final_kfs = eng.map().numKeyframes();
                        std::unordered_set<uint32_t> roots;
                        for (const uint32_t kid : eng.map().keyframe_order) {
                            if (const auto kf = eng.map().getKeyframe(kid); kf && !kf->erased)
                                roots.insert(kf->spanning_root);
                        }
                        final_orphans = roots.size() > 1 ? (roots.size() - 1) : 0;
                    }

                    auto smap = std::make_unique<engine::SlamMap>();
                    {
                        std::lock_guard lock(eng.map().mutex);
                        smap->moveDataFrom(std::move(eng.map()));
                    }
                    submaps[idx].submap_id = static_cast<uint32_t>(idx);
                    submaps[idx].clip_id = static_cast<uint32_t>(chunk.clip_index);
                    submaps[idx].camera = eng.camera();
                    submaps[idx].map = std::move(smap);
                    {
                        const auto diag = video.diagnostics();
                        std::lock_guard lock(diag_mutex);
                        if (diag.video_stream_index >= 0) {
                            out.resolved_streams.insert_or_assign(
                                io::video::VideoColorStreamKey::make(chunk.path, diag.video_stream_index),
                                diag.resolved_color);
                        }
                        out.video_counters.absorb(diag);
                        any_chunk_diag = true;
                        all_chunks_hw = all_chunks_hw && diag.hardware_active;
                        out.decoder_fallback = out.decoder_fallback || diag.cpu_fallback;
                    }

                    if (live) {
                        const bool cancelled = stop.stop_requested();
                        const bool empty_submap = (final_kfs == 0);
                        std::optional<Snapshot> to_publish;
                        int pub_chunk = -1;
                        int req_idx = -1;
                        std::string pub_label;
                        std::vector<SubmapWorkerStatus> status_copy;
                        int disp_idx = -1;
                        std::string disp_label;
                        double overall_prog = 0.0;
                        size_t done = 0;
                        uint64_t pub_gen = 0;
                        uint64_t pub_preview_seq = 0;
                        uint64_t pub_status_seq = 0;
                        std::function<void(int, int, const std::string&, const Snapshot&, uint64_t, uint64_t)> preview_cb;
                        std::function<void(const std::vector<SubmapWorkerStatus>&, int, int, const std::string&, double,
                                           const std::string&, uint64_t, uint64_t)>
                            status_cb;
                        ParallelFollowState::DispatchGuard guard{follow_state, false};
                        {
                            std::lock_guard lock(follow_state->mutex);
                            // Increment completion count under the status lock so completion messages
                            // 1/N, 2/N, ... are strictly ordered even across concurrent workers.
                            done = ++follow_state->completed_count;
                            auto& st = follow_state->statuses[idx];
                            if (cancelled)
                                st.state = SubmapWorkerState::Cancelled;
                            else if (empty_submap)
                                st.state = SubmapWorkerState::Failed;
                            else
                                st.state = SubmapWorkerState::Done;
                            st.progress = cancelled ? std::min(st.progress, 0.99f) : 1.0f;
                            st.frames_processed = local_frames;
                            st.keyframes = final_kfs;
                            st.median_reproj_px = final_med_reproj;
                            st.rot_priors = local_rot_priors;
                            st.has_attitude = local_has_attitude;
                            st.orphan_submaps = final_orphans;
                            st.empty_warning = (!cancelled && empty_submap);
                            st.high_reproj_warning = (!cancelled && !empty_submap && final_med_reproj > 2.5);
                            st.warning_text.clear();
                            const bool was_followed_active =
                                (!follow_state->pinned_completed_click) &&
                                (follow_state->displayed_chunk == int(idx) ||
                                 follow_state->requested_chunk == int(idx) ||
                                 follow_state->auto_followed_chunk == int(idx));
                            if (!cancelled && completed_snap)
                                follow_state->storeCompletedPreviewLocked(idx, std::move(*completed_snap));
                            // Auto-advance away from a completed active worker if another worker is Tracking;
                            // otherwise publish our own final completed snapshot so the viewport stays fresh.
                            if (!cancelled && was_followed_active) {
                                int next_active = -1;
                                for (size_t i = 0; i < follow_state->statuses.size(); ++i) {
                                    if (follow_state->statuses[i].state == SubmapWorkerState::Tracking) {
                                        next_active = int(i);
                                        break;
                                    }
                                }
                                if (next_active >= 0) {
                                    if (follow_state->requested_chunk == int(idx))
                                        follow_state->requested_chunk = -1;
                                    if (follow_state->auto_followed_chunk != next_active) {
                                        follow_state->auto_followed_chunk = next_active;
                                        ++follow_state->follow_generation;
                                    }
                                } else if (!follow_state->closed &&
                                           follow_state->completed_previews[idx].has_value() &&
                                           follow_state->on_live_preview) {
                                    follow_state->displayed_chunk = int(idx);
                                    pub_chunk = int(idx);
                                    req_idx = follow_state->requested_chunk;
                                    pub_label = follow_state->formatLabelLocked(int(idx));
                                    to_publish = follow_state->completed_previews[idx];
                                    preview_cb = follow_state->on_live_preview;
                                }
                            }
                            if (!follow_state->closed) {
                                (void)follow_state->resolveTargetChunkLocked();
                                pub_gen = follow_state->follow_generation;
                                if (to_publish && preview_cb)
                                    pub_preview_seq = ++follow_state->preview_publish_seq;
                                disp_idx = follow_state->displayed_chunk;
                                req_idx = follow_state->requested_chunk;
                                disp_label = follow_state->formatLabelLocked(disp_idx);
                                overall_prog = follow_state->computeOverallProgressLocked();
                                status_copy = follow_state->statuses;
                                status_cb = follow_state->on_status;
                                if (status_cb)
                                    pub_status_seq = ++follow_state->status_publish_seq;
                                if ((to_publish && preview_cb) || status_cb) {
                                    ++follow_state->active_dispatches;
                                    guard.active = true;
                                }
                            }
                        }
                        if (to_publish && preview_cb)
                            preview_cb(pub_chunk, req_idx, pub_label, *to_publish, pub_gen, pub_preview_seq);
                        if (status_cb) {
                            status_cb(status_copy, disp_idx, req_idx, disp_label, overall_prog,
                                      cancelled
                                          ? std::format("Cancelled submap {}/{}", done, chunks.size())
                                          : std::format("Tracked submap {}/{} ({} frames)", done, chunks.size(),
                                                        local_frames),
                                      pub_gen, pub_status_seq);
                        }
                    } else if (on_progress) {
                        // Serialize completion progress callbacks in strictly monotonic completion order.
                        std::lock_guard lock(progress_mutex);
                        const size_t done = ++completed_chunks;
                        on_progress(done, chunks.size(),
                                    std::format("Tracked submap {}/{} ({} frames)", done, chunks.size(), local_frames));
                    }
                } catch (const std::exception& e) {
                    remember_error();
                    LOG_ERROR("Parallel submap worker failed on chunk {}: {}", idx, e.what());
                    {
                        std::lock_guard lock(follow_state->mutex);
                        follow_state->statuses[idx].state =
                            stop.stop_requested() ? SubmapWorkerState::Cancelled : SubmapWorkerState::Failed;
                        if (!stop.stop_requested())
                            follow_state->statuses[idx].warning_text = e.what();
                    }
                    emit_status_snapshot(stop.stop_requested() ? std::format("Submap {} cancelled", idx + 1)
                                                               : std::format("Submap {} failed", idx + 1));
                } catch (...) {
                    remember_error();
                    LOG_ERROR("Parallel submap worker failed on chunk {}", idx);
                    {
                        std::lock_guard lock(follow_state->mutex);
                        follow_state->statuses[idx].state =
                            stop.stop_requested() ? SubmapWorkerState::Cancelled : SubmapWorkerState::Failed;
                        if (!stop.stop_requested())
                            follow_state->statuses[idx].warning_text = "Tracking failed";
                    }
                    emit_status_snapshot(stop.stop_requested() ? std::format("Submap {} cancelled", idx + 1)
                                                               : std::format("Submap {} failed", idx + 1));
                }
            }
            sky_tracker.release();
        };

        std::vector<std::jthread> threads;
        threads.reserve(workers);
        for (size_t w = 0; w < workers; ++w)
            threads.emplace_back([&] {
                try {
                    worker_fn();
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): preserve setup or callback exceptions for rethrow after joining.
                    remember_error();
                }
            });
        threads.clear(); // Join all workers cleanly.

        // Snapshot non-empty chunk status before mergeSubmaps releases merged submap maps.
        std::vector<uint8_t> chunk_has_keyframes(chunks.size(), 0);
        for (size_t i = 0; i < chunks.size(); ++i) {
            if (submaps[i].map && submaps[i].map->numKeyframes() > 0)
                chunk_has_keyframes[i] = 1;
        }

        auto populate_chunk_accounting = [&](SubmapMergeReport& rep) {
            rep.submaps_total = chunks.size();
            rep.disconnected_chunk_labels.clear();
            rep.empty_chunk_labels.clear();
            rep.failed_chunk_labels.clear();
            size_t cancelled_count = 0;
            size_t failed_count = 0;
            size_t empty_count = 0;
            {
                std::lock_guard lock(follow_state->mutex);
                for (size_t i = 0; i < chunks.size(); ++i) {
                    auto& st = follow_state->statuses[i];
                    if (stop.stop_requested() &&
                        (st.state == SubmapWorkerState::Queued || st.state == SubmapWorkerState::Tracking)) {
                        st.state = SubmapWorkerState::Cancelled;
                    }
                    const std::string& label = st.clip_label;
                    if (st.state == SubmapWorkerState::Cancelled) {
                        ++cancelled_count;
                    } else if (st.state == SubmapWorkerState::Failed) {
                        if (st.empty_warning) {
                            ++empty_count;
                            rep.empty_chunk_labels.push_back(label);
                        } else {
                            ++failed_count;
                            rep.failed_chunk_labels.push_back(label);
                        }
                    } else if (!chunk_has_keyframes[i]) {
                        if (stop.stop_requested()) {
                            st.state = SubmapWorkerState::Cancelled;
                            ++cancelled_count;
                        } else {
                            ++empty_count;
                            rep.empty_chunk_labels.push_back(label);
                        }
                    }
                }
                if (!stop.stop_requested()) {
                    for (const uint32_t sid : rep.disconnected_submap_ids) {
                        if (sid < chunks.size())
                            rep.disconnected_chunk_labels.push_back(follow_state->statuses[sid].clip_label);
                    }
                } else {
                    rep.submaps_disconnected = 0;
                    rep.disconnected_clip_ids.clear();
                    rep.disconnected_submap_ids.clear();
                }
            }
            rep.submaps_empty = empty_count;
            rep.submaps_failed = failed_count;
            rep.submaps_cancelled = cancelled_count;
        };

        if (first_error) {
            populate_chunk_accounting(out.merge_report);
            if (live && live->on_merge_report) {
                try {
                    live->on_merge_report(out.merge_report);
                } catch (...) {
                    LOG_WARN("Unable to publish failed submap report");
                }
            }
            std::rethrow_exception(first_error);
        }

        out.total_sky_masked_keypoints = total_sky_rejected.load(std::memory_order_relaxed);
        out.hardware_decode = any_chunk_diag && all_chunks_hw;
        for (const auto& [clip_idx, probe_entry] : clip_fisheye_probes) {
            if (probe_entry && probe_entry->result && probe_entry->result->native_mask.is_valid()) {
                out.clip_native_valid_masks[static_cast<uint32_t>(clip_idx)] = probe_entry->result->native_mask;
            }
        }
        for (size_t idx = 0; idx < chunks.size(); ++idx) {
            for (auto& [fid, thumb] : worker_thumbs[idx])
                out.keyframe_thumbnails.emplace(fid, std::move(thumb));
            for (auto& [fid, mask] : worker_masks[idx])
                out.keyframe_masks.emplace(fid, std::move(mask));
            if (worker_rig_meta[idx])
                out.rig_clip_meta.emplace(static_cast<uint32_t>(chunks[idx].clip_index),
                                          std::move(*worker_rig_meta[idx]));
            for (auto& [fid, pts] : worker_rig_pts[idx])
                out.rig_frame_pts.emplace(fid, pts);
            for (auto& [fid, sidx] : worker_rig_src_idx[idx])
                out.rig_frame_source_index.emplace(fid, sidx);
        }
        // An underestimated duration may have exhausted the budget out of order.
        // Leave the map empty so Session retries in recording order.
        if (!stop.stop_requested() && options.maximum_frames && frame_attempts.load(std::memory_order_relaxed) > options.maximum_frames)
            return out;
        // Prefer a calibrated dual-fisheye rig submap as the initial target camera when present.
        bool picked_initial_cam = false;
        for (const auto& sm : submaps) {
            if (sm.map && sm.map->numKeyframes() > 0 && sm.camera.isRig()) {
                out.merged_camera = sm.camera;
                picked_initial_cam = true;
                break;
            }
        }
        if (!picked_initial_cam) {
            for (const auto& sm : submaps) {
                if (sm.map && sm.map->numKeyframes() > 0) {
                    out.merged_camera = sm.camera;
                    break;
                }
            }
        }
        if (!stop.stop_requested()) {
            if (live) {
                {
                    std::lock_guard lock(follow_state->mutex);
                    for (auto& st : follow_state->statuses) {
                        if (st.state == SubmapWorkerState::Done)
                            st.state = SubmapWorkerState::Merging;
                    }
                }
                emit_status_snapshot(std::format("Merging {} submaps & running Global BA…", chunks.size()));
            }
            SubmapMergeOptions mopts;
            mopts.min_place_score = 0.12f;
            mopts.min_inliers = 14;
            mopts.fix_scale = false;
            mopts.run_global_ba = options.final_sparse_ba_budget_seconds > 0.0;
            mopts.global_ba_budget_seconds =
                options.final_sparse_ba_budget_seconds > 0.0 ? options.final_sparse_ba_budget_seconds : 10.0;
            out.merge_report = mergeSubmaps(*out.merged_map, out.merged_camera, submaps, mopts, stop);
        }
        populate_chunk_accounting(out.merge_report);

        out.finishMerge(worker_img_paths, stop);
        if (!out.keyframe_image_paths.empty())
            images.directory.clear();
        return out;
    }

    void ParallelSubmapResult::finishMerge(std::vector<ImagePaths>& worker_images, const std::stop_token stop) {
        if (!merged_map || merged_map->numKeyframes() == 0)
            return;
        if (!stop.stop_requested())
            gps_metric_report = engine::SlamEngine::applyGpsMetricRescalingToMap(*merged_map, merged_camera);

        // Session publishes a nonempty map even when cancellation interrupted the merge.
        for (auto& paths : worker_images)
            keyframe_image_paths.merge(paths);
    }

    void populateSnapshotFromMergedMap(const ParallelSubmapResult& result, Snapshot& state) {
        if (!result.merged_map)
            return;
        const auto& map = *result.merged_map;
        const auto& camera = result.merged_camera;
        std::lock_guard lock(map.mutex);

        state.map_version = map.geometry_version;
        state.map_warp_epoch = std::max(state.map_warp_epoch + 1, map.warp_epoch);
        ++state.bulk_revision;
        state.parallel_submap_active = false;
        state.followed_submap_index = -1;
        state.requested_submap_index = -1;
        state.followed_submap_label.clear();
        state.followed_submap_state.clear();
        state.followed_submap_loop_closures = 0;
        state.followed_submap_loop_arcs.clear();
        state.followed_submap_timeline.reset();
        state.followed_submap_timestamp = 0.0;
        state.followed_submap_duration = 0.0;
        state.live_camera_is_ghost = false;
        state.active_tracked_landmarks.clear();
        state.preview = {};
        state.preview_right = {};
        state.preview_ref = {};
        state.preview_ref_right = {};
        state.has_preview_source_frame_left = false;
        state.has_preview_source_frame_right = false;
        ++state.preview_revision_left;
        ++state.preview_ref_revision_left;
        state.trajectory_history.reset();
        state.frames = result.total_frames_processed;
        state.lost_frames = result.total_lost_frames;
        state.sky_masked_keypoints = result.total_sky_masked_keypoints;
        state.submap_merge_summary.valid = true;
        state.submap_merge_summary.submaps_total = result.merge_report.submaps_total;
        state.submap_merge_summary.submaps_merged = result.merge_report.submaps_merged;
        state.submap_merge_summary.submaps_disconnected = result.merge_report.submaps_disconnected;
        state.submap_merge_summary.submaps_empty = result.merge_report.submaps_empty;
        state.submap_merge_summary.submaps_failed = result.merge_report.submaps_failed;
        state.submap_merge_summary.submaps_cancelled = result.merge_report.submaps_cancelled;
        state.submap_merge_summary.seam_matches = result.merge_report.seam_matches;
        state.submap_merge_summary.fused_landmarks = result.merge_report.landmarks_fused;
        state.submap_merge_summary.global_ba_applied = result.merge_report.ba_applied;
        state.submap_merge_summary.global_ba_budget_exhausted = result.merge_report.ba_budget_exhausted;
        state.submap_merge_summary.merge_seconds = result.merge_report.merge_seconds;
        state.submap_merge_summary.disconnected_clip_names.clear();
        if (!result.merge_report.disconnected_chunk_labels.empty()) {
            state.submap_merge_summary.disconnected_clip_names = result.merge_report.disconnected_chunk_labels;
        } else {
            for (const uint32_t cid : result.merge_report.disconnected_clip_ids) {
                if (cid < state.source_video_paths.size()) {
                    state.submap_merge_summary.disconnected_clip_names.push_back(
                        core::path_to_utf8(state.source_video_paths[cid].filename()));
                } else {
                    state.submap_merge_summary.disconnected_clip_names.push_back(
                        std::format("#{}", cid + 1));
                }
            }
        }
        state.submap_merge_summary.empty_clip_names = result.merge_report.empty_chunk_labels;
        state.submap_merge_summary.failed_clip_names = result.merge_report.failed_chunk_labels;
        for (auto& ws : state.submap_workers) {
            if (ws.state == SubmapWorkerState::Merging)
                ws.state = SubmapWorkerState::Done;
        }
        state.decoded_source_frames = result.video_counters.decoded_frames;
        state.hardware_frames = result.video_counters.hardware_frames;
        state.software_frames = result.video_counters.cpu_frames;
        state.color_converted_frames = result.video_counters.color_converted_frames;
        state.hw_to_cpu_transfers = result.video_counters.hw_to_cpu_transfers;
        state.hdr_tonemap_init_seconds = result.video_counters.hdr_tonemap_init_seconds;
        state.hdr_tonemap_seconds = result.video_counters.hdr_tonemap_seconds;
        state.hdr_tonemap_readback_seconds = result.video_counters.hdr_tonemap_readback_seconds;
        state.color_conversion_backend = result.video_counters.color_conversion_backend;
        state.hardware_decode = result.hardware_decode;
        state.decoder_fallback = result.decoder_fallback;
        if (!result.resolved_streams.empty()) {
            std::map<io::video::VideoColorStreamKey, io::video::ResolvedVideoColor> merged_resolved;
            if (state.resolved_video_colors) {
                for (const auto& [k, v] : state.resolved_video_colors->entries()) {
                    if (k.stream_index >= 0)
                        merged_resolved.emplace(k, v);
                }
            }
            for (const auto& [k, v] : result.resolved_streams) {
                if (k.stream_index >= 0)
                    merged_resolved.insert_or_assign(k, v);
            }
            state.resolved_video_colors = std::make_shared<const io::video::VideoStreamColorTable>(
                io::video::VideoStreamColorTable::fromResolved(merged_resolved));
        }

        // Export sparse landmarks + normals + track length + parallax.
        std::vector<float> pts, cols, nrms, pars;
        std::vector<int32_t> tracks;
        std::unordered_map<uint32_t, Eigen::Vector3d> lm_positions;
        pts.reserve(map.landmarks.size() * 3);
        cols.reserve(map.landmarks.size() * 3);
        nrms.reserve(map.landmarks.size() * 3);
        pars.reserve(map.landmarks.size());
        tracks.reserve(map.landmarks.size());
        lm_positions.reserve(map.landmarks.size());
        for (const auto& [id, lm] : map.landmarks) {
            if (!lm || lm->erased || !lm->position.allFinite())
                continue;
            lm_positions[id] = lm->position;
            pts.push_back(float(lm->position.x()));
            pts.push_back(float(lm->position.y()));
            pts.push_back(float(lm->position.z()));
            cols.push_back(lm->color[0]);
            cols.push_back(lm->color[1]);
            cols.push_back(lm->color[2]);
            if (lm->mean_normal.allFinite() && lm->mean_normal.squaredNorm() > 1e-8) {
                const Eigen::Vector3d out_n = (-lm->mean_normal).normalized();
                nrms.push_back(float(out_n.x()));
                nrms.push_back(float(out_n.y()));
                nrms.push_back(float(out_n.z()));
            } else {
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
            }
            tracks.push_back(int32_t(std::min<size_t>(lm->observations.size(), size_t(INT32_MAX))));
            pars.push_back(lm->max_parallax_deg);
        }
        state.map_points = pts.size() / 3;
        state.points = core::Tensor::empty({state.map_points, 3}, core::Device::CPU);
        state.colors = core::Tensor::empty({state.map_points, 3}, core::Device::CPU);
        state.point_normals = core::Tensor::empty({state.map_points, 3}, core::Device::CPU);
        state.point_track_lengths = core::Tensor::empty({state.map_points}, core::Device::CPU, core::DataType::Int32);
        state.point_parallax_deg = core::Tensor::empty({state.map_points}, core::Device::CPU);
        if (!pts.empty()) {
            std::copy(pts.begin(), pts.end(), state.points.ptr<float>());
            std::copy(cols.begin(), cols.end(), state.colors.ptr<float>());
            std::copy(nrms.begin(), nrms.end(), state.point_normals.ptr<float>());
            std::copy(tracks.begin(), tracks.end(), state.point_track_lengths.ptr<int32_t>());
            std::copy(pars.begin(), pars.end(), state.point_parallax_deg.ptr<float>());
        }

        // Export keyframes + depth anchors + persisted image paths/thumbnails.
        state.has_hybrid_clips = result.has_hybrid_clips || camera.isHybrid();
        if (result.operator_mask_status != OperatorMaskStatus::Off)
            state.operator_mask_status = result.operator_mask_status;
        if (result.effective_capture_masks)
            state.capture_masks = result.effective_capture_masks;
        const bool per_sample_mono_colmap =
            (!camera.isRig() && camera.monoCameraCount() > 1) || camera.isHybrid();

        auto fill_mono_colmap = [](CameraSample& c, const Calibration& cal, int src_w, int src_h) {
            c.clip_lens_count = 1;
            c.lens_index = 0;
            c.image_width = cal.width;
            c.image_height = cal.height;
            c.fx = cal.fx;
            c.fy = cal.fy;
            c.cx = cal.cx;
            c.cy = cal.cy;
            const int col_w = src_w > 0 ? src_w : cal.width;
            const int col_h = src_h > 0 ? src_h : cal.height;
            const double sx = cal.width > 0 ? double(col_w) / double(cal.width) : 1.0;
            const double sy = cal.height > 0 ? double(col_h) / double(cal.height) : 1.0;
            c.colmap_width = col_w;
            c.colmap_height = col_h;
            if (cal.model == Calibration::Model::Fisheye) {
                c.colmap_model_id = 5;
                c.colmap_params = {cal.fx * sx, cal.fy * sy, (cal.cx + 0.5) * sx, (cal.cy + 0.5) * sy,
                                   cal.k[0], cal.k[1], cal.k[2], cal.k[3]};
            } else if (cal.model == Calibration::Model::RadialTangential) {
                if (std::abs(cal.k[2]) > 1e-12) {
                    c.colmap_model_id = 6;
                    c.colmap_params = {cal.fx * sx, cal.fy * sy, (cal.cx + 0.5) * sx, (cal.cy + 0.5) * sy,
                                       cal.k[0], cal.k[1], cal.p1, cal.p2, cal.k[2], 0.0, 0.0, 0.0};
                } else {
                    c.colmap_model_id = 4;
                    c.colmap_params = {cal.fx * sx, cal.fy * sy, (cal.cx + 0.5) * sx, (cal.cy + 0.5) * sy,
                                       cal.k[0], cal.k[1], cal.p1, cal.p2};
                }
            } else {
                c.colmap_model_id = 1;
                c.colmap_params = {cal.fx * sx, cal.fy * sy, (cal.cx + 0.5) * sx, (cal.cy + 0.5) * sy};
            }
        };

        auto make_rig_lens_sample = [&](const engine::SE3& rig_pose_cw,
                                        const double timestamp,
                                        const uint32_t sample_id,
                                        const uint64_t frame_uid,
                                        const uint32_t clip_id,
                                        const uint8_t body_idx,
                                        const unsigned lens,
                                        const double local_ts,
                                        const bool is_kf) -> std::optional<CameraSample> {
            const size_t rb_idx = camera.bodyRigIndex(body_idx);
            if (rb_idx >= camera.rigBodyCount())
                return std::nullopt;
            const auto& rig_body = camera.rigBodyOptions(rb_idx);
            if (!rig_body.uses_camera(lens))
                return std::nullopt;
            const auto& rc = rig_body.cameras[lens];
            engine::SE3 lens_pose_cw;
            lens_pose_cw.R = rc.R_sr * rig_pose_cw.R;
            lens_pose_cw.t = rc.R_sr * rig_pose_cw.t + rc.t_sr;
            CameraSample c = makeCameraSampleFromSE3(lens_pose_cw, timestamp, sample_id);
            c.is_slam_keyframe = is_kf;
            c.clip_lens_count = 2;
            c.lens_index = lens;
            c.source_video_index = clip_id;
            c.source_frame_uid = frame_uid;
            c.source_local_timestamp = local_ts;
            c.source_display_rotation = 0;
            c.map_version = state.map_version;
            c.image_width = rc.image.output_width > 0 ? rc.image.output_width : rig_body.processing_width_per_camera;
            c.image_height = rc.image.output_height > 0 ? rc.image.output_height : rig_body.processing_height_per_camera;
            c.fx = std::abs(rc.calibration.camera_matrix(0, 0) * rc.image.scale_x);
            c.fy = std::abs(rc.calibration.camera_matrix(1, 1) * rc.image.scale_y);
            const Eigen::Vector2d pp = rc.image.forward(rc.calibration.camera_matrix.block<2, 1>(0, 2));
            c.cx = pp.x();
            c.cy = pp.y();
            c.theta_max_rad = rc.calibration.theta_max;
            if (const auto mit = result.rig_clip_meta.find(clip_id); mit != result.rig_clip_meta.end()) {
                const auto& rmeta = mit->second;
                c.source_video_path = rmeta.track_paths[lens];
                c.video_stream_index = rmeta.stream_indices[lens];
                c.source_image_width = rmeta.source_width[lens];
                c.source_image_height = rmeta.source_height[lens];
                const auto& nc = rmeta.native_colmap[lens];
                if (nc.model_id > 0 && !nc.params.empty()) {
                    c.colmap_model_id = nc.model_id;
                    c.colmap_params = nc.params;
                    c.colmap_width = nc.width;
                    c.colmap_height = nc.height;
                }
                if (rmeta.native_valid_masks[lens].is_valid())
                    c.native_valid_mask = rmeta.native_valid_masks[lens];
            }
            if (const auto pit = result.rig_frame_pts.find(frame_uid); pit != result.rig_frame_pts.end())
                c.source_pts = pit->second[lens];
            if (const auto sit = result.rig_frame_source_index.find(frame_uid); sit != result.rig_frame_source_index.end())
                c.source_frame_index = sit->second;
            c.capture_masks = state.capture_masks;
            return c;
        };

        state.cameras.clear();
        state.cameras.reserve(map.keyframe_order.size() * (camera.isRig() ? 2u : 1u));
        uint32_t next_hybrid_cam_id = 1;
        for (const uint32_t kid : map.keyframe_order) {
            const auto kf = map.getKeyframe(kid);
            if (!kf)
                continue;
            if (camera.bodyIsDualFisheye(kf->mono_camera_index)) {
                for (unsigned lens = 0; lens < 2; ++lens) {
                    const uint32_t sample_id = camera.isHybrid() ? next_hybrid_cam_id++ : (kf->id * 2u + lens);
                    auto sample = make_rig_lens_sample(
                        kf->pose_cw, kf->timestamp, sample_id, kf->frame_id,
                        kf->clip_id, kf->mono_camera_index, lens, kf->source_local_timestamp, true);
                    if (!sample)
                        continue;
                    sample->spanning_root_id = kf->spanning_root;
                    sample->pair_index = kf->id;
                    state.cameras.push_back(std::move(*sample));
                }
                continue;
            }
            const uint32_t sample_id = camera.isHybrid() ? next_hybrid_cam_id++ : kf->id;
            auto c = makeCameraSampleFromSE3(kf->pose_cw, kf->timestamp, sample_id);
            c.is_slam_keyframe = true;
            c.clip_lens_count = 1;
            c.source_video_index = kf->clip_id;
            c.source_video_path = kf->source_video_path;
            c.video_stream_index = kf->video_stream_index;
            c.source_image_path = kf->source_image_path;
            c.source_mask_path = kf->source_mask_path;
            c.source_local_timestamp = kf->source_local_timestamp;
            c.source_display_rotation = kf->display_rotation;
            c.source_image_width = kf->source_image_width;
            c.source_image_height = kf->source_image_height;
            c.source_pts = kf->source_pts;
            c.sharpness = kf->sharpness;
            c.spanning_root_id = kf->spanning_root;
            c.map_version = state.map_version;
            c.depth_image_quarter_turns = depthQuarterTurnsForDisplayRotation(
                kf->display_rotation >= 0 ? kf->display_rotation : state.display_rotation);
            if (per_sample_mono_colmap) {
                const size_t mslot = camera.bodyMonoSlot(kf->mono_camera_index);
                fill_mono_colmap(c, camera.monoCalibration(static_cast<unsigned>(mslot)),
                                 kf->source_image_width, kf->source_image_height);
            }
            if (const auto pit = result.keyframe_image_paths.find(kf->frame_id); pit != result.keyframe_image_paths.end()) {
                c.image_path = pit->second;
            }
            if (const auto mit = result.keyframe_masks.find(kf->frame_id); mit != result.keyframe_masks.end()) {
                c.depth_valid_mask = mit->second;
            }
            if (const auto nmit = result.clip_native_valid_masks.find(kf->clip_id);
                nmit != result.clip_native_valid_masks.end() && nmit->second.is_valid()) {
                c.native_valid_mask = nmit->second;
            }
            if (const auto tit = result.keyframe_thumbnails.find(kf->frame_id); tit != result.keyframe_thumbnails.end()) {
                c.image_rgb = tit->second;
                if (c.image_width == 0 && tit->second.is_valid() && tit->second.ndim() >= 2) {
                    c.image_height = int(tit->second.shape()[0]);
                    c.image_width = int(tit->second.shape()[1]);
                }
            }

            std::vector<float> anchors;
            auto measured = std::make_shared<DepthAnchorObservations>();
            anchors.reserve(kf->observations.size() * 3);
            for (size_t i = 0; i < kf->landmark_ids.size(); ++i) {
                const uint32_t lm_id = kf->landmark_ids[i];
                if (lm_id == 0)
                    continue;
                const auto lmit = lm_positions.find(lm_id);
                if (lmit == lm_positions.end())
                    continue;
                const Eigen::Vector3d pc = kf->pose_cw * lmit->second;
                if (!pc.allFinite() || pc.z() <= 1e-4)
                    continue;
                anchors.push_back(float(pc.x()));
                anchors.push_back(float(pc.y()));
                anchors.push_back(float(pc.z()));
                measured->landmark_ids.push_back(lm_id);
                measured->keypoint_indices.push_back(uint32_t(i));
                measured->observation_ids.push_back(((uint64_t(kf->id) << 32) | uint32_t(i)) + 1);
                measured->physical_observation_ids.push_back(
                    ((uint64_t(kf->id) << 32) | kf->observations[i].physical_group) + 1);
                const auto& b = kf->observations[i].bearing_sensor;
                measured->observed_bearings.push_back({b.x(), b.y(), b.z()});
            }
            const size_t count = anchors.size() / 3;
            c.depth_anchors = core::Tensor::from_vector(anchors, {count, 3}, core::Device::CPU);
            c.depth_observations = std::move(measured);
            state.cameras.push_back(std::move(c));
        }
        state.keyframes = state.cameras.size();

        // Export trajectory with resolved poses and per-camera intrinsics.
        state.trajectory.clear();
        state.trajectory.reserve(map.trajectory.size());
        state.tracked_rig_cameras.clear();
        const auto resolved_poses = map.resolveTrajectoryPoses();
        uint32_t prev_clip = UINT32_MAX;
        bool pending_segment_break = false;
        uint32_t next_rig_traj_id = 1;
        for (size_t ti = 0; ti < map.trajectory.size(); ++ti) {
            const auto& rec = map.trajectory[ti];
            if (rec.pruned) {
                pending_segment_break = pending_segment_break || rec.starts_segment;
                continue;
            }
            const bool rec_is_rig = camera.bodyIsDualFisheye(rec.mono_camera_index);
            auto c = makeCameraSampleFromSE3(resolved_poses[ti], rec.timestamp, uint32_t(rec.frame_id & 0xFFFFFFFFULL));
            c.clip_lens_count = rec_is_rig ? 2 : 1;
            c.source_video_index = rec.clip_id;
            c.source_frame_uid = rec.frame_id;
            c.source_local_timestamp = rec.source_local_timestamp;
            c.source_pts = rec.source_pts;
            c.source_image_width = rec.source_image_width;
            c.source_image_height = rec.source_image_height;
            c.source_display_rotation = rec.display_rotation;
            c.sharpness = rec.sharpness;
            c.source_image_path = rec.source_image_path;
            c.source_mask_path = rec.source_mask_path;
            c.starts_segment = pending_segment_break || rec.starts_segment || (prev_clip != rec.clip_id);
            pending_segment_break = false;
            if (rec_is_rig) {
                for (unsigned lens = 0; lens < 2; ++lens) {
                    if (auto rsample = make_rig_lens_sample(
                            resolved_poses[ti], rec.timestamp, next_rig_traj_id++, rec.frame_id,
                            rec.clip_id, rec.mono_camera_index, lens, rec.source_local_timestamp, false)) {
                        rsample->pair_index = ti;
                        state.tracked_rig_cameras.push_back(std::move(*rsample));
                    }
                }
            } else if (per_sample_mono_colmap) {
                const size_t mslot = camera.bodyMonoSlot(rec.mono_camera_index);
                fill_mono_colmap(c, camera.monoCalibration(static_cast<unsigned>(mslot)),
                                 rec.source_image_width, rec.source_image_height);
            }
            prev_clip = rec.clip_id;
            state.trajectory.push_back(std::move(c));
        }

        // Compute post-merge median reprojection error across active landmark observations.
        state.rmse = 0.0;
        state.reprojection_median_px = 0.0;
        state.image_rmse = 0.0;
        {
            std::vector<double> reproj_errs;
            reproj_errs.reserve(map.landmarks.size() * 3);
            for (const auto& [lid, lm] : map.landmarks) {
                (void)lid;
                if (!lm || lm->erased || !lm->position.allFinite())
                    continue;
                for (const auto& [okf_id, oidx] : lm->observations) {
                    const auto okf = map.getKeyframe(okf_id);
                    if (!okf || okf->erased || oidx >= okf->observations.size())
                        continue;
                    const auto& obs = okf->observations[oidx];
                    const unsigned sensor =
                        camera.isRig() ? unsigned(obs.sensor) : unsigned(okf->mono_camera_index);
                    Eigen::Vector2d uv;
                    if (camera.projectRig(sensor, okf->pose_cw * lm->position, uv, false)) {
                        const double e = (uv - obs.pixel).norm();
                        if (std::isfinite(e) && e < 50.0)
                            reproj_errs.push_back(e);
                    }
                }
            }
            if (!reproj_errs.empty()) {
                const size_t mid = reproj_errs.size() / 2;
                std::nth_element(reproj_errs.begin(), reproj_errs.begin() + mid, reproj_errs.end());
                state.rmse = reproj_errs[mid];
                state.reprojection_median_px = state.rmse;
                state.image_rmse = state.rmse;
            }
        }

        // Export provenance links.
        state.observation_links.clear();
        state.observation_links.reserve(map.provenance.size());
        for (const auto& rec : map.provenance) {
            ObservationLink link;
            link.observation_id = rec.observation_id;
            link.track_id = rec.chain_id;
            link.chain_id_a = rec.chain_id;
            link.chain_id_b = rec.chain_id;
            link.keyframe_a = rec.kf_a;
            link.keyframe_b = rec.kf_b;
            link.keypoint_a = rec.obs_a;
            link.keypoint_b = rec.obs_b;
            link.origin = rec.origin == engine::LinkOrigin::Loop            ? ObservationOrigin::Loop
                          : rec.origin == engine::LinkOrigin::LocalGeometry ? ObservationOrigin::LocalGeometry
                                                                            : ObservationOrigin::Sequential;
            link.image_sigma_px = 0.5f * (rec.sigma_a + rec.sigma_b);
            link.empirical_weight = 1.0f / std::max(1.0f, link.image_sigma_px);
            state.observation_links.push_back(link);
        }

        if (!camera.isRig() && camera.monoCameraCount() > 0) {
            const Calibration& cal0 = camera.monoCalibration(0);
            state.image_width = cal0.width;
            state.image_height = cal0.height;
            state.fx = cal0.fx;
            state.fy = cal0.fy;
            state.cx = cal0.cx;
            state.cy = cal0.cy;
            state.fisheye = cal0.model == Calibration::Model::Fisheye;
            state.radial_distortion = cal0.k;
            state.tangential_distortion = {cal0.p1, cal0.p2};
            state.centered_principal_point = cal0.centered_principal_point;
            if (state.calibration_source.empty())
                state.calibration_source = cal0.source;
            state.lens_count = 1;
        } else if (camera.isRig()) {
            state.lens_count = 2;
            state.fisheye = true;
            if (!state.cameras.empty()) {
                const auto& c0 = state.cameras.front();
                state.image_width = c0.image_width;
                state.image_height = c0.image_height;
                state.fx = c0.fx;
                state.fy = c0.fy;
                state.cx = c0.cx;
                state.cy = c0.cy;
            }
            if (state.calibration_source.empty()) {
                state.calibration_source = camera.isHybrid()
                                               ? "Hybrid dual-fisheye 360° + monocular calibration"
                                               : "Dual-fisheye rig calibration";
            }
        }
        if (state.source_image_width <= 0 || state.source_image_height <= 0) {
            for (const auto& c : state.cameras) {
                if (c.source_image_width > 0 && c.source_image_height > 0) {
                    state.source_image_width = c.source_image_width;
                    state.source_image_height = c.source_image_height;
                    if (state.source_video_path.empty() && !c.source_video_path.empty())
                        state.source_video_path = c.source_video_path;
                    break;
                }
            }
        }
        state.tracked_frames = state.trajectory.size();
        // Reset display_rotation deterministically from merged source cameras (never from whichever
        // worker preview was last clicked) and compute visual gravity using per-sample display rotations.
        state.display_rotation = 0;
        for (const auto& c : state.cameras) {
            if (c.is_slam_keyframe) {
                state.display_rotation = c.source_display_rotation;
                break;
            }
        }
        state.gravity_alignment = {};
        if (result.gps_metric_report.rescaled && result.gps_metric_report.has_enu_orientation) {
            glm::dmat3 R_enu(1.0);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    R_enu[c][r] = result.gps_metric_report.R_map_from_enu(r, c);
            const auto gps_grav = makeGpsEnuAlignment(
                R_enu, result.gps_metric_report.inliers, result.gps_metric_report.median_err_m);
            if (gps_grav.available) {
                state.gravity_alignment = gps_grav;
            }
        }
        if (!state.gravity_alignment.available) {
            const auto traj = state.trajectorySamples();
            std::vector<glm::dvec3> centers;
            std::vector<glm::dvec3> downs;
            centers.reserve(traj.size());
            downs.reserve(traj.size());
            for (const auto& sample : traj) {
                centers.push_back(sample.center);
                const auto cam_down = DisplayOrientation(sample.source_display_rotation).displayDownInCamera();
                downs.push_back(sample.rotation * cam_down);
            }
            const auto visual_grav = estimateVisualGravity(centers, downs, nullptr, 0);
            if (visual_grav.available) {
                state.gravity_alignment = visual_grav;
            }
        }
        state.state = "Tracking";
    }

} // namespace lfs::slam
