/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "engine/initializer.hpp"
#include "engine/optimizer.hpp"
#include "sift_matcher.hpp"
#include <core/logger.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <random>

namespace lfs::slam::engine {

    namespace {
        constexpr double kRadToDeg = 180.0 / std::numbers::pi;

        double quantile(std::vector<double> vals, double q) {
            if (vals.empty())
                return 0.0;
            const size_t idx = std::min(vals.size() - 1, size_t(q * double(vals.size() - 1)));
            std::nth_element(vals.begin(), vals.begin() + idx, vals.end());
            return vals[idx];
        }

        // Match observations between two frames per sensor using a single batched GPU call.
        std::vector<std::pair<int, int>> matchFramesPerSensor(
            const CameraModel& camera,
            const FrameData& f1,
            const FrameData& f2,
            const SiftMatchConfig& cfg) {
            if (!camera.isRig()) {
                return matchSiftGpuBytes(
                    f1.descriptors, static_cast<uint32_t>(f1.observations.size()),
                    f2.descriptors, static_cast<uint32_t>(f2.observations.size()),
                    cfg);
            }

            // Pack per-sensor descriptors for a single batched GPU match across all N sensors.
            const unsigned n_sensors = camera.sensorCount();
            std::vector<std::vector<uint8_t>> d1(n_sensors), d2(n_sensors);
            std::vector<std::vector<int>> map1(n_sensors), map2(n_sensors);
            for (size_t i = 0; i < f1.observations.size(); ++i) {
                const unsigned s = f1.observations[i].sensor;
                if (s < n_sensors && camera.usesSensor(s)) {
                    map1[s].push_back(int(i));
                    const uint8_t* row = f1.descRow(i);
                    d1[s].insert(d1[s].end(), row, row + kRootSiftDim);
                }
            }
            for (size_t i = 0; i < f2.observations.size(); ++i) {
                const unsigned s = f2.observations[i].sensor;
                if (s < n_sensors && camera.usesSensor(s)) {
                    map2[s].push_back(int(i));
                    const uint8_t* row = f2.descRow(i);
                    d2[s].insert(d2[s].end(), row, row + kRootSiftDim);
                }
            }

            std::vector<DescriptorBatchItem> items;
            std::vector<DescriptorBatchPair> pairs;
            std::vector<unsigned> pair_sensor;
            for (unsigned s = 0; s < n_sensors; ++s) {
                if (!camera.usesSensor(s) || map1[s].empty() || map2[s].empty())
                    continue;
                const uint32_t idx1 = static_cast<uint32_t>(items.size());
                items.push_back({d1[s], static_cast<uint32_t>(map1[s].size())});
                const uint32_t idx2 = static_cast<uint32_t>(items.size());
                items.push_back({d2[s], static_cast<uint32_t>(map2[s].size())});
                pairs.push_back({idx1, idx2});
                pair_sensor.push_back(s);
            }
            if (pairs.empty())
                return {};
            const auto batch = matchSiftGpuBatch(items, pairs, cfg);
            std::vector<std::pair<int, int>> out;
            for (size_t p = 0; p < batch.size(); ++p) {
                const unsigned s = pair_sensor[p];
                out.reserve(out.size() + batch[p].size());
                for (const auto& [i1, i2] : batch[p]) {
                    out.emplace_back(map1[s][i1], map2[s][i2]);
                }
            }
            return out;
        }
    } // namespace

    Initializer::Initializer(const CameraModel& camera) : camera_(camera) {}

    void Initializer::reset() {
        has_ref_ = false;
        ref_frame_ = {};
        frames_since_ref_ = 0;
        low_parallax_wait_frames_ = 0;
        sharp_commit_wait_frames_ = 0;
        ref_sharp_promotions_ = 0;
    }

    InitResult Initializer::tryInitialize(const FrameData& curr_frame) {
        InitResult result;
        const size_t min_obs = camera_.isRig() ? 120 : 100;
        if (curr_frame.observations.size() < min_obs) {
            result.status = InitStatus::WaitingForFeatures;
            result.sharp_promotions = ref_sharp_promotions_;
            return result;
        }

        if (!has_ref_) {
            ref_frame_ = curr_frame;
            has_ref_ = true;
            frames_since_ref_ = 0;
            low_parallax_wait_frames_ = 0;
            sharp_commit_wait_frames_ = 0;
            ref_sharp_promotions_ = 0;
            result.status = InitStatus::WaitingForMotion;
            return result;
        }
        ++frames_since_ref_;

        SiftMatchConfig cfg;
        cfg.max_ratio = 0.80f;
        cfg.max_distance = 0.68f;
        cfg.cross_check = true;
        cfg.min_num_matches = 25;

        auto matches = matchFramesPerSensor(camera_, ref_frame_, curr_frame, cfg);
        result.raw_matches = matches;

        const size_t min_matches = camera_.isRig() ? 70 : 65;
        if (matches.size() < min_matches) {
            // Lost overlap before parallax built up; promote current frame as new reference.
            ref_frame_ = curr_frame;
            frames_since_ref_ = 0;
            low_parallax_wait_frames_ = 0;
            sharp_commit_wait_frames_ = 0;
            ref_sharp_promotions_ = 0;
            result.raw_matches.clear();
            result.status = InitStatus::WaitingForMotion;
            return result;
        }

        // Wait enough frames for genuine translational parallax on high-FPS video,
        // while letting wide-baseline image sequences or rapid turns test Essential immediately.
        const int min_init_frames = camera_.isRig() ? 5 : 3;
        const size_t min_frame_obs = std::max<size_t>(1, std::min(ref_frame_.observations.size(), curr_frame.observations.size()));
        const double match_ratio = double(matches.size()) / double(min_frame_obs);
        const bool wide_baseline_step = (!camera_.isRig() && match_ratio < 0.45) ||
                                        (curr_frame.timestamp - ref_frame_.timestamp >= 0.20);
        const bool sharper_ref_ready =
            ref_frame_.sharpness > 0.0f && curr_frame.sharpness > 0.0f &&
            matches.size() >= min_matches && match_ratio >= 0.45 &&
            curr_frame.sharpness > 1.20f * ref_frame_.sharpness &&
            curr_frame.observations.size() >= size_t(0.85 * double(ref_frame_.observations.size()));
        auto promote_sharper_ref = [&]() -> InitResult {
            ref_frame_ = curr_frame;
            frames_since_ref_ = 0;
            low_parallax_wait_frames_ = 0;
            sharp_commit_wait_frames_ = 0;
            ++ref_sharp_promotions_;
            result.raw_matches.clear();
            result.status = InitStatus::RefPromotedSharper;
            result.sharp_promotions = ref_sharp_promotions_;
            return result;
        };
        if (frames_since_ref_ < min_init_frames && !wide_baseline_step) {
            if (sharper_ref_ready)
                return promote_sharper_ref();
            result.status = InitStatus::WaitingForMotion;
            result.sharp_promotions = ref_sharp_promotions_;
            return result;
        }

        // Collect unit rig-frame bearings for all matches.
        const size_t n = matches.size();
        std::vector<Eigen::Vector3d> b1(n), b2(n);
        for (size_t i = 0; i < n; ++i) {
            b1[i] = ref_frame_.observations[matches[i].first].rig_dir;
            b2[i] = curr_frame.observations[matches[i].second].rig_dir;
        }

        const auto [init_s_begin, init_s_end] = camera_.activeSensorRange(curr_frame.mono_camera_index);
        double focal_sum = 0.0;
        unsigned focal_cnt = 0;
        for (unsigned s = init_s_begin; s < init_s_end; ++s) {
            if (camera_.usesSensor(s)) {
                focal_sum += camera_.focal(s);
                ++focal_cnt;
            }
        }
        const double avg_focal =
            focal_cnt > 0 ? (focal_sum / double(focal_cnt)) : camera_.focal(camera_.primarySensor(curr_frame.mono_camera_index));
        // Angular epipolar tolerance ~ 3.0 pixels.
        const double ang_thresh = 3.0 / std::max(200.0, avg_focal);
        const double ang_thresh_sq = ang_thresh * ang_thresh;

        // 1) 5-point Essential Matrix RANSAC with adaptive early stopping (fast + handles
        //    perspective, wide fisheye, 360 dual-fisheye rigs, and planar scenes!).
        // Seed on the clip-local frame index (low 32 bits) so parallel submap tracking
        // initializes identically regardless of clip/chunk index assignment.
        std::mt19937_64 rng(0x494E4954ULL ^ (curr_frame.frame_id & 0xFFFFFFFFULL));
        std::uniform_int_distribution<size_t> dist(0, n - 1);

        Eigen::Matrix3d best_E = Eigen::Matrix3d::Zero();
        size_t best_E_inliers = 0;
        double best_E_score = std::numeric_limits<double>::infinity();
        int e_limit = 90;

        for (int iter = 0; iter < e_limit; ++iter) {
            std::array<size_t, 5> idx{};
            bool dup = false;
            for (int k = 0; k < 5; ++k) {
                idx[k] = dist(rng);
                for (int prev = 0; prev < k; ++prev) {
                    if (idx[k] == idx[prev]) {
                        dup = true;
                        break;
                    }
                }
                if (dup)
                    break;
            }
            if (dup)
                continue;
            std::array<Eigen::Vector3d, 5> s1, s2;
            for (int k = 0; k < 5; ++k) {
                s1[k] = b1[idx[k]];
                s2[k] = b2[idx[k]];
            }
            const auto candidates = solveEssential5Point(s1, s2);
            for (const auto& E : candidates) {
                size_t inl = 0;
                double score = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    const Eigen::Vector3d l2 = E * b1[i];
                    const Eigen::Vector3d l1 = E.transpose() * b2[i];
                    const double num = b2[i].dot(l2);
                    const double denom = l1.squaredNorm() + l2.squaredNorm();
                    if (denom > 1e-16) {
                        const double err2 = (num * num) / (0.5 * denom);
                        if (err2 < ang_thresh_sq) {
                            ++inl;
                            score += err2;
                        } else {
                            score += ang_thresh_sq;
                        }
                    } else {
                        score += ang_thresh_sq;
                    }
                }
                if (inl > best_E_inliers || (inl == best_E_inliers && score < best_E_score)) {
                    best_E = E;
                    best_E_inliers = inl;
                    best_E_score = score;
                    const double r = double(inl) / double(n);
                    const double p5 = r * r * r * r * r;
                    if (p5 > 1e-5 && p5 < 0.99999) {
                        const int needed = int(std::ceil(std::log(0.01) / std::log(1.0 - p5)));
                        e_limit = std::min(e_limit, std::max(18, needed));
                    } else if (p5 >= 0.99999) {
                        e_limit = std::min(e_limit, iter + 4);
                    }
                }
            }
        }

        std::vector<SE3> h_candidates;

        // 2) For mono cameras, also compute bearing-space Homography fallback for flat-wall starts.
        if (!camera_.isRig()) {
            std::vector<size_t> front_idx;
            front_idx.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                if (b1[i].z() > 0.2 && b2[i].z() > 0.2)
                    front_idx.push_back(i);
            }
            if (front_idx.size() >= 40) {
                std::vector<Eigen::Vector2d> p1(front_idx.size()), p2(front_idx.size());
                for (size_t k = 0; k < front_idx.size(); ++k) {
                    const size_t i = front_idx[k];
                    p1[k] = b1[i].head<2>() / b1[i].z();
                    p2[k] = b2[i].head<2>() / b2[i].z();
                }
                std::uniform_int_distribution<size_t> hdist(0, front_idx.size() - 1);
                Eigen::Matrix3d best_H = Eigen::Matrix3d::Zero();
                size_t best_H_inliers = 0;
                const double h_thresh_sq = (3.5 / std::max(200.0, avg_focal)) * (3.5 / std::max(200.0, avg_focal));

                for (int iter = 0; iter < 120; ++iter) {
                    std::array<size_t, 4> idx{};
                    bool dup = false;
                    for (int k = 0; k < 4; ++k) {
                        idx[k] = hdist(rng);
                        for (int prev = 0; prev < k; ++prev)
                            if (idx[k] == idx[prev])
                                dup = true;
                    }
                    if (dup)
                        continue;
                    const std::array<Eigen::Vector2d, 4> s1 = {p1[idx[0]], p1[idx[1]], p1[idx[2]], p1[idx[3]]};
                    const std::array<Eigen::Vector2d, 4> s2 = {p2[idx[0]], p2[idx[1]], p2[idx[2]], p2[idx[3]]};
                    const auto H_opt = solveHomography4Point(s1, s2);
                    if (!H_opt)
                        continue;
                    const Eigen::Matrix3d& H = *H_opt;
                    size_t inl = 0;
                    for (size_t k = 0; k < front_idx.size(); ++k) {
                        const Eigen::Vector3d hp = H * Eigen::Vector3d(p1[k].x(), p1[k].y(), 1.0);
                        if (std::abs(hp.z()) > 1e-8) {
                            const Eigen::Vector2d proj = hp.head<2>() / hp.z();
                            if ((proj - p2[k]).squaredNorm() < h_thresh_sq)
                                ++inl;
                        }
                    }
                    if (inl > best_H_inliers) {
                        best_H = H;
                        best_H_inliers = inl;
                    }
                }
                if (best_H_inliers >= 40 && best_H_inliers >= size_t(0.90 * double(best_E_inliers))) {
                    const auto h_poses = decomposeHomography(best_H);
                    h_candidates.insert(h_candidates.end(), h_poses.begin(), h_poses.end());
                }
            }
        }

        if (best_E_inliers < 35 && h_candidates.empty()) {
            if (sharper_ref_ready)
                return promote_sharper_ref();
            if (frames_since_ref_ > 60) {
                ref_frame_ = curr_frame;
                frames_since_ref_ = 0;
                low_parallax_wait_frames_ = 0;
                sharp_commit_wait_frames_ = 0;
                ref_sharp_promotions_ = 0;
                result.raw_matches.clear();
            }
            result.status = InitStatus::WaitingForMotion;
            result.sharp_promotions = ref_sharp_promotions_;
            return result;
        }

        // Evaluate candidate poses T_21 via exact triangulation + pixel reprojection + cheirality uniqueness!
        const SE3 T1; // Identity
        constexpr double kMaxReprojPx = 2.5;
        constexpr double kMaxReprojSq = kMaxReprojPx * kMaxReprojPx;

        // Measure calibrated rig baseline so multi-sensor triangulation and initialization scale
        // stay physically consistent for both metric rigs (|t_rig| ~ 0.04-0.12m) and unit-baseline
        // dual-fisheye rigs (|t_rig| = 1.0, where typical scene depth is ~35-60x the rig baseline).
        double max_rig_baseline = 0.0;
        for (unsigned s = init_s_begin; s < init_s_end; ++s) {
            if (camera_.usesSensor(s))
                max_rig_baseline = std::max(max_rig_baseline, camera_.sensorOriginInRig(s).norm());
        }
        const bool has_rig_baseline = camera_.isRig() && max_rig_baseline > 1e-4;
        const double cand_t_scale = has_rig_baseline ? (12.0 * max_rig_baseline) : 1.0;

        struct EvaluatedCandidate {
            SE3 pose_cw;
            std::vector<InitResult::InitialPoint> points;
            double median_parallax_deg = 0.0;
            double p90_parallax_deg = 0.0;
            double median_reproj_px = 999.0;
            bool valid = false;
        };

        auto evaluate_candidates = [&](const std::vector<SE3>& cands, bool require_unique) -> EvaluatedCandidate {
            std::vector<EvaluatedCandidate> evals;
            evals.reserve(cands.size());

            for (const auto& T2_unit : cands) {
                SE3 T2 = T2_unit;
                T2.t *= cand_t_scale;
                EvaluatedCandidate cand;
                cand.pose_cw = T2;
                cand.points.reserve(n);
                std::vector<double> parallaxes;
                std::vector<double> reprojs;
                parallaxes.reserve(n);
                reprojs.reserve(n);

                for (size_t i = 0; i < n; ++i) {
                    const uint32_t i1 = static_cast<uint32_t>(matches[i].first);
                    const uint32_t i2 = static_cast<uint32_t>(matches[i].second);
                    const auto& o1 = ref_frame_.observations[i1];
                    const auto& o2 = curr_frame.observations[i2];
                    const auto tri = triangulateRigObservations(T1, o1.rig_origin, o1.rig_dir,
                                                                T2, o2.rig_origin, o2.rig_dir);
                    if (!tri.valid)
                        continue;
                    const double parallax_deg = std::acos(std::clamp(tri.cos_parallax, -1.0, 1.0)) * kRadToDeg;
                    if (parallax_deg < 0.4 || parallax_deg > 165.0)
                        continue;
                    // Reprojection check in both frames using exact sensor projection.
                    Eigen::Vector2d uv1, uv2;
                    if (!camera_.projectRig(o1.sensor, T1 * tri.position, uv1, true) ||
                        !camera_.projectRig(o2.sensor, T2 * tri.position, uv2, true))
                        continue;
                    const double e1_sq = (uv1 - o1.pixel).squaredNorm();
                    const double e2_sq = (uv2 - o2.pixel).squaredNorm();
                    if (e1_sq > kMaxReprojSq || e2_sq > kMaxReprojSq)
                        continue;
                    // Reject extreme depth outliers relative to candidate translation baseline.
                    const double max_cand_depth = 200.0 * cand_t_scale;
                    if (tri.depth1 > max_cand_depth || tri.depth2 > max_cand_depth)
                        continue;

                    cand.points.push_back({i1, i2, tri.position});
                    parallaxes.push_back(parallax_deg);
                    reprojs.push_back(std::sqrt(0.5 * (e1_sq + e2_sq)));
                }

                if (cand.points.size() < 45)
                    continue;
                cand.median_parallax_deg = quantile(parallaxes, 0.5);
                cand.p90_parallax_deg = quantile(parallaxes, 0.9);
                cand.median_reproj_px = quantile(reprojs, 0.5);
                cand.valid = true;
                evals.push_back(std::move(cand));
            }

            if (evals.empty())
                return {};

            // Pick strictly by triangulated inlier count (never reward bogus high-parallax solutions!),
            // breaking ties by lowest median reprojection error.
            std::sort(evals.begin(), evals.end(), [](const EvaluatedCandidate& a, const EvaluatedCandidate& b) {
                if (a.points.size() != b.points.size())
                    return a.points.size() > b.points.size();
                return a.median_reproj_px < b.median_reproj_px;
            });

            const auto& best = evals[0];
            if (require_unique && evals.size() > 1) {
                // Reject ambiguous cheirality where a distinct alternative pose gets almost as many inliers.
                for (size_t i = 1; i < evals.size(); ++i) {
                    const double rot_diff_deg =
                        Eigen::AngleAxisd(best.pose_cw.R * evals[i].pose_cw.R.transpose()).angle() * kRadToDeg;
                    const double t_cos = best.pose_cw.t.normalized().dot(evals[i].pose_cw.t.normalized());
                    const bool distinct = (rot_diff_deg > 10.0) || (t_cos < 0.90);
                    if (distinct && evals[i].points.size() > size_t(0.75 * double(best.points.size()))) {
                        return {};
                    }
                }
            }
            return best;
        };

        // Prefer Essential-matrix candidates first (exact for general 3D + non-degenerate 5-pt planar).
        // Only fall back to Homography decomposition if Essential is degenerate/ambiguous on a pure plane!
        std::vector<SE3> e_candidates;
        if (best_E_inliers >= 35) {
            const auto e_poses = decomposeEssential(best_E);
            e_candidates.insert(e_candidates.end(), e_poses.begin(), e_poses.end());
        }
        EvaluatedCandidate best_cand = evaluate_candidates(e_candidates, true);

        if (!best_cand.valid && !camera_.isRig() && !h_candidates.empty()) {
            best_cand = evaluate_candidates(h_candidates, true);
        }

        // Pure-rotation & low-parallax guard: require genuine translational parallax before committing!
        // For monocular streams, once parallax first crosses the baseline floor (1.5 deg) while
        // ref-frame overlap is still abundant (>=140 triangulated points), wait up to 10 moving frames
        // for stronger parallax (>=3.2 deg) so unmodeled lens distortion, slight focal error, or slow
        // takeoff after a stationary start cannot flip 2-view decomposition at tiny baselines; on fast
        // motion where overlap drops quickly, commit immediately at 1.5 deg before losing features.
        const size_t min_tri = 55;
        const bool mono_can_wait =
            !camera_.isRig() && low_parallax_wait_frames_ < 10 && best_cand.valid && best_cand.points.size() >= 140;
        const bool passed_floor =
            best_cand.valid && best_cand.points.size() >= min_tri &&
            (best_cand.median_parallax_deg >= 1.5 || best_cand.p90_parallax_deg >= 3.0);
        const double min_med_parallax = camera_.isRig() ? 1.8 : (mono_can_wait ? 3.2 : 1.5);
        const double min_p90_parallax = camera_.isRig() ? 3.5 : (mono_can_wait ? 6.0 : 3.0);
        if (!best_cand.valid || best_cand.points.size() < min_tri ||
            (best_cand.median_parallax_deg < min_med_parallax && best_cand.p90_parallax_deg < min_p90_parallax)) {
            if (!passed_floor && sharper_ref_ready)
                return promote_sharper_ref();
            if (mono_can_wait && passed_floor) {
                ++low_parallax_wait_frames_;
            }
            if (frames_since_ref_ > 75 && matches.size() < 120) {
                ref_frame_ = curr_frame;
                frames_since_ref_ = 0;
                low_parallax_wait_frames_ = 0;
                sharp_commit_wait_frames_ = 0;
                ref_sharp_promotions_ = 0;
                result.raw_matches.clear();
            }
            result.status = InitStatus::WaitingForMotion;
            result.sharp_promotions = ref_sharp_promotions_;
            return result;
        }

        // Sharpness guard on KF 2 commit: defer up to 2 frames if the committing frame has a
        // sharp blur dip relative to the locked reference while abundant overlap remains.
        if (sharp_commit_wait_frames_ < 2 &&
            ref_frame_.sharpness > 0.0f && curr_frame.sharpness > 0.0f &&
            curr_frame.sharpness < 0.70f * ref_frame_.sharpness &&
            best_cand.points.size() >= 140) {
            ++sharp_commit_wait_frames_;
            result.status = InitStatus::WaitingForSharperCommit;
            result.sharp_promotions = ref_sharp_promotions_;
            return result;
        }

        // Normalize initial median depth to 1.0 (or 45x rig baseline for fallback rigs) before 2-view BA.
        auto normalize_scale = [&](SE3& T2, std::vector<InitResult::InitialPoint>& pts, double target_depth) {
            std::vector<double> depths;
            depths.reserve(pts.size());
            for (const auto& pt : pts) {
                const double d = pt.world_pos.norm();
                if (std::isfinite(d) && d > 1e-4)
                    depths.push_back(d);
            }
            const double med = quantile(depths, 0.5);
            if (!(med > 1e-4))
                return;
            const double s = target_depth / med;
            T2.t *= s;
            for (auto& pt : pts)
                pt.world_pos *= s;
        };

        const double init_scale = has_rig_baseline ? (45.0 * max_rig_baseline) : 1.0;

        // Wide-baseline multi-camera rig metric stereo initialization:
        // When cross-sensor stereo observations are available within the central calibrated FOV
        // (within 70 deg of each lens axis, automatically excluding back-to-back fisheye rim overlap),
        // recover metric T2 directly from stereo-triangulated KF1 points via 2-point RANSAC line
        // intersection + rig-aware pose polish, then run 2-view BA with stereo partner edges so scale
        // is physically metric from frame 0 instead of guessing 45 * max_rig_baseline.
        constexpr double kMinCentralLensCos = 0.3420201433256687; // cos(70 deg)
        const bool wide_rig_metric_eligible = camera_.isRig() && camera_.maxPairwiseBaseline() >= 0.10;

        auto triangulate_gated_stereo = [&](const std::vector<Observation>& obs_vec, uint32_t obs_idx,
                                            Eigen::Vector3d& out_pos, double& out_depth,
                                            int32_t& out_partner) -> bool {
            if (!wide_rig_metric_eligible || obs_idx >= obs_vec.size())
                return false;
            const auto& o1 = obs_vec[obs_idx];
            const int32_t partner = o1.stereo_partner;
            if (partner < 0 || size_t(partner) >= obs_vec.size() || size_t(partner) == obs_idx)
                return false;
            const auto& o2 = obs_vec[size_t(partner)];
            if (o1.sensor == o2.sensor)
                return false;
            const double cos1 = (camera_.R_sr(o1.sensor) * o1.rig_dir).z();
            const double cos2 = (camera_.R_sr(o2.sensor) * o2.rig_dir).z();
            if (cos1 < kMinCentralLensCos || cos2 < kMinCentralLensCos)
                return false;
            const double pair_bl = (o1.rig_origin - o2.rig_origin).norm();
            if (!(pair_bl >= 0.05))
                return false;
            const SE3 id_pose;
            const auto tri = triangulateRigObservations(id_pose, o1.rig_origin, o1.rig_dir,
                                                        id_pose, o2.rig_origin, o2.rig_dir);
            const double max_st_depth = 80.0 * pair_bl;
            if (!tri.valid || !tri.position.allFinite() ||
                tri.depth1 > max_st_depth || tri.depth2 > max_st_depth)
                return false;
            const double p_deg = std::acos(std::clamp(tri.cos_parallax, -1.0, 1.0)) * kRadToDeg;
            if (p_deg < 2.0 || p_deg > 165.0)
                return false;
            Eigen::Vector2d uv1, uv2;
            if (!camera_.projectRig(o1.sensor, tri.position, uv1, true) ||
                !camera_.projectRig(o2.sensor, tri.position, uv2, true))
                return false;
            if ((uv1 - o1.pixel).squaredNorm() > kMaxReprojSq ||
                (uv2 - o2.pixel).squaredNorm() > kMaxReprojSq)
                return false;
            out_pos = tri.position;
            out_depth = tri.depth1;
            out_partner = partner;
            return true;
        };

        // Preserve the original 5-pt candidate BEFORE the wide-baseline stereo path can overwrite it
        // so any metric BA failure or scale-guard rejection restores a clean non-metric fallback.
        const SE3 orig_cand_pose = best_cand.pose_cw;
        const std::vector<InitResult::InitialPoint> orig_cand_points = best_cand.points;

        bool use_metric_stereo = false;
        size_t dbg_stereo_corrs = 0;
        size_t dbg_ransac_inl = 0;
        size_t dbg_strict_inl = 0;
        size_t dbg_metric_pts = 0;
        double dbg_st_ba_med = 0.0;
        std::vector<double> metric_stereo_depths;
        if (wide_rig_metric_eligible) {
            struct StereoCorr {
                uint32_t i1 = 0;
                uint32_t i2 = 0;
                Eigen::Vector3d X_ref = Eigen::Vector3d::Zero();
                Eigen::Vector3d o_curr = Eigen::Vector3d::Zero();
                Eigen::Vector3d b_curr = Eigen::Vector3d::UnitZ();
                Eigen::Vector2d px_curr = Eigen::Vector2d::Zero();
                unsigned sensor_curr = 0;
                double sigma_curr = 1.0;
            };
            std::vector<StereoCorr> corrs;
            corrs.reserve(matches.size());
            for (size_t i = 0; i < matches.size(); ++i) {
                const uint32_t i1 = static_cast<uint32_t>(matches[i].first);
                const uint32_t i2 = static_cast<uint32_t>(matches[i].second);
                const auto& o2 = curr_frame.observations[i2];
                Eigen::Vector3d X_st;
                double d_st = 0.0;
                int32_t p1 = -1;
                if (!triangulate_gated_stereo(ref_frame_.observations, i1, X_st, d_st, p1))
                    continue;
                corrs.push_back({i1, i2, X_st, o2.rig_origin, o2.rig_dir, o2.pixel, o2.sensor, double(o2.sigma_px)});
            }
            dbg_stereo_corrs = corrs.size();

            if (corrs.size() >= 30) {
                const Eigen::Matrix3d R_init = best_cand.pose_cw.R;
                const size_t nc = corrs.size();
                std::vector<Eigen::Matrix3d> P_mats(nc);
                std::vector<Eigen::Vector3d> P_rhs(nc);
                for (size_t k = 0; k < nc; ++k) {
                    const Eigen::Matrix3d P = Eigen::Matrix3d::Identity() - corrs[k].b_curr * corrs[k].b_curr.transpose();
                    P_mats[k] = P;
                    P_rhs[k] = P * (corrs[k].o_curr - R_init * corrs[k].X_ref);
                }

                // 2-point RANSAC on (sum P_k) t* = sum P_k (o_c - R X_k).
                // Use an initial 10 px gate before joint (R, t) polish to tolerate small 5-pt R bias from lever arms.
                constexpr double kRansacReprojSq = 100.0;
                std::mt19937 st_rng(0x573E0123u);
                std::uniform_int_distribution<size_t> st_dist(0, nc - 1);
                std::uniform_int_distribution<size_t> st_off(1, nc - 1);
                size_t best_inl = 0;
                Eigen::Vector3d best_t = Eigen::Vector3d::Zero();
                for (int iter = 0; iter < 200; ++iter) {
                    const size_t a = st_dist(st_rng);
                    const size_t b = (a + st_off(st_rng)) % nc;
                    if (corrs[a].b_curr.cross(corrs[b].b_curr).squaredNorm() < 1e-3)
                        continue;
                    const Eigen::Matrix3d A = P_mats[a] + P_mats[b];
                    if (A.determinant() < 1e-4)
                        continue;
                    const Eigen::Vector3d t_cand = A.ldlt().solve(P_rhs[a] + P_rhs[b]);
                    if (!t_cand.allFinite())
                        continue;
                    const SE3 T_cand(R_init, t_cand);
                    size_t inl = 0;
                    for (size_t k = 0; k < nc; ++k) {
                        Eigen::Vector2d uv;
                        if (camera_.projectRig(corrs[k].sensor_curr, T_cand * corrs[k].X_ref, uv, true) &&
                            (uv - corrs[k].px_curr).squaredNorm() <= kRansacReprojSq) {
                            ++inl;
                        }
                    }
                    if (inl > best_inl) {
                        best_inl = inl;
                        best_t = t_cand;
                    }
                }
                dbg_ransac_inl = best_inl;

                if (best_inl >= 20) {
                    // Refit closed-form translation on all RANSAC inliers.
                    Eigen::Matrix3d A_all = Eigen::Matrix3d::Zero();
                    Eigen::Vector3d b_all = Eigen::Vector3d::Zero();
                    const SE3 T_ransac(R_init, best_t);
                    for (size_t k = 0; k < nc; ++k) {
                        Eigen::Vector2d uv;
                        if (camera_.projectRig(corrs[k].sensor_curr, T_ransac * corrs[k].X_ref, uv, true) &&
                            (uv - corrs[k].px_curr).squaredNorm() <= kRansacReprojSq) {
                            A_all += P_mats[k];
                            b_all += P_rhs[k];
                        }
                    }
                    SE3 T2_metric = T_ransac;
                    if (A_all.determinant() > 1e-6) {
                        const Eigen::Vector3d t_ls = A_all.ldlt().solve(b_all);
                        if (t_ls.allFinite())
                            T2_metric.t = t_ls;
                    }

                    // Polish joint (R, t) with full rig lever arms via optimizePoseOnly.
                    // Pass 1: optimize ONLY on the RANSAC inliers so raw SIFT outliers cannot pull Huber LM off-basin.
                    std::vector<PoseOnlyObs> po_obs;
                    po_obs.reserve(best_inl);
                    for (size_t k = 0; k < nc; ++k) {
                        Eigen::Vector2d uv;
                        if (camera_.projectRig(corrs[k].sensor_curr, T_ransac * corrs[k].X_ref, uv, true) &&
                            (uv - corrs[k].px_curr).squaredNorm() <= kRansacReprojSq) {
                            const double iv = 1.0 / std::max(0.25, corrs[k].sigma_curr * corrs[k].sigma_curr);
                            po_obs.push_back({corrs[k].X_ref, corrs[k].px_curr, corrs[k].sensor_curr, iv, false});
                        }
                    }
                    if (po_obs.size() >= 15) {
                        const auto po_res1 = optimizePoseOnly(camera_, T2_metric, po_obs, std::nullopt, 10);
                        if (po_res1.inliers >= 15 && po_res1.pose_cw.R.allFinite() && po_res1.pose_cw.t.allFinite())
                            T2_metric = po_res1.pose_cw;
                    }

                    // Pass 2: re-collect all correspondences within 6 px of the polished (R, t)
                    // (recovering inliers previously outside 10 px due to 5-pt R lever-arm bias) and refine.
                    po_obs.clear();
                    for (size_t k = 0; k < nc; ++k) {
                        Eigen::Vector2d uv;
                        if (camera_.projectRig(corrs[k].sensor_curr, T2_metric * corrs[k].X_ref, uv, true) &&
                            (uv - corrs[k].px_curr).squaredNorm() <= 36.0) {
                            const double iv = 1.0 / std::max(0.25, corrs[k].sigma_curr * corrs[k].sigma_curr);
                            po_obs.push_back({corrs[k].X_ref, corrs[k].px_curr, corrs[k].sensor_curr, iv, false});
                        }
                    }
                    if (po_obs.size() >= 15) {
                        const auto po_res2 = optimizePoseOnly(camera_, T2_metric, po_obs, std::nullopt, 8);
                        if (po_res2.inliers >= 15 && po_res2.pose_cw.R.allFinite() && po_res2.pose_cw.t.allFinite())
                            T2_metric = po_res2.pose_cw;
                    }

                    size_t strict_inl = 0;
                    for (size_t k = 0; k < nc; ++k) {
                        Eigen::Vector2d uv;
                        if (camera_.projectRig(corrs[k].sensor_curr, T2_metric * corrs[k].X_ref, uv, true) &&
                            (uv - corrs[k].px_curr).squaredNorm() <= kMaxReprojSq) {
                            ++strict_inl;
                        }
                    }
                    dbg_strict_inl = strict_inl;

                    const double metric_t_norm = T2_metric.t.norm();
                    if (strict_inl >= 30 &&
                        (strict_inl >= 60 || strict_inl >= size_t(std::ceil(0.50 * double(best_inl)))) &&
                        metric_t_norm > 1e-4 && T2_metric.t.allFinite()) {
                        // Re-triangulate all temporal matches at the metric pose T2_metric.
                        const double max_metric_depth =
                            std::max(200.0 * metric_t_norm, 80.0 * camera_.maxPairwiseBaseline());
                        std::vector<InitResult::InitialPoint> metric_pts;
                        std::vector<double> metric_parallaxes;
                        std::vector<double> st_depths;
                        std::vector<uint8_t> used_ref(ref_frame_.observations.size(), 0);
                        std::vector<uint8_t> used_curr(curr_frame.observations.size(), 0);
                        metric_pts.reserve(n);
                        metric_parallaxes.reserve(n);
                        st_depths.reserve(n);

                        for (size_t i = 0; i < n; ++i) {
                            const uint32_t i1 = static_cast<uint32_t>(matches[i].first);
                            const uint32_t i2 = static_cast<uint32_t>(matches[i].second);
                            if (used_ref[i1] || used_curr[i2])
                                continue;
                            const auto& o1 = ref_frame_.observations[i1];
                            const auto& o2 = curr_frame.observations[i2];
                            const auto tri = triangulateRigObservations(
                                T1, o1.rig_origin, o1.rig_dir, T2_metric, o2.rig_origin, o2.rig_dir);
                            if (!tri.valid || !tri.position.allFinite())
                                continue;
                            const double parallax_deg =
                                std::acos(std::clamp(tri.cos_parallax, -1.0, 1.0)) * kRadToDeg;
                            if (parallax_deg < 0.4 || parallax_deg > 165.0)
                                continue;
                            if (tri.depth1 > max_metric_depth || tri.depth2 > max_metric_depth)
                                continue;
                            Eigen::Vector2d uv1, uv2;
                            if (!camera_.projectRig(o1.sensor, T1 * tri.position, uv1, true) ||
                                !camera_.projectRig(o2.sensor, T2_metric * tri.position, uv2, true))
                                continue;
                            if ((uv1 - o1.pixel).squaredNorm() > kMaxReprojSq ||
                                (uv2 - o2.pixel).squaredNorm() > kMaxReprojSq)
                                continue;

                            InitResult::InitialPoint ipt{i1, i2, tri.position, -1, -1};
                            double st_depth_ref = -1.0;
                            Eigen::Vector3d X_st1;
                            double d_st1 = 0.0;
                            int32_t p1 = -1;
                            if (triangulate_gated_stereo(ref_frame_.observations, i1, X_st1, d_st1, p1) &&
                                !used_ref[size_t(p1)]) {
                                Eigen::Vector2d uvp1;
                                const auto& op1 = ref_frame_.observations[size_t(p1)];
                                if (camera_.projectRig(op1.sensor, T1 * tri.position, uvp1, true) &&
                                    (uvp1 - op1.pixel).squaredNorm() <= 16.0) {
                                    ipt.ref_partner_idx = p1;
                                    st_depth_ref = d_st1;
                                }
                            }
                            Eigen::Vector3d X_st2;
                            double d_st2 = 0.0;
                            int32_t p2 = -1;
                            if (triangulate_gated_stereo(curr_frame.observations, i2, X_st2, d_st2, p2) &&
                                !used_curr[size_t(p2)]) {
                                Eigen::Vector2d uvp2;
                                const auto& op2 = curr_frame.observations[size_t(p2)];
                                if (camera_.projectRig(op2.sensor, T2_metric * tri.position, uvp2, true) &&
                                    (uvp2 - op2.pixel).squaredNorm() <= 16.0) {
                                    ipt.curr_partner_idx = p2;
                                }
                            }
                            used_ref[i1] = 1;
                            used_curr[i2] = 1;
                            if (ipt.ref_partner_idx >= 0)
                                used_ref[size_t(ipt.ref_partner_idx)] = 1;
                            if (ipt.curr_partner_idx >= 0)
                                used_curr[size_t(ipt.curr_partner_idx)] = 1;
                            metric_pts.push_back(ipt);
                            metric_parallaxes.push_back(parallax_deg);
                            st_depths.push_back(st_depth_ref);
                        }

                        dbg_metric_pts = metric_pts.size();
                        if (metric_pts.size() >= 45 &&
                            (quantile(metric_parallaxes, 0.5) >= min_med_parallax ||
                             quantile(metric_parallaxes, 0.9) >= min_p90_parallax)) {
                            best_cand.pose_cw = T2_metric;
                            best_cand.points = std::move(metric_pts);
                            metric_stereo_depths = std::move(st_depths);
                            use_metric_stereo = true;
                        }
                    }
                }
            }
        }

        if (!use_metric_stereo) {
            normalize_scale(best_cand.pose_cw, best_cand.points, init_scale);
        }

        // Run 2-view Bundle Adjustment to polish initial pose and 3D landmarks to sub-pixel accuracy.
        auto run_two_view_ba = [&](const SE3& init_pose2,
                                   const std::vector<InitResult::InitialPoint>& pts_in,
                                   bool with_stereo_edges,
                                   std::vector<BaPose>& out_poses,
                                   std::vector<InitResult::InitialPoint>& out_refined,
                                   std::vector<double>& out_parallaxes,
                                   std::vector<double>& out_st_ratios,
                                   std::vector<double>& out_temporal_st_ratios) -> bool {
            out_poses = {
                {1, SE3{}, true},
                {2, init_pose2, false},
            };
            std::vector<BaPoint> ba_points;
            ba_points.reserve(pts_in.size());
            std::vector<BaEdge> ba_edges;
            ba_edges.reserve(pts_in.size() * (with_stereo_edges ? 4 : 2));
            struct PointEdgeIdx {
                int e_ref = -1;
                int e_curr = -1;
                int e_ref_partner = -1;
                int e_curr_partner = -1;
            };
            std::vector<PointEdgeIdx> pt_edges(pts_in.size());

            for (size_t i = 0; i < pts_in.size(); ++i) {
                const auto& pt = pts_in[i];
                ba_points.push_back({uint32_t(i + 1), pt.world_pos, false});
                const auto& o1 = ref_frame_.observations[pt.ref_obs_idx];
                const auto& o2 = curr_frame.observations[pt.curr_obs_idx];
                const double iv1 = 1.0 / std::max(0.25, double(o1.sigma_px) * double(o1.sigma_px));
                const double iv2 = 1.0 / std::max(0.25, double(o2.sigma_px) * double(o2.sigma_px));
                pt_edges[i].e_ref = int(ba_edges.size());
                ba_edges.push_back({0, int(i), pt.ref_obs_idx, o1.sensor, o1.pixel, iv1, false});
                pt_edges[i].e_curr = int(ba_edges.size());
                ba_edges.push_back({1, int(i), pt.curr_obs_idx, o2.sensor, o2.pixel, iv2, false});
                if (with_stereo_edges && pt.ref_partner_idx >= 0) {
                    const auto& op1 = ref_frame_.observations[size_t(pt.ref_partner_idx)];
                    const double ivp1 = 1.0 / std::max(0.25, double(op1.sigma_px) * double(op1.sigma_px));
                    pt_edges[i].e_ref_partner = int(ba_edges.size());
                    ba_edges.push_back({0, int(i), uint32_t(pt.ref_partner_idx), op1.sensor, op1.pixel, ivp1, false});
                }
                if (with_stereo_edges && pt.curr_partner_idx >= 0) {
                    const auto& op2 = curr_frame.observations[size_t(pt.curr_partner_idx)];
                    const double ivp2 = 1.0 / std::max(0.25, double(op2.sigma_px) * double(op2.sigma_px));
                    pt_edges[i].e_curr_partner = int(ba_edges.size());
                    ba_edges.push_back({1, int(i), uint32_t(pt.curr_partner_idx), op2.sensor, op2.pixel, ivp2, false});
                }
            }

            BaOptions ba_opts;
            ba_opts.max_iterations = 15;
            ba_opts.second_pass_iterations = 6;
            ba_opts.huber_delta_px = 2.447;
            ba_opts.outlier_chi2 = 5.991;
            optimizeBundleAdjustment(camera_, out_poses, ba_points, ba_edges, {}, ba_opts);

            const Eigen::Vector3d C1 = out_poses[0].pose_cw.center();
            const Eigen::Vector3d C2 = out_poses[1].pose_cw.center();
            if (!((C2 - C1).norm() > 1e-4))
                return false;

            out_refined.clear();
            out_parallaxes.clear();
            out_st_ratios.clear();
            out_temporal_st_ratios.clear();
            out_refined.reserve(pts_in.size());
            out_parallaxes.reserve(pts_in.size());
            if (with_stereo_edges) {
                out_st_ratios.reserve(pts_in.size());
                out_temporal_st_ratios.reserve(pts_in.size());
            }
            for (size_t i = 0; i < pts_in.size(); ++i) {
                const auto& pe = pt_edges[i];
                if (ba_edges[size_t(pe.e_ref)].outlier || ba_edges[size_t(pe.e_curr)].outlier)
                    continue;
                const Eigen::Vector3d& X = ba_points[i].pos;
                if (!X.allFinite())
                    continue;
                const auto& o1 = ref_frame_.observations[pts_in[i].ref_obs_idx];
                const auto& o2 = curr_frame.observations[pts_in[i].curr_obs_idx];
                Eigen::Vector2d uv1, uv2;
                if (!camera_.projectRig(o1.sensor, out_poses[0].pose_cw * X, uv1, true) ||
                    !camera_.projectRig(o2.sensor, out_poses[1].pose_cw * X, uv2, true))
                    continue;
                const Eigen::Vector3d r1 = (X - C1).normalized();
                const Eigen::Vector3d r2 = (X - C2).normalized();
                const double p_deg = std::acos(std::clamp(r1.dot(r2), -1.0, 1.0)) * kRadToDeg;
                if (p_deg < 0.35)
                    continue;
                int32_t kept_ref_p = -1;
                int32_t kept_curr_p = -1;
                if (pe.e_ref_partner >= 0 && !ba_edges[size_t(pe.e_ref_partner)].outlier) {
                    const auto& op1 = ref_frame_.observations[size_t(pts_in[i].ref_partner_idx)];
                    Eigen::Vector2d uvp1;
                    if (camera_.projectRig(op1.sensor, out_poses[0].pose_cw * X, uvp1, true))
                        kept_ref_p = pts_in[i].ref_partner_idx;
                }
                if (pe.e_curr_partner >= 0 && !ba_edges[size_t(pe.e_curr_partner)].outlier) {
                    const auto& op2 = curr_frame.observations[size_t(pts_in[i].curr_partner_idx)];
                    Eigen::Vector2d uvp2;
                    if (camera_.projectRig(op2.sensor, out_poses[1].pose_cw * X, uvp2, true))
                        kept_curr_p = pts_in[i].curr_partner_idx;
                }
                if (with_stereo_edges && kept_ref_p >= 0 && i < metric_stereo_depths.size() &&
                    metric_stereo_depths[i] > 1e-4) {
                    const double d_ba = (out_poses[0].pose_cw * X - o1.rig_origin).norm();
                    if (std::isfinite(d_ba) && d_ba > 1e-4)
                        out_st_ratios.push_back(metric_stereo_depths[i] / d_ba);
                    // Also check pure temporal triangulation (unpinned by stereo partner edges)
                    // so a wrong T2 translation scale cannot hide behind ref-frame stereo pinning.
                    const auto t_tri = triangulateRigObservations(
                        out_poses[0].pose_cw, o1.rig_origin, o1.rig_dir,
                        out_poses[1].pose_cw, o2.rig_origin, o2.rig_dir);
                    if (t_tri.valid && std::isfinite(t_tri.depth1) && t_tri.depth1 > 1e-4) {
                        const double tp_deg = std::acos(std::clamp(t_tri.cos_parallax, -1.0, 1.0)) * kRadToDeg;
                        if (tp_deg >= 1.0 && tp_deg <= 165.0)
                            out_temporal_st_ratios.push_back(metric_stereo_depths[i] / t_tri.depth1);
                    }
                }
                out_refined.push_back({pts_in[i].ref_obs_idx, pts_in[i].curr_obs_idx, X, kept_ref_p, kept_curr_p});
                out_parallaxes.push_back(p_deg);
            }
            return true;
        };

        std::vector<BaPose> ba_poses;
        std::vector<InitResult::InitialPoint> refined_points;
        std::vector<double> refined_parallaxes;
        std::vector<double> stereo_over_ba_ratios;
        std::vector<double> stereo_over_temporal_ratios;
        const bool ba_ok = run_two_view_ba(best_cand.pose_cw, best_cand.points, use_metric_stereo,
                                           ba_poses, refined_points, refined_parallaxes,
                                           stereo_over_ba_ratios, stereo_over_temporal_ratios);
        if (!ba_ok && !use_metric_stereo) {
            result.status = InitStatus::WaitingForMotion;
            result.sharp_promotions = ref_sharp_promotions_;
            return result;
        }

        // Guard post-BA metric consistency: require >=15 stereo-vs-BA samples within 1 +/- 0.03
        // and >=15 unpinned temporal-vs-stereo samples within 1 +/- 0.15 (fail closed otherwise).
        // On BA failure or guard rejection, restore the original non-metric 5-pt candidate for plain 2-view BA.
        if (use_metric_stereo) {
            if (!stereo_over_ba_ratios.empty())
                dbg_st_ba_med = quantile(stereo_over_ba_ratios, 0.5);
            bool temporal_ok = false;
            if (stereo_over_temporal_ratios.size() >= 15) {
                const double med_temp = quantile(stereo_over_temporal_ratios, 0.5);
                temporal_ok = std::isfinite(med_temp) && std::abs(med_temp - 1.0) <= 0.15;
            }
            const bool guard_ok = ba_ok && refined_points.size() >= 45 &&
                                  stereo_over_ba_ratios.size() >= 15 &&
                                  std::abs(dbg_st_ba_med - 1.0) <= 0.03 &&
                                  temporal_ok;
            if (!guard_ok) {
                use_metric_stereo = false;
                SE3 fallback_pose = orig_cand_pose;
                std::vector<InitResult::InitialPoint> fallback_pts = orig_cand_points;
                normalize_scale(fallback_pose, fallback_pts, init_scale);
                if (!run_two_view_ba(fallback_pose, fallback_pts, false,
                                     ba_poses, refined_points, refined_parallaxes,
                                     stereo_over_ba_ratios, stereo_over_temporal_ratios)) {
                    result.status = InitStatus::WaitingForMotion;
                    result.sharp_promotions = ref_sharp_promotions_;
                    return result;
                }
            }
        }

        if (refined_points.size() < 45) {
            result.status = InitStatus::WaitingForMotion;
            result.sharp_promotions = ref_sharp_promotions_;
            return result;
        }
        const double post_med_parallax = quantile(refined_parallaxes, 0.5);
        const double post_p90_parallax = quantile(refined_parallaxes, 0.9);
        const double req_med_parallax =
            (frames_since_ref_ < min_init_frames) ? 3.0 : (camera_.isRig() ? 1.5 : 1.1);
        const double req_p90_parallax =
            (frames_since_ref_ < min_init_frames) ? 5.5 : (camera_.isRig() ? 3.0 : 2.4);
        if (post_med_parallax < req_med_parallax && post_p90_parallax < req_p90_parallax) {
            result.status = InitStatus::WaitingForMotion;
            result.sharp_promotions = ref_sharp_promotions_;
            return result;
        }

        if (wide_rig_metric_eligible) {
            LOG_INFO("Wide-baseline rig init stereo check: metric={} corrs={} ransac={} strict={} metric_pts={} st/ba={:.4f} (n={})",
                     use_metric_stereo ? 1 : 0, dbg_stereo_corrs, dbg_ransac_inl, dbg_strict_inl,
                     dbg_metric_pts, dbg_st_ba_med, stereo_over_ba_ratios.size());
        }

        if (!use_metric_stereo) {
            normalize_scale(ba_poses[1].pose_cw, refined_points, init_scale);
        }

        result.initialized = true;
        result.status = InitStatus::Initialized;
        result.sharp_promotions = ref_sharp_promotions_;
        result.metric_scale = use_metric_stereo;
        result.ref_frame = ref_frame_;
        result.curr_pose_cw = ba_poses[1].pose_cw;
        result.points = std::move(refined_points);
        result.median_parallax_deg = post_med_parallax;
        result.frames_spanned = static_cast<int>(frames_since_ref_);
        return result;
    }

} // namespace lfs::slam::engine
