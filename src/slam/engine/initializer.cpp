/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "engine/initializer.hpp"
#include "engine/optimizer.hpp"
#include "sift_matcher.hpp"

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
    }

    InitResult Initializer::tryInitialize(const FrameData& curr_frame) {
        InitResult result;
        const size_t min_obs = camera_.isRig() ? 120 : 100;
        if (curr_frame.observations.size() < min_obs)
            return result;

        if (!has_ref_) {
            ref_frame_ = curr_frame;
            has_ref_ = true;
            frames_since_ref_ = 0;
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
            return result;
        }

        // Wait enough frames for genuine translational parallax on high-FPS video,
        // while letting wide-baseline image sequences or rapid turns test Essential immediately.
        const int min_init_frames = camera_.isRig() ? 5 : 3;
        const size_t min_frame_obs = std::max<size_t>(1, std::min(ref_frame_.observations.size(), curr_frame.observations.size()));
        const double match_ratio = double(matches.size()) / double(min_frame_obs);
        const bool wide_baseline_step = (!camera_.isRig() && match_ratio < 0.45) ||
                                        (curr_frame.timestamp - ref_frame_.timestamp >= 0.20);
        if (frames_since_ref_ < min_init_frames && !wide_baseline_step)
            return result;

        // Collect unit rig-frame bearings for all matches.
        const size_t n = matches.size();
        std::vector<Eigen::Vector3d> b1(n), b2(n);
        for (size_t i = 0; i < n; ++i) {
            b1[i] = ref_frame_.observations[matches[i].first].rig_dir;
            b2[i] = curr_frame.observations[matches[i].second].rig_dir;
        }

        const double avg_focal = camera_.isRig()
                                     ? 0.5 * (camera_.focal(0) + camera_.focal(1))
                                     : camera_.focal(curr_frame.mono_camera_index);
        // Angular epipolar tolerance ~ 3.0 pixels.
        const double ang_thresh = 3.0 / std::max(200.0, avg_focal);
        const double ang_thresh_sq = ang_thresh * ang_thresh;

        // 1) 5-point Essential Matrix RANSAC with adaptive early stopping (fast + handles
        //    perspective, wide fisheye, 360 dual-fisheye rigs, and planar scenes!).
        std::mt19937_64 rng(0x494E4954ULL ^ curr_frame.frame_id);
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
            if (frames_since_ref_ > 60) {
                ref_frame_ = curr_frame;
                frames_since_ref_ = 0;
            }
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
        for (unsigned s = 0; s < camera_.sensorCount(); ++s) {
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
        const size_t min_tri = 55;
        const double min_med_parallax = camera_.isRig() ? 1.8 : 1.5;
        const double min_p90_parallax = camera_.isRig() ? 3.5 : 3.0;
        if (!best_cand.valid || best_cand.points.size() < min_tri ||
            (best_cand.median_parallax_deg < min_med_parallax && best_cand.p90_parallax_deg < min_p90_parallax)) {
            if (frames_since_ref_ > 75 && matches.size() < 120) {
                ref_frame_ = curr_frame;
                frames_since_ref_ = 0;
            }
            return result;
        }

        // Normalize initial median depth to 1.0 (or 2.0m for rigs) before 2-view BA.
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
        normalize_scale(best_cand.pose_cw, best_cand.points, init_scale);

        // Run 2-view Bundle Adjustment to polish initial pose and 3D landmarks to sub-pixel accuracy.
        std::vector<BaPose> ba_poses = {
            {1, SE3{}, true},
            {2, best_cand.pose_cw, false},
        };
        std::vector<BaPoint> ba_points;
        ba_points.reserve(best_cand.points.size());
        std::vector<BaEdge> ba_edges;
        ba_edges.reserve(best_cand.points.size() * 2);

        for (size_t i = 0; i < best_cand.points.size(); ++i) {
            const auto& pt = best_cand.points[i];
            ba_points.push_back({uint32_t(i + 1), pt.world_pos, false});
            const auto& o1 = ref_frame_.observations[pt.ref_obs_idx];
            const auto& o2 = curr_frame.observations[pt.curr_obs_idx];
            const double iv1 = 1.0 / std::max(0.25, double(o1.sigma_px) * double(o1.sigma_px));
            const double iv2 = 1.0 / std::max(0.25, double(o2.sigma_px) * double(o2.sigma_px));
            ba_edges.push_back({0, int(i), pt.ref_obs_idx, o1.sensor, o1.pixel, iv1, false});
            ba_edges.push_back({1, int(i), pt.curr_obs_idx, o2.sensor, o2.pixel, iv2, false});
        }

        BaOptions ba_opts;
        ba_opts.max_iterations = 15;
        ba_opts.second_pass_iterations = 6;
        ba_opts.huber_delta_px = 2.447;
        ba_opts.outlier_chi2 = 5.991;
        optimizeBundleAdjustment(camera_, ba_poses, ba_points, ba_edges, {}, ba_opts);

        // Collect surviving inlier points after 2-view BA and verify post-BA parallax & baseline.
        const Eigen::Vector3d C1 = ba_poses[0].pose_cw.center();
        const Eigen::Vector3d C2 = ba_poses[1].pose_cw.center();
        const double baseline = (C2 - C1).norm();
        if (!(baseline > 1e-4))
            return result;

        std::vector<InitResult::InitialPoint> refined_points;
        std::vector<double> refined_parallaxes;
        refined_points.reserve(best_cand.points.size());
        refined_parallaxes.reserve(best_cand.points.size());
        for (size_t i = 0; i < best_cand.points.size(); ++i) {
            if (ba_edges[2 * i].outlier || ba_edges[2 * i + 1].outlier)
                continue;
            const Eigen::Vector3d& X = ba_points[i].pos;
            if (!X.allFinite())
                continue;
            const auto& o1 = ref_frame_.observations[best_cand.points[i].ref_obs_idx];
            const auto& o2 = curr_frame.observations[best_cand.points[i].curr_obs_idx];
            Eigen::Vector2d uv1, uv2;
            if (!camera_.projectRig(o1.sensor, ba_poses[0].pose_cw * X, uv1, true) ||
                !camera_.projectRig(o2.sensor, ba_poses[1].pose_cw * X, uv2, true))
                continue;
            const Eigen::Vector3d r1 = (X - C1).normalized();
            const Eigen::Vector3d r2 = (X - C2).normalized();
            const double p_deg = std::acos(std::clamp(r1.dot(r2), -1.0, 1.0)) * kRadToDeg;
            if (p_deg < 0.35)
                continue;
            refined_points.push_back({best_cand.points[i].ref_obs_idx, best_cand.points[i].curr_obs_idx, X});
            refined_parallaxes.push_back(p_deg);
        }

        if (refined_points.size() < 45)
            return result;
        const double post_med_parallax = quantile(refined_parallaxes, 0.5);
        const double post_p90_parallax = quantile(refined_parallaxes, 0.9);
        const double req_med_parallax =
            (frames_since_ref_ < min_init_frames) ? 3.0 : (camera_.isRig() ? 1.5 : 1.1);
        const double req_p90_parallax =
            (frames_since_ref_ < min_init_frames) ? 5.5 : (camera_.isRig() ? 3.0 : 2.4);
        if (post_med_parallax < req_med_parallax && post_p90_parallax < req_p90_parallax)
            return result;

        // Normalize 2-view init median depth to init_scale (for calibrated rigs, 45x rig baseline;
        // multi-keyframe Local/Global BA refines exact physical scale once multi-view rotation builds).
        normalize_scale(ba_poses[1].pose_cw, refined_points, init_scale);

        result.initialized = true;
        result.ref_frame = ref_frame_;
        result.curr_pose_cw = ba_poses[1].pose_cw;
        result.points = std::move(refined_points);
        result.median_parallax_deg = post_med_parallax;
        result.frames_spanned = static_cast<int>(frames_since_ref_);
        return result;
    }

} // namespace lfs::slam::engine
