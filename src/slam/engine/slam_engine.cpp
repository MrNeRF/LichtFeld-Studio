/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "engine/slam_engine.hpp"
#include "engine/lens_selection.hpp"
#include "sift_matcher.hpp"
#include "vi_metric_align.hpp"

#include <Eigen/SVD>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <core/logger.hpp>
#include <cstring>
#include <format>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <set>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <unordered_map>
#include <unordered_set>

namespace lfs::slam::engine {

    namespace {
        using Clock = std::chrono::steady_clock;
        constexpr double kRadToDeg = 180.0 / std::numbers::pi;
        constexpr double kDegToRad = std::numbers::pi / 180.0;
        constexpr int32_t kMinMatchDot = 178000;    // cos > ~0.68 (angular < ~0.82 rad)
        constexpr int32_t kStrictMatchDot = 192000; // cos > ~0.73 (angular < ~0.75 rad)
        constexpr int32_t kFuseMatchDot = 198000;   // cos > ~0.755 (angular < ~0.71 rad)
        constexpr size_t kFirstMonoCalibrationKeyframes = 15;
        constexpr double kMinPolishSeconds = 0.5;
        // Heuristics: leave sparse bootstrap alone and judge translation relative to scene scale.
        constexpr size_t kMinShortBaselineLandmarks = 110;
        constexpr double kShortBaselineRangeRatio = 0.01;
        // Shared 3D bearing-cone concentration thresholds for rejecting symmetry-aliased
        // loop candidates on 360-degree / multi-camera rigs.
        constexpr double kRigNarrowConeRbar = 0.88;
        constexpr double kRigNarrowConeRotDeg = 18.0;
        constexpr double kRigNarrowConeTransRatio = 0.45;

        double relativeDepthUncertainty(const double angular_sigma, const double parallax_rad) {
            return angular_sigma / std::max(1e-6, parallax_rad);
        }

        double elapsedMs(Clock::time_point t0) {
            return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }

        double medianOf(std::vector<double> vals) {
            if (vals.empty())
                return 1.0;
            const size_t mid = vals.size() / 2;
            std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
            return vals[mid];
        }

        // Detects sustained forward optical-axis translation (e.g. driving / forward-facing corridor
        // motion) where visual triangulation parallax along +Z is weak and monocular scale drifts
        // without explicit depth or motion-smoothness regularization.
        bool isForwardOpticalAxisMotion(const SlamMap& map, const std::vector<BaPose>& poses) {
            if (poses.size() < 12)
                return false;
            size_t moving = 0;
            size_t forward = 0;
            for (size_t i = 1; i < poses.size(); ++i) {
                const auto prev = map.getKeyframe(poses[i - 1].kf_id);
                const auto cur = map.getKeyframe(poses[i].kf_id);
                if (!prev || !cur || prev->clip_id != cur->clip_id)
                    continue;
                const double dt = cur->timestamp - prev->timestamp;
                if (!(dt > 1e-4 && dt < 5.0))
                    continue;
                const Eigen::Vector3d dp = poses[i].pose_cw.center() - poses[i - 1].pose_cw.center();
                const double dist = dp.norm();
                if (!(dist > 1e-3 && std::isfinite(dist)))
                    continue;
                ++moving;
                const Eigen::Vector3d z_world = poses[i - 1].pose_cw.R.row(2).transpose();
                if (dp.dot(z_world) > 0.70 * dist)
                    ++forward;
            }
            return moving >= 12 && double(forward) >= 0.65 * double(moving);
        }

        // Camera-balanced robust metric depth priors for free-scale forward-motion monocular Global BA.
        // Only activates on sustained forward optical-axis motion where multi-view visual scale is
        // weakly observable, leaving lateral/orbital indoor maps as pure visual MLE.
        bool addGlobalDepthPriors(const SlamMap& map, const std::vector<BaPose>& poses,
                                  const std::vector<BaPoint>& points, std::vector<BaEdge>& edges) {
            if (!isForwardOpticalAxisMotion(map, poses))
                return false;
            struct ViewScale {
                std::vector<double> ratios;
                double center = 0.0, width = 0.0;
            };
            std::vector<ViewScale> views(poses.size());
            std::vector<double> raw_depths(edges.size(), 0.0);
            std::vector<double> ratios(edges.size(), 0.0);
            for (size_t i = 0; i < edges.size(); ++i) {
                const auto& e = edges[i];
                if (e.outlier || e.pose_idx < 0 || size_t(e.pose_idx) >= poses.size() ||
                    e.point_idx < 0 || size_t(e.point_idx) >= points.size())
                    continue;
                const auto& pose = poses[size_t(e.pose_idx)];
                const auto kf = map.getKeyframe(pose.kf_id);
                if (!kf || !kf->has_mono_depth || e.obs_idx >= kf->obs_mono_depth.size())
                    continue;
                const double d = kf->obs_mono_depth[e.obs_idx];
                const double z = (pose.pose_cw * points[size_t(e.point_idx)].pos).z();
                if (!(d > 0.2 && z > 0.0 && std::isfinite(d) && std::isfinite(z)))
                    continue;
                raw_depths[i] = d;
                ratios[i] = std::log(z / d);
                views[size_t(e.pose_idx)].ratios.push_back(ratios[i]);
            }
            std::vector<double> centers;
            centers.reserve(views.size());
            for (auto& v : views) {
                if (v.ratios.size() < 16)
                    continue;
                v.center = medianOf(v.ratios);
                for (double& r : v.ratios)
                    r = std::abs(r - v.center);
                v.width = std::max(0.045, 1.4826 * medianOf(v.ratios));
                if (v.width < 0.30)
                    centers.push_back(v.center);
            }
            if (centers.size() < 5 || centers.size() * 3 < poses.size() * 2)
                return false;
            const double gauge = medianOf(centers);
            for (double& c : centers)
                c = std::abs(c - gauge);
            const double spread = medianOf(centers);
            const double precision = std::clamp(12000.0 * spread * spread, 12.0, 250.0);
            const double exp_gauge = std::exp(gauge);
            size_t used = 0;
            for (size_t i = 0; i < edges.size(); ++i) {
                auto& e = edges[i];
                if (raw_depths[i] <= 0.0)
                    continue;
                const auto& v = views[size_t(e.pose_idx)];
                if (!(v.width > 0.0 && v.width < 0.30))
                    continue;
                const double r = (ratios[i] - v.center) / (1.5 * v.width);
                const double far = raw_depths[i] / 13.0;
                const double noise = v.width / 0.12;
                e.depth_prior = raw_depths[i] * exp_gauge;
                e.depth_inv_var =
                    precision / (double(v.ratios.size()) * (1.0 + r * r) * (1.0 + far * far) * (1.0 + noise * noise));
                ++used;
            }
            if (used == 0)
                return false;
            LOG_INFO("Global depth priors: {} observations in {}/{} views, scale {:.4f}, log MAD {:.4f}, precision {:.2f}",
                     used, centers.size(), poses.size(), exp_gauge, spread, precision);
            return true;
        }

        std::set<uint64_t> trajectorySegmentStarts(const SlamMap& map) {
            std::set<uint64_t> starts;
            for (const auto& rec : map.trajectory)
                if (rec.starts_segment)
                    starts.insert(rec.frame_id);
            return starts;
        }

        bool sameTrajectorySegment(const std::set<uint64_t>& starts, uint64_t a, uint64_t b) {
            const auto next = starts.upper_bound(a);
            return a < b && (next == starts.end() || *next > b);
        }

        // Velocity-eliminated three-center smoothness prior for sustained coherent forward
        // translation when monocular depth failed cross-view consensus and visual scale is weak
        // along the optical axis.
        void addForwardMotionPriors(const SlamMap& map, const std::vector<BaPose>& poses,
                                    std::vector<BaImuTripletPrior>& factors) {
            if (poses.size() < 12)
                return;
            std::vector<Eigen::Vector3d> velocity(poses.size(), Eigen::Vector3d::Zero());
            std::vector<double> dt(poses.size(), 0.0), speeds, changes;
            const auto breaks = trajectorySegmentStarts(map);
            size_t forward = 0;
            for (size_t i = 1; i < poses.size(); ++i) {
                const auto a = map.getKeyframe(poses[i - 1].kf_id);
                const auto b = map.getKeyframe(poses[i].kf_id);
                if (!a || !b || a->clip_id != b->clip_id || a->spanning_root != b->spanning_root ||
                    !sameTrajectorySegment(breaks, a->frame_id, b->frame_id) || b->frame_id - a->frame_id > 30)
                    continue;
                const double delta = b->timestamp - a->timestamp;
                if (!(delta > 1e-4 && delta < 1.0))
                    continue;
                velocity[i] = (b->pose_cw.center() - a->pose_cw.center()) / delta;
                const double speed = velocity[i].norm();
                if (!(speed > 0.0 && std::isfinite(speed)))
                    continue;
                dt[i] = delta;
                speeds.push_back(speed);
                forward += (b->pose_cw.R * velocity[i]).z() > 0.90 * speed;
                if (dt[i - 1] > 0.0)
                    changes.push_back((velocity[i] - velocity[i - 1]).norm());
            }
            if (forward * 4 < poses.size() * 3 || changes.size() < poses.size() / 2)
                return;
            const double speed = medianOf(speeds);
            const double change = medianOf(changes);
            if (!(speed > 0.0) || change > 0.15 * speed)
                return;
            const double sigma = std::max(0.015 * speed, 0.5 * change);
            const size_t before = factors.size();
            for (size_t i = 2; i < poses.size(); ++i) {
                if (!(dt[i - 1] > 0.0 && dt[i] > 0.0))
                    continue;
                BaImuTripletPrior prior;
                prior.pose_a = int(i - 2);
                prior.pose_b = int(i - 1);
                prior.pose_c = int(i);
                prior.alpha_a = 1.0 / dt[i - 1];
                prior.alpha_c = 1.0 / dt[i];
                prior.alpha_b = -prior.alpha_a - prior.alpha_c;
                prior.inv_var = 1.0 / (sigma * sigma);
                prior.huber_delta = 2.5;
                factors.push_back(prior);
            }
            if (factors.size() > before) {
                LOG_INFO("Forward motion smoothness: {} triplets, relative velocity noise {:.4f}",
                         factors.size() - before, sigma / speed);
            }
        }

        using ClipTimeOffsets = std::vector<std::pair<uint32_t, double>>;

        [[nodiscard]] double lookupClipOffset(const ClipTimeOffsets& offsets, const uint32_t clip_id,
                                              const double fallback = 0.0) {
            for (const auto& [cid, dt] : offsets) {
                if (cid == clip_id)
                    return dt;
            }
            return fallback;
        }

        void setClipOffset(ClipTimeOffsets& offsets, const uint32_t clip_id, const double dt) {
            for (auto& [cid, val] : offsets) {
                if (cid == clip_id) {
                    val = dt;
                    return;
                }
            }
            offsets.emplace_back(clip_id, dt);
        }

        struct GpsSim3Fit {
            bool valid = false;
            bool uses_gps_track = false;
            bool has_enu_orientation = false;
            double scale = 1.0; // map_units per meter
            Eigen::Matrix3d R_map_from_enu = Eigen::Matrix3d::Identity();
            Eigen::Vector3d t_map = Eigen::Vector3d::Zero();
            double time_offset_s = 0.0;
            ClipTimeOffsets clip_time_offsets;
            double median_err_m = 0.0;
            double p90_err_m = 0.0;
            double span_m = 0.0;
            size_t inliers = 0;
            size_t total_samples = 0;

            [[nodiscard]] Eigen::Vector3d mapCenter(const Eigen::Vector3d& p_enu) const {
                return scale * (R_map_from_enu * p_enu) + t_map;
            }
            [[nodiscard]] double timeOffsetFor(const uint32_t clip_id, const FrameMotion& motion) const {
                if (!motion.gps_track)
                    return 0.0;
                return lookupClipOffset(clip_time_offsets, clip_id, 0.0);
            }
        };

        [[nodiscard]] bool acceptsLiveGpsFit(const GpsSim3Fit& fit, const double min_span_override = 0.0) {
            if (!fit.valid)
                return false;
            if (!fit.uses_gps_track)
                return fit.span_m >= std::max(8.0, min_span_override) && fit.median_err_m < 4.5;
            return fit.span_m >= std::max(12.0, min_span_override) &&
                   fit.median_err_m < std::min(3.5, 0.06 * fit.span_m);
        }

        [[nodiscard]] double effectiveGpsSigmaM(const double base_sigma_m, const double median_err_m,
                                                const double noise_mult = 1.5) {
            if (!std::isfinite(median_err_m) || median_err_m <= 1.0)
                return base_sigma_m;
            return std::max(base_sigma_m, noise_mult * std::min(4.0, median_err_m));
        }

        [[nodiscard]] double quantileOf(std::vector<double> vals, const double q) {
            if (vals.empty())
                return 0.0;
            const size_t idx = std::min(vals.size() - 1, static_cast<size_t>(q * double(vals.size() - 1)));
            std::nth_element(vals.begin(), vals.begin() + std::ptrdiff_t(idx), vals.end());
            return vals[idx];
        }

        GpsSim3Fit fitGpsSim3WithOffsets(const std::vector<std::shared_ptr<Keyframe>>& kfs,
                                         const ClipTimeOffsets& offsets,
                                         const double default_dt = 0.0,
                                         const bool allow_extrapolation = true) {
            GpsSim3Fit out;
            out.time_offset_s = default_dt;
            out.clip_time_offsets = offsets;
            std::vector<Eigen::Vector3d> enu_pts;
            std::vector<Eigen::Vector3d> map_pts;
            enu_pts.reserve(kfs.size());
            map_pts.reserve(kfs.size());
            size_t track_samples = 0;
            for (const auto& kf : kfs) {
                if (!kf || kf->erased)
                    continue;
                const double dt = kf->motion.gps_track
                                      ? lookupClipOffset(offsets, kf->clip_id, default_dt)
                                      : 0.0;
                const auto p_enu = framePositionEnu(kf->motion, dt, allow_extrapolation);
                if (!p_enu)
                    continue;
                const Eigen::Vector3d c = kf->pose_cw.center();
                if (!c.allFinite() || !p_enu->allFinite())
                    continue;
                enu_pts.push_back(*p_enu);
                map_pts.push_back(c);
                if (kf->motion.gps_track)
                    ++track_samples;
            }
            out.total_samples = enu_pts.size();
            out.uses_gps_track = track_samples >= 10;
            if (enu_pts.size() < 10)
                return out;

            Eigen::Vector3d enu_mean = Eigen::Vector3d::Zero();
            for (const auto& p : enu_pts)
                enu_mean += p;
            enu_mean /= double(enu_pts.size());
            double max_r = 0.0;
            for (const auto& p : enu_pts)
                max_r = std::max(max_r, (p - enu_mean).norm());
            const double span_m = 2.0 * max_r;
            if (!(span_m >= 5.0))
                return out;

            auto solve_umeyama = [&](const std::vector<size_t>& idxs,
                                     double& s, Eigen::Matrix3d& R, Eigen::Vector3d& t) -> bool {
                if (idxs.size() < 6)
                    return false;
                Eigen::Vector3d mu_e = Eigen::Vector3d::Zero();
                Eigen::Vector3d mu_m = Eigen::Vector3d::Zero();
                for (const size_t i : idxs) {
                    mu_e += enu_pts[i];
                    mu_m += map_pts[i];
                }
                const double inv_n = 1.0 / double(idxs.size());
                mu_e *= inv_n;
                mu_m *= inv_n;
                Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
                double var_e = 0.0;
                for (const size_t i : idxs) {
                    const Eigen::Vector3d xe = enu_pts[i] - mu_e;
                    const Eigen::Vector3d xm = map_pts[i] - mu_m;
                    cov.noalias() += xm * xe.transpose();
                    var_e += xe.squaredNorm();
                }
                cov *= inv_n;
                var_e *= inv_n;
                if (!(var_e > 1e-4))
                    return false;
                Eigen::JacobiSVD<Eigen::Matrix3d> svd(cov, Eigen::ComputeFullU | Eigen::ComputeFullV);
                Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
                if (svd.matrixU().determinant() * svd.matrixV().determinant() < 0.0)
                    D(2, 2) = -1.0;
                R = svd.matrixU() * D * svd.matrixV().transpose();
                const double trace_sd = (svd.singularValues().asDiagonal() * D).diagonal().sum();
                s = trace_sd / var_e;
                if (!std::isfinite(s) || !(s > 1e-6) || !R.allFinite())
                    return false;
                t = mu_m - s * (R * mu_e);
                return t.allFinite();
            };

            std::vector<size_t> all_idx(enu_pts.size());
            for (size_t i = 0; i < enu_pts.size(); ++i)
                all_idx[i] = i;

            double s = 1.0;
            Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
            Eigen::Vector3d t = Eigen::Vector3d::Zero();
            if (!solve_umeyama(all_idx, s, R, t))
                return out;

            std::vector<double> errs(enu_pts.size());
            for (size_t i = 0; i < enu_pts.size(); ++i)
                errs[i] = (s * (R * enu_pts[i]) + t - map_pts[i]).norm() / s;
            const double med1 = medianOf(errs);
            const double thresh = std::max(5.0, 2.5 * med1);
            std::vector<size_t> inlier_idx;
            inlier_idx.reserve(enu_pts.size());
            for (size_t i = 0; i < enu_pts.size(); ++i) {
                if (errs[i] <= thresh)
                    inlier_idx.push_back(i);
            }
            if (inlier_idx.size() >= 10)
                (void)solve_umeyama(inlier_idx, s, R, t);

            std::vector<double> final_errs;
            final_errs.reserve(enu_pts.size());
            for (size_t i = 0; i < enu_pts.size(); ++i)
                final_errs.push_back((s * (R * enu_pts[i]) + t - map_pts[i]).norm() / s);
            const double med_final = medianOf(final_errs);
            const double p90_final = quantileOf(final_errs, 0.90);
            if (!std::isfinite(med_final) || !std::isfinite(p90_final))
                return out;
            if (out.uses_gps_track) {
                if (med_final > std::max(1.2, 0.06 * span_m) ||
                    p90_final > std::max(4.0, 0.18 * span_m))
                    return out;
            } else {
                if (med_final > std::max(4.0, 0.12 * span_m))
                    return out;
            }

            out.valid = true;
            out.scale = s;
            out.R_map_from_enu = R;
            out.t_map = t;
            out.median_err_m = med_final;
            out.p90_err_m = p90_final;
            out.span_m = span_m;
            out.inliers = inlier_idx.empty() ? enu_pts.size() : inlier_idx.size();

            // A non-collinear horizontal GPS trajectory (2D aspect ratio >= 0.1) uniquely fixes
            // all 3 columns of SO(3) R_map_from_enu = [East, North, Up] with zero reflection ambiguity.
            const auto& orient_idx = inlier_idx.size() >= 10 ? inlier_idx : all_idx;
            double mean_e = 0.0, mean_n = 0.0;
            for (const size_t i : orient_idx) {
                mean_e += enu_pts[i].x();
                mean_n += enu_pts[i].y();
            }
            mean_e /= double(orient_idx.size());
            mean_n /= double(orient_idx.size());
            double cee = 0.0, cen = 0.0, cnn = 0.0;
            for (const size_t i : orient_idx) {
                const double de = enu_pts[i].x() - mean_e;
                const double dn = enu_pts[i].y() - mean_n;
                cee += de * de;
                cen += de * dn;
                cnn += dn * dn;
            }
            const double tr = cee + cnn;
            const double disc = std::sqrt(std::max(0.0, (cee - cnn) * (cee - cnn) + 4.0 * cen * cen));
            const double eig_max = 0.5 * (tr + disc);
            const double eig_min = 0.5 * std::max(0.0, tr - disc);
            out.has_enu_orientation = (eig_max > 1.0 && eig_min / eig_max >= 0.01);
            return out;
        }

        GpsSim3Fit fitGpsSim3(
            const std::vector<std::shared_ptr<Keyframe>>& kfs,
            const ClipTimeOffsets* fixed_offsets = nullptr,
            const ClipTimeOffsets* prior_offsets = nullptr) {
            static const ClipTimeOffsets kEmptyOffsets;
            if (fixed_offsets)
                return fitGpsSim3WithOffsets(kfs, *fixed_offsets, 0.0, true);

            const GpsSim3Fit zero_fit = fitGpsSim3WithOffsets(kfs, kEmptyOffsets, 0.0, true);

            std::map<uint32_t, std::vector<std::shared_ptr<Keyframe>>> by_clip;
            for (const auto& kf : kfs) {
                if (kf && !kf->erased && kf->motion.gps_track)
                    by_clip[kf->clip_id].push_back(kf);
            }
            if (by_clip.empty())
                return zero_fit;

            constexpr double kMaxDt = 2.0;
            constexpr double kInteriorDtMax = 1.85;
            auto common_subset = [](const std::vector<std::shared_ptr<Keyframe>>& src) {
                std::vector<std::shared_ptr<Keyframe>> common;
                common.reserve(src.size());
                for (const auto& kf : src) {
                    if (!kf || kf->erased || !kf->motion.gps_track)
                        continue;
                    if (framePositionEnu(kf->motion, -kMaxDt, false) &&
                        framePositionEnu(kf->motion, 0.0, false) &&
                        framePositionEnu(kf->motion, kMaxDt, false)) {
                        common.push_back(kf);
                    }
                }
                if (common.size() > 240) {
                    const size_t stride = (common.size() + 239) / 240;
                    std::vector<std::shared_ptr<Keyframe>> sub;
                    sub.reserve(240);
                    for (size_t i = 0; i < common.size(); i += stride)
                        sub.push_back(std::move(common[i]));
                    return sub;
                }
                return common;
            };

            ClipTimeOffsets solved_offsets;
            if (by_clip.size() == 1) {
                const auto& [clip_id, clip_kfs] = *by_clip.begin();
                const auto common = common_subset(clip_kfs);
                if (common.size() < 10)
                    return zero_fit;

                auto score_dt = [&](const double dt) -> std::pair<bool, double> {
                    const auto f = fitGpsSim3WithOffsets(common, kEmptyOffsets, dt, false);
                    return {f.valid, f.median_err_m};
                };

                const auto [zero_ok, zero_med] = score_dt(0.0);
                bool found_best = zero_ok;
                double best_dt = 0.0;
                double best_med = zero_ok ? zero_med : 1e9;
                for (int k = -8; k <= 8; ++k) {
                    if (k == 0)
                        continue;
                    const double dt = 0.25 * double(k);
                    const auto [ok, med] = score_dt(dt);
                    if (ok && med < best_med) {
                        found_best = true;
                        best_dt = dt;
                        best_med = med;
                    }
                }
                if (found_best) {
                    const double coarse_dt = best_dt;
                    for (int k = -4; k <= 4; ++k) {
                        if (k == 0)
                            continue;
                        const double dt = std::clamp(coarse_dt + 0.05 * double(k), -kMaxDt, kMaxDt);
                        const auto [ok, med] = score_dt(dt);
                        if (ok && med < best_med) {
                            best_dt = dt;
                            best_med = med;
                        }
                    }
                }
                if (!found_best || std::abs(best_dt) < 0.05 || std::abs(best_dt) > kInteriorDtMax)
                    return zero_fit;

                double chosen_dt = best_dt;
                if (prior_offsets) {
                    const double prev_dt = lookupClipOffset(*prior_offsets, clip_id, 0.0);
                    if (std::abs(prev_dt) >= 0.05) {
                        const auto [pok, pmed] = score_dt(prev_dt);
                        if (pok && best_med + std::max(0.15, 0.05 * pmed) >= pmed)
                            chosen_dt = prev_dt;
                    }
                }
                if (zero_ok && best_med + std::max(0.20, 0.08 * zero_med) >= zero_med &&
                    std::abs(chosen_dt - best_dt) < 1e-6)
                    return zero_fit;

                setClipOffset(solved_offsets, clip_id, chosen_dt);
                GpsSim3Fit full_best = fitGpsSim3WithOffsets(kfs, solved_offsets, 0.0, true);
                if (full_best.valid &&
                    (!zero_fit.valid ||
                     full_best.median_err_m + std::max(0.20, 0.08 * zero_fit.median_err_m) < zero_fit.median_err_m)) {
                    full_best.time_offset_s = chosen_dt;
                    return full_best;
                }
                return zero_fit;
            }

            GpsSim3Fit seed_fit = zero_fit;
            if (!seed_fit.valid) {
                for (int k = -6; k <= 6; ++k) {
                    if (k == 0)
                        continue;
                    const GpsSim3Fit cand = fitGpsSim3WithOffsets(kfs, kEmptyOffsets, 0.25 * double(k), true);
                    if (cand.valid && (!seed_fit.valid || cand.median_err_m < seed_fit.median_err_m))
                        seed_fit = cand;
                }
            }
            if (!seed_fit.valid)
                return zero_fit;

            std::map<uint32_t, std::vector<std::shared_ptr<Keyframe>>> clip_commons;
            for (const auto& [clip_id, clip_kfs] : by_clip) {
                setClipOffset(solved_offsets, clip_id, 0.0);
                clip_commons[clip_id] = common_subset(clip_kfs);
            }

            GpsSim3Fit cur_fit = seed_fit;
            for (int outer = 0; outer < 3; ++outer) {
                bool changed = false;
                for (const auto& [clip_id, common] : clip_commons) {
                    if (common.size() < 10)
                        continue;
                    auto clip_med_err = [&](const double dt) -> double {
                        std::vector<double> e;
                        e.reserve(common.size());
                        for (const auto& kf : common) {
                            const auto p = framePositionEnu(kf->motion, dt, false);
                            if (!p)
                                return 1e9;
                            e.push_back((cur_fit.mapCenter(*p) - kf->pose_cw.center()).norm() / cur_fit.scale);
                        }
                        return medianOf(e);
                    };
                    const double med0 = clip_med_err(0.0);
                    double best_dt = 0.0;
                    double best_med = med0;
                    for (int k = -6; k <= 6; ++k) {
                        if (k == 0)
                            continue;
                        const double dt = 0.25 * double(k);
                        const double m = clip_med_err(dt);
                        if (m < best_med) {
                            best_dt = dt;
                            best_med = m;
                        }
                    }
                    const double coarse_dt = best_dt;
                    for (int k = -4; k <= 4; ++k) {
                        if (k == 0)
                            continue;
                        const double dt = std::clamp(coarse_dt + 0.05 * double(k), -kMaxDt, kMaxDt);
                        const double m = clip_med_err(dt);
                        if (m < best_med) {
                            best_dt = dt;
                            best_med = m;
                        }
                    }
                    double chosen_dt = 0.0;
                    if (std::abs(best_dt) >= 0.05 && std::abs(best_dt) <= kInteriorDtMax &&
                        best_med + std::max(0.20, 0.08 * med0) < med0) {
                        chosen_dt = best_dt;
                    }
                    if (prior_offsets) {
                        const double prev_dt = lookupClipOffset(*prior_offsets, clip_id, 0.0);
                        if (std::abs(prev_dt) >= 0.05) {
                            const double pmed = clip_med_err(prev_dt);
                            const double chosen_med = clip_med_err(chosen_dt);
                            if (pmed < med0 - 0.10 && chosen_med + std::max(0.15, 0.05 * pmed) >= pmed)
                                chosen_dt = prev_dt;
                        }
                    }
                    const double prev_solved = lookupClipOffset(solved_offsets, clip_id, 0.0);
                    if (std::abs(chosen_dt - prev_solved) >= 0.04) {
                        setClipOffset(solved_offsets, clip_id, chosen_dt);
                        changed = true;
                    }
                }
                if (!changed)
                    break;
                const GpsSim3Fit next_fit = fitGpsSim3WithOffsets(kfs, solved_offsets, 0.0, true);
                if (!next_fit.valid)
                    break;
                cur_fit = next_fit;
            }
            bool any_shifted = false;
            for (const auto& [cid, dt] : solved_offsets) {
                if (std::abs(dt) >= 0.05)
                    any_shifted = true;
            }
            if (!any_shifted)
                return zero_fit;
            if (cur_fit.valid &&
                (!zero_fit.valid || cur_fit.median_err_m + std::max(0.20, 0.08 * zero_fit.median_err_m) < zero_fit.median_err_m))
                return cur_fit;
            return zero_fit;
        }

        struct GimbalWorldFit {
            bool valid = false;
            Eigen::Matrix3d R_map_from_enu = Eigen::Matrix3d::Identity();
            double median_err_deg = 0.0;
            size_t inliers = 0;

            [[nodiscard]] Eigen::Matrix3d priorRcw(const Eigen::Matrix3d& R_enu_cam) const {
                // R_map_cam = R_map_from_enu * R_enu_cam => R_cw = R_map_cam^T.
                return (R_map_from_enu * R_enu_cam).transpose();
            }
        };

        GimbalWorldFit fitGimbalWorldRotation(const std::vector<std::shared_ptr<Keyframe>>& kfs) {
            GimbalWorldFit out;
            std::vector<Eigen::Matrix3d> R_cw_list;
            std::vector<Eigen::Matrix3d> R_enu_cam_list;
            R_cw_list.reserve(kfs.size());
            R_enu_cam_list.reserve(kfs.size());
            for (const auto& kf : kfs) {
                if (!kf || kf->erased || !kf->motion.attitude_is_gimbal || !kf->motion.world_from_camera_attitude)
                    continue;
                if (!kf->pose_cw.R.allFinite() || !kf->motion.world_from_camera_attitude->allFinite())
                    continue;
                R_cw_list.push_back(kf->pose_cw.R);
                R_enu_cam_list.push_back(*kf->motion.world_from_camera_attitude);
            }
            if (R_cw_list.size() < 10)
                return out;

            auto average_rot = [&](const std::vector<size_t>& idxs) -> Eigen::Matrix3d {
                Eigen::Matrix3d M = Eigen::Matrix3d::Zero();
                for (const size_t i : idxs)
                    M.noalias() += R_cw_list[i].transpose() * R_enu_cam_list[i].transpose();
                Eigen::JacobiSVD<Eigen::Matrix3d> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
                Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
                if (svd.matrixU().determinant() * svd.matrixV().determinant() < 0.0)
                    D(2, 2) = -1.0;
                return svd.matrixU() * D * svd.matrixV().transpose();
            };

            std::vector<size_t> all_idx(R_cw_list.size());
            for (size_t i = 0; i < R_cw_list.size(); ++i)
                all_idx[i] = i;
            Eigen::Matrix3d R_me = average_rot(all_idx);
            std::vector<double> angs(R_cw_list.size());
            for (size_t i = 0; i < R_cw_list.size(); ++i)
                angs[i] = logSO3(R_cw_list[i] * (R_me * R_enu_cam_list[i])).norm() * kRadToDeg;
            const double med1 = medianOf(angs);
            const double thresh = std::max(12.0, 2.0 * med1);
            std::vector<size_t> inlier_idx;
            inlier_idx.reserve(R_cw_list.size());
            for (size_t i = 0; i < R_cw_list.size(); ++i) {
                if (angs[i] <= thresh)
                    inlier_idx.push_back(i);
            }
            if (inlier_idx.size() >= 10)
                R_me = average_rot(inlier_idx);

            std::vector<double> final_angs;
            final_angs.reserve(R_cw_list.size());
            for (size_t i = 0; i < R_cw_list.size(); ++i)
                final_angs.push_back(logSO3(R_cw_list[i] * (R_me * R_enu_cam_list[i])).norm() * kRadToDeg);
            const double med_final = medianOf(final_angs);
            if (!std::isfinite(med_final) || med_final > 15.0)
                return out;

            out.valid = true;
            out.R_map_from_enu = R_me;
            out.median_err_deg = med_final;
            out.inliers = inlier_idx.empty() ? R_cw_list.size() : inlier_idx.size();
            return out;
        }

        // Fast guided search in frame's spatial grid for a quantized RootSIFT descriptor.
        // Returns best observation index or -1 if ratio/threshold fails.
        int searchGridForDescriptor(
            const FrameData& frame,
            const unsigned grid_idx,
            const Eigen::Vector2d& uv,
            const double radius,
            const uint8_t* query_desc,
            const int32_t min_dot,
            const double max_ratio_dist,
            const bool skip_mapped,
            int32_t* out_best_dot = nullptr) {
            if (grid_idx >= frame.grids.size())
                return -1;
            int best_idx = -1;
            int32_t best_dot = -1;
            int32_t second_dot = -1;
            const double r2 = radius * radius;

            frame.grids[grid_idx].queryRadius(uv.x(), uv.y(), radius, [&](uint32_t obs_idx) {
                if (skip_mapped && frame.landmark_ids[obs_idx] != 0)
                    return;
                const auto& obs = frame.observations[obs_idx];
                if ((obs.pixel - uv).squaredNorm() > r2)
                    return;
                const int32_t d = dotUint8x128(query_desc, frame.descRow(obs_idx));
                if (d > best_dot) {
                    second_dot = best_dot;
                    best_dot = d;
                    best_idx = int(obs_idx);
                } else if (d > second_dot) {
                    second_dot = d;
                }
            });

            if (best_idx < 0 || best_dot < min_dot)
                return -1;
            if (second_dot > 0) {
                // Compare angular distance ratio using fast monotonic approximation:
                // d_best < ratio * d_second <=> 1 - cos_best < ratio^2 * (1 - cos_second)
                // (exact for small angles, monotonic everywhere on [0, pi/2], zero acos calls!).
                const double one_minus_best = std::max(0.0, double(kRootSiftQuantNormSq - best_dot));
                const double one_minus_sec = std::max(1.0, double(kRootSiftQuantNormSq - second_dot));
                if (one_minus_best > (max_ratio_dist * max_ratio_dist) * one_minus_sec)
                    return -1;
            }
            if (out_best_dot)
                *out_best_dot = best_dot;
            return best_idx;
        }

        // Same guided search on an immutable Keyframe (for fusion & loop expansion).
        int searchKeyframeGridForDescriptor(
            const Keyframe& kf,
            const unsigned grid_idx,
            const Eigen::Vector2d& uv,
            const double radius,
            const uint8_t* query_desc,
            const int32_t min_dot,
            const double max_ratio_dist,
            int32_t* out_best_dot = nullptr) {
            if (grid_idx >= kf.grids.size())
                return -1;
            int best_idx = -1;
            int32_t best_dot = -1;
            int32_t second_dot = -1;
            const double r2 = radius * radius;

            kf.grids[grid_idx].queryRadius(uv.x(), uv.y(), radius, [&](uint32_t obs_idx) {
                const auto& obs = kf.observations[obs_idx];
                if ((obs.pixel - uv).squaredNorm() > r2)
                    return;
                const int32_t d = dotUint8x128(query_desc, kf.descRow(obs_idx));
                if (d > best_dot) {
                    second_dot = best_dot;
                    best_dot = d;
                    best_idx = int(obs_idx);
                } else if (d > second_dot) {
                    second_dot = d;
                }
            });

            if (best_idx < 0 || best_dot < min_dot)
                return -1;
            if (second_dot > 0) {
                const double one_minus_best = std::max(0.0, double(kRootSiftQuantNormSq - best_dot));
                const double one_minus_sec = std::max(1.0, double(kRootSiftQuantNormSq - second_dot));
                if (one_minus_best > (max_ratio_dist * max_ratio_dist) * one_minus_sec)
                    return -1;
            }
            if (out_best_dot)
                *out_best_dot = best_dot;
            return best_idx;
        }

        // Resolution scaling factor for hardcoded pixel-spread thresholds (tuned at 1280px).
        double spreadScale(const CameraModel& camera, const unsigned sensor = 0) {
            const double dim = double(std::max(camera.width(sensor), camera.height(sensor)));
            return std::clamp(dim / 1280.0, 0.5, 4.0);
        }

        // A spanning-tree edge is a genuine tracking-loss/clip seam only across clip boundaries,
        // weak landmark overlap (< 20), or large time gaps (> 2.5 s; normal KF cadence is ~1.25 s).
        bool isSpanningSeamEdge(const Keyframe& child, const Keyframe& parent) {
            if (child.clip_id != parent.clip_id)
                return true;
            const auto cov_it = child.covisibility.find(parent.id);
            const int shared = (cov_it != child.covisibility.end()) ? cov_it->second : 0;
            return shared < 20 || std::abs(child.timestamp - parent.timestamp) > 2.5;
        }

        struct SpanningPathInfo {
            bool connected = false;
            bool same_clip = false;
            size_t hops = 0;
            size_t seams = 0;
            double arc_len = 0.0;
        };

        // Traverse the spanning tree via LCA to characterize the tracked odometry chain between two KFs.
        SpanningPathInfo analyzeSpanningPath(const SlamMap& map, const uint32_t id_a, const uint32_t id_b) {
            SpanningPathInfo info;
            const auto ka = map.getKeyframe(id_a);
            const auto kb = map.getKeyframe(id_b);
            if (!ka || !kb)
                return info;
            info.same_clip = (ka->clip_id == kb->clip_id);

            struct StepAcc {
                size_t hops = 0;
                size_t seams = 0;
                double arc_len = 0.0;
            };
            auto walk_ancestors = [&](uint32_t start_id, auto&& visit) {
                uint32_t cur = start_id;
                StepAcc acc;
                std::unordered_set<uint32_t> visited;
                while (cur != 0 && visited.insert(cur).second) {
                    if (!visit(cur, acc))
                        return;
                    const auto kf = map.getKeyframe(cur);
                    if (!kf || kf->spanning_parent == 0)
                        break;
                    const auto pf = map.getKeyframe(kf->spanning_parent);
                    if (!pf)
                        break;
                    acc.hops += 1;
                    if (isSpanningSeamEdge(*kf, *pf))
                        acc.seams += 1;
                    const double seg = (kf->pose_cw.center() - pf->pose_cw.center()).norm();
                    if (std::isfinite(seg))
                        acc.arc_len += seg;
                    cur = pf->id;
                }
            };

            std::unordered_map<uint32_t, StepAcc> anc_a;
            walk_ancestors(id_a, [&](uint32_t cur, const StepAcc& acc) {
                anc_a[cur] = acc;
                return true;
            });
            walk_ancestors(id_b, [&](uint32_t cur, const StepAcc& acc) {
                if (const auto it = anc_a.find(cur); it != anc_a.end()) {
                    info.connected = true;
                    info.hops = it->second.hops + acc.hops;
                    info.seams = it->second.seams + acc.seams;
                    info.arc_len = it->second.arc_len + acc.arc_len;
                    return false;
                }
                return true;
            });
            return info;
        }

        struct PoseGraphLoopConstraint {
            uint32_t curr_kf_id = 0;
            uint32_t cand_kf_id = 0;
            Sim3 S_curr_from_cand;
        };

        // Ensure every connected component in a Sim(3) pose graph has at least one fixed anchor
        // node so multi-submap graphs with unmerged disconnected components remain strictly
        // well-conditioned during sparse Cholesky solves.
        void anchorDisconnectedPoseGraphComponents(std::vector<PoseGraphNode>& nodes,
                                                   const std::vector<PoseGraphEdge>& edges) {
            const size_t n = nodes.size();
            if (n == 0)
                return;
            std::vector<std::vector<int>> adj(n);
            for (const auto& e : edges) {
                if (e.idx_i >= 0 && e.idx_j >= 0 && size_t(e.idx_i) < n && size_t(e.idx_j) < n && e.idx_i != e.idx_j) {
                    adj[size_t(e.idx_i)].push_back(e.idx_j);
                    adj[size_t(e.idx_j)].push_back(e.idx_i);
                }
            }
            std::vector<uint8_t> visited(n, 0);
            std::vector<int> q;
            q.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                if (visited[i])
                    continue;
                q.clear();
                q.push_back(int(i));
                visited[i] = 1;
                bool has_fixed = nodes[i].fixed;
                for (size_t head = 0; head < q.size(); ++head) {
                    const int u = q[head];
                    for (const int v : adj[size_t(u)]) {
                        if (!visited[size_t(v)]) {
                            visited[size_t(v)] = 1;
                            if (nodes[size_t(v)].fixed)
                                has_fixed = true;
                            q.push_back(v);
                        }
                    }
                }
                if (!has_fixed)
                    nodes[i].fixed = true;
            }
        }

        // Spanning-tree edge whose scale a pose graph solution tears apart.
        struct TornScaleLink {
            uint32_t child_kf_id = 0; // 0 = the solution failed for another reason.
            double abs_log_s = 0.0;
        };

        // Keyframes on the child side of a spanning-tree edge.
        std::unordered_set<uint32_t> spanningSubtree(const SlamMap& map, const uint32_t root_id) {
            std::unordered_set<uint32_t> members{root_id};
            std::vector<uint32_t> open{root_id};
            while (!open.empty()) {
                const auto kf = map.getKeyframe(open.back());
                open.pop_back();
                if (!kf)
                    continue;
                for (const uint32_t child : kf->spanning_children) {
                    if (members.insert(child).second)
                        open.push_back(child);
                }
            }
            return members;
        }

        // Sanity-gate a Sim(3) pose graph solution before mutating map geometry:
        // verifies finite bounded scales, intact spanning/temporal edges, resolved new loop
        // constraints, and preservation of previously closed loops.
        bool verifyPoseGraphSanity(const SlamMap& map,
                                   const std::vector<PoseGraphNode>& nodes,
                                   const std::vector<Sim3>& old_cw,
                                   const std::unordered_map<uint32_t, int>& kf_to_node,
                                   double max_node_log_s,
                                   const std::vector<PoseGraphLoopConstraint>& new_loops,
                                   std::string_view label,
                                   bool relax_low_cov_scale = false,
                                   const std::unordered_map<uint32_t, std::unordered_set<uint32_t>>& broken_links = {},
                                   TornScaleLink* torn = nullptr) {
            if (torn)
                *torn = {};
            // Old distances mean nothing across a broken link, so its new step is judged by the other new ones.
            double med_new_span = 0.0;
            if (!broken_links.empty()) {
                std::vector<double> new_spans;
                new_spans.reserve(nodes.size());
                for (const auto& node : nodes) {
                    const auto k = map.getKeyframe(node.kf_id);
                    if (!k || k->spanning_parent == 0 || broken_links.contains(k->id))
                        continue;
                    const auto pit = kf_to_node.find(k->spanning_parent);
                    if (pit == kf_to_node.end())
                        continue;
                    const double d =
                        (node.S_cw.inverse().t - nodes[size_t(pit->second)].S_cw.inverse().t).norm();
                    if (std::isfinite(d) && d > 1e-9)
                        new_spans.push_back(d);
                }
                if (!new_spans.empty())
                    med_new_span = medianOf(std::move(new_spans));
            }
            const auto crosses_broken_link = [&](const uint32_t a, const uint32_t b) {
                return std::any_of(broken_links.begin(), broken_links.end(),
                                   [&](const auto& link) { return link.second.contains(a) != link.second.contains(b); });
            };
            std::vector<double> old_span_dists;
            std::vector<int> old_span_covs;
            old_span_dists.reserve(nodes.size());
            old_span_covs.reserve(nodes.size());
            for (size_t i = 0; i < nodes.size(); ++i) {
                const auto& s_new = nodes[i].S_cw;
                if (!std::isfinite(s_new.s) || s_new.s <= 0.0 ||
                    std::abs(std::log(s_new.s)) > max_node_log_s ||
                    !s_new.R.allFinite() || !s_new.t.allFinite()) {
                    if (std::isfinite(s_new.s) && s_new.s > 0.0) {
                        LOG_INFO("{} sanity reject (node scale out of bounds s={:.4f}, |log_s|={:.3f} > {:.3f} on kf {})",
                                 label, s_new.s, std::abs(std::log(s_new.s)), max_node_log_s, nodes[i].kf_id);
                    } else {
                        LOG_INFO("{} sanity reject (non-finite pose/scale s={:.4f} on kf {})",
                                 label, s_new.s, nodes[i].kf_id);
                    }
                    return false;
                }
                if (const auto k = map.getKeyframe(nodes[i].kf_id); k && k->spanning_parent != 0) {
                    if (const auto pit = kf_to_node.find(k->spanning_parent); pit != kf_to_node.end()) {
                        const Eigen::Vector3d c_i = -(old_cw[i].R.transpose() * old_cw[i].t);
                        const Eigen::Vector3d c_p = -(old_cw[pit->second].R.transpose() * old_cw[pit->second].t);
                        const double d = (c_i - c_p).norm();
                        if (std::isfinite(d) && d > 1e-6)
                            old_span_dists.push_back(d);
                        if (const auto kp = map.getKeyframe(k->spanning_parent); kp && !isSpanningSeamEdge(*k, *kp)) {
                            const int sc = k->covisibility.contains(kp->id) ? k->covisibility.at(kp->id) : 0;
                            if (sc > 0)
                                old_span_covs.push_back(sc);
                        }
                    }
                }
            }
            if (old_span_dists.empty())
                return true;

            const double med_span = medianOf(std::move(old_span_dists));
            int med_span_cov = 0;
            if (!old_span_covs.empty()) {
                std::nth_element(old_span_covs.begin(),
                                 old_span_covs.begin() + old_span_covs.size() / 2,
                                 old_span_covs.end());
                med_span_cov = old_span_covs[old_span_covs.size() / 2];
            }
            for (size_t i = 0; i < nodes.size(); ++i) {
                const auto k = map.getKeyframe(nodes[i].kf_id);
                if (!k || k->spanning_parent == 0)
                    continue;
                const auto pit = kf_to_node.find(k->spanning_parent);
                if (pit == kf_to_node.end())
                    continue;
                const size_t j = size_t(pit->second);
                const Eigen::Vector3d c_old_i = -(old_cw[i].R.transpose() * old_cw[i].t);
                const Eigen::Vector3d c_old_j = -(old_cw[j].R.transpose() * old_cw[j].t);
                const Eigen::Vector3d c_new_i = -(nodes[i].S_cw.R.transpose() * (nodes[i].S_cw.t / nodes[i].S_cw.s));
                const Eigen::Vector3d c_new_j = -(nodes[j].S_cw.R.transpose() * (nodes[j].S_cw.t / nodes[j].S_cw.s));
                const double d_old = (c_old_i - c_old_j).norm();
                const double d_new = (c_new_i - c_new_j).norm();
                if (broken_links.contains(k->id)) {
                    const Eigen::Matrix3d R_old_link = old_cw[i].R * old_cw[j].R.transpose();
                    const Eigen::Matrix3d R_new_link = nodes[i].S_cw.R * nodes[j].S_cw.R.transpose();
                    const double drot_link =
                        Eigen::AngleAxisd(R_new_link * R_old_link.transpose()).angle() * kRadToDeg;
                    if (!std::isfinite(d_new) || d_new > 6.0 * med_new_span || !std::isfinite(drot_link) ||
                        drot_link > 25.0) {
                        LOG_WARN("{} sanity reject (broken link kf {}->parent {} lands implausibly: step={:.3f} vs {:.3f}, drot={:.1f}deg)",
                                 label, k->id, k->spanning_parent, d_new, 6.0 * med_new_span, drot_link);
                        return false;
                    }
                    continue;
                }
                const auto kp = map.getKeyframe(k->spanning_parent);
                const bool seam_edge = !kp || isSpanningSeamEdge(*k, *kp);
                const int shared_cov = (kp && k->covisibility.contains(kp->id)) ? k->covisibility.at(kp->id) : 0;
                const bool gap_spanning = !seam_edge && kp && k->id > kp->id + 1;
                const bool leaf_spanning = !seam_edge && k->spanning_children.empty();
                const bool weak_spanning = !seam_edge && (shared_cov < 45 || gap_spanning);
                const double avg_s = std::sqrt(nodes[i].S_cw.s * nodes[j].S_cw.s);
                const double edge_dlog_s = std::abs(std::log(nodes[i].S_cw.s / nodes[j].S_cw.s));
                const double base_edge_dlog_s =
                    (nodes.size() >= 20)
                        ? std::clamp(std::log(relax_low_cov_scale ? 1.38 : 1.22) +
                                         0.18 * std::max(0.0, max_node_log_s - std::log(1.35)),
                                     std::log(relax_low_cov_scale ? 1.38 : 1.22), std::log(1.85))
                        : std::log(1.18);
                // On free-scale pose graphs, lower-covisibility, relative bottleneck, leaf, and
                // culled-gap spanning edges absorb legitimate monocular scale drift so scale unwinds
                // smoothly rather than rejecting valid multi-view loops.
                const int low_cov_thresh =
                    (nodes.size() >= 20)
                        ? std::max(60, static_cast<int>(0.65 * static_cast<double>(med_span_cov)))
                        : 45;
                const bool weak_scale_edge =
                    relax_low_cov_scale && !seam_edge &&
                    (shared_cov < low_cov_thresh || (nodes.size() >= 20 && (gap_spanning || leaf_spanning)));
                const double low_cov_dlog_s =
                    (nodes.size() >= 20)
                        ? std::clamp(std::max(base_edge_dlog_s * 1.45, std::log(1.65)), base_edge_dlog_s, std::log(2.35))
                        : std::log(1.30);
                const double max_edge_dlog_s = weak_scale_edge
                                                   ? std::max(base_edge_dlog_s, low_cov_dlog_s)
                                                   : base_edge_dlog_s;
                const double min_ratio =
                    seam_edge ? 0.25
                              : (weak_scale_edge && nodes.size() >= 20
                                     ? std::clamp(std::exp(-max_edge_dlog_s) * 0.90, 0.35, 0.60)
                                     : 0.60);
                const double max_ratio =
                    seam_edge ? 4.0
                              : (weak_scale_edge && nodes.size() >= 20
                                     ? std::clamp(std::exp(max_edge_dlog_s) * 1.10, 1.65, 2.60)
                                     : 1.65);
                const double max_drot =
                    seam_edge ? 50.0
                              : ((relax_low_cov_scale && nodes.size() >= 20)
                                     ? ((weak_spanning || weak_scale_edge) ? 38.0 : 32.0)
                                     : (weak_spanning ? 25.0 : 18.0));
                if (!seam_edge && (!std::isfinite(edge_dlog_s) || edge_dlog_s > max_edge_dlog_s)) {
                    LOG_WARN("{} sanity reject (scale tear dlog_s={:.3f} > {:.3f} on kf {}->parent {})",
                             label, edge_dlog_s, max_edge_dlog_s, k->id, k->spanning_parent);
                    if (torn && std::isfinite(edge_dlog_s))
                        *torn = {k->id, edge_dlog_s};
                    return false;
                }
                if (d_old > (relax_low_cov_scale && nodes.size() >= 20 ? 0.40 : 0.25) * med_span) {
                    const bool short_near_rot =
                        relax_low_cov_scale && !seam_edge && nodes.size() >= 20 && d_old < 0.65 * med_span;
                    const double eff_min_ratio = short_near_rot ? std::min(min_ratio, 0.40) : min_ratio;
                    const double eff_max_ratio = short_near_rot ? std::max(max_ratio, 2.20) : max_ratio;
                    const double norm_ratio = (d_new * avg_s) / d_old;
                    if (!std::isfinite(norm_ratio) || norm_ratio < eff_min_ratio || norm_ratio > eff_max_ratio) {
                        LOG_WARN("{} sanity reject (norm_ratio={:.3f} vs [{:.2f},{:.2f}] on kf {}->parent {} seam={})",
                                 label, norm_ratio, eff_min_ratio, eff_max_ratio, k->id, k->spanning_parent, seam_edge ? 1 : 0);
                        return false;
                    }
                } else if (!std::isfinite(d_new) || d_new * avg_s > max_ratio * med_span) {
                    LOG_WARN("{} sanity reject (short-edge tear d_new*s={:.3f} > {:.3f} on kf {}->parent {} seam={})",
                             label, d_new * avg_s, max_ratio * med_span, k->id, k->spanning_parent, seam_edge ? 1 : 0);
                    return false;
                }
                const Eigen::Matrix3d R_old_rel = old_cw[i].R * old_cw[j].R.transpose();
                const Eigen::Matrix3d R_new_rel = nodes[i].S_cw.R * nodes[j].S_cw.R.transpose();
                const double drot_deg = Eigen::AngleAxisd(R_new_rel * R_old_rel.transpose()).angle() * kRadToDeg;
                if (!std::isfinite(drot_deg) || drot_deg > max_drot) {
                    LOG_WARN("{} sanity reject (drot={:.1f}deg > {:.1f} on kf {}->parent {} seam={})",
                             label, drot_deg, max_drot, k->id, k->spanning_parent, seam_edge ? 1 : 0);
                    return false;
                }
            }
            for (const auto& loop : new_loops) {
                const auto itc = kf_to_node.find(loop.curr_kf_id);
                const auto itk = kf_to_node.find(loop.cand_kf_id);
                if (itc == kf_to_node.end() || itk == kf_to_node.end())
                    continue;
                const Sim3& S_cur_pg = nodes[size_t(itc->second)].S_cw;
                const Sim3 S_cur_pred = loop.S_curr_from_cand * nodes[size_t(itk->second)].S_cw;
                const double loop_rot_res =
                    Eigen::AngleAxisd(S_cur_pg.R * S_cur_pred.R.transpose()).angle() * kRadToDeg;
                const double loop_scale_res =
                    std::abs(std::log(std::max(1e-6, S_cur_pg.s / std::max(1e-6, S_cur_pred.s))));
                const Eigen::Vector3d c_pg = -(S_cur_pg.R.transpose() * (S_cur_pg.t / S_cur_pg.s));
                const Eigen::Vector3d c_pred = -(S_cur_pred.R.transpose() * (S_cur_pred.t / S_cur_pred.s));
                const double loop_trans_res =
                    (c_pg - c_pred).norm() * std::sqrt(S_cur_pg.s * S_cur_pred.s);
                if (!std::isfinite(loop_rot_res) || loop_rot_res > 12.0 ||
                    !std::isfinite(loop_scale_res) || loop_scale_res > std::log(1.20) ||
                    !std::isfinite(loop_trans_res) || loop_trans_res > 4.5 * med_span) {
                    LOG_WARN("{} sanity reject (unresolved loop residual rot={:.1f}deg, scale={:.3f}, trans={:.3f} vs {:.3f} on kf {}<->kf {})",
                             label, loop_rot_res, std::exp(loop_scale_res), loop_trans_res, 4.5 * med_span,
                             loop.curr_kf_id, loop.cand_kf_id);
                    return false;
                }
            }
            for (size_t i = 0; i < nodes.size(); ++i) {
                const auto k = map.getKeyframe(nodes[i].kf_id);
                if (!k)
                    continue;
                for (const uint32_t le : k->loop_edges) {
                    if (le <= k->id)
                        continue;
                    const auto it_le = kf_to_node.find(le);
                    if (it_le == kf_to_node.end())
                        continue;
                    const size_t j = size_t(it_le->second);
                    const Sim3 old_rel = old_cw[i] * old_cw[j].inverse();
                    const Sim3 new_rel = nodes[i].S_cw * nodes[j].S_cw.inverse();
                    const double drot_le =
                        Eigen::AngleAxisd(new_rel.R * old_rel.R.transpose()).angle() * kRadToDeg;
                    const double dscale_le = std::abs(std::log(std::max(1e-6, new_rel.s)));
                    if (!std::isfinite(drot_le) || drot_le > 15.0 ||
                        !std::isfinite(dscale_le) || dscale_le > std::log(1.25)) {
                        LOG_WARN("{} sanity reject (existing loop tear rot={:.1f}deg, s={:.3f} on kf {}<->kf {})",
                                 label, drot_le, new_rel.s, k->id, le);
                        return false;
                    }
                }
            }
            for (size_t i = 1; i < nodes.size(); ++i) {
                const auto k_prev = map.getKeyframe(nodes[i - 1].kf_id);
                const auto k_curr = map.getKeyframe(nodes[i].kf_id);
                if (!k_prev || !k_curr || k_prev->clip_id != k_curr->clip_id)
                    continue;
                const double dt = k_curr->timestamp - k_prev->timestamp;
                if (dt <= 0.0 || dt > 2.5)
                    continue;
                const auto cov_t = k_curr->covisibility.find(k_prev->id);
                const int shared_t = (cov_t != k_curr->covisibility.end()) ? cov_t->second : 0;
                if (shared_t < 20 && k_curr->spanning_parent != k_prev->id)
                    continue;
                if (crosses_broken_link(k_prev->id, k_curr->id))
                    continue;
                const Eigen::Vector3d c_old_a = -(old_cw[i - 1].R.transpose() * old_cw[i - 1].t);
                const Eigen::Vector3d c_old_b = -(old_cw[i].R.transpose() * old_cw[i].t);
                const Eigen::Vector3d c_new_a =
                    -(nodes[i - 1].S_cw.R.transpose() * (nodes[i - 1].S_cw.t / nodes[i - 1].S_cw.s));
                const Eigen::Vector3d c_new_b =
                    -(nodes[i].S_cw.R.transpose() * (nodes[i].S_cw.t / nodes[i].S_cw.s));
                const double d_old_t = (c_old_b - c_old_a).norm();
                const double d_new_t = (c_new_b - c_new_a).norm();
                const double avg_s_t = std::sqrt(nodes[i - 1].S_cw.s * nodes[i].S_cw.s);
                const double max_step = std::max(3.5 * med_span, 2.5 * d_old_t);
                const Eigen::Matrix3d R_old_t = old_cw[i].R * old_cw[i - 1].R.transpose();
                const Eigen::Matrix3d R_new_t = nodes[i].S_cw.R * nodes[i - 1].S_cw.R.transpose();
                const double drot_t =
                    Eigen::AngleAxisd(R_new_t * R_old_t.transpose()).angle() * kRadToDeg;
                if (!std::isfinite(d_new_t) || d_new_t * avg_s_t > max_step ||
                    !std::isfinite(drot_t) || drot_t > 35.0) {
                    LOG_WARN("{} sanity reject (temporal tear d_new*s={:.3f} vs max={:.3f}, drot={:.1f}deg on kf {}->{})",
                             label, d_new_t * avg_s_t, max_step, drot_t, k_prev->id, k_curr->id);
                    return false;
                }
            }
            return true;
        }
    } // namespace

    uint8_t SlamEngine::beginNewClip(const uint32_t clip_id, const Calibration* mono_calibration) {
        // Non-blocking clip transition: background mapping and loop-closure workers continue
        // processing previous-clip keyframes asynchronously (each keyframe carries its own
        // clip_id and mono_camera_index, and CameraModel::addMonoCalibration publishes new
        // calibration slots lock-free via release/acquire semantics).
        uint8_t mono_idx = 0;
        if (!camera_.isRig() && mono_calibration) {
            mono_idx = camera_.addMonoCalibration(*mono_calibration);
        }

        current_clip_id_ = clip_id;
        tracking_confident_.store(false, std::memory_order_release);
        has_prev_frame_ = false;
        has_velocity_ = false;
        coasted_frames_ = 0;
        reloc_probation_ = 0;
        probation_from_clip_reloc_ = false;
        pending_reloc_bridge_ = {};
        last_kf_before_loss_ = 0;
        last_confirmed_.reset();
        recent_steps_.clear();
        consecutive_lost_frames_ = 0;
        submap_initializer_ = Initializer(camera_);

        size_t existing_kfs = 0;
        {
            std::lock_guard lock(map_.mutex);
            existing_kfs = map_.numKeyframes();
        }
        if (existing_kfs > 0) {
            status_ = TrackingStatus::Lost;
            clip_started_empty_map_ = false;
            clip_reloc_active_ = true;
            LOG_INFO("SLAM clip transition -> clip {} (existing map: {} KFs, mono_cam={}, relocalizing)",
                     clip_id, existing_kfs, unsigned(mono_idx));
        } else {
            initializer_ = Initializer(camera_);
            status_ = TrackingStatus::Initializing;
            clip_started_empty_map_ = true;
            clip_reloc_active_ = false;
        }
        return mono_idx;
    }

    SlamEngine::SlamEngine(const CameraModel& camera, EngineConfig config, std::stop_token stop)
        : camera_(camera), config_(config), stop_(stop), initializer_(camera), submap_initializer_(camera) {
        initEligibleStereoPairs();
        if (!config_.deterministic_ordered_mapping) {
            mapper_thread_ = std::jthread([this] { mappingLoop(); });
            if (config_.enable_loop_closure)
                loop_thread_ = std::jthread([this] { loopLoop(); });
        }
    }

    SlamEngine::~SlamEngine() {
        stopWorkers();
    }

    void SlamEngine::initEligibleStereoPairs() {
        eligible_stereo_pairs_.clear();
        if (!camera_.isRig() || camera_.maxPairwiseBaseline() < 0.05)
            return;
        const unsigned n_sensors = camera_.sensorCount();
        constexpr std::array<double, 5> kTestDepths = {0.5, 1.5, 5.0, 20.0, 100.0};
        auto pair_has_fov_overlap = [&](const unsigned sa, const unsigned sb) -> bool {
            const auto check_dir = [&](const unsigned src, const unsigned dst) -> bool {
                const int sw = camera_.width(src);
                const int sh = camera_.height(src);
                if (sw <= 0 || sh <= 0)
                    return false;
                const Eigen::Vector3d orig = camera_.sensorOriginInRig(src);
                const Eigen::Matrix3d R_rs = camera_.R_sr(src).transpose();
                for (int gy = 0; gy < 5; ++gy) {
                    const double v = (double(gy) + 0.5) * double(sh) / 5.0;
                    for (int gx = 0; gx < 7; ++gx) {
                        const double u = (double(gx) + 0.5) * double(sw) / 7.0;
                        const auto b = camera_.unprojectSensor(src, {u, v});
                        if (!b)
                            continue;
                        const Eigen::Vector3d dir = (R_rs * (*b)).normalized();
                        for (const double d : kTestDepths) {
                            Eigen::Vector2d uv_dst;
                            if (camera_.projectRig(dst, orig + d * dir, uv_dst, true))
                                return true;
                        }
                    }
                }
                return false;
            };
            return check_dir(sa, sb) || check_dir(sb, sa);
        };
        for (unsigned s1 = 0; s1 < n_sensors; ++s1) {
            if (!camera_.usesSensor(s1))
                continue;
            for (unsigned s2 = s1 + 1; s2 < n_sensors; ++s2) {
                if (!camera_.usesSensor(s2))
                    continue;
                const double b = camera_.baseline(s1, s2);
                if (b < 0.05)
                    continue;
                if (pair_has_fov_overlap(s1, s2))
                    eligible_stereo_pairs_.push_back({s1, s2, b});
            }
        }
        std::stable_sort(eligible_stereo_pairs_.begin(), eligible_stereo_pairs_.end(),
                         [](const StereoPairSpec& a, const StereoPairSpec& b) {
                             return a.baseline > b.baseline;
                         });
    }

    void SlamEngine::populateStereoPartners(std::vector<Observation>& observations,
                                            const std::vector<uint8_t>& descriptors,
                                            const std::vector<Eigen::Matrix3d>& sensor_subframe_R) const {
        if (eligible_stereo_pairs_.empty() || observations.empty() ||
            descriptors.size() < observations.size() * kRootSiftDim)
            return;
        for (const auto& obs : observations) {
            if (obs.stereo_partner >= 0)
                return;
        }
        const unsigned n_sensors = camera_.sensorCount();
        std::vector<std::vector<uint32_t>> sensor_obs_indices(n_sensors);
        std::vector<std::vector<uint8_t>> sensor_descs(n_sensors);
        for (size_t i = 0; i < observations.size(); ++i) {
            const unsigned s = observations[i].sensor;
            if (s >= n_sensors)
                continue;
            sensor_obs_indices[s].push_back(uint32_t(i));
            const uint8_t* row = descriptors.data() + i * kRootSiftDim;
            sensor_descs[s].insert(sensor_descs[s].end(), row, row + kRootSiftDim);
        }

        std::vector<DescriptorBatchItem> stereo_items;
        std::vector<DescriptorBatchPair> stereo_pairs;
        std::vector<std::pair<unsigned, unsigned>> stereo_sensors;
        std::vector<int> sensor_item_idx(n_sensors, -1);
        for (const auto& pc : eligible_stereo_pairs_) {
            if (pc.s1 >= n_sensors || pc.s2 >= n_sensors)
                continue;
            if (sensor_obs_indices[pc.s1].empty() || sensor_obs_indices[pc.s2].empty())
                continue;
            if (sensor_item_idx[pc.s1] < 0) {
                sensor_item_idx[pc.s1] = int(stereo_items.size());
                stereo_items.push_back({sensor_descs[pc.s1], uint32_t(sensor_obs_indices[pc.s1].size())});
            }
            if (sensor_item_idx[pc.s2] < 0) {
                sensor_item_idx[pc.s2] = int(stereo_items.size());
                stereo_items.push_back({sensor_descs[pc.s2], uint32_t(sensor_obs_indices[pc.s2].size())});
            }
            stereo_pairs.push_back({uint32_t(sensor_item_idx[pc.s1]), uint32_t(sensor_item_idx[pc.s2])});
            stereo_sensors.emplace_back(pc.s1, pc.s2);
        }
        if (stereo_pairs.empty())
            return;

        SiftMatchConfig scfg;
        scfg.max_ratio = 0.80f;
        scfg.max_distance = 0.72f;
        scfg.cross_check = true;
        scfg.min_num_matches = 4;
        const auto stereo_matches = matchSiftGpuBatch(stereo_items, stereo_pairs, scfg);
        const SE3 id_pose;
        for (size_t p = 0; p < stereo_matches.size(); ++p) {
            const auto [s1, s2] = stereo_sensors[p];
            const bool has_sub1 = s1 < sensor_subframe_R.size() && sensor_subframe_R[s1].allFinite();
            const bool has_sub2 = s2 < sensor_subframe_R.size() && sensor_subframe_R[s2].allFinite();
            for (const auto& [m1, m2] : stereo_matches[p]) {
                const uint32_t o1_idx = sensor_obs_indices[s1][size_t(m1)];
                const uint32_t o2_idx = sensor_obs_indices[s2][size_t(m2)];
                auto& o1 = observations[o1_idx];
                auto& o2 = observations[o2_idx];
                if (o1.stereo_partner >= 0 || o2.stereo_partner >= 0)
                    continue;
                const auto tri = triangulateRigObservations(
                    id_pose, o1.rig_origin, o1.rig_dir,
                    id_pose, o2.rig_origin, o2.rig_dir);
                if (!tri.valid)
                    continue;
                Eigen::Vector3d p_s1 = camera_.R_sr(s1) * tri.position + camera_.t_sr(s1);
                Eigen::Vector3d p_s2 = camera_.R_sr(s2) * tri.position + camera_.t_sr(s2);
                if (has_sub1)
                    p_s1 = sensor_subframe_R[s1] * p_s1;
                if (has_sub2)
                    p_s2 = sensor_subframe_R[s2] * p_s2;
                Eigen::Vector2d uv1, uv2;
                if (!camera_.projectSensor(s1, p_s1, uv1, true) ||
                    !camera_.projectSensor(s2, p_s2, uv2, true))
                    continue;
                if ((uv1 - o1.pixel).squaredNorm() <= 6.25 &&
                    (uv2 - o2.pixel).squaredNorm() <= 6.25) {
                    o1.stereo_partner = int32_t(o2_idx);
                    o2.stereo_partner = int32_t(o1_idx);
                }
            }
        }
    }

    bool SlamEngine::invokeNeuralPlaceSafe(const uint64_t frame_id,
                                           const core::Tensor* rgb,
                                           const uint8_t mono_camera_index,
                                           const bool need_depth,
                                           NeuralPriorOutput& out) const noexcept {
        if (!neural_place_image_fn_ && !neural_place_fn_)
            return false;
        try {
            if (neural_place_image_fn_) {
                if (!rgb || !rgb->is_valid())
                    return false;
                return neural_place_image_fn_(frame_id, *rgb, mono_camera_index, need_depth, out);
            }
            return neural_place_fn_(frame_id, need_depth, out);
        } catch (const std::exception& e) {
            LOG_WARN("Optional neural place prior failed on frame {}: {}", frame_id, e.what());
            return false;
        } catch (...) {
            LOG_WARN("Optional neural place prior failed with unknown exception on frame {}", frame_id);
            return false;
        }
    }

    void SlamEngine::recordWorkerException(std::exception_ptr ep, const std::string_view worker_name) noexcept {
        try {
            if (ep) {
                try {
                    std::rethrow_exception(ep);
                } catch (const std::exception& e) {
                    LOG_ERROR("SLAM {} worker failed with exception: {}", worker_name, e.what());
                } catch (...) {
                    LOG_ERROR("SLAM {} worker failed with unknown exception", worker_name);
                }
            }
        } catch (...) {
            // LFS-CENSUS-OK(empty-catch): noexcept error logging guard
        }
        {
            std::lock_guard lock(worker_error_mutex_);
            if (!worker_error_)
                worker_error_ = std::move(ep);
        }
        worker_failed_.store(true, std::memory_order_release);
        {
            std::lock_guard lock(map_queue_mutex_);
            mapper_stop_ = true;
            mapper_busy_ = false;
            mapper_pause_req_ = false;
            mapper_paused_ = true;
        }
        map_queue_cv_.notify_all();
        {
            std::lock_guard lock(loop_queue_mutex_);
            loop_stop_ = true;
            loop_busy_ = false;
            loop_pause_req_ = false;
            loop_paused_ = true;
        }
        loop_queue_cv_.notify_all();
    }

    void SlamEngine::rethrowWorkerErrorIfAny() {
        if (!worker_failed_.load(std::memory_order_acquire))
            return;
        std::exception_ptr ep;
        {
            std::lock_guard lock(worker_error_mutex_);
            ep = worker_error_;
        }
        if (ep)
            std::rethrow_exception(ep);
    }

    bool SlamEngine::isKeyframeInTrustedMetricComponentLocked(const Keyframe& kf) const {
        if (!isMetricMap())
            return false;
        const uint32_t root = (kf.spanning_root != 0) ? kf.spanning_root : kf.id;
        return !unscaled_submap_roots_.contains(root);
    }

    bool SlamEngine::areEndpointsTrustedMetricLocked(const uint32_t kf_a_id, const uint32_t kf_b_id) const {
        if (!isMetricMap())
            return false;
        const auto ka = map_.getKeyframe(kf_a_id);
        const auto kb = map_.getKeyframe(kf_b_id);
        if (!ka || !kb)
            return false;
        return isKeyframeInTrustedMetricComponentLocked(*ka) &&
               isKeyframeInTrustedMetricComponentLocked(*kb);
    }

    bool SlamEngine::areEndpointsRigidScaleLockedLocked(const uint32_t kf_a_id, const uint32_t kf_b_id) const {
        if (!isRigidScaleLockedMetricMap())
            return false;
        return areEndpointsTrustedMetricLocked(kf_a_id, kf_b_id);
    }

    void SlamEngine::drainMapping(const std::function<void()>& on_progress) {
        if (config_.deterministic_ordered_mapping)
            return;
        for (;;) {
            bool done = false;
            {
                std::unique_lock lock(map_queue_mutex_);
                done = map_queue_cv_.wait_for(lock, std::chrono::milliseconds(100), [&] {
                    return (map_queue_.empty() && !mapper_busy_) || mapper_stop_;
                });
            }
            if (done)
                break;
            if (on_progress)
                on_progress();
        }
    }

    void SlamEngine::stopWorkers() {
        {
            std::lock_guard lock(map_queue_mutex_);
            mapper_stop_ = true;
            mapper_pause_req_ = false;
        }
        map_queue_cv_.notify_all();
        if (mapper_thread_.joinable())
            mapper_thread_.join();

        {
            std::lock_guard lock(loop_queue_mutex_);
            loop_stop_ = true;
        }
        loop_queue_cv_.notify_all();
        if (loop_thread_.joinable())
            loop_thread_.join();
    }

    std::optional<Eigen::Matrix3d> SlamEngine::predictCurrentRotation(
        const double timestamp, const uint32_t clip_id, const FrameMotion& motion) const {
        if (status_ != TrackingStatus::Tracking || !has_prev_frame_)
            return std::nullopt;
        SE3 prev_pose_cw = prev_frame_.pose_cw;
        uint64_t cur_warp_epoch = 0;
        LiveViState live_vi;
        {
            std::lock_guard lock(map_.mutex);
            cur_warp_epoch = map_.warp_epoch;
            live_vi = live_vi_state_;
            if (!map_.trajectory.empty() && map_.trajectory.back().frame_id == prev_frame_.frame_id) {
                const SE3 resolved = map_.resolvePose(map_.trajectory.back());
                if (resolved.finite())
                    prev_pose_cw = resolved;
            }
        }
        if (!prev_pose_cw.finite())
            return std::nullopt;

        if (motion.rotation_enabled && prev_frame_.motion.rotation_enabled) {
            const bool use_vi = live_vi.valid && live_vi.clip_id == clip_id &&
                                motion.source && motion.source == live_vi.imu_src;
            const Eigen::Vector3d bg = use_vi ? live_vi.gyro_bias : Eigen::Vector3d::Zero();
            const double shift = use_vi ? live_vi.timeshift_s : 0.0;
            auto interval = integrateRelativeRotation(prev_frame_.motion, motion, bg, 2.5, shift);
            if (interval) {
                if (use_vi) {
                    const Eigen::Matrix3d R_delta =
                        live_vi.R_rig_imu * live_vi.imu_src->rig_from_imu.transpose();
                    interval->current_from_previous =
                        R_delta * interval->current_from_previous * R_delta.transpose();
                }
                const Eigen::Matrix3d R_pred = interval->current_from_previous * prev_pose_cw.R;
                if (R_pred.allFinite())
                    return R_pred;
            }
        }

        if (has_velocity_ && cur_warp_epoch == velocity_epoch_) {
            const double raw_dt = timestamp - prev_frame_.timestamp;
            const double dt_pred = (std::isfinite(raw_dt) && raw_dt > 1e-4 && raw_dt < 2.5)
                                       ? raw_dt
                                       : (last_velocity_dt_ * double(coasted_frames_ + 1));
            Eigen::Matrix<double, 6, 1> xi_step = velocity_twist_ * dt_pred;
            if (coasted_frames_ > 0) {
                const double rot_ang = xi_step.head<3>().norm();
                constexpr double kMaxCoastRotRad = 1.2;
                if (rot_ang > kMaxCoastRotRad)
                    xi_step.head<3>() *= (kMaxCoastRotRad / rot_ang);
            }
            const SE3 pred = expSE3(xi_step) * prev_pose_cw;
            if (pred.finite())
                return pred.R;
        }
        return prev_pose_cw.R;
    }

    uint64_t SlamEngine::mapWarpEpoch() const {
        std::lock_guard lock(map_.mutex);
        return map_.warp_epoch;
    }

    LiveMatchSnapshot SlamEngine::liveMatches() const {
        std::lock_guard lock(match_mutex_);
        return live_matches_;
    }

    std::vector<LoopReceipt> SlamEngine::loopReceipts() const {
        std::lock_guard lock(receipt_mutex_);
        return loop_receipts_;
    }

    void SlamEngine::pauseMapper() {
        if (config_.deterministic_ordered_mapping)
            return;
        std::unique_lock lock(map_queue_mutex_);
        ++mapper_pause_depth_;
        mapper_pause_req_ = true;
        map_queue_cv_.notify_all();
        map_queue_cv_.wait(lock, [&] { return mapper_paused_ || mapper_stop_ || !mapper_busy_; });
    }

    void SlamEngine::resumeMapper() {
        if (config_.deterministic_ordered_mapping)
            return;
        {
            std::lock_guard lock(map_queue_mutex_);
            if (mapper_pause_depth_ > 0)
                --mapper_pause_depth_;
            if (mapper_pause_depth_ == 0)
                mapper_pause_req_ = false;
        }
        map_queue_cv_.notify_all();
    }

    void SlamEngine::pauseLoopCloser() {
        if (config_.deterministic_ordered_mapping || !config_.enable_loop_closure)
            return;
        std::unique_lock lock(loop_queue_mutex_);
        ++loop_pause_depth_;
        loop_pause_req_ = true;
        loop_queue_cv_.notify_all();
        loop_queue_cv_.wait(lock, [&] { return loop_paused_ || loop_stop_ || !loop_busy_; });
    }

    void SlamEngine::resumeLoopCloser() {
        if (config_.deterministic_ordered_mapping || !config_.enable_loop_closure)
            return;
        {
            std::lock_guard lock(loop_queue_mutex_);
            if (loop_pause_depth_ > 0)
                --loop_pause_depth_;
            if (loop_pause_depth_ == 0)
                loop_pause_req_ = false;
        }
        loop_queue_cv_.notify_all();
    }

    void SlamEngine::pauseWorkers() {
        // Always pause loop closer before mapper to preserve lock/wait hierarchy
        // (applyLoopClosure on loop_thread_ pauses mapper, never vice versa).
        pauseLoopCloser();
        pauseMapper();
    }

    void SlamEngine::resumeWorkers() {
        resumeMapper();
        resumeLoopCloser();
    }

    void SlamEngine::buildLiveMatches(const FrameData& frame, const uint32_t ref_kf_id,
                                      const std::vector<std::pair<int, int>>* init_matches) {
        LiveMatchSnapshot snap;
        snap.ref_keyframe_id = ref_kf_id;
        snap.curr_timestamp = frame.timestamp;

        if (init_matches && initializer_.hasReference()) {
            const auto& ref = initializer_.referenceFrame();
            snap.ref_timestamp = ref.timestamp;
            snap.total_matches = init_matches->size();
            snap.inlier_matches = init_matches->size();
            snap.pairs.reserve(std::min<size_t>(init_matches->size(), 256));
            const size_t stride = std::max<size_t>(1, init_matches->size() / 200);
            for (size_t i = 0; i < init_matches->size(); i += stride) {
                const auto [i1, i2] = (*init_matches)[i];
                if (i1 < 0 || size_t(i1) >= ref.observations.size() || i2 < 0 || size_t(i2) >= frame.observations.size())
                    continue;
                const auto& o1 = ref.observations[i1];
                const auto& o2 = frame.observations[i2];
                snap.pairs.push_back({float(o1.pixel.x()), float(o1.pixel.y()),
                                      float(o2.pixel.x()), float(o2.pixel.y()),
                                      o2.sensor, true, 0.0f});
            }
        } else if (ref_kf_id != 0) {
            std::shared_ptr<Keyframe> ref_kf;
            std::unordered_map<uint32_t, Eigen::Vector2d> lm_to_ref_pixel;
            std::unordered_map<uint32_t, float> lm_depth;
            {
                std::lock_guard lock(map_.mutex);
                ref_kf = map_.getKeyframe(ref_kf_id);
                if (ref_kf) {
                    snap.ref_timestamp = ref_kf->timestamp;
                    for (size_t i = 0; i < ref_kf->landmark_ids.size(); ++i) {
                        const uint32_t lm_id = ref_kf->landmark_ids[i];
                        if (lm_id != 0)
                            lm_to_ref_pixel.emplace(lm_id, ref_kf->observations[i].pixel);
                    }
                    for (size_t i = 0; i < frame.landmark_ids.size(); ++i) {
                        const uint32_t lm_id = frame.landmark_ids[i];
                        if (lm_id != 0 && lm_to_ref_pixel.contains(lm_id)) {
                            if (auto lm = map_.getLandmark(lm_id)) {
                                lm_depth[lm_id] = float((frame.pose_cw * lm->position).norm());
                            }
                        }
                    }
                }
            }
            if (ref_kf) {
                for (size_t i = 0; i < frame.landmark_ids.size(); ++i) {
                    const uint32_t lm_id = frame.landmark_ids[i];
                    if (lm_id == 0)
                        continue;
                    const auto it = lm_to_ref_pixel.find(lm_id);
                    if (it == lm_to_ref_pixel.end())
                        continue;
                    const auto& pixel = it->second;
                    const auto& o2 = frame.observations[i];
                    const float d = lm_depth.contains(lm_id) ? lm_depth[lm_id] : 0.0f;
                    snap.pairs.push_back({float(pixel.x()), float(pixel.y()),
                                          float(o2.pixel.x()), float(o2.pixel.y()),
                                          o2.sensor, true, d});
                }
                snap.total_matches = snap.pairs.size();
                snap.inlier_matches = snap.pairs.size();
            }
        }

        std::lock_guard lock(match_mutex_);
        live_matches_ = std::move(snap);
    }

    TrackingMetrics SlamEngine::processFrame(FrameData& frame) {
        rethrowWorkerErrorIfAny();
        processed_frames_.fetch_add(1, std::memory_order_relaxed);
        if (tracking_start_time_ == Clock::time_point{}) {
            tracking_start_time_ = Clock::now();
            last_tracking_log_time_ = tracking_start_time_;
        }
        if (frame.motion.position_enu.has_value() ||
            (frame.motion.gps_track && !frame.motion.gps_track->samples.empty())) {
            has_any_gps_telemetry_.store(true, std::memory_order_release);
        }
        TrackingMetrics metrics;
        metrics.features = frame.observations.size();
        frame.landmark_ids.assign(frame.observations.size(), 0);
        frame.pose_valid = false;

        if (status_ == TrackingStatus::Initializing) {
            tracking_confident_.store(false, std::memory_order_release);
            if (camera_.isRig() && camera_.maxPairwiseBaseline() >= 0.10)
                populateStereoPartners(frame.observations, frame.descriptors, frame.sensor_subframe_R);
            const auto init = initializer_.tryInitialize(frame);
            metrics.init_status = init.status;
            metrics.init_sharp_promotions = init.sharp_promotions;
            if (!init.initialized) {
                metrics.status = TrackingStatus::Initializing;
                buildLiveMatches(frame, 0, &init.raw_matches);
                curr_frame_ = frame;
                return metrics;
            }

            // Build KF 1 (ref) and KF 2 (curr) and commit initial map.
            auto kf1 = std::make_shared<Keyframe>();
            kf1->frame_id = init.ref_frame.frame_id;
            kf1->clip_id = init.ref_frame.clip_id;
            kf1->mono_camera_index = init.ref_frame.mono_camera_index;
            kf1->timestamp = init.ref_frame.timestamp;
            kf1->source_local_timestamp = init.ref_frame.source_local_timestamp;
            kf1->source_pts = init.ref_frame.source_pts;
            kf1->video_stream_index = init.ref_frame.video_stream_index;
            kf1->source_video_path = init.ref_frame.source_video_path;
            kf1->source_image_path = init.ref_frame.source_image_path;
            kf1->source_mask_path = init.ref_frame.source_mask_path;
            kf1->display_rotation = init.ref_frame.display_rotation;
            kf1->source_image_width = init.ref_frame.source_image_width;
            kf1->source_image_height = init.ref_frame.source_image_height;
            kf1->sharpness = init.ref_frame.sharpness;
            kf1->pose_cw = SE3{};
            kf1->observations = init.ref_frame.observations;
            kf1->descriptors = init.ref_frame.descriptors;
            kf1->grids = init.ref_frame.grids;
            kf1->landmark_ids.assign(kf1->observations.size(), 0);
            kf1->motion = init.ref_frame.motion;
            kf1->sensor_subframe_R = init.ref_frame.sensor_subframe_R;
            kf1->place_sig = map_.place_db.computeSignature(kf1->descriptors, kf1->observations.size());
            if (neural_place_image_fn_ || neural_place_fn_) {
                NeuralPriorOutput prio;
                if (invokeNeuralPlaceSafe(kf1->frame_id, init.ref_frame.neural_rgb.get(), kf1->mono_camera_index,
                                          /*need_depth=*/!camera_.isRig(), prio))
                    applyNeuralPriorToKeyframe(*kf1, prio);
            }
            kf1->spanning_parent = 0;
            kf1->spanning_root = 1;

            auto kf2 = std::make_shared<Keyframe>();
            kf2->frame_id = frame.frame_id;
            kf2->clip_id = frame.clip_id;
            kf2->mono_camera_index = frame.mono_camera_index;
            kf2->timestamp = frame.timestamp;
            kf2->source_local_timestamp = frame.source_local_timestamp;
            kf2->source_pts = frame.source_pts;
            kf2->video_stream_index = frame.video_stream_index;
            kf2->source_video_path = frame.source_video_path;
            kf2->source_image_path = frame.source_image_path;
            kf2->source_mask_path = frame.source_mask_path;
            kf2->display_rotation = frame.display_rotation;
            kf2->source_image_width = frame.source_image_width;
            kf2->source_image_height = frame.source_image_height;
            kf2->sharpness = frame.sharpness;
            kf2->pose_cw = init.curr_pose_cw;
            kf2->observations = frame.observations;
            kf2->descriptors = frame.descriptors;
            kf2->grids = frame.grids;
            kf2->landmark_ids.assign(kf2->observations.size(), 0);
            kf2->motion = frame.motion;
            kf2->sensor_subframe_R = frame.sensor_subframe_R;
            kf2->place_sig = map_.place_db.computeSignature(kf2->descriptors, kf2->observations.size());
            if (neural_place_image_fn_ || neural_place_fn_) {
                NeuralPriorOutput prio;
                if (invokeNeuralPlaceSafe(kf2->frame_id, frame.neural_rgb.get(), kf2->mono_camera_index,
                                          /*need_depth=*/!camera_.isRig(), prio))
                    applyNeuralPriorToKeyframe(*kf2, prio);
            }
            kf2->spanning_parent = 1;
            kf2->spanning_root = 1;

            uint64_t init_warp_epoch = 0;
            {
                std::lock_guard lock(map_.mutex);
                map_.clear();
                auto added1 = map_.addKeyframe(kf1);
                auto added2 = map_.addKeyframe(kf2);
                added1->spanning_children.insert(added2->id);
                std::vector<std::shared_ptr<Landmark>> created_init_lms;
                created_init_lms.reserve(init.points.size());
                for (const auto& pt : init.points) {
                    const auto& color = added2->observations[pt.curr_obs_idx].color;
                    auto lm = map_.createLandmark(pt.world_pos, added2->id, color);
                    map_.addObservation(added1->id, pt.ref_obs_idx, lm->id);
                    map_.addObservation(added2->id, pt.curr_obs_idx, lm->id);
                    map_.recordProvenance(added1->id, pt.ref_obs_idx, added2->id, pt.curr_obs_idx,
                                          LinkOrigin::Sequential,
                                          added1->observations[pt.ref_obs_idx].sigma_px,
                                          added2->observations[pt.curr_obs_idx].sigma_px);
                    frame.landmark_ids[pt.curr_obs_idx] = lm->id;
                    created_init_lms.push_back(std::move(lm));
                }
                if (init.metric_scale) {
                    // Bind cross-sensor stereo partners in a second pass after all primary observations
                    // are placed so a partner index can never collide with a subsequent primary index.
                    for (size_t i = 0; i < init.points.size(); ++i) {
                        const auto& pt = init.points[i];
                        const auto& lm = created_init_lms[i];
                        if (pt.ref_partner_idx >= 0 &&
                            size_t(pt.ref_partner_idx) < added1->landmark_ids.size() &&
                            added1->landmark_ids[size_t(pt.ref_partner_idx)] == 0) {
                            const auto& op = added1->observations[size_t(pt.ref_partner_idx)];
                            Eigen::Vector2d uv;
                            if (camera_.projectRig(op.sensor, added1->pose_cw * lm->position, uv, true) &&
                                (uv - op.pixel).squaredNorm() <= 6.25) {
                                map_.addObservation(added1->id, uint32_t(pt.ref_partner_idx), lm->id);
                            }
                        }
                        if (pt.curr_partner_idx >= 0 &&
                            size_t(pt.curr_partner_idx) < added2->landmark_ids.size() &&
                            added2->landmark_ids[size_t(pt.curr_partner_idx)] == 0) {
                            const auto& op = added2->observations[size_t(pt.curr_partner_idx)];
                            Eigen::Vector2d uv;
                            if (camera_.projectRig(op.sensor, added2->pose_cw * lm->position, uv, true) &&
                                (uv - op.pixel).squaredNorm() <= 6.25) {
                                map_.addObservation(added2->id, uint32_t(pt.curr_partner_idx), lm->id);
                                if (size_t(pt.curr_partner_idx) < frame.landmark_ids.size())
                                    frame.landmark_ids[size_t(pt.curr_partner_idx)] = lm->id;
                            }
                        }
                    }
                }
                SE3 init_kf2_pose = added2->pose_cw;
                mono_metric_scale_initialized_.store(false, std::memory_order_release);
                if (!init.metric_scale && !camera_.isRig() && (added2->has_mono_depth || added1->has_mono_depth)) {
                    std::vector<double> ratios;
                    ratios.reserve(created_init_lms.size() * 2);
                    for (size_t i = 0; i < init.points.size(); ++i) {
                        const auto& pt = init.points[i];
                        const auto& lm = created_init_lms[i];
                        if (added2->has_mono_depth && pt.curr_obs_idx < added2->obs_mono_depth.size()) {
                            const float zm = added2->obs_mono_depth[pt.curr_obs_idx];
                            const double zc = (added2->pose_cw * lm->position).z();
                            if (zm > 0.20f && std::isfinite(zc) && zc > 1e-4)
                                ratios.push_back(zc / double(zm));
                        }
                        if (added1->has_mono_depth && pt.ref_obs_idx < added1->obs_mono_depth.size()) {
                            const float zm = added1->obs_mono_depth[pt.ref_obs_idx];
                            const double zc = (added1->pose_cw * lm->position).z();
                            if (zm > 0.20f && std::isfinite(zc) && zc > 1e-4)
                                ratios.push_back(zc / double(zm));
                        }
                    }
                    if (ratios.size() >= 12) {
                        const double s_med = medianOf(std::vector<double>(ratios));
                        std::vector<double> rel_devs;
                        rel_devs.reserve(ratios.size());
                        for (const double r : ratios)
                            rel_devs.push_back(std::abs(r - s_med) / std::max(s_med, 1e-6));
                        const double mad_rel = medianOf(std::move(rel_devs));
                        if (std::isfinite(s_med) && s_med > 1e-3 && s_med < 1e3) {
                            const double inv_s = 1.0 / s_med;
                            added2->pose_cw.t *= inv_s;
                            init_kf2_pose = added2->pose_cw;
                            for (auto& lm : created_init_lms)
                                lm->position *= inv_s;
                            added1->map_units_per_meter = added2->map_units_per_meter = 1.0;
                            mono_metric_scale_initialized_.store(true, std::memory_order_release);
                            LOG_INFO("Monocular map initialized at DA3 metric scale (s={:.3f}, mad={:.3f}, |t2|={:.3f}m, span={})",
                                     s_med, mad_rel, added2->pose_cw.center().norm(), init.frames_spanned);
                        }
                    }
                }
                for (const auto& lm : created_init_lms)
                    map_.updateLandmarkGeometry(*lm);
                if (init.metric_scale) {
                    triangulateKeyframeStereo(added1, nullptr);
                    triangulateKeyframeStereo(added2, &frame);
                }
                map_.updateCovisibility(added1->id);
                map_.updateCovisibility(added2->id);
                const TrackedPoseMeta meta1{added1->source_local_timestamp, added1->source_pts,
                                            added1->source_image_width, added1->source_image_height,
                                            added1->display_rotation, added1->sharpness,
                                            added1->source_image_path, added1->source_mask_path,
                                            added1->sensor_subframe_R};
                const TrackedPoseMeta meta2{added2->source_local_timestamp, added2->source_pts,
                                            added2->source_image_width, added2->source_image_height,
                                            added2->display_rotation, added2->sharpness,
                                            added2->source_image_path, added2->source_mask_path,
                                            added2->sensor_subframe_R};
                map_.recordTrackedPose(added1->frame_id, added1->timestamp, added1->id, added1->pose_cw, true,
                                       added1->clip_id, added1->mono_camera_index, &meta1);
                map_.recordTrackedPose(added2->frame_id, added2->timestamp, added2->id, added2->pose_cw, false,
                                       added2->clip_id, added2->mono_camera_index, &meta2);
                map_.bumpGeometryVersion();
                init_warp_epoch = map_.warp_epoch;
            }
            early_stereo_scale_confirmed_ = init.metric_scale;
            early_stereo_rescale_passes_ = 0;
            early_stereo_warned_ = false;
            if (init.metric_scale) {
                LOG_INFO("Wide-baseline rig initialized at metric stereo scale ({} pts, |t2|={:.3f}m)",
                         init.points.size(), init.curr_pose_cw.center().norm());
            }

            frame.pose_cw = kf2->pose_cw;
            frame.pose_valid = true;
            frame.ref_keyframe_id = kf2->id;
            status_ = TrackingStatus::Tracking;
            last_kf_id_ = kf2->id;
            last_kf_clip_id_ = kf2->clip_id;
            last_kf_time_ = kf2->timestamp;
            last_tracked_ref_kf_ = kf2->id;
            frames_since_kf_ = 0;
            kf_post_sift_inliers_ = 0;
            consecutive_lost_frames_ = 0;
            const double init_span = double(std::max(1, init.frames_spanned));
            const double raw_init_dt = kf2->timestamp - kf1->timestamp;
            const double init_dt = (std::isfinite(raw_init_dt) && raw_init_dt > 1e-4 && raw_init_dt < 10.0)
                                       ? raw_init_dt
                                       : (init_span / 30.0);
            const Eigen::Matrix<double, 6, 1> init_twist = logSE3(kf2->pose_cw) / init_dt;
            has_velocity_ = init_twist.allFinite();
            if (has_velocity_) {
                velocity_twist_ = init_twist;
                last_velocity_dt_ = std::clamp(init_dt / init_span, 1e-3, 1.0);
                velocity_epoch_ = init_warp_epoch;
                velocity_ba_epoch_ = 0;
            }
            prev_frame_ = frame;
            has_prev_frame_ = true;
            curr_frame_ = frame;
            tracking_confident_.store(true, std::memory_order_release);

            metrics.status = TrackingStatus::Tracking;
            metrics.pose_valid = true;
            metrics.inserted_keyframe = true;
            metrics.inserted_reference_timestamp = kf1->timestamp;
            metrics.ref_keyframe_id = kf2->id;
            metrics.pose_cw = frame.pose_cw;
            metrics.inliers = init.points.size();
            metrics.sensor_inliers.assign(std::max<size_t>(2, camera_.sensorCount()), 0);
            for (const auto& pt : init.points) {
                const unsigned s = camera_.isRig() ? unsigned(frame.observations[pt.curr_obs_idx].sensor) : 0u;
                if (s < metrics.sensor_inliers.size())
                    ++metrics.sensor_inliers[s];
            }
            buildLiveMatches(frame, kf1->id);
            return metrics;
        }

        // When K+1 takes the SIFT path, drain the tail of local BA after extraction.
        // KLT handles concurrent BA through its seed and commit epochs.
        if (camera_.isRig() && !config_.deterministic_ordered_mapping && !config_.allow_load_shedding &&
            status_ == TrackingStatus::Tracking && has_prev_frame_ && frames_since_kf_ == 0) {
            std::stop_callback wake_on_stop(stop_, [&] {
                std::lock_guard lock(map_queue_mutex_);
                map_queue_cv_.notify_all();
            });
            {
                std::unique_lock lock(map_queue_mutex_);
                map_queue_cv_.wait(lock, [&] {
                    return mapper_stop_ || stop_.stop_requested() ||
                           worker_failed_.load(std::memory_order_acquire) ||
                           (!mapper_pause_req_ && map_queue_.empty() && !mapper_busy_);
                });
            }
            rethrowWorkerErrorIfAny();
        }

        // Compute predicted pose & optional qualified IMU rotation prior.
        SE3 predicted_pose;
        std::optional<RotationPrior> rot_prior;
        uint64_t start_warp_epoch = 0;
        uint64_t start_ba_epoch = 0;
        CachedGpsAnchor gps_anchor;
        CachedGimbalAnchor gimbal_anchor;
        LiveViState live_vi;
        {
            std::lock_guard lock(map_.mutex);
            start_warp_epoch = map_.warp_epoch;
            start_ba_epoch = map_.local_ba_epoch;
            gps_anchor = live_gps_anchor_;
            gimbal_anchor = live_gimbal_anchor_;
            live_vi = live_vi_state_;
            if (status_ == TrackingStatus::Tracking && has_prev_frame_) {
                if (frames_since_kf_ == 0 && prev_frame_.ref_keyframe_id == last_kf_id_) {
                    if (const auto lkf = map_.getKeyframe(last_kf_id_);
                        lkf && lkf->landmark_ids.size() == prev_frame_.landmark_ids.size()) {
                        prev_frame_.pose_cw = lkf->pose_cw;
                        prev_frame_.landmark_ids = lkf->landmark_ids;
                    }
                }
                if (!map_.trajectory.empty() && map_.trajectory.back().frame_id == prev_frame_.frame_id) {
                    prev_frame_.pose_cw = map_.resolvePose(map_.trajectory.back());
                }
                if (start_warp_epoch != velocity_epoch_ || start_ba_epoch != velocity_ba_epoch_) {
                    const bool warp_changed = (start_warp_epoch != velocity_epoch_);
                    has_velocity_ = false;
                    if (warp_changed) {
                        recent_steps_.clear();
                        last_confirmed_.reset();
                    }
                    const size_t tn = map_.trajectory.size();
                    if (tn >= 2) {
                        const auto& rec_curr = map_.trajectory[tn - 1];
                        const auto& rec_prev = map_.trajectory[tn - 2];
                        if (!rec_curr.starts_segment && rec_curr.frame_id == rec_prev.frame_id + 1) {
                            const SE3 p_curr = map_.resolvePose(rec_curr);
                            const SE3 p_prev = map_.resolvePose(rec_prev);
                            if (p_curr.finite() && p_prev.finite()) {
                                const double dt_rec = rec_curr.timestamp - rec_prev.timestamp;
                                const double dt_use = (std::isfinite(dt_rec) && dt_rec > 1e-4 && dt_rec < 5.0)
                                                          ? dt_rec
                                                          : last_velocity_dt_;
                                const Eigen::Matrix<double, 6, 1> twist = logSE3(p_curr * p_prev.inverse()) / dt_use;
                                if (twist.allFinite()) {
                                    velocity_twist_ = twist;
                                    last_velocity_dt_ = dt_use;
                                    has_velocity_ = true;
                                }
                            }
                        }
                    }
                    velocity_epoch_ = start_warp_epoch;
                    velocity_ba_epoch_ = start_ba_epoch;
                }
            } else if (start_warp_epoch != velocity_epoch_ || start_ba_epoch != velocity_ba_epoch_) {
                if (start_warp_epoch != velocity_epoch_) {
                    has_velocity_ = false;
                    recent_steps_.clear();
                    last_confirmed_.reset();
                }
                velocity_epoch_ = start_warp_epoch;
                velocity_ba_epoch_ = start_ba_epoch;
            }
        }
        auto integrate_with_live_vi = [&](const FrameMotion& prev_m, const FrameMotion& curr_m,
                                          double max_dt) -> std::optional<RelativeRotationInterval> {
            const bool use_vi = live_vi.valid && live_vi.clip_id == frame.clip_id &&
                                curr_m.source && curr_m.source == live_vi.imu_src;
            const Eigen::Vector3d bg = use_vi ? live_vi.gyro_bias : Eigen::Vector3d::Zero();
            const double shift = use_vi ? live_vi.timeshift_s : 0.0;
            auto interval = integrateRelativeRotation(prev_m, curr_m, bg, max_dt, shift);
            if (interval && use_vi) {
                const Eigen::Matrix3d R_delta = live_vi.R_rig_imu * live_vi.imu_src->rig_from_imu.transpose();
                interval->current_from_previous =
                    R_delta * interval->current_from_previous * R_delta.transpose();
            }
            return interval;
        };
        if (status_ == TrackingStatus::Tracking && has_prev_frame_) {
            const SE3 prev_pose_cw = prev_frame_.pose_cw;
            if (has_velocity_) {
                const double raw_dt = frame.timestamp - prev_frame_.timestamp;
                const double dt_pred = (std::isfinite(raw_dt) && raw_dt > 1e-4 && raw_dt < 2.5)
                                           ? raw_dt
                                           : (last_velocity_dt_ * double(coasted_frames_ + 1));
                Eigen::Matrix<double, 6, 1> xi_step = velocity_twist_ * dt_pred;
                if (coasted_frames_ > 0) {
                    // Bound coasted rotational extrapolation while scaling both rotation and translation by dt.
                    const double rot_ang = xi_step.head<3>().norm();
                    constexpr double kMaxCoastRotRad = 1.2;
                    if (rot_ang > kMaxCoastRotRad)
                        xi_step.head<3>() *= (kMaxCoastRotRad / rot_ang);
                }
                predicted_pose = expSE3(xi_step) * prev_pose_cw;
                if (coasted_frames_ > 0 && prev_median_depth_ > 0.0) {
                    const Eigen::Vector3d c_prev = prev_pose_cw.center();
                    Eigen::Vector3d delta = predicted_pose.center() - c_prev;
                    if (delta.norm() > 1.5 * prev_median_depth_) {
                        delta = delta.normalized() * (1.5 * prev_median_depth_);
                        predicted_pose.t = -(predicted_pose.R * (c_prev + delta));
                    }
                }
            } else {
                predicted_pose = prev_pose_cw;
            }

            if (frame.motion.rotation_enabled && prev_frame_.motion.rotation_enabled) {
                const auto interval = integrate_with_live_vi(prev_frame_.motion, frame.motion, 2.5);
                if (interval) {
                    const Eigen::Matrix3d R_prior = interval->current_from_previous * prev_pose_cw.R;
                    const Eigen::Vector3d C_pred = predicted_pose.center();
                    predicted_pose.R = R_prior;
                    predicted_pose.t = -(R_prior * C_pred);
                    const double min_sigma =
                        (frame.motion.source && frame.motion.source->has_calibrated_accel) ? 0.015 : 0.004;
                    const double sigma = std::max(min_sigma, interval->sigma_rad);
                    rot_prior = RotationPrior{R_prior, 1.0 / (sigma * sigma)};
                    frame.motion.tracking_rotation_prior = true;
                    metrics.imu_prior_used = true;
                }
            }
        }

        std::optional<PositionPrior> pos_prior;
        std::optional<Eigen::Vector3d> gps_center;
        if (gps_anchor.valid) {
            if (const auto frame_enu = framePositionEnu(frame.motion, gps_anchor.timeOffsetFor(frame.clip_id, frame.motion))) {
                gps_center = gps_anchor.mapCenter(*frame_enu);
                const double sigma_map = gps_anchor.scale * effectiveGpsSigmaM(2.0, gps_anchor.median_err_m, 1.5);
                pos_prior = PositionPrior{*gps_center, 1.0 / std::max(1e-8, sigma_map * sigma_map), 2.5};
            }
        }

        auto make_gps_gimbal_seed = [&](const Eigen::Matrix3d& fallback_R) -> SE3 {
            Eigen::Matrix3d R_seed = fallback_R;
            if (gimbal_anchor.valid && frame.motion.attitude_is_gimbal && frame.motion.world_from_camera_attitude) {
                R_seed = gimbal_anchor.priorRcw(*frame.motion.world_from_camera_attitude);
            } else if (rot_prior && rot_prior->R_cw_prior.allFinite()) {
                R_seed = rot_prior->R_cw_prior;
            }
            const Eigen::Vector3d c = gps_center ? *gps_center : predicted_pose.center();
            return SE3(R_seed, -(R_seed * c));
        };

        if (status_ == TrackingStatus::Tracking && gps_center && has_prev_frame_) {
            const Eigen::Vector3d c_pred = predicted_pose.center();
            const double pred_err_m = (c_pred - *gps_center).norm() / std::max(1e-8, gps_anchor.scale);
            const double pred_gate_m = gps_anchor.uses_gps_track
                                           ? std::max(5.0, 3.0 * gps_anchor.median_err_m)
                                           : 3.0;
            if (pred_err_m > pred_gate_m) {
                Eigen::Vector3d c_guided = *gps_center;
                if (const auto prev_enu =
                        framePositionEnu(prev_frame_.motion, gps_anchor.timeOffsetFor(prev_frame_.clip_id, prev_frame_.motion))) {
                    const Eigen::Vector3d prev_gps = gps_anchor.mapCenter(*prev_enu);
                    const Eigen::Vector3d c_step = prev_frame_.pose_cw.center() + (*gps_center - prev_gps);
                    if ((c_step - *gps_center).norm() / std::max(1e-8, gps_anchor.scale) < pred_gate_m + 0.5)
                        c_guided = c_step;
                }
                predicted_pose.t = -(predicted_pose.R * c_guided);
            }
        }

        bool ok = false;
        bool gps_reseeded = false;
        const uint32_t prior_coasted_frames = coasted_frames_;
        bool recovering = reloc_probation_ != 0 || prior_coasted_frames != 0 ||
                          status_ != TrackingStatus::Tracking;
        if (status_ == TrackingStatus::Tracking) {
            const auto t0 = Clock::now();
            ok = trackFromPrevious(frame, predicted_pose, rot_prior, metrics, pos_prior);
            metrics.motion_track_ms = elapsedMs(t0);
            if (ok) {
                ok = trackLocalMap(frame, rot_prior, metrics, pos_prior, false);
                // Guard against a partial/false constant-velocity local minimum when support collapses
                // sharply compared to the previous frame: verify with full GPU descriptor matching!
                size_t prev_inliers = 0;
                for (const uint32_t lm_id : prev_frame_.landmark_ids)
                    if (lm_id != 0)
                        ++prev_inliers;
                if (ok && prev_inliers >= 80 && metrics.inliers < 35) {
                    recovering = true;
                    FrameData gpu_frame = frame;
                    std::fill(gpu_frame.landmark_ids.begin(), gpu_frame.landmark_ids.end(), 0);
                    TrackingMetrics gpu_metrics = metrics;
                    if (trackFromPreviousGpu(gpu_frame, rot_prior, gpu_metrics, pos_prior) &&
                        trackLocalMap(gpu_frame, rot_prior, gpu_metrics, pos_prior, false) &&
                        gpu_metrics.inliers > metrics.inliers + 10) {
                        frame.pose_cw = gpu_frame.pose_cw;
                        frame.pose_valid = gpu_frame.pose_valid;
                        frame.landmark_ids = std::move(gpu_frame.landmark_ids);
                        metrics = gpu_metrics;
                    }
                }
            }
            if (!ok) {
                recovering = true;
                ok = trackFromPreviousGpu(frame, rot_prior, metrics, pos_prior);
                if (!ok) {
                    ok = trackFromReferenceGpu(frame, rot_prior, metrics, pos_prior);
                }
                if (!ok && !config_.deterministic_ordered_mapping) {
                    // When fast tracking outruns async triangulation across a doorway or fast turn,
                    // drain pending keyframe triangulation once before declaring Lost.
                    bool mapper_pending = false;
                    {
                        std::lock_guard lock(map_queue_mutex_);
                        mapper_pending = !map_queue_.empty() || mapper_busy_;
                    }
                    if (mapper_pending) {
                        {
                            std::unique_lock lock(map_queue_mutex_);
                            map_queue_cv_.wait(lock, [&] {
                                return mapper_stop_ || stop_.stop_requested() ||
                                       (map_queue_.empty() && !mapper_busy_);
                            });
                        }
                        if (!stop_.stop_requested()) {
                            std::fill(frame.landmark_ids.begin(), frame.landmark_ids.end(), 0);
                            ok = trackFromReferenceGpu(frame, rot_prior, metrics, pos_prior);
                        }
                    }
                }
                if (ok) {
                    ok = trackLocalMap(frame, rot_prior, metrics, pos_prior, false);
                }
                // Last-resort fast local recovery against the pooled recent keyframes before coasting/Loss
                // (crucial on fast-moving rolling-shutter captures where single-KF matching thins out).
                if (!ok && has_prev_frame_ && (reloc_probation_ == 0 || rot_prior.has_value())) {
                    FrameData rec_frame = frame;
                    std::fill(rec_frame.landmark_ids.begin(), rec_frame.landmark_ids.end(), 0);
                    TrackingMetrics rec_metrics = metrics;
                    bool matched_recent = false;
                    uint32_t rec_matched_kf = 0;
                    if (relocalize(rec_frame, rec_metrics, &matched_recent, &rec_matched_kf) && matched_recent &&
                        trackLocalMap(rec_frame, rot_prior, rec_metrics, pos_prior, false) &&
                        rec_metrics.inliers >= 12 && rec_metrics.rmse_px < 3.2) {
                        bool imu_ok = true;
                        if (reloc_probation_ > 0 && rot_prior) {
                            const double dev_deg =
                                Eigen::AngleAxisd(rec_frame.pose_cw.R * rot_prior->R_cw_prior.transpose()).angle() *
                                kRadToDeg;
                            imu_ok = (dev_deg <= 4.5);
                        }
                        if (imu_ok) {
                            frame.pose_cw = rec_frame.pose_cw;
                            frame.pose_valid = true;
                            frame.landmark_ids = std::move(rec_frame.landmark_ids);
                            if (rec_matched_kf != 0)
                                last_tracked_ref_kf_ = rec_matched_kf;
                            metrics = rec_metrics;
                            ok = true;
                        }
                    }
                }
            }
            // Reject implausible translation/rotation spikes on weak tracking without vetoing real fast
            // turns (subsampled image sequences can move 40-70 deg/frame with high geometric support).
            const bool strong_visual_lock = metrics.inliers >= 45 && metrics.rmse_px < 2.2;
            if (ok && has_prev_frame_ && !strong_visual_lock &&
                !stepIsPlausible(frame.pose_cw, predicted_pose, rot_prior.has_value())) {
                FrameData seeded = frame;
                std::fill(seeded.landmark_ids.begin(), seeded.landmark_ids.end(), 0);
                seeded.pose_cw = predicted_pose;
                seeded.pose_valid = true;
                TrackingMetrics sm = metrics;
                ok = trackLocalMap(seeded, rot_prior, sm, pos_prior, false) &&
                     stepIsPlausible(seeded.pose_cw, predicted_pose, rot_prior.has_value());
                if (ok) {
                    frame.pose_cw = seeded.pose_cw;
                    frame.pose_valid = true;
                    frame.landmark_ids = std::move(seeded.landmark_ids);
                    metrics = sm;
                }
            }
            // Probation after relocalization: require consecutive confirmed frames before allowing
            // KF insertion, but clear probation immediately once a follow-up frame confirms with
            // strong visual or IMU-verified support so fast-motion sequences don't roll back.
            if (reloc_probation_ > 0) {
                bool imu_rot_verified = false;
                if (ok && frame.pose_valid && rot_prior) {
                    const double dev_deg =
                        Eigen::AngleAxisd(frame.pose_cw.R * rot_prior->R_cw_prior.transpose()).angle() * kRadToDeg;
                    imu_rot_verified = (dev_deg <= 5.0);
                }
                const size_t min_prob_inliers =
                    imu_rot_verified ? 12 : (frame.observations.size() < 420 ? 16 : 22);
                const bool prob_strong = metrics.inliers >= 40 && metrics.rmse_px < 2.3;
                const bool plausible = !has_prev_frame_ ||
                                       stepIsPlausible(frame.pose_cw, predicted_pose, rot_prior.has_value());
                if (ok && metrics.inliers >= min_prob_inliers && (prob_strong || plausible)) {
                    if ((metrics.inliers >= 35 && metrics.rmse_px < 2.1 && plausible) ||
                        (imu_rot_verified && metrics.inliers >= 24 && metrics.rmse_px < 2.4 && plausible))
                        reloc_probation_ = 0;
                    else
                        --reloc_probation_;
                    if (reloc_probation_ == 0)
                        probation_from_clip_reloc_ = false;
                } else if (rot_prior && coasted_frames_ < 2 && has_prev_frame_) {
                    // Allow up to 2 weak/blurred coasted frames during IMU-assisted relocalization
                    // probation, keeping trajectory provisional until a sharp frame confirms.
                    ++coasted_frames_;
                    tracking_confident_.store(false, std::memory_order_release);
                    metrics.status = TrackingStatus::Tracking;
                    metrics.pose_valid = false;
                    curr_frame_ = frame;
                    return metrics;
                } else {
                    {
                        std::lock_guard lock(map_.mutex);
                        if (probation_traj_begin_ <= map_.trajectory.size()) {
                            map_.truncateTrajectory(probation_traj_begin_);
                        }
                    }
                    LOG_INFO("Relocalization probation failed at frame {} (inliers={}); rolling back trajectory",
                             frame.frame_id, metrics.inliers);
                    if (probation_from_clip_reloc_)
                        clip_reloc_active_ = true;
                    reloc_probation_ = 0;
                    probation_from_clip_reloc_ = false;
                    pending_reloc_bridge_ = {};
                    has_prev_frame_ = false;
                    has_velocity_ = false;
                    ok = false;
                }
            }
            if (gps_center) {
                const double vis_err_m =
                    (ok && frame.pose_valid)
                        ? (frame.pose_cw.center() - *gps_center).norm() / std::max(1e-8, gps_anchor.scale)
                        : 0.0;
                const double runaway_gate_m = gps_anchor.uses_gps_track
                                                  ? std::max(12.0, 5.0 * gps_anchor.median_err_m)
                                                  : 6.0;
                const bool runaway = ok && frame.pose_valid && vis_err_m > runaway_gate_m;
                if (runaway || !ok) {
                    if (runaway) {
                        LOG_WARN("GPS runaway guard: frame {} visual center {:.1f}m from GPS; reseeding from GPS+gimbal",
                                 frame.frame_id, vis_err_m);
                    }
                    FrameData seeded = frame;
                    std::fill(seeded.landmark_ids.begin(), seeded.landmark_ids.end(), 0);
                    seeded.pose_cw = make_gps_gimbal_seed(predicted_pose.R);
                    seeded.pose_valid = true;
                    TrackingMetrics seeded_metrics = metrics;
                    if (trackLocalMap(seeded, rot_prior, seeded_metrics, pos_prior, /*wide_gps_search=*/true)) {
                        const double seeded_err =
                            (seeded.pose_cw.center() - *gps_center).norm() / std::max(1e-8, gps_anchor.scale);
                        if (seeded_err <= runaway_gate_m + 2.0) {
                            frame.pose_cw = seeded.pose_cw;
                            frame.pose_valid = true;
                            frame.landmark_ids = std::move(seeded.landmark_ids);
                            metrics = seeded_metrics;
                            ok = true;
                            gps_reseeded = true;
                        } else if (!gps_anchor.uses_gps_track || !runaway || vis_err_m > 2.0 * runaway_gate_m) {
                            ok = false;
                        }
                    } else if (runaway && (!gps_anchor.uses_gps_track || vis_err_m > 2.0 * runaway_gate_m)) {
                        ok = false;
                    }
                }
            }
            const int max_coast_frames = frame.motion.rotation_enabled ? 6 : 3;
            if (!ok && coasted_frames_ < max_coast_frames && has_prev_frame_ && reloc_probation_ == 0) {
                // Skip isolated blurred/whip-pan frames without emitting a spike or corrupting velocity.
                ++coasted_frames_;
                metrics.status = TrackingStatus::Tracking;
                metrics.pose_valid = false;
                curr_frame_ = frame;
                return metrics;
            }
            if (!ok) {
                coasted_frames_ = 0;
                if (last_kf_id_ != 0)
                    last_kf_before_loss_ = last_kf_id_;
                status_ = TrackingStatus::Lost;
                has_velocity_ = false;
                consecutive_lost_frames_ = 1;
            } else {
                coasted_frames_ = 0;
            }
        } else {
            // Lost -> fast relocalization (GPS+gimbal direct local map first if available, else PlaceDB!)
            const auto t0 = Clock::now();
            bool reloc_matched_recent = true;
            if (gps_center) {
                frame.pose_cw = make_gps_gimbal_seed(Eigen::Matrix3d::Identity());
                frame.pose_valid = true;
                std::fill(frame.landmark_ids.begin(), frame.landmark_ids.end(), 0);
                if (trackLocalMap(frame, rot_prior, metrics, pos_prior, /*wide_gps_search=*/true)) {
                    const double err_m =
                        (frame.pose_cw.center() - *gps_center).norm() / std::max(1e-8, gps_anchor.scale);
                    if (err_m <= 8.0 && metrics.inliers >= 12) {
                        ok = true;
                        gps_reseeded = true;
                    }
                }
            }
            uint32_t reloc_matched_kf = 0;
            if (!ok) {
                ok = relocalize(frame, metrics, &reloc_matched_recent, &reloc_matched_kf);
                metrics.relocalization_ms = elapsedMs(t0);
                if (ok) {
                    const bool low_texture = frame.observations.size() < 420;
                    ok = trackLocalMap(frame, std::nullopt, metrics, pos_prior, false) &&
                         ((metrics.inliers >= 40 && metrics.rmse_px < 3.2) ||
                          (metrics.inliers >= 18 && metrics.rmse_px < 2.2) ||
                          (low_texture && metrics.inliers >= 10 && metrics.rmse_px < 1.85));
                    const double reloc_gps_gate_m = gps_anchor.uses_gps_track
                                                        ? std::max(12.0, 5.0 * gps_anchor.median_err_m)
                                                        : 10.0;
                    if (ok && gps_center &&
                        (frame.pose_cw.center() - *gps_center).norm() / std::max(1e-8, gps_anchor.scale) >
                            reloc_gps_gate_m) {
                        ok = false;
                    }
                    // Require spatial spread on relocalization inliers so repetitive local patches
                    // (brick, wood grain, tile) cannot trigger a false teleport pose.
                    if (ok) {
                        double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0;
                        size_t cnt = 0;
                        for (size_t i = 0; i < frame.landmark_ids.size(); ++i) {
                            if (frame.landmark_ids[i] == 0)
                                continue;
                            const auto& p = frame.observations[i].pixel;
                            sx += p.x();
                            sy += p.y();
                            sxx += p.x() * p.x();
                            syy += p.y() * p.y();
                            ++cnt;
                        }
                        const double spread =
                            cnt > 0
                                ? (std::sqrt(std::max(0.0, sxx / double(cnt) - (sx / double(cnt)) * (sx / double(cnt)))) +
                                   std::sqrt(std::max(0.0, syy / double(cnt) - (sy / double(cnt)) * (sy / double(cnt)))))
                                : 0.0;
                        const double res_scale = spreadScale(camera_, camera_.primarySensor(frame.mono_camera_index));
                        if (spread < 80.0 * res_scale && metrics.inliers < 45)
                            ok = false;
                    }
                    if (ok && reloc_matched_recent && last_confirmed_ && frame.motion.rotation_enabled &&
                        last_confirmed_->motion.rotation_enabled) {
                        if (const auto gap = integrate_with_live_vi(last_confirmed_->motion, frame.motion, 60.0)) {
                            const Eigen::Matrix3d R_expected =
                                gap->current_from_previous * last_confirmed_->pose_cw.R;
                            const double dev_deg =
                                Eigen::AngleAxisd(frame.pose_cw.R * R_expected.transpose()).angle() * kRadToDeg;
                            if (dev_deg > std::max(10.0, 4.0 * gap->sigma_rad * kRadToDeg))
                                ok = false;
                        }
                    }
                }
            }
            if (ok) {
                submap_initializer_.reset();
                if (reloc_matched_kf != 0)
                    last_tracked_ref_kf_ = reloc_matched_kf;
                const bool was_clip_reloc = clip_reloc_active_;
                clip_reloc_active_ = false;
                status_ = TrackingStatus::Tracking;
                metrics.relocalized = true;
                consecutive_lost_frames_ = 0;
                has_velocity_ = false;
                coasted_frames_ = 0;
                if (!gps_reseeded) {
                    std::lock_guard lock(map_.mutex);
                    probation_traj_begin_ = map_.trajectory.size();
                    reloc_probation_ = was_clip_reloc ? 2 : 3;
                    probation_from_clip_reloc_ = was_clip_reloc;
                } else {
                    probation_from_clip_reloc_ = false;
                }
                if (!was_clip_reloc && !reloc_matched_recent && last_kf_before_loss_ != 0 &&
                    last_tracked_ref_kf_ != 0 && last_kf_before_loss_ != last_tracked_ref_kf_) {
                    pending_reloc_bridge_ = {0, last_kf_before_loss_, last_tracked_ref_kf_};
                } else {
                    pending_reloc_bridge_ = {};
                }
            } else {
                ++consecutive_lost_frames_;
                // Only reset a truly stuck immature initialization during the first clip,
                // never when relocalizing a subsequent clip onto an existing map.
                size_t kf_count = 0;
                {
                    std::lock_guard lock(map_.mutex);
                    kf_count = map_.numKeyframes();
                }
                if (clip_started_empty_map_ && !clip_reloc_active_ && consecutive_lost_frames_ >= 15 &&
                    !config_.deterministic_ordered_mapping) {
                    drainMapping();
                    std::lock_guard lock(map_.mutex);
                    kf_count = map_.numKeyframes();
                }
                if (clip_started_empty_map_ && !clip_reloc_active_ && kf_count <= 14 && consecutive_lost_frames_ >= 15) {
                    pauseWorkers();
                    {
                        std::lock_guard lock(map_.mutex);
                        map_.clear();
                        atlas_submap_roots_.clear();
                        unscaled_submap_roots_.clear();
                    }
                    resumeWorkers();
                    tracking_confident_.store(false, std::memory_order_release);
                    initializer_.reset();
                    submap_initializer_.reset();
                    mono_metric_scale_initialized_.store(false, std::memory_order_release);
                    status_ = TrackingStatus::Initializing;
                    has_prev_frame_ = false;
                    has_velocity_ = false;
                    velocity_epoch_ = 0;
                    velocity_ba_epoch_ = 0;
                    last_kf_id_ = 0;
                    frames_since_kf_ = 0;
                    consecutive_lost_frames_ = 0;
                    curr_frame_ = frame;
                    metrics.status = TrackingStatus::Initializing;
                    return metrics;
                }
                // Atlas / multi-submap recovery: after prolonged tracking loss on an established
                // map (when the camera has moved out of view of existing keyframes), keep the old
                // map intact for PlaceDB loop merging while initializing a new submap component
                // so tracking never stays permanently dead for the rest of the sequence.
                if (!clip_reloc_active_ && kf_count > 14 && consecutive_lost_frames_ >= 16) {
                    if (camera_.isRig() && camera_.maxPairwiseBaseline() >= 0.10)
                        populateStereoPartners(frame.observations, frame.descriptors, frame.sensor_subframe_R);
                    const auto sub_init = submap_initializer_.tryInitialize(frame);
                    if (sub_init.initialized) {
                        SE3 T_root_cw{};
                        {
                            std::lock_guard lock(map_.mutex);
                            if (const auto prev_kf = map_.getKeyframe(last_kf_before_loss_))
                                T_root_cw = prev_kf->pose_cw;
                        }
                        double scale_mult =
                            (std::isfinite(prev_median_depth_) && prev_median_depth_ > 0.05 && prev_median_depth_ < 500.0 &&
                             !sub_init.metric_scale)
                                ? prev_median_depth_
                                : 1.0;
                        SE3 T_rel_21 = sub_init.curr_pose_cw;
                        T_rel_21.t *= scale_mult;
                        SE3 T_kf2_cw = T_rel_21 * T_root_cw;
                        const SE3 T_root_wc = T_root_cw.inverse();

                        auto kf1 = std::make_shared<Keyframe>();
                        kf1->frame_id = sub_init.ref_frame.frame_id;
                        kf1->clip_id = sub_init.ref_frame.clip_id;
                        kf1->mono_camera_index = sub_init.ref_frame.mono_camera_index;
                        kf1->timestamp = sub_init.ref_frame.timestamp;
                        kf1->source_local_timestamp = sub_init.ref_frame.source_local_timestamp;
                        kf1->source_pts = sub_init.ref_frame.source_pts;
                        kf1->video_stream_index = sub_init.ref_frame.video_stream_index;
                        kf1->source_video_path = sub_init.ref_frame.source_video_path;
                        kf1->source_image_path = sub_init.ref_frame.source_image_path;
                        kf1->source_mask_path = sub_init.ref_frame.source_mask_path;
                        kf1->display_rotation = sub_init.ref_frame.display_rotation;
                        kf1->source_image_width = sub_init.ref_frame.source_image_width;
                        kf1->source_image_height = sub_init.ref_frame.source_image_height;
                        kf1->sharpness = sub_init.ref_frame.sharpness;
                        kf1->pose_cw = T_root_cw;
                        kf1->observations = sub_init.ref_frame.observations;
                        kf1->descriptors = sub_init.ref_frame.descriptors;
                        kf1->grids = sub_init.ref_frame.grids;
                        kf1->landmark_ids.assign(kf1->observations.size(), 0);
                        kf1->motion = sub_init.ref_frame.motion;
                        kf1->place_sig = map_.place_db.computeSignature(kf1->descriptors, kf1->observations.size());
                        if (neural_place_image_fn_ || neural_place_fn_) {
                            NeuralPriorOutput prio;
                            if (invokeNeuralPlaceSafe(kf1->frame_id, sub_init.ref_frame.neural_rgb.get(),
                                                      kf1->mono_camera_index,
                                                      /*need_depth=*/!camera_.isRig(), prio))
                                applyNeuralPriorToKeyframe(*kf1, prio);
                        }
                        kf1->spanning_parent = 0;

                        auto kf2 = std::make_shared<Keyframe>();
                        kf2->frame_id = frame.frame_id;
                        kf2->clip_id = frame.clip_id;
                        kf2->mono_camera_index = frame.mono_camera_index;
                        kf2->timestamp = frame.timestamp;
                        kf2->source_local_timestamp = frame.source_local_timestamp;
                        kf2->source_pts = frame.source_pts;
                        kf2->video_stream_index = frame.video_stream_index;
                        kf2->source_video_path = frame.source_video_path;
                        kf2->source_image_path = frame.source_image_path;
                        kf2->source_mask_path = frame.source_mask_path;
                        kf2->display_rotation = frame.display_rotation;
                        kf2->source_image_width = frame.source_image_width;
                        kf2->source_image_height = frame.source_image_height;
                        kf2->sharpness = frame.sharpness;
                        kf2->pose_cw = T_kf2_cw;
                        kf2->observations = frame.observations;
                        kf2->descriptors = frame.descriptors;
                        kf2->grids = frame.grids;
                        kf2->landmark_ids.assign(kf2->observations.size(), 0);
                        kf2->motion = frame.motion;
                        kf2->place_sig = map_.place_db.computeSignature(kf2->descriptors, kf2->observations.size());
                        if (neural_place_image_fn_ || neural_place_fn_) {
                            NeuralPriorOutput prio;
                            if (invokeNeuralPlaceSafe(kf2->frame_id, frame.neural_rgb.get(), kf2->mono_camera_index,
                                                      /*need_depth=*/!camera_.isRig(), prio))
                                applyNeuralPriorToKeyframe(*kf2, prio);
                        }
                        if (!sub_init.metric_scale && !camera_.isRig() &&
                            mono_metric_scale_initialized_.load(std::memory_order_acquire) &&
                            (kf2->has_mono_depth || kf1->has_mono_depth)) {
                            std::vector<double> ratios;
                            ratios.reserve(sub_init.points.size() * 2);
                            for (const auto& pt : sub_init.points) {
                                if (kf2->has_mono_depth && pt.curr_obs_idx < kf2->obs_mono_depth.size()) {
                                    const float zm = kf2->obs_mono_depth[pt.curr_obs_idx];
                                    const double zc = (sub_init.curr_pose_cw * pt.world_pos).z();
                                    if (zm > 0.20f && std::isfinite(zc) && zc > 1e-4)
                                        ratios.push_back(double(zm) / zc);
                                }
                                if (kf1->has_mono_depth && pt.ref_obs_idx < kf1->obs_mono_depth.size()) {
                                    const float zm = kf1->obs_mono_depth[pt.ref_obs_idx];
                                    const double zc = pt.world_pos.z();
                                    if (zm > 0.20f && std::isfinite(zc) && zc > 1e-4)
                                        ratios.push_back(double(zm) / zc);
                                }
                            }
                            if (ratios.size() >= 12) {
                                const double sm = medianOf(std::move(ratios));
                                if (std::isfinite(sm) && sm > 1e-3 && sm < 1e3) {
                                    scale_mult = sm;
                                    kf1->map_units_per_meter = kf2->map_units_per_meter = 1.0;
                                    T_rel_21 = sub_init.curr_pose_cw;
                                    T_rel_21.t *= scale_mult;
                                    T_kf2_cw = T_rel_21 * T_root_cw;
                                    kf2->pose_cw = T_kf2_cw;
                                }
                            }
                        }

                        uint32_t new_kf1_id = 0;
                        uint32_t new_kf2_id = 0;
                        {
                            std::lock_guard lock(map_.mutex);
                            auto added1 = map_.addKeyframe(kf1);
                            auto added2 = map_.addKeyframe(kf2);
                            new_kf1_id = added1->id;
                            new_kf2_id = added2->id;
                            added1->spanning_parent = 0;
                            added1->spanning_root = new_kf1_id;
                            added2->spanning_parent = new_kf1_id;
                            added2->spanning_root = new_kf1_id;
                            added1->spanning_children.insert(new_kf2_id);

                            std::vector<std::shared_ptr<Landmark>> sub_lms;
                            sub_lms.reserve(sub_init.points.size());
                            for (const auto& pt : sub_init.points) {
                                const auto& color = added2->observations[pt.curr_obs_idx].color;
                                const Eigen::Vector3d p_world = T_root_wc * (pt.world_pos * scale_mult);
                                auto lm = map_.createLandmark(p_world, new_kf2_id, color);
                                map_.addObservation(new_kf1_id, pt.ref_obs_idx, lm->id);
                                map_.addObservation(new_kf2_id, pt.curr_obs_idx, lm->id);
                                map_.recordProvenance(new_kf1_id, pt.ref_obs_idx, new_kf2_id, pt.curr_obs_idx,
                                                      LinkOrigin::Sequential,
                                                      added1->observations[pt.ref_obs_idx].sigma_px,
                                                      added2->observations[pt.curr_obs_idx].sigma_px);
                                frame.landmark_ids[pt.curr_obs_idx] = lm->id;
                                sub_lms.push_back(std::move(lm));
                            }
                            for (const auto& lm : sub_lms)
                                map_.updateLandmarkGeometry(*lm);
                            map_.updateCovisibility(new_kf1_id);
                            map_.updateCovisibility(new_kf2_id);
                            const TrackedPoseMeta meta1{added1->source_local_timestamp, added1->source_pts,
                                                        added1->source_image_width, added1->source_image_height,
                                                        added1->display_rotation, added1->sharpness,
                                                        added1->source_image_path, added1->source_mask_path};
                            const TrackedPoseMeta meta2{added2->source_local_timestamp, added2->source_pts,
                                                        added2->source_image_width, added2->source_image_height,
                                                        added2->display_rotation, added2->sharpness,
                                                        added2->source_image_path, added2->source_mask_path};
                            map_.recordTrackedPose(added1->frame_id, added1->timestamp, added1->id, added1->pose_cw, true,
                                                   added1->clip_id, added1->mono_camera_index, &meta1);
                            map_.recordTrackedPose(added2->frame_id, added2->timestamp, added2->id, added2->pose_cw, false,
                                                   added2->clip_id, added2->mono_camera_index, &meta2);
                            atlas_submap_roots_.insert(new_kf1_id);
                            if (!sub_init.metric_scale)
                                unscaled_submap_roots_.insert(new_kf1_id);
                            map_.bumpGeometryVersion();
                        }

                        LOG_INFO("Atlas submap spawned after {} lost frames: root_kf={} -> kf={} ({} pts)",
                                 consecutive_lost_frames_, new_kf1_id, new_kf2_id, sub_init.points.size());

                        if (config_.enable_loop_closure) {
                            if (config_.deterministic_ordered_mapping) {
                                checkLoopClosure(new_kf2_id);
                            } else {
                                std::lock_guard lock(loop_queue_mutex_);
                                loop_queue_.push_back(new_kf2_id);
                                loop_queue_cv_.notify_one();
                            }
                        }

                        submap_initializer_.reset();
                        frame.pose_cw = T_kf2_cw;
                        frame.pose_valid = true;
                        frame.ref_keyframe_id = new_kf2_id;
                        status_ = TrackingStatus::Tracking;
                        last_kf_id_ = new_kf2_id;
                        last_kf_clip_id_ = frame.clip_id;
                        last_kf_time_ = frame.timestamp;
                        last_tracked_ref_kf_ = new_kf2_id;
                        frames_since_kf_ = 0;
                        kf_post_sift_inliers_ = 0;
                        consecutive_lost_frames_ = 0;
                        has_velocity_ = false;
                        recent_steps_.clear();
                        prev_frame_ = frame;
                        has_prev_frame_ = true;
                        curr_frame_ = frame;

                        metrics.status = TrackingStatus::Tracking;
                        metrics.pose_valid = true;
                        metrics.inserted_keyframe = true;
                        metrics.inserted_reference_timestamp = kf1->timestamp;
                        metrics.relocalized = true;
                        metrics.ref_keyframe_id = new_kf2_id;
                        metrics.pose_cw = frame.pose_cw;
                        metrics.inliers = sub_init.points.size();
                        buildLiveMatches(frame, new_kf1_id);
                        return metrics;
                    }
                }
            }
        }

        if (ok && frame.pose_valid) {
            // Update reference keyframe to the KF sharing the most tracked landmarks, and cache median depth.
            uint32_t best_ref = last_tracked_ref_kf_;
            std::vector<double> tracked_depths;
            tracked_depths.reserve(metrics.inliers);
            bool warped_mid_frame = false;
            {
                std::lock_guard lock(map_.mutex);
                if (map_.warp_epoch != start_warp_epoch) {
                    warped_mid_frame = true;
                } else {
                    std::unordered_map<uint32_t, uint32_t> votes;
                    for (const uint32_t lm_id : frame.landmark_ids) {
                        if (lm_id == 0)
                            continue;
                        if (const auto lm = map_.getLandmark(lm_id)) {
                            const double d = (frame.pose_cw * lm->position).norm();
                            if (std::isfinite(d) && d > 1e-3)
                                tracked_depths.push_back(d);
                            for (const auto& [kf_id, oidx] : lm->observations)
                                ++votes[kf_id];
                        }
                    }
                    uint32_t best_votes = 0;
                    const bool same_clip_recency = (last_kf_clip_id_ == frame.clip_id);
                    for (const auto& [kf_id, v] : votes) {
                        if (!metrics.relocalized && same_clip_recency && last_kf_id_ > 30 && kf_id + 30 < last_kf_id_)
                            continue;
                        if (v > best_votes && map_.getKeyframe(kf_id)) {
                            best_votes = v;
                            best_ref = kf_id;
                        }
                    }
                    if (best_votes == 0) {
                        for (const auto& [kf_id, v] : votes) {
                            if (v > best_votes && map_.getKeyframe(kf_id)) {
                                best_votes = v;
                                best_ref = kf_id;
                            }
                        }
                    }
                    if (best_ref == 0 || !map_.getKeyframe(best_ref))
                        best_ref = last_kf_id_;
                    frame.ref_keyframe_id = best_ref;
                    // Anchor continuous tracked poses to a temporally adjacent same-clip keyframe
                    // (within <= 3 KF IDs of last_kf_id_) so later loop-closure pose warps cannot
                    // amplify long lever arms into single-frame trajectory oscillations, except
                    // during map reuse when an existing spatially adjacent KF directly supports the frame.
                    uint32_t traj_ref = best_ref;
                    if (!metrics.relocalized && same_clip_recency && last_kf_id_ != 0) {
                        uint32_t local_best = 0;
                        uint32_t local_votes = 0;
                        for (const auto& [kf_id, v] : votes) {
                            if (kf_id + 3 < last_kf_id_ || kf_id > last_kf_id_)
                                continue;
                            if (const auto k = map_.getKeyframe(kf_id);
                                k && k->clip_id == frame.clip_id && v > local_votes) {
                                local_votes = v;
                                local_best = kf_id;
                            }
                        }
                        bool use_reused_spatial_ref = false;
                        if (best_ref != 0 && best_votes >= 60 && !tracked_depths.empty()) {
                            const auto bkf = map_.getKeyframe(best_ref);
                            const auto lkf = map_.getKeyframe(local_best != 0 ? local_best : last_kf_id_);
                            if (bkf && lkf && bkf->clip_id == frame.clip_id) {
                                const double cur_med_d = medianOf(tracked_depths);
                                const double d_best = (frame.pose_cw.center() - bkf->pose_cw.center()).norm();
                                const double d_local = (frame.pose_cw.center() - lkf->pose_cw.center()).norm();
                                if (d_best < 0.30 * cur_med_d && d_best < 0.85 * d_local)
                                    use_reused_spatial_ref = true;
                            }
                        }
                        if (use_reused_spatial_ref)
                            traj_ref = best_ref;
                        else if (local_best != 0)
                            traj_ref = local_best;
                        else if (const auto lk = map_.getKeyframe(last_kf_id_);
                                 lk && lk->clip_id == frame.clip_id)
                            traj_ref = last_kf_id_;
                    }
                    const TrackedPoseMeta meta{frame.source_local_timestamp, frame.source_pts,
                                               frame.source_image_width, frame.source_image_height,
                                               frame.display_rotation, frame.sharpness,
                                               frame.source_image_path, frame.source_mask_path,
                                               frame.sensor_subframe_R};
                    std::vector<TrackedPoseAnchor> anchors;
                    {
                        if (camera_.isMultiCameraRig() && camera_.sensorCount() >= 2) {
                            constexpr size_t kMaxAnchorsPerSensor = 160;
                            const unsigned n_sensors = camera_.sensorCount();
                            std::vector<size_t> sensor_valid(n_sensors, 0);
                            for (size_t oi = 0; oi < frame.landmark_ids.size(); ++oi) {
                                if (frame.landmark_ids[oi] == 0)
                                    continue;
                                const unsigned s = frame.observations[oi].sensor;
                                if (s < n_sensors)
                                    ++sensor_valid[s];
                            }
                            std::vector<size_t> sensor_cap(n_sensors, 0);
                            std::vector<size_t> sensor_seen(n_sensors, 0);
                            std::vector<size_t> sensor_picked(n_sensors, 0);
                            std::vector<size_t> sensor_next(n_sensors, 0);
                            size_t total_cap = 0;
                            for (unsigned s = 0; s < n_sensors; ++s) {
                                sensor_cap[s] = std::min(sensor_valid[s], kMaxAnchorsPerSensor);
                                total_cap += sensor_cap[s];
                            }
                            if (total_cap > 0) {
                                anchors.reserve(total_cap);
                                for (size_t oi = 0; oi < frame.landmark_ids.size(); ++oi) {
                                    const uint32_t lid = frame.landmark_ids[oi];
                                    if (lid == 0)
                                        continue;
                                    const auto& obs = frame.observations[oi];
                                    const unsigned s = obs.sensor;
                                    if (s >= n_sensors || sensor_picked[s] >= sensor_cap[s])
                                        continue;
                                    if (sensor_cap[s] == sensor_valid[s] || sensor_seen[s] == sensor_next[s]) {
                                        anchors.push_back({lid, float(obs.pixel.x()), float(obs.pixel.y()),
                                                           obs.sigma_px, obs.sensor});
                                        ++sensor_picked[s];
                                        sensor_next[s] = (sensor_picked[s] * sensor_valid[s]) / sensor_cap[s];
                                    }
                                    ++sensor_seen[s];
                                }
                            }
                        } else {
                            constexpr size_t kMaxAnchors = 384;
                            size_t n_valid = 0;
                            for (const uint32_t lid : frame.landmark_ids) {
                                if (lid != 0)
                                    ++n_valid;
                            }
                            if (n_valid > 0) {
                                const size_t cap = std::min(n_valid, kMaxAnchors);
                                anchors.reserve(cap);
                                size_t seen = 0;
                                size_t next_pick = 0;
                                for (size_t oi = 0; oi < frame.landmark_ids.size() && anchors.size() < cap; ++oi) {
                                    const uint32_t lid = frame.landmark_ids[oi];
                                    if (lid == 0)
                                        continue;
                                    if (cap == n_valid || seen == next_pick) {
                                        const auto& obs = frame.observations[oi];
                                        anchors.push_back({lid, float(obs.pixel.x()), float(obs.pixel.y()),
                                                           obs.sigma_px, obs.sensor});
                                        next_pick = (anchors.size() * n_valid) / cap;
                                    }
                                    ++seen;
                                }
                            }
                        }
                    }
                    map_.recordTrackedPose(frame.frame_id, frame.timestamp, traj_ref, frame.pose_cw, metrics.relocalized,
                                           frame.clip_id, frame.mono_camera_index, &meta, std::move(anchors));
                }
            }
            if (warped_mid_frame) {
                // Map geometry was warped concurrently (loop closure / global BA); skip recording
                // this stale pre-warp pose so non-keyframe relative transforms are never corrupted.
                metrics.status = TrackingStatus::Tracking;
                metrics.pose_valid = false;
                return metrics;
            }
            if (!tracked_depths.empty())
                prev_median_depth_ = medianOf(std::move(tracked_depths));
            last_tracked_ref_kf_ = best_ref;

            // Update time-based constant-velocity twist model and recent step scale history.
            if (has_prev_frame_ && !metrics.relocalized && !gps_reseeded) {
                const double raw_dt = frame.timestamp - prev_frame_.timestamp;
                const double dt_step = (std::isfinite(raw_dt) && raw_dt > 1e-4 && raw_dt < 5.0)
                                           ? raw_dt
                                           : (last_velocity_dt_ * double(prior_coasted_frames + 1));
                const Eigen::Matrix<double, 6, 1> twist = logSE3(frame.pose_cw * prev_frame_.pose_cw.inverse()) / dt_step;
                has_velocity_ = twist.allFinite();
                if (has_velocity_) {
                    velocity_twist_ = twist;
                    last_velocity_dt_ = std::clamp(dt_step / double(prior_coasted_frames + 1), 1e-3, 1.0);
                }
                const double step = (frame.pose_cw.center() - prev_frame_.pose_cw.center()).norm();
                if (std::isfinite(step) && reloc_probation_ == 0) {
                    recent_steps_.push_back(step);
                    if (recent_steps_.size() > 30)
                        recent_steps_.pop_front();
                }
            } else if (gps_reseeded) {
                has_velocity_ = false;
            }

            ++frames_since_kf_;
            const bool stable_tracking = !recovering && !metrics.relocalized && !gps_reseeded &&
                                         metrics.inliers >= 90 && last_kf_clip_id_ == frame.clip_id;
            if (shouldInsertKeyframe(frame, metrics.inliers) &&
                insertKeyframe(frame, start_warp_epoch, stable_tracking)) {
                metrics.inserted_keyframe = true;
                if (!early_mono_calibrated_ && !camera_.isRig() && camera_.monoCameraCount() == 1) {
                    const bool auto_est = camera_.monoCalibration().isAutoEstimated();
                    const bool gps_ready = !camera_.isFisheye() && gps_anchor.valid && gps_anchor.span_m >= 25.0;
                    if (gps_ready || auto_est) {
                        size_t n_kfs = 0;
                        {
                            std::lock_guard lock(map_.mutex);
                            n_kfs = map_.numKeyframes();
                        }
                        const bool auto_due =
                            auto_est &&
                            ((early_mono_calib_passes_ == 0 &&
                              (n_kfs == kFirstMonoCalibrationKeyframes || n_kfs == 20 ||
                               (n_kfs >= 25 && n_kfs <= 85 && (n_kfs % 10 == 5)))) ||
                             (early_mono_calib_passes_ >= 1 && early_mono_calib_passes_ < 4 &&
                              n_kfs >= 28 && n_kfs <= 95 && (n_kfs % 10 == 8)));
                        if ((gps_ready && n_kfs >= 40) || auto_due) {
                            const int prev_passes = early_mono_calib_passes_;
                            runEarlyMonoIntrinsicsCalibration();
                            if (early_mono_calib_passes_ > prev_passes) {
                                // Sync current frame with the post-BA keyframe pose & re-unprojected bearings
                                // so prev_frame_ and last_confirmed_ never stay on pre-calibration geometry.
                                std::lock_guard lock(map_.mutex);
                                if (const auto lkf = map_.getKeyframe(frame.ref_keyframe_id)) {
                                    frame.pose_cw = lkf->pose_cw;
                                    frame.observations = lkf->observations;
                                    frame.landmark_ids = lkf->landmark_ids;
                                }
                            }
                        }
                    }
                }
                if (!early_vi_rescaled_ && frame.motion.source && frame.motion.source->has_calibrated_accel) {
                    size_t n_kfs = 0;
                    {
                        std::lock_guard lock(map_.mutex);
                        n_kfs = map_.numKeyframes();
                    }
                    if (n_kfs >= next_early_vi_kf_attempt_ && next_early_vi_kf_attempt_ <= 200) {
                        if (runEarlyViMetricRescale()) {
                            std::lock_guard lock(map_.mutex);
                            if (camera_.isRig() && camera_.maxPairwiseBaseline() >= 0.10 &&
                                !early_stereo_scale_confirmed_ && !early_stereo_warned_) {
                                for (const uint32_t kid : map_.keyframe_order) {
                                    if (const auto kf = map_.getKeyframe(kid); kf && !kf->erased)
                                        triangulateKeyframeStereo(kf, nullptr);
                                }
                            }
                            if (const auto lkf = map_.getKeyframe(frame.ref_keyframe_id)) {
                                frame.pose_cw = lkf->pose_cw;
                                frame.landmark_ids = lkf->landmark_ids;
                            }
                            velocity_epoch_ = map_.warp_epoch;
                            velocity_ba_epoch_ = map_.local_ba_epoch;
                            has_velocity_ = false;
                            recent_steps_.clear();
                            last_confirmed_.reset();
                        } else {
                            next_early_vi_kf_attempt_ = n_kfs + 15;
                        }
                    }
                }
                if (camera_.isRig() && camera_.maxPairwiseBaseline() >= 0.10 &&
                    !early_stereo_scale_confirmed_ && !early_stereo_warned_ && !early_vi_rescaled_) {
                    size_t n_kfs = 0;
                    {
                        std::lock_guard lock(map_.mutex);
                        n_kfs = map_.numKeyframes();
                    }
                    if (n_kfs <= 14) {
                        if (runEarlyStereoMetricRescale()) {
                            std::lock_guard lock(map_.mutex);
                            if (const auto lkf = map_.getKeyframe(frame.ref_keyframe_id)) {
                                frame.pose_cw = lkf->pose_cw;
                                frame.landmark_ids = lkf->landmark_ids;
                            }
                            velocity_epoch_ = map_.warp_epoch;
                            velocity_ba_epoch_ = map_.local_ba_epoch;
                            has_velocity_ = false;
                            recent_steps_.clear();
                            last_confirmed_.reset();
                        } else if (early_stereo_scale_confirmed_ || early_stereo_warned_) {
                            std::lock_guard lock(map_.mutex);
                            if (const auto lkf = map_.getKeyframe(frame.ref_keyframe_id))
                                frame.landmark_ids = lkf->landmark_ids;
                        }
                    } else {
                        LOG_WARN("Wide-baseline rig early stereo metric scale remained unconfirmed at {} KFs; continuing",
                                 n_kfs);
                        early_stereo_warned_ = true;
                        std::lock_guard lock(map_.mutex);
                        for (const uint32_t kid : map_.keyframe_order) {
                            if (const auto kf = map_.getKeyframe(kid); kf && !kf->erased)
                                triangulateKeyframeStereo(kf, nullptr);
                        }
                    }
                }
            }

            // Compute sensor inlier counts & build live side-by-side feature matches.
            metrics.sensor_inliers.assign(std::max<size_t>(2, camera_.sensorCount()), 0);
            for (size_t i = 0; i < frame.landmark_ids.size(); ++i) {
                if (frame.landmark_ids[i] != 0) {
                    const unsigned s = camera_.isRig() ? unsigned(frame.observations[i].sensor) : 0u;
                    if (s < metrics.sensor_inliers.size())
                        ++metrics.sensor_inliers[s];
                }
            }
            buildLiveMatches(frame, best_ref);

            prev_frame_ = frame;
            has_prev_frame_ = true;
            if (metrics.inserted_keyframe) {
                kf_post_sift_inliers_ = 0;
            } else if (frames_since_kf_ == 1) {
                kf_post_sift_inliers_ = metrics.inliers;
            }
            if (!metrics.relocalized && reloc_probation_ == 0)
                last_confirmed_ = ConfirmedPose{frame.pose_cw, frame.motion, frame.timestamp, frame.frame_id};
            metrics.status = TrackingStatus::Tracking;
            metrics.pose_valid = true;
            metrics.pose_cw = frame.pose_cw;
            metrics.ref_keyframe_id = frame.ref_keyframe_id;
            tracking_confident_.store(status_ == TrackingStatus::Tracking && reloc_probation_ == 0 &&
                                          coasted_frames_ == 0,
                                      std::memory_order_release);
        } else {
            metrics.status = TrackingStatus::Lost;
            metrics.pose_valid = false;
            has_prev_frame_ = false;
            kf_post_sift_inliers_ = 0;
            tracking_confident_.store(false, std::memory_order_release);
        }

        curr_frame_ = frame;
        return metrics;
    }

    namespace {
        double kltAreaScale(const CameraModel& camera, const unsigned sensor) {
            const double w = double(std::max(1, camera.width(sensor)));
            const double h = double(std::max(1, camera.height(sensor)));
            return std::clamp(std::sqrt((w * h) / (1280.0 * 720.0)), 0.5, 1.0);
        }
    } // namespace

    bool SlamEngine::hasKltTrackingSupport(const uint32_t clip_id, const uint8_t mono_camera_index) const {
        if (camera_.isMultiCameraRig() || status_ != TrackingStatus::Tracking || !has_prev_frame_ ||
            last_kf_id_ == 0 || reloc_probation_ > 0 || coasted_frames_ > 0 ||
            prev_frame_.clip_id != clip_id || prev_frame_.mono_camera_index != mono_camera_index ||
            prev_frame_.observations.size() != prev_frame_.landmark_ids.size()) {
            return false;
        }
        const unsigned sensor = camera_.primarySensor(mono_camera_index);
        const double area_s = kltAreaScale(camera_, sensor);
        const size_t min_seed = static_cast<size_t>(std::clamp(std::lround(80.0 * area_s), 40L, 80L));
        size_t valid_lms = 0;
        for (const uint32_t lm_id : prev_frame_.landmark_ids) {
            if (lm_id != 0)
                ++valid_lms;
        }
        return valid_lms >= min_seed;
    }

    bool SlamEngine::canUseKltNonKeyframe(const uint32_t clip_id, const uint8_t mono_camera_index) const {
        return (frames_since_kf_ > 0 || hasLiveRigVi()) && hasKltTrackingSupport(clip_id, mono_camera_index);
    }

    bool SlamEngine::prepareKltSeed(const uint32_t clip_id,
                                    const uint8_t mono_camera_index,
                                    const double timestamp,
                                    const FrameMotion& motion,
                                    KltSeedContext& out,
                                    const size_t max_points) {
        out = {};
        if (!canUseKltNonKeyframe(clip_id, mono_camera_index))
            return false;

        CachedGpsAnchor gps_anchor;
        LiveViState live_vi;
        struct PrevCand {
            uint32_t lm_id = 0;
            Eigen::Vector3d pos = Eigen::Vector3d::Zero();
            Eigen::Vector2d prev_px = Eigen::Vector2d::Zero();
            float sigma_px = 1.0f;
            int octave = 0;
            std::array<float, 3> color{0.7f, 0.7f, 0.7f};
            QuantizedDesc desc{};
            uint8_t sensor = 0;
        };
        const auto [s_begin, s_end] = camera_.activeSensorRange(mono_camera_index);
        std::vector<PrevCand> cands;
        cands.reserve(prev_frame_.observations.size());
        SE3 prev_pose_cw = prev_frame_.pose_cw;
        {
            std::lock_guard lock(map_.mutex);
            out.start_warp_epoch = map_.warp_epoch;
            out.start_ba_epoch = map_.local_ba_epoch;
            if (out.start_warp_epoch != velocity_epoch_)
                return false;
            gps_anchor = live_gps_anchor_;
            live_vi = live_vi_state_;

            if (!map_.trajectory.empty() && map_.trajectory.back().frame_id == prev_frame_.frame_id) {
                const auto& back_rec = map_.trajectory.back();
                const SE3 resolved = map_.resolvePose(back_rec);
                if (resolved.finite())
                    prev_pose_cw = resolved;
                if (const auto rkf = map_.getKeyframe(back_rec.ref_kf_id)) {
                    out.traj_ref_kf_id = rkf->id;
                    out.traj_ref_pose_before = rkf->pose_cw;
                }
            } else if (const auto lkf = map_.getKeyframe(last_kf_id_)) {
                out.traj_ref_kf_id = lkf->id;
                out.traj_ref_pose_before = lkf->pose_cw;
            }
            if (out.start_ba_epoch != velocity_ba_epoch_) {
                const size_t tn = map_.trajectory.size();
                has_velocity_ = false;
                if (tn >= 2) {
                    const auto& rec_curr = map_.trajectory[tn - 1];
                    const auto& rec_prev = map_.trajectory[tn - 2];
                    if (!rec_curr.starts_segment && rec_curr.frame_id == rec_prev.frame_id + 1) {
                        const SE3 p_curr = map_.resolvePose(rec_curr);
                        const SE3 p_prev = map_.resolvePose(rec_prev);
                        if (p_curr.finite() && p_prev.finite()) {
                            const double dt_rec = rec_curr.timestamp - rec_prev.timestamp;
                            const double dt_use = (std::isfinite(dt_rec) && dt_rec > 1e-4 && dt_rec < 5.0)
                                                      ? dt_rec
                                                      : last_velocity_dt_;
                            const Eigen::Matrix<double, 6, 1> twist = logSE3(p_curr * p_prev.inverse()) / dt_use;
                            if (twist.allFinite()) {
                                velocity_twist_ = twist;
                                last_velocity_dt_ = dt_use;
                                has_velocity_ = true;
                            }
                        }
                    }
                }
                velocity_ba_epoch_ = out.start_ba_epoch;
            }
            std::unordered_set<uint64_t> seen;
            seen.reserve(prev_frame_.observations.size());
            for (size_t i = 0; i < prev_frame_.landmark_ids.size(); ++i) {
                const uint32_t lm_id = prev_frame_.landmark_ids[i];
                if (lm_id == 0)
                    continue;
                const auto& obs = prev_frame_.observations[i];
                const unsigned eff_sensor = camera_.effectiveSensor(obs.sensor, mono_camera_index);
                if (eff_sensor < s_begin || eff_sensor >= s_end || !camera_.usesSensor(eff_sensor))
                    continue;
                const uint64_t seen_key = (uint64_t(eff_sensor) << 32) | uint64_t(lm_id);
                if (!seen.insert(seen_key).second)
                    continue;
                if (const auto lm = map_.getLandmark(lm_id);
                    lm && !lm->erased && lm->observations.size() >= 2 && lm->position.allFinite()) {
                    Eigen::Vector2d prev_proj;
                    if (!camera_.projectRig(eff_sensor, prev_pose_cw * lm->position, prev_proj, false) ||
                        (prev_proj - obs.pixel).squaredNorm() > 16.0)
                        continue;
                    cands.push_back({lm_id, lm->position, obs.pixel, obs.sigma_px, obs.octave, obs.color,
                                     lm->descriptor, static_cast<uint8_t>(eff_sensor)});
                }
            }
        }
        const unsigned sensor = camera_.primarySensor(mono_camera_index);
        const double area_s = kltAreaScale(camera_, sensor);
        const size_t min_seed = static_cast<size_t>(std::clamp(std::lround(80.0 * area_s), 40L, 80L));
        const size_t min_proj = static_cast<size_t>(std::clamp(std::lround(70.0 * area_s), 35L, 70L));
        // Keep tight 0.50 px FB consistency at >=720p while allowing slightly more subpixel
        // tolerance (0.55 px) on noisy/low-res sensors so valid subpixel tracks survive.
        out.max_fb_err_px = (area_s < 0.85) ? 0.55f : 0.50f;
        if (cands.size() < min_seed)
            return false;

        // Predict pose using the exact same constant-velocity + IMU rotation + GPS guard as processFrame.
        SE3 predicted_pose = prev_pose_cw;
        if (has_velocity_) {
            const double raw_dt = timestamp - prev_frame_.timestamp;
            const double dt_pred =
                (std::isfinite(raw_dt) && raw_dt > 1e-4 && raw_dt < 2.5) ? raw_dt : last_velocity_dt_;
            const Eigen::Matrix<double, 6, 1> xi_step = velocity_twist_ * dt_pred;
            if (xi_step.allFinite())
                predicted_pose = expSE3(xi_step) * prev_pose_cw;
        }
        if (motion.rotation_enabled && prev_frame_.motion.rotation_enabled) {
            const bool use_vi = live_vi.valid && live_vi.clip_id == clip_id &&
                                motion.source && motion.source == live_vi.imu_src;
            const Eigen::Vector3d bg = use_vi ? live_vi.gyro_bias : Eigen::Vector3d::Zero();
            const double shift = use_vi ? live_vi.timeshift_s : 0.0;
            auto interval = integrateRelativeRotation(prev_frame_.motion, motion, bg, 2.5, shift);
            if (interval && use_vi) {
                const Eigen::Matrix3d R_delta = live_vi.R_rig_imu * live_vi.imu_src->rig_from_imu.transpose();
                interval->current_from_previous =
                    R_delta * interval->current_from_previous * R_delta.transpose();
            }
            if (interval) {
                const Eigen::Matrix3d R_prior = interval->current_from_previous * prev_pose_cw.R;
                const Eigen::Vector3d C_pred = predicted_pose.center();
                predicted_pose.R = R_prior;
                predicted_pose.t = -(R_prior * C_pred);
                const double min_sigma =
                    (motion.source && motion.source->has_calibrated_accel) ? 0.015 : 0.004;
                const double sigma = std::max(min_sigma, interval->sigma_rad);
                out.rot_prior = RotationPrior{R_prior, 1.0 / (sigma * sigma)};
                out.imu_prior_used = true;
            }
        }
        if (gps_anchor.valid) {
            out.gps_valid = true;
            out.gps_uses_track = gps_anchor.uses_gps_track;
            out.gps_scale = gps_anchor.scale;
            out.gps_median_err_m = gps_anchor.median_err_m;
            if (const auto frame_enu = framePositionEnu(motion, gps_anchor.timeOffsetFor(clip_id, motion))) {
                const Eigen::Vector3d gc = gps_anchor.mapCenter(*frame_enu);
                out.gps_center = gc;
                const double sigma_map = gps_anchor.scale * effectiveGpsSigmaM(2.0, gps_anchor.median_err_m, 1.5);
                out.pos_prior = PositionPrior{gc, 1.0 / std::max(1e-8, sigma_map * sigma_map), 2.5};
                const double pred_err_m = (predicted_pose.center() - gc).norm() / std::max(1e-8, gps_anchor.scale);
                const double pred_gate_m =
                    gps_anchor.uses_gps_track ? std::max(5.0, 3.0 * gps_anchor.median_err_m) : 3.0;
                if (pred_err_m > pred_gate_m) {
                    Eigen::Vector3d c_guided = gc;
                    if (const auto prev_enu = framePositionEnu(
                            prev_frame_.motion, gps_anchor.timeOffsetFor(prev_frame_.clip_id, prev_frame_.motion))) {
                        const Eigen::Vector3d prev_gps = gps_anchor.mapCenter(*prev_enu);
                        const Eigen::Vector3d c_step = prev_pose_cw.center() + (gc - prev_gps);
                        if ((c_step - gc).norm() / std::max(1e-8, gps_anchor.scale) < pred_gate_m + 0.5)
                            c_guided = c_step;
                    }
                    predicted_pose.t = -(predicted_pose.R * c_guided);
                }
            }
        }
        out.prev_pose_cw = prev_pose_cw;
        out.predicted_pose = predicted_pose;

        // Project valid candidates into the predicted frame, preferring crisp fine-scale landmarks
        // (octave <= 1) that track cleanly under L0 SE(2) KLT patches, then uniformly subsampling
        // per active sensor so multi-lens rigs stay balanced across all lenses.
        std::vector<unsigned> active_sensors;
        for (unsigned s = s_begin; s < s_end; ++s) {
            if (camera_.usesSensor(s))
                active_sensors.push_back(s);
        }
        if (active_sensors.empty())
            return false;
        std::vector<KltSeedPoint> projected;
        size_t total_proj = 0;
        const size_t n_sensors = active_sensors.size();
        const size_t base_quota = max_points > 0 ? (max_points / n_sensors) : 0;
        const size_t extra_quota = max_points > 0 ? (max_points % n_sensors) : 0;
        for (size_t si = 0; si < n_sensors; ++si) {
            const unsigned cur_sensor = active_sensors[si];
            const size_t sensor_budget = max_points > 0 ? (base_quota + (si < extra_quota ? 1u : 0u)) : 0u;
            std::vector<KltSeedPoint> fine_projected;
            std::vector<KltSeedPoint> coarse_projected;
            fine_projected.reserve(cands.size() / n_sensors + 16);
            coarse_projected.reserve(cands.size() / (2 * n_sensors) + 8);
            for (const auto& c : cands) {
                if (unsigned(c.sensor) != cur_sensor)
                    continue;
                Eigen::Vector2d uv;
                if (!camera_.projectRig(cur_sensor, predicted_pose * c.pos, uv, true, 6.0))
                    continue;
                KltSeedPoint sp{c.lm_id, c.pos, c.prev_px, uv, 0.0f, c.sigma_px, c.octave, c.color, c.desc, c.sensor};
                if (c.octave <= 1)
                    fine_projected.push_back(std::move(sp));
                else
                    coarse_projected.push_back(std::move(sp));
            }
            total_proj += fine_projected.size() + coarse_projected.size();
            if (sensor_budget > 0 && fine_projected.size() >= sensor_budget) {
                projected.reserve(projected.size() + sensor_budget);
                for (size_t k = 0; k < sensor_budget; ++k) {
                    const size_t idx = (k * fine_projected.size()) / sensor_budget;
                    projected.push_back(std::move(fine_projected[idx]));
                }
            } else {
                const size_t before = projected.size();
                for (auto& sp : fine_projected)
                    projected.push_back(std::move(sp));
                const size_t added_fine = projected.size() - before;
                if (!coarse_projected.empty() && (sensor_budget == 0 || added_fine < sensor_budget)) {
                    const size_t rem = sensor_budget > 0 ? (sensor_budget - added_fine) : coarse_projected.size();
                    if (coarse_projected.size() <= rem) {
                        for (auto& sp : coarse_projected)
                            projected.push_back(std::move(sp));
                    } else {
                        projected.reserve(projected.size() + rem);
                        for (size_t k = 0; k < rem; ++k) {
                            const size_t idx = (k * coarse_projected.size()) / rem;
                            projected.push_back(std::move(coarse_projected[idx]));
                        }
                    }
                }
            }
        }
        if (total_proj < min_proj || projected.size() < min_proj)
            return false;
        // Seed local in-plane patch rotation only when predicted rotation warrants it (>1.5 deg),
        // and engage the 4th coarse pyramid level only under rapid rotation or large pixel motion.
        const double pred_rot_deg =
            Eigen::AngleAxisd(predicted_pose.R * prev_pose_cw.R.transpose()).angle() * kRadToDeg;
        double max_disp_px = 0.0;
        for (const auto& sp : projected) {
            const double disp = (sp.init_pixel - sp.prev_pixel).norm();
            if (std::isfinite(disp) && disp > max_disp_px)
                max_disp_px = disp;
        }
        out.use_coarse_level = (pred_rot_deg > 2.5 || max_disp_px > 24.0);
        if (pred_rot_deg > 1.5) {
            for (auto& sp : projected) {
                const unsigned sp_sensor = camera_.isRig() ? unsigned(sp.sensor) : sensor;
                const Eigen::Vector3d prev_right_world =
                    prev_pose_cw.R.transpose() * (camera_.R_sr(sp_sensor).transpose() * Eigen::Vector3d::UnitX());
                const Eigen::Vector3d p_prev = prev_pose_cw * sp.position;
                const double d_prev_norm = p_prev.norm();
                if (!(d_prev_norm > 1e-3))
                    continue;
                const Eigen::Vector3d pos_off = sp.position + (0.01 * d_prev_norm) * prev_right_world;
                Eigen::Vector2d uv_prev0, uv_prev1, uv_curr1;
                if (!camera_.projectRig(sp_sensor, p_prev, uv_prev0, false) ||
                    !camera_.projectRig(sp_sensor, prev_pose_cw * pos_off, uv_prev1, false) ||
                    !camera_.projectRig(sp_sensor, predicted_pose * pos_off, uv_curr1, false)) {
                    continue;
                }
                const Eigen::Vector2d d_prev = uv_prev1 - uv_prev0;
                const Eigen::Vector2d d_curr = uv_curr1 - sp.init_pixel;
                if (d_prev.squaredNorm() > 1e-4 && d_curr.squaredNorm() > 1e-4) {
                    const double cross = d_prev.x() * d_curr.y() - d_prev.y() * d_curr.x();
                    const double dot = d_prev.x() * d_curr.x() + d_prev.y() * d_curr.y();
                    const double theta = std::atan2(cross, dot);
                    if (std::isfinite(theta))
                        sp.init_theta = std::clamp(static_cast<float>(theta), -0.6f, 0.6f);
                }
            }
        }
        out.seed_budget = max_points > 0 ? max_points : projected.size();
        out.points = std::move(projected);
        return true;
    }

    bool SlamEngine::commitKltFrame(FrameData& frame,
                                    const KltSeedContext& seed,
                                    const std::span<const KltTrackedObservation> tracked,
                                    TrackingMetrics& metrics,
                                    const bool prev_was_klt,
                                    KltCommitStatus* status_out) {
        rethrowWorkerErrorIfAny();
        auto reject = [&](KltCommitStatus st) {
            if (status_out)
                *status_out = st;
            return false;
        };
        metrics = {};
        metrics.features = seed.points.size();
        metrics.imu_prior_used = seed.imu_prior_used;
        const unsigned sensor = camera_.primarySensor(frame.mono_camera_index);
        const double area_s = kltAreaScale(camera_, sensor);
        const size_t min_tracked = static_cast<size_t>(std::clamp(std::lround(65.0 * area_s), 32L, 65L));
        const double max_rmse_px = std::clamp(1.85 * std::sqrt(area_s), 1.65, 1.85);
        if (tracked.size() < min_tracked)
            return reject(KltCommitStatus::LowTracked);

        std::vector<PoseOnlyObs> pose_obs;
        pose_obs.reserve(tracked.size());
        std::vector<size_t> valid_tracked_indices;
        valid_tracked_indices.reserve(tracked.size());
        for (size_t i = 0; i < tracked.size(); ++i) {
            const auto& t = tracked[i];
            if (t.seed_index >= seed.points.size())
                continue;
            const auto& sp = seed.points[t.seed_index];
            const unsigned sp_sensor = camera_.isRig() ? unsigned(sp.sensor) : sensor;
            const double iv = 1.0 / std::max(0.25, double(sp.sigma_px) * double(sp.sigma_px));
            pose_obs.push_back({sp.position, t.pixel, static_cast<uint8_t>(sp_sensor), iv, false});
            valid_tracked_indices.push_back(i);
        }
        if (pose_obs.size() < min_tracked)
            return reject(KltCommitStatus::LowTracked);

        const auto t_opt = Clock::now();
        const auto opt =
            optimizePoseOnly(camera_, seed.predicted_pose, pose_obs, seed.rot_prior, 10, seed.pos_prior);
        metrics.pose_optimize_ms = elapsedMs(t_opt);

        const double min_ratio = prev_was_klt ? (camera_.isRig() ? 0.35 : 0.50) : 0.30;
        const size_t min_ratio_inliers =
            std::max<size_t>(min_tracked, static_cast<size_t>(min_ratio * double(seed.points.size())));
        if (opt.inliers < min_ratio_inliers || !(opt.rmse_px < max_rmse_px) || !opt.pose_cw.finite())
            return reject(KltCommitStatus::PoseRejected);
        if (!stepIsPlausible(opt.pose_cw, seed.predicted_pose, seed.rot_prior.has_value(), &seed.prev_pose_cw))
            return reject(KltCommitStatus::PoseRejected);
        if (seed.gps_center) {
            const double vis_err_m =
                (opt.pose_cw.center() - *seed.gps_center).norm() / std::max(1e-8, seed.gps_scale);
            const double runaway_gate_m =
                seed.gps_uses_track ? std::max(12.0, 5.0 * seed.gps_median_err_m) : 6.0;
            if (vis_err_m > runaway_gate_m)
                return reject(KltCommitStatus::PoseRejected);
        }

        // Build compact FrameData observations + landmark descriptors from surviving KLT inliers.
        frame.observations.clear();
        frame.landmark_ids.clear();
        frame.descriptors.clear();
        frame.observations.reserve(opt.inliers);
        frame.landmark_ids.reserve(opt.inliers);
        frame.descriptors.reserve(opt.inliers * kRootSiftDim);

        for (size_t i = 0; i < pose_obs.size(); ++i) {
            if (pose_obs[i].outlier)
                continue;
            const auto& t = tracked[valid_tracked_indices[i]];
            const auto& sp = seed.points[t.seed_index];
            const unsigned sp_sensor = camera_.isRig() ? unsigned(sp.sensor) : sensor;
            const auto bearing = camera_.unprojectSensor(sp_sensor, t.pixel);
            if (!bearing)
                continue;
            Observation obs;
            obs.pixel = t.pixel;
            obs.bearing_sensor = *bearing;
            obs.rig_origin = camera_.isRig() ? camera_.sensorOriginInRig(sp_sensor) : Eigen::Vector3d::Zero();
            obs.rig_dir = camera_.isRig()
                              ? (camera_.R_sr(sp_sensor).transpose() * (*bearing)).normalized()
                              : *bearing;
            obs.octave = sp.octave;
            obs.sigma_px = sp.sigma_px;
            obs.sensor = static_cast<uint8_t>(sp_sensor);
            obs.physical_group = static_cast<uint32_t>(frame.observations.size());
            obs.raw_index = static_cast<uint32_t>(frame.observations.size());
            obs.color = sp.color;
            frame.observations.push_back(obs);
            frame.landmark_ids.push_back(sp.landmark_id);
            frame.descriptors.insert(frame.descriptors.end(), sp.descriptor.begin(), sp.descriptor.end());
        }
        const size_t accepted_inliers = frame.observations.size();
        if (accepted_inliers < min_ratio_inliers)
            return reject(KltCommitStatus::PoseRejected);

        frame.pose_cw = opt.pose_cw;

        // If a keyframe should be inserted here, decline the KLT shortcut BEFORE mutating any map
        // or velocity state so the caller runs full PopSIFT and inserts a full SIFT keyframe.
        // Evaluate with prospective frames_since_kf_ + 1 to match processFrame()'s increment-then-check cadence,
        // and cap overlap by the post-KF SIFT baseline when available.
        const size_t klt_ref_cap =
            kf_post_sift_inliers_ > 0 ? std::min(seed.seed_budget, kf_post_sift_inliers_) : seed.seed_budget;
        if (shouldInsertKeyframe(frame, accepted_inliers, /*klt_seed_count=*/klt_ref_cap,
                                 /*frames_since_kf_override=*/frames_since_kf_ + 1))
            return reject(KltCommitStatus::KeyframeDue);

        // Record non-KF trajectory pose & landmark anchors under a brief map lock.
        uint32_t best_ref = last_kf_id_;
        struct DetachedLandmark {
            size_t index;
            bool keep_anchor;
        };
        std::vector<DetachedLandmark> detached;
        double rmse_px = opt.rmse_px;
        std::vector<double> tracked_depths;
        tracked_depths.reserve(accepted_inliers);
        SE3 resolved_prev_pose = seed.prev_pose_cw.finite() ? seed.prev_pose_cw : prev_frame_.pose_cw;
        uint64_t committed_ba_epoch = seed.start_ba_epoch;
        {
            const auto t_wait = Clock::now();
            std::lock_guard lock(map_.mutex);
            metrics.map_lock_wait_ms += elapsedMs(t_wait);
            if (map_.warp_epoch != seed.start_warp_epoch)
                return reject(KltCommitStatus::WarpChanged);
            committed_ba_epoch = map_.local_ba_epoch;
            const bool ba_changed = committed_ba_epoch != seed.start_ba_epoch;
            if (ba_changed) {
                const auto rkf = seed.traj_ref_kf_id != 0 ? map_.getKeyframe(seed.traj_ref_kf_id) : nullptr;
                if (!rkf || !seed.traj_ref_pose_before.finite())
                    return reject(KltCommitStatus::WarpChanged);
                const double d_rot =
                    Eigen::AngleAxisd(rkf->pose_cw.R * seed.traj_ref_pose_before.R.transpose()).angle() * kRadToDeg;
                const double d_pos = (rkf->pose_cw.center() - seed.traj_ref_pose_before.center()).norm();
                const double pos_lim = 0.025 * std::max(0.5, prev_median_depth_);
                const SE3 delta_ref = seed.traj_ref_pose_before.inverse() * rkf->pose_cw;
                const SE3 rebased = frame.pose_cw * delta_ref;
                const SE3 rebased_prev = resolved_prev_pose * delta_ref;
                if (!rebased.finite() || !rebased_prev.finite() || !(d_rot < 0.75) || !(d_pos < pos_lim))
                    return reject(KltCommitStatus::WarpChanged);
                frame.pose_cw = rebased;
                resolved_prev_pose = rebased_prev;
            }

            // Rebasing follows the reference camera, but local BA can also move
            // landmarks independently. Check the fit against the same map used for voting.
            double error_sq = 0.0;
            std::unordered_map<uint32_t, uint32_t> votes;
            for (size_t i = 0; i < frame.landmark_ids.size(); ++i) {
                const auto lm = map_.getLandmark(frame.landmark_ids[i]);
                if (!lm) {
                    detached.push_back({i, true});
                    continue;
                }
                const Eigen::Vector3d p_rig = frame.pose_cw * lm->position;
                if (ba_changed) {
                    const auto& obs = frame.observations[i];
                    Eigen::Vector2d uv;
                    if (!camera_.projectRig(obs.sensor, p_rig, uv, true)) {
                        detached.push_back({i, false});
                        continue;
                    }
                    error_sq += (uv - obs.pixel).squaredNorm();
                }
                const double d = p_rig.norm();
                if (std::isfinite(d) && d > 1e-3)
                    tracked_depths.push_back(d);
                for (const auto& [kf_id, oidx] : lm->observations)
                    ++votes[kf_id];
            }
            const size_t live_inliers = accepted_inliers - detached.size();
            if (live_inliers < min_ratio_inliers)
                return reject(KltCommitStatus::WarpChanged);
            if (ba_changed) {
                rmse_px = std::sqrt(error_sq / double(live_inliers));
                if (!(rmse_px < max_rmse_px))
                    return reject(KltCommitStatus::WarpChanged);
            }
            uint32_t best_votes = 0;
            const bool same_clip_recency = (last_kf_clip_id_ == frame.clip_id);
            for (const auto& [kf_id, v] : votes) {
                if (same_clip_recency && last_kf_id_ > 30 && kf_id + 30 < last_kf_id_)
                    continue;
                if (v > best_votes && map_.getKeyframe(kf_id)) {
                    best_votes = v;
                    best_ref = kf_id;
                }
            }
            if (best_votes == 0) {
                for (const auto& [kf_id, v] : votes) {
                    if (v > best_votes && map_.getKeyframe(kf_id)) {
                        best_votes = v;
                        best_ref = kf_id;
                    }
                }
            }
            if (best_ref == 0 || !map_.getKeyframe(best_ref))
                best_ref = last_kf_id_;
            frame.ref_keyframe_id = best_ref;

            uint32_t traj_ref = best_ref;
            if (same_clip_recency && last_kf_id_ != 0) {
                uint32_t local_best = 0;
                uint32_t local_votes = 0;
                for (const auto& [kf_id, v] : votes) {
                    if (kf_id + 3 < last_kf_id_ || kf_id > last_kf_id_)
                        continue;
                    if (const auto k = map_.getKeyframe(kf_id);
                        k && k->clip_id == frame.clip_id && v > local_votes) {
                        local_votes = v;
                        local_best = kf_id;
                    }
                }
                bool use_reused_spatial_ref = false;
                if (best_ref != 0 && best_votes >= 60 && !tracked_depths.empty()) {
                    const auto bkf = map_.getKeyframe(best_ref);
                    const auto lkf = map_.getKeyframe(local_best != 0 ? local_best : last_kf_id_);
                    if (bkf && lkf && bkf->clip_id == frame.clip_id) {
                        const double cur_med_d = medianOf(tracked_depths);
                        const double d_best = (frame.pose_cw.center() - bkf->pose_cw.center()).norm();
                        const double d_local = (frame.pose_cw.center() - lkf->pose_cw.center()).norm();
                        if (d_best < 0.30 * cur_med_d && d_best < 0.85 * d_local)
                            use_reused_spatial_ref = true;
                    }
                }
                if (use_reused_spatial_ref)
                    traj_ref = best_ref;
                else if (local_best != 0)
                    traj_ref = local_best;
                else if (const auto lk = map_.getKeyframe(last_kf_id_); lk && lk->clip_id == frame.clip_id)
                    traj_ref = last_kf_id_;
            }

            const TrackedPoseMeta meta{frame.source_local_timestamp, frame.source_pts,
                                       frame.source_image_width, frame.source_image_height,
                                       frame.display_rotation, frame.sharpness,
                                       frame.source_image_path, frame.source_mask_path,
                                       frame.sensor_subframe_R};
            constexpr size_t kMaxAnchors = 384;
            const size_t cap = std::min(accepted_inliers, kMaxAnchors);
            std::vector<TrackedPoseAnchor> anchors;
            anchors.reserve(cap);
            for (const auto& point : detached) {
                if (!point.keep_anchor)
                    frame.landmark_ids[point.index] = 0;
            }
            for (size_t k = 0; k < cap; ++k) {
                const size_t oi = (k * accepted_inliers) / cap;
                if (frame.landmark_ids[oi] == 0)
                    continue;
                const auto& obs = frame.observations[oi];
                anchors.push_back({frame.landmark_ids[oi], float(obs.pixel.x()), float(obs.pixel.y()),
                                   obs.sigma_px, obs.sensor});
            }
            map_.recordTrackedPose(frame.frame_id, frame.timestamp, traj_ref, frame.pose_cw, false,
                                   frame.clip_id, frame.mono_camera_index, &meta, std::move(anchors));
        }

        // Missing IDs can still resolve through the trajectory's replacement lookup.
        // The next seed uses only landmarks that were live and projected successfully.
        for (const auto& point : detached)
            frame.landmark_ids[point.index] = 0;
        frame.pose_valid = true;
        if (seed.imu_prior_used)
            frame.motion.tracking_rotation_prior = true;
        if (!tracked_depths.empty())
            prev_median_depth_ = medianOf(std::move(tracked_depths));
        last_tracked_ref_kf_ = best_ref;

        // Update constant-velocity twist model & recent step history using the same resolved
        // previous pose (`resolved_prev_pose`) that generated the prediction.
        const double raw_dt = frame.timestamp - prev_frame_.timestamp;
        const double dt_step =
            (std::isfinite(raw_dt) && raw_dt > 1e-4 && raw_dt < 5.0) ? raw_dt : last_velocity_dt_;
        const Eigen::Matrix<double, 6, 1> twist = logSE3(frame.pose_cw * resolved_prev_pose.inverse()) / dt_step;
        has_velocity_ = twist.allFinite();
        if (has_velocity_) {
            velocity_twist_ = twist;
            last_velocity_dt_ = std::clamp(dt_step, 1e-3, 1.0);
        }
        velocity_ba_epoch_ = committed_ba_epoch;
        const double step = (frame.pose_cw.center() - resolved_prev_pose.center()).norm();
        if (std::isfinite(step)) {
            recent_steps_.push_back(step);
            if (recent_steps_.size() > 30)
                recent_steps_.pop_front();
        }
        ++frames_since_kf_;
        processed_frames_.fetch_add(1, std::memory_order_relaxed);

        metrics.sensor_inliers.assign(std::max<size_t>(2, camera_.sensorCount()), 0);
        for (size_t i = 0; i < frame.observations.size(); ++i) {
            if (frame.landmark_ids[i] == 0)
                continue;
            const unsigned s = camera_.isRig() ? unsigned(frame.observations[i].sensor) : 0u;
            if (s < metrics.sensor_inliers.size())
                ++metrics.sensor_inliers[s];
        }
        buildLiveMatches(frame, best_ref);

        prev_frame_ = frame;
        has_prev_frame_ = true;
        last_confirmed_ = ConfirmedPose{frame.pose_cw, frame.motion, frame.timestamp, frame.frame_id};
        tracking_confident_.store(true, std::memory_order_release);
        metrics.status = TrackingStatus::Tracking;
        metrics.pose_valid = true;
        metrics.inserted_keyframe = false;
        metrics.inliers = accepted_inliers - detached.size();
        metrics.rmse_px = rmse_px;
        metrics.pose_cw = frame.pose_cw;
        metrics.ref_keyframe_id = frame.ref_keyframe_id;
        curr_frame_ = frame;
        if (status_out)
            *status_out = KltCommitStatus::Accepted;
        return true;
    }

    bool SlamEngine::trackFromPrevious(FrameData& frame, const SE3& predicted_pose,
                                       const std::optional<RotationPrior>& rot_prior,
                                       TrackingMetrics& metrics,
                                       const std::optional<PositionPrior>& pos_prior) {
        if (!has_prev_frame_)
            return false;

        // Snapshot active landmarks tracked in prev_frame_ under a brief lock.
        struct PrevLm {
            uint32_t id;
            Eigen::Vector3d pos;
            QuantizedDesc desc;
        };
        std::vector<PrevLm> prev_lms;
        prev_lms.reserve(512);
        {
            const auto t_wait = Clock::now();
            std::lock_guard lock(map_.mutex);
            metrics.map_lock_wait_ms += elapsedMs(t_wait);
            std::unordered_set<uint32_t> seen;
            for (size_t i = 0; i < prev_frame_.landmark_ids.size(); ++i) {
                const uint32_t lm_id = prev_frame_.landmark_ids[i];
                if (lm_id == 0 || !seen.insert(lm_id).second)
                    continue;
                if (const auto lm = map_.getLandmark(lm_id)) {
                    prev_lms.push_back({lm_id, lm->position, lm->descriptor});
                }
            }
        }
        if (prev_lms.size() < 12)
            return false;

        // Try guided projection matching at normal radius, widen once if fast motion!
        const bool is_fisheye = camera_.isFisheye(camera_.primarySensor(frame.mono_camera_index));
        const std::array<double, 2> radii = {is_fisheye ? 28.0 : 18.0, is_fisheye ? 68.0 : 40.0};
        std::vector<PoseOnlyObs> pose_obs;
        std::vector<std::pair<uint32_t, uint32_t>> matched_pairs; // (obs_idx, lm_id)

        for (size_t pass = 0; pass < radii.size(); ++pass) {
            const double radius = radii[pass];
            std::fill(frame.landmark_ids.begin(), frame.landmark_ids.end(), 0);
            pose_obs.clear();
            matched_pairs.clear();
            std::unordered_map<uint32_t, std::pair<uint32_t, int32_t>> obs_best; // obs_idx -> (lm_id, dot)

            const auto [s_begin, s_end] = camera_.activeSensorRange(frame.mono_camera_index);
            for (const auto& lm : prev_lms) {
                const Eigen::Vector3d p_rig = predicted_pose * lm.pos;
                for (unsigned s = s_begin; s < s_end; ++s) {
                    if (!camera_.usesSensor(s))
                        continue;
                    Eigen::Vector2d uv;
                    if (!camera_.projectRig(s, p_rig, uv, true))
                        continue;
                    int32_t dot = 0;
                    const int idx = searchGridForDescriptor(
                        frame, camera_.isRig() ? s : 0u, uv, radius, lm.desc.data(), kMinMatchDot, 0.82, false, &dot);
                    if (idx < 0)
                        continue;
                    auto it = obs_best.find(uint32_t(idx));
                    if (it == obs_best.end() || dot > it->second.second)
                        obs_best[uint32_t(idx)] = {lm.id, dot};
                }
            }

            const size_t min_needed = (pass + 1 == radii.size()) ? 10 : 18;
            if (obs_best.size() >= min_needed) {
                // Enforce 1-to-1 obs <-> (landmark, sensor) uniqueness so multi-lens rigs keep cross-lens constraints.
                std::unordered_map<uint64_t, std::pair<uint32_t, int32_t>> lm_best;
                lm_best.reserve(obs_best.size());
                for (const auto& [obs_idx, lm_dot] : obs_best) {
                    const uint64_t key = (uint64_t(lm_dot.first) << 8) | uint64_t(frame.observations[obs_idx].sensor);
                    auto it = lm_best.find(key);
                    if (it == lm_best.end() || lm_dot.second > it->second.second)
                        lm_best[key] = {obs_idx, lm_dot.second};
                }
                std::unordered_map<uint32_t, Eigen::Vector3d> lm_pos;
                lm_pos.reserve(prev_lms.size());
                for (const auto& lm : prev_lms)
                    lm_pos[lm.id] = lm.pos;
                pose_obs.reserve(lm_best.size());
                matched_pairs.reserve(lm_best.size());
                for (const auto& [key, obs_dot] : lm_best) {
                    const uint32_t lm_id = static_cast<uint32_t>(key >> 8);
                    const uint32_t obs_idx = obs_dot.first;
                    const auto& obs = frame.observations[obs_idx];
                    const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
                    pose_obs.push_back({lm_pos[lm_id], obs.pixel, obs.sensor, iv, false});
                    matched_pairs.emplace_back(obs_idx, lm_id);
                }
                break;
            }
        }

        if (pose_obs.size() < 10)
            return false;

        const auto t_opt = Clock::now();
        const auto opt = optimizePoseOnly(camera_, predicted_pose, pose_obs, rot_prior, 8, pos_prior);
        metrics.pose_optimize_ms += elapsedMs(t_opt);
        const bool genuinely_low_tex = prev_lms.size() < 45 || frame.observations.size() < 420;
        const bool ok_low_tex = genuinely_low_tex && opt.inliers >= 9 && opt.rmse_px < 1.85;
        const size_t min_prev_inliers = std::max<size_t>(14, prev_lms.size() / 7);
        if (opt.inliers < min_prev_inliers && !ok_low_tex)
            return false;

        frame.pose_cw = opt.pose_cw;
        frame.pose_valid = true;
        for (size_t i = 0; i < pose_obs.size(); ++i) {
            if (!pose_obs[i].outlier)
                frame.landmark_ids[matched_pairs[i].first] = matched_pairs[i].second;
        }
        metrics.inliers = opt.inliers;
        metrics.rmse_px = opt.rmse_px;
        return true;
    }

    bool SlamEngine::trackFromPreviousGpu(FrameData& frame, const std::optional<RotationPrior>& rot_prior,
                                          TrackingMetrics& metrics,
                                          const std::optional<PositionPrior>& pos_prior) {
        if (!has_prev_frame_)
            return false;
        std::vector<PnpObservation> pnp_obs;
        std::vector<uint32_t> match_lm_ids;
        bool thin_prev = false;
        size_t min_gate = 14;
        auto count_distinct_lms = [](const std::vector<uint32_t>& ids, const auto& keep_fn) {
            std::unordered_set<uint32_t> uniq;
            uniq.reserve(ids.size());
            for (size_t i = 0; i < ids.size(); ++i) {
                if (keep_fn(i))
                    uniq.insert(ids[i]);
            }
            return uniq.size();
        };

        if (camera_.hasOverlappingRigSensors()) {
            const unsigned n_sensors = camera_.sensorCount();
            std::vector<std::vector<uint8_t>> prev_s_descs(n_sensors);
            std::vector<std::vector<uint32_t>> prev_s_lms(n_sensors);
            std::vector<std::unordered_set<uint32_t>> prev_s_seen(n_sensors);
            std::vector<uint8_t> prev_all_descs;
            std::vector<uint32_t> prev_all_lms;
            std::unordered_map<uint32_t, Eigen::Vector3d> lm_pos;
            {
                std::lock_guard lock(map_.mutex);
                for (size_t i = 0; i < prev_frame_.landmark_ids.size(); ++i) {
                    const uint32_t lm_id = prev_frame_.landmark_ids[i];
                    if (lm_id == 0)
                        continue;
                    const unsigned s = prev_frame_.observations[i].sensor;
                    if (s >= n_sensors || !camera_.usesSensor(s) || !prev_s_seen[s].insert(lm_id).second)
                        continue;
                    if (const auto lm = map_.getLandmark(lm_id)) {
                        const bool first_lm = lm_pos.emplace(lm_id, lm->position).second;
                        const uint8_t* row = prev_frame_.descRow(i);
                        prev_s_descs[s].insert(prev_s_descs[s].end(), row, row + kRootSiftDim);
                        prev_s_lms[s].push_back(lm_id);
                        if (first_lm) {
                            prev_all_descs.insert(prev_all_descs.end(), row, row + kRootSiftDim);
                            prev_all_lms.push_back(lm_id);
                        }
                    }
                }
            }
            thin_prev = lm_pos.size() < 50 || frame.observations.size() < 340;
            min_gate = thin_prev ? 9 : 14;
            if (lm_pos.size() < min_gate)
                return false;

            std::vector<std::vector<uint8_t>> cur_s_descs(n_sensors);
            std::vector<std::vector<int>> cur_s_idx(n_sensors);
            for (size_t i = 0; i < frame.observations.size(); ++i) {
                const unsigned s = frame.observations[i].sensor;
                if (s < n_sensors && camera_.usesSensor(s)) {
                    cur_s_idx[s].push_back(static_cast<int>(i));
                    const uint8_t* row = frame.descRow(i);
                    cur_s_descs[s].insert(cur_s_descs[s].end(), row, row + kRootSiftDim);
                }
            }
            std::vector<DescriptorBatchItem> items;
            std::vector<DescriptorBatchPair> pairs;
            std::vector<unsigned> pair_sensor;
            for (unsigned s = 0; s < n_sensors; ++s) {
                if (prev_s_lms[s].empty() || cur_s_idx[s].empty())
                    continue;
                const uint32_t ia = static_cast<uint32_t>(items.size());
                items.push_back({prev_s_descs[s], static_cast<uint32_t>(prev_s_lms[s].size())});
                const uint32_t ib = static_cast<uint32_t>(items.size());
                items.push_back({cur_s_descs[s], static_cast<uint32_t>(cur_s_idx[s].size())});
                pairs.push_back({ia, ib});
                pair_sensor.push_back(s);
            }

            SiftMatchConfig cfg;
            cfg.max_ratio = thin_prev ? 0.82f : 0.80f;
            cfg.max_distance = thin_prev ? 0.72f : 0.70f;
            cfg.cross_check = true;
            cfg.min_num_matches = 1;

            std::unordered_set<uint32_t> matched_lms;
            std::vector<uint8_t> matched_cur_obs(frame.observations.size(), 0);
            if (!pairs.empty()) {
                const auto batch = matchSiftGpuBatch(items, pairs, cfg);
                for (size_t p = 0; p < batch.size(); ++p) {
                    const unsigned s = pair_sensor[p];
                    for (const auto& [pi_local, ci_local] : batch[p]) {
                        const uint32_t lm_id = prev_s_lms[s][size_t(pi_local)];
                        const int ci = cur_s_idx[s][size_t(ci_local)];
                        const auto& obs = frame.observations[size_t(ci)];
                        pnp_obs.push_back({lm_pos[lm_id], obs.rig_dir, obs.pixel, obs.sensor, ci});
                        match_lm_ids.push_back(lm_id);
                        matched_lms.insert(lm_id);
                        matched_cur_obs[size_t(ci)] = 1;
                    }
                }
            }
            // Cross-sensor fallback when fast pans move scene content out of same-sensor overlap.
            if (matched_lms.size() < std::max<size_t>(20, min_gate)) {
                std::vector<uint8_t> rem_prev_descs;
                std::vector<uint32_t> rem_prev_lms;
                rem_prev_lms.reserve(prev_all_lms.size());
                rem_prev_descs.reserve(prev_all_lms.size() * kRootSiftDim);
                for (size_t i = 0; i < prev_all_lms.size(); ++i) {
                    if (matched_lms.contains(prev_all_lms[i]))
                        continue;
                    rem_prev_lms.push_back(prev_all_lms[i]);
                    const uint8_t* row = prev_all_descs.data() + i * kRootSiftDim;
                    rem_prev_descs.insert(rem_prev_descs.end(), row, row + kRootSiftDim);
                }
                std::vector<uint8_t> rem_cur_descs;
                std::vector<int> rem_cur_idx;
                rem_cur_idx.reserve(frame.observations.size());
                rem_cur_descs.reserve(frame.observations.size() * kRootSiftDim);
                for (size_t i = 0; i < frame.observations.size(); ++i) {
                    if (matched_cur_obs[i])
                        continue;
                    const unsigned s = frame.observations[i].sensor;
                    if (s >= n_sensors || !camera_.usesSensor(s))
                        continue;
                    rem_cur_idx.push_back(static_cast<int>(i));
                    const uint8_t* row = frame.descRow(i);
                    rem_cur_descs.insert(rem_cur_descs.end(), row, row + kRootSiftDim);
                }
                if (!rem_prev_lms.empty() && !rem_cur_idx.empty()) {
                    const auto fb = matchSiftGpuBytes(
                        rem_prev_descs, static_cast<uint32_t>(rem_prev_lms.size()),
                        rem_cur_descs, static_cast<uint32_t>(rem_cur_idx.size()), cfg);
                    for (const auto& [pi_local, ci_local] : fb) {
                        const uint32_t lm_id = rem_prev_lms[size_t(pi_local)];
                        const int ci = rem_cur_idx[size_t(ci_local)];
                        if (matched_cur_obs[size_t(ci)])
                            continue;
                        const auto& obs = frame.observations[size_t(ci)];
                        pnp_obs.push_back({lm_pos[lm_id], obs.rig_dir, obs.pixel, obs.sensor, ci});
                        match_lm_ids.push_back(lm_id);
                        matched_cur_obs[size_t(ci)] = 1;
                    }
                }
            }
        } else {
            // Pack landmarks tracked in prev_frame_ for instant GPU matching across arbitrary fast pans!
            std::vector<uint8_t> prev_descs;
            std::vector<uint32_t> prev_lm_ids;
            std::unordered_map<uint32_t, Eigen::Vector3d> lm_pos;
            {
                std::lock_guard lock(map_.mutex);
                for (size_t i = 0; i < prev_frame_.landmark_ids.size(); ++i) {
                    const uint32_t lm_id = prev_frame_.landmark_ids[i];
                    if (lm_id == 0 || lm_pos.contains(lm_id))
                        continue;
                    if (const auto lm = map_.getLandmark(lm_id)) {
                        lm_pos[lm_id] = lm->position;
                        const uint8_t* row = prev_frame_.descRow(i);
                        prev_descs.insert(prev_descs.end(), row, row + kRootSiftDim);
                        prev_lm_ids.push_back(lm_id);
                    }
                }
            }
            thin_prev = prev_lm_ids.size() < 50 || frame.observations.size() < 340;
            min_gate = thin_prev ? 9 : 14;
            if (prev_lm_ids.size() < min_gate)
                return false;

            SiftMatchConfig cfg;
            cfg.max_ratio = thin_prev ? 0.82f : 0.80f;
            cfg.max_distance = thin_prev ? 0.72f : 0.70f;
            cfg.cross_check = true;
            cfg.min_num_matches = static_cast<uint32_t>(min_gate);
            const auto matches = matchSiftGpuBytes(
                prev_descs, static_cast<uint32_t>(prev_lm_ids.size()),
                frame.descriptors, static_cast<uint32_t>(frame.observations.size()), cfg);
            pnp_obs.reserve(matches.size());
            match_lm_ids.reserve(matches.size());
            for (const auto& [pi, ci] : matches) {
                const uint32_t lm_id = prev_lm_ids[pi];
                const auto& obs = frame.observations[ci];
                pnp_obs.push_back({lm_pos[lm_id], obs.rig_dir, obs.pixel, obs.sensor, ci});
                match_lm_ids.push_back(lm_id);
            }
        }
        const size_t distinct_matched = count_distinct_lms(match_lm_ids, [](size_t) { return true; });
        if (distinct_matched < min_gate)
            return false;

        const auto pnp = solvePnpRansac(camera_, pnp_obs, 3.5, 220, 0x50524556ULL ^ (frame.frame_id & 0xFFFFFFFFULL));
        const size_t pnp_distinct_inliers =
            pnp.success ? count_distinct_lms(match_lm_ids, [&](size_t i) { return pnp.inliers[i] != 0; }) : 0;
        if (!pnp.success || pnp_distinct_inliers < min_gate)
            return false;

        std::vector<PoseOnlyObs> pose_obs;
        pose_obs.reserve(pnp_obs.size());
        for (size_t i = 0; i < pnp_obs.size(); ++i) {
            const auto& obs = frame.observations[pnp_obs[i].obs_index];
            const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
            pose_obs.push_back({pnp_obs[i].world, obs.pixel, obs.sensor, iv, !pnp.inliers[i]});
        }
        const auto opt = optimizePoseOnly(camera_, pnp.pose_cw, pose_obs, rot_prior, 10, pos_prior);
        const size_t opt_distinct_inliers =
            count_distinct_lms(match_lm_ids, [&](size_t i) { return !pose_obs[i].outlier; });
        const bool ok_low_tex = thin_prev && opt_distinct_inliers >= 9 && opt.rmse_px < 2.0;
        if (opt_distinct_inliers < 16 && !ok_low_tex)
            return false;

        std::fill(frame.landmark_ids.begin(), frame.landmark_ids.end(), 0);
        for (size_t i = 0; i < pose_obs.size(); ++i) {
            if (!pose_obs[i].outlier)
                frame.landmark_ids[pnp_obs[i].obs_index] = match_lm_ids[i];
        }
        frame.pose_cw = opt.pose_cw;
        frame.pose_valid = true;
        metrics.inliers = opt.inliers;
        metrics.rmse_px = opt.rmse_px;
        return true;
    }

    bool SlamEngine::trackFromReferenceGpu(FrameData& frame, const std::optional<RotationPrior>& rot_prior,
                                           TrackingMetrics& metrics,
                                           const std::optional<PositionPrior>& pos_prior) {
        const bool same_sensor_rig = camera_.hasOverlappingRigSensors();
        const unsigned n_sensors = same_sensor_rig ? camera_.sensorCount() : 1u;
        struct RefCand {
            std::vector<uint8_t> descs;
            std::vector<uint32_t> lm_ids;
            std::vector<std::vector<uint8_t>> sensor_descs;
            std::vector<std::vector<uint32_t>> sensor_lm_ids;
            std::unordered_map<uint32_t, Eigen::Vector3d> lm_pos;
        };
        std::vector<RefCand> cands;
        {
            std::lock_guard lock(map_.mutex);
            std::vector<uint32_t> source_kfs;
            source_kfs.reserve(6);
            std::unordered_set<uint32_t> seen_kfs;
            const uint32_t primary_id = last_tracked_ref_kf_ ? last_tracked_ref_kf_ : last_kf_id_;
            if (primary_id != 0 && map_.getKeyframe(primary_id) && seen_kfs.insert(primary_id).second)
                source_kfs.push_back(primary_id);
            for (auto it = map_.keyframe_order.rbegin();
                 it != map_.keyframe_order.rend() && source_kfs.size() < 5; ++it) {
                if (map_.getKeyframe(*it) && seen_kfs.insert(*it).second)
                    source_kfs.push_back(*it);
            }
            if (source_kfs.empty())
                return false;
            cands.reserve(source_kfs.size() + 1);
            RefCand pooled;
            if (same_sensor_rig) {
                pooled.sensor_descs.resize(n_sensors);
                pooled.sensor_lm_ids.resize(n_sensors);
            }
            std::vector<std::unordered_set<uint32_t>> pooled_s_seen(same_sensor_rig ? n_sensors : 0u);
            for (const uint32_t kf_id : source_kfs) {
                const auto kf = map_.getKeyframe(kf_id);
                if (!kf)
                    continue;
                RefCand single;
                if (same_sensor_rig) {
                    single.sensor_descs.resize(n_sensors);
                    single.sensor_lm_ids.resize(n_sensors);
                }
                std::vector<std::unordered_set<uint32_t>> single_s_seen(same_sensor_rig ? n_sensors : 0u);
                for (size_t i = 0; i < kf->landmark_ids.size(); ++i) {
                    const uint32_t lm_id = kf->landmark_ids[i];
                    if (lm_id == 0)
                        continue;
                    if (same_sensor_rig) {
                        const unsigned s = kf->observations[i].sensor;
                        if (s >= n_sensors || !camera_.usesSensor(s) || !single_s_seen[s].insert(lm_id).second)
                            continue;
                        if (const auto lm = map_.getLandmark(lm_id)) {
                            const uint8_t* row = kf->descRow(i);
                            if (single.lm_pos.emplace(lm_id, lm->position).second) {
                                single.descs.insert(single.descs.end(), row, row + kRootSiftDim);
                                single.lm_ids.push_back(lm_id);
                            }
                            single.sensor_descs[s].insert(single.sensor_descs[s].end(), row, row + kRootSiftDim);
                            single.sensor_lm_ids[s].push_back(lm_id);
                            if (pooled_s_seen[s].insert(lm_id).second) {
                                if (pooled.lm_pos.emplace(lm_id, lm->position).second) {
                                    pooled.descs.insert(pooled.descs.end(), row, row + kRootSiftDim);
                                    pooled.lm_ids.push_back(lm_id);
                                }
                                pooled.sensor_descs[s].insert(pooled.sensor_descs[s].end(), row, row + kRootSiftDim);
                                pooled.sensor_lm_ids[s].push_back(lm_id);
                            }
                        }
                    } else {
                        if (single.lm_pos.contains(lm_id))
                            continue;
                        if (const auto lm = map_.getLandmark(lm_id)) {
                            const uint8_t* row = kf->descRow(i);
                            single.lm_pos[lm_id] = lm->position;
                            single.descs.insert(single.descs.end(), row, row + kRootSiftDim);
                            single.lm_ids.push_back(lm_id);
                            if (!pooled.lm_pos.contains(lm_id)) {
                                pooled.lm_pos[lm_id] = lm->position;
                                pooled.descs.insert(pooled.descs.end(), row, row + kRootSiftDim);
                                pooled.lm_ids.push_back(lm_id);
                            }
                        }
                    }
                }
                if (single.lm_pos.size() >= 10)
                    cands.push_back(std::move(single));
            }
            if (pooled.lm_pos.size() >= 10 && cands.size() > 1)
                cands.push_back(std::move(pooled));
        }
        if (cands.empty())
            return false;

        std::vector<std::vector<std::pair<uint32_t, int>>> cand_matches(cands.size());
        if (same_sensor_rig) {
            std::vector<std::vector<uint8_t>> cur_s_descs(n_sensors);
            std::vector<std::vector<int>> cur_s_idx(n_sensors);
            for (size_t i = 0; i < frame.observations.size(); ++i) {
                const unsigned s = frame.observations[i].sensor;
                if (s < n_sensors && camera_.usesSensor(s)) {
                    cur_s_idx[s].push_back(static_cast<int>(i));
                    const uint8_t* row = frame.descRow(i);
                    cur_s_descs[s].insert(cur_s_descs[s].end(), row, row + kRootSiftDim);
                }
            }
            std::vector<DescriptorBatchItem> items;
            std::vector<int> cur_item_idx(n_sensors, -1);
            for (unsigned s = 0; s < n_sensors; ++s) {
                if (!cur_s_idx[s].empty()) {
                    cur_item_idx[s] = static_cast<int>(items.size());
                    items.push_back({cur_s_descs[s], static_cast<uint32_t>(cur_s_idx[s].size())});
                }
            }
            std::vector<DescriptorBatchPair> pairs;
            std::vector<std::pair<size_t, unsigned>> pair_meta;
            for (size_t k = 0; k < cands.size(); ++k) {
                for (unsigned s = 0; s < n_sensors; ++s) {
                    if (cur_item_idx[s] < 0 || cands[k].sensor_lm_ids[s].empty())
                        continue;
                    const uint32_t ref_idx = static_cast<uint32_t>(items.size());
                    items.push_back({cands[k].sensor_descs[s],
                                     static_cast<uint32_t>(cands[k].sensor_lm_ids[s].size())});
                    pairs.push_back({ref_idx, static_cast<uint32_t>(cur_item_idx[s])});
                    pair_meta.emplace_back(k, s);
                }
            }
            SiftMatchConfig cfg;
            cfg.max_ratio = 0.82f;
            cfg.max_distance = 0.74f;
            cfg.cross_check = true;
            cfg.min_num_matches = 1;

            std::vector<std::unordered_set<uint32_t>> cand_matched_lms(cands.size());
            std::vector<std::vector<uint8_t>> cand_matched_cur(
                cands.size(), std::vector<uint8_t>(frame.observations.size(), 0));
            if (!pairs.empty()) {
                const auto batch = matchSiftGpuBatch(items, pairs, cfg);
                for (size_t p = 0; p < batch.size(); ++p) {
                    const auto [k, s] = pair_meta[p];
                    auto& out = cand_matches[k];
                    out.reserve(out.size() + batch[p].size());
                    for (const auto& [ri_local, ci_local] : batch[p]) {
                        const uint32_t lm_id = cands[k].sensor_lm_ids[s][size_t(ri_local)];
                        const int ci = cur_s_idx[s][size_t(ci_local)];
                        out.emplace_back(lm_id, ci);
                        cand_matched_lms[k].insert(lm_id);
                        cand_matched_cur[k][size_t(ci)] = 1;
                    }
                }
            }
            size_t max_distinct_matched = 0;
            for (const auto& s_lms : cand_matched_lms)
                max_distinct_matched = std::max(max_distinct_matched, s_lms.size());
            // Cross-sensor fallback when fast pans move scene content out of same-sensor overlap.
            if (max_distinct_matched < 20) {
                std::vector<uint8_t> cur_active_descs;
                std::vector<int> cur_active_idx;
                cur_active_idx.reserve(frame.observations.size());
                cur_active_descs.reserve(frame.observations.size() * kRootSiftDim);
                for (size_t i = 0; i < frame.observations.size(); ++i) {
                    const unsigned s = frame.observations[i].sensor;
                    if (s >= n_sensors || !camera_.usesSensor(s))
                        continue;
                    cur_active_idx.push_back(static_cast<int>(i));
                    const uint8_t* row = frame.descRow(i);
                    cur_active_descs.insert(cur_active_descs.end(), row, row + kRootSiftDim);
                }
                if (!cur_active_idx.empty()) {
                    std::vector<DescriptorBatchItem> fb_items;
                    std::vector<DescriptorBatchPair> fb_pairs;
                    std::vector<size_t> fb_cand_idx;
                    fb_items.reserve(cands.size() + 1);
                    fb_pairs.reserve(cands.size());
                    fb_items.push_back({cur_active_descs, static_cast<uint32_t>(cur_active_idx.size())});
                    for (size_t k = 0; k < cands.size(); ++k) {
                        if (cands[k].lm_ids.empty())
                            continue;
                        const uint32_t idx = static_cast<uint32_t>(fb_items.size());
                        fb_items.push_back({cands[k].descs, static_cast<uint32_t>(cands[k].lm_ids.size())});
                        fb_pairs.push_back({idx, 0});
                        fb_cand_idx.push_back(k);
                    }
                    if (!fb_pairs.empty()) {
                        const auto fb_batch = matchSiftGpuBatch(fb_items, fb_pairs, cfg);
                        for (size_t p = 0; p < fb_batch.size(); ++p) {
                            const size_t k = fb_cand_idx[p];
                            auto& out = cand_matches[k];
                            for (const auto& [ri, ci_local] : fb_batch[p]) {
                                const uint32_t lm_id = cands[k].lm_ids[size_t(ri)];
                                const int ci = cur_active_idx[size_t(ci_local)];
                                if (cand_matched_cur[k][size_t(ci)] || cand_matched_lms[k].contains(lm_id))
                                    continue;
                                out.emplace_back(lm_id, ci);
                                cand_matched_lms[k].insert(lm_id);
                                cand_matched_cur[k][size_t(ci)] = 1;
                            }
                        }
                    }
                }
            }
        } else {
            std::vector<DescriptorBatchItem> items;
            std::vector<DescriptorBatchPair> pairs;
            items.reserve(cands.size() + 1);
            pairs.reserve(cands.size());
            items.push_back({frame.descriptors, static_cast<uint32_t>(frame.observations.size())});
            for (const auto& cd : cands) {
                const uint32_t idx = static_cast<uint32_t>(items.size());
                items.push_back({cd.descs, static_cast<uint32_t>(cd.lm_ids.size())});
                pairs.push_back({idx, 0});
            }

            SiftMatchConfig cfg;
            cfg.max_ratio = 0.82f;
            cfg.max_distance = 0.74f;
            cfg.cross_check = true;
            cfg.min_num_matches = 8;
            const auto batch = matchSiftGpuBatch(items, pairs, cfg);
            for (size_t k = 0; k < batch.size(); ++k) {
                cand_matches[k].reserve(batch[k].size());
                for (const auto& [ri, ci] : batch[k])
                    cand_matches[k].emplace_back(cands[k].lm_ids[size_t(ri)], ci);
            }
        }

        size_t best_distinct_inliers = 0;
        size_t best_inliers = 0;
        double best_rmse = 1e9;
        SE3 best_pose;
        std::vector<std::pair<int, uint32_t>> best_obs_lms;
        auto count_distinct_lms = [](const std::vector<uint32_t>& ids, const auto& keep_fn) {
            std::unordered_set<uint32_t> uniq;
            uniq.reserve(ids.size());
            for (size_t i = 0; i < ids.size(); ++i) {
                if (keep_fn(i))
                    uniq.insert(ids[i]);
            }
            return uniq.size();
        };

        for (size_t k = 0; k < cand_matches.size(); ++k) {
            const auto& matches = cand_matches[k];
            if (matches.size() < 8)
                continue;
            const auto& cd = cands[k];
            std::vector<PnpObservation> pnp_obs;
            pnp_obs.reserve(matches.size());
            std::vector<uint32_t> match_lm_ids;
            match_lm_ids.reserve(matches.size());
            for (const auto& [lm_id, ci] : matches) {
                const auto& obs = frame.observations[size_t(ci)];
                pnp_obs.push_back({cd.lm_pos.at(lm_id), obs.rig_dir, obs.pixel, obs.sensor, ci});
                match_lm_ids.push_back(lm_id);
            }
            if (count_distinct_lms(match_lm_ids, [](size_t) { return true; }) < 8)
                continue;
            const auto pnp = solvePnpRansac(camera_, pnp_obs, 4.5, 220, 0x524546ULL ^ (frame.frame_id & 0xFFFFFFFFULL) ^ uint64_t(k));
            const size_t pnp_distinct_inliers =
                pnp.success ? count_distinct_lms(match_lm_ids, [&](size_t i) { return pnp.inliers[i] != 0; }) : 0;
            if (!pnp.success || pnp_distinct_inliers < 8)
                continue;

            std::vector<PoseOnlyObs> pose_obs;
            pose_obs.reserve(pnp_obs.size());
            for (size_t i = 0; i < pnp_obs.size(); ++i) {
                const auto& obs = frame.observations[pnp_obs[i].obs_index];
                const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
                pose_obs.push_back({pnp_obs[i].world, obs.pixel, obs.sensor, iv, !pnp.inliers[i]});
            }
            const auto opt = optimizePoseOnly(camera_, pnp.pose_cw, pose_obs, rot_prior, 10, pos_prior);
            const size_t opt_distinct_inliers =
                count_distinct_lms(match_lm_ids, [&](size_t i) { return !pose_obs[i].outlier; });
            double rot_deg = 0.0;
            const bool have_prev = (status_ == TrackingStatus::Tracking && has_prev_frame_);
            if (have_prev) {
                rot_deg = Eigen::AngleAxisd(opt.pose_cw.R * prev_frame_.pose_cw.R.transpose()).angle() * kRadToDeg;
            }
            const bool ok_fast_turn = (!have_prev || rot_deg < 60.0) && opt_distinct_inliers >= 12 && opt.rmse_px < 2.2;
            const bool ok_low_tex = (!have_prev || rot_deg < 28.0) && opt_distinct_inliers >= 8 && opt.rmse_px < 1.50;
            if (opt_distinct_inliers < 14 && !ok_fast_turn && !ok_low_tex)
                continue;
            const bool better =
                opt_distinct_inliers > best_distinct_inliers ||
                (opt_distinct_inliers == best_distinct_inliers &&
                 (opt.inliers > best_inliers || (opt.inliers == best_inliers && opt.rmse_px < best_rmse)));
            if (better) {
                best_distinct_inliers = opt_distinct_inliers;
                best_inliers = opt.inliers;
                best_rmse = opt.rmse_px;
                best_pose = opt.pose_cw;
                best_obs_lms.clear();
                for (size_t i = 0; i < pose_obs.size(); ++i) {
                    if (!pose_obs[i].outlier)
                        best_obs_lms.emplace_back(pnp_obs[i].obs_index, match_lm_ids[i]);
                }
            }
        }
        if (best_inliers == 0)
            return false;

        std::fill(frame.landmark_ids.begin(), frame.landmark_ids.end(), 0);
        for (const auto& [obs_idx, lm_id] : best_obs_lms)
            frame.landmark_ids[obs_idx] = lm_id;
        frame.pose_cw = best_pose;
        frame.pose_valid = true;
        metrics.inliers = best_inliers;
        metrics.rmse_px = best_rmse;
        return true;
    }

    bool SlamEngine::keyframeGpsLocked(const Keyframe& kf) const {
        const double dt = live_gps_anchor_.timeOffsetFor(kf.clip_id, kf.motion);
        if (!kf.cached_gps_enu_valid || kf.cached_gps_enu_dt != dt) {
            const auto p = framePositionEnu(kf.motion, dt);
            kf.cached_gps_enu_valid = true;
            kf.cached_gps_enu_dt = dt;
            kf.cached_gps_enu_has_value = p.has_value();
            if (p)
                kf.cached_gps_enu = *p;
        }
        return kf.cached_gps_enu_has_value;
    }

    const std::vector<uint32_t>& SlamEngine::nearbyKeyframesLocked(
        const Eigen::Vector3d& center, const double radius, const bool gps) {
        const auto& all = map_.keyframe_order;
        if (all.size() < 64 || !center.allFinite() || !(radius > 0) || radius > 1e6)
            return all;

        auto& grid = local_grid_;
        // Hysteresis avoids rebuilding as the median scene depth fluctuates.
        const bool rebuild = grid.generation != map_.pose_generation || grid.warp_epoch != map_.warp_epoch ||
                             grid.gps != gps || radius > 2 * grid.width || radius < 0.5 * grid.width ||
                             (gps && grid.gps_offsets != live_gps_anchor_.clip_time_offsets);
        if (rebuild) {
            grid.cells.clear();
            grid.locations.clear();
            grid.width = radius;
            grid.gps = gps;
            grid.gps_offsets = live_gps_anchor_.clip_time_offsets;
            grid.generation = map_.pose_generation;
            grid.warp_epoch = map_.warp_epoch;
        }
        using Cell = LocalKeyframeGrid::Cell;
        const auto cellFor = [&](const Eigen::Vector3d& p, Cell& cell) {
            for (int axis = 0; axis < 3; ++axis) {
                const double coord = std::floor(p[axis] / grid.width);
                if (!(std::abs(coord) < 1e9))
                    return false;
                cell[axis] = static_cast<int>(coord);
            }
            return true;
        };
        const auto refresh = [&](uint32_t id) {
            const auto kf = map_.getKeyframe(id);
            const bool include = kf && (!gps || keyframeGpsLocked(*kf));
            Cell cell{};
            if (include && !cellFor(gps ? kf->cached_gps_enu : kf->pose_cw.center(), cell))
                return false;
            if (const auto old = grid.locations.find(id); old != grid.locations.end()) {
                if (include && old->second == cell)
                    return true;
                auto bucket = grid.cells.find(old->second);
                bucket->second.erase(id);
                if (bucket->second.empty())
                    grid.cells.erase(bucket);
                grid.locations.erase(old);
            }
            if (include) {
                grid.cells[cell].insert(id);
                grid.locations.emplace(id, cell);
            }
            return true;
        };
        if (!(rebuild ? std::all_of(all.begin(), all.end(), refresh)
                      : std::all_of(map_.spatial_dirty_ids.begin(), map_.spatial_dirty_ids.end(), refresh))) {
            grid.width = 0;
            return all;
        }
        map_.spatial_dirty_ids.clear();

        Cell lo{}, hi{};
        if (!cellFor((center.array() - radius).matrix(), lo) || !cellFor((center.array() + radius).matrix(), hi))
            return all;
        auto& ids = local_grid_candidates_;
        ids.clear();
        for (int x = lo[0]; x <= hi[0]; ++x)
            for (int y = lo[1]; y <= hi[1]; ++y)
                for (int z = lo[2]; z <= hi[2]; ++z) {
                    const auto it = grid.cells.find(Cell{x, y, z});
                    if (it == grid.cells.end())
                        continue;
                    if (ids.size() + it->second.size() > all.size() / 2)
                        return all;
                    ids.insert(ids.end(), it->second.begin(), it->second.end());
                }
        // Preserve insertion order through nth_element and the landmark vote tie breaks.
        std::sort(ids.begin(), ids.end());
        return ids;
    }

    bool SlamEngine::trackLocalMap(FrameData& frame, const std::optional<RotationPrior>& rot_prior,
                                   TrackingMetrics& metrics,
                                   const std::optional<PositionPrior>& pos_prior,
                                   const bool wide_gps_search) {
        const auto t_search = Clock::now();
        std::vector<LocalMapCandidate> candidates;
        std::unordered_map<uint32_t, Eigen::Vector3d> matched_lm_pos;
        std::unordered_set<uint32_t> already_matched;
        std::unordered_set<uint64_t> already_matched_ls;
        std::unordered_map<uint32_t, unsigned> matched_sensor_count;

        unsigned active_sensors = 1u;
        if (camera_.isRig()) {
            active_sensors = 0u;
            const auto [range_begin, range_end] = camera_.activeSensorRange(frame.mono_camera_index);
            for (unsigned s = range_begin; s < range_end; ++s) {
                if (camera_.usesSensor(s))
                    ++active_sensors;
            }
            active_sensors = std::max(1u, active_sensors);
        }

        for (size_t i = 0; i < frame.landmark_ids.size(); ++i) {
            const uint32_t lm_id = frame.landmark_ids[i];
            if (lm_id == 0)
                continue;
            already_matched.insert(lm_id);
            const uint64_t ls_key = (uint64_t(lm_id) << 8) | uint64_t(frame.observations[i].sensor);
            if (already_matched_ls.insert(ls_key).second && active_sensors > 1u)
                ++matched_sensor_count[lm_id];
        }

        const bool thin_support = already_matched.size() < 35;
        // Snapshot local covisible landmarks under a short lock.
        {
            const auto t_wait = Clock::now();
            std::lock_guard lock(map_.mutex);
            metrics.map_lock_wait_ms += elapsedMs(t_wait);

            std::unordered_map<uint32_t, uint32_t> kf_votes;
            for (const uint32_t lm_id : already_matched) {
                if (const auto lm = map_.getLandmark(lm_id)) {
                    matched_lm_pos[lm_id] = lm->position;
                    for (const auto& [kf_id, oidx] : lm->observations)
                        ++kf_votes[kf_id];
                }
            }

            std::vector<std::pair<uint32_t, uint32_t>> ranked_kfs(kf_votes.begin(), kf_votes.end());
            std::sort(ranked_kfs.begin(), ranked_kfs.end(),
                      [](const auto& a, const auto& b) { return a.second > b.second; });

            std::unordered_set<uint32_t> local_kfs;
            const bool compact = camera_.isRig() && !camera_.isMultiCameraRig() && live_vi_state_.valid &&
                                 !thin_support && !wide_gps_search;
            const size_t top_direct = std::min<size_t>(compact ? 10 : 16, ranked_kfs.size());
            for (size_t i = 0; i < top_direct; ++i)
                local_kfs.insert(ranked_kfs[i].first);

            // Limit one-hop expansion separately from temporal and spatial coverage.
            const size_t expansion_limit = compact ? 16 : 26;
            for (size_t i = 0; i < std::min<size_t>(8, top_direct) && local_kfs.size() < expansion_limit; ++i) {
                if (const auto kf = map_.getKeyframe(ranked_kfs[i].first)) {
                    for (const auto& [nb_id, w] : kf->ordered_covisibles) {
                        local_kfs.insert(nb_id);
                        if (local_kfs.size() >= expansion_limit)
                            break;
                    }
                }
            }
            // Always include the 3 most recent temporal keyframes so freshly triangulated
            // landmarks during rapid low-texture turns are projected immediately.
            size_t added_recent = 0;
            for (auto it = map_.keyframe_order.rbegin();
                 it != map_.keyframe_order.rend() && added_recent < 3; ++it, ++added_recent) {
                local_kfs.insert(*it);
            }

            // When GPS telemetry is available, also include spatially nearby keyframes from
            // earlier passes/rings with compatible viewing direction so multi-orbit flights
            // lock directly onto existing landmarks and never drift or lose tracking.
            const auto frame_enu_opt =
                live_gps_anchor_.valid
                    ? framePositionEnu(frame.motion, live_gps_anchor_.timeOffsetFor(frame.clip_id, frame.motion))
                    : std::nullopt;
            if (frame_enu_opt) {
                const Eigen::Vector3d frame_enu = *frame_enu_opt;
                const Eigen::Vector3d frame_z = frame.pose_cw.R.row(2).transpose();
                const bool omnidirectional_rig = camera_.isRig() && !camera_.hasOverlappingRigSensors();
                std::vector<std::pair<double, uint32_t>> gps_kfs;
                gps_kfs.reserve(64);
                constexpr double kMaxGpsRadius = 45.0;
                constexpr double kMaxGpsDistSq = kMaxGpsRadius * kMaxGpsRadius;
                for (const uint32_t id : nearbyKeyframesLocked(frame_enu, kMaxGpsRadius, true)) {
                    const auto kf = map_.getKeyframe(id);
                    if (!kf || kf->erased)
                        continue;
                    if (!keyframeGpsLocked(*kf))
                        continue;
                    const double dist_sq = (kf->cached_gps_enu - frame_enu).squaredNorm();
                    if (dist_sq > kMaxGpsDistSq)
                        continue;
                    if (local_kfs.contains(id))
                        continue;
                    if (!omnidirectional_rig) {
                        double cos_dir = kf->pose_cw.R.row(2).dot(frame_z);
                        if (kf->motion.attitude_is_gimbal && frame.motion.attitude_is_gimbal &&
                            kf->motion.world_from_camera_attitude && frame.motion.world_from_camera_attitude) {
                            const double cos_gim = kf->motion.world_from_camera_attitude->col(2).dot(
                                frame.motion.world_from_camera_attitude->col(2));
                            if (cos_gim < 0.35)
                                continue;
                            cos_dir = std::max(cos_dir, cos_gim);
                        }
                        if (cos_dir < 0.35)
                            continue;
                    }
                    gps_kfs.emplace_back(dist_sq, id);
                }
                const size_t max_gps_kfs = wide_gps_search ? 16 : 10;
                if (gps_kfs.size() > max_gps_kfs) {
                    std::nth_element(gps_kfs.begin(), gps_kfs.begin() + std::ptrdiff_t(max_gps_kfs), gps_kfs.end());
                    gps_kfs.resize(max_gps_kfs);
                }
                for (const auto& [d, id] : gps_kfs)
                    local_kfs.insert(id);
            } else if (map_.keyframe_order.size() >= 12 && prev_median_depth_ > 1e-3) {
                // Visual spatial neighbor search: include spatially nearby earlier keyframes with
                // compatible viewing direction so multi-pass / orbit captures track directly against
                // earlier-pass landmarks in real time, preventing monocular scale drift and collapse.
                const Eigen::Vector3d frame_c = frame.pose_cw.center();
                const Eigen::Vector3d frame_z = frame.pose_cw.R.row(2).transpose();
                const double max_spatial_d = 0.85 * prev_median_depth_;
                const double max_spatial_d2 = max_spatial_d * max_spatial_d;
                std::vector<std::pair<double, uint32_t>> spatial_kfs;
                spatial_kfs.reserve(64);
                for (const uint32_t id : nearbyKeyframesLocked(frame_c, max_spatial_d, false)) {
                    if (local_kfs.contains(id))
                        continue;
                    const auto kf = map_.getKeyframe(id);
                    if (!kf || kf->erased)
                        continue;
                    const double d2 = (kf->pose_cw.center() - frame_c).squaredNorm();
                    if (!std::isfinite(d2) || d2 > max_spatial_d2)
                        continue;
                    if (!camera_.isRig() && kf->pose_cw.R.row(2).dot(frame_z) < 0.45)
                        continue;
                    spatial_kfs.emplace_back(d2, id);
                }
                const size_t max_visual_spatial_kfs = compact ? 4 : 6;
                if (spatial_kfs.size() > max_visual_spatial_kfs) {
                    std::nth_element(spatial_kfs.begin(),
                                     spatial_kfs.begin() + std::ptrdiff_t(max_visual_spatial_kfs),
                                     spatial_kfs.end());
                    spatial_kfs.resize(max_visual_spatial_kfs);
                }
                for (const auto& [d2, id] : spatial_kfs)
                    local_kfs.insert(id);
            }

            constexpr uint32_t kMaxFlatSeenLmId = 4'000'000u;
            if (++local_map_seen_gen_ == 0) {
                std::fill(local_map_seen_lm_gen_.begin(), local_map_seen_lm_gen_.end(), 0u);
                local_map_seen_gen_ = 1u;
            }
            const uint32_t seen_gen = local_map_seen_gen_;
            std::unordered_set<uint32_t> seen_lm_overflow;
            const auto mark_seen = [&](const uint32_t lm_id) -> bool {
                if (lm_id < kMaxFlatSeenLmId) {
                    if (lm_id >= local_map_seen_lm_gen_.size()) {
                        const size_t next_sz = std::min<size_t>(
                            kMaxFlatSeenLmId, std::max<size_t>(size_t(lm_id) + 1024u, local_map_seen_lm_gen_.size() * 2u));
                        local_map_seen_lm_gen_.resize(next_sz, 0u);
                    }
                    if (local_map_seen_lm_gen_[lm_id] == seen_gen)
                        return false;
                    local_map_seen_lm_gen_[lm_id] = seen_gen;
                    return true;
                }
                return seen_lm_overflow.insert(lm_id).second;
            };
            if (active_sensors <= 1u) {
                for (const uint32_t lm_id : already_matched)
                    (void)mark_seen(lm_id);
            } else {
                for (const auto& [lm_id, cnt] : matched_sensor_count) {
                    if (cnt >= active_sensors)
                        (void)mark_seen(lm_id);
                }
            }
            candidates.reserve(2500);
            for (const uint32_t kf_id : local_kfs) {
                const auto kf = map_.getKeyframe(kf_id);
                if (!kf)
                    continue;
                for (const uint32_t lm_id : kf->landmark_ids) {
                    if (lm_id == 0 || !mark_seen(lm_id))
                        continue;
                    if (const auto lm = map_.getLandmark(lm_id)) {
                        candidates.push_back({lm_id, lm->position, lm->mean_normal, lm->descriptor,
                                              lm->min_dist, lm->max_dist});
                    }
                }
            }
        }

        metrics.local_landmarks_considered = candidates.size();

        // Lock-free projection & uint8 RootSIFT matching across local map landmarks!
        const SE3 T_wc = frame.pose_cw.inverse();
        const bool is_fisheye = camera_.isFisheye(camera_.primarySensor(frame.mono_camera_index));
        const double search_radius = wide_gps_search ? (is_fisheye ? 32.0 : 26.0)
                                     : thin_support  ? (is_fisheye ? 18.0 : 14.0)
                                                     : (is_fisheye ? 14.0 : 11.0);
        // Keep strict descriptor quality when expanding a thin-support pose so repetitive
        // low-texture corners cannot corrupt an accurate 9-15 inlier PnP estimate.
        const int32_t min_match_dot = kStrictMatchDot;
        const double ratio_thresh = 0.80;
        const size_t n_obs = frame.observations.size();
        if (local_map_obs_lm_.size() < n_obs) {
            local_map_obs_lm_.resize(n_obs, 0u);
            local_map_obs_cand_.resize(n_obs, 0u);
            local_map_obs_dot_.resize(n_obs, 0);
        }
        local_map_touched_obs_.clear();
        std::vector<uint32_t> visible_lms;
        visible_lms.reserve(candidates.size() / 2);

        const auto [s_begin, s_end] = camera_.activeSensorRange(frame.mono_camera_index);
        const auto match_candidate_range = [&](const size_t c_begin, const size_t c_end, LocalMapPartitionScratch& out) {
            out.matches.clear();
            out.visible_lms.clear();
            for (size_t ci = c_begin; ci < c_end; ++ci) {
                const auto& cand = candidates[ci];
                const Eigen::Vector3d p_rig = frame.pose_cw * cand.pos;
                bool projected_any = false;
                for (unsigned s = s_begin; s < s_end; ++s) {
                    if (!camera_.usesSensor(s))
                        continue;
                    if (active_sensors > 1u && already_matched_ls.contains((uint64_t(cand.id) << 8) | uint64_t(s)))
                        continue;
                    Eigen::Vector2d uv;
                    if (!camera_.projectRig(s, p_rig, uv, true, 4.0))
                        continue;
                    const Eigen::Vector3d sensor_w = T_wc * camera_.sensorOriginInRig(s);
                    const Eigen::Vector3d view_vec = cand.pos - sensor_w;
                    const double dist = view_vec.norm();
                    if (dist < 0.35 * cand.min_dist || dist > 2.8 * cand.max_dist)
                        continue;
                    if ((view_vec / dist).dot(cand.normal) < 0.30)
                        continue;
                    projected_any = true;

                    int32_t dot = 0;
                    const int idx = searchGridForDescriptor(
                        frame, camera_.isRig() ? s : 0u, uv, search_radius, cand.desc.data(), min_match_dot,
                        ratio_thresh, true, &dot);
                    if (idx >= 0)
                        out.matches.push_back({uint32_t(idx), cand.id, dot, uint32_t(ci)});
                }
                if (projected_any && !already_matched.contains(cand.id))
                    out.visible_lms.push_back(cand.id);
            }
        };

        const size_t n_cands = candidates.size();
        const size_t parts = (n_cands >= 192) ? std::min<size_t>(8, (n_cands + 95) / 96) : 1u;
        if (local_map_partitions_.size() < parts)
            local_map_partitions_.resize(parts);
        if (parts > 1u) {
            tbb::parallel_for(size_t(0), parts, [&](const size_t part) {
                match_candidate_range(part * n_cands / parts, (part + 1) * n_cands / parts,
                                      local_map_partitions_[part]);
            });
        } else {
            match_candidate_range(0, n_cands, local_map_partitions_[0]);
        }
        for (size_t part = 0; part < parts; ++part) {
            const auto& out = local_map_partitions_[part];
            visible_lms.insert(visible_lms.end(), out.visible_lms.begin(), out.visible_lms.end());
            for (const auto& m : out.matches) {
                if (local_map_obs_lm_[m.obs_idx] == 0u) {
                    local_map_touched_obs_.push_back(m.obs_idx);
                    local_map_obs_lm_[m.obs_idx] = m.lm_id;
                    local_map_obs_dot_[m.obs_idx] = m.dot;
                    local_map_obs_cand_[m.obs_idx] = m.cand_idx;
                } else if (m.dot > local_map_obs_dot_[m.obs_idx]) {
                    local_map_obs_lm_[m.obs_idx] = m.lm_id;
                    local_map_obs_dot_[m.obs_idx] = m.dot;
                    local_map_obs_cand_[m.obs_idx] = m.cand_idx;
                }
            }
        }
        std::sort(local_map_touched_obs_.begin(), local_map_touched_obs_.end());

        // Attach new matches with 1-to-1 (landmark, sensor) uniqueness so cross-lens stereo constraints survive.
        struct BestObsForLm {
            uint32_t obs_idx = 0;
            int32_t dot = 0;
            uint32_t cand_idx = 0;
        };
        std::unordered_map<uint64_t, BestObsForLm> lm_best;
        lm_best.reserve(local_map_touched_obs_.size());
        for (const uint32_t obs_idx : local_map_touched_obs_) {
            const uint32_t lm_id = local_map_obs_lm_[obs_idx];
            const int32_t dot = local_map_obs_dot_[obs_idx];
            const uint32_t cand_idx = local_map_obs_cand_[obs_idx];
            local_map_obs_lm_[obs_idx] = 0u;
            const uint64_t key = (uint64_t(lm_id) << 8) | uint64_t(frame.observations[obs_idx].sensor);
            if (already_matched_ls.contains(key))
                continue;
            auto it = lm_best.find(key);
            if (it == lm_best.end() || dot > it->second.dot)
                lm_best[key] = {obs_idx, dot, cand_idx};
        }
        local_map_touched_obs_.clear();
        for (const auto& [key, best] : lm_best) {
            const uint32_t lm_id = static_cast<uint32_t>(key >> 8);
            frame.landmark_ids[best.obs_idx] = lm_id;
            matched_lm_pos.try_emplace(lm_id, candidates[best.cand_idx].pos);
        }

        std::vector<PoseOnlyObs> pose_obs;
        std::vector<uint32_t> obs_indices;
        pose_obs.reserve(frame.observations.size() / 4);
        obs_indices.reserve(frame.observations.size() / 4);

        for (size_t i = 0; i < frame.landmark_ids.size(); ++i) {
            const uint32_t lm_id = frame.landmark_ids[i];
            if (lm_id == 0)
                continue;
            const auto it = matched_lm_pos.find(lm_id);
            if (it == matched_lm_pos.end()) {
                frame.landmark_ids[i] = 0;
                continue;
            }
            const auto& obs = frame.observations[i];
            const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
            pose_obs.push_back({it->second, obs.pixel, obs.sensor, iv, false});
            obs_indices.push_back(uint32_t(i));
        }

        metrics.local_map_search_ms = elapsedMs(t_search);
        const auto t_opt = Clock::now();
        const auto opt = optimizePoseOnly(camera_, frame.pose_cw, pose_obs, rot_prior, 10, pos_prior);
        metrics.pose_optimize_ms += elapsedMs(t_opt);

        std::vector<uint32_t> found_lms;
        found_lms.reserve(opt.inliers);
        for (size_t i = 0; i < pose_obs.size(); ++i) {
            if (pose_obs[i].outlier) {
                frame.landmark_ids[obs_indices[i]] = 0;
            } else {
                found_lms.push_back(frame.landmark_ids[obs_indices[i]]);
            }
        }

        const size_t min_inliers = rot_prior ? 12 : 18;
        const bool have_prev = (status_ == TrackingStatus::Tracking && has_prev_frame_);
        double rot_deg = 0.0;
        if (have_prev && opt.inliers < min_inliers) {
            rot_deg = Eigen::AngleAxisd(opt.pose_cw.R * prev_frame_.pose_cw.R.transpose()).angle() * kRadToDeg;
        }
        const bool tight_bridge_ok = (!have_prev || rot_deg < 65.0) && opt.inliers >= 14 && opt.rmse_px < 2.65;
        const bool fast_turn_ok = (!have_prev || rot_deg < 48.0) && opt.inliers >= 10 && opt.rmse_px < 2.20;
        const bool low_texture_ok = (!have_prev || rot_deg < 28.0) && opt.inliers >= 8 && opt.rmse_px < 1.50;
        if (opt.inliers < min_inliers && !tight_bridge_ok && !fast_turn_ok && !low_texture_ok)
            return false;

        // Update landmark observability counters only after pose acceptance so failed retries do not erode fresh landmarks.
        {
            std::lock_guard lock(map_.mutex);
            for (const uint32_t id : visible_lms)
                if (auto lm = map_.getLandmark(id))
                    ++lm->visible_count;
            for (const uint32_t id : found_lms)
                if (auto lm = map_.getLandmark(id))
                    ++lm->found_count;
        }

        frame.pose_cw = opt.pose_cw;
        frame.pose_valid = true;
        metrics.inliers = opt.inliers;
        metrics.rmse_px = opt.rmse_px;
        return true;
    }

    bool SlamEngine::stepIsPlausible(const SE3& pose_cw, const SE3& predicted_cw, const bool imu_rot,
                                     const SE3* prev_pose_override) const {
        if (recent_steps_.size() < 8 || !(prev_median_depth_ > 0.0))
            return true;
        std::vector<double> s(recent_steps_.begin(), recent_steps_.end());
        const size_t k = (s.size() * 9) / 10;
        std::nth_element(s.begin(), s.begin() + static_cast<std::ptrdiff_t>(k), s.end());
        const double coast_mult = double(std::max<int>(1, int(coasted_frames_) + 1));
        const double max_dev = std::max(4.5 * coast_mult * s[k], 0.06 * coast_mult * prev_median_depth_);
        const double dev = (pose_cw.center() - predicted_cw.center()).norm();
        const double rot = Eigen::AngleAxisd(pose_cw.R * predicted_cw.R.transpose()).angle() * kRadToDeg;
        if (!std::isfinite(dev) || !std::isfinite(rot) || dev > max_dev || rot > (imu_rot ? 15.0 : 75.0))
            return false;
        if (has_prev_frame_ && has_velocity_) {
            const SE3& prev_pose =
                (prev_pose_override && prev_pose_override->finite()) ? *prev_pose_override : prev_frame_.pose_cw;
            const Eigen::Vector3d step = pose_cw.center() - prev_pose.center();
            const Eigen::Vector3d pred_step = predicted_cw.center() - prev_pose.center();
            const double sn = step.norm();
            const double pn = pred_step.norm();
            if (pn > 1.5 * s[k] && sn > 1.5 * s[k] && step.dot(pred_step) < -0.5 * sn * pn)
                return false;
        }
        return true;
    }

    bool SlamEngine::relocalize(FrameData& frame, TrackingMetrics& metrics, bool* matched_recent,
                                uint32_t* matched_kf_id) {
        // Vocabulary-free PlaceDatabase top-K query (strictly sorted & capped at K=6 -> ZERO stalls!).
        const auto query_sig = map_.place_db.computeSignature(frame.descriptors, frame.observations.size());
        PlaceDatabase::NeuralSignature query_neural{};
        bool has_query_neural = false;
        if (neural_place_image_fn_ || neural_place_fn_) {
            NeuralPriorOutput prio;
            if (invokeNeuralPlaceSafe(frame.frame_id, frame.neural_rgb.get(), frame.mono_camera_index,
                                      /*need_depth=*/false, prio) &&
                prio.has_place) {
                query_neural = prio.place_desc;
                has_query_neural = true;
            }
        }
        std::vector<PlaceDatabase::Candidate> cands;
        LiveViState live_vi;
        struct CandData {
            uint32_t kf_id = 0;
            bool is_recent = false;
            std::vector<uint8_t> descs;
            std::vector<uint32_t> lm_ids;
            std::unordered_map<uint32_t, Eigen::Vector3d> lm_pos;
        };
        std::vector<CandData> cand_data;

        {
            std::lock_guard lock(map_.mutex);
            live_vi = live_vi_state_;
            const size_t query_k = clip_reloc_active_ ? 16 : 6;
            const float query_min_score = clip_reloc_active_ ? 0.08f : 0.14f;
            cands = map_.place_db.query(query_sig, query_k, query_min_score);
            std::vector<PlaceDatabase::Candidate> neural_cands;
            if (has_query_neural) {
                neural_cands = map_.place_db.queryNeural(
                    query_neural, query_k, clip_reloc_active_ ? 0.48f : 0.54f);
            }
            std::vector<uint32_t> recent_ids;
            if (!clip_reloc_active_) {
                for (auto it = map_.keyframe_order.rbegin();
                     it != map_.keyframe_order.rend() && recent_ids.size() < 5; ++it) {
                    if (const auto rkf = map_.getKeyframe(*it); rkf && rkf->clip_id == frame.clip_id)
                        recent_ids.push_back(*it);
                }
            }
            const auto ordered_cand_ids = detail::recoveryCandidates(neural_cands, cands, recent_ids);
            cand_data.reserve(ordered_cand_ids.size() + (clip_reloc_active_ ? 4 : 1));
            for (const uint32_t cid : ordered_cand_ids) {
                const auto kf = map_.getKeyframe(cid);
                if (!kf)
                    continue;
                CandData cd;
                cd.kf_id = kf->id;
                cd.is_recent = std::find(recent_ids.begin(), recent_ids.end(), kf->id) != recent_ids.end();
                for (size_t i = 0; i < kf->landmark_ids.size(); ++i) {
                    const uint32_t lm_id = kf->landmark_ids[i];
                    if (lm_id == 0)
                        continue;
                    if (const auto lm = map_.getLandmark(lm_id)) {
                        const uint8_t* row = kf->descRow(i);
                        cd.descs.insert(cd.descs.end(), row, row + kRootSiftDim);
                        cd.lm_ids.push_back(lm_id);
                        cd.lm_pos[lm_id] = lm->position;
                    }
                }
                if (cd.lm_ids.size() >= 10)
                    cand_data.push_back(std::move(cd));
            }
            if (clip_reloc_active_) {
                // For cross-clip relocalization (e.g. multi-camera rigs viewing the same scene
                // from different heights/pitches), pool each top PlaceDB hit with its covisible
                // neighborhood so large viewpoint differences still find plenty of 2D-3D matches.
                const size_t n_pool = std::min<size_t>(4, cands.size());
                for (size_t pi = 0; pi < n_pool; ++pi) {
                    const auto seed_kf = map_.getKeyframe(cands[pi].keyframe_id);
                    if (!seed_kf)
                        continue;
                    CandData pooled;
                    pooled.kf_id = seed_kf->id;
                    pooled.is_recent = false;
                    std::vector<uint32_t> group = {seed_kf->id};
                    for (const uint32_t nb_id : seed_kf->topCovisibles(5))
                        group.push_back(nb_id);
                    for (const uint32_t gid : group) {
                        const auto gkf = map_.getKeyframe(gid);
                        if (!gkf)
                            continue;
                        for (size_t i = 0; i < gkf->landmark_ids.size() && pooled.lm_ids.size() < 1800; ++i) {
                            const uint32_t lm_id = gkf->landmark_ids[i];
                            if (lm_id == 0 || pooled.lm_pos.contains(lm_id))
                                continue;
                            if (const auto lm = map_.getLandmark(lm_id)) {
                                pooled.descs.insert(pooled.descs.end(), lm->descriptor.begin(), lm->descriptor.end());
                                pooled.lm_ids.push_back(lm_id);
                                pooled.lm_pos[lm_id] = lm->position;
                            }
                        }
                    }
                    if (pooled.lm_ids.size() >= 12)
                        cand_data.push_back(std::move(pooled));
                }
            } else {
                // Pool landmarks from the 5 most recent same-clip keyframes into one combined candidate
                // for fast local recovery across low-texture corners where no single KF has 15 matches.
                CandData pooled;
                pooled.is_recent = true;
                size_t pooled_kfs = 0;
                for (auto it = map_.keyframe_order.rbegin();
                     it != map_.keyframe_order.rend() && pooled_kfs < 5 && pooled.lm_ids.size() < 1500; ++it) {
                    const auto kf = map_.getKeyframe(*it);
                    if (!kf || kf->clip_id != frame.clip_id)
                        continue;
                    ++pooled_kfs;
                    if (pooled.kf_id == 0)
                        pooled.kf_id = kf->id;
                    for (size_t i = 0; i < kf->landmark_ids.size(); ++i) {
                        const uint32_t lm_id = kf->landmark_ids[i];
                        if (lm_id == 0 || pooled.lm_pos.contains(lm_id))
                            continue;
                        if (const auto lm = map_.getLandmark(lm_id)) {
                            pooled.descs.insert(pooled.descs.end(), lm->descriptor.begin(), lm->descriptor.end());
                            pooled.lm_ids.push_back(lm_id);
                            pooled.lm_pos[lm_id] = lm->position;
                        }
                    }
                }
                if (pooled.lm_ids.size() >= 12)
                    cand_data.push_back(std::move(pooled));
            }
        }

        metrics.relocalization_candidates = cand_data.size();
        if (cand_data.empty())
            return false;

        // ONE batched GPU call across all candidates!
        std::vector<DescriptorBatchItem> items;
        std::vector<DescriptorBatchPair> pairs;
        items.reserve(cand_data.size() + 1);
        pairs.reserve(cand_data.size());
        items.push_back({frame.descriptors, static_cast<uint32_t>(frame.observations.size())});
        for (const auto& cd : cand_data) {
            const uint32_t idx = static_cast<uint32_t>(items.size());
            items.push_back({cd.descs, static_cast<uint32_t>(cd.lm_ids.size())});
            pairs.push_back({idx, 0});
        }

        const bool low_texture_frame = frame.observations.size() < 420;
        const size_t min_reloc_matches = low_texture_frame ? 9 : 13;
        SiftMatchConfig cfg;
        cfg.max_ratio = 0.80f;
        cfg.max_distance = 0.72f;
        cfg.cross_check = true;
        cfg.min_num_matches = static_cast<uint32_t>(min_reloc_matches);
        const auto batch = matchSiftGpuBatch(items, pairs, cfg);

        struct BestReloc {
            bool valid = false;
            bool is_recent = false;
            uint32_t kf_id = 0;
            SE3 pose_cw;
            size_t inliers = 0;
            double rmse_px = 1e9;
            std::vector<std::pair<int, uint32_t>> obs_lms;
        };
        BestReloc best_recent;
        BestReloc best_global;

        const bool use_vi = live_vi.valid && live_vi.clip_id == frame.clip_id &&
                            frame.motion.source && frame.motion.source == live_vi.imu_src;
        const Eigen::Vector3d vi_bg = use_vi ? live_vi.gyro_bias : Eigen::Vector3d::Zero();
        const double vi_shift = use_vi ? live_vi.timeshift_s : 0.0;

        for (size_t k = 0; k < batch.size(); ++k) {
            const auto& matches = batch[k];
            if (matches.size() < min_reloc_matches)
                continue;
            const auto& cd = cand_data[k];
            std::vector<PnpObservation> pnp_obs;
            std::vector<uint32_t> match_lm_ids;
            pnp_obs.reserve(matches.size());
            match_lm_ids.reserve(matches.size());
            for (const auto& [ki, ci] : matches) {
                const uint32_t lm_id = cd.lm_ids[ki];
                const auto& obs = frame.observations[ci];
                pnp_obs.push_back({cd.lm_pos.at(lm_id), obs.rig_dir, obs.pixel, obs.sensor, ci});
                match_lm_ids.push_back(lm_id);
            }
            const auto pnp = solvePnpRansac(camera_, pnp_obs, 3.5, 220, 0x52454CULL ^ (frame.frame_id & 0xFFFFFFFFULL) ^ cd.kf_id);
            if (!pnp.success || pnp.inlier_count < min_reloc_matches)
                continue;

            std::vector<PoseOnlyObs> pose_obs;
            pose_obs.reserve(pnp_obs.size());
            for (size_t i = 0; i < pnp_obs.size(); ++i) {
                const auto& obs = frame.observations[pnp_obs[i].obs_index];
                const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
                pose_obs.push_back({pnp_obs[i].world, obs.pixel, obs.sensor, iv, !pnp.inliers[i]});
            }
            const auto opt = optimizePoseOnly(camera_, pnp.pose_cw, pose_obs, std::nullopt, 10);
            bool spread_ok = true;
            if (!cd.is_recent && opt.inliers >= 10) {
                double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0;
                size_t cnt = 0;
                for (size_t i = 0; i < pose_obs.size(); ++i) {
                    if (pose_obs[i].outlier)
                        continue;
                    const double px = pose_obs[i].pixel.x();
                    const double py = pose_obs[i].pixel.y();
                    sx += px;
                    sy += py;
                    sxx += px * px;
                    syy += py * py;
                    ++cnt;
                }
                if (cnt > 0) {
                    const double mx = sx / double(cnt);
                    const double my = sy / double(cnt);
                    const double std_sum = std::sqrt(std::max(0.0, sxx / double(cnt) - mx * mx)) +
                                           std::sqrt(std::max(0.0, syy / double(cnt) - my * my));
                    const double res_scale = spreadScale(camera_, camera_.primarySensor(frame.mono_camera_index));
                    spread_ok = std_sum >= 120.0 * res_scale;
                }
            }
            bool imu_recent_rot_ok = false;
            if (cd.is_recent && last_confirmed_ && frame.motion.rotation_enabled &&
                last_confirmed_->motion.rotation_enabled) {
                if (auto gap = integrateRelativeRotation(
                        last_confirmed_->motion, frame.motion, vi_bg, 10.0, vi_shift)) {
                    if (use_vi) {
                        const Eigen::Matrix3d R_delta = live_vi.R_rig_imu * live_vi.imu_src->rig_from_imu.transpose();
                        gap->current_from_previous =
                            R_delta * gap->current_from_previous * R_delta.transpose();
                    }
                    const Eigen::Matrix3d R_expected =
                        gap->current_from_previous * last_confirmed_->pose_cw.R;
                    const double dev_deg =
                        Eigen::AngleAxisd(opt.pose_cw.R * R_expected.transpose()).angle() * kRadToDeg;
                    imu_recent_rot_ok = dev_deg <= std::max(3.5, 3.0 * gap->sigma_rad * kRadToDeg);
                }
            }
            const bool accepted = cd.is_recent
                                      ? ((opt.inliers >= 15 && opt.rmse_px < 2.1) ||
                                         (imu_recent_rot_ok && opt.inliers >= 14 && opt.rmse_px < 2.8) ||
                                         (low_texture_frame && opt.inliers >= 10 && opt.rmse_px < 1.65))
                                      : (spread_ok &&
                                         (clip_reloc_active_
                                              ? ((opt.inliers >= 16 && opt.rmse_px < 2.2) ||
                                                 (low_texture_frame && opt.inliers >= 12 && opt.rmse_px < 1.85))
                                              : (opt.inliers >= 20 && opt.rmse_px < 1.9)));
            if (accepted) {
                BestReloc& target = cd.is_recent ? best_recent : best_global;
                if (!target.valid || opt.inliers > target.inliers ||
                    (opt.inliers == target.inliers && opt.rmse_px < target.rmse_px)) {
                    target.valid = true;
                    target.is_recent = cd.is_recent;
                    target.kf_id = cd.kf_id;
                    target.pose_cw = opt.pose_cw;
                    target.inliers = opt.inliers;
                    target.rmse_px = opt.rmse_px;
                    target.obs_lms.clear();
                    for (size_t i = 0; i < pose_obs.size(); ++i) {
                        if (!pose_obs[i].outlier)
                            target.obs_lms.emplace_back(pnp_obs[i].obs_index, match_lm_ids[i]);
                    }
                }
            }
        }

        // Prefer recent-keyframe recovery during in-tracking recovery so an old place hit cannot preempt it.
        const BestReloc* chosen = nullptr;
        if (!clip_reloc_active_ && best_recent.valid) {
            chosen = &best_recent;
        } else if (best_global.valid && (!best_recent.valid || best_global.inliers > best_recent.inliers ||
                                         (best_global.inliers == best_recent.inliers &&
                                          best_global.rmse_px < best_recent.rmse_px))) {
            chosen = &best_global;
        } else if (best_recent.valid) {
            chosen = &best_recent;
        }
        if (!chosen)
            return false;

        std::fill(frame.landmark_ids.begin(), frame.landmark_ids.end(), 0);
        for (const auto& [obs_idx, lm_id] : chosen->obs_lms)
            frame.landmark_ids[obs_idx] = lm_id;
        frame.pose_cw = chosen->pose_cw;
        frame.pose_valid = true;
        if (matched_recent)
            *matched_recent = chosen->is_recent;
        if (matched_kf_id)
            *matched_kf_id = chosen->kf_id;
        metrics.inliers = chosen->inliers;
        metrics.rmse_px = chosen->rmse_px;
        return true;
    }

    bool SlamEngine::shouldInsertKeyframe(const FrameData& frame, const size_t inliers,
                                          const size_t klt_seed_count,
                                          const size_t frames_since_kf_override) const {
        const size_t eff_frames_since_kf =
            frames_since_kf_override > 0 ? frames_since_kf_override : frames_since_kf_;
        if (eff_frames_since_kf == 0 || reloc_probation_ > 0)
            return false;
        // Avoid overwhelming mapper queue on realtime high-support KFs, but NEVER drop KFs
        // in offline mode or when tracking support is thin.
        if (config_.allow_load_shedding && inliers >= 65) {
            std::lock_guard lock(const_cast<std::mutex&>(map_queue_mutex_));
            if (map_queue_.size() >= 3)
                return false;
        }
        if (eff_frames_since_kf < 3 && inliers >= 50)
            return false;

        SE3 last_kf_pose;
        size_t ref_landmarks = 0;
        bool vi_locked = false;
        double median_depth = 1.0;
        {
            std::lock_guard lock(map_.mutex);
            vi_locked = live_vi_state_.valid;
            const auto last_kf = map_.getKeyframe(last_kf_id_);
            if (!last_kf)
                return true;
            if (last_kf->clip_id != frame.clip_id)
                return true;
            last_kf_pose = last_kf->pose_cw;
            for (const uint32_t id : last_kf->landmark_ids)
                if (id != 0)
                    ++ref_landmarks;

            std::vector<double> depths;
            depths.reserve(inliers);
            for (const uint32_t lm_id : frame.landmark_ids) {
                if (lm_id == 0)
                    continue;
                if (const auto lm = map_.getLandmark(lm_id)) {
                    const double d = (frame.pose_cw * lm->position).norm();
                    if (std::isfinite(d) && d > 1e-3)
                        depths.push_back(d);
                }
            }
            if (!depths.empty())
                median_depth = medianOf(std::move(depths));
        }

        const double trans = (frame.pose_cw.center() - last_kf_pose.center()).norm();
        const double rot_deg = Eigen::AngleAxisd(frame.pose_cw.R * last_kf_pose.R.transpose()).angle() * kRadToDeg;
        const double dt = frame.timestamp - last_kf_time_;

        // Doorway / blind-corner bootstrap: when support is thin (< 50 inliers) right after entering
        // a new room, admit a consecutive keyframe once there is real parallax baseline so the new
        // room triangulates immediately before the entry doorway disappears.
        if (eff_frames_since_kf < 3) {
            if (inliers < 35 && (trans > 0.012 * median_depth || rot_deg > 8.0))
                return true;
            return inliers < 50 && (trans > 0.025 * median_depth || rot_deg > 15.0);
        }

        // Keep a denser motion baseline until visual-inertial alignment has converged.
        const bool dense_vi_rig =
            camera_.isRig() && !config_.allow_load_shedding &&
            frame.motion.source && frame.motion.source->has_calibrated_accel;
        // Use the same overlap threshold in the late-frame fallback below.
        // Once VI is locked, geometric motion/rotation/cadence gates drive KF density;
        // a lower KLT overlap floor avoids false KeyframeDue SIFT fallbacks mid-streak.
        const double klt_overlap_ratio = dense_vi_rig ? (vi_locked ? 0.22 : 0.34) : 0.44;
        if (dense_vi_rig) {
            if (inliers < 45 && (trans > 0.015 * median_depth || rot_deg > 7.0))
                return true;
            const size_t vi_ref =
                klt_seed_count > 0 ? std::min(ref_landmarks, klt_seed_count) : ref_landmarks;
            const double vi_overlap_ratio = klt_seed_count > 0 ? klt_overlap_ratio : 0.55;
            const bool vi_moved = trans > (vi_locked ? 0.135 : 0.13) * median_depth;
            const bool vi_turned = rot_deg > (vi_locked ? 15.5 : 15.0);
            const bool vi_overlap = vi_ref > 0 && inliers < size_t(vi_overlap_ratio * double(vi_ref));
            const bool vi_cadence =
                dt >= (vi_locked ? 0.36 : 0.35) && (trans > 0.03 * median_depth || rot_deg > 6.0);
            if (vi_moved || vi_turned || vi_overlap || vi_cadence)
                return true;
        }

        // Bounded map reuse on revisits: when tracking is already strongly locked onto an
        // existing earlier keyframe in the map from virtually the same viewpoint, reuse the
        // existing map instead of growing keyframes linearly with revisit duration.
        const double area_s = kltAreaScale(camera_, camera_.primarySensor(frame.mono_camera_index));
        const size_t reuse_min_inliers =
            (klt_seed_count > 0 && area_s < 1.0)
                ? static_cast<size_t>(std::clamp(std::lround(110.0 * area_s), 55L, 110L))
                : 110u;
        const size_t reuse_min_votes =
            (klt_seed_count > 0 && area_s < 1.0)
                ? static_cast<size_t>(std::clamp(std::lround(70.0 * area_s), 35L, 70L))
                : 70u;
        if (!dense_vi_rig && inliers >= reuse_min_inliers && eff_frames_since_kf >= 3 && last_kf_id_ > 12) {
            std::lock_guard lock(map_.mutex);
            std::unordered_map<uint32_t, uint32_t> cov_votes;
            for (const uint32_t lm_id : frame.landmark_ids) {
                if (lm_id == 0)
                    continue;
                if (const auto lm = map_.getLandmark(lm_id)) {
                    for (const auto& [kid, _oidx] : lm->observations) {
                        if (kid + 8 < last_kf_id_)
                            ++cov_votes[kid];
                    }
                }
            }
            for (const auto& [kid, v] : cov_votes) {
                if (v < reuse_min_votes)
                    continue;
                const auto ekf = map_.getKeyframe(kid);
                if (!ekf || ekf->erased || ekf->clip_id != frame.clip_id ||
                    ekf->mono_camera_index != frame.mono_camera_index)
                    continue;
                const double d_ex = (frame.pose_cw.center() - ekf->pose_cw.center()).norm();
                const double r_ex =
                    Eigen::AngleAxisd(frame.pose_cw.R * ekf->pose_cw.R.transpose()).angle() * kRadToDeg;
                if (d_ex < 0.12 * median_depth && r_ex < 15.0)
                    return false;
            }
        }

        // On low-fps / subsampled sequences, thin support, or rapid turns, admit a keyframe
        // as soon as real geometric motion occurs instead of flooding zero-motion KFs.
        // Use the fixed KLT seed budget, capped by the post-keyframe SIFT count when available.
        const size_t effective_ref =
            klt_seed_count > 0 ? std::min(ref_landmarks, klt_seed_count) : ref_landmarks;
        const double rapid_drop_ratio = klt_seed_count > 0 ? 0.38 : 0.45;
        const double low_overlap_ratio = klt_seed_count > 0 ? klt_overlap_ratio : 0.55;
        if (eff_frames_since_kf < 9) {
            if (inliers < 40 && (trans > 0.015 * median_depth || rot_deg > 7.0))
                return true;
            if (inliers < 55 && eff_frames_since_kf >= 5 && (trans > 0.03 * median_depth || rot_deg > 10.0))
                return true;
            const bool rapid_turn = rot_deg > 18.0;
            const bool rapid_shift = trans > 0.16 * median_depth;
            const bool rapid_drop =
                effective_ref > 0 && inliers < size_t(rapid_drop_ratio * double(effective_ref));
            return rapid_turn || rapid_shift || rapid_drop;
        }

        const bool low_overlap =
            effective_ref > 0 && inliers < size_t(low_overlap_ratio * double(effective_ref));
        const bool moved_enough = trans > 0.16 * median_depth;
        const bool rotated_enough = rot_deg > 18.0 && (trans > 0.02 * median_depth || dt >= 0.45);
        const bool time_coverage = dt >= 1.25 && (trans > 0.04 * median_depth || rot_deg > 10.0);
        const size_t low_count_thr =
            klt_seed_count > 0 ? static_cast<size_t>(std::clamp(std::lround(75.0 * area_s), 40L, 75L)) : 75u;
        const bool low_count = inliers < low_count_thr && trans > 0.025 * median_depth;

        return low_overlap || moved_enough || rotated_enough || time_coverage || low_count;
    }

    bool SlamEngine::insertKeyframe(FrameData& frame, const std::optional<uint64_t> expected_warp_epoch,
                                    const bool stable_tracking) {
        if (frame.motion.position_enu.has_value() ||
            (frame.motion.gps_track && !frame.motion.gps_track->samples.empty())) {
            has_any_gps_telemetry_.store(true, std::memory_order_release);
        }
        // Only steady offline rig tracking may run ahead of local BA. Keep
        // synchronous triangulation and drain on both sides of sensitive jobs.
        const bool offline_rig = camera_.isRig() && !config_.deterministic_ordered_mapping &&
                                 !config_.allow_load_shedding;
        bool overlap = false;
        std::optional<SE3> ref_pose_before;
        constexpr size_t kRigQueueLimit = 2;
        if (offline_rig) {
            {
                std::lock_guard lock(map_.mutex);
                const auto ref = map_.getKeyframe(frame.ref_keyframe_id);
                if (ref)
                    ref_pose_before = ref->pose_cw;
                const size_t next_count = map_.numKeyframes() + 1;
                const bool vi_pending = !early_vi_rescaled_ && frame.motion.source &&
                                        frame.motion.source->has_calibrated_accel &&
                                        next_early_vi_kf_attempt_ <= 200;
                const bool stereo_pending = camera_.maxPairwiseBaseline() >= 0.10 &&
                                            !early_stereo_scale_confirmed_ && !early_stereo_warned_ && !early_vi_rescaled_;
                overlap = stable_tracking && ref && next_count > 10 && !vi_pending && !stereo_pending &&
                          !reloc_probation_ && !pending_reloc_bridge_.pre_kf_id &&
                          expected_warp_epoch && map_.warp_epoch == *expected_warp_epoch &&
                          last_rig_admission_epoch_ == map_.warp_epoch;
            }
            std::stop_callback wake_on_stop(stop_, [&] {
                std::lock_guard lock(map_queue_mutex_);
                map_queue_cv_.notify_all();
            });
            {
                std::unique_lock lock(map_queue_mutex_);
                map_queue_cv_.wait(lock, [&] {
                    if (mapper_pause_req_)
                        overlap = false;
                    return mapper_stop_ || stop_.stop_requested() ||
                           worker_failed_.load(std::memory_order_acquire) ||
                           (!mapper_pause_req_ && (overlap ? map_queue_.size() < kRigQueueLimit
                                                           : map_queue_.empty() && !mapper_busy_));
                });
                if (mapper_stop_ && !worker_failed_.load(std::memory_order_acquire))
                    return false;
            }
            rethrowWorkerErrorIfAny();
            if (stop_.stop_requested())
                return false;
        }
        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = frame.frame_id;
        kf->clip_id = frame.clip_id;
        kf->mono_camera_index = frame.mono_camera_index;
        kf->timestamp = frame.timestamp;
        kf->source_local_timestamp = frame.source_local_timestamp;
        kf->source_pts = frame.source_pts;
        kf->video_stream_index = frame.video_stream_index;
        kf->source_video_path = frame.source_video_path;
        kf->source_image_path = frame.source_image_path;
        kf->source_mask_path = frame.source_mask_path;
        kf->display_rotation = frame.display_rotation;
        kf->source_image_width = frame.source_image_width;
        kf->source_image_height = frame.source_image_height;
        kf->sharpness = frame.sharpness;
        kf->pose_cw = frame.pose_cw;
        kf->observations = frame.observations;
        kf->descriptors = frame.descriptors;
        kf->grids = frame.grids;
        kf->landmark_ids.assign(kf->observations.size(), 0);
        kf->motion = frame.motion;
        kf->sensor_subframe_R = frame.sensor_subframe_R;
        if (camera_.isRig() && camera_.maxPairwiseBaseline() >= 0.10) {
            // Compute lazy cross-lens stereo partners only on keyframes when frontend skipped them.
            populateStereoPartners(kf->observations, kf->descriptors, kf->sensor_subframe_R);
        }
        kf->place_sig = map_.place_db.computeSignature(kf->descriptors, kf->observations.size());
        const bool has_neural_cb = static_cast<bool>(neural_place_image_fn_ || neural_place_fn_);
        bool need_sync_neural = config_.deterministic_ordered_mapping;
        if (!need_sync_neural && has_neural_cb) {
            std::lock_guard lock(map_.mutex);
            need_sync_neural = (map_.next_kf_id <= 10);
        }
        const bool neural_attempted = (has_neural_cb && need_sync_neural);
        if (neural_attempted) {
            NeuralPriorOutput prio;
            if (invokeNeuralPlaceSafe(kf->frame_id, frame.neural_rgb.get(), kf->mono_camera_index,
                                      /*need_depth=*/!camera_.isRig(), prio))
                applyNeuralPriorToKeyframe(*kf, prio);
        }

        std::unique_lock warp_lock(rig_warp_mutex_, std::defer_lock);
        if (offline_rig)
            warp_lock.lock();
        uint32_t new_kf_id = 0;
        {
            std::lock_guard lock(map_.mutex);
            if (expected_warp_epoch && map_.warp_epoch != *expected_warp_epoch) {
                deferred_kf_insertions_.fetch_add(1, std::memory_order_relaxed);
                LOG_DEBUG("Keyframe insertion deferred at frame {} (map warp_epoch {} -> {})",
                          frame.frame_id, *expected_warp_epoch, map_.warp_epoch);
                return false;
            }
            // BA may have committed during the queue wait or feature preparation.
            // Rebase and validate under the same lock as publication.
            if (offline_rig) {
                last_rig_admission_epoch_ = map_.warp_epoch;
                if (const auto ref = map_.getKeyframe(frame.ref_keyframe_id); ref && ref_pose_before) {
                    const SE3 updated = frame.pose_cw * ref_pose_before->inverse() * ref->pose_cw;
                    if (updated.finite())
                        kf->pose_cw = frame.pose_cw = updated;
                }
                for (auto& id : frame.landmark_ids)
                    if (id && !map_.getLandmark(id))
                        id = 0;
            }
            if (const auto previous = map_.getKeyframe(last_kf_id_); previous && previous->clip_id == kf->clip_id)
                kf->map_units_per_meter = previous->map_units_per_meter;
            auto added = map_.addKeyframe(kf);
            new_kf_id = added->id;
            for (size_t i = 0; i < frame.landmark_ids.size(); ++i) {
                const uint32_t lm_id = frame.landmark_ids[i];
                if (lm_id != 0)
                    map_.addObservation(new_kf_id, uint32_t(i), lm_id);
            }
            // Also triangulate cross-lens stereo pairs on wide-baseline calibrated rigs.
            // Defer on unconfirmed wide-baseline fallback maps so mixed-scale stereo landmarks
            // cannot warp early KFs before runEarlyStereoMetricRescale() fires.
            if (!(camera_.isRig() && camera_.maxPairwiseBaseline() >= 0.10 &&
                  !early_stereo_scale_confirmed_ && !early_stereo_warned_ && !early_vi_rescaled_)) {
                triangulateKeyframeStereo(added, &frame);
            }
            map_.updateCovisibility(new_kf_id);
            // Update the trajectory record just pushed for this frame to reference its own KF.
            map_.rebindLastTrajectoryKeyframe(frame.frame_id, new_kf_id);
            map_.bumpGeometryVersion();
        }

        frame.ref_keyframe_id = new_kf_id;
        last_kf_id_ = new_kf_id;
        last_kf_clip_id_ = frame.clip_id;
        last_kf_time_ = frame.timestamp;
        last_tracked_ref_kf_ = new_kf_id;
        frames_since_kf_ = 0;

        RelocBridgeJob bridge_to_run;
        if (pending_reloc_bridge_.pre_kf_id != 0 && config_.enable_loop_closure) {
            bridge_to_run = pending_reloc_bridge_;
            bridge_to_run.post_kf_id = new_kf_id;
            pending_reloc_bridge_ = {};
        }

        if (config_.deterministic_ordered_mapping) {
            processKeyframeMapping(new_kf_id, /*skip_triangulation=*/false, /*pre_tri_warp_epoch=*/0,
                                   /*neural_attempted=*/neural_attempted,
                                   frame.neural_rgb.get(), frame.mono_camera_index);
            if (bridge_to_run.pre_kf_id != 0)
                checkRelocBridge(bridge_to_run);
            if (config_.enable_loop_closure)
                checkLoopClosure(new_kf_id);
            std::lock_guard lock(map_.mutex);
            if (const auto mapped_kf = map_.getKeyframe(new_kf_id)) {
                frame.pose_cw = mapped_kf->pose_cw;
                frame.landmark_ids = mapped_kf->landmark_ids;
            }
        } else {
            size_t frame_inliers = 0;
            for (const uint32_t lm_id : frame.landmark_ids)
                if (lm_id != 0)
                    ++frame_inliers;
            double rot_from_prev_deg = 0.0;
            if (has_prev_frame_) {
                rot_from_prev_deg =
                    Eigen::AngleAxisd(frame.pose_cw.R * prev_frame_.pose_cw.R.transpose()).angle() * kRadToDeg;
            }
            // On multi-camera rigs or when tracking support is thin / rotating rapidly,
            // triangulate new landmarks synchronously (~2-8 ms on GPU) so the very next frame
            // tracks them and async Local BA never causes keyframe bloat.
            bool sync_triangulated = false;
            uint64_t sync_tri_warp = 0;
            if (new_kf_id > 10 && (camera_.isRig() || frame_inliers < 90 || rot_from_prev_deg > 18.0)) {
                {
                    std::lock_guard lock(map_.mutex);
                    sync_tri_warp = map_.warp_epoch;
                }
                sync_triangulated = preTriangulateKeyframe(new_kf_id, sync_tri_warp);
                std::lock_guard lock(map_.mutex);
                if (map_.warp_epoch == sync_tri_warp) {
                    if (const auto mapped_kf = map_.getKeyframe(new_kf_id)) {
                        frame.landmark_ids = mapped_kf->landmark_ids;
                        if (offline_rig)
                            frame.pose_cw = mapped_kf->pose_cw;
                    }
                }
            }
            if (warp_lock.owns_lock())
                warp_lock.unlock();
            {
                std::stop_callback wake_on_stop(stop_, [&] {
                    std::lock_guard lock(map_queue_mutex_);
                    map_queue_cv_.notify_all();
                });
                const size_t max_queued_kfs = config_.allow_load_shedding ? 4u : (overlap ? kRigQueueLimit : 1u);
                std::unique_lock lock(map_queue_mutex_);
                map_queue_cv_.wait(lock, [&] {
                    return mapper_stop_ || stop_.stop_requested() ||
                           worker_failed_.load(std::memory_order_acquire) ||
                           map_queue_.size() < max_queued_kfs;
                });
                if (!mapper_stop_ && !stop_.stop_requested() &&
                    !worker_failed_.load(std::memory_order_acquire)) {
                    if (bridge_to_run.pre_kf_id != 0)
                        pending_mapped_bridges_[new_kf_id] = bridge_to_run;
                    map_queue_.push_back(MapJob{new_kf_id, sync_triangulated, sync_tri_warp, neural_attempted,
                                                frame.neural_rgb, frame.mono_camera_index});
                }
            }
            map_queue_cv_.notify_all();
            // Bootstrap, recovery and scale qualification consume the mapped pose.
            if (new_kf_id <= 10 || (offline_rig && !overlap)) {
                std::stop_callback wake_on_stop(stop_, [&] {
                    std::lock_guard lock(map_queue_mutex_);
                    map_queue_cv_.notify_all();
                });
                {
                    std::unique_lock lock(map_queue_mutex_);
                    map_queue_cv_.wait(lock, [&] {
                        return mapper_stop_ || stop_.stop_requested() ||
                               worker_failed_.load(std::memory_order_acquire) ||
                               (map_queue_.empty() && !mapper_busy_);
                    });
                }
                rethrowWorkerErrorIfAny();
                std::lock_guard lock(map_.mutex);
                if (const auto mapped_kf = map_.getKeyframe(new_kf_id)) {
                    frame.pose_cw = mapped_kf->pose_cw;
                    frame.landmark_ids = mapped_kf->landmark_ids;
                }
            }
        }
        maybeLogTrackingProgress(/*force=*/false);
        return true;
    }

    void SlamEngine::maybeLogTrackingProgress(const bool force) {
        if (config_.quiet_logs && !force)
            return;

        size_t num_kfs = 0;
        size_t num_lms = 0;
        {
            std::lock_guard lock(map_.mutex);
            num_kfs = map_.numKeyframes();
            num_lms = map_.numLandmarks();
        }
        if (num_kfs == 0)
            return;

        const auto now = Clock::now();
        if (tracking_start_time_ == Clock::time_point{}) {
            tracking_start_time_ = now;
            last_tracking_log_time_ = now;
        }
        if (!force) {
            const double since_last_s = std::chrono::duration<double>(now - last_tracking_log_time_).count();
            const bool kf_milestone = num_kfs > last_tracking_log_kfs_ && (num_kfs - last_tracking_log_kfs_) >= 250;
            const bool time_milestone = num_kfs > last_tracking_log_kfs_ && since_last_s >= 30.0;
            if (!kf_milestone && !time_milestone)
                return;
        }

        last_tracking_log_time_ = now;
        last_tracking_log_kfs_ = num_kfs;

        const double elapsed_s = std::chrono::duration<double>(now - tracking_start_time_).count();
        const size_t frames = processed_frames_.load(std::memory_order_relaxed);
        const double fps = elapsed_s > 1e-3 ? static_cast<double>(frames) / elapsed_s : 0.0;
        const size_t loops_applied = loop_closures_.load(std::memory_order_relaxed);
        const size_t loops_rejected = loop_rejections_.load(std::memory_order_relaxed);
        const size_t deferred_kfs = deferred_kf_insertions_.load(std::memory_order_relaxed);

        std::string extra;
        if (loops_rejected > 0)
            extra += std::format(", {} rejected", loops_rejected);
        if (has_loop_scale_.load(std::memory_order_relaxed))
            extra += std::format(", scale={:.3f}", last_loop_scale_.load(std::memory_order_relaxed));
        if (deferred_kfs > 0)
            extra += std::format(", deferred_kfs={}", deferred_kfs);

        if (force) {
            if (config_.quiet_logs) {
                LOG_DEBUG("SLAM tracking complete: {} KFs, {} landmarks, {} frames in {:.1f}s ({:.1f} fps), loops={} applied{}",
                          num_kfs, num_lms, frames, elapsed_s, fps, loops_applied, extra);
            } else {
                LOG_INFO("SLAM tracking complete: {} KFs, {} landmarks, {} frames in {:.1f}s ({:.1f} fps), loops={} applied{}",
                         num_kfs, num_lms, frames, elapsed_s, fps, loops_applied, extra);
            }
        } else {
            LOG_INFO("SLAM tracking: {} KFs, {} landmarks ({} frames, {:.1f} fps, loops={} applied{})",
                     num_kfs, num_lms, frames, fps, loops_applied, extra);
        }
    }

    void SlamEngine::mappingLoop() {
        try {
            for (;;) {
                MapJob job;
                {
                    std::unique_lock lock(map_queue_mutex_);
                    mapper_busy_ = false;
                    map_queue_cv_.notify_all();
                    if (mapper_pause_req_) {
                        mapper_paused_ = true;
                        map_queue_cv_.notify_all();
                        map_queue_cv_.wait(lock, [&] { return !mapper_pause_req_ || mapper_stop_; });
                        mapper_paused_ = false;
                    }
                    if (mapper_stop_)
                        break;
                    map_queue_cv_.wait(lock, [&] {
                        return mapper_stop_ || mapper_pause_req_ || !map_queue_.empty();
                    });
                    if (mapper_stop_)
                        break;
                    if (mapper_pause_req_ || map_queue_.empty())
                        continue;
                    job = std::move(map_queue_.front());
                    map_queue_.pop_front();
                    mapper_busy_ = true;
                    map_queue_cv_.notify_all();
                }

                if (!stop_.stop_requested()) {
                    if (mapper_fault_hook_)
                        mapper_fault_hook_();
                    processKeyframeMapping(job.kf_id, job.pre_triangulated, job.pre_triangulated_warp_epoch,
                                           job.neural_attempted, job.neural_rgb.get(), job.mono_camera_index);
                    RelocBridgeJob mapped_bridge;
                    {
                        std::lock_guard lock(map_queue_mutex_);
                        if (auto it = pending_mapped_bridges_.find(job.kf_id); it != pending_mapped_bridges_.end()) {
                            mapped_bridge = it->second;
                            pending_mapped_bridges_.erase(it);
                        }
                    }
                    if (config_.enable_loop_closure && !stop_.stop_requested() &&
                        !worker_failed_.load(std::memory_order_acquire)) {
                        {
                            std::lock_guard lock(loop_queue_mutex_);
                            if (!loop_stop_) {
                                if (mapped_bridge.pre_kf_id != 0)
                                    reloc_bridge_queue_.push_back(mapped_bridge);
                                loop_queue_.push_back(job.kf_id);
                            }
                        }
                        loop_queue_cv_.notify_all();
                    }
                }
            }
            std::lock_guard lock(map_queue_mutex_);
            mapper_busy_ = false;
            mapper_paused_ = true;
            map_queue_cv_.notify_all();
        } catch (...) {
            // LFS-CENSUS-OK(empty-catch): worker exception boundary captures error and wakes all waiters cleanly
            recordWorkerException(std::current_exception(), "mapper");
        }
    }

    void SlamEngine::processKeyframeMapping(const uint32_t kf_id, const bool skip_triangulation,
                                            const uint64_t pre_tri_warp_epoch,
                                            const bool neural_attempted,
                                            const core::Tensor* neural_rgb,
                                            const uint8_t mono_camera_index) {
        if (!neural_attempted && (neural_place_image_fn_ || neural_place_fn_) && !stop_.stop_requested()) {
            uint64_t fid = 0;
            uint8_t cam_idx = mono_camera_index;
            bool need_neural = false;
            {
                std::lock_guard lock(map_.mutex);
                if (const auto kf = map_.getKeyframe(kf_id); kf && !kf->erased) {
                    need_neural = !kf->has_neural_place_sig && !kf->has_mono_depth;
                    fid = kf->frame_id;
                    cam_idx = kf->mono_camera_index;
                }
            }
            if (need_neural) {
                NeuralPriorOutput prio;
                if (invokeNeuralPlaceSafe(fid, neural_rgb, cam_idx, /*need_depth=*/!camera_.isRig(), prio)) {
                    std::lock_guard lock(map_.mutex);
                    if (const auto kf = map_.getKeyframe(kf_id); kf && !kf->erased) {
                        applyNeuralPriorToKeyframe(*kf, prio);
                        if (kf->has_neural_place_sig)
                            map_.place_db.addNeural(kf->id, kf->neural_place_sig);
                    }
                }
            }
        }

        std::unique_lock mapping_lock(rig_mapping_mutex_, std::defer_lock);
        if (asyncRigMapping())
            mapping_lock.lock();
        uint64_t snap_warp = 0;
        bool adaptive_ba = false;
        {
            std::lock_guard lock(map_.mutex);
            snap_warp = map_.warp_epoch;
            adaptive_ba = offlineRigWithFinalBA() && !camera_.isMultiCameraRig() && live_vi_state_.valid;
        }
        if (!(skip_triangulation && snap_warp == pre_tri_warp_epoch))
            (void)triangulateWithNeighbors(kf_id, snap_warp);
        seedMonocularDepthLandmarks(kf_id, snap_warp);
        fuseWithNeighbors(kf_id);

        // Once VI is calibrated on an offline rig with final Global BA, alternate lean
        // Local BA every second keyframe and defer further under backpressure.
        size_t queued = 0;
        if (config_.allow_load_shedding || adaptive_ba) {
            std::lock_guard lock(map_queue_mutex_);
            queued = map_queue_.size();
        }
        const bool skip_local_ba = adaptive_ba && ((kf_id & 1u) != 0u || queued >= 2);
        if (!skip_local_ba && (!config_.allow_load_shedding || queued < 3)) {
            runLocalBA(kf_id, adaptive_ba);
        }
        cullLandmarksAndKeyframes(kf_id);
        if (!config_.allow_load_shedding || queued < 2) {
            runLiveGpsGlobalBA();
        }
    }

    bool SlamEngine::preTriangulateKeyframe(const uint32_t kf_id, const uint64_t expected_warp_epoch) {
        if (!triangulateWithNeighbors(kf_id, expected_warp_epoch, /*synchronous_pre_mapping=*/true))
            return false;
        seedMonocularDepthLandmarks(kf_id, expected_warp_epoch);
        return true;
    }

    bool SlamEngine::triangulateWithNeighbors(const uint32_t kf_id,
                                              const std::optional<uint64_t> expected_warp_epoch,
                                              const bool synchronous_pre_mapping) {
        struct KfSnap {
            uint32_t id = 0;
            SE3 pose_cw;
            std::vector<Observation> obs;
            std::vector<uint8_t> descs;
            std::vector<uint32_t> lm_ids;
        };
        KfSnap cur;
        std::vector<KfSnap> neighbors;
        double short_baseline = 0.0;
        uint64_t snap_warp = 0;

        {
            std::lock_guard lock(map_.mutex);
            snap_warp = map_.warp_epoch;
            if (expected_warp_epoch && snap_warp != *expected_warp_epoch)
                return false;
            const auto kf = map_.getKeyframe(kf_id);
            if (!kf)
                return true;
            cur = {kf->id, kf->pose_cw, kf->observations, kf->descriptors, kf->landmark_ids};
            // Before focal refinement is possible, a turn can mimic translation.
            // Bound this to the initial keyframes even if calibration never succeeds.
            if (kf_id < kFirstMonoCalibrationKeyframes && !camera_.isRig() && !camera_.isFisheye() &&
                camera_.monoCameraCount() == 1 && camera_.monoCalibration().isAutoEstimated()) {
                std::vector<double> ranges;
                ranges.reserve(cur.lm_ids.size());
                const Eigen::Vector3d center = cur.pose_cw.center();
                for (const auto id : cur.lm_ids) {
                    if (id == 0)
                        continue;
                    if (const auto lm = map_.getLandmark(id)) {
                        const double range = (lm->position - center).norm();
                        if (std::isfinite(range) && range > 0.0)
                            ranges.push_back(range);
                    }
                }
                if (ranges.size() >= kMinShortBaselineLandmarks)
                    short_baseline = kShortBaselineRangeRatio * medianOf(std::move(ranges));
            }
            const bool lean_rig_vi =
                asyncRigMapping() && live_vi_state_.valid && offlineRigWithFinalBA() && !camera_.isMultiCameraRig();
            auto nb_ids = kf->topCovisibles(lean_rig_vi ? 3 : (asyncRigMapping() ? 4 : 6));
            // Also include immediate previous KF and multi-stride recent temporal KFs (up to 12 KFs back)
            // so rapid turns have BOTH immediate overlap and wide enough baseline to triangulate new walls!
            if (kf->spanning_parent != 0 &&
                std::find(nb_ids.begin(), nb_ids.end(), kf->spanning_parent) == nb_ids.end()) {
                nb_ids.push_back(kf->spanning_parent);
            }
            constexpr std::array<size_t, 6> kTemporalStrides = {1, 2, 3, 5, 8, 12};
            constexpr std::array<size_t, 4> kRigStrides = {1, 2, 4, 8};
            constexpr std::array<size_t, 3> kRigViStrides = {1, 2, 5};
            const std::span<const size_t> strides =
                lean_rig_vi ? std::span<const size_t>(kRigViStrides)
                            : (asyncRigMapping() ? std::span<const size_t>(kRigStrides)
                                                 : std::span<const size_t>(kTemporalStrides));
            const size_t total_kfs = map_.keyframe_order.size();
            size_t cur_pos = total_kfs;
            for (size_t i = total_kfs; i > 0; --i) {
                if (map_.keyframe_order[i - 1] == kf_id) {
                    cur_pos = i - 1;
                    break;
                }
            }
            if (cur_pos < total_kfs) {
                for (const size_t stride : strides) {
                    if (cur_pos < stride)
                        break;
                    const uint32_t tid = map_.keyframe_order[cur_pos - stride];
                    const auto tkf = map_.getKeyframe(tid);
                    if (!tkf || tkf->clip_id != kf->clip_id)
                        break;
                    if (tid != kf_id && std::find(nb_ids.begin(), nb_ids.end(), tid) == nb_ids.end())
                        nb_ids.push_back(tid);
                }
            }
            neighbors.reserve(nb_ids.size());
            for (const uint32_t nb_id : nb_ids) {
                const auto nb = map_.getKeyframe(nb_id);
                if (!nb)
                    continue;
                neighbors.push_back({nb->id, nb->pose_cw, nb->observations, nb->descriptors, nb->landmark_ids});
            }
        }
        if (neighbors.empty() || cur.obs.empty())
            return true;

        // Gather unmatched observations of `cur` and each neighbor -> ONE batched GPU call!
        // On overlapping multi-camera rigs, match each sensor s against the same sensor s
        // in neighbor keyframes so shared scene points seen by multiple sensors do not
        // self-suppress under Lowe's ratio test (and GPU matching stays 5x faster).
        const bool same_sensor_rig = camera_.hasOverlappingRigSensors();
        size_t cur_mapped = 0;
        for (const uint32_t lm_id : cur.lm_ids)
            if (lm_id != 0)
                ++cur_mapped;
        const bool thin_kf = cur_mapped < 65 || cur.obs.size() < 450;
        const size_t min_unmatched = thin_kf ? 4 : 10;

        const size_t min_nb_matches = thin_kf ? 4 : 6;
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> nb_obs_matches(neighbors.size());
        if (same_sensor_rig) {
            const unsigned n_sensors = camera_.sensorCount();
            std::vector<std::vector<uint32_t>> cur_s_unm(n_sensors);
            std::vector<std::vector<uint8_t>> cur_s_descs(n_sensors);
            std::vector<uint32_t> cur_all_unm;
            std::vector<uint8_t> cur_all_descs;
            cur_all_unm.reserve(cur.obs.size());
            cur_all_descs.reserve(cur.obs.size() * kRootSiftDim);
            size_t total_cur_unm = 0;
            for (size_t i = 0; i < cur.obs.size(); ++i) {
                if (cur.lm_ids[i] != 0)
                    continue;
                const unsigned s = cur.obs[i].sensor;
                if (s >= n_sensors || !camera_.usesSensor(s))
                    continue;
                cur_s_unm[s].push_back(uint32_t(i));
                const uint8_t* row = cur.descs.data() + i * kRootSiftDim;
                cur_s_descs[s].insert(cur_s_descs[s].end(), row, row + kRootSiftDim);
                cur_all_unm.push_back(uint32_t(i));
                cur_all_descs.insert(cur_all_descs.end(), row, row + kRootSiftDim);
                ++total_cur_unm;
            }
            if (total_cur_unm < min_unmatched)
                return true;

            std::vector<DescriptorBatchItem> items;
            std::vector<int> cur_item_idx(n_sensors, -1);
            for (unsigned s = 0; s < n_sensors; ++s) {
                if (!cur_s_unm[s].empty()) {
                    cur_item_idx[s] = static_cast<int>(items.size());
                    items.push_back({cur_s_descs[s], static_cast<uint32_t>(cur_s_unm[s].size())});
                }
            }
            std::vector<std::vector<uint32_t>> packed_nb_idx;
            std::vector<std::vector<uint8_t>> packed_nb_desc;
            std::vector<std::pair<size_t, unsigned>> pair_meta;
            std::vector<uint8_t> nb_eligible(neighbors.size(), 0);
            packed_nb_idx.reserve(neighbors.size() * n_sensors);
            packed_nb_desc.reserve(neighbors.size() * n_sensors);
            for (size_t n = 0; n < neighbors.size(); ++n) {
                const auto& nb = neighbors[n];
                const double baseline = (cur.pose_cw.center() - nb.pose_cw.center()).norm();
                if (baseline < 1e-4)
                    continue;
                std::vector<std::vector<uint32_t>> nb_s_unm(n_sensors);
                std::vector<std::vector<uint8_t>> nb_s_descs(n_sensors);
                size_t total_nb_unm = 0;
                for (size_t i = 0; i < nb.obs.size(); ++i) {
                    if (nb.lm_ids[i] != 0)
                        continue;
                    const unsigned s = nb.obs[i].sensor;
                    if (s >= n_sensors || !camera_.usesSensor(s))
                        continue;
                    ++total_nb_unm;
                    if (cur_item_idx[s] < 0)
                        continue;
                    nb_s_unm[s].push_back(uint32_t(i));
                    const uint8_t* row = nb.descs.data() + i * kRootSiftDim;
                    nb_s_descs[s].insert(nb_s_descs[s].end(), row, row + kRootSiftDim);
                }
                if (total_nb_unm < min_unmatched)
                    continue;
                nb_eligible[n] = 1;
                for (unsigned s = 0; s < n_sensors; ++s) {
                    if (!nb_s_unm[s].empty()) {
                        packed_nb_idx.push_back(std::move(nb_s_unm[s]));
                        packed_nb_desc.push_back(std::move(nb_s_descs[s]));
                        pair_meta.emplace_back(n, s);
                    }
                }
            }
            SiftMatchConfig cfg;
            cfg.max_ratio = thin_kf ? 0.82f : 0.78f;
            cfg.max_distance = thin_kf ? 0.72f : 0.65f;
            cfg.cross_check = true;
            cfg.min_num_matches = 1;

            if (!packed_nb_idx.empty()) {
                std::vector<DescriptorBatchPair> pairs;
                pairs.reserve(packed_nb_idx.size());
                for (size_t p = 0; p < packed_nb_idx.size(); ++p) {
                    const uint32_t nb_item = static_cast<uint32_t>(items.size());
                    items.push_back({packed_nb_desc[p], static_cast<uint32_t>(packed_nb_idx[p].size())});
                    pairs.push_back({static_cast<uint32_t>(cur_item_idx[pair_meta[p].second]), nb_item});
                }
                const auto batch = matchSiftGpuBatch(items, pairs, cfg);
                for (size_t p = 0; p < batch.size(); ++p) {
                    const auto [n, s] = pair_meta[p];
                    auto& out = nb_obs_matches[n];
                    out.reserve(out.size() + batch[p].size());
                    for (const auto& [ci_sub, ni_sub] : batch[p])
                        out.emplace_back(cur_s_unm[s][size_t(ci_sub)], packed_nb_idx[p][size_t(ni_sub)]);
                }
            }

            // Cross-sensor fallback for neighbors whose same-sensor overlap was sparse (e.g., large turns).
            // Skip cross-sensor triangulation while wide-baseline fallback scale is still unconfirmed.
            std::vector<size_t> sparse_nbs;
            if (!shouldDeferCrossSensorWideRig()) {
                for (size_t n = 0; n < neighbors.size(); ++n) {
                    if (nb_eligible[n] && nb_obs_matches[n].size() < min_nb_matches)
                        sparse_nbs.push_back(n);
                }
            }
            if (!sparse_nbs.empty()) {
                std::vector<std::vector<uint32_t>> fb_nb_unm(sparse_nbs.size());
                std::vector<std::vector<uint8_t>> fb_nb_descs(sparse_nbs.size());
                std::vector<DescriptorBatchItem> fb_items;
                std::vector<DescriptorBatchPair> fb_pairs;
                fb_items.reserve(sparse_nbs.size() + 1);
                fb_pairs.reserve(sparse_nbs.size());
                fb_items.push_back({cur_all_descs, static_cast<uint32_t>(cur_all_unm.size())});
                for (size_t si = 0; si < sparse_nbs.size(); ++si) {
                    const auto& nb = neighbors[sparse_nbs[si]];
                    fb_nb_unm[si].reserve(nb.obs.size());
                    fb_nb_descs[si].reserve(nb.obs.size() * kRootSiftDim);
                    for (size_t i = 0; i < nb.obs.size(); ++i) {
                        if (nb.lm_ids[i] != 0)
                            continue;
                        const unsigned s = nb.obs[i].sensor;
                        if (s >= n_sensors || !camera_.usesSensor(s))
                            continue;
                        fb_nb_unm[si].push_back(uint32_t(i));
                        const uint8_t* row = nb.descs.data() + i * kRootSiftDim;
                        fb_nb_descs[si].insert(fb_nb_descs[si].end(), row, row + kRootSiftDim);
                    }
                    const uint32_t idx = static_cast<uint32_t>(fb_items.size());
                    fb_items.push_back({fb_nb_descs[si], static_cast<uint32_t>(fb_nb_unm[si].size())});
                    fb_pairs.push_back({0, idx});
                }
                const auto fb_batch = matchSiftGpuBatch(fb_items, fb_pairs, cfg);
                for (size_t si = 0; si < fb_batch.size(); ++si) {
                    const size_t n = sparse_nbs[si];
                    auto& out = nb_obs_matches[n];
                    std::unordered_set<uint32_t> used_ci, used_ni;
                    used_ci.reserve(out.size());
                    used_ni.reserve(out.size());
                    for (const auto& [ci, ni] : out) {
                        used_ci.insert(ci);
                        used_ni.insert(ni);
                    }
                    for (const auto& [ci_sub, ni_sub] : fb_batch[si]) {
                        const uint32_t ci = cur_all_unm[size_t(ci_sub)];
                        const uint32_t ni = fb_nb_unm[si][size_t(ni_sub)];
                        if (used_ci.insert(ci).second && used_ni.insert(ni).second)
                            out.emplace_back(ci, ni);
                    }
                }
            }
        } else {
            std::vector<uint32_t> cur_unmatched;
            std::vector<uint8_t> cur_descs;
            cur_unmatched.reserve(cur.obs.size());
            cur_descs.reserve(cur.obs.size() * kRootSiftDim);
            for (size_t i = 0; i < cur.obs.size(); ++i) {
                if (cur.lm_ids[i] == 0) {
                    cur_unmatched.push_back(uint32_t(i));
                    const uint8_t* row = cur.descs.data() + i * kRootSiftDim;
                    cur_descs.insert(cur_descs.end(), row, row + kRootSiftDim);
                }
            }
            if (cur_unmatched.size() < min_unmatched)
                return true;

            std::vector<std::vector<uint32_t>> nb_unmatched(neighbors.size());
            std::vector<std::vector<uint8_t>> nb_descs(neighbors.size());
            std::vector<DescriptorBatchItem> items;
            std::vector<DescriptorBatchPair> pairs;
            std::vector<size_t> pair_nb;
            items.reserve(neighbors.size() + 1);
            pairs.reserve(neighbors.size());
            items.push_back({cur_descs, static_cast<uint32_t>(cur_unmatched.size())});

            for (size_t n = 0; n < neighbors.size(); ++n) {
                const auto& nb = neighbors[n];
                // Skip neighbors with tiny baseline relative to median scene depth.
                const double baseline = (cur.pose_cw.center() - nb.pose_cw.center()).norm();
                if (baseline < 1e-4)
                    continue;
                nb_unmatched[n].reserve(nb.obs.size());
                nb_descs[n].reserve(nb.obs.size() * kRootSiftDim);
                for (size_t i = 0; i < nb.obs.size(); ++i) {
                    if (nb.lm_ids[i] == 0) {
                        nb_unmatched[n].push_back(uint32_t(i));
                        const uint8_t* row = nb.descs.data() + i * kRootSiftDim;
                        nb_descs[n].insert(nb_descs[n].end(), row, row + kRootSiftDim);
                    }
                }
                if (nb_unmatched[n].size() < min_unmatched)
                    continue;
                const uint32_t idx = static_cast<uint32_t>(items.size());
                items.push_back({nb_descs[n], static_cast<uint32_t>(nb_unmatched[n].size())});
                pairs.push_back({0, idx});
                pair_nb.push_back(n);
            }
            if (pairs.empty())
                return true;

            SiftMatchConfig cfg;
            cfg.max_ratio = thin_kf ? 0.82f : 0.78f;
            cfg.max_distance = thin_kf ? 0.72f : 0.65f;
            cfg.cross_check = true;
            cfg.min_num_matches = thin_kf ? 4 : 6;
            const auto batch = matchSiftGpuBatch(items, pairs, cfg);
            for (size_t p = 0; p < batch.size(); ++p) {
                const size_t n = pair_nb[p];
                auto& out = nb_obs_matches[n];
                out.reserve(batch[p].size());
                for (const auto& [ci_sub, ni_sub] : batch[p])
                    out.emplace_back(cur_unmatched[size_t(ci_sub)], nb_unmatched[n][size_t(ni_sub)]);
            }
        }

        struct NewTriangulated {
            uint32_t cur_obs = 0;
            uint32_t nb_kf_id = 0;
            uint32_t nb_obs = 0;
            Eigen::Vector3d pos = Eigen::Vector3d::Zero();
            std::array<float, 3> color{0.65f, 0.65f, 0.65f};
            float sigma_cur = 1.0f;
            float sigma_nb = 1.0f;
        };
        // Evaluate all neighbor matches and retain the widest-parallax valid triangulation
        // per observation so narrow-baseline adjacent KFs do not starve wide-baseline ones.
        std::unordered_map<uint32_t, std::pair<double, NewTriangulated>> best_by_cur;
        best_by_cur.reserve(512);

        for (size_t n = 0; n < neighbors.size(); ++n) {
            const auto& matches = nb_obs_matches[n];
            if (matches.size() < min_nb_matches)
                continue;
            const auto& nb = neighbors[n];
            const bool small_translation = short_baseline > 0.0 &&
                                           (cur.pose_cw.center() - nb.pose_cw.center()).norm() < short_baseline;
            for (const auto& [ci, ni] : matches) {
                const auto& o1 = cur.obs[ci];
                const auto& o2 = nb.obs[ni];
                const auto tri = triangulateRigObservations(
                    cur.pose_cw, o1.rig_origin, o1.rig_dir,
                    nb.pose_cw, o2.rig_origin, o2.rig_dir);
                if (!tri.valid)
                    continue;
                const double parallax_deg = std::acos(std::clamp(tri.cos_parallax, -1.0, 1.0)) * kRadToDeg;
                if (parallax_deg < 0.75 || parallax_deg > 165.0)
                    continue;
                const double parallax_rad = parallax_deg * kDegToRad;
                const double ang_sigma = std::max(
                    double(o1.sigma_px) / std::max(100.0, camera_.focal(o1.sensor)),
                    double(o2.sigma_px) / std::max(100.0, camera_.focal(o2.sensor)));
                if (relativeDepthUncertainty(ang_sigma, parallax_rad) > 0.18)
                    continue;
                if (const auto it = best_by_cur.find(ci); it != best_by_cur.end() && parallax_deg <= it->second.first)
                    continue;
                // Check exact pixel reprojection in both keyframes!
                Eigen::Vector2d uv1, uv2;
                if (!camera_.projectRig(o1.sensor, cur.pose_cw * tri.position, uv1, true) ||
                    !camera_.projectRig(o2.sensor, nb.pose_cw * tri.position, uv2, true))
                    continue;
                const double err1_sq = (uv1 - o1.pixel).squaredNorm();
                const double err2_sq = (uv2 - o2.pixel).squaredNorm();
                const double lim1 = std::min(6.25, 4.0 * double(o1.sigma_px) * double(o1.sigma_px));
                const double lim2 = std::min(6.25, 4.0 * double(o2.sigma_px) * double(o2.sigma_px));
                if (err1_sq > lim1 || err2_sq > lim2)
                    continue;
                // Weak parallax needs tighter reprojection. During an initial turn even a small
                // pose error can mimic it, so wait for a wider baseline in that case.
                if (parallax_deg < 1.5 && (small_translation || err1_sq > 2.0 || err2_sq > 2.0))
                    continue;
                // Scale consistency check across octaves.
                const double depth_ratio = tri.depth1 / std::max(1e-6, tri.depth2);
                const double scale_ratio = double(o2.sigma_px) / std::max(0.25, double(o1.sigma_px));
                if (depth_ratio > 2.5 * scale_ratio || depth_ratio < 0.4 * scale_ratio)
                    continue;

                best_by_cur[ci] = {parallax_deg, NewTriangulated{ci, nb.id, ni, tri.position, o1.color, o1.sigma_px, o2.sigma_px}};
            }
        }

        // Even an empty result can depend on a baseline changed by local BA.
        const bool validate_poses = !config_.allow_load_shedding && (camera_.isRig() || synchronous_pre_mapping);
        if (best_by_cur.empty() && !validate_poses)
            return true;
        std::vector<NewTriangulated> created;
        created.reserve(best_by_cur.size());
        for (auto& [_, best_entry] : best_by_cur)
            created.push_back(std::move(best_entry.second));

        if (triangulation_before_commit_hook_)
            triangulation_before_commit_hook_();
        std::lock_guard lock(map_.mutex);
        if (map_.warp_epoch != snap_warp)
            return false;
        const auto kf = map_.getKeyframe(kf_id);
        if (!kf)
            return true;
        if (validate_poses) {
            // Local BA does not advance warp_epoch. A changed baseline makes
            // this snapshot stale, so let the queued mapper job retriangulate.
            const auto changed = [&](const KfSnap& snap) {
                const auto live = map_.getKeyframe(snap.id);
                return live && (live->pose_cw.R != snap.pose_cw.R || live->pose_cw.t != snap.pose_cw.t);
            };
            if (changed(cur) || std::any_of(neighbors.begin(), neighbors.end(), changed))
                return false;
        }
        if (created.empty())
            return true;
        std::unordered_set<uint32_t> touched_kfs = {kf_id};
        for (const auto& item : created) {
            const auto nb = map_.getKeyframe(item.nb_kf_id);
            if (!nb)
                continue;
            if (kf->landmark_ids[item.cur_obs] != 0 || nb->landmark_ids[item.nb_obs] != 0)
                continue;
            auto lm = map_.createLandmark(item.pos, kf_id, item.color);
            map_.addObservation(kf_id, item.cur_obs, lm->id);
            map_.addObservation(item.nb_kf_id, item.nb_obs, lm->id);
            map_.updateLandmarkGeometry(*lm);
            map_.recordProvenance(item.nb_kf_id, item.nb_obs, kf_id, item.cur_obs,
                                  LinkOrigin::Sequential, item.sigma_nb, item.sigma_cur);
            touched_kfs.insert(item.nb_kf_id);
        }
        for (const uint32_t id : touched_kfs)
            map_.updateCovisibility(id);
        map_.bumpGeometryVersion();
        return true;
    }

    void SlamEngine::applyNeuralPriorToKeyframe(Keyframe& kf, const NeuralPriorOutput& prior) const {
        if (prior.has_place) {
            kf.neural_place_sig = prior.place_desc;
            kf.has_neural_place_sig = true;
        }
        if (camera_.isRig() || prior.depth_w < 16 || prior.depth_h < 16 ||
            prior.depth_m.size() != size_t(prior.depth_w) * size_t(prior.depth_h))
            return;
        const Calibration& cal = camera_.monoCalibration(kf.mono_camera_index);
        if (cal.width <= 0 || cal.height <= 0)
            return;
        kf.obs_mono_depth.assign(kf.observations.size(), 0.0f);
        const double sx = double(prior.depth_w) / double(cal.width);
        const double sy = double(prior.depth_h) / double(cal.height);
        size_t valid_cnt = 0;
        for (size_t i = 0; i < kf.observations.size(); ++i) {
            const double fx = kf.observations[i].pixel.x() * sx;
            const double fy = kf.observations[i].pixel.y() * sy;
            const int x0 = int(std::floor(fx));
            const int y0 = int(std::floor(fy));
            if (x0 < 0 || y0 < 0 || x0 + 1 >= prior.depth_w || y0 + 1 >= prior.depth_h)
                continue;
            const size_t r0 = size_t(y0) * size_t(prior.depth_w);
            const size_t r1 = r0 + size_t(prior.depth_w);
            const float z00 = prior.depth_m[r0 + size_t(x0)];
            const float z10 = prior.depth_m[r0 + size_t(x0 + 1)];
            const float z01 = prior.depth_m[r1 + size_t(x0)];
            const float z11 = prior.depth_m[r1 + size_t(x0 + 1)];
            if (!(z00 > 0.0f && z10 > 0.0f && z01 > 0.0f && z11 > 0.0f))
                continue;
            const float zmin = std::min({z00, z10, z01, z11});
            const float zmax = std::max({z00, z10, z01, z11});
            if (zmax > 1.15f * zmin)
                continue;
            const float tx = float(fx - double(x0));
            const float ty = float(fy - double(y0));
            const float z = (1.0f - ty) * ((1.0f - tx) * z00 + tx * z10) +
                            ty * ((1.0f - tx) * z01 + tx * z11);
            if (std::isfinite(z) && z >= 0.20f && z <= 120.0f) {
                kf.obs_mono_depth[i] = z;
                ++valid_cnt;
            }
        }
        kf.has_mono_depth = (valid_cnt >= 20);
    }

    double detail::fixedDepthScale(double measured, double relative_mad, double gauge) {
        if (!std::isfinite(measured) || measured <= 0 || !(relative_mad >= 0 && relative_mad <= 0.30))
            return 0;
        if (!(gauge > 0))
            return measured;
        const double ratio = measured / gauge;
        return ratio >= 0.45 && ratio <= 2.20 ? gauge : 0.0;
    }

    std::vector<uint32_t> detail::recoveryCandidates(
        const std::vector<PlaceDatabase::Candidate>& neural, const std::vector<PlaceDatabase::Candidate>& visual,
        const std::vector<uint32_t>& recent) {
        std::vector<uint32_t> ids;
        auto append = [&](uint32_t id) {
            if (std::find(ids.begin(), ids.end(), id) == ids.end())
                ids.push_back(id);
        };
        for (const auto& c : neural)
            append(c.keyframe_id);
        for (const auto& c : visual)
            append(c.keyframe_id);
        for (const auto id : recent)
            append(id);
        return ids;
    }

    std::vector<int> detail::spatialDepthSeeds(const std::array<int, 80>& cells, size_t budget) {
        constexpr size_t stride = 37;
        static_assert(std::gcd(stride, size_t(80)) == 1);
        std::vector<int> seeds;
        for (size_t j = 0; j < cells.size() && seeds.size() < budget; ++j) {
            const int oi = cells[(j * stride) % cells.size()];
            if (oi < 0)
                continue;
            seeds.push_back(oi);
        }
        return seeds;
    }

    void SlamEngine::seedMonocularDepthLandmarks(const uint32_t kf_id,
                                                 const std::optional<uint64_t> expected_warp_epoch) {
        if (camera_.isRig() || !mono_metric_scale_initialized_.load(std::memory_order_acquire))
            return;
        std::lock_guard lock(map_.mutex);
        if (expected_warp_epoch && map_.warp_epoch != *expected_warp_epoch)
            return;
        const auto kf = map_.getKeyframe(kf_id);
        if (!kf || kf->erased || !kf->has_mono_depth ||
            kf->obs_mono_depth.size() != kf->observations.size())
            return;

        size_t mapped_cnt = 0;
        std::vector<double> ratios;
        ratios.reserve(kf->landmark_ids.size());
        for (size_t i = 0; i < kf->landmark_ids.size(); ++i) {
            const uint32_t lm_id = kf->landmark_ids[i];
            if (lm_id == 0)
                continue;
            const auto lm = map_.getLandmark(lm_id);
            if (!lm || lm->erased)
                continue;
            ++mapped_cnt;
            const float zm = kf->obs_mono_depth[i];
            if (zm > 0.20f) {
                const double zc = (kf->pose_cw * lm->position).z();
                if (std::isfinite(zc) && zc > 0.05)
                    ratios.push_back(zc / double(zm));
            }
        }
        // Only seed single-view metric-depth landmarks when classical multi-view triangulation
        // left tracking support genuinely sparse AND local mono-to-map scale is tightly consistent.
        if (mapped_cnt >= 90 || ratios.size() < 12)
            return;
        const double local_scale = medianOf(std::vector<double>(ratios));
        if (!std::isfinite(local_scale) || local_scale < 0.20 || local_scale > 5.0)
            return;
        std::vector<double> rel_devs;
        rel_devs.reserve(ratios.size());
        for (const double r : ratios)
            rel_devs.push_back(std::abs(r - local_scale) / local_scale);
        const double mad_rel = medianOf(std::move(rel_devs));
        if (!std::isfinite(mad_rel) || mad_rel > 0.28)
            return;
        const Calibration& cal = camera_.monoCalibration(kf->mono_camera_index);
        if (cal.width <= 0 || cal.height <= 0)
            return;
        constexpr int kGridCols = 10;
        constexpr int kGridRows = 8;
        std::array<int, kGridCols * kGridRows> cell_best;
        cell_best.fill(-1);
        std::array<float, kGridCols * kGridRows> cell_score;
        cell_score.fill(-1.0f);
        for (size_t i = 0; i < kf->observations.size(); ++i) {
            if (kf->landmark_ids[i] != 0)
                continue;
            const float zm = kf->obs_mono_depth[i];
            if (!(zm >= 0.30f && zm <= 25.0f))
                continue;
            const auto& obs = kf->observations[i];
            if (!obs.bearing_sensor.allFinite() || !(obs.bearing_sensor.z() > 0.15))
                continue;
            const int gx = std::clamp(int(obs.pixel.x() * double(kGridCols) / double(cal.width)), 0, kGridCols - 1);
            const int gy = std::clamp(int(obs.pixel.y() * double(kGridRows) / double(cal.height)), 0, kGridRows - 1);
            const int cell = gy * kGridCols + gx;
            const float sc = 1.0f / std::max(0.5f, obs.sigma_px);
            if (sc > cell_score[size_t(cell)]) {
                cell_score[size_t(cell)] = sc;
                cell_best[size_t(cell)] = int(i);
            }
        }
        const SE3 T_wc = kf->pose_cw.inverse();
        size_t seeded = 0;
        const size_t max_seed = std::min<size_t>(60, 125 - mapped_cnt);
        for (int oi : cell_best) {
            if (oi < 0 || seeded >= max_seed)
                break;
            const auto& obs = kf->observations[size_t(oi)];
            const double z = local_scale * double(kf->obs_mono_depth[size_t(oi)]);
            const Eigen::Vector3d p_cam = obs.bearing_sensor * (z / obs.bearing_sensor.z());
            const Eigen::Vector3d p_world = T_wc * p_cam;
            if (!p_world.allFinite())
                continue;
            auto lm = map_.createLandmark(p_world, kf_id, obs.color);
            lm->mono_depth_seeded = true;
            map_.addObservation(kf_id, uint32_t(oi), lm->id);
            map_.updateLandmarkGeometry(*lm);
            ++seeded;
        }
        if (seeded > 0)
            map_.bumpGeometryVersion();
    }

    void SlamEngine::fuseWithNeighbors(const uint32_t kf_id) {
        std::lock_guard lock(map_.mutex);
        const auto kf = map_.getKeyframe(kf_id);
        if (!kf)
            return;
        const auto nb_ids = kf->topCovisibles(asyncRigMapping() ? 5 : 8);
        if (nb_ids.empty())
            return;

        // On overlapping wide-baseline fallback maps, landmark depths are at arbitrary
        // scale so cross-sensor lever-arm projections are geometrically invalid and
        // would merge unrelated features; restrict fusion to already-observed sensors
        // until early stereo rescale either confirms metric scale or gives up
        // (matching insertKeyframe's stereo triangulation deferral).
        const bool defer_cross_sensor_rig = shouldDeferCrossSensorWideRig();
        auto fuse_into = [&](const std::shared_ptr<Keyframe>& src_kf,
                             const std::shared_ptr<Keyframe>& dst_kf) {
            const SE3 dst_wc = dst_kf->pose_cw.inverse();
            for (size_t i = 0; i < src_kf->landmark_ids.size(); ++i) {
                const uint32_t lm_id = src_kf->landmark_ids[i];
                if (lm_id == 0)
                    continue;
                const auto lm = map_.getLandmark(lm_id);
                if (!lm)
                    continue;
                bool already = false;
                uint64_t sensor_mask = 0;
                for (const auto& [okf, oidx] : lm->observations) {
                    if (okf == dst_kf->id) {
                        already = true;
                        break;
                    }
                    if (defer_cross_sensor_rig) {
                        const auto okf_ptr = map_.getKeyframe(okf);
                        if (okf_ptr && oidx < okf_ptr->observations.size()) {
                            const unsigned os = okf_ptr->observations[oidx].sensor;
                            if (os < 64u)
                                sensor_mask |= (uint64_t(1) << os);
                        }
                    }
                }
                if (already)
                    continue;

                const Eigen::Vector3d p_rig = dst_kf->pose_cw * lm->position;
                const auto [s_begin, s_end] = camera_.activeSensorRange(dst_kf->mono_camera_index);
                for (unsigned s = s_begin; s < s_end; ++s) {
                    if (!camera_.usesSensor(s))
                        continue;
                    if (defer_cross_sensor_rig && s < 64u && (sensor_mask & (uint64_t(1) << s)) == 0u)
                        continue;
                    Eigen::Vector2d uv;
                    if (!camera_.projectRig(s, p_rig, uv, true, 3.0))
                        continue;
                    const Eigen::Vector3d sensor_w = dst_wc * camera_.sensorOriginInRig(s);
                    const Eigen::Vector3d v = lm->position - sensor_w;
                    const double dist = v.norm();
                    if (dist < 0.4 * lm->min_dist || dist > 2.5 * lm->max_dist)
                        continue;
                    if ((v / dist).dot(lm->mean_normal) < 0.45)
                        continue;

                    int32_t dot = 0;
                    const int hit = searchKeyframeGridForDescriptor(
                        *dst_kf, camera_.isRig() ? s : 0u, uv, 3.5, lm->descriptor.data(), kFuseMatchDot, 0.85, &dot);
                    if (hit < 0)
                        continue;
                    const uint32_t existing_lm = dst_kf->landmark_ids[hit];
                    if (existing_lm == 0) {
                        map_.addObservation(dst_kf->id, uint32_t(hit), lm_id);
                        map_.updateLandmarkGeometry(*lm);
                    } else if (existing_lm != lm_id) {
                        const auto other_lm = map_.getLandmark(existing_lm);
                        if (other_lm) {
                            if (other_lm->observations.size() >= lm->observations.size())
                                map_.replaceLandmark(lm_id, existing_lm);
                            else
                                map_.replaceLandmark(existing_lm, lm_id);
                        }
                    }
                    break;
                }
            }
        };

        for (const uint32_t nb_id : nb_ids) {
            const auto nb = map_.getKeyframe(nb_id);
            if (!nb)
                continue;
            fuse_into(kf, nb);
            fuse_into(nb, kf);
        }
        map_.updateCovisibility(kf_id);
    }

    void SlamEngine::runLocalBA(const uint32_t kf_id, const bool lean) {
        BaOptions opts;
        opts.max_iterations = 8;
        opts.second_pass_iterations = 4;
        std::vector<BaPose> ba_poses;
        std::vector<BaPoint> ba_points;
        std::vector<BaEdge> ba_edges;
        std::vector<BaRelRotPrior> rot_priors;
        std::vector<BaPosPrior> pos_priors;
        std::vector<BaAbsRotPrior> abs_rot_priors;
        std::vector<BaImuTripletPrior> imu_triplets;
        uint64_t snapshot_warp_epoch = 0;

        {
            std::lock_guard lock(map_.mutex);
            snapshot_warp_epoch = map_.warp_epoch;
            const auto center_kf = map_.getKeyframe(kf_id);
            if (!center_kf)
                return;

            std::unordered_map<uint32_t, int> kf_to_idx;
            auto add_pose = [&](const std::shared_ptr<Keyframe>& k, bool fixed) {
                auto [it, ins] = kf_to_idx.emplace(k->id, int(ba_poses.size()));
                if (ins)
                    ba_poses.push_back({k->id, k->pose_cw, fixed || k->id == 1});
                return it->second;
            };

            add_pose(center_kf, false);
            size_t window = std::max<size_t>(1, config_.max_local_ba_keyframes);
            if (camera_.isRig() && !camera_.isMultiCameraRig()) {
                // Early VI estimates the camera/IMU offset from these poses.
                const bool vi_locked = live_vi_state_.valid;
                window = std::min<size_t>(window, 12);
                if (vi_locked && offlineRigWithFinalBA()) {
                    window = std::min<size_t>(window, lean ? 5 : 6);
                    opts.max_iterations = lean ? 3 : 4;
                    opts.second_pass_iterations = lean ? 1 : 2;
                }
            } else if (asyncRigMapping()) {
                window = std::min<size_t>(window, 8);
                if (offlineRigWithFinalBA()) {
                    opts.max_iterations = 5;
                    opts.second_pass_iterations = 2;
                }
            }
            const auto nb_ids = center_kf->topCovisibles(window - 1);
            for (const uint32_t nb_id : nb_ids) {
                if (const auto nb = map_.getKeyframe(nb_id))
                    add_pose(nb, false);
            }

            // Collect all landmarks observed by variable keyframes.
            std::unordered_map<uint32_t, int> lm_to_idx;
            const size_t n_var_kfs = ba_poses.size();
            for (size_t pi = 0; pi < n_var_kfs; ++pi) {
                const auto k = map_.getKeyframe(ba_poses[pi].kf_id);
                if (!k)
                    continue;
                for (const uint32_t lm_id : k->landmark_ids) {
                    if (lm_id == 0 || lm_to_idx.contains(lm_id))
                        continue;
                    const auto lm = map_.getLandmark(lm_id);
                    if (!lm || lm->observations.size() < 2)
                        continue;
                    lm_to_idx[lm_id] = int(ba_points.size());
                    ba_points.push_back({lm_id, lm->position, false});
                }
            }
            if (ba_points.size() < 15)
                return;

            // Add fixed keyframes observing local landmarks + build all edges.
            ba_edges.reserve(ba_points.size() * 4);
            for (size_t xi = 0; xi < ba_points.size(); ++xi) {
                const auto lm = map_.getLandmark(ba_points[xi].lm_id);
                if (!lm)
                    continue;
                for (const auto& [okf_id, obs_idx] : lm->observations) {
                    const auto okf = map_.getKeyframe(okf_id);
                    if (!okf || obs_idx >= okf->observations.size())
                        continue;
                    const int pidx = add_pose(okf, true);
                    const auto& obs = okf->observations[obs_idx];
                    const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
                    const double raw_depth_m =
                        (okf->has_mono_depth && obs_idx < okf->obs_mono_depth.size())
                            ? double(okf->obs_mono_depth[obs_idx])
                            : 0.0;
                    ba_edges.push_back({pidx, int(xi), obs_idx, obs.sensor, obs.pixel, iv, false, raw_depth_m, 0.0});
                }
            }

            // Anchor scale gauge during early local BAs when scale is not yet constrained by
            // a calibrated multi-sensor rig baseline (monocular always needs 2 fixed poses when
            // KF #1 is the sole anchor; wide-baseline calibrated rigs (>= 10 cm) unlock scale
            // once >= 2 active sensors observe enough landmarks. Tiny back-to-back dual-fisheye
            // baselines keep a 2-KF scale gauge until metric VI alignment.
            const double max_rig_baseline = camera_.maxPairwiseBaseline();
            bool rig_scale_observable = false;
            if (camera_.isRig() && max_rig_baseline >= 0.10 && ba_poses.size() >= 4) {
                std::vector<size_t> sensor_obs(camera_.sensorCount(), 0);
                for (const auto& e : ba_edges) {
                    if (e.sensor < sensor_obs.size())
                        ++sensor_obs[e.sensor];
                }
                for (unsigned i = 0; i < camera_.sensorCount() && !rig_scale_observable; ++i) {
                    if (sensor_obs[i] < 25)
                        continue;
                    for (unsigned j = i + 1; j < camera_.sensorCount(); ++j) {
                        if (sensor_obs[j] >= 25 && camera_.sameRigidBody(i, j) && camera_.baseline(i, j) > 1e-4) {
                            rig_scale_observable = true;
                            break;
                        }
                    }
                }
            }
            if (!rig_scale_observable && ba_poses.size() >= 3) {
                std::vector<size_t> pose_edge_cnt(ba_poses.size(), 0);
                for (const auto& e : ba_edges) {
                    if (e.pose_idx >= 0 && size_t(e.pose_idx) < pose_edge_cnt.size())
                        ++pose_edge_cnt[size_t(e.pose_idx)];
                }
                size_t fixed_count = 0;
                for (const auto& bp : ba_poses)
                    if (bp.fixed)
                        ++fixed_count;
                // Ensure at least two settled fixed poses anchor the monocular scale gauge
                // (a single fixed pose leaves scale in the BA nullspace and causes monotonic
                // scale collapse; always prefer oldest settled KFs rather than newly tracked
                // unrefined poses so noisy PnP translations are never locked in).
                while (fixed_count < 2) {
                    int best_idx = -1;
                    uint32_t lowest_id = UINT32_MAX;
                    for (size_t i = 1; i < ba_poses.size(); ++i) {
                        if (!ba_poses[i].fixed && pose_edge_cnt[i] >= 5 && ba_poses[i].kf_id < lowest_id) {
                            lowest_id = ba_poses[i].kf_id;
                            best_idx = int(i);
                        }
                    }
                    if (best_idx < 0) {
                        for (size_t i = 0; i < ba_poses.size(); ++i) {
                            if (!ba_poses[i].fixed && ba_poses[i].kf_id < lowest_id) {
                                lowest_id = ba_poses[i].kf_id;
                                best_idx = int(i);
                            }
                        }
                    }
                    if (best_idx < 0)
                        break;
                    ba_poses[size_t(best_idx)].fixed = true;
                    ++fixed_count;
                }
            }

            // Add qualified IMU relative rotation priors and (once metric VI alignment is initialized)
            // local IMU triplet scale/gravity priors so online visual scale never drifts in long corridors.
            const LiveViState live_vi = live_vi_state_;
            std::vector<std::shared_ptr<Keyframe>> local_by_time;
            local_by_time.reserve(ba_poses.size());
            for (const auto& bp : ba_poses) {
                if (auto k = map_.getKeyframe(bp.kf_id))
                    local_by_time.push_back(k);
            }
            std::sort(local_by_time.begin(), local_by_time.end(),
                      [](const auto& a, const auto& b) { return a->timestamp < b->timestamp; });
            for (size_t i = 1; i < local_by_time.size(); ++i) {
                const auto& ka = local_by_time[i - 1];
                const auto& kb = local_by_time[i];
                if (ka->clip_id != kb->clip_id)
                    continue;
                if (!ka->motion.rotation_enabled || !kb->motion.rotation_enabled)
                    continue;
                if (kb->timestamp - ka->timestamp > 1.5)
                    continue;
                const bool use_cal = live_vi.valid && ka->clip_id == live_vi.clip_id &&
                                     ka->motion.source == live_vi.imu_src && kb->motion.source == live_vi.imu_src;
                const auto interval = use_cal
                                          ? integrateRelativeRotation(ka->motion, kb->motion, live_vi.gyro_bias, 2.0,
                                                                      live_vi.timeshift_s)
                                          : integrateRelativeRotation(ka->motion, kb->motion);
                if (!interval)
                    continue;
                const int ia = kf_to_idx.at(ka->id);
                const int ib = kf_to_idx.at(kb->id);
                if (ba_poses[ia].fixed && ba_poses[ib].fixed)
                    continue;
                if (use_cal) {
                    const double cal_sig = std::clamp(live_vi.gyro_med_deg * kDegToRad * 1.8, 0.0035, 0.012);
                    const double sigma = std::hypot(cal_sig, 0.0007 * std::sqrt(interval->dt));
                    constexpr double kLocalRotMult = 12.0;
                    const Eigen::Matrix3d R_vi_delta =
                        live_vi.R_rig_imu * live_vi.imu_src->rig_from_imu.transpose();
                    const Eigen::Matrix3d R_ji =
                        R_vi_delta * interval->current_from_previous * R_vi_delta.transpose();
                    rot_priors.push_back({ia, ib, R_ji,
                                          kLocalRotMult / (sigma * sigma), 2.5 * std::sqrt(kLocalRotMult)});
                } else {
                    const double min_sigma =
                        (kb->motion.source && kb->motion.source->has_calibrated_accel) ? 0.012 : 0.004;
                    const double sigma = std::max(min_sigma, interval->sigma_rad);
                    rot_priors.push_back({ia, ib, interval->current_from_previous, 1.0 / (sigma * sigma), 2.5});
                }
            }
            if (live_vi.valid && live_vi.imu_src && ba_edges.size() >= 1500) {
                std::vector<std::shared_ptr<Keyframe>> vi_chain;
                vi_chain.reserve(local_by_time.size());
                for (const auto& k : local_by_time) {
                    if (k->clip_id != live_vi.clip_id || k->motion.source != live_vi.imu_src ||
                        !isKeyframeInTrustedMetricComponentLocked(*k))
                        continue;
                    if (vi_chain.empty() || k->timestamp - vi_chain.back()->timestamp >= 0.45)
                        vi_chain.push_back(k);
                }
                // Inverse-variance attenuation of local IMU triplet weight by measured early VI gyro
                // residual: crisp calibrated VI rigs (<= 0.10 deg) hold dark-corridor scale firmly,
                // while noisy/fast-motion captures back off so stale-scale triplets never disrupt tracking.
                const double gyro_ratio = std::max(1.0, live_vi.gyro_med_deg / 0.10);
                const double local_imu_mult =
                    std::clamp(double(ba_edges.size()) / 350.0, 6.0, 24.0) / (gyro_ratio * gyro_ratio);
                const Eigen::Matrix3d& R_ri_live = live_vi.R_rig_imu;
                for (size_t i = 0; i + 2 < vi_chain.size(); ++i) {
                    const auto& ka = vi_chain[i];
                    const auto& kb = vi_chain[i + 1];
                    const auto& kc = vi_chain[i + 2];
                    const uint32_t root_a = ka->spanning_root != 0 ? ka->spanning_root : ka->id;
                    const uint32_t root_b = kb->spanning_root != 0 ? kb->spanning_root : kb->id;
                    const uint32_t root_c = kc->spanning_root != 0 ? kc->spanning_root : kc->id;
                    if (root_a != root_b || root_b != root_c)
                        continue;
                    const double dt1 = kb->timestamp - ka->timestamp;
                    const double dt2 = kc->timestamp - kb->timestamp;
                    if (dt1 < 0.30 || dt2 < 0.30 || dt1 > 2.2 || dt2 > 2.2)
                        continue;
                    const int ia = kf_to_idx.at(ka->id);
                    const int ib = kf_to_idx.at(kb->id);
                    const int ic = kf_to_idx.at(kc->id);
                    if (ba_poses[ia].fixed && ba_poses[ib].fixed && ba_poses[ic].fixed)
                        continue;
                    const SE3& Ta = ba_poses[size_t(ia)].pose_cw;
                    const SE3& Tb = ba_poses[size_t(ib)].pose_cw;
                    const SE3& Tc = ba_poses[size_t(ic)].pose_cw;
                    const auto pre1 = preintegrateImuInterval(
                        *live_vi.imu_src, ka->timestamp + live_vi.timeshift_s,
                        kb->timestamp + live_vi.timeshift_s, live_vi.gyro_bias, live_vi.accel_bias);
                    const auto pre2 = preintegrateImuInterval(
                        *live_vi.imu_src, kb->timestamp + live_vi.timeshift_s,
                        kc->timestamp + live_vi.timeshift_s, live_vi.gyro_bias, live_vi.accel_bias);
                    if (!pre1.valid || !pre2.valid || pre1.dt < 0.25 || pre2.dt < 0.25 ||
                        std::abs(pre1.dt - dt1) > 1e-6 || std::abs(pre2.dt - dt2) > 1e-6)
                        continue;
                    const double aa = 1.0 / pre1.dt;
                    const double ab = -(1.0 / pre1.dt + 1.0 / pre2.dt);
                    const double ac = 1.0 / pre2.dt;
                    const Eigen::Vector3d ma = R_ri_live * (pre1.dv - pre1.dp / pre1.dt);
                    const Eigen::Vector3d mb = R_ri_live * (pre2.dp / pre2.dt);
                    const Eigen::Vector3d va = aa * live_vi.imu_src->t_rig_imu - ma;
                    const Eigen::Vector3d vb = ab * live_vi.imu_src->t_rig_imu - mb;
                    const Eigen::Vector3d vc = ac * live_vi.imu_src->t_rig_imu;
                    const Eigen::Vector3d g_term = 0.5 * live_vi.gravity_world * (pre1.dt + pre2.dt);
                    const Eigen::Vector3d r0 = aa * Ta.center() + ab * Tb.center() + ac * Tc.center() +
                                               Ta.R.transpose() * va + Tb.R.transpose() * vb +
                                               Tc.R.transpose() * vc - g_term;
                    // Gate on preintegration validity + finiteness only (Huber loss bounds drifted residuals).
                    if (!r0.allFinite() || r0.norm() > 25.0)
                        continue;
                    const double sig = std::max(0.06, 0.08 * std::sqrt(pre1.dt + pre2.dt));
                    imu_triplets.push_back({ia, ib, ic, aa, ab, ac, va, vb, vc, g_term,
                                            local_imu_mult / (sig * sig), 2.5 * std::sqrt(local_imu_mult)});
                }
            }

            // Soft live GPS ENU position priors and global gimbal attitude priors prevent
            // monocular scale and yaw drift across multi-orbit flights during live tracking.
            // Schedule on monotonic map_.next_kf_id so keyframe culling holding active count
            // flat never stalls refitting, while still staying O(1)-throttled on non-GPS clips.
            const size_t total_live_kfs = map_.numKeyframes();
            const size_t kf_seq = size_t(map_.next_kf_id);
            const size_t gps_refit_interval =
                total_live_kfs < 50 ? 1 : std::min<size_t>(30, std::max<size_t>(10, total_live_kfs / 40));
            const bool need_live_anchor_refit =
                map_.warp_epoch != last_local_gps_fit_warp_epoch_ ||
                kf_seq < last_local_gps_fit_kfs_ ||
                kf_seq >= last_local_gps_fit_kfs_ + gps_refit_interval;
            if (need_live_anchor_refit) {
                std::vector<std::shared_ptr<Keyframe>> all_kfs;
                all_kfs.reserve(map_.keyframe_order.size());
                for (const uint32_t id : map_.keyframe_order) {
                    if (auto k = map_.getKeyframe(id); k && !k->erased)
                        all_kfs.push_back(std::move(k));
                }
                const bool search_dt =
                    !live_gps_anchor_.valid ||
                    kf_seq < last_gps_dt_search_kfs_ ||
                    kf_seq >= last_gps_dt_search_kfs_ + 20;
                const GpsSim3Fit gps_fit =
                    search_dt ? fitGpsSim3(all_kfs, nullptr, live_gps_anchor_.valid ? &live_gps_anchor_.clip_time_offsets : nullptr)
                              : fitGpsSim3(all_kfs, &live_gps_anchor_.clip_time_offsets);
                if (search_dt)
                    last_gps_dt_search_kfs_ = kf_seq;
                if (acceptsLiveGpsFit(gps_fit)) {
                    live_gps_anchor_ = {true, gps_fit.uses_gps_track, gps_fit.scale, gps_fit.R_map_from_enu,
                                        gps_fit.t_map, gps_fit.time_offset_s, gps_fit.clip_time_offsets,
                                        gps_fit.median_err_m, gps_fit.span_m};
                } else if (live_gps_anchor_.valid && live_gps_anchor_.uses_gps_track && all_kfs.size() >= 25 &&
                           (!gps_fit.valid || gps_fit.median_err_m >= std::min(4.0, 0.08 * gps_fit.span_m))) {
                    live_gps_anchor_ = {};
                }
                const GimbalWorldFit gimbal_fit = fitGimbalWorldRotation(all_kfs);
                if (gimbal_fit.valid && gimbal_fit.median_err_deg < 8.0) {
                    live_gimbal_anchor_ = {true, gimbal_fit.R_map_from_enu, gimbal_fit.median_err_deg};
                } else {
                    live_gimbal_anchor_ = {};
                }
                last_local_gps_fit_kfs_ = kf_seq;
                last_local_gps_fit_warp_epoch_ = map_.warp_epoch;
            }
            if (live_gps_anchor_.valid) {
                const double eff_sigma_m = effectiveGpsSigmaM(1.8, live_gps_anchor_.median_err_m, 1.5);
                const double sigma_map = live_gps_anchor_.scale * eff_sigma_m;
                const double inv_var = 1.0 / std::max(1e-8, sigma_map * sigma_map);
                for (size_t i = 0; i < ba_poses.size(); ++i) {
                    if (ba_poses[i].fixed)
                        continue;
                    if (auto k = map_.getKeyframe(ba_poses[i].kf_id)) {
                        if (const auto p_enu = framePositionEnu(k->motion, live_gps_anchor_.timeOffsetFor(k->clip_id, k->motion))) {
                            pos_priors.push_back(
                                {int(i), live_gps_anchor_.mapCenter(*p_enu), inv_var, 2.5});
                        }
                    }
                }
            }
            if (live_gimbal_anchor_.valid) {
                constexpr double kLiveGimbalSigmaDeg = 2.5;
                const double sigma_rad = kLiveGimbalSigmaDeg * kDegToRad;
                const double inv_var = 1.0 / std::max(1e-8, sigma_rad * sigma_rad);
                for (size_t i = 0; i < ba_poses.size(); ++i) {
                    if (ba_poses[i].fixed)
                        continue;
                    if (auto k = map_.getKeyframe(ba_poses[i].kf_id);
                        k && k->motion.attitude_is_gimbal && k->motion.world_from_camera_attitude) {
                        abs_rot_priors.push_back(
                            {int(i), live_gimbal_anchor_.priorRcw(*k->motion.world_from_camera_attitude), inv_var, 2.5});
                    }
                }
            }
            // Gentle observation-count-normalized Huber log-depth anchor at calibrated DA3 metric
            // scale (1.0 m) in Local BA only (Global BA remains pure multi-view MLE): blocks monocular
            // scale collapse across pure rotations, dark corridors, and 4km drives while staying soft
            // enough for high-parallax multi-view visual BA and loop closures to dominate.
            if (!camera_.isRig() && !live_vi.valid && imu_triplets.empty() && !live_gps_anchor_.valid &&
                mono_metric_scale_initialized_.load(std::memory_order_acquire)) {
                std::vector<double> fixed_ratios;
                fixed_ratios.reserve(256);
                std::vector<size_t> pose_depth_cnt(ba_poses.size(), 0);
                for (const auto& e : ba_edges) {
                    if (e.depth_prior > 0.20) {
                        ++pose_depth_cnt[size_t(e.pose_idx)];
                        if (ba_poses[size_t(e.pose_idx)].fixed) {
                            const double zc = (ba_poses[size_t(e.pose_idx)].pose_cw * ba_points[size_t(e.point_idx)].pos).z();
                            if (std::isfinite(zc) && zc > 0.05)
                                fixed_ratios.push_back(zc / e.depth_prior);
                        }
                    }
                }
                if (fixed_ratios.size() >= 15) {
                    const double measured = medianOf(std::vector<double>(fixed_ratios));
                    if (std::isfinite(measured) && measured > 0.0) {
                        std::vector<double> rel_devs;
                        rel_devs.reserve(fixed_ratios.size());
                        for (const double r : fixed_ratios)
                            rel_devs.push_back(std::abs(r - measured) / measured);
                        const double mad_rel = medianOf(std::move(rel_devs));
                        const double s_fixed = detail::fixedDepthScale(measured, mad_rel, center_kf->map_units_per_meter);
                        if (s_fixed > 0.0) {
                            for (auto& e : ba_edges) {
                                if (e.depth_prior > 0.20 && !ba_poses[size_t(e.pose_idx)].fixed) {
                                    const size_t n_obs = std::max<size_t>(12, pose_depth_cnt[size_t(e.pose_idx)]);
                                    // Attenuate mid/far-range priors (>13m) where single-view depth
                                    // uncertainty grows with distance while keeping near/mid-field scale anchored.
                                    const double far_r = e.depth_prior / 13.0;
                                    const double far_w = 1.0 / (1.0 + far_r * far_r);
                                    e.depth_prior *= s_fixed;
                                    e.depth_inv_var = (160.0 / double(n_obs)) * far_w;
                                }
                            }
                        }
                    }
                }
            }
        }

        opts.huber_delta_px = 2.447;
        // Relax online rigid outlier rejection on multi-camera rigs so flexed cross-camera tracks
        // survive into end-of-session soft-rig per-sensor BA.
        opts.outlier_chi2 = camera_.isMultiCameraRig() && config_.enable_soft_rig_refinement ? 25.0 : 5.991;
        const auto stats = optimizeBundleAdjustment(
            camera_, ba_poses, ba_points, ba_edges, rot_priors, opts, stop_, nullptr, pos_priors, abs_rot_priors,
            {}, imu_triplets);
        if (!stats.applied)
            return;

        // Commit optimized poses, points, and outlier pruning under lock.
        // Discard stale local BA commits if a loop closure or global warp advanced warp_epoch
        // while the solver ran unlocked.
        std::lock_guard lock(map_.mutex);
        if (map_.warp_epoch != snapshot_warp_epoch)
            return;
        local_ba_runs_.fetch_add(1, std::memory_order_relaxed);
        for (const auto& bp : ba_poses) {
            if (bp.fixed)
                continue;
            if (auto kf = map_.getKeyframe(bp.kf_id)) {
                kf->pose_cw = bp.pose_cw;
                map_.markKeyframePoseDirty(kf->id);
            }
        }
        for (const auto& xp : ba_points) {
            if (auto lm = map_.getLandmark(xp.lm_id)) {
                if (xp.pos.allFinite()) {
                    lm->position = xp.pos;
                    map_.dirty_landmarks.insert(lm->id);
                }
            }
        }
        for (const auto& e : ba_edges) {
            if (!e.outlier)
                continue;
            map_.removeObservation(ba_poses[e.pose_idx].kf_id, e.obs_idx);
        }
        for (const auto& xp : ba_points) {
            if (auto lm = map_.getLandmark(xp.lm_id))
                map_.updateLandmarkGeometry(*lm);
        }
        ++map_.local_ba_epoch;
        map_.bumpGeometryVersion();
    }

    void SlamEngine::runLiveGpsGlobalBA() {
        if (!has_any_gps_telemetry_.load(std::memory_order_acquire))
            return;
        std::unique_lock warp_lock(rig_warp_mutex_, std::defer_lock);
        if (camera_.isRig() && !config_.allow_load_shedding && !config_.deterministic_ordered_mapping)
            warp_lock.lock();
        std::vector<std::shared_ptr<Keyframe>> ordered_kfs;
        std::vector<BaPose> ba_poses;
        std::vector<BaPoint> ba_points;
        std::vector<BaEdge> ba_edges;
        std::vector<BaRelRotPrior> rot_priors;
        std::vector<BaPosPrior> pos_priors;
        std::vector<BaAbsRotPrior> abs_rot_priors;
        std::vector<BaImuTripletPrior> imu_triplets;
        GpsSim3Fit gps_fit;
        GimbalWorldFit gimbal_fit;
        struct LiveGpsKfSnap {
            uint32_t clip_id = 0;
            uint32_t spanning_root = 0;
            double timestamp = 0.0;
            bool trusted_metric = false;
            FrameMotion motion;
        };
        std::vector<LiveGpsKfSnap> kf_snaps;
        LiveViState live_vi{};
        size_t snapshot_kf_seq = 0;
        uint64_t snapshot_warp_epoch = 0;

        {
            std::lock_guard lock(map_.mutex);
            snapshot_warp_epoch = map_.warp_epoch;
            const size_t n_kfs = map_.numKeyframes();
            const size_t kf_seq = size_t(map_.next_kf_id);
            snapshot_kf_seq = kf_seq;
            const size_t gps_ba_interval = std::max<size_t>(35, n_kfs / 10);
            const size_t last_check_kfs = std::max(last_live_gps_ba_kfs_, last_live_gps_ba_attempted_kfs_);
            if (n_kfs < 20 || (kf_seq >= last_check_kfs && kf_seq < last_check_kfs + gps_ba_interval))
                return;
            last_live_gps_ba_attempted_kfs_ = kf_seq;
            ordered_kfs.reserve(n_kfs);
            for (const uint32_t id : map_.keyframe_order) {
                if (auto kf = map_.getKeyframe(id); kf && !kf->erased)
                    ordered_kfs.push_back(std::move(kf));
            }
            gps_fit = fitGpsSim3(ordered_kfs, nullptr,
                                 live_gps_anchor_.valid ? &live_gps_anchor_.clip_time_offsets : nullptr);
            last_gps_dt_search_kfs_ = kf_seq;
            if (acceptsLiveGpsFit(gps_fit)) {
                live_gps_anchor_ = {true, gps_fit.uses_gps_track, gps_fit.scale, gps_fit.R_map_from_enu,
                                    gps_fit.t_map, gps_fit.time_offset_s, gps_fit.clip_time_offsets,
                                    gps_fit.median_err_m, gps_fit.span_m};
            } else if (live_gps_anchor_.valid && live_gps_anchor_.uses_gps_track && ordered_kfs.size() >= 25 &&
                       (!gps_fit.valid || gps_fit.median_err_m >= std::min(4.0, 0.08 * gps_fit.span_m))) {
                live_gps_anchor_ = {};
            }
            if (!live_gps_anchor_.valid)
                return;
            const CachedGpsAnchor active_gps = live_gps_anchor_;
            last_live_gps_ba_kfs_ = kf_seq;

            std::unordered_map<uint32_t, int> kf_to_idx;
            ba_poses.reserve(ordered_kfs.size());
            for (size_t i = 0; i < ordered_kfs.size(); ++i) {
                kf_to_idx[ordered_kfs[i]->id] = int(i);
                ba_poses.push_back({ordered_kfs[i]->id, ordered_kfs[i]->pose_cw, i == 0});
            }

            std::unordered_map<uint32_t, int> lm_to_idx;
            for (const auto& [lm_id, lm] : map_.landmarks) {
                if (!lm || lm->erased || lm->observations.size() < 2)
                    continue;
                const int pidx = int(ba_points.size());
                lm_to_idx[lm_id] = pidx;
                ba_points.push_back({lm_id, lm->position, false});
                for (const auto& [okf_id, obs_idx] : lm->observations) {
                    const auto it = kf_to_idx.find(okf_id);
                    if (it == kf_to_idx.end())
                        continue;
                    const auto okf = map_.getKeyframe(okf_id);
                    if (!okf || obs_idx >= okf->observations.size())
                        continue;
                    const auto& obs = okf->observations[obs_idx];
                    const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
                    ba_edges.push_back({it->second, pidx, obs_idx, obs.sensor, obs.pixel, iv, false});
                }
            }

            live_vi = live_vi_state_;
            kf_snaps.reserve(ordered_kfs.size());
            for (const auto& k : ordered_kfs) {
                const uint32_t root = k->spanning_root != 0 ? k->spanning_root : k->id;
                kf_snaps.push_back({k->clip_id, root, k->timestamp,
                                    isKeyframeInTrustedMetricComponentLocked(*k), k->motion});
            }

            const double eff_sigma_m = effectiveGpsSigmaM(1.5, active_gps.median_err_m, 1.5);
            const double sigma_map = active_gps.scale * eff_sigma_m;
            const double pos_iv = 1.0 / std::max(1e-8, sigma_map * sigma_map);
            pos_priors.reserve(ordered_kfs.size());
            for (size_t i = 0; i < ordered_kfs.size(); ++i) {
                if (const auto p_enu = framePositionEnu(
                        ordered_kfs[i]->motion, active_gps.timeOffsetFor(ordered_kfs[i]->clip_id, ordered_kfs[i]->motion))) {
                    pos_priors.push_back(
                        {int(i), active_gps.mapCenter(*p_enu), pos_iv, 2.5});
                }
            }

            gimbal_fit = fitGimbalWorldRotation(ordered_kfs);
            if (gimbal_fit.valid && gimbal_fit.median_err_deg < 8.0) {
                live_gimbal_anchor_ = {true, gimbal_fit.R_map_from_enu, gimbal_fit.median_err_deg};
            } else {
                live_gimbal_anchor_ = {};
            }
            last_local_gps_fit_kfs_ = kf_seq;
            last_local_gps_fit_warp_epoch_ = map_.warp_epoch;
            if (live_gimbal_anchor_.valid) {
                const double sigma_rad = 2.5 * kDegToRad;
                const double rot_iv = 1.0 / std::max(1e-8, sigma_rad * sigma_rad);
                abs_rot_priors.reserve(ordered_kfs.size());
                for (size_t i = 0; i < ordered_kfs.size(); ++i) {
                    if (ordered_kfs[i]->motion.attitude_is_gimbal && ordered_kfs[i]->motion.world_from_camera_attitude) {
                        abs_rot_priors.push_back(
                            {int(i), live_gimbal_anchor_.priorRcw(*ordered_kfs[i]->motion.world_from_camera_attitude),
                             rot_iv, 2.5});
                    }
                }
            }
            if (pos_priors.size() >= 10 && abs_rot_priors.size() >= 10 && !ba_poses.empty())
                ba_poses[0].fixed = false;
        }

        if (ba_poses.size() < 10 || ba_points.size() < 50)
            return;

        // Perform gyro integration and IMU preintegration outside map_.mutex so tracking never stalls.
        for (size_t i = 1; i < kf_snaps.size(); ++i) {
            const auto& ka = kf_snaps[i - 1];
            const auto& kb = kf_snaps[i];
            if (ka.clip_id != kb.clip_id || !ka.motion.rotation_enabled || !kb.motion.rotation_enabled ||
                kb.timestamp - ka.timestamp > 1.5)
                continue;
            const bool use_cal = live_vi.valid && ka.clip_id == live_vi.clip_id &&
                                 ka.motion.source == live_vi.imu_src && kb.motion.source == live_vi.imu_src;
            const auto interval = use_cal
                                      ? integrateRelativeRotation(ka.motion, kb.motion, live_vi.gyro_bias, 2.0,
                                                                  live_vi.timeshift_s)
                                      : integrateRelativeRotation(ka.motion, kb.motion);
            if (!interval)
                continue;
            if (use_cal) {
                const double cal_sig = std::clamp(live_vi.gyro_med_deg * kDegToRad * 1.8, 0.0035, 0.012);
                const double sigma = std::hypot(cal_sig, 0.0007 * std::sqrt(interval->dt));
                constexpr double kLiveRotMult = 12.0;
                const Eigen::Matrix3d R_vi_delta =
                    live_vi.R_rig_imu * live_vi.imu_src->rig_from_imu.transpose();
                const Eigen::Matrix3d R_ji =
                    R_vi_delta * interval->current_from_previous * R_vi_delta.transpose();
                rot_priors.push_back({int(i - 1), int(i), R_ji,
                                      kLiveRotMult / (sigma * sigma), 2.5 * std::sqrt(kLiveRotMult)});
            } else {
                const double sigma = std::max(0.004, interval->sigma_rad);
                rot_priors.push_back({int(i - 1), int(i), interval->current_from_previous, 1.0 / (sigma * sigma)});
            }
        }
        if (live_vi.valid && live_vi.imu_src && ba_edges.size() >= 1500) {
            std::vector<size_t> vi_chain;
            vi_chain.reserve(kf_snaps.size());
            for (size_t i = 0; i < kf_snaps.size(); ++i) {
                const auto& k = kf_snaps[i];
                if (!k.trusted_metric || k.clip_id != live_vi.clip_id || k.motion.source != live_vi.imu_src)
                    continue;
                if (vi_chain.empty() || k.spanning_root != kf_snaps[vi_chain.back()].spanning_root ||
                    k.timestamp - kf_snaps[vi_chain.back()].timestamp >= 0.45)
                    vi_chain.push_back(i);
            }
            if (vi_chain.size() >= 3) {
                // Preintegrate each adjacent chain leg once and reuse across consecutive triplets.
                using LegPreint = decltype(preintegrateImuInterval(
                    *live_vi.imu_src, 0.0, 0.0, live_vi.gyro_bias, live_vi.accel_bias));
                std::vector<LegPreint> legs(vi_chain.size() - 1);
                for (size_t i = 0; i + 1 < vi_chain.size(); ++i) {
                    const auto& ka = kf_snaps[vi_chain[i]];
                    const auto& kb = kf_snaps[vi_chain[i + 1]];
                    const double dt = kb.timestamp - ka.timestamp;
                    if (ka.spanning_root == kb.spanning_root && dt >= 0.30 && dt <= 2.2) {
                        auto pre = preintegrateImuInterval(
                            *live_vi.imu_src, ka.timestamp + live_vi.timeshift_s,
                            kb.timestamp + live_vi.timeshift_s, live_vi.gyro_bias, live_vi.accel_bias);
                        if (pre.valid && std::abs(pre.dt - dt) <= 1e-6)
                            legs[i] = pre;
                    }
                }
                const double gyro_ratio = std::max(1.0, live_vi.gyro_med_deg / 0.10);
                const double imu_mult =
                    std::clamp(double(ba_edges.size()) / 350.0, 6.0, 24.0) / (gyro_ratio * gyro_ratio);
                const Eigen::Matrix3d& R_ri_live = live_vi.R_rig_imu;
                for (size_t i = 0; i + 2 < vi_chain.size(); ++i) {
                    const auto& pre1 = legs[i];
                    const auto& pre2 = legs[i + 1];
                    if (!pre1.valid || !pre2.valid || pre1.dt < 0.25 || pre2.dt < 0.25)
                        continue;
                    const int ia = int(vi_chain[i]);
                    const int ib = int(vi_chain[i + 1]);
                    const int ic = int(vi_chain[i + 2]);
                    if (ba_poses[ia].fixed && ba_poses[ib].fixed && ba_poses[ic].fixed)
                        continue;
                    const SE3& Ta = ba_poses[size_t(ia)].pose_cw;
                    const SE3& Tb = ba_poses[size_t(ib)].pose_cw;
                    const SE3& Tc = ba_poses[size_t(ic)].pose_cw;
                    const double aa = 1.0 / pre1.dt;
                    const double ab = -(1.0 / pre1.dt + 1.0 / pre2.dt);
                    const double ac = 1.0 / pre2.dt;
                    const Eigen::Vector3d ma = R_ri_live * (pre1.dv - pre1.dp / pre1.dt);
                    const Eigen::Vector3d mb = R_ri_live * (pre2.dp / pre2.dt);
                    const Eigen::Vector3d va = aa * live_vi.imu_src->t_rig_imu - ma;
                    const Eigen::Vector3d vb = ab * live_vi.imu_src->t_rig_imu - mb;
                    const Eigen::Vector3d vc = ac * live_vi.imu_src->t_rig_imu;
                    const Eigen::Vector3d g_term = 0.5 * live_vi.gravity_world * (pre1.dt + pre2.dt);
                    const Eigen::Vector3d r0 = aa * Ta.center() + ab * Tb.center() + ac * Tc.center() +
                                               Ta.R.transpose() * va + Tb.R.transpose() * vb +
                                               Tc.R.transpose() * vc - g_term;
                    if (!r0.allFinite() || r0.norm() > 25.0)
                        continue;
                    const double sig = std::max(0.06, 0.08 * std::sqrt(pre1.dt + pre2.dt));
                    imu_triplets.push_back({ia, ib, ic, aa, ab, ac, va, vb, vc, g_term,
                                            imu_mult / (sig * sig), 2.5 * std::sqrt(imu_mult)});
                }
            }
        }

        BaOptions opts;
        opts.max_iterations = 8;
        opts.second_pass_iterations = 2;
        opts.huber_delta_px = 2.447;
        opts.outlier_chi2 = 5.991;
        opts.budget_seconds = ba_poses.size() > 350 ? 2.0 : 1.2;
        opts.reject_outliers = true;
        opts.optimize_mono_intrinsics = false;

        const auto stats = optimizeBundleAdjustment(
            camera_, ba_poses, ba_points, ba_edges, rot_priors, opts, stop_, nullptr, pos_priors, abs_rot_priors,
            {}, imu_triplets);
        if (!stats.applied)
            return;

        std::lock_guard lock(map_.mutex);
        if (map_.warp_epoch != snapshot_warp_epoch)
            return;
        last_live_gps_ba_kfs_ = snapshot_kf_seq;
        LOG_INFO("Live GPS Global BA: {} KFs, {} pts, {} GPS priors (med={:.2f}m, s={:.4f}), {} gimbal priors, {} IMU triplets, {} iters",
                 ba_poses.size(), ba_points.size(), pos_priors.size(), gps_fit.median_err_m, gps_fit.scale,
                 abs_rot_priors.size(), imu_triplets.size(), stats.iterations);
        for (const auto& bp : ba_poses) {
            if (bp.fixed)
                continue;
            if (auto kf = map_.getKeyframe(bp.kf_id)) {
                kf->pose_cw = bp.pose_cw;
                map_.markKeyframePoseDirty(kf->id);
            }
        }
        for (const auto& xp : ba_points) {
            if (auto lm = map_.getLandmark(xp.lm_id); lm && xp.pos.allFinite()) {
                lm->position = xp.pos;
                map_.dirty_landmarks.insert(lm->id);
            }
        }
        for (const auto& e : ba_edges) {
            if (e.outlier)
                map_.removeObservation(ba_poses[e.pose_idx].kf_id, e.obs_idx);
        }
        for (const auto& xp : ba_points) {
            if (auto lm = map_.getLandmark(xp.lm_id)) {
                if (lm->observations.size() < 2)
                    map_.eraseLandmark(xp.lm_id, 2);
                else
                    map_.updateLandmarkGeometry(*lm);
            }
        }
        map_.advanceWarpEpoch();
        live_gimbal_anchor_ = {};
        last_local_gps_fit_kfs_ = 0;
        last_local_gps_fit_warp_epoch_ = UINT64_MAX;
        map_.bumpGeometryVersion();
    }

    void SlamEngine::runEarlyMonoIntrinsicsCalibration() {
        if (early_mono_calibrated_ || camera_.isRig() || camera_.monoCameraCount() != 1)
            return;
        const bool auto_est = camera_.monoCalibration().isAutoEstimated();
        if (camera_.isFisheye() && !auto_est)
            return;
        pauseWorkers();
        struct ResumeGuard {
            SlamEngine* self;
            ~ResumeGuard() { self->resumeWorkers(); }
        } resume_guard{this};

        std::vector<std::shared_ptr<Keyframe>> ordered_kfs;
        std::vector<BaPose> ba_poses;
        std::vector<BaPoint> ba_points;
        std::vector<BaEdge> ba_edges;
        std::vector<BaRelRotPrior> rot_priors;
        std::vector<BaPosPrior> pos_priors;
        std::vector<BaAbsRotPrior> abs_rot_priors;
        std::vector<BaDistPrior> dist_priors;
        GpsSim3Fit gps_fit;
        GimbalWorldFit gimbal_fit;
        double pre_med_step = 0.0;

        {
            std::lock_guard lock(map_.mutex);
            for (const uint32_t id : map_.keyframe_order) {
                if (auto kf = map_.getKeyframe(id); kf && !kf->erased)
                    ordered_kfs.push_back(std::move(kf));
            }
            // When Atlas submaps have been spawned, restrict early single-anchor intrinsics BA
            // to the largest connected component so disconnected coordinate frames are never mixed.
            if (!atlas_submap_roots_.empty() && ordered_kfs.size() >= 4) {
                std::unordered_map<uint32_t, size_t> id_to_idx;
                id_to_idx.reserve(ordered_kfs.size());
                for (size_t i = 0; i < ordered_kfs.size(); ++i)
                    id_to_idx[ordered_kfs[i]->id] = i;
                std::vector<std::vector<size_t>> adj(ordered_kfs.size());
                auto link_pair = [&](size_t a, size_t b) {
                    if (a != b) {
                        adj[a].push_back(b);
                        adj[b].push_back(a);
                    }
                };
                for (size_t i = 0; i < ordered_kfs.size(); ++i) {
                    const auto& kf = ordered_kfs[i];
                    if (kf->spanning_parent != 0) {
                        if (const auto it = id_to_idx.find(kf->spanning_parent); it != id_to_idx.end())
                            link_pair(i, it->second);
                    }
                    for (const uint32_t le : kf->loop_edges) {
                        if (const auto it = id_to_idx.find(le); it != id_to_idx.end())
                            link_pair(i, it->second);
                    }
                    for (const auto& [nb_id, w] : kf->covisibility) {
                        if (w >= 12) {
                            if (const auto it = id_to_idx.find(nb_id); it != id_to_idx.end())
                                link_pair(i, it->second);
                        }
                    }
                }
                std::vector<int> comp(ordered_kfs.size(), -1);
                std::vector<std::vector<size_t>> comps;
                std::vector<size_t> q;
                for (size_t i = 0; i < ordered_kfs.size(); ++i) {
                    if (comp[i] >= 0)
                        continue;
                    const int cid = int(comps.size());
                    comps.emplace_back();
                    q.clear();
                    q.push_back(i);
                    comp[i] = cid;
                    for (size_t h = 0; h < q.size(); ++h) {
                        const size_t u = q[h];
                        comps.back().push_back(u);
                        for (const size_t v : adj[u]) {
                            if (comp[v] < 0) {
                                comp[v] = cid;
                                q.push_back(v);
                            }
                        }
                    }
                }
                if (comps.size() > 1) {
                    size_t best = 0;
                    for (size_t c = 1; c < comps.size(); ++c) {
                        if (comps[c].size() > comps[best].size())
                            best = c;
                    }
                    std::sort(comps[best].begin(), comps[best].end());
                    std::vector<std::shared_ptr<Keyframe>> filtered;
                    filtered.reserve(comps[best].size());
                    for (const size_t idx : comps[best])
                        filtered.push_back(std::move(ordered_kfs[idx]));
                    ordered_kfs = std::move(filtered);
                }
            }
            gps_fit = fitGpsSim3(ordered_kfs, nullptr,
                                 live_gps_anchor_.valid ? &live_gps_anchor_.clip_time_offsets : nullptr);
            if (acceptsLiveGpsFit(gps_fit, 15.0)) {
                live_gps_anchor_ = {true, gps_fit.uses_gps_track, gps_fit.scale, gps_fit.R_map_from_enu,
                                    gps_fit.t_map, gps_fit.time_offset_s, gps_fit.clip_time_offsets,
                                    gps_fit.median_err_m, gps_fit.span_m};
            }
            const bool use_gps = live_gps_anchor_.valid;
            const size_t min_kfs = use_gps ? 25 : (early_mono_calib_passes_ == 0 ? kFirstMonoCalibrationKeyframes : 28);
            if (ordered_kfs.size() < min_kfs || (!use_gps && !auto_est)) {
                return;
            }
            if (!use_gps) {
                // Pure visual monocular self-calibration requires viewing rotation diversity so
                // focal length is observable without collapsing depth.
                double max_rot_deg = 0.0;
                const Eigen::Matrix3d R0 = ordered_kfs.front()->pose_cw.R;
                for (size_t i = 1; i < ordered_kfs.size(); ++i) {
                    const double ang = logSO3(ordered_kfs[i]->pose_cw.R * R0.transpose()).norm() * kRadToDeg;
                    if (std::isfinite(ang))
                        max_rot_deg = std::max(max_rot_deg, ang);
                }
                const double min_rot_deg = ordered_kfs.size() < 25 ? 22.0 : 18.0;
                if (max_rot_deg < min_rot_deg) {
                    return;
                }
            }
            // Measure pre-calibration median consecutive KF step for scale continuity.
            {
                std::vector<double> steps;
                steps.reserve(ordered_kfs.size());
                for (size_t i = 1; i < ordered_kfs.size(); ++i) {
                    const double d = (ordered_kfs[i]->pose_cw.center() - ordered_kfs[i - 1]->pose_cw.center()).norm();
                    if (std::isfinite(d) && d > 1e-6)
                        steps.push_back(d);
                }
                if (!steps.empty())
                    pre_med_step = medianOf(std::move(steps));
            }
            std::unordered_map<uint32_t, int> kf_to_idx;
            ba_poses.reserve(ordered_kfs.size());
            for (size_t i = 0; i < ordered_kfs.size(); ++i) {
                kf_to_idx[ordered_kfs[i]->id] = int(i);
                // Fix only KF 0 (6 DOF). For monocular scale gauge without GPS, use a 1-DOF
                // scalar baseline distance prior below instead of fixing all 6 DOF of KF 1,
                // which would otherwise lock R_1*R_0^T to the wrong initial focal length.
                ba_poses.push_back({ordered_kfs[i]->id, ordered_kfs[i]->pose_cw, i == 0});
            }
            if (!use_gps && ordered_kfs.size() >= 2) {
                const Eigen::Vector3d c0 = ordered_kfs.front()->pose_cw.center();
                int anchor_b = 1;
                double d_ab = (ordered_kfs[1]->pose_cw.center() - c0).norm();
                const double min_b = std::max(1e-3, pre_med_step);
                for (size_t i = 1; i < ordered_kfs.size(); ++i) {
                    const double d = (ordered_kfs[i]->pose_cw.center() - c0).norm();
                    if (std::isfinite(d) && d >= min_b) {
                        anchor_b = int(i);
                        d_ab = d;
                        break;
                    }
                }
                if (std::isfinite(d_ab) && d_ab > 1e-5) {
                    const double sigma_d = std::max(1e-4, 0.01 * d_ab);
                    dist_priors.push_back({0, anchor_b, d_ab, 1.0 / (sigma_d * sigma_d)});
                }
            }
            for (const auto& [lm_id, lm] : map_.landmarks) {
                if (!lm || lm->erased || lm->observations.size() < 2)
                    continue;
                const int pidx = int(ba_points.size());
                const size_t edges_before = ba_edges.size();
                for (const auto& [okf_id, obs_idx] : lm->observations) {
                    const auto it = kf_to_idx.find(okf_id);
                    if (it == kf_to_idx.end())
                        continue;
                    const auto okf = map_.getKeyframe(okf_id);
                    if (!okf || obs_idx >= okf->observations.size())
                        continue;
                    const auto& obs = okf->observations[obs_idx];
                    const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
                    ba_edges.push_back({it->second, pidx, obs_idx, obs.sensor, obs.pixel, iv, false});
                }
                // Only points supported by the selected component can follow its scale change.
                if (ba_edges.size() - edges_before >= 2)
                    ba_points.push_back({lm_id, lm->position, false});
                else
                    ba_edges.resize(edges_before);
            }
            for (size_t i = 1; i < ordered_kfs.size(); ++i) {
                const auto& ka = ordered_kfs[i - 1];
                const auto& kb = ordered_kfs[i];
                if (ka->clip_id != kb->clip_id || !ka->motion.rotation_enabled || !kb->motion.rotation_enabled ||
                    kb->timestamp - ka->timestamp > 1.5)
                    continue;
                if (const auto interval = integrateRelativeRotation(ka->motion, kb->motion)) {
                    const double sigma = std::max(0.004, interval->sigma_rad);
                    rot_priors.push_back({int(i - 1), int(i), interval->current_from_previous, 1.0 / (sigma * sigma)});
                }
            }
            if (use_gps) {
                const double sigma_map =
                    live_gps_anchor_.scale * effectiveGpsSigmaM(1.2, live_gps_anchor_.median_err_m, 1.5);
                const double pos_iv = 1.0 / std::max(1e-8, sigma_map * sigma_map);
                for (size_t i = 0; i < ordered_kfs.size(); ++i) {
                    if (const auto p_enu = framePositionEnu(
                            ordered_kfs[i]->motion,
                            live_gps_anchor_.timeOffsetFor(ordered_kfs[i]->clip_id, ordered_kfs[i]->motion))) {
                        pos_priors.push_back(
                            {int(i), live_gps_anchor_.mapCenter(*p_enu), pos_iv, 2.5});
                    }
                }
            }
            gimbal_fit = fitGimbalWorldRotation(ordered_kfs);
            if (gimbal_fit.valid) {
                live_gimbal_anchor_ = {true, gimbal_fit.R_map_from_enu, gimbal_fit.median_err_deg};
            }
            if (live_gimbal_anchor_.valid) {
                const double sigma_rad = 2.0 * kDegToRad;
                const double rot_iv = 1.0 / std::max(1e-8, sigma_rad * sigma_rad);
                for (size_t i = 0; i < ordered_kfs.size(); ++i) {
                    if (ordered_kfs[i]->motion.attitude_is_gimbal && ordered_kfs[i]->motion.world_from_camera_attitude) {
                        abs_rot_priors.push_back(
                            {int(i), live_gimbal_anchor_.priorRcw(*ordered_kfs[i]->motion.world_from_camera_attitude),
                             rot_iv, 2.5});
                    }
                }
            }
            if (pos_priors.size() >= 10 && abs_rot_priors.size() >= 10 && !ba_poses.empty())
                ba_poses[0].fixed = false;
        }

        const size_t min_ba_kfs = live_gps_anchor_.valid ? 25 : (early_mono_calib_passes_ == 0 ? kFirstMonoCalibrationKeyframes : 28);
        const size_t min_ba_pts = 250;
        size_t multi_view_pts = 0;
        if (!live_gps_anchor_.valid && auto_est) {
            std::vector<uint16_t> obs_counts(ba_points.size(), 0);
            for (const auto& e : ba_edges) {
                if (e.point_idx >= 0 && size_t(e.point_idx) < obs_counts.size())
                    ++obs_counts[size_t(e.point_idx)];
            }
            for (const uint16_t c : obs_counts) {
                if (c >= 3)
                    ++multi_view_pts;
            }
        }
        const bool have_multiview_obs = live_gps_anchor_.valid || !auto_est || multi_view_pts >= 100;
        if (ba_poses.size() >= min_ba_kfs && ba_points.size() >= min_ba_pts && have_multiview_obs) {
            BaOptions opts;
            opts.max_iterations = auto_est ? 60 : 40;
            opts.second_pass_iterations = 12;
            opts.huber_delta_px = 2.447;
            opts.outlier_chi2 = 5.991;
            opts.budget_seconds = 2.5;
            opts.initial_lambda = 1e-5;
            opts.reject_outliers = true;
            opts.optimize_mono_intrinsics = true;
            opts.optimize_principal_point = false;
            // On pass 1 (15-25 KFs) solve focal length cleanly without radial-distortion coupling
            // so negative k1 cannot absorb an underestimated focal length; unlock (k1, k2) on pass 2+.
            opts.optimize_distortion = (early_mono_calib_passes_ > 0) || !auto_est;

            // Null-hypothesis model selection for early visual auto-pinhole self-calibration:
            // solve fixed-intrinsics BA first so bas-relief focal/distortion drift along a flat
            // cost valley cannot overshoot focal length on weakly constrained early windows.
            const bool check_null_model =
                !live_gps_anchor_.valid && auto_est && !camera_.monoCalibration().isAutoCircularFisheye();
            double null_fixed_cost = std::numeric_limits<double>::infinity();
            if (check_null_model) {
                auto null_poses = ba_poses;
                auto null_points = ba_points;
                auto null_edges = ba_edges;
                BaOptions null_opts = opts;
                null_opts.max_iterations = 24;
                null_opts.second_pass_iterations = 6;
                null_opts.budget_seconds = 0.6;
                null_opts.optimize_mono_intrinsics = false;
                null_opts.optimize_distortion = false;
                const BaStats null_stats = optimizeBundleAdjustment(
                    camera_, null_poses, null_points, null_edges, rot_priors, null_opts, stop_,
                    nullptr, pos_priors, abs_rot_priors, dist_priors);
                if (null_stats.applied && std::isfinite(null_stats.final_cost) && null_stats.final_cost > 0.0)
                    null_fixed_cost = null_stats.final_cost;
            }

            auto orig_poses = ba_poses;
            auto orig_points = ba_points;
            auto orig_edges = ba_edges;

            CameraModel refined_cam = camera_;
            BaStats stats = optimizeBundleAdjustment(
                camera_, ba_poses, ba_points, ba_edges, rot_priors, opts, stop_,
                &refined_cam, pos_priors, abs_rot_priors, dist_priors);
            const auto& c0 = camera_.monoCalibration();
            const auto& c1 = refined_cam.monoCalibration();
            const double f0 = std::max(50.0, 0.5 * (c0.fx + c0.fy));
            if (early_mono_initial_fx_ <= 0.0)
                early_mono_initial_fx_ = f0;
            const double f_init = std::max(50.0, early_mono_initial_fx_);
            const bool neural_focal_prior = c0.source.find("AnyCalib focal prior") != std::string::npos;
            const double max_f_mult = c0.isAutoCircularFisheye() ? 3.2 : (check_null_model ? 1.65 : 2.8);
            const double min_f_mult = check_null_model ? 0.35 : 0.25;
            double rel_f_shift = std::abs(c1.fx - c0.fx) / f0;
            double cum_f_shift = std::abs(c1.fx - f_init) / f_init;
            double dist_mag = std::max(std::abs(c1.k[0]), std::abs(c1.k[1]));
            double dist_delta = std::max(std::abs(c1.k[0] - c0.k[0]), std::abs(c1.k[1] - c0.k[1]));
            double max_view_ang_deg = 0.0;
            if (ba_poses.size() >= 2) {
                const Eigen::Vector3d z0 = ba_poses[0].pose_cw.R.row(2).transpose();
                for (size_t i = 1; i < ba_poses.size(); ++i) {
                    const double cd = std::clamp(z0.dot(ba_poses[i].pose_cw.R.row(2).transpose()), -1.0, 1.0);
                    max_view_ang_deg = std::max(max_view_ang_deg, std::acos(cd) * kRadToDeg);
                }
            }
            bool null_model_ok = true;
            if (check_null_model && std::isfinite(null_fixed_cost) && null_fixed_cost > 1e-6) {
                if (neural_focal_prior) {
                    // AnyCalib focal prior is already close to true intrinsics; allow smooth refinement
                    // while blocking large bas-relief focal excursions on straight/degenerate windows.
                    if (ba_poses.size() < 25 && rel_f_shift > 0.20)
                        null_model_ok = false;
                    else if ((rel_f_shift > 0.14 || cum_f_shift > 0.22) && stats.final_cost > 0.85 * null_fixed_cost)
                        null_model_ok = false;
                    else if ((rel_f_shift > 0.04 || dist_delta > 0.04) && stats.final_cost > 0.96 * null_fixed_cost)
                        null_model_ok = false;
                } else {
                    if (rel_f_shift > 0.20 && stats.final_cost > 0.88 * null_fixed_cost)
                        null_model_ok = false;
                    else if ((rel_f_shift > 0.04 || dist_delta > 0.04) && stats.final_cost > 0.96 * null_fixed_cost)
                        null_model_ok = false;
                }
                if (opts.optimize_distortion && ba_poses.size() < 55 && dist_mag > 0.35 &&
                    stats.final_cost > 0.75 * null_fixed_cost)
                    null_model_ok = false;

                // Nested likelihood-ratio test: when radial distortion is unlocked alongside a
                // nontrivial focal shift away from the initial prior, verify that moving f beats
                // keeping f fixed with free (k1, k2). Never block focal recovery back toward f_init.
                const bool moving_away_from_init =
                    std::abs(c1.fx - f_init) > std::abs(c0.fx - f_init) + 1e-6;
                if (null_model_ok && opts.optimize_distortion &&
                    (rel_f_shift > 0.06 ||
                     (neural_focal_prior && moving_away_from_init && cum_f_shift > 0.12))) {
                    auto nd_poses = orig_poses;
                    auto nd_points = orig_points;
                    auto nd_edges = orig_edges;
                    BaOptions nd_opts = opts;
                    nd_opts.max_iterations = 30;
                    nd_opts.second_pass_iterations = 8;
                    nd_opts.budget_seconds = 0.8;
                    nd_opts.optimize_mono_intrinsics = true;
                    nd_opts.optimize_focal = false;
                    nd_opts.optimize_distortion = true;
                    CameraModel nd_cam = camera_;
                    const BaStats nd_stats = optimizeBundleAdjustment(
                        camera_, nd_poses, nd_points, nd_edges, rot_priors, nd_opts, stop_,
                        &nd_cam, pos_priors, abs_rot_priors, dist_priors);
                    if (nd_stats.applied && std::isfinite(nd_stats.final_cost) && nd_stats.final_cost > 1e-6) {
                        const double req_gain = std::clamp(0.40 * rel_f_shift, 0.03, 0.12);
                        if (stats.final_cost > (1.0 - req_gain) * nd_stats.final_cost) {
                            const auto& cd = nd_cam.monoCalibration();
                            const double nd_dist_mag = std::max(std::abs(cd.k[0]), std::abs(cd.k[1]));
                            const bool nd_improves =
                                nd_stats.final_cost < 0.96 * null_fixed_cost && nd_dist_mag <= 0.45;
                            if (nd_improves) {
                                LOG_INFO("Early mono intrinsics bas-relief focal excursion blocked "
                                         "({} KFs, f {:.1f}->{:.1f}, cost {:.1f} vs fixed-f+dist {:.1f}); "
                                         "applying distortion-only refinement k1={:.4f} k2={:.4f}",
                                         ba_poses.size(), c0.fx, c1.fx, stats.final_cost,
                                         nd_stats.final_cost, cd.k[0], cd.k[1]);
                                ba_poses = std::move(nd_poses);
                                ba_points = std::move(nd_points);
                                ba_edges = std::move(nd_edges);
                                refined_cam = nd_cam;
                                stats = nd_stats;
                                rel_f_shift = 0.0;
                                cum_f_shift = std::abs(cd.fx - f_init) / f_init;
                                dist_mag = nd_dist_mag;
                                dist_delta = std::max(std::abs(cd.k[0] - c0.k[0]), std::abs(cd.k[1] - c0.k[1]));
                            } else {
                                null_model_ok = false;
                            }
                        }
                    }
                }
            }
            const auto& c1_final = refined_cam.monoCalibration();
            const bool cam_sane = std::isfinite(c1_final.fx) && c1_final.fx >= min_f_mult * f0 &&
                                  c1_final.fx <= max_f_mult * f0 &&
                                  stats.final_cost <= stats.initial_cost && null_model_ok;
            if (stats.applied && !cam_sane && check_null_model) {
                LOG_INFO("Early mono intrinsics update rejected ({} KFs, f {:.1f}->{:.1f}, k1={:.4f} k2={:.4f}, "
                         "cost {:.1f} vs fixed {:.1f})",
                         ba_poses.size(), c0.fx, c1_final.fx, c1_final.k[0], c1_final.k[1], stats.final_cost, null_fixed_cost);
            }
            if (stats.applied && cam_sane) {
                // Normalize scale around KF 0 to preserve pre-calibration median consecutive KF baseline
                // (so the post-calibration map stays aligned with the existing trajectory scale).
                double early_scale_s = 1.0;
                if (pre_med_step > 1e-6 && ba_poses.size() >= 2) {
                    std::vector<double> new_steps;
                    new_steps.reserve(ba_poses.size());
                    for (size_t i = 1; i < ba_poses.size(); ++i) {
                        const double d = (ba_poses[i].pose_cw.center() - ba_poses[i - 1].pose_cw.center()).norm();
                        if (std::isfinite(d) && d > 1e-6)
                            new_steps.push_back(d);
                    }
                    if (!new_steps.empty()) {
                        const double new_med = medianOf(std::move(new_steps));
                        if (new_med > 1e-6) {
                            const double s = pre_med_step / new_med;
                            if (std::isfinite(s) && s >= 0.1 && s <= 10.0 && std::abs(s - 1.0) > 1e-4) {
                                early_scale_s = s;
                                const Eigen::Vector3d c_anchor = ba_poses[0].pose_cw.center();
                                for (size_t i = 1; i < ba_poses.size(); ++i) {
                                    const Eigen::Vector3d c_new = c_anchor + s * (ba_poses[i].pose_cw.center() - c_anchor);
                                    ba_poses[i].pose_cw.t = -(ba_poses[i].pose_cw.R * c_new);
                                }
                                for (auto& xp : ba_points) {
                                    if (!xp.outlier && xp.pos.allFinite())
                                        xp.pos = c_anchor + s * (xp.pos - c_anchor);
                                }
                            }
                        }
                    }
                }
                ++early_mono_calib_passes_;
                // Do not lock early calibration after a focal-only auto-pinhole pass, while focal
                // length or radial distortion is still moving, or on straight walks lacking rotation
                // diversity; let subsequent passes finish converging before locking.
                const bool dist_lock_ok = !check_null_model ||
                                          (dist_delta <= 0.03 && (ba_poses.size() >= 55 || dist_mag <= 0.20));
                const bool view_diverse = !check_null_model || max_view_ang_deg >= 30.0;
                // In distant scenes a small focal error can absorb most of the parallax during
                // a turn. Require the same focal stability as the late pass for offline
                // visual pinhole calibration, even when the early views span a wide angle.
                constexpr double kStableFocalShift = 0.03;
                const double early_focal_limit =
                    check_null_model && !config_.allow_load_shedding ? kStableFocalShift : 0.05;
                if (pos_priors.size() >= 10 || early_mono_calib_passes_ >= 4 ||
                    (opts.optimize_distortion &&
                     ((ba_poses.size() >= 88 && rel_f_shift <= kStableFocalShift && dist_delta <= 0.03) ||
                      (ba_poses.size() >= 25 && rel_f_shift <= early_focal_limit && dist_lock_ok && view_diverse)))) {
                    early_mono_calibrated_ = true;
                }
                LOG_INFO("Early mono intrinsics {} ({} KFs, {} iters, {}): f {:.1f}->{:.1f}, c ({:.1f},{:.1f})->({:.1f},{:.1f}), k1={:.4f} k2={:.4f}",
                         early_mono_calibrated_ ? "lock" : "update", ba_poses.size(), stats.iterations,
                         pos_priors.size() >= 10 ? "gps" : "visual",
                         c0.fx, c1_final.fx, c0.cx, c0.cy, c1_final.cx, c1_final.cy, c1_final.k[0], c1_final.k[1]);
                std::vector<double> post_depths;
                {
                    std::lock_guard lock(map_.mutex);
                    std::unordered_set<uint32_t> scaled_kfs;
                    if (std::abs(early_scale_s - 1.0) > 1e-4)
                        scaled_kfs.reserve(ba_poses.size());
                    for (const auto& bp : ba_poses) {
                        if (std::abs(early_scale_s - 1.0) > 1e-4)
                            scaled_kfs.insert(bp.kf_id);
                        if (bp.fixed)
                            continue;
                        if (auto kf = map_.getKeyframe(bp.kf_id)) {
                            kf->pose_cw = bp.pose_cw;
                            map_.markKeyframePoseDirty(kf->id);
                        }
                    }
                    if (!scaled_kfs.empty()) {
                        for (auto& rec : map_.trajectory) {
                            if (scaled_kfs.contains(rec.ref_kf_id))
                                rec.rel_pose_from_ref.t *= early_scale_s;
                        }
                    }
                    for (const auto& xp : ba_points) {
                        if (auto lm = map_.getLandmark(xp.lm_id); lm && !xp.outlier && xp.pos.allFinite()) {
                            lm->position = xp.pos;
                            map_.dirty_landmarks.insert(lm->id);
                        }
                    }
                    for (const auto& e : ba_edges) {
                        if (e.outlier || ba_points[e.point_idx].outlier)
                            map_.removeObservation(ba_poses[e.pose_idx].kf_id, e.obs_idx);
                    }
                    for (const auto& xp : ba_points) {
                        if (auto lm = map_.getLandmark(xp.lm_id)) {
                            if (xp.outlier || lm->observations.size() < 2)
                                map_.eraseLandmark(xp.lm_id, 2);
                            else
                                map_.updateLandmarkGeometry(*lm);
                        }
                    }
                    for (const auto& bp : ba_poses)
                        map_.updateCovisibility(bp.kf_id);
                    if (const auto last_kf = map_.getKeyframe(ba_poses.back().kf_id)) {
                        for (const uint32_t lm_id : last_kf->landmark_ids) {
                            if (lm_id == 0)
                                continue;
                            if (const auto lm = map_.getLandmark(lm_id)) {
                                const double d = (last_kf->pose_cw * lm->position).norm();
                                if (std::isfinite(d) && d > 1e-3)
                                    post_depths.push_back(d);
                            }
                        }
                    }
                    const auto post_gps = fitGpsSim3(ordered_kfs);
                    if (acceptsLiveGpsFit(post_gps)) {
                        live_gps_anchor_ = {true, post_gps.uses_gps_track, post_gps.scale, post_gps.R_map_from_enu,
                                            post_gps.t_map, post_gps.time_offset_s, post_gps.clip_time_offsets,
                                            post_gps.median_err_m, post_gps.span_m};
                    }
                    const auto post_gimbal = fitGimbalWorldRotation(ordered_kfs);
                    if (post_gimbal.valid && post_gimbal.median_err_deg < 8.0) {
                        live_gimbal_anchor_ = {true, post_gimbal.R_map_from_enu, post_gimbal.median_err_deg};
                    }
                    last_live_gps_ba_kfs_ = size_t(map_.next_kf_id);
                    map_.advanceWarpEpoch();
                    map_.bumpGeometryVersion();
                }
                updateCameraModel(refined_cam);
                has_velocity_ = false;
                recent_steps_.clear();
                if (!post_depths.empty())
                    prev_median_depth_ = medianOf(std::move(post_depths));
            }
        }
    }

    bool SlamEngine::runEarlyViMetricRescale() {
        if (early_vi_rescaled_)
            return false;
        pauseWorkers();
        struct ResumeGuard {
            SlamEngine* self;
            ~ResumeGuard() { self->resumeWorkers(); }
        } resume_guard{this};

        struct ViClipGroup {
            uint32_t clip_id = 0;
            std::shared_ptr<const ImuMeasurements> imu_src;
            std::vector<std::shared_ptr<Keyframe>> kfs;
        };
        std::vector<ViClipGroup> clip_groups;
        {
            std::lock_guard lock(map_.mutex);
            for (const uint32_t id : map_.keyframe_order) {
                const auto kf = map_.getKeyframe(id);
                if (!kf || kf->erased || !kf->motion.source || !kf->motion.source->has_calibrated_accel ||
                    kf->motion.source->samples.size() < 100)
                    continue;
                auto it = std::find_if(clip_groups.begin(), clip_groups.end(), [&](const ViClipGroup& g) {
                    return g.clip_id == kf->clip_id && g.imu_src == kf->motion.source;
                });
                if (it == clip_groups.end()) {
                    clip_groups.push_back({kf->clip_id, kf->motion.source, {kf}});
                } else {
                    it->kfs.push_back(kf);
                }
            }
        }
        std::stable_sort(clip_groups.begin(), clip_groups.end(),
                         [](const ViClipGroup& a, const ViClipGroup& b) { return a.kfs.size() > b.kfs.size(); });

        std::shared_ptr<const ImuMeasurements> imu_src;
        uint32_t imu_clip = 0;
        std::vector<std::shared_ptr<Keyframe>> vi_kfs_ptrs;
        ViMetricAlignResult aligned;
        double dur_s = 0.0;
        double raw_path = 0.0;
        bool early_accepted = false;
        for (auto& group : clip_groups) {
            if (group.kfs.size() < 18)
                continue;
            std::sort(group.kfs.begin(), group.kfs.end(),
                      [](const auto& a, const auto& b) { return a->timestamp < b->timestamp; });
            const double group_dur_s = group.kfs.back()->timestamp - group.kfs.front()->timestamp;
            if (group_dur_s < 6.5)
                continue;

            const double t_base = std::min(group.kfs.front()->timestamp, group.imu_src->samples.front().time) - 1.0;
            const double t_end_imu = group.kfs.back()->timestamp + 0.1;
            std::vector<ViImuSample> vi_imu;
            for (const auto& s : group.imu_src->samples) {
                if (s.time > t_end_imu)
                    break;
                ViImuSample out;
                out.timestamp_ns = uint64_t(std::max<long long>(0LL, std::llround((s.time - t_base) * 1e9)));
                out.gyro_radps = {s.angular_velocity.x(), s.angular_velocity.y(), s.angular_velocity.z()};
                out.accel_mps2 = {s.acceleration.x(), s.acceleration.y(), s.acceleration.z()};
                vi_imu.push_back(out);
            }
            std::vector<ViKeyframePose> vi_kfs;
            vi_kfs.reserve(group.kfs.size());
            double group_raw_path = 0.0;
            for (size_t i = 0; i < group.kfs.size(); ++i) {
                const SE3 T_wc = group.kfs[i]->pose_cw.inverse();
                if (i > 0)
                    group_raw_path += (T_wc.t - group.kfs[i - 1]->pose_cw.center()).norm();
                ViKeyframePose kp;
                kp.timestamp_ns = uint64_t(std::max<long long>(0LL, std::llround((group.kfs[i]->timestamp - t_base) * 1e9)));
                kp.p_w_c0 = {T_wc.t.x(), T_wc.t.y(), T_wc.t.z()};
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        kp.R_w_c0[size_t(3 * r + c)] = T_wc.R(r, c);
                vi_kfs.push_back(kp);
            }
            std::array<double, 9> R_ri_arr{};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    R_ri_arr[size_t(3 * r + c)] = group.imu_src->rig_from_imu(r, c);
            const std::array<double, 3> t_ri_arr{
                group.imu_src->t_rig_imu.x(), group.imu_src->t_rig_imu.y(), group.imu_src->t_rig_imu.z()};

            ViMetricAlignOptions aopts;
            aopts.refine_timeshift = true;
            const auto cand = alignVisualInertialMetric(vi_kfs, vi_imu, R_ri_arr, t_ri_arr, aopts);
            const Eigen::Vector3d ba_chk(cand.accel_bias_mps2[0], cand.accel_bias_mps2[1], cand.accel_bias_mps2[2]);
            const bool mature_recovery =
                group.kfs.size() >= 70 && cand.gyro_median_error_deg <= 0.15 && ba_chk.norm() <= 0.25;
            const double max_pos_rms = mature_recovery ? 0.16 : 0.08;
            const double max_vel_rms = mature_recovery ? 0.32 : 0.25;
            if (!cand.valid || !(cand.metres_per_unit > 0.05 && cand.metres_per_unit < 20.0) ||
                cand.gyro_median_error_deg > 0.35 || cand.pos_residual_rms_m > max_pos_rms ||
                cand.vel_residual_rms_mps > max_vel_rms || cand.metres_per_unit * group_raw_path < 3.0 ||
                !ba_chk.allFinite() || ba_chk.norm() > 0.50) {
                LOG_DEBUG("Early VI rescale skipped on clip {} at {} KFs: valid={} s={:.3f} gmed={:.3f}deg pos={:.3f}m vel={:.3f}m/s path={:.1f}m |ba|={:.3f}",
                          group.clip_id, group.kfs.size(), cand.valid ? 1 : 0, cand.metres_per_unit,
                          cand.gyro_median_error_deg, cand.pos_residual_rms_m, cand.vel_residual_rms_mps,
                          cand.metres_per_unit * group_raw_path, ba_chk.norm());
                continue;
            }
            imu_src = std::move(group.imu_src);
            imu_clip = group.clip_id;
            vi_kfs_ptrs = std::move(group.kfs);
            aligned = cand;
            dur_s = group_dur_s;
            raw_path = group_raw_path;
            early_accepted = true;
            break;
        }
        if (!early_accepted || !imu_src)
            return false;

        const double sc = aligned.metres_per_unit;
        Eigen::Matrix3d R_ri_ref = imu_src->rig_from_imu;
        if (aligned.has_refined_extrinsic) {
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    R_ri_ref(r, c) = aligned.R_cam0_imu_refined[size_t(3 * r + c)];
        }
        Eigen::Matrix3d Rz;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                Rz(r, c) = aligned.R_zup_world[size_t(3 * r + c)];
        const Eigen::Vector3d bg(aligned.gyro_bias_radps[0], aligned.gyro_bias_radps[1], aligned.gyro_bias_radps[2]);
        const Eigen::Vector3d ba(aligned.accel_bias_mps2[0], aligned.accel_bias_mps2[1], aligned.accel_bias_mps2[2]);

        // 1. Rescale & gravity-align the early map in-place into exact metric Z-up coordinates.
        {
            std::lock_guard lock(map_.mutex);
            for (auto& [id, kf] : map_.keyframes) {
                if (!kf || kf->erased)
                    continue;
                const Eigen::Matrix3d R_new = kf->pose_cw.R * Rz.transpose();
                const Eigen::Vector3d c_new = sc * (Rz * kf->pose_cw.center());
                kf->pose_cw = SE3(R_new, -(R_new * c_new));
                map_.markKeyframePoseDirty(kf->id);
            }
            for (auto& [id, lm] : map_.landmarks) {
                if (!lm || lm->erased)
                    continue;
                lm->position = sc * (Rz * lm->position);
                map_.updateLandmarkGeometry(*lm);
                map_.dirty_landmarks.insert(lm->id);
            }
            map_.rescaleCameraUnits([&](uint32_t) { return sc; });
            for (auto& rec : map_.trajectory) {
                rec.rel_pose_from_ref.t *= sc;
                const Eigen::Matrix3d R_new = rec.cached_pose_cw.R * Rz.transpose();
                const Eigen::Vector3d c_new = sc * (Rz * rec.cached_pose_cw.center());
                rec.cached_pose_cw = SE3(R_new, -(R_new * c_new));
            }
            // Structure-only landmark polish with fixed metric poses so secondary lenses reconcile t_sr.
            constexpr double kDelta2 = 2.447 * 2.447;
            for (auto& [lm_id, lm] : map_.landmarks) {
                if (!lm || lm->erased || lm->observations.size() < 2)
                    continue;
                Eigen::Vector3d X = lm->position;
                for (int iter = 0; iter < 6; ++iter) {
                    Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
                    Eigen::Vector3d g = Eigen::Vector3d::Zero();
                    int valid_obs = 0;
                    for (const auto& [kf_id, obs_idx] : lm->observations) {
                        const auto kf = map_.getKeyframe(kf_id);
                        if (!kf || kf->erased || obs_idx >= kf->observations.size())
                            continue;
                        const auto& obs = kf->observations[obs_idx];
                        Eigen::Vector2d uv;
                        Eigen::Matrix<double, 2, 3> J_proj;
                        if (!camera_.projectRigWithJacobian(obs.sensor, kf->pose_cw * X, uv, J_proj, false))
                            continue;
                        const Eigen::Vector2d r = uv - obs.pixel;
                        const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
                        const double e2 = iv * r.squaredNorm();
                        const double w = e2 <= kDelta2 ? 1.0 : std::sqrt(kDelta2 / e2);
                        const Eigen::Matrix<double, 2, 3> J = J_proj * kf->pose_cw.R;
                        H.noalias() += (w * iv) * (J.transpose() * J);
                        g.noalias() += (w * iv) * (J.transpose() * r);
                        ++valid_obs;
                    }
                    if (valid_obs < 2)
                        break;
                    H.diagonal().array() += 1e-4;
                    const Eigen::Vector3d dX = H.ldlt().solve(-g);
                    if (!dX.allFinite() || dX.squaredNorm() > 4.0)
                        break;
                    X += dX;
                    if (dX.squaredNorm() < 1e-8)
                        break;
                }
                if (X.allFinite()) {
                    lm->position = X;
                    map_.updateLandmarkGeometry(*lm);
                }
            }
            // Invalidate pre-rescale coordinate-frame anchors and loop streak entries.
            live_gps_anchor_ = {};
            last_live_gps_ba_kfs_ = 0;
            last_gps_dt_search_kfs_ = 0;
            last_local_gps_fit_kfs_ = 0;
            last_local_gps_fit_warp_epoch_ = UINT64_MAX;
            live_gimbal_anchor_ = {};
            loop_consistency_.clear();
            map_.advanceWarpEpoch();
            map_.bumpGeometryVersion();
        }
        has_velocity_ = false;
        prev_median_depth_ *= sc;

        // 2. Fast mini Metric VI-BA on the early keyframes so poses & landmarks settle at scale=1.0.
        std::vector<BaPose> ba_poses;
        std::vector<BaPoint> ba_points;
        std::vector<BaEdge> ba_edges;
        std::vector<BaRelRotPrior> rot_priors;
        std::vector<BaPosPrior> pos_priors;
        std::vector<BaAbsRotPrior> abs_rot_priors;
        std::vector<BaDistPrior> dist_priors;
        std::vector<BaImuTripletPrior> imu_triplets;
        {
            std::lock_guard lock(map_.mutex);
            std::unordered_map<uint32_t, int> kf_to_idx;
            std::vector<std::shared_ptr<Keyframe>> ordered;
            for (const uint32_t id : map_.keyframe_order) {
                if (auto kf = map_.getKeyframe(id); kf && !kf->erased) {
                    kf_to_idx[id] = int(ba_poses.size());
                    ba_poses.push_back({id, kf->pose_cw, false});
                    ordered.push_back(kf);
                }
            }
            if (ba_poses.size() >= 6) {
                pos_priors.push_back({0, ba_poses[0].pose_cw.center(), 1.0 / (0.05 * 0.05), 10.0});
                abs_rot_priors.push_back({0, ba_poses[0].pose_cw.R, 1.0 / (0.20 * 0.20), 10.0});
                // Lock global chord distances at the verified VI metric scale during the early
                // settling pass so reconciling the physical rig baseline (t_sr) cannot shrink
                // poses back toward the pre-rescale scale.
                const std::array<int, 3> anchors{0, int(ba_poses.size() / 2), int(ba_poses.size() - 1)};
                for (size_t a = 0; a < anchors.size(); ++a) {
                    for (size_t b = a + 1; b < anchors.size(); ++b) {
                        const int ia = anchors[a], ib = anchors[b];
                        const double d = (ba_poses[size_t(ib)].pose_cw.center() -
                                          ba_poses[size_t(ia)].pose_cw.center())
                                             .norm();
                        if (std::isfinite(d) && d >= 0.5) {
                            const double sig_d = std::max(0.02, 0.015 * d);
                            dist_priors.push_back({ia, ib, d, 1.0 / (sig_d * sig_d)});
                        }
                    }
                }
                for (const auto& [lm_id, lm] : map_.landmarks) {
                    if (!lm || lm->erased || lm->observations.size() < 2)
                        continue;
                    int valid = 0;
                    for (const auto& [okf, oi] : lm->observations)
                        if (kf_to_idx.contains(okf))
                            ++valid;
                    if (valid < 2)
                        continue;
                    const int pidx = int(ba_points.size());
                    ba_points.push_back({lm_id, lm->position, false});
                    for (const auto& [okf, oi] : lm->observations) {
                        const auto it = kf_to_idx.find(okf);
                        if (it == kf_to_idx.end())
                            continue;
                        const auto kf = map_.getKeyframe(okf);
                        if (!kf || oi >= kf->observations.size())
                            continue;
                        const auto& obs = kf->observations[oi];
                        const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
                        ba_edges.push_back({it->second, pidx, oi, obs.sensor, obs.pixel, iv, false});
                    }
                }
                const Eigen::Matrix3d R_early_delta = R_ri_ref * imu_src->rig_from_imu.transpose();
                for (size_t i = 1; i < ordered.size(); ++i) {
                    const auto interval = integrateRelativeRotation(
                        ordered[i - 1]->motion, ordered[i]->motion, bg, 2.0, aligned.timeshift_cam_imu_s);
                    if (!interval)
                        continue;
                    const double sigma = std::max(0.010, interval->sigma_rad);
                    const Eigen::Matrix3d R_ji =
                        R_early_delta * interval->current_from_previous * R_early_delta.transpose();
                    rot_priors.push_back({int(i - 1), int(i), R_ji,
                                          6.0 / (sigma * sigma), 2.5 * std::sqrt(6.0)});
                }
                std::vector<int> chain;
                for (size_t i = 0; i < ordered.size(); ++i) {
                    if (chain.empty() || ordered[i]->timestamp - ordered[size_t(chain.back())]->timestamp >= 0.50)
                        chain.push_back(int(i));
                }
                const Eigen::Vector3d g_world(0.0, 0.0, -9.80665);
                for (size_t m = 0; m + 2 < chain.size(); ++m) {
                    const int ia = chain[m], ib = chain[m + 1], ic = chain[m + 2];
                    const double dt1 = ordered[size_t(ib)]->timestamp - ordered[size_t(ia)]->timestamp;
                    const double dt2 = ordered[size_t(ic)]->timestamp - ordered[size_t(ib)]->timestamp;
                    const auto pre1 = preintegrateImuInterval(
                        *imu_src, ordered[size_t(ia)]->timestamp + aligned.timeshift_cam_imu_s,
                        ordered[size_t(ib)]->timestamp + aligned.timeshift_cam_imu_s, bg, ba);
                    const auto pre2 = preintegrateImuInterval(
                        *imu_src, ordered[size_t(ib)]->timestamp + aligned.timeshift_cam_imu_s,
                        ordered[size_t(ic)]->timestamp + aligned.timeshift_cam_imu_s, bg, ba);
                    if (!pre1.valid || !pre2.valid || pre1.dt < 0.25 || pre2.dt < 0.25 ||
                        std::abs(pre1.dt - dt1) > 1e-6 || std::abs(pre2.dt - dt2) > 1e-6)
                        continue;
                    const double aa = 1.0 / pre1.dt;
                    const double ab = -(1.0 / pre1.dt + 1.0 / pre2.dt);
                    const double ac = 1.0 / pre2.dt;
                    const Eigen::Vector3d ma = R_ri_ref * (pre1.dv - pre1.dp / pre1.dt);
                    const Eigen::Vector3d mb = R_ri_ref * (pre2.dp / pre2.dt);
                    const double sig = std::max(0.06, 0.075 * std::sqrt(pre1.dt + pre2.dt));
                    constexpr double kMult = 80.0;
                    imu_triplets.push_back({ia, ib, ic, aa, ab, ac,
                                            aa * imu_src->t_rig_imu - ma,
                                            ab * imu_src->t_rig_imu - mb,
                                            ac * imu_src->t_rig_imu,
                                            0.5 * g_world * (pre1.dt + pre2.dt),
                                            kMult / (sig * sig), 2.5 * std::sqrt(kMult)});
                }
            }
        }
        if (ba_poses.size() >= 6 && ba_points.size() >= 50 && imu_triplets.size() >= 8) {
            BaOptions opts;
            opts.max_iterations = 14;
            opts.second_pass_iterations = 6;
            opts.budget_seconds = 0.8;
            opts.initial_lambda = 1e-4;
            const auto st = optimizeBundleAdjustment(
                camera_, ba_poses, ba_points, ba_edges, rot_priors, opts, stop_,
                nullptr, pos_priors, abs_rot_priors, dist_priors, imu_triplets);
            if (st.applied) {
                std::lock_guard lock(map_.mutex);
                for (const auto& bp : ba_poses) {
                    if (auto kf = map_.getKeyframe(bp.kf_id)) {
                        kf->pose_cw = bp.pose_cw;
                        map_.markKeyframePoseDirty(kf->id);
                    }
                }
                for (const auto& xp : ba_points) {
                    if (auto lm = map_.getLandmark(xp.lm_id); lm && xp.pos.allFinite()) {
                        lm->position = xp.pos;
                        map_.updateLandmarkGeometry(*lm);
                        map_.dirty_landmarks.insert(lm->id);
                    }
                }
                for (const auto& e : ba_edges) {
                    if (!e.outlier)
                        continue;
                    map_.removeObservation(ba_poses[size_t(e.pose_idx)].kf_id, e.obs_idx);
                }
                map_.advanceWarpEpoch();
                map_.bumpGeometryVersion();
            }
        }

        {
            std::lock_guard lock(map_.mutex);
            live_vi_state_.valid = true;
            live_vi_state_.clip_id = imu_clip;
            live_vi_state_.imu_src = imu_src;
            live_vi_state_.timeshift_s = aligned.timeshift_cam_imu_s;
            live_vi_state_.gyro_med_deg = aligned.gyro_median_error_deg;
            live_vi_state_.R_rig_imu = R_ri_ref;
            live_vi_state_.gyro_bias = bg;
            live_vi_state_.accel_bias = ba;
            live_vi_state_.gravity_world = Eigen::Vector3d(0.0, 0.0, -9.80665);
            for (const auto& vkf : vi_kfs_ptrs) {
                if (vkf) {
                    const uint32_t root = (vkf->spanning_root != 0) ? vkf->spanning_root : vkf->id;
                    unscaled_submap_roots_.erase(root);
                }
            }
        }
        early_vi_rescaled_ = true;
        LOG_INFO("Early online VI metric scale initialized at {} KFs ({:.1f}s, {:.1f}m): s={:.5f} m/unit, "
                 "shift={:+.2f} ms, gyro_med={:.3f} deg, triplets={}",
                 vi_kfs_ptrs.size(), dur_s, sc * raw_path, sc,
                 aligned.timeshift_cam_imu_s * 1e3, aligned.gyro_median_error_deg, imu_triplets.size());
        return true;
    }

    namespace {
        // Triangulate a cross-sensor stereo pair on a calibrated rig and validate central-lens ray angle,
        // baseline, depth, parallax, and bidirectional reprojection (<= 2.5 px).
        TriangulatedPoint triangulateValidRigStereo(const CameraModel& camera,
                                                    const SE3& pose_cw,
                                                    const Observation& o1,
                                                    const Observation& o2,
                                                    const double min_parallax_deg) {
            constexpr double kMinCentralLensCos = 0.3420201433256687; // cos(70 deg)
            if (o1.sensor == o2.sensor)
                return {};
            if ((camera.R_sr(o1.sensor) * o1.rig_dir).z() < kMinCentralLensCos ||
                (camera.R_sr(o2.sensor) * o2.rig_dir).z() < kMinCentralLensCos)
                return {};
            const double pair_baseline = (o1.rig_origin - o2.rig_origin).norm();
            if (!(pair_baseline >= 0.05))
                return {};
            const auto tri = triangulateRigObservations(
                pose_cw, o1.rig_origin, o1.rig_dir,
                pose_cw, o2.rig_origin, o2.rig_dir);
            const double max_stereo_depth = 80.0 * pair_baseline;
            if (!tri.valid || !tri.position.allFinite() ||
                tri.depth1 > max_stereo_depth || tri.depth2 > max_stereo_depth)
                return {};
            const double parallax_deg = std::acos(std::clamp(tri.cos_parallax, -1.0, 1.0)) * kRadToDeg;
            if (parallax_deg < min_parallax_deg || parallax_deg > 165.0)
                return {};
            Eigen::Vector2d uv1, uv2;
            const Eigen::Vector3d p_rig = pose_cw * tri.position;
            if (!camera.projectRig(o1.sensor, p_rig, uv1, true) ||
                !camera.projectRig(o2.sensor, p_rig, uv2, true))
                return {};
            if ((uv1 - o1.pixel).squaredNorm() > 6.25 || (uv2 - o2.pixel).squaredNorm() > 6.25)
                return {};
            return tri;
        }
    } // namespace

    void SlamEngine::triangulateKeyframeStereo(const std::shared_ptr<Keyframe>& kf, FrameData* frame_to_sync) {
        if (!kf || !camera_.isRig() || camera_.maxPairwiseBaseline() < 0.10)
            return;
        for (size_t i = 0; i < kf->observations.size(); ++i) {
            if (kf->landmark_ids[i] != 0)
                continue;
            const int32_t partner = kf->observations[i].stereo_partner;
            if (partner < 0 || size_t(partner) >= kf->observations.size() || size_t(partner) == i)
                continue;
            if (kf->landmark_ids[size_t(partner)] != 0)
                continue;
            const auto& o1 = kf->observations[i];
            const auto& o2 = kf->observations[size_t(partner)];
            const auto tri = triangulateValidRigStereo(camera_, kf->pose_cw, o1, o2, 1.2);
            if (!tri.valid)
                continue;
            auto lm = map_.createLandmark(tri.position, kf->id, o1.color);
            map_.addObservation(kf->id, uint32_t(i), lm->id);
            map_.addObservation(kf->id, uint32_t(partner), lm->id);
            map_.updateLandmarkGeometry(*lm);
            if (frame_to_sync && i < frame_to_sync->landmark_ids.size() &&
                size_t(partner) < frame_to_sync->landmark_ids.size()) {
                frame_to_sync->landmark_ids[i] = lm->id;
                frame_to_sync->landmark_ids[size_t(partner)] = lm->id;
            }
        }
    }

    bool SlamEngine::runEarlyStereoMetricRescale() {
        if (early_stereo_scale_confirmed_ || early_stereo_warned_ ||
            !camera_.isRig() || camera_.maxPairwiseBaseline() < 0.10)
            return false;

        pauseWorkers();
        struct ResumeGuard {
            SlamEngine* self;
            ~ResumeGuard() { self->resumeWorkers(); }
        } resume_guard{this};

        const SE3 id_pose;
        std::vector<double> log_ratios;
        std::unordered_set<uint32_t> kfs_with_samples;
        {
            std::lock_guard lock(map_.mutex);
            for (const uint32_t kf_id : map_.keyframe_order) {
                const auto kf = map_.getKeyframe(kf_id);
                if (!kf || kf->erased)
                    continue;
                for (size_t i = 0; i < kf->observations.size(); ++i) {
                    const uint32_t lm_id = kf->landmark_ids[i];
                    if (lm_id == 0)
                        continue;
                    const int32_t j = kf->observations[i].stereo_partner;
                    if (j < 0 || size_t(j) >= kf->observations.size() || size_t(j) == i)
                        continue;
                    if (j < int32_t(i) && kf->landmark_ids[size_t(j)] == lm_id)
                        continue;
                    const auto lm = map_.getLandmark(lm_id);
                    if (!lm || lm->erased)
                        continue;
                    bool seen_other_kf = false;
                    bool stereo_created_in_creator = false;
                    int creator_first_sensor = -1;
                    for (const auto& [okf, oidx] : lm->observations) {
                        if (okf != kf->id)
                            seen_other_kf = true;
                        if (okf == lm->created_kf_id) {
                            if (const auto ckf = map_.getKeyframe(okf); ckf && oidx < ckf->observations.size()) {
                                const int s = int(ckf->observations[oidx].sensor);
                                if (creator_first_sensor < 0)
                                    creator_first_sensor = s;
                                else if (creator_first_sensor != s)
                                    stereo_created_in_creator = true;
                            }
                        }
                    }
                    // Skip stereo-created landmarks so med_log strictly measures temporal map scale.
                    if (!seen_other_kf || stereo_created_in_creator || kf->landmark_ids[size_t(j)] == lm_id)
                        continue;
                    const auto& o1 = kf->observations[i];
                    const auto& o2 = kf->observations[size_t(j)];
                    const auto tri = triangulateValidRigStereo(camera_, id_pose, o1, o2, 2.0);
                    if (!tri.valid)
                        continue;
                    const double d_st = tri.depth1;
                    const double d_map = (kf->pose_cw * lm->position - o1.rig_origin).norm();
                    if (!(d_st > 1e-4) || !(d_map > 1e-4) || !std::isfinite(d_map))
                        continue;
                    log_ratios.push_back(std::log(d_st / d_map));
                    kfs_with_samples.insert(kf->id);
                }
            }
        }

        if (log_ratios.size() < 40 || kfs_with_samples.size() < 2)
            return false;

        const double med_log = medianOf(log_ratios);
        std::vector<double> abs_dev;
        abs_dev.reserve(log_ratios.size());
        for (const double v : log_ratios)
            abs_dev.push_back(std::abs(v - med_log));
        const double sigma_log = 1.4826 * medianOf(std::move(abs_dev));
        if (!std::isfinite(med_log) || !std::isfinite(sigma_log) || sigma_log > std::log(1.30))
            return false;

        if (std::abs(med_log) <= std::log(1.03)) {
            early_stereo_scale_confirmed_ = true;
            {
                std::lock_guard lock(map_.mutex);
                for (const uint32_t kid : map_.keyframe_order) {
                    if (const auto kf = map_.getKeyframe(kid); kf && !kf->erased)
                        triangulateKeyframeStereo(kf, nullptr);
                }
            }
            LOG_INFO("Wide-baseline rig early stereo metric scale confirmed ({} temporal samples across {} KFs, s={:.4f}, sigma={:.3f})",
                     log_ratios.size(), kfs_with_samples.size(), std::exp(med_log), sigma_log);
            return false;
        }

        if (early_stereo_rescale_passes_ >= 2) {
            early_stereo_warned_ = true;
            {
                std::lock_guard lock(map_.mutex);
                for (const uint32_t kid : map_.keyframe_order) {
                    if (const auto kf = map_.getKeyframe(kid); kf && !kf->erased)
                        triangulateKeyframeStereo(kf, nullptr);
                }
            }
            LOG_WARN("Wide-baseline rig early stereo metric scale did not converge within 3% after {} passes (s={:.4f}, sigma={:.3f}); continuing non-metric",
                     early_stereo_rescale_passes_, std::exp(med_log), sigma_log);
            return false;
        }

        const double sc = std::exp(med_log);
        if (!(sc > 0.005 && sc < 200.0))
            return false;

        std::vector<BaPose> ba_poses;
        std::vector<BaPoint> ba_points;
        std::vector<BaEdge> ba_edges;
        {
            std::lock_guard lock(map_.mutex);
            for (auto& [id, kf] : map_.keyframes) {
                if (!kf || kf->erased)
                    continue;
                const Eigen::Vector3d c_new = sc * kf->pose_cw.center();
                kf->pose_cw = SE3(kf->pose_cw.R, -(kf->pose_cw.R * c_new));
                map_.markKeyframePoseDirty(kf->id);
            }
            // Bind/merge cross-sensor stereo partners on existing multi-KF landmarks so the
            // subsequent polish & mini-BA have direct metric stereo constraints on the poses.
            for (const uint32_t kid : map_.keyframe_order) {
                const auto kf = map_.getKeyframe(kid);
                if (!kf || kf->erased)
                    continue;
                for (size_t i = 0; i < kf->observations.size(); ++i) {
                    const uint32_t lm_i = kf->landmark_ids[i];
                    if (lm_i == 0)
                        continue;
                    const int32_t j = kf->observations[i].stereo_partner;
                    if (j < 0 || size_t(j) >= kf->observations.size() || size_t(j) == i)
                        continue;
                    const auto tri = triangulateValidRigStereo(
                        camera_, id_pose, kf->observations[i], kf->observations[size_t(j)], 2.0);
                    if (!tri.valid)
                        continue;
                    const uint32_t lm_j = kf->landmark_ids[size_t(j)];
                    if (lm_j == 0) {
                        map_.addObservation(kf->id, uint32_t(j), lm_i);
                    } else if (lm_j != lm_i) {
                        map_.replaceLandmark(lm_j, lm_i);
                    }
                }
            }
            for (auto& [id, lm] : map_.landmarks) {
                if (!lm || lm->erased)
                    continue;
                // Preserve lever-arm ray direction around non-origin sensors under pure center scaling.
                Eigen::Vector3d chosen_pos = sc * lm->position;
                if (!lm->observations.empty()) {
                    const auto [kf0_id, o0_idx] = lm->observations.front();
                    if (const auto kf0 = map_.getKeyframe(kf0_id); kf0 && !kf0->erased && o0_idx < kf0->observations.size()) {
                        chosen_pos = sc * lm->position +
                                     (1.0 - sc) * (kf0->pose_cw.R.transpose() * kf0->observations[o0_idx].rig_origin);
                    }
                }
                double best_parallax = -1.0;
                const size_t n_obs = lm->observations.size();
                std::vector<size_t> cand_idx;
                if (n_obs <= 8) {
                    cand_idx.resize(n_obs);
                    std::iota(cand_idx.begin(), cand_idx.end(), 0);
                } else {
                    cand_idx = {0, 1, n_obs / 3, (2 * n_obs) / 3, n_obs - 2, n_obs - 1};
                }
                for (size_t ia = 0; ia < cand_idx.size(); ++ia) {
                    const auto [kf_a, i_a] = lm->observations[cand_idx[ia]];
                    const auto kfa = map_.getKeyframe(kf_a);
                    if (!kfa || kfa->erased || i_a >= kfa->observations.size())
                        continue;
                    const auto& o1 = kfa->observations[i_a];
                    for (size_t ib = ia + 1; ib < cand_idx.size(); ++ib) {
                        const auto [kf_b, i_b] = lm->observations[cand_idx[ib]];
                        const auto kfb = map_.getKeyframe(kf_b);
                        if (!kfb || kfb->erased || i_b >= kfb->observations.size())
                            continue;
                        const auto& o2 = kfb->observations[i_b];
                        if (kf_a == kf_b && o1.sensor == o2.sensor)
                            continue;
                        const auto tri = triangulateRigObservations(
                            kfa->pose_cw, o1.rig_origin, o1.rig_dir,
                            kfb->pose_cw, o2.rig_origin, o2.rig_dir);
                        if (!tri.valid || !tri.position.allFinite())
                            continue;
                        const double p_deg = std::acos(std::clamp(tri.cos_parallax, -1.0, 1.0)) * kRadToDeg;
                        if (p_deg < 0.8 || p_deg > 165.0 || p_deg <= best_parallax)
                            continue;
                        Eigen::Vector2d uv1, uv2;
                        if (!camera_.projectRig(o1.sensor, kfa->pose_cw * tri.position, uv1, true) ||
                            !camera_.projectRig(o2.sensor, kfb->pose_cw * tri.position, uv2, true))
                            continue;
                        if ((uv1 - o1.pixel).squaredNorm() > 25.0 || (uv2 - o2.pixel).squaredNorm() > 25.0)
                            continue;
                        best_parallax = p_deg;
                        chosen_pos = tri.position;
                    }
                }
                lm->position = chosen_pos;
                map_.updateLandmarkGeometry(*lm);
                map_.dirty_landmarks.insert(lm->id);
            }
            map_.rescaleCameraUnits([&](uint32_t) { return sc; });
            for (auto& rec : map_.trajectory) {
                rec.rel_pose_from_ref.t *= sc;
                const Eigen::Vector3d c_new = sc * rec.cached_pose_cw.center();
                rec.cached_pose_cw = SE3(rec.cached_pose_cw.R, -(rec.cached_pose_cw.R * c_new));
            }
            // Structure-only landmark polish with fixed metric poses so secondary lenses reconcile lever arms.
            constexpr double kDelta2 = 2.447 * 2.447;
            for (auto& [lm_id, lm] : map_.landmarks) {
                if (!lm || lm->erased || lm->observations.size() < 2)
                    continue;
                Eigen::Vector3d X = lm->position;
                for (int iter = 0; iter < 6; ++iter) {
                    Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
                    Eigen::Vector3d g = Eigen::Vector3d::Zero();
                    int valid_obs = 0;
                    for (const auto& [kf_id, obs_idx] : lm->observations) {
                        const auto kf = map_.getKeyframe(kf_id);
                        if (!kf || kf->erased || obs_idx >= kf->observations.size())
                            continue;
                        const auto& obs = kf->observations[obs_idx];
                        Eigen::Vector2d uv;
                        Eigen::Matrix<double, 2, 3> J_proj;
                        if (!camera_.projectRigWithJacobian(obs.sensor, kf->pose_cw * X, uv, J_proj, false))
                            continue;
                        const Eigen::Vector2d r = uv - obs.pixel;
                        const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
                        const double e2 = iv * r.squaredNorm();
                        const double w = e2 <= kDelta2 ? 1.0 : std::sqrt(kDelta2 / e2);
                        const Eigen::Matrix<double, 2, 3> J = J_proj * kf->pose_cw.R;
                        H.noalias() += (w * iv) * (J.transpose() * J);
                        g.noalias() += (w * iv) * (J.transpose() * r);
                        ++valid_obs;
                    }
                    if (valid_obs < 2)
                        break;
                    H.diagonal().array() += 1e-4;
                    const Eigen::Vector3d dX = H.ldlt().solve(-g);
                    if (!dX.allFinite() || dX.squaredNorm() > 4.0)
                        break;
                    X += dX;
                    if (dX.squaredNorm() < 1e-8)
                        break;
                }
                if (X.allFinite()) {
                    lm->position = X;
                    map_.updateLandmarkGeometry(*lm);
                }
            }
            live_gps_anchor_ = {};
            last_live_gps_ba_kfs_ = 0;
            last_gps_dt_search_kfs_ = 0;
            last_local_gps_fit_kfs_ = 0;
            last_local_gps_fit_warp_epoch_ = UINT64_MAX;
            live_gimbal_anchor_ = {};
            loop_consistency_.clear();
            map_.advanceWarpEpoch();
            map_.bumpGeometryVersion();

            // Fast mini-BA over early keyframes (first live KF fixed) so poses & landmarks settle at metric scale.
            std::unordered_map<uint32_t, int> kf_to_idx;
            for (const uint32_t kid : map_.keyframe_order) {
                const auto kf = map_.getKeyframe(kid);
                if (!kf || kf->erased)
                    continue;
                const bool is_anchor = ba_poses.empty();
                kf_to_idx[kid] = int(ba_poses.size());
                ba_poses.push_back({kid, kf->pose_cw, is_anchor});
            }
            for (const auto& [lm_id, lm] : map_.landmarks) {
                if (!lm || lm->erased || lm->observations.size() < 2)
                    continue;
                std::vector<std::tuple<int, uint32_t, unsigned, Eigen::Vector2d, double>> pt_obs;
                for (const auto& [kid, oidx] : lm->observations) {
                    auto it = kf_to_idx.find(kid);
                    if (it == kf_to_idx.end())
                        continue;
                    const auto kf = map_.getKeyframe(kid);
                    if (!kf || oidx >= kf->observations.size())
                        continue;
                    const auto& obs = kf->observations[oidx];
                    const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
                    pt_obs.emplace_back(it->second, oidx, obs.sensor, obs.pixel, iv);
                }
                if (pt_obs.size() < 2)
                    continue;
                const int pidx = int(ba_points.size());
                ba_points.push_back({lm_id, lm->position, false});
                for (const auto& [kidx, oidx, sensor, px, iv] : pt_obs)
                    ba_edges.push_back({kidx, pidx, oidx, sensor, px, iv, false});
            }
        }

        if (ba_poses.size() >= 2 && ba_points.size() >= 30) {
            BaOptions opts;
            opts.max_iterations = 12;
            opts.second_pass_iterations = 6;
            opts.budget_seconds = 0.4;
            opts.huber_delta_px = 2.447;
            opts.outlier_chi2 = 5.991;
            const auto st = optimizeBundleAdjustment(camera_, ba_poses, ba_points, ba_edges, {}, opts, stop_);
            if (st.applied) {
                std::lock_guard lock(map_.mutex);
                for (const auto& bp : ba_poses) {
                    if (auto kf = map_.getKeyframe(bp.kf_id)) {
                        kf->pose_cw = bp.pose_cw;
                        map_.markKeyframePoseDirty(kf->id);
                    }
                }
                for (const auto& xp : ba_points) {
                    if (auto lm = map_.getLandmark(xp.lm_id); lm && xp.pos.allFinite()) {
                        lm->position = xp.pos;
                        map_.updateLandmarkGeometry(*lm);
                        map_.dirty_landmarks.insert(lm->id);
                    }
                }
                for (const auto& e : ba_edges) {
                    if (!e.outlier)
                        continue;
                    map_.removeObservation(ba_poses[size_t(e.pose_idx)].kf_id, e.obs_idx);
                }
                for (const auto& xp : ba_points) {
                    if (auto lm = map_.getLandmark(xp.lm_id); lm && lm->observations.size() < 2)
                        map_.eraseLandmark(xp.lm_id, 2);
                }
                map_.advanceWarpEpoch();
                map_.bumpGeometryVersion();
            }
        }

        has_velocity_ = false;
        prev_median_depth_ *= sc;
        ++early_stereo_rescale_passes_;
        LOG_INFO("Wide-baseline rig early stereo metric rescale (pass {}, {} samples across {} KFs): s={:.5f} (sigma={:.3f})",
                 early_stereo_rescale_passes_, log_ratios.size(), kfs_with_samples.size(), sc, sigma_log);
        return true;
    }

    void SlamEngine::cullLandmarksAndKeyframes(const uint32_t kf_id) {
        std::lock_guard lock(map_.mutex);
        // Cull weak/outlier landmarks created recently using the bounded recent_landmarks list.
        std::vector<uint32_t> bad_lms;
        std::vector<uint32_t> keep_recent;
        keep_recent.reserve(map_.recent_landmarks.size());
        for (const uint32_t id : map_.recent_landmarks) {
            const auto lm = map_.getLandmark(id);
            if (!lm || lm->erased)
                continue;
            if (lm->observations.size() < 2) {
                if (lm->mono_depth_seeded && kf_id <= lm->created_kf_id + 4) {
                    keep_recent.push_back(id);
                    continue;
                }
                bad_lms.push_back(id);
                continue;
            }
            if (kf_id > lm->created_kf_id + 2 && lm->observations.size() <= 2 &&
                lm->visible_count >= 5 && double(lm->found_count) < 0.25 * double(lm->visible_count)) {
                bad_lms.push_back(id);
                continue;
            }
            if (lm->observations.size() <= 2 && kf_id <= lm->created_kf_id + 60)
                keep_recent.push_back(id);
        }
        map_.recent_landmarks = std::move(keep_recent);
        for (const uint32_t id : bad_lms)
            map_.eraseLandmark(id, 2);

        // Conservative redundant KF culling (keep dense enough keyframes for dense depth & 3DGS!).
        if (map_.numKeyframes() <= 30)
            return;
        const auto cur_kf = map_.getKeyframe(kf_id);
        if (!cur_kf)
            return;
        const auto nbs = cur_kf->topCovisibles(6);
        for (const uint32_t nb_id : nbs) {
            if (nb_id <= 2 || nb_id + 4 >= kf_id)
                continue;
            const auto nb = map_.getKeyframe(nb_id);
            if (!nb || nb->loop_anchor || !nb->loop_edges.empty())
                continue;
            size_t total_obs = 0, redundant_obs = 0;
            for (size_t i = 0; i < nb->landmark_ids.size(); ++i) {
                const uint32_t lm_id = nb->landmark_ids[i];
                if (lm_id == 0)
                    continue;
                const auto lm = map_.getLandmark(lm_id);
                if (!lm)
                    continue;
                ++total_obs;
                if (lm->observations.size() >= 4) {
                    int finer_or_eq = 0;
                    const int oct = nb->observations[i].octave;
                    for (const auto& [okf_id, oidx] : lm->observations) {
                        if (okf_id == nb_id)
                            continue;
                        if (const auto okf = map_.getKeyframe(okf_id)) {
                            if (oidx < okf->observations.size() && okf->observations[oidx].octave <= oct + 1)
                                ++finer_or_eq;
                        }
                    }
                    if (finer_or_eq >= 3)
                        ++redundant_obs;
                }
            }
            if (total_obs >= 40 && redundant_obs > size_t(0.93 * double(total_obs))) {
                // Only cull if temporally close to another KF (never create big camera-export gaps!).
                double min_dt = 1e9;
                for (const auto& [other_id, w] : nb->ordered_covisibles) {
                    if (const auto other = map_.getKeyframe(other_id))
                        min_dt = std::min(min_dt, std::abs(other->timestamp - nb->timestamp));
                }
                const double min_keep_dt =
                    (camera_.isRig() && !config_.allow_load_shedding &&
                     nb->motion.source && nb->motion.source->has_calibrated_accel)
                        ? 0.18
                        : 0.35;
                if (min_dt < min_keep_dt) {
                    map_.eraseKeyframe(nb_id);
                }
            }
        }
        map_.compactHistoricalKeyframes(24);
    }

    void SlamEngine::loopLoop() {
        try {
            for (;;) {
                uint32_t kf_id = 0;
                RelocBridgeJob bridge;
                bool run_bridge = false;
                {
                    std::unique_lock lock(loop_queue_mutex_);
                    loop_busy_ = false;
                    loop_paused_ = loop_pause_req_;
                    loop_queue_cv_.notify_all();
                    loop_queue_cv_.wait(lock, [&] {
                        if (loop_stop_)
                            return true;
                        if (loop_pause_req_) {
                            loop_paused_ = true;
                            loop_queue_cv_.notify_all();
                            return false;
                        }
                        loop_paused_ = false;
                        return !reloc_bridge_queue_.empty() || !loop_queue_.empty();
                    });
                    if (loop_stop_)
                        break;
                    if (!reloc_bridge_queue_.empty()) {
                        bridge = reloc_bridge_queue_.front();
                        reloc_bridge_queue_.pop_front();
                        run_bridge = true;
                    } else {
                        kf_id = loop_queue_.front();
                        loop_queue_.pop_front();
                    }
                    loop_busy_ = true;
                }
                if (!stop_.stop_requested()) {
                    if (loop_fault_hook_)
                        loop_fault_hook_();
                    if (run_bridge)
                        checkRelocBridge(bridge);
                    else
                        checkLoopClosure(kf_id);
                }
            }
            std::lock_guard lock(loop_queue_mutex_);
            loop_busy_ = false;
            loop_paused_ = true;
            loop_queue_cv_.notify_all();
        } catch (...) {
            // LFS-CENSUS-OK(empty-catch): worker exception boundary captures error and wakes all waiters cleanly
            recordWorkerException(std::current_exception(), "loop");
        }
    }

    void SlamEngine::checkRelocBridge(const RelocBridgeJob& job) {
        if (job.post_kf_id == 0 || job.pre_kf_id == 0 || job.post_kf_id == job.pre_kf_id)
            return;
        SE3 cur_pose_cw;
        std::vector<Observation> cur_obs;
        std::vector<uint8_t> cur_descs;
        std::vector<uint32_t> cur_lm_ids;
        std::unordered_map<uint32_t, Eigen::Vector3d> cur_lm_pos;
        struct BridgeCand {
            uint32_t kf_id = 0;
            SE3 pose_cw;
            bool metric_endpoints = false;
            bool rigid_scale_locked = false;
            std::vector<Observation> obs;
            std::vector<uint8_t> descs;
            std::vector<uint32_t> lm_ids;
            std::unordered_map<uint32_t, Eigen::Vector3d> lm_pos;
        };
        std::vector<BridgeCand> cands;
        uint64_t snap_warp_epoch = 0;
        {
            std::lock_guard lock(map_.mutex);
            snap_warp_epoch = map_.warp_epoch;
            const auto kf = map_.getKeyframe(job.post_kf_id);
            if (!kf || kf->erased)
                return;
            cur_pose_cw = kf->pose_cw;
            cur_obs = kf->observations;
            cur_descs = kf->descriptors;
            cur_lm_ids = kf->landmark_ids;
            for (const uint32_t lm_id : cur_lm_ids) {
                if (lm_id != 0 && !cur_lm_pos.contains(lm_id)) {
                    if (const auto lm = map_.getLandmark(lm_id))
                        cur_lm_pos[lm_id] = lm->position;
                }
            }
            if (cur_lm_pos.size() < 20)
                return;

            // Gather pre_kf_id and up to 11 of its preceding keyframes from keyframe_order.
            std::vector<uint32_t> pre_ids;
            for (auto it = map_.keyframe_order.rbegin(); it != map_.keyframe_order.rend(); ++it) {
                if (*it <= job.pre_kf_id) {
                    if (const auto pkf = map_.getKeyframe(*it); pkf && !pkf->erased && pkf->id != job.post_kf_id) {
                        pre_ids.push_back(pkf->id);
                        if (pre_ids.size() >= 12)
                            break;
                    }
                }
            }
            for (const uint32_t cid : pre_ids) {
                const auto ckf = map_.getKeyframe(cid);
                if (!ckf)
                    continue;
                BridgeCand lc;
                lc.kf_id = ckf->id;
                lc.pose_cw = ckf->pose_cw;
                lc.metric_endpoints = areEndpointsTrustedMetricLocked(job.post_kf_id, ckf->id);
                lc.rigid_scale_locked = areEndpointsRigidScaleLockedLocked(job.post_kf_id, ckf->id);
                lc.obs = ckf->observations;
                lc.descs = ckf->descriptors;
                lc.lm_ids = ckf->landmark_ids;
                for (const uint32_t lm_id : lc.lm_ids) {
                    if (lm_id != 0 && !lc.lm_pos.contains(lm_id)) {
                        if (const auto lm = map_.getLandmark(lm_id))
                            lc.lm_pos[lm_id] = lm->position;
                    }
                }
                if (lc.lm_pos.size() >= 20)
                    cands.push_back(std::move(lc));
            }
        }
        if (cands.empty())
            return;

        std::vector<uint32_t> cur_idx_map;
        std::vector<uint8_t> cur_packed;
        for (size_t i = 0; i < cur_lm_ids.size(); ++i) {
            if (cur_lm_ids[i] != 0 && cur_lm_pos.contains(cur_lm_ids[i])) {
                cur_idx_map.push_back(uint32_t(i));
                const uint8_t* row = cur_descs.data() + i * kRootSiftDim;
                cur_packed.insert(cur_packed.end(), row, row + kRootSiftDim);
            }
        }
        std::vector<std::vector<uint32_t>> cand_idx_maps(cands.size());
        std::vector<std::vector<uint8_t>> cand_packed(cands.size());
        std::vector<DescriptorBatchItem> items;
        std::vector<DescriptorBatchPair> pairs;
        items.push_back({cur_packed, static_cast<uint32_t>(cur_idx_map.size())});
        for (size_t k = 0; k < cands.size(); ++k) {
            for (size_t i = 0; i < cands[k].lm_ids.size(); ++i) {
                if (cands[k].lm_ids[i] != 0 && cands[k].lm_pos.contains(cands[k].lm_ids[i])) {
                    cand_idx_maps[k].push_back(uint32_t(i));
                    const uint8_t* row = cands[k].descs.data() + i * kRootSiftDim;
                    cand_packed[k].insert(cand_packed[k].end(), row, row + kRootSiftDim);
                }
            }
            const uint32_t idx = static_cast<uint32_t>(items.size());
            items.push_back({cand_packed[k], static_cast<uint32_t>(cand_idx_maps[k].size())});
            pairs.push_back({0, idx});
        }
        SiftMatchConfig cfg;
        cfg.max_ratio = 0.78f;
        cfg.max_distance = 0.68f;
        cfg.cross_check = true;
        cfg.min_num_matches = 16;
        const auto batch = matchSiftGpuBatch(items, pairs, cfg);
        for (size_t k = 0; k < batch.size(); ++k) {
            const auto& matches = batch[k];
            if (matches.size() < 16)
                continue;
            const auto& lc = cands[k];
            std::vector<Sim3Observation> sim3_obs;
            sim3_obs.reserve(matches.size());
            for (const auto& [ci_sub, li_sub] : matches) {
                const uint32_t ci = cur_idx_map[ci_sub];
                const uint32_t li = cand_idx_maps[k][li_sub];
                sim3_obs.push_back({cur_lm_pos.at(cur_lm_ids[ci]), lc.lm_pos.at(lc.lm_ids[li]),
                                    cur_obs[ci].pixel, lc.obs[li].pixel,
                                    cur_obs[ci].sensor, lc.obs[li].sensor});
            }
            bool bridge_fix_scale = lc.rigid_scale_locked;
            auto ransac = solveSim3Ransac(camera_, cur_pose_cw, lc.pose_cw, sim3_obs, bridge_fix_scale, 4.5, 600,
                                          0x42524447ULL ^ job.post_kf_id ^ lc.kf_id);
            if (!ransac.success || ransac.inlier_count < 20) {
                if (bridge_fix_scale && sim3_obs.size() >= 24) {
                    const auto diag = solveSim3Ransac(camera_, cur_pose_cw, lc.pose_cw, sim3_obs, false, 4.5, 150,
                                                      0x42524447ULL ^ job.post_kf_id ^ lc.kf_id);
                    if (diag.success && diag.inlier_count >= 20 &&
                        std::abs(std::log(std::max(1e-6, diag.S_a_from_b.s))) > std::log(1.06)) {
                        LOG_WARN("Relocalization bridge quarantined on scale-locked metric component "
                                 "(free-scale s={:.3f}, inliers={} failed rigid SE(3) verification): kf {} <-> kf {}",
                                 diag.S_a_from_b.s, diag.inlier_count, job.post_kf_id, lc.kf_id);
                    }
                }
                continue;
            }
            if (!bridge_fix_scale && lc.metric_endpoints &&
                std::abs(std::log(std::max(1e-6, ransac.S_a_from_b.s))) <= std::log(1.06)) {
                auto rigid_ransac = solveSim3Ransac(camera_, cur_pose_cw, lc.pose_cw, sim3_obs, true, 4.5, 300,
                                                    0x42524447ULL ^ job.post_kf_id ^ lc.kf_id);
                if (rigid_ransac.success && rigid_ransac.inlier_count >= 20) {
                    ransac = std::move(rigid_ransac);
                    bridge_fix_scale = true;
                }
            }
            Sim3 S_cur_from_cand = ransac.S_a_from_b;
            const size_t opt_inliers = optimizeSim3Bidirectional(
                camera_, cur_pose_cw, lc.pose_cw, S_cur_from_cand, sim3_obs, ransac.inliers, bridge_fix_scale, 3.5, 15);
            if (opt_inliers < 24 || !std::isfinite(S_cur_from_cand.s) ||
                S_cur_from_cand.s < 0.125 || S_cur_from_cand.s > 8.0)
                continue;
            const Sim3 S_cand_from_cur = S_cur_from_cand.inverse();
            std::vector<double> errs, rev_errs;
            double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0;
            for (size_t oi = 0; oi < sim3_obs.size(); ++oi) {
                Eigen::Vector2d uv;
                const Eigen::Vector3d p_cand = lc.pose_cw * sim3_obs[oi].point_b;
                if (camera_.projectRig(sim3_obs[oi].sensor_a, S_cur_from_cand * p_cand, uv, true)) {
                    const double err = (uv - sim3_obs[oi].pixel_a).norm();
                    if (err <= 4.0) {
                        errs.push_back(err);
                        sx += sim3_obs[oi].pixel_a.x();
                        sy += sim3_obs[oi].pixel_a.y();
                        sxx += sim3_obs[oi].pixel_a.x() * sim3_obs[oi].pixel_a.x();
                        syy += sim3_obs[oi].pixel_a.y() * sim3_obs[oi].pixel_a.y();
                    }
                }
                Eigen::Vector2d uv_rev;
                const Eigen::Vector3d p_cur = cur_pose_cw * sim3_obs[oi].point_a;
                if (camera_.projectRig(sim3_obs[oi].sensor_b, S_cand_from_cur * p_cur, uv_rev, true)) {
                    const double err_rev = (uv_rev - sim3_obs[oi].pixel_b).norm();
                    if (err_rev <= 4.0)
                        rev_errs.push_back(err_rev);
                }
            }
            if (errs.size() < 22 || rev_errs.size() < 20)
                continue;
            std::nth_element(errs.begin(), errs.begin() + errs.size() / 2, errs.end());
            std::nth_element(rev_errs.begin(), rev_errs.begin() + rev_errs.size() / 2, rev_errs.end());
            const double med_err = errs[errs.size() / 2];
            const double rev_med_err = rev_errs[rev_errs.size() / 2];
            const double mx = sx / double(errs.size());
            const double my = sy / double(errs.size());
            const double spread = std::sqrt(std::max(0.0, sxx / double(errs.size()) - mx * mx)) +
                                  std::sqrt(std::max(0.0, syy / double(errs.size()) - my * my));
            const double bridge_res_scale = spreadScale(camera_, unsigned(sim3_obs[0].sensor_a));
            if (med_err > 2.6 || rev_med_err > 2.6 || spread < 130.0 * bridge_res_scale)
                continue;
            // Verify via landmark projection before closing the relocalization bridge!
            std::vector<std::pair<Eigen::Vector3d, QuantizedDesc>> nb_lms;
            std::shared_ptr<Keyframe> cur_kf_ptr;
            {
                std::lock_guard lock(map_.mutex);
                cur_kf_ptr = map_.getKeyframe(job.post_kf_id);
                const auto cand_kf = map_.getKeyframe(lc.kf_id);
                if (!cur_kf_ptr || !cand_kf)
                    continue;
                std::vector<uint32_t> group = cand_kf->topCovisibles(5);
                group.push_back(lc.kf_id);
                std::unordered_set<uint32_t> seen;
                for (const uint32_t gid : group) {
                    const auto gkf = map_.getKeyframe(gid);
                    if (!gkf)
                        continue;
                    for (const uint32_t lm_id : gkf->landmark_ids) {
                        if (lm_id == 0 || !seen.insert(lm_id).second)
                            continue;
                        if (const auto lm = map_.getLandmark(lm_id))
                            nb_lms.emplace_back(lm->position, lm->descriptor);
                    }
                }
            }
            if (!cur_kf_ptr)
                continue;
            const Sim3 S_cur_from_w_cand = S_cur_from_cand * Sim3{1.0, lc.pose_cw.R, lc.pose_cw.t};
            size_t proj_matches = 0;
            std::unordered_set<int> used_cur_obs;
            used_cur_obs.reserve(nb_lms.size());
            const auto [s_begin, s_end] = camera_.activeSensorRange(cur_kf_ptr->mono_camera_index);
            for (const auto& [pos_w, desc] : nb_lms) {
                const Eigen::Vector3d p_rig = S_cur_from_w_cand * pos_w;
                for (unsigned s = s_begin; s < s_end; ++s) {
                    if (!camera_.usesSensor(s))
                        continue;
                    Eigen::Vector2d uv;
                    if (!camera_.projectRig(s, p_rig, uv, true, 4.0))
                        continue;
                    const int hit = searchKeyframeGridForDescriptor(
                        *cur_kf_ptr, camera_.isRig() ? s : 0u, uv, 7.0, desc.data(), kStrictMatchDot, 0.78);
                    if (hit >= 0 && used_cur_obs.insert(hit).second) {
                        ++proj_matches;
                        break;
                    }
                }
            }
            const size_t min_proj = camera_.isRig() ? 45 : 35;
            if (proj_matches >= min_proj) {
                LOG_INFO("Relocalization loop bridge verified: post_kf={} <-> pre_kf={} (anchor={}, inliers={}, proj={}, s={:.3f})",
                         job.post_kf_id, lc.kf_id, job.anchor_kf_id, opt_inliers, proj_matches, S_cur_from_cand.s);
                applyLoopClosure(job.post_kf_id, lc.kf_id, S_cur_from_cand,
                                 uint32_t(matches.size()), uint32_t(opt_inliers), uint32_t(proj_matches),
                                 /*correct_poses=*/true, job.anchor_kf_id, snap_warp_epoch);
                return;
            }
        }
        LOG_INFO("Relocalization loop bridge unverified: post_kf={} pre_kf={} (checked {} candidates)",
                 job.post_kf_id, job.pre_kf_id, cands.size());
    }

    void SlamEngine::checkLoopClosure(const uint32_t kf_id) {
        if (kf_id < 22 || kf_id < last_loop_kf_id_ + 12)
            return;

        loop_checks_.fetch_add(1, std::memory_order_relaxed);

        // Snapshot current KF + excluded set + query PlaceDB under brief lock.
        SE3 cur_pose_cw;
        double cur_timestamp = 0.0;
        std::vector<Observation> cur_obs;
        std::vector<uint8_t> cur_descs;
        std::vector<uint32_t> cur_lm_ids;
        std::unordered_map<uint32_t, Eigen::Vector3d> cur_lm_pos;
        struct LoopCand {
            uint32_t kf_id = 0;
            SE3 pose_cw;
            double timestamp = 0.0;
            bool metric_endpoints = false;
            bool rigid_scale_locked = false;
            std::vector<Observation> obs;
            std::vector<uint8_t> descs;
            std::vector<uint32_t> lm_ids;
            std::unordered_map<uint32_t, Eigen::Vector3d> lm_pos;
        };
        std::vector<LoopCand> cands;
        uint64_t snap_warp_epoch = 0;
        bool vi_locked = false;

        {
            std::lock_guard lock(map_.mutex);
            snap_warp_epoch = map_.warp_epoch;
            vi_locked = live_vi_state_.valid;
            const auto kf = map_.getKeyframe(kf_id);
            if (!kf)
                return;
            cur_pose_cw = kf->pose_cw;
            cur_timestamp = kf->timestamp;
            cur_obs = kf->observations;
            cur_descs = kf->descriptors;
            cur_lm_ids = kf->landmark_ids;

            // Exclude only temporally adjacent keyframes (within 15 KF IDs or 5 seconds).
            // Do NOT exclude covisible old keyframes: a slow revisit or relocalization can share
            // >= 12 landmarks with an old corridor before loop drift has been corrected!
            std::unordered_set<uint32_t> excluded;
            excluded.insert(kf_id);
            for (const auto& [other_id, other] : map_.keyframes) {
                if (!other || other->erased)
                    continue;
                if (other->clip_id == kf->clip_id &&
                    (other_id + 15 >= kf_id || std::abs(other->timestamp - cur_timestamp) < 5.0))
                    excluded.insert(other_id);
            }

            // ORB-SLAM style covisibility-group score accumulation over top-30 SIFT-VLAD hits,
            // fused with DINOv2-ViT-L neural place recognition when available for high outdoor/wide-baseline recall.
            const auto raw_hits = map_.place_db.query(kf->place_sig, 30, 0.22f, &excluded);
            std::vector<PlaceDatabase::Candidate> neural_hits;
            if (kf->has_neural_place_sig) {
                neural_hits = map_.place_db.queryNeural(kf->neural_place_sig, 20, 0.58f, &excluded);
            }
            if (raw_hits.empty() && neural_hits.empty())
                return;
            auto group_by_covis = [&](const std::vector<PlaceDatabase::Candidate>& src_hits,
                                      float keep_ratio, size_t max_keep,
                                      std::vector<PlaceDatabase::Candidate>& out_hits,
                                      std::unordered_set<uint32_t>& taken_ids) {
                if (src_hits.empty())
                    return;
                std::unordered_map<uint32_t, float> hit_score;
                hit_score.reserve(src_hits.size() * 2);
                for (const auto& h : src_hits)
                    hit_score[h.keyframe_id] = h.score;
                std::vector<std::pair<float, uint32_t>> grouped;
                grouped.reserve(src_hits.size());
                for (const auto& h : src_hits) {
                    float acc = h.score;
                    float best_s = h.score;
                    uint32_t best_id = h.keyframe_id;
                    if (const auto hk = map_.getKeyframe(h.keyframe_id)) {
                        for (const uint32_t nb : hk->topCovisibles(10)) {
                            if (const auto it = hit_score.find(nb); it != hit_score.end()) {
                                acc += it->second;
                                if (it->second > best_s) {
                                    best_s = it->second;
                                    best_id = nb;
                                }
                            }
                        }
                    }
                    grouped.emplace_back(acc, best_id);
                }
                std::sort(grouped.begin(), grouped.end(), std::greater<>{});
                const float top_acc = grouped.front().first;
                size_t added = 0;
                for (const auto& [acc, id] : grouped) {
                    if (acc >= keep_ratio * top_acc && taken_ids.insert(id).second) {
                        out_hits.push_back({id, acc});
                        if (++added >= max_keep)
                            break;
                    }
                }
            };
            std::vector<PlaceDatabase::Candidate> hits;
            std::unordered_set<uint32_t> taken;
            // Prioritize top neural place-recognition groups first, then supplement with SIFT-VLAD groups.
            group_by_covis(neural_hits, 0.78f, 4, hits, taken);
            group_by_covis(raw_hits, 0.72f, 6, hits, taken);
            if (hits.size() > 8)
                hits.resize(8);
            if (hits.empty())
                return;

            for (const uint32_t lm_id : cur_lm_ids) {
                if (lm_id != 0 && !cur_lm_pos.contains(lm_id)) {
                    if (const auto lm = map_.getLandmark(lm_id))
                        cur_lm_pos[lm_id] = lm->position;
                }
            }
            if (cur_lm_pos.size() < 20)
                return;

            for (const auto& hit : hits) {
                const auto ckf = map_.getKeyframe(hit.keyframe_id);
                if (!ckf)
                    continue;
                LoopCand lc;
                lc.kf_id = ckf->id;
                lc.pose_cw = ckf->pose_cw;
                lc.timestamp = ckf->timestamp;
                lc.metric_endpoints = areEndpointsTrustedMetricLocked(kf_id, ckf->id);
                lc.rigid_scale_locked = areEndpointsRigidScaleLockedLocked(kf_id, ckf->id);
                lc.obs = ckf->observations;
                lc.descs = ckf->descriptors;
                lc.lm_ids = ckf->landmark_ids;
                for (const uint32_t lm_id : lc.lm_ids) {
                    if (lm_id != 0 && !lc.lm_pos.contains(lm_id)) {
                        if (const auto lm = map_.getLandmark(lm_id))
                            lc.lm_pos[lm_id] = lm->position;
                    }
                }
                if (lc.lm_pos.size() >= 20)
                    cands.push_back(std::move(lc));
            }
        }

        if (cands.empty())
            return;
        loop_candidates_.fetch_add(cands.size(), std::memory_order_relaxed);

        // Pack landmark-bearing descriptors for cur & candidates -> ONE batched GPU match!
        std::vector<uint32_t> cur_idx_map;
        std::vector<uint8_t> cur_packed;
        for (size_t i = 0; i < cur_lm_ids.size(); ++i) {
            if (cur_lm_ids[i] != 0 && cur_lm_pos.contains(cur_lm_ids[i])) {
                cur_idx_map.push_back(uint32_t(i));
                const uint8_t* row = cur_descs.data() + i * kRootSiftDim;
                cur_packed.insert(cur_packed.end(), row, row + kRootSiftDim);
            }
        }
        std::vector<std::vector<uint32_t>> cand_idx_maps(cands.size());
        std::vector<std::vector<uint8_t>> cand_packed(cands.size());
        std::vector<DescriptorBatchItem> items;
        std::vector<DescriptorBatchPair> pairs;
        items.push_back({cur_packed, static_cast<uint32_t>(cur_idx_map.size())});
        for (size_t k = 0; k < cands.size(); ++k) {
            for (size_t i = 0; i < cands[k].lm_ids.size(); ++i) {
                if (cands[k].lm_ids[i] != 0 && cands[k].lm_pos.contains(cands[k].lm_ids[i])) {
                    cand_idx_maps[k].push_back(uint32_t(i));
                    const uint8_t* row = cands[k].descs.data() + i * kRootSiftDim;
                    cand_packed[k].insert(cand_packed[k].end(), row, row + kRootSiftDim);
                }
            }
            const uint32_t idx = static_cast<uint32_t>(items.size());
            items.push_back({cand_packed[k], static_cast<uint32_t>(cand_idx_maps[k].size())});
            pairs.push_back({0, idx});
        }

        SiftMatchConfig cfg;
        cfg.max_ratio = 0.78f;
        cfg.max_distance = 0.68f;
        cfg.cross_check = true;
        cfg.min_num_matches = 16;
        const auto batch = matchSiftGpuBatch(items, pairs, cfg);

        for (size_t k = 0; k < batch.size(); ++k) {
            const auto& matches = batch[k];
            if (matches.size() < 16)
                continue;
            const auto& lc = cands[k];
            std::vector<Sim3Observation> sim3_obs;
            sim3_obs.reserve(matches.size());
            for (const auto& [ci_sub, li_sub] : matches) {
                const uint32_t ci = cur_idx_map[ci_sub];
                const uint32_t li = cand_idx_maps[k][li_sub];
                const uint32_t lm_a = cur_lm_ids[ci];
                const uint32_t lm_b = lc.lm_ids[li];
                sim3_obs.push_back({
                    cur_lm_pos.at(lm_a),
                    lc.lm_pos.at(lm_b),
                    cur_obs[ci].pixel,
                    lc.obs[li].pixel,
                    cur_obs[ci].sensor,
                    lc.obs[li].sensor,
                });
            }

            // On wide-baseline stereo scale-locked metric components, verify & refine strictly under
            // rigid SE(3) (s = 1.0) and quarantine non-unit-scale loops. On concentric / monocular
            // VI-rescaled maps where scale can genuinely drift over long corridors, run free-scale
            // Sim(3) RANSAC and re-estimate rigidly under s = 1.0 whenever scale is near unity.
            const bool metric_map = lc.metric_endpoints;
            bool opt_fix_scale = lc.rigid_scale_locked;
            auto ransac = solveSim3Ransac(camera_, cur_pose_cw, lc.pose_cw, sim3_obs, opt_fix_scale, 4.5, 600,
                                          0x4C4F4F50ULL ^ kf_id ^ lc.kf_id);
            const size_t min_ransac_inliers = camera_.isRig() ? 20 : 16;
            if (!ransac.success || ransac.inlier_count < min_ransac_inliers) {
                if (opt_fix_scale && sim3_obs.size() >= min_ransac_inliers) {
                    const auto diag = solveSim3Ransac(camera_, cur_pose_cw, lc.pose_cw, sim3_obs, false, 4.5, 150,
                                                      0x4C4F4F50ULL ^ kf_id ^ lc.kf_id);
                    if (diag.success && diag.inlier_count >= min_ransac_inliers &&
                        std::abs(std::log(std::max(1e-6, diag.S_a_from_b.s))) > std::log(1.06)) {
                        LOG_WARN("Loop quarantined on scale-locked metric component "
                                 "(free-scale s={:.3f}, inliers={} failed rigid SE(3) verification): kf {} <-> kf {}",
                                 diag.S_a_from_b.s, diag.inlier_count, kf_id, lc.kf_id);
                    }
                }
                continue;
            }
            if (!opt_fix_scale && metric_map &&
                std::abs(std::log(std::max(1e-6, ransac.S_a_from_b.s))) <= std::log(1.06)) {
                auto rigid_ransac = solveSim3Ransac(camera_, cur_pose_cw, lc.pose_cw, sim3_obs, true, 4.5, 300,
                                                    0x4C4F4F50ULL ^ kf_id ^ lc.kf_id);
                if (rigid_ransac.success && rigid_ransac.inlier_count >= min_ransac_inliers) {
                    ransac = std::move(rigid_ransac);
                    opt_fix_scale = true;
                }
            }

            Sim3 S_cur_from_cand = ransac.S_a_from_b;
            const size_t opt_inliers = optimizeSim3Bidirectional(
                camera_, cur_pose_cw, lc.pose_cw, S_cur_from_cand, sim3_obs, ransac.inliers, opt_fix_scale, 3.5, 15);
            if (!std::isfinite(S_cur_from_cand.s) || S_cur_from_cand.s <= 0.0)
                continue;
            const double loop_log_s = std::log(S_cur_from_cand.s);
            const bool large_scale_jump = std::abs(loop_log_s) > std::log(1.55);
            const size_t min_opt_inliers = (camera_.isRig() || large_scale_jump) ? 26 : 20;
            if (opt_inliers < min_opt_inliers || std::abs(loop_log_s) > std::log(8.0))
                continue;

            // Verify bidirectional reprojection error, resolution-scaled spatial spread, and
            // 3D bearing coverage on Sim3 inliers so repetitive textures / symmetric archways
            // cannot trigger false loop closures.
            const double loop_res_scale = spreadScale(camera_, unsigned(sim3_obs[0].sensor_a));
            double inlier_bearing_rbar = 0.0;
            {
                const Sim3 S_cur_w = S_cur_from_cand * Sim3{1.0, lc.pose_cw.R, lc.pose_cw.t};
                const Sim3 S_cand_w = S_cur_from_cand.inverse() * Sim3{1.0, cur_pose_cw.R, cur_pose_cw.t};
                std::vector<double> errs, rev_errs;
                errs.reserve(opt_inliers);
                rev_errs.reserve(opt_inliers);
                double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0;
                double rsx = 0.0, rsy = 0.0, rsxx = 0.0, rsyy = 0.0;
                Eigen::Vector3d bearing_sum = Eigen::Vector3d::Zero();
                size_t bearing_cnt = 0;
                for (size_t oi = 0; oi < sim3_obs.size(); ++oi) {
                    if (!ransac.inliers[oi])
                        continue;
                    Eigen::Vector2d uv;
                    if (camera_.projectRig(sim3_obs[oi].sensor_a, S_cur_w * sim3_obs[oi].point_b, uv, true)) {
                        const double err = (uv - sim3_obs[oi].pixel_a).norm();
                        if (err <= 4.0) {
                            errs.push_back(err);
                            sx += sim3_obs[oi].pixel_a.x();
                            sy += sim3_obs[oi].pixel_a.y();
                            sxx += sim3_obs[oi].pixel_a.x() * sim3_obs[oi].pixel_a.x();
                            syy += sim3_obs[oi].pixel_a.y() * sim3_obs[oi].pixel_a.y();
                            if (camera_.isRig()) {
                                const Eigen::Vector3d p_rig = S_cur_w * sim3_obs[oi].point_b;
                                const double pn = p_rig.norm();
                                if (std::isfinite(pn) && pn > 1e-4) {
                                    bearing_sum += p_rig / pn;
                                    ++bearing_cnt;
                                }
                            }
                        }
                    }
                    Eigen::Vector2d uv_rev;
                    if (camera_.projectRig(sim3_obs[oi].sensor_b, S_cand_w * sim3_obs[oi].point_a, uv_rev, true)) {
                        const double err_rev = (uv_rev - sim3_obs[oi].pixel_b).norm();
                        if (err_rev <= 4.0) {
                            rev_errs.push_back(err_rev);
                            rsx += sim3_obs[oi].pixel_b.x();
                            rsy += sim3_obs[oi].pixel_b.y();
                            rsxx += sim3_obs[oi].pixel_b.x() * sim3_obs[oi].pixel_b.x();
                            rsyy += sim3_obs[oi].pixel_b.y() * sim3_obs[oi].pixel_b.y();
                        }
                    }
                }
                const size_t min_fwd_errs = (camera_.isRig() || large_scale_jump) ? 24 : 18;
                const size_t min_rev_errs = (camera_.isRig() || large_scale_jump) ? 22 : 16;
                if (errs.size() < min_fwd_errs || rev_errs.size() < min_rev_errs)
                    continue;
                std::nth_element(errs.begin(), errs.begin() + errs.size() / 2, errs.end());
                std::nth_element(rev_errs.begin(), rev_errs.begin() + rev_errs.size() / 2, rev_errs.end());
                const double med_err = errs[errs.size() / 2];
                const double rev_med_err = rev_errs[rev_errs.size() / 2];
                const double mx = sx / double(errs.size());
                const double my = sy / double(errs.size());
                const double spread = std::sqrt(std::max(0.0, sxx / double(errs.size()) - mx * mx)) +
                                      std::sqrt(std::max(0.0, syy / double(errs.size()) - my * my));
                const double rmx = rsx / double(rev_errs.size());
                const double rmy = rsy / double(rev_errs.size());
                const double rev_spread = std::sqrt(std::max(0.0, rsxx / double(rev_errs.size()) - rmx * rmx)) +
                                          std::sqrt(std::max(0.0, rsyy / double(rev_errs.size()) - rmy * rmy));
                if (med_err > 2.4 || rev_med_err > 2.4 ||
                    spread < 140.0 * loop_res_scale || rev_spread < 130.0 * loop_res_scale)
                    continue;
                if (bearing_cnt > 0)
                    inlier_bearing_rbar = bearing_sum.norm() / double(bearing_cnt);
            }

            // Projection verification: project landmarks from candidate + its top-5 covisible KFs into cur KF!
            std::vector<std::pair<Eigen::Vector3d, QuantizedDesc>> nb_lms;
            std::shared_ptr<Keyframe> cur_kf_ptr;
            {
                std::lock_guard lock(map_.mutex);
                cur_kf_ptr = map_.getKeyframe(kf_id);
                const auto cand_kf = map_.getKeyframe(lc.kf_id);
                if (!cur_kf_ptr || !cand_kf)
                    continue;
                std::vector<uint32_t> group = cand_kf->topCovisibles(5);
                group.push_back(lc.kf_id);
                std::unordered_set<uint32_t> seen;
                for (const uint32_t gid : group) {
                    const auto gkf = map_.getKeyframe(gid);
                    if (!gkf)
                        continue;
                    for (const uint32_t lm_id : gkf->landmark_ids) {
                        if (lm_id == 0 || !seen.insert(lm_id).second)
                            continue;
                        if (const auto lm = map_.getLandmark(lm_id))
                            nb_lms.emplace_back(lm->position, lm->descriptor);
                    }
                }
            }
            if (!cur_kf_ptr)
                continue;

            // S_cur_from_world_cand = S_cur_from_cand * T_cand_cw
            const Sim3 S_cur_from_w_cand = S_cur_from_cand * Sim3{1.0, lc.pose_cw.R, lc.pose_cw.t};
            size_t proj_matches = 0;
            std::unordered_set<int> used_cur_obs;
            used_cur_obs.reserve(nb_lms.size());
            double psx = 0.0, psy = 0.0, psxx = 0.0, psyy = 0.0;
            const auto [s_begin, s_end] = camera_.activeSensorRange(cur_kf_ptr->mono_camera_index);
            for (const auto& [pos_w, desc] : nb_lms) {
                const Eigen::Vector3d p_rig = S_cur_from_w_cand * pos_w;
                for (unsigned s = s_begin; s < s_end; ++s) {
                    if (!camera_.usesSensor(s))
                        continue;
                    Eigen::Vector2d uv;
                    if (!camera_.projectRig(s, p_rig, uv, true, 4.0))
                        continue;
                    const int hit = searchKeyframeGridForDescriptor(
                        *cur_kf_ptr, camera_.isRig() ? s : 0u, uv, 7.0, desc.data(), kStrictMatchDot, 0.78);
                    if (hit >= 0 && used_cur_obs.insert(hit).second) {
                        ++proj_matches;
                        psx += uv.x();
                        psy += uv.y();
                        psxx += uv.x() * uv.x();
                        psyy += uv.y() * uv.y();
                        break;
                    }
                }
            }

            const size_t min_proj = camera_.isRig() ? 55 : (cur_lm_pos.size() < 120 ? 32 : 42);
            const double proj_spread = proj_matches > 0
                                           ? (std::sqrt(std::max(0.0, psxx / double(proj_matches) - (psx / double(proj_matches)) * (psx / double(proj_matches)))) +
                                              std::sqrt(std::max(0.0, psyy / double(proj_matches) - (psy / double(proj_matches)) * (psy / double(proj_matches)))))
                                           : 0.0;
            if (proj_matches >= min_proj && proj_spread >= 160.0 * loop_res_scale) {
                // Compute the proposed loop warp magnitude before streak / acceptance gating.
                std::vector<double> cur_depths;
                cur_depths.reserve(cur_lm_pos.size());
                for (const auto& [_, pos] : cur_lm_pos) {
                    const double d = (cur_pose_cw * pos).norm();
                    if (std::isfinite(d) && d > 1e-3)
                        cur_depths.push_back(d);
                }
                const double cur_med_depth = cur_depths.empty() ? 1.0 : medianOf(std::move(cur_depths));
                const SE3 T_rel = cur_pose_cw * lc.pose_cw.inverse();
                const Sim3 dS = S_cur_from_cand * Sim3{1.0, T_rel.R, T_rel.t}.inverse();
                const double warp_rot_deg = Eigen::AngleAxisd(dS.R).angle() * kRadToDeg;
                const double warp_log_s = std::abs(loop_log_s);
                const double warp_trans_ratio = dS.t.norm() / std::max(1e-3, cur_med_depth);
                const bool small_warp =
                    warp_log_s < std::log(1.12) && warp_rot_deg < 10.0 && warp_trans_ratio < 0.15;

                // On metric maps, reject implausible short-span scale jumps while preserving
                // long-span scale-drift loops and rigid SE(3) corridor revisits.
                const bool short_span = std::abs(int64_t(kf_id) - int64_t(lc.kf_id)) < 80;
                const double s_min = short_span ? 0.55 : 0.12;
                const double s_max = short_span ? 1.80 : 8.00;
                if (metric_map && (S_cur_from_cand.s < s_min || S_cur_from_cand.s > s_max)) {
                    loop_rejections_.fetch_add(1, std::memory_order_relaxed);
                    LOG_DEBUG("Loop rejected on metric map (implausible scale s={:.3f}): kf {} <-> kf {}",
                              S_cur_from_cand.s, kf_id, lc.kf_id);
                    continue;
                }

                // On 360-degree dual-fisheye rigs, reject narrow-cone loops when free scale diverged,
                // rotation warp is large, or translational teleport is excessive.
                const bool narrow_cone_suspect =
                    (!opt_fix_scale && warp_log_s > std::log(1.12)) ||
                    warp_rot_deg > kRigNarrowConeRotDeg ||
                    warp_trans_ratio > kRigNarrowConeTransRatio;
                if (camera_.isRig() && !small_warp && inlier_bearing_rbar > kRigNarrowConeRbar && narrow_cone_suspect) {
                    loop_rejections_.fetch_add(1, std::memory_order_relaxed);
                    LOG_DEBUG("Loop rejected (narrow 3D bearing cone rbar={:.3f} on large warp rot={:.1f}deg s={:.3f}): kf {} <-> kf {}",
                              inlier_bearing_rbar, warp_rot_deg, S_cur_from_cand.s, kf_id, lc.kf_id);
                    continue;
                }

                // World-to-world similarity warp mapping cur's local submap into cand's frame:
                // invariant across consecutive keyframes along the same revisit!
                const Sim3 cur_world_warp =
                    Sim3{1.0, lc.pose_cw.R, lc.pose_cw.t}.inverse() * S_cur_from_cand.inverse() *
                    Sim3{1.0, cur_pose_cw.R, cur_pose_cw.t};
                const Eigen::Vector3d cur_center = cur_pose_cw.center();

                // Require temporal covisibility + 3D warp consistency across >= 2 nearby keyframes
                // so isolated repetitive textures or symmetric architecture cannot trigger false loops.
                std::vector<uint32_t> cand_group;
                SpanningPathInfo span_path;
                double med_span = 0.0;
                {
                    std::lock_guard lock(map_.mutex);
                    if (const auto cand_kf = map_.getKeyframe(lc.kf_id)) {
                        cand_group = cand_kf->topCovisibles(10);
                    }
                    span_path = analyzeSpanningPath(map_, kf_id, lc.kf_id);
                    std::vector<double> span_dists;
                    span_dists.reserve(map_.keyframes.size());
                    for (const auto& [_, mkf] : map_.keyframes) {
                        if (!mkf || mkf->erased || mkf->spanning_parent == 0)
                            continue;
                        if (const auto mpf = map_.getKeyframe(mkf->spanning_parent)) {
                            const double sd = (mkf->pose_cw.center() - mpf->pose_cw.center()).norm();
                            if (std::isfinite(sd) && sd > 1e-6)
                                span_dists.push_back(sd);
                        }
                    }
                    if (!span_dists.empty())
                        med_span = medianOf(std::move(span_dists));
                }
                cand_group.push_back(lc.kf_id);
                std::unordered_set<uint32_t> cand_set(cand_group.begin(), cand_group.end());

                int required_streak = 2;
                // Reject physically impossible teleports over an unbroken, zero-seam same-clip
                // spanning chain (e.g. snapping across identical archways of a symmetric rotunda).
                if (span_path.same_clip && span_path.connected && span_path.seams == 0 && span_path.hops > 0) {
                    const Sim3 S_cur_pred_cw = S_cur_from_cand * Sim3{1.0, lc.pose_cw.R, lc.pose_cw.t};
                    const Eigen::Vector3d c_pred =
                        -(S_cur_pred_cw.R.transpose() * (S_cur_pred_cw.t / S_cur_pred_cw.s));
                    const double d_center = (c_pred - cur_center).norm();
                    const auto gate = detail::judgeLoopAgainstOdometry(
                        camera_.isRig(), !metric_map, span_path.hops, span_path.arc_len, med_span,
                        warp_rot_deg, warp_log_s, d_center);
                    if (gate == detail::OdometryGate::Reject) {
                        LOG_WARN("Loop rejected by unbroken odometry gate: kf {} <-> kf {} "
                                 "(hops={}, arc={:.2f}, med_span={:.2f}, d_center={:.2f}, rot={:.1f}deg, s={:.3f})",
                                 kf_id, lc.kf_id, span_path.hops, span_path.arc_len, med_span,
                                 d_center, warp_rot_deg, S_cur_from_cand.s);
                        continue;
                    }
                    if (gate == detail::OdometryGate::NeedsCorroboration)
                        required_streak = detail::kCorroboratedLoopStreak;
                }

                int best_streak = 1;
                std::vector<LoopConsistencyEntry> kept;
                kept.reserve(loop_consistency_.size() + 1);
                for (const auto& entry : loop_consistency_) {
                    if (kf_id < entry.query_kf_id || kf_id - entry.query_kf_id > 4)
                        continue;
                    bool overlaps = false;
                    for (const uint32_t cid : entry.cand_group) {
                        if (cand_set.contains(cid)) {
                            overlaps = true;
                            break;
                        }
                    }
                    if (overlaps && entry.query_kf_id < kf_id &&
                        std::abs(entry.log_scale - loop_log_s) < 0.12) {
                        const Sim3 dw = entry.world_warp * cur_world_warp.inverse();
                        const double dw_rot = Eigen::AngleAxisd(dw.R).angle() * kRadToDeg;
                        const double dw_pos = ((entry.world_warp * cur_center) - (cur_world_warp * cur_center)).norm();
                        const double pos_tol = std::max(3.0 * med_span, 0.20 * cur_med_depth);
                        if (dw_rot < 10.0 && dw_pos < pos_tol)
                            best_streak = std::max(best_streak, entry.streak + 1);
                    }
                    kept.push_back(entry);
                }
                kept.push_back({kf_id, lc.kf_id, std::move(cand_group), best_streak, loop_log_s, cur_world_warp});
                loop_consistency_ = std::move(kept);

                // Never let a single-frame match bypass temporal streak consistency for a non-trivial warp.
                const bool overwhelming = !large_scale_jump && small_warp && (proj_matches >= 140 && opt_inliers >= 65);
                if (best_streak >= required_streak || overwhelming) {
                    loop_consistency_.clear();
                    // A recent warp must never mask a substantial new Sim3 correction.
                    const bool allow_wider_tolerance =
                        asyncRigMapping() && metric_map && final_global_ba_budget_seconds_ > 0.0 &&
                        vi_locked && warp_log_s < 0.035 && dS.t.norm() < 0.03 * cur_med_depth && warp_rot_deg < 2.2;
                    const bool already_consistent =
                        (dS.t.norm() < 0.01 * cur_med_depth && warp_rot_deg < 1.0 && warp_log_s < 0.01) ||
                        (allow_wider_tolerance && warp_log_s < 0.025);
                    const bool recent_small_warp =
                        allow_wider_tolerance && last_pose_graph_warp_kf_id_ > 0 &&
                        kf_id >= last_pose_graph_warp_kf_id_ && kf_id - last_pose_graph_warp_kf_id_ < 25;
                    applyLoopClosure(kf_id, lc.kf_id, S_cur_from_cand,
                                     uint32_t(matches.size()), uint32_t(opt_inliers), uint32_t(proj_matches),
                                     /*correct_poses=*/!already_consistent && !recent_small_warp, lc.kf_id, snap_warp_epoch);
                    return;
                }
            }
        }
    }

    void SlamEngine::applyLoopClosure(const uint32_t curr_kf_id, const uint32_t cand_kf_id,
                                      const Sim3& S_curr_from_cand,
                                      const uint32_t raw_matches, const uint32_t opt_inliers,
                                      const uint32_t proj_matches,
                                      const bool correct_poses, const uint32_t anchor_kf_id,
                                      const std::optional<uint64_t> expected_warp_epoch) {
        // A seam-only solve needs exclusive access to local BA, but can leave the
        // tracking thread free to admit keyframes while the solver runs unlocked.
        const bool seam_only = asyncRigMapping() && !correct_poses;
        std::unique_lock mapping_lock(rig_mapping_mutex_, std::defer_lock);
        if (seam_only)
            mapping_lock.lock();
        else
            pauseMapper();
        // Take this only after the mapper is idle. A live GPS solve may own it.
        std::unique_lock warp_lock(rig_warp_mutex_, std::defer_lock);
        if (correct_poses && asyncRigMapping() && !config_.allow_load_shedding)
            warp_lock.lock();

        bool applied = false;
        double cur_time = 0.0, cand_time = 0.0;
        const uint32_t effective_anchor = (anchor_kf_id != 0) ? anchor_kf_id : cand_kf_id;

        // Snapshot pose-graph inputs under map_.mutex, then run the sparse solve OUTSIDE map_.mutex
        // so tracking never stalls during loop-closure optimization.
        std::vector<PoseGraphNode> nodes;
        std::unordered_map<uint32_t, int> kf_to_node;
        std::vector<Sim3> old_cw;
        std::vector<PoseGraphEdge> pg_edges;
        uint64_t snapshot_epoch = 0;
        bool epoch_stale = false;
        bool have_endpoints = false;
        bool metric_endpoints = false;
        bool metric_scale_rejected = false;
        bool fix_scale_pg = false;

        {
            std::lock_guard lock(map_.mutex);
            snapshot_epoch = map_.warp_epoch;
            if (expected_warp_epoch && snapshot_epoch != *expected_warp_epoch) {
                epoch_stale = true;
            } else {
                const auto curr_kf = map_.getKeyframe(curr_kf_id);
                const auto cand_kf = map_.getKeyframe(cand_kf_id);
                if (curr_kf && cand_kf) {
                    have_endpoints = true;
                    cur_time = curr_kf->timestamp;
                    cand_time = cand_kf->timestamp;
                    metric_endpoints = areEndpointsTrustedMetricLocked(curr_kf_id, cand_kf_id);
                    const bool rigid_endpoints = areEndpointsRigidScaleLockedLocked(curr_kf_id, cand_kf_id);
                    const bool near_unit_scale =
                        std::abs(std::log(std::max(1e-6, S_curr_from_cand.s))) <= std::log(1.06);
                    if (rigid_endpoints && !near_unit_scale) {
                        metric_scale_rejected = true;
                    } else {
                        fix_scale_pg = rigid_endpoints || (metric_endpoints && near_unit_scale);
                    }

                    if (correct_poses && !metric_scale_rejected) {
                        nodes.reserve(map_.keyframes.size());
                        old_cw.reserve(map_.keyframes.size());

                        for (const uint32_t id : map_.keyframe_order) {
                            const auto k = map_.getKeyframe(id);
                            if (!k)
                                continue;
                            kf_to_node[id] = int(nodes.size());
                            const Sim3 s_cw{1.0, k->pose_cw.R, k->pose_cw.t};
                            nodes.push_back({id, s_cw, id == effective_anchor});
                            old_cw.push_back(s_cw);
                        }

                        if (kf_to_node.contains(curr_kf_id) && kf_to_node.contains(cand_kf_id) && nodes.size() >= 3) {
                            pg_edges.reserve(nodes.size() * 6);
                            std::unordered_set<uint64_t> added_pairs;
                            auto add_pg_edge = [&](uint32_t id_i, uint32_t id_j, const Sim3& S_ij,
                                                   double weight, double scale_weight = 1.0) {
                                const auto iti = kf_to_node.find(id_i);
                                const auto itj = kf_to_node.find(id_j);
                                if (iti == kf_to_node.end() || itj == kf_to_node.end() || id_i == id_j)
                                    return;
                                const uint64_t key = (uint64_t(std::min(id_i, id_j)) << 32) | std::max(id_i, id_j);
                                if (!added_pairs.insert(key).second)
                                    return;
                                pg_edges.push_back({iti->second, itj->second, S_ij, weight, scale_weight});
                            };

                            // New loop closure edge with high weight on both SE(3) and scale.
                            Sim3 S_loop = S_curr_from_cand;
                            if (fix_scale_pg)
                                S_loop.s = 1.0;
                            add_pg_edge(curr_kf_id, cand_kf_id, S_loop, 12.0, 16.0);

                            for (const auto& [pair, measured] : map_.loop_measurements)
                                add_pg_edge(pair.first, pair.second, measured, 5.0, 6.0);
                            // Spanning tree edges + existing loop edges + top covisibility edges.
                            for (const auto& node : nodes) {
                                const auto k = map_.getKeyframe(node.kf_id);
                                if (!k)
                                    continue;
                                const Sim3 Si{1.0, k->pose_cw.R, k->pose_cw.t};
                                if (k->spanning_parent != 0) {
                                    if (const auto parent = map_.getKeyframe(k->spanning_parent)) {
                                        const Sim3 Sp{1.0, parent->pose_cw.R, parent->pose_cw.t};
                                        const auto cov_it = k->covisibility.find(parent->id);
                                        const int shared = (cov_it != k->covisibility.end()) ? cov_it->second : 0;
                                        const double parent_w = std::clamp(double(shared) / 50.0, 0.35, 6.0);
                                        const bool seam_edge = isSpanningSeamEdge(*k, *parent);
                                        const double span_scale_w =
                                            seam_edge ? 0.25 : (fix_scale_pg ? 4.0 : 1.0);
                                        add_pg_edge(k->id, parent->id, Si * Sp.inverse(), parent_w, span_scale_w);
                                    }
                                }
                                const double loop_abs_log_s =
                                    (fix_scale_pg || nodes.size() < 20) ? 0.0
                                                                        : std::abs(std::log(std::max(1e-6, S_loop.s)));
                                const double cov_relax_t =
                                    std::clamp((loop_abs_log_s - std::log(1.12)) / (std::log(1.45) - std::log(1.12)),
                                               0.0, 1.0);
                                int cov_added = 0;
                                for (const auto& [nb_id, w] : k->ordered_covisibles) {
                                    if (w < 40 || cov_added >= 6)
                                        break;
                                    if (const auto other = map_.getKeyframe(nb_id)) {
                                        const Sim3 So{1.0, other->pose_cw.R, other->pose_cw.t};
                                        const double cov_w =
                                            std::clamp(double(w) / (100.0 + 100.0 * cov_relax_t),
                                                       0.25, 4.0 - 3.25 * cov_relax_t);
                                        const double cov_sw = 0.25 * (1.0 - cov_relax_t) + 0.02 * cov_relax_t;
                                        add_pg_edge(k->id, other->id, Si * So.inverse(), cov_w, cov_sw);
                                        ++cov_added;
                                    }
                                }
                            }
                            anchorDisconnectedPoseGraphComponents(nodes, pg_edges);
                        } else {
                            nodes.clear();
                        }
                    }
                }
            }
        }

        if (epoch_stale || !have_endpoints || metric_scale_rejected) {
            if (epoch_stale) {
                LOG_INFO("Loop closure skipped (stale warp_epoch across rescale/warp): kf {} <-> kf {}",
                         curr_kf_id, cand_kf_id);
            } else if (metric_scale_rejected) {
                LOG_WARN("Loop closure rejected on trusted metric component (non-unit scale s={:.3f}): kf {} <-> kf {}",
                         S_curr_from_cand.s, curr_kf_id, cand_kf_id);
            }
            if (!seam_only)
                resumeMapper();
            return;
        }

        bool pg_solved = false;
        if (correct_poses && !nodes.empty() && !pg_edges.empty()) {
            const double loop_log_s = fix_scale_pg ? 0.0 : std::abs(std::log(std::max(1e-6, S_curr_from_cand.s)));
            const int pg_iters = (loop_log_s > std::log(2.5)) ? 80 : ((loop_log_s > std::log(1.25)) ? 60 : 40);
            pg_solved = optimizePoseGraphSim3(nodes, pg_edges, fix_scale_pg, pg_iters);
            if (!pg_solved)
                nodes.clear();
        }

        {
            std::lock_guard lock(map_.mutex);
            if (map_.warp_epoch != snapshot_epoch) {
                LOG_INFO("Loop closure discarded after solve (map warped concurrently): kf {} <-> kf {}",
                         curr_kf_id, cand_kf_id);
                nodes.clear();
            }
            const auto curr_kf = map_.getKeyframe(curr_kf_id);
            const auto cand_kf = map_.getKeyframe(cand_kf_id);
            if (curr_kf && cand_kf && map_.warp_epoch == snapshot_epoch) {
                bool ready_to_fuse = !correct_poses;
                Sim3 measurement = S_curr_from_cand;
                if (fix_scale_pg)
                    measurement.s = 1.0;
                if (correct_poses && pg_solved && !nodes.empty()) {
                    const double max_node_log_s =
                        std::abs(std::log(std::max(1e-6, S_curr_from_cand.s))) + std::log(2.10);
                    const std::vector<PoseGraphLoopConstraint> loop_constraints = {
                        {curr_kf_id, cand_kf_id, S_curr_from_cand},
                    };
                    if (!verifyPoseGraphSanity(map_, nodes, old_cw, kf_to_node, max_node_log_s,
                                               loop_constraints, "Loop pose graph",
                                               /*relax_low_cov_scale=*/!fix_scale_pg)) {
                        LOG_WARN("Loop pose graph rejected by sanity gate: kf {} <-> kf {} (s={:.3f})",
                                 curr_kf_id, cand_kf_id, S_curr_from_cand.s);
                        nodes.clear();
                    }
                    if (!nodes.empty()) {
                        // Compute per-KF world correction S_corr = S_new_wc * S_old_cw.
                        std::unordered_map<uint32_t, Sim3> kf_world_corr;
                        std::unordered_map<uint32_t, double> kf_scale;
                        kf_world_corr.reserve(nodes.size());
                        kf_scale.reserve(nodes.size());
                        for (size_t i = 0; i < nodes.size(); ++i) {
                            const Sim3 S_new_wc = nodes[i].S_cw.inverse();
                            kf_world_corr[nodes[i].kf_id] = S_new_wc * old_cw[i];
                            kf_scale[nodes[i].kf_id] = nodes[i].S_cw.s;
                            if (auto k = map_.getKeyframe(nodes[i].kf_id)) {
                                k->pose_cw.R = orthonormalizeSO3(nodes[i].S_cw.R);
                                k->pose_cw.t = nodes[i].S_cw.t / nodes[i].S_cw.s;
                                map_.markKeyframePoseDirty(k->id);
                            }
                        }
                        // Propagate the loop warp to any keyframe inserted while the pose-graph solve ran
                        // unlocked so new keyframes, their landmarks, and trajectory records stay consistent.
                        uint32_t last_warped_kf = 0;
                        for (const uint32_t kid : map_.keyframe_order) {
                            if (kf_world_corr.contains(kid)) {
                                last_warped_kf = kid;
                                continue;
                            }
                            const auto k = map_.getKeyframe(kid);
                            if (!k || k->erased)
                                continue;
                            uint32_t anchor_id = k->spanning_parent;
                            for (size_t depth = 0; anchor_id != 0 && depth < map_.keyframes.size(); ++depth) {
                                if (kf_world_corr.contains(anchor_id))
                                    break;
                                const auto parent_kf = map_.getKeyframe(anchor_id);
                                anchor_id = parent_kf ? parent_kf->spanning_parent : 0;
                            }
                            if (!kf_world_corr.contains(anchor_id))
                                anchor_id = last_warped_kf;
                            const auto anc_it = kf_world_corr.find(anchor_id);
                            if (anc_it == kf_world_corr.end())
                                continue;
                            const Sim3& S_corr = anc_it->second;
                            const Sim3 S_new_cw = Sim3(1.0, k->pose_cw.R, k->pose_cw.t) * S_corr.inverse();
                            if (S_new_cw.finite() && S_new_cw.s > 1e-6) {
                                k->pose_cw.R = orthonormalizeSO3(S_new_cw.R);
                                k->pose_cw.t = S_new_cw.t / S_new_cw.s;
                                map_.markKeyframePoseDirty(k->id);
                                kf_world_corr[kid] = S_corr;
                                kf_scale[kid] = S_new_cw.s;
                                last_warped_kf = kid;
                            }
                        }
                        for (auto& rec : map_.trajectory) {
                            if (const auto it = kf_scale.find(rec.ref_kf_id); it != kf_scale.end() && it->second > 1e-6) {
                                rec.rel_pose_from_ref.t /= it->second;
                            }
                        }
                        // Both publishers export every point on an epoch change.
                        for (auto& [_, lm] : map_.landmarks) {
                            if (!lm || lm->erased)
                                continue;
                            uint32_t ref_id = lm->created_kf_id;
                            auto it = kf_world_corr.find(ref_id);
                            if (it == kf_world_corr.end() && !lm->observations.empty())
                                it = kf_world_corr.find(lm->observations.front().first);
                            if (it != kf_world_corr.end()) {
                                const Sim3& S_corr = it->second;
                                const Eigen::Vector3d new_pos = S_corr * lm->position;
                                if (new_pos.allFinite()) {
                                    lm->position = new_pos;
                                    if (lm->descriptor_dirty || lm->mean_normal.squaredNorm() <= 1e-12 ||
                                        !(lm->max_dist > 0.0)) {
                                        map_.updateLandmarkGeometry(*lm);
                                    } else {
                                        const Eigen::Vector3d new_n = S_corr.R * lm->mean_normal;
                                        if (const double nn = new_n.norm(); nn > 1e-12 && std::isfinite(nn))
                                            lm->mean_normal = new_n / nn;
                                        if (S_corr.s > 1e-6 && std::isfinite(S_corr.s)) {
                                            lm->min_dist *= S_corr.s;
                                            lm->max_dist *= S_corr.s;
                                        }
                                    }
                                }
                            }
                        }
                        map_.recordLoop(curr_kf_id, cand_kf_id, measurement);
                        map_.rescaleCameraUnits([&](uint32_t id) {
                            return kf_scale.contains(id) ? 1.0 / kf_scale.at(id) : 1.0;
                        });
                        map_.advanceWarpEpoch();
                        last_pose_graph_warp_kf_id_ = curr_kf_id;
                        if (!metric_endpoints && isMetricMap()) {
                            const bool curr_metric = isKeyframeInTrustedMetricComponentLocked(*curr_kf);
                            const bool cand_metric = isKeyframeInTrustedMetricComponentLocked(*cand_kf);
                            if (curr_metric != cand_metric) {
                                const auto& aligned_kf = curr_metric ? *cand_kf : *curr_kf;
                                const uint32_t aligned_root =
                                    (aligned_kf.spanning_root != 0) ? aligned_kf.spanning_root : aligned_kf.id;
                                unscaled_submap_roots_.erase(aligned_root);
                            }
                        }
                        live_gps_anchor_ = {};
                        live_gimbal_anchor_ = {};
                        last_local_gps_fit_kfs_ = 0;
                        last_local_gps_fit_warp_epoch_ = UINT64_MAX;
                        ready_to_fuse = true;
                    }
                }
                if (ready_to_fuse) {
                    if (!correct_poses)
                        map_.recordLoop(curr_kf_id, cand_kf_id, measurement);
                    // Fuse duplicate landmarks across the loop seam!
                    curr_kf->loop_edges.insert(cand_kf_id);
                    cand_kf->loop_edges.insert(curr_kf_id);
                    curr_kf->loop_anchor = true;
                    cand_kf->loop_anchor = true;

                    std::vector<uint32_t> cand_group = cand_kf->topCovisibles(5);
                    cand_group.push_back(cand_kf_id);
                    std::unordered_set<uint32_t> seen_lm;
                    for (const uint32_t gid : cand_group) {
                        const auto gkf = map_.getKeyframe(gid);
                        if (!gkf)
                            continue;
                        for (size_t oi = 0; oi < gkf->landmark_ids.size(); ++oi) {
                            const uint32_t lm_id = gkf->landmark_ids[oi];
                            if (lm_id == 0 || !seen_lm.insert(lm_id).second)
                                continue;
                            const auto lm = map_.getLandmark(lm_id);
                            if (!lm)
                                continue;
                            const Eigen::Vector3d p_rig = curr_kf->pose_cw * lm->position;
                            const auto [s_begin, s_end] = camera_.activeSensorRange(curr_kf->mono_camera_index);
                            for (unsigned s = s_begin; s < s_end; ++s) {
                                if (!camera_.usesSensor(s))
                                    continue;
                                Eigen::Vector2d uv;
                                if (!camera_.projectRig(s, p_rig, uv, true, 3.0))
                                    continue;
                                const int hit = searchKeyframeGridForDescriptor(
                                    *curr_kf, camera_.isRig() ? s : 0u, uv, 6.0, lm->descriptor.data(), kFuseMatchDot, 0.85);
                                if (hit < 0)
                                    continue;
                                const uint32_t cur_lm = curr_kf->landmark_ids[hit];
                                if (cur_lm == 0) {
                                    map_.addObservation(curr_kf_id, uint32_t(hit), lm_id);
                                } else if (cur_lm != lm_id) {
                                    map_.replaceLandmark(cur_lm, lm_id);
                                }
                                map_.recordProvenance(gid, uint32_t(oi), curr_kf_id, uint32_t(hit),
                                                      LinkOrigin::Loop,
                                                      gkf->observations[oi].sigma_px,
                                                      curr_kf->observations[hit].sigma_px);
                                break;
                            }
                        }
                    }

                    map_.updateCovisibility(curr_kf_id);
                    map_.updateCovisibility(cand_kf_id);
                    // Prune grossly inconsistent observations introduced across the Sim3 warp seam.
                    std::unordered_set<uint32_t> seam_kfs = {curr_kf_id, cand_kf_id};
                    for (const uint32_t nb : curr_kf->topCovisibles(10))
                        seam_kfs.insert(nb);
                    for (const uint32_t nb : cand_kf->topCovisibles(10))
                        seam_kfs.insert(nb);
                    // Prune only grossly inconsistent (>20px or behind-camera) observations across
                    // the Sim3 warp seam; keeping 6.5-20px post-warp residuals lets BA snap the seam
                    // instead of stripping anchor keyframes down to <12 observations.
                    constexpr double kLoopSeamGrossOutlierSq = 20.0 * 20.0;
                    for (const uint32_t skid : seam_kfs) {
                        const auto skf = map_.getKeyframe(skid);
                        if (!skf || skf->erased)
                            continue;
                        for (size_t oi = 0; oi < skf->landmark_ids.size(); ++oi) {
                            const uint32_t lm_id = skf->landmark_ids[oi];
                            if (lm_id == 0)
                                continue;
                            const auto lm = map_.getLandmark(lm_id);
                            if (!lm)
                                continue;
                            Eigen::Vector2d uv;
                            const auto& obs = skf->observations[oi];
                            const unsigned s = camera_.effectiveSensor(obs.sensor, skf->mono_camera_index);
                            if (!camera_.projectRig(s, skf->pose_cw * lm->position, uv, true) ||
                                (uv - obs.pixel).squaredNorm() > kLoopSeamGrossOutlierSq) {
                                map_.removeObservation(skid, uint32_t(oi));
                                if (lm->observations.size() < 2)
                                    map_.eraseLandmark(lm_id, 1);
                            }
                        }
                    }
                    map_.bumpGeometryVersion();
                    last_loop_kf_id_ = curr_kf_id;
                    loop_closures_.fetch_add(1, std::memory_order_relaxed);
                    last_loop_scale_.store(S_curr_from_cand.s, std::memory_order_relaxed);
                    has_loop_scale_.store(true, std::memory_order_relaxed);
                    applied = true;
                    LOG_DEBUG("Loop closure applied: kf {} <-> kf {} (anchor={}, scale={:.3f}, inliers={}, proj={}, warp={})",
                              curr_kf_id, cand_kf_id, effective_anchor, S_curr_from_cand.s,
                              opt_inliers, proj_matches, correct_poses ? 1 : 0);
                }
            }
        }

        if (applied) {
            runLocalBA(curr_kf_id);
        }
        if (!seam_only)
            resumeMapper();

        LoopReceipt receipt;
        receipt.closure_serial = next_loop_serial_++;
        receipt.applied = applied;
        receipt.current_keyframe_id = curr_kf_id;
        receipt.candidate_keyframe_id = cand_kf_id;
        receipt.current_timestamp = cur_time;
        receipt.candidate_timestamp = cand_time;
        receipt.raw_matches = raw_matches;
        receipt.optimized_inliers = opt_inliers;
        receipt.final_projection_matches = proj_matches;
        receipt.candidate_to_current_scale = S_curr_from_cand.s;
        for (int r = 0; r < 3; ++r) {
            receipt.candidate_to_current_translation[r] = S_curr_from_cand.t[r];
            for (int c = 0; c < 3; ++c)
                receipt.candidate_to_current_rotation[r * 3 + c] = S_curr_from_cand.R(r, c);
        }
        std::lock_guard lock(receipt_mutex_);
        loop_receipts_.push_back(receipt);
    }

    size_t SlamEngine::applyDeferredLoopSeeds(const std::vector<DeferredLoopSeed>& seeds) {
        if (seeds.empty())
            return 0;

        size_t applied_count = 0;
        std::vector<LoopReceipt> new_receipts;
        {
            std::lock_guard lock(map_.mutex);
            std::vector<DeferredLoopSeed> valid_seeds;
            valid_seeds.reserve(seeds.size());
            uint32_t effective_anchor = UINT32_MAX;
            for (const auto& seed : seeds) {
                const auto cur = map_.getKeyframe(seed.curr_kf_id);
                const auto cand = map_.getKeyframe(seed.cand_kf_id);
                if (!cur || !cand || cur->erased || cand->erased || seed.curr_kf_id == seed.cand_kf_id)
                    continue;
                if (!std::isfinite(seed.S_curr_from_cand.s) || seed.S_curr_from_cand.s <= 0.0)
                    continue;
                valid_seeds.push_back(seed);
                effective_anchor = std::min(effective_anchor, seed.cand_kf_id);
            }
            if (valid_seeds.empty())
                return 0;

            // Anchor at the earliest surviving keyframe (map origin) so the global pose graph
            // keeps the root map scale fixed and rescales drifted/relocalized wings cleanly.
            for (const uint32_t id : map_.keyframe_order) {
                if (const auto k = map_.getKeyframe(id); k && !k->erased) {
                    effective_anchor = id;
                    break;
                }
            }

            std::vector<PoseGraphNode> nodes;
            std::unordered_map<uint32_t, int> kf_to_node;
            std::vector<Sim3> old_cw;
            nodes.reserve(map_.keyframes.size());
            old_cw.reserve(map_.keyframes.size());
            for (const uint32_t id : map_.keyframe_order) {
                const auto k = map_.getKeyframe(id);
                if (!k)
                    continue;
                kf_to_node[id] = int(nodes.size());
                const Sim3 s_cw{1.0, k->pose_cw.R, k->pose_cw.t};
                nodes.push_back({id, s_cw, id == effective_anchor});
                old_cw.push_back(s_cw);
            }
            if (nodes.size() < 3)
                return 0;

            // Keyframes tracked without a seam share one map scale, up to drift.
            std::vector<int> chain(nodes.size(), 0);
            for (size_t i = 1; i < nodes.size(); ++i) {
                const auto kf = map_.getKeyframe(nodes[i].kf_id);
                const auto parent = map_.getKeyframe(kf->spanning_parent);
                chain[i] = chain[i - 1] + (!parent || isSpanningSeamEdge(*kf, *parent) ? 1 : 0);
            }
            std::vector<detail::LoopScaleClaim> claims;
            claims.reserve(valid_seeds.size());
            for (const auto& seed : valid_seeds) {
                int later = kf_to_node.at(seed.curr_kf_id), earlier = kf_to_node.at(seed.cand_kf_id);
                double log_s = std::log(seed.S_curr_from_cand.s);
                if (later < earlier) {
                    std::swap(later, earlier);
                    log_s = -log_s;
                }
                claims.push_back({later, earlier, chain[size_t(later)], log_s});
            }
            const auto dips = detail::isolatedScaleDips(claims);
            for (size_t i = valid_seeds.size(); i-- > 0;) {
                if (!dips[i])
                    continue;
                LOG_INFO("Dropping deferred loop seed kf {} <-> kf {} (scale={:.3f}): the loops before and after it agree on another scale",
                         valid_seeds[i].curr_kf_id, valid_seeds[i].cand_kf_id, valid_seeds[i].S_curr_from_cand.s);
                valid_seeds.erase(valid_seeds.begin() + std::ptrdiff_t(i));
            }

            // Reject any non-unit-scale deferred loop between scale-locked wide-baseline metric
            // endpoints and lock the deferred pose-graph solve to rigid SE(3) whenever the map is
            // scale-locked metric (or metric with all deferred seeds already near unit scale).
            bool all_seeds_near_unit = true;
            for (size_t i = valid_seeds.size(); i-- > 0;) {
                auto& seed = valid_seeds[i];
                const bool near_unit =
                    std::abs(std::log(std::max(1e-6, seed.S_curr_from_cand.s))) <= std::log(1.06);
                if (areEndpointsRigidScaleLockedLocked(seed.curr_kf_id, seed.cand_kf_id)) {
                    if (!near_unit) {
                        LOG_WARN("Dropping deferred scale-locked metric loop seed kf {} <-> kf {} (non-unit scale s={:.3f})",
                                 seed.curr_kf_id, seed.cand_kf_id, seed.S_curr_from_cand.s);
                        valid_seeds.erase(valid_seeds.begin() + std::ptrdiff_t(i));
                        continue;
                    }
                    seed.S_curr_from_cand.s = 1.0;
                } else if (!near_unit) {
                    all_seeds_near_unit = false;
                }
            }
            if (valid_seeds.empty())
                return 0;

            const bool all_rigid_metric_graph =
                (isRigidScaleLockedMetricMap() && unscaled_submap_roots_.empty()) ||
                (isMetricMap() && unscaled_submap_roots_.empty() && all_seeds_near_unit);
            const bool free_scale_map = !all_rigid_metric_graph;
            double translation_scale = 1.0;
            // Odometry links found to have lost their scale: child keyframe -> keyframes beyond the link.
            std::unordered_map<uint32_t, std::unordered_set<uint32_t>> broken_links;
            TornScaleLink torn;
            auto build_and_solve = [&](const std::vector<DeferredLoopSeed>& active_seeds,
                                       std::vector<PoseGraphNode>& out_nodes,
                                       bool& out_pg_ok) -> bool {
                out_pg_ok = false;
                torn = {};
                out_nodes.clear();
                out_nodes.reserve(nodes.size());
                for (size_t i = 0; i < nodes.size(); ++i)
                    out_nodes.push_back({nodes[i].kf_id, old_cw[i], nodes[i].fixed});

                std::vector<PoseGraphEdge> pg_edges;
                pg_edges.reserve(nodes.size() * 6 + active_seeds.size());
                std::unordered_set<uint64_t> added_pairs;
                auto add_pg_edge = [&](uint32_t id_i, uint32_t id_j, const Sim3& S_ij,
                                       double weight, double scale_weight = 1.0) {
                    const auto iti = kf_to_node.find(id_i);
                    const auto itj = kf_to_node.find(id_j);
                    if (iti == kf_to_node.end() || itj == kf_to_node.end() || id_i == id_j)
                        return;
                    const uint64_t key = (uint64_t(std::min(id_i, id_j)) << 32) | std::max(id_i, id_j);
                    if (!added_pairs.insert(key).second)
                        return;
                    pg_edges.push_back({iti->second, itj->second, S_ij, weight, scale_weight});
                };

                double local_max_log_s = 0.0;
                std::vector<detail::LoopScaleInterval> seed_intervals;
                seed_intervals.reserve(active_seeds.size());
                for (const auto& seed : active_seeds) {
                    add_pg_edge(seed.curr_kf_id, seed.cand_kf_id, seed.S_curr_from_cand, 12.0, 16.0);
                    const double abs_ls = std::abs(std::log(std::max(1e-6, seed.S_curr_from_cand.s)));
                    local_max_log_s = std::max(local_max_log_s, abs_ls);
                    const auto it_cur = kf_to_node.find(seed.curr_kf_id);
                    const auto it_cand = kf_to_node.find(seed.cand_kf_id);
                    if (it_cur != kf_to_node.end() && it_cand != kf_to_node.end()) {
                        seed_intervals.push_back({it_cur->second, it_cand->second, abs_ls});
                    }
                }
                for (const auto& [pair, measured] : map_.loop_measurements)
                    add_pg_edge(pair.first, pair.second, measured, 5.0, 6.0);
                const double compound_log_s = detail::computeCompoundLoopScaleBound(std::move(seed_intervals));
                for (const auto& node : out_nodes) {
                    const auto k = map_.getKeyframe(node.kf_id);
                    if (!k)
                        continue;
                    const Sim3 Si{1.0, k->pose_cw.R, k->pose_cw.t};
                    if (k->spanning_parent != 0) {
                        if (const auto parent = map_.getKeyframe(k->spanning_parent)) {
                            const Sim3 Sp{1.0, parent->pose_cw.R, parent->pose_cw.t};
                            const auto cov_it = k->covisibility.find(parent->id);
                            const int shared = (cov_it != k->covisibility.end()) ? cov_it->second : 0;
                            const double parent_w = std::clamp(double(shared) / 50.0, 0.35, 6.0);
                            const bool seam_edge = isSpanningSeamEdge(*k, *parent);
                            const bool weak_gap_scale =
                                free_scale_map && out_nodes.size() >= 20 &&
                                local_max_log_s > std::log(1.12) &&
                                (shared < 45 || k->id > parent->id + 1);
                            if (broken_links.contains(k->id))
                                add_pg_edge(k->id, parent->id, Si * Sp.inverse(), 0.05, 0.01);
                            else
                                add_pg_edge(k->id, parent->id, Si * Sp.inverse(), parent_w,
                                            (seam_edge || weak_gap_scale) ? 0.25 : 1.0);
                        }
                    }
                    const double cov_relax_t =
                        (free_scale_map && out_nodes.size() >= 20)
                            ? std::clamp((local_max_log_s - std::log(1.12)) / (std::log(1.45) - std::log(1.12)),
                                         0.0, 1.0)
                            : 0.0;
                    int cov_added = 0;
                    for (const auto& [nb_id, w] : k->ordered_covisibles) {
                        if (w < 40 || cov_added >= 6)
                            break;
                        if (std::any_of(broken_links.begin(), broken_links.end(), [&](const auto& link) {
                                return link.second.contains(k->id) != link.second.contains(nb_id);
                            }))
                            continue;
                        if (const auto other = map_.getKeyframe(nb_id)) {
                            const Sim3 So{1.0, other->pose_cw.R, other->pose_cw.t};
                            const double cov_w =
                                std::clamp(double(w) / (100.0 + 100.0 * cov_relax_t),
                                           0.25, 4.0 - 3.25 * cov_relax_t);
                            const double cov_sw = 0.25 * (1.0 - cov_relax_t) + 0.02 * cov_relax_t;
                            add_pg_edge(k->id, other->id, Si * So.inverse(), cov_w, cov_sw);
                            ++cov_added;
                        }
                    }
                }

                anchorDisconnectedPoseGraphComponents(out_nodes, pg_edges);
                const bool fix_scale_pg = all_rigid_metric_graph;
                const int pg_iters = (local_max_log_s > std::log(2.5)) ? 80 : ((local_max_log_s > std::log(1.25)) ? 65 : 50);
                if (!optimizePoseGraphSim3(out_nodes, pg_edges, fix_scale_pg, pg_iters))
                    return false;
                out_pg_ok = true;
                translation_scale = poseGraphTranslationScale(pg_edges);
                const double scale_margin =
                    (out_nodes.size() >= 20 && !atlas_submap_roots_.empty())
                        ? std::log(3.0)
                        : std::log(2.10);
                const double max_node_log_s = std::max(local_max_log_s, compound_log_s) + scale_margin;
                std::vector<PoseGraphLoopConstraint> seed_constraints;
                seed_constraints.reserve(active_seeds.size());
                for (const auto& seed : active_seeds)
                    seed_constraints.push_back({seed.curr_kf_id, seed.cand_kf_id, seed.S_curr_from_cand});
                return verifyPoseGraphSanity(map_, out_nodes, old_cw, kf_to_node, max_node_log_s,
                                             seed_constraints, "Joint pre-BA pose graph",
                                             /*relax_low_cov_scale=*/free_scale_map, broken_links, &torn);
            };

            // A torn link is broken odometry, not a bad loop, when several independent loops from beyond it
            // still agree with one another after the link stops constraining scale.
            const auto crosses = [](const DeferredLoopSeed& seed, const std::unordered_set<uint32_t>& beyond) {
                return beyond.contains(seed.curr_kf_id) != beyond.contains(seed.cand_kf_id);
            };
            const auto loops_corroborate_break = [&](const std::unordered_set<uint32_t>& beyond,
                                                     const std::vector<PoseGraphNode>& solution) {
                size_t crossing = 0, agreeing = 0;
                for (const auto& seed : valid_seeds) {
                    if (!crosses(seed, beyond))
                        continue;
                    ++crossing;
                    const auto itc = kf_to_node.find(seed.curr_kf_id);
                    const auto itk = kf_to_node.find(seed.cand_kf_id);
                    if (itc == kf_to_node.end() || itk == kf_to_node.end())
                        continue;
                    const Sim3 predicted = solution[size_t(itc->second)].S_cw * solution[size_t(itk->second)].S_cw.inverse();
                    const auto residual = logSim3(seed.S_curr_from_cand.inverse() * predicted);
                    if (residual.allFinite() && residual.head<3>().norm() * kRadToDeg <= 5.0 &&
                        residual.segment<3>(3).norm() <= 1.5 * translation_scale &&
                        std::abs(residual[6]) <= std::log(1.15))
                        ++agreeing;
                }
                return agreeing >= 3 && agreeing * 4 >= crossing * 3;
            };

            std::vector<PoseGraphNode> solved_nodes;
            bool pg_ok = false;
            bool solved = build_and_solve(valid_seeds, solved_nodes, pg_ok);
            // If noisy/conflicting seeds disrupt the consensus graph, iteratively prune the
            // highest-residual seed instead of discarding all valid loop closures. When the
            // pose-graph solve itself fails, fall back to lowest inlier count rather than scoring
            // against un-optimized initial poses.
            constexpr int kMaxSeedDrops = 6;
            constexpr size_t kMaxBrokenLinks = 4;
            int seed_drops = 0;
            while (!solved) {
                const uint32_t torn_child = torn.child_kf_id;
                std::unordered_set<uint32_t> beyond_torn;
                if (torn_child != 0)
                    beyond_torn = spanningSubtree(map_, torn_child);
                if (torn_child != 0 && pg_ok && free_scale_map && broken_links.size() < kMaxBrokenLinks &&
                    !broken_links.contains(torn_child)) {
                    const double torn_log_s = torn.abs_log_s;
                    const TornScaleLink torn_before = torn;
                    broken_links.emplace(torn_child, beyond_torn);
                    std::vector<PoseGraphNode> relaxed_nodes;
                    bool relaxed_ok = false;
                    const bool relaxed_solved = build_and_solve(valid_seeds, relaxed_nodes, relaxed_ok);
                    if (relaxed_ok && loops_corroborate_break(beyond_torn, relaxed_nodes)) {
                        LOG_INFO("Odometry link into kf {} lost its scale ({:.2f}x); {} keyframes beyond it follow the loops",
                                 torn_child, std::exp(torn_log_s), beyond_torn.size());
                        solved_nodes = std::move(relaxed_nodes);
                        solved = relaxed_solved;
                        continue;
                    }
                    broken_links.erase(torn_child);
                    torn = torn_before;
                }
                if (valid_seeds.size() <= 1 || seed_drops >= kMaxSeedDrops)
                    break;
                // Only a loop that crosses a torn link can have torn it.
                const bool only_crossing =
                    torn_child != 0 && std::any_of(valid_seeds.begin(), valid_seeds.end(), [&](const auto& seed) {
                        return crosses(seed, beyond_torn);
                    });
                size_t worst_idx = 0;
                double worst_score = -1.0;
                for (size_t si = 0; si < valid_seeds.size(); ++si) {
                    if (only_crossing && !crosses(valid_seeds[si], beyond_torn))
                        continue;
                    const auto itc = kf_to_node.find(valid_seeds[si].curr_kf_id);
                    const auto itk = kf_to_node.find(valid_seeds[si].cand_kf_id);
                    double score = 1.0 / double(std::max<uint32_t>(1, valid_seeds[si].opt_inliers));
                    if (pg_ok && itc != kf_to_node.end() && itk != kf_to_node.end() &&
                        solved_nodes.size() == nodes.size()) {
                        const Sim3& S_cur = solved_nodes[size_t(itc->second)].S_cw;
                        const Sim3 predicted = S_cur * solved_nodes[size_t(itk->second)].S_cw.inverse();
                        const auto residual = logSim3(valid_seeds[si].S_curr_from_cand.inverse() * predicted);
                        score = 12.0 * (residual.head<3>().squaredNorm() +
                                        residual.segment<3>(3).squaredNorm() / (translation_scale * translation_scale)) +
                                16.0 * residual[6] * residual[6];
                    }
                    if (score > worst_score) {
                        worst_score = score;
                        worst_idx = si;
                    }
                }
                LOG_INFO("Pruning conflicting deferred loop seed kf {} <-> kf {} (residual={:.2f}) and retrying",
                         valid_seeds[worst_idx].curr_kf_id, valid_seeds[worst_idx].cand_kf_id, worst_score);
                valid_seeds.erase(valid_seeds.begin() + std::ptrdiff_t(worst_idx));
                ++seed_drops;
                solved = build_and_solve(valid_seeds, solved_nodes, pg_ok);
            }
            if (!solved)
                return 0;
            // Seeds dropped later may have carried the evidence for an earlier broken link.
            for (const auto& [child_id, beyond] : broken_links) {
                if (!loops_corroborate_break(beyond, solved_nodes)) {
                    LOG_WARN("Deferred loops rejected: broken link into kf {} is no longer corroborated", child_id);
                    return 0;
                }
            }
            if (seed_drops >= 3 && valid_seeds.size() == 1 && valid_seeds[0].opt_inliers < 35) {
                LOG_WARN("Rejecting uncorroborated weak deferred loop seed kf {} <-> kf {} "
                         "(inliers={}) after {} conflicting seed drops",
                         valid_seeds[0].curr_kf_id, valid_seeds[0].cand_kf_id,
                         valid_seeds[0].opt_inliers, seed_drops);
                return 0;
            }
            nodes = std::move(solved_nodes);

            std::unordered_map<uint32_t, Sim3> kf_world_corr;
            std::unordered_map<uint32_t, double> kf_scale;
            kf_world_corr.reserve(nodes.size());
            kf_scale.reserve(nodes.size());
            for (size_t i = 0; i < nodes.size(); ++i) {
                const Sim3 S_new_wc = nodes[i].S_cw.inverse();
                kf_world_corr[nodes[i].kf_id] = S_new_wc * old_cw[i];
                kf_scale[nodes[i].kf_id] = nodes[i].S_cw.s;
                if (auto k = map_.getKeyframe(nodes[i].kf_id)) {
                    k->pose_cw.R = orthonormalizeSO3(nodes[i].S_cw.R);
                    k->pose_cw.t = nodes[i].S_cw.t / nodes[i].S_cw.s;
                    map_.markKeyframePoseDirty(k->id);
                }
            }
            for (auto& rec : map_.trajectory) {
                if (const auto it = kf_scale.find(rec.ref_kf_id); it != kf_scale.end() && it->second > 1e-6)
                    rec.rel_pose_from_ref.t /= it->second;
            }
            for (auto& [lm_id, lm] : map_.landmarks) {
                if (!lm || lm->erased)
                    continue;
                uint32_t ref_id = lm->created_kf_id;
                auto it = kf_world_corr.find(ref_id);
                if (it == kf_world_corr.end() && !lm->observations.empty())
                    it = kf_world_corr.find(lm->observations.front().first);
                if (it != kf_world_corr.end()) {
                    const Eigen::Vector3d new_pos = it->second * lm->position;
                    if (new_pos.allFinite()) {
                        lm->position = new_pos;
                        map_.updateLandmarkGeometry(*lm);
                        map_.dirty_landmarks.insert(lm_id);
                    }
                }
            }
            for (const auto& seed : valid_seeds)
                map_.recordLoop(seed.curr_kf_id, seed.cand_kf_id, seed.S_curr_from_cand);
            map_.rescaleCameraUnits([&](uint32_t id) {
                return kf_scale.contains(id) ? 1.0 / kf_scale.at(id) : 1.0;
            });
            map_.advanceWarpEpoch();

            std::unordered_set<uint32_t> seam_kfs;
            uint32_t min_seed_inliers = UINT32_MAX;
            uint32_t max_seed_inliers = 0;
            double min_seed_scale = std::numeric_limits<double>::infinity();
            double max_seed_scale = 0.0;
            for (const auto& seed : valid_seeds) {
                const auto curr_kf = map_.getKeyframe(seed.curr_kf_id);
                const auto cand_kf = map_.getKeyframe(seed.cand_kf_id);
                if (!curr_kf || !cand_kf)
                    continue;
                curr_kf->loop_edges.insert(seed.cand_kf_id);
                cand_kf->loop_edges.insert(seed.curr_kf_id);
                curr_kf->loop_anchor = true;
                cand_kf->loop_anchor = true;
                std::vector<uint32_t> cand_group = cand_kf->topCovisibles(5);
                cand_group.push_back(seed.cand_kf_id);
                std::unordered_set<uint32_t> seen_lm;
                for (const uint32_t gid : cand_group) {
                    const auto gkf = map_.getKeyframe(gid);
                    if (!gkf)
                        continue;
                    for (size_t oi = 0; oi < gkf->landmark_ids.size(); ++oi) {
                        const uint32_t lm_id = gkf->landmark_ids[oi];
                        if (lm_id == 0 || !seen_lm.insert(lm_id).second)
                            continue;
                        const auto lm = map_.getLandmark(lm_id);
                        if (!lm)
                            continue;
                        const Eigen::Vector3d p_rig = curr_kf->pose_cw * lm->position;
                        const auto [s_begin, s_end] = camera_.activeSensorRange(curr_kf->mono_camera_index);
                        for (unsigned s = s_begin; s < s_end; ++s) {
                            if (!camera_.usesSensor(s))
                                continue;
                            Eigen::Vector2d uv;
                            if (!camera_.projectRig(s, p_rig, uv, true, 3.0))
                                continue;
                            const int hit = searchKeyframeGridForDescriptor(
                                *curr_kf, camera_.isRig() ? s : 0u, uv, 6.0, lm->descriptor.data(), kFuseMatchDot, 0.85);
                            if (hit < 0)
                                continue;
                            const uint32_t cur_lm = curr_kf->landmark_ids[hit];
                            if (cur_lm == 0) {
                                map_.addObservation(seed.curr_kf_id, uint32_t(hit), lm_id);
                            } else if (cur_lm != lm_id) {
                                map_.replaceLandmark(cur_lm, lm_id);
                            }
                            map_.recordProvenance(gid, uint32_t(oi), seed.curr_kf_id, uint32_t(hit),
                                                  LinkOrigin::Loop,
                                                  gkf->observations[oi].sigma_px,
                                                  curr_kf->observations[hit].sigma_px);
                            break;
                        }
                    }
                }
                map_.updateCovisibility(seed.curr_kf_id);
                map_.updateCovisibility(seed.cand_kf_id);
                seam_kfs.insert(seed.curr_kf_id);
                seam_kfs.insert(seed.cand_kf_id);
                for (const uint32_t nb : curr_kf->topCovisibles(10))
                    seam_kfs.insert(nb);
                for (const uint32_t nb : cand_kf->topCovisibles(10))
                    seam_kfs.insert(nb);

                LoopReceipt receipt;
                receipt.closure_serial = next_loop_serial_++;
                receipt.applied = true;
                receipt.current_keyframe_id = seed.curr_kf_id;
                receipt.candidate_keyframe_id = seed.cand_kf_id;
                receipt.current_timestamp = curr_kf->timestamp;
                receipt.candidate_timestamp = cand_kf->timestamp;
                receipt.raw_matches = seed.raw_matches;
                receipt.optimized_inliers = seed.opt_inliers;
                receipt.final_projection_matches = seed.opt_inliers;
                receipt.candidate_to_current_scale = seed.S_curr_from_cand.s;
                for (int r = 0; r < 3; ++r) {
                    receipt.candidate_to_current_translation[r] = seed.S_curr_from_cand.t[r];
                    for (int c = 0; c < 3; ++c)
                        receipt.candidate_to_current_rotation[r * 3 + c] = seed.S_curr_from_cand.R(r, c);
                }
                new_receipts.push_back(receipt);
                ++applied_count;
                min_seed_inliers = std::min(min_seed_inliers, seed.opt_inliers);
                max_seed_inliers = std::max(max_seed_inliers, seed.opt_inliers);
                min_seed_scale = std::min(min_seed_scale, seed.S_curr_from_cand.s);
                max_seed_scale = std::max(max_seed_scale, seed.S_curr_from_cand.s);
                LOG_DEBUG("Joint pre-BA loop seed applied: kf {} <-> kf {} (anchor={}, scale={:.3f}, inliers={})",
                          seed.curr_kf_id, seed.cand_kf_id, effective_anchor,
                          seed.S_curr_from_cand.s, seed.opt_inliers);
            }
            if (applied_count > 0) {
                const std::string seed_summary =
                    applied_count == 1
                        ? std::format("Joint pre-BA loop seeds applied: 1 pair (anchor={}, inliers={}, scale={:.3f})",
                                      effective_anchor, min_seed_inliers, min_seed_scale)
                        : std::format("Joint pre-BA loop seeds applied: {} pairs (anchor={}, inliers={}..{}, scale={:.3f}..{:.3f})",
                                      applied_count, effective_anchor, min_seed_inliers, max_seed_inliers,
                                      min_seed_scale, max_seed_scale);
                if (config_.quiet_logs)
                    LOG_DEBUG("{}", seed_summary);
                else
                    LOG_INFO("{}", seed_summary);
            }

            constexpr double kDeferredSeamGrossOutlierSq = 20.0 * 20.0;
            for (const uint32_t skid : seam_kfs) {
                const auto skf = map_.getKeyframe(skid);
                if (!skf || skf->erased)
                    continue;
                for (size_t oi = 0; oi < skf->landmark_ids.size(); ++oi) {
                    const uint32_t lm_id = skf->landmark_ids[oi];
                    if (lm_id == 0)
                        continue;
                    const auto lm = map_.getLandmark(lm_id);
                    if (!lm)
                        continue;
                    Eigen::Vector2d uv;
                    const auto& obs = skf->observations[oi];
                    const unsigned s = camera_.effectiveSensor(obs.sensor, skf->mono_camera_index);
                    if (!camera_.projectRig(s, skf->pose_cw * lm->position, uv, true) ||
                        (uv - obs.pixel).squaredNorm() > kDeferredSeamGrossOutlierSq) {
                        map_.removeObservation(skid, uint32_t(oi));
                        if (lm->observations.size() < 2)
                            map_.eraseLandmark(lm_id, 1);
                    }
                }
            }
            map_.bumpGeometryVersion();
            loop_closures_.fetch_add(applied_count, std::memory_order_relaxed);
        }
        if (!new_receipts.empty()) {
            std::lock_guard lock(receipt_mutex_);
            for (const auto& r : new_receipts)
                loop_receipts_.push_back(r);
        }
        return applied_count;
    }

    void SlamEngine::updateCameraModel(const CameraModel& camera) {
        pauseWorkers();
        {
            std::lock_guard lock(map_.mutex);
            camera_ = camera;
            initEligibleStereoPairs();
            submap_initializer_ = Initializer(camera_);
            for (const uint32_t id : map_.keyframe_order) {
                auto kf = map_.getKeyframe(id);
                if (!kf || kf->erased)
                    continue;
                for (auto& obs : kf->observations) {
                    const unsigned s = camera_.effectiveSensor(obs.sensor, kf->mono_camera_index);
                    const auto b = camera_.unprojectSensor(s, obs.pixel);
                    if (!b)
                        continue;
                    obs.bearing_sensor = *b;
                    obs.rig_origin = camera_.sensorOriginInRig(s);
                    obs.rig_dir = (camera_.R_sr(s).transpose() * (*b)).normalized();
                }
            }
            map_.publication_reset = true;
            map_.bumpGeometryVersion();
        }
        resumeWorkers();
    }

    size_t SlamEngine::enrichSpatialCovisibility(const bool allow_pnp_bridge,
                                                 std::vector<DeferredLoopSeed>* loop_seeds,
                                                 const double reproj_gate_px,
                                                 const bool wide_baseline,
                                                 std::vector<detail::LoopPoseVote>* pose_votes) {
        // Discover spatially nearby AND visually overlapping (PlaceDB) non-adjacent keyframe pairs,
        // run a single batched GPU SIFT match, fuse duplicate landmarks, extract verified cross-wing
        // loop seeds, and triangulate long-baseline multi-view constraints before Global BA.
        struct KfEntry {
            uint32_t id = 0;
            size_t order_idx = 0;
            SE3 pose_cw;
            Eigen::Vector3d center = Eigen::Vector3d::Zero();
            std::shared_ptr<Keyframe> kf;
        };
        std::vector<KfEntry> kfs;
        std::unordered_map<uint32_t, size_t> id_to_order;
        double median_depth = 3.0;
        std::vector<std::tuple<size_t, size_t, float>> placedb_pairs;
        {
            std::lock_guard lock(map_.mutex);
            kfs.reserve(map_.keyframe_order.size());
            id_to_order.reserve(map_.keyframe_order.size());
            std::vector<double> depths;
            for (const uint32_t id : map_.keyframe_order) {
                if (auto kf = map_.getKeyframe(id); kf && !kf->erased && !kf->observations.empty()) {
                    const size_t oidx = kfs.size();
                    id_to_order[id] = oidx;
                    kfs.push_back({id, oidx, kf->pose_cw, kf->pose_cw.center(), kf});
                    if (depths.size() < 4000) {
                        for (size_t i = 0; i < kf->landmark_ids.size() && depths.size() < 4000; i += 8) {
                            if (const uint32_t lm_id = kf->landmark_ids[i]; lm_id != 0) {
                                if (const auto lm = map_.getLandmark(lm_id)) {
                                    const double d = (kf->pose_cw * lm->position).norm();
                                    if (std::isfinite(d) && d > 1e-3)
                                        depths.push_back(d);
                                }
                            }
                        }
                    }
                }
            }
            if (!depths.empty())
                median_depth = std::max(0.25, medianOf(std::move(depths)));
            // Also gather pose-independent PlaceDB visual candidates so drifted/rotated sections
            // (which are far apart in current 3D map coordinates) can still be bridged before BA!
            if (allow_pnp_bridge && kfs.size() >= 40) {
                const size_t pstride = std::max<size_t>(1, kfs.size() / 320);
                std::unordered_set<uint64_t> seen_pairs;
                seen_pairs.reserve(2048);
                for (size_t i = 0; i < kfs.size(); i += pstride) {
                    const auto& ka = kfs[i];
                    if (ka.kf->place_sig.empty())
                        continue;
                    std::unordered_set<uint32_t> excl;
                    const size_t lo = i > 25 ? i - 25 : 0;
                    const size_t hi = std::min(kfs.size(), i + 26);
                    for (size_t t = lo; t < hi; ++t)
                        excl.insert(kfs[t].id);
                    const auto hits = map_.place_db.query(ka.kf->place_sig, 5, 0.14f, &excl);
                    auto add_placedb_hit = [&](const PlaceDatabase::Candidate& h, float score_boost) {
                        const auto it = id_to_order.find(h.keyframe_id);
                        if (it == id_to_order.end())
                            return;
                        const size_t j = it->second;
                        const size_t a = std::min(i, j), b = std::max(i, j);
                        if (b - a < 30)
                            return;
                        auto cov_it = kfs[a].kf->covisibility.find(kfs[b].id);
                        if (cov_it != kfs[a].kf->covisibility.end() && cov_it->second >= 35)
                            return;
                        const uint64_t key = (uint64_t(a) << 32) | uint64_t(b);
                        if (seen_pairs.insert(key).second)
                            placedb_pairs.emplace_back(a, b, h.score + score_boost);
                    };
                    if (ka.kf->has_neural_place_sig) {
                        const auto nhits = map_.place_db.queryNeural(ka.kf->neural_place_sig, 6, 0.56f, &excl);
                        for (const auto& h : nhits)
                            add_placedb_hit(h, 1.0f);
                    }
                    for (const auto& h : hits)
                        add_placedb_hit(h, 0.0f);
                }
            }
        }
        if (kfs.size() < 10 || stop_.stop_requested())
            return 0;

        std::vector<std::shared_ptr<Keyframe>> kf_ptrs;
        kf_ptrs.reserve(kfs.size());
        for (const auto& entry : kfs)
            kf_ptrs.push_back(entry.kf);
        const GpsSim3Fit gps_fit = fitGpsSim3(kf_ptrs);
        const GimbalWorldFit gimbal_fit = fitGimbalWorldRotation(kf_ptrs);

        // Score nearby non-adjacent pairs that are not yet strongly linked by covisibility.
        // Stratify cross-ring / long-gap pairs (j - i >= 30) ahead of near pairs so
        // multi-pass / multi-altitude trajectories get strong global loop leverage.
        struct PairCand {
            size_t a = 0;
            size_t b = 0;
            double dist = 0.0;
        };
        const bool is_rig_enrich = camera_.isRig();
        const bool mono_wide = !is_rig_enrich && wide_baseline;
        const double max_dist = (is_rig_enrich ? 3.5 : (mono_wide ? 3.0 : 1.35)) * median_depth;
        std::vector<PairCand> far_candidates;
        std::vector<PairCand> near_candidates;
        far_candidates.reserve(4096);
        near_candidates.reserve(4096);
        const size_t stride = std::max<size_t>(1, kfs.size() / (is_rig_enrich ? 640 : 320));
        for (size_t i = 0; i < kfs.size(); i += stride) {
            const auto& ka = kfs[i];
            for (size_t j = i + 8; j < kfs.size(); j += stride) {
                const auto& kb = kfs[j];
                double d_use = (ka.center - kb.center).norm();
                if (gps_fit.valid) {
                    const auto ea = framePositionEnu(ka.kf->motion, gps_fit.timeOffsetFor(ka.kf->clip_id, ka.kf->motion));
                    const auto eb = framePositionEnu(kb.kf->motion, gps_fit.timeOffsetFor(kb.kf->clip_id, kb.kf->motion));
                    if (ea && eb) {
                        const double d_gps = (*ea - *eb).norm() * gps_fit.scale;
                        if (std::isfinite(d_gps))
                            d_use = std::min(d_use, d_gps);
                    }
                }
                if (d_use > max_dist || d_use < 1e-4)
                    continue;
                // Skip pairs that already share >= 80 landmarks.
                auto cov_it = ka.kf->covisibility.find(kb.id);
                if (cov_it != ka.kf->covisibility.end() && cov_it->second >= 80)
                    continue;
                // For monocular cameras, require viewing directions within ~75 deg to avoid opposite-wall matches
                // while still allowing wide-baseline orbital / cross-bay pairs.
                if (!camera_.isRig()) {
                    const Eigen::Vector3d za = ka.pose_cw.R.row(2).transpose();
                    const Eigen::Vector3d zb = kb.pose_cw.R.row(2).transpose();
                    double cos_dir = za.dot(zb);
                    if (ka.kf->clip_id == kb.kf->clip_id &&
                        ka.kf->motion.attitude_is_gimbal && kb.kf->motion.attitude_is_gimbal &&
                        ka.kf->motion.world_from_camera_attitude && kb.kf->motion.world_from_camera_attitude) {
                        const double cos_gim = ka.kf->motion.world_from_camera_attitude->col(2).dot(
                            kb.kf->motion.world_from_camera_attitude->col(2));
                        // If gimbal is available and says viewing directions are >75 deg apart, reject opposite walls.
                        if (cos_gim < 0.25)
                            continue;
                        cos_dir = std::max(cos_dir, cos_gim);
                    }
                    if (cos_dir < (mono_wide ? 0.25 : 0.34))
                        continue;
                }
                const PairCand cand{i, j, d_use};
                const size_t far_gap = mono_wide ? 14 : 30;
                if (j - i >= far_gap || (mono_wide && d_use >= 0.45 * median_depth))
                    far_candidates.push_back(cand);
                else
                    near_candidates.push_back(cand);
            }
        }
        // Detect temporal/relocalization seams (adjacent keyframes along keyframe_order with
        // weak covisibility or large pose jumps) so drifted/rescaled trajectories that
        // relocalized back onto the map are bridged with a verified Sim(3) loop seed.
        std::vector<PairCand> seam_candidates;
        if (allow_pnp_bridge && kfs.size() >= 4) {
            std::vector<double> adj_steps;
            adj_steps.reserve(kfs.size());
            for (size_t i = 0; i + 1 < kfs.size(); ++i) {
                if (kfs[i].kf->clip_id != kfs[i + 1].kf->clip_id)
                    continue;
                const auto cov_it = kfs[i].kf->covisibility.find(kfs[i + 1].id);
                if (cov_it != kfs[i].kf->covisibility.end() && cov_it->second >= 20) {
                    const double d = (kfs[i].center - kfs[i + 1].center).norm();
                    if (std::isfinite(d) && d > 1e-5)
                        adj_steps.push_back(d);
                }
            }
            const double med_step = adj_steps.empty() ? (0.15 * median_depth) : medianOf(std::move(adj_steps));
            const double jump_thresh = std::max(3.0 * med_step, 0.5 * median_depth);
            for (size_t i = 0; i + 1 < kfs.size(); ++i) {
                if (kfs[i].kf->clip_id != kfs[i + 1].kf->clip_id)
                    continue;
                const auto cov_it = kfs[i].kf->covisibility.find(kfs[i + 1].id);
                const int shared = (cov_it != kfs[i].kf->covisibility.end()) ? cov_it->second : 0;
                const double d = (kfs[i].center - kfs[i + 1].center).norm();
                if (shared >= 20 && d <= jump_thresh)
                    continue;
                const size_t a_lo = (i >= 3) ? (i - 3) : 0;
                const size_t b_hi = std::min(kfs.size(), i + 5);
                for (size_t a = a_lo; a <= i; ++a) {
                    for (size_t b = i + 1; b < b_hi; ++b) {
                        const auto c2 = kfs[a].kf->covisibility.find(kfs[b].id);
                        if (c2 != kfs[a].kf->covisibility.end() && c2->second >= 35)
                            continue;
                        seam_candidates.push_back({a, b, double(b - a)});
                    }
                }
            }
        }
        if (far_candidates.empty() && near_candidates.empty() && placedb_pairs.empty() && seam_candidates.empty())
            return 0;
        auto by_dist = [](const PairCand& x, const PairCand& y) {
            if (x.dist != y.dist)
                return x.dist < y.dist;
            if (x.a != y.a)
                return x.a < y.a;
            return x.b < y.b;
        };
        std::sort(far_candidates.begin(), far_candidates.end(), by_dist);
        std::sort(near_candidates.begin(), near_candidates.end(), by_dist);
        std::sort(seam_candidates.begin(), seam_candidates.end(), by_dist);
        std::sort(placedb_pairs.begin(), placedb_pairs.end(), [](const auto& x, const auto& y) {
            if (std::get<2>(x) != std::get<2>(y))
                return std::get<2>(x) > std::get<2>(y);
            if (std::get<0>(x) != std::get<0>(y))
                return std::get<0>(x) < std::get<0>(y);
            return std::get<1>(x) < std::get<1>(y);
        });

        const size_t kMaxSpatialPairs =
            is_rig_enrich ? std::clamp<size_t>(kfs.size() * 12, 3600, 8400)
                          : (mono_wide ? std::clamp<size_t>(kfs.size() * 14, 2400, 6400) : 1200);
        const size_t kMaxPlaceDbPairs =
            is_rig_enrich ? std::clamp<size_t>(kfs.size() * 4, 1200, 2800)
                          : (mono_wide ? std::clamp<size_t>(kfs.size() * 3, 600, 1800) : 500);
        constexpr size_t kMaxSeamPairs = 160;
        const size_t kFarReservedPairs = (is_rig_enrich || mono_wide) ? (kMaxSpatialPairs * 3) / 4 : 750;
        std::vector<PairCand> candidates;
        candidates.reserve(kMaxSpatialPairs + kMaxPlaceDbPairs + kMaxSeamPairs);
        std::unordered_set<uint64_t> selected_pair_keys;
        selected_pair_keys.reserve(kMaxSpatialPairs + kMaxPlaceDbPairs + kMaxSeamPairs);
        if (!seam_candidates.empty()) {
            std::vector<uint8_t> seam_deg(kfs.size(), 0);
            size_t added_seam = 0;
            for (const auto& c : seam_candidates) {
                if (added_seam >= kMaxSeamPairs)
                    break;
                if (seam_deg[c.a] >= 6 || seam_deg[c.b] >= 6)
                    continue;
                const uint64_t key = (uint64_t(std::min(c.a, c.b)) << 32) | uint64_t(std::max(c.a, c.b));
                if (!selected_pair_keys.insert(key).second)
                    continue;
                candidates.push_back({c.a, c.b, (kfs[c.a].center - kfs[c.b].center).norm()});
                ++seam_deg[c.a];
                ++seam_deg[c.b];
                ++added_seam;
            }
        }
        const size_t base_seam_count = candidates.size();
        std::vector<uint8_t> kf_deg(kfs.size(), 0);

        auto select_from = [&](const std::vector<PairCand>& src, size_t limit, uint8_t max_deg) {
            for (const auto& c : src) {
                if (candidates.size() >= base_seam_count + limit)
                    break;
                if (kf_deg[c.a] >= max_deg || kf_deg[c.b] >= max_deg)
                    continue;
                const uint64_t key = (uint64_t(std::min(c.a, c.b)) << 32) | uint64_t(std::max(c.a, c.b));
                if (!selected_pair_keys.insert(key).second)
                    continue;
                candidates.push_back(c);
                ++kf_deg[c.a];
                ++kf_deg[c.b];
            }
        };
        const uint8_t far_deg_cap = (is_rig_enrich || mono_wide) ? 18 : 10;
        const uint8_t tot_deg_cap = (is_rig_enrich || mono_wide) ? 26 : 14;
        if (is_rig_enrich || mono_wide) {
            // Guarantee balanced cross-pass coverage across every keyframe before allowing
            // dense local clusters to consume the remaining far-pair budget.
            select_from(far_candidates, kFarReservedPairs, 8);
        }
        if (mono_wide && !far_candidates.empty()) {
            // Also guarantee wide-baseline parallax pairs (~0.85 * median_depth) per keyframe
            // so orbital/cross-bay arcs without exact loop revisits lock global curvature and focal length.
            std::vector<PairCand> wide_far = far_candidates;
            const double ideal_wide = 0.85 * median_depth;
            std::sort(wide_far.begin(), wide_far.end(), [ideal_wide](const PairCand& x, const PairCand& y) {
                const double sx = std::abs(x.dist - ideal_wide);
                const double sy = std::abs(y.dist - ideal_wide);
                if (sx != sy)
                    return sx < sy;
                if (x.a != y.a)
                    return x.a < y.a;
                return x.b < y.b;
            });
            select_from(wide_far, kFarReservedPairs, 14);
        }
        select_from(far_candidates, kFarReservedPairs, far_deg_cap);
        select_from(near_candidates, kMaxSpatialPairs, tot_deg_cap);
        if (candidates.size() < base_seam_count + kMaxSpatialPairs)
            select_from(far_candidates, kMaxSpatialPairs, tot_deg_cap);
        if (!placedb_pairs.empty()) {
            std::vector<uint8_t> pdb_deg(kfs.size(), 0);
            size_t added_pdb = 0;
            for (const auto& [a, b, score] : placedb_pairs) {
                (void)score;
                if (added_pdb >= kMaxPlaceDbPairs)
                    break;
                if (pdb_deg[a] >= 6 || pdb_deg[b] >= 6)
                    continue;
                const uint64_t key = (uint64_t(std::min(a, b)) << 32) | uint64_t(std::max(a, b));
                if (!selected_pair_keys.insert(key).second)
                    continue;
                candidates.push_back({a, b, (kfs[a].center - kfs[b].center).norm()});
                ++pdb_deg[a];
                ++pdb_deg[b];
                ++added_pdb;
            }
        }
        if (candidates.empty())
            return 0;

        // Deduplicate involved KFs and pack ONE batched GPU SIFT match.
        std::unordered_map<size_t, uint32_t> kf_to_item;
        std::vector<DescriptorBatchItem> items;
        std::vector<DescriptorBatchPair> pairs;
        items.reserve(candidates.size());
        pairs.reserve(candidates.size());
        for (const auto& c : candidates) {
            auto add_item = [&](size_t idx) -> uint32_t {
                auto [it, ins] = kf_to_item.emplace(idx, static_cast<uint32_t>(items.size()));
                if (ins) {
                    const auto& kf = *kfs[idx].kf;
                    items.push_back({kf.descriptors, static_cast<uint32_t>(kf.observations.size())});
                }
                return it->second;
            };
            pairs.push_back({add_item(c.a), add_item(c.b)});
        }

        SiftMatchConfig cfg;
        cfg.max_ratio = 0.84f;
        cfg.max_distance = 0.72f;
        cfg.cross_check = true;
        cfg.min_num_matches = 12;
        const auto batch = matchSiftGpuBatch(items, pairs, cfg);

        std::lock_guard lock(map_.mutex);
        double med_span = 0.0;
        if (loop_seeds != nullptr) {
            std::vector<double> span_dists;
            span_dists.reserve(map_.keyframes.size());
            for (const auto& [_, mkf] : map_.keyframes) {
                if (!mkf || mkf->erased || mkf->spanning_parent == 0)
                    continue;
                if (const auto mpf = map_.getKeyframe(mkf->spanning_parent)) {
                    const double sd = (mkf->pose_cw.center() - mpf->pose_cw.center()).norm();
                    if (std::isfinite(sd) && sd > 1e-6)
                        span_dists.push_back(sd);
                }
            }
            if (!span_dists.empty())
                med_span = medianOf(std::move(span_dists));
        }
        size_t enriched_links = 0;
        size_t pnp_bridged_pairs = 0;
        size_t pnp_seed_accepted = 0;
        size_t pnp_seed_rejected_reproj = 0;
        size_t pnp_seed_rejected_scale_mode = 0;
        size_t pnp_seed_min_inliers = std::numeric_limits<size_t>::max();
        size_t pnp_seed_max_inliers = 0;
        double pnp_seed_min_scale = std::numeric_limits<double>::infinity();
        double pnp_seed_max_scale = 0.0;
        std::unordered_set<uint32_t> touched_kfs;
        for (size_t ci = 0; ci < candidates.size(); ++ci) {
            const auto& matches = batch[ci];
            if (matches.size() < 12)
                continue;
            const auto kfa = map_.getKeyframe(kfs[candidates[ci].a].id);
            const auto kfb = map_.getKeyframe(kfs[candidates[ci].b].id);
            if (!kfa || !kfb || kfa->erased || kfb->erased)
                continue;

            // Verify that at least 8 matched pairs agree geometrically with current 3D poses
            // before accepting direct fusions or new triangulations from this spatial pair.
            const double merge_gate_sq = std::max(9.0, reproj_gate_px * reproj_gate_px);
            const double geo_gate_sq = std::max(16.0, (reproj_gate_px + 0.5) * (reproj_gate_px + 0.5));
            size_t geo_inliers = 0;
            for (const auto& [ia, ib] : matches) {
                const uint32_t lma = kfa->landmark_ids[ia];
                const uint32_t lmb = kfb->landmark_ids[ib];
                if (lma != 0) {
                    if (const auto lm = map_.getLandmark(lma)) {
                        const unsigned sb =
                            camera_.effectiveSensor(kfb->observations[ib].sensor, kfb->mono_camera_index);
                        Eigen::Vector2d uv;
                        if (camera_.projectRig(sb, kfb->pose_cw * lm->position, uv, true) &&
                            (uv - kfb->observations[ib].pixel).squaredNorm() <= geo_gate_sq)
                            ++geo_inliers;
                    }
                } else if (lmb != 0) {
                    if (const auto lm = map_.getLandmark(lmb)) {
                        const unsigned sa =
                            camera_.effectiveSensor(kfa->observations[ia].sensor, kfa->mono_camera_index);
                        Eigen::Vector2d uv;
                        if (camera_.projectRig(sa, kfa->pose_cw * lm->position, uv, true) &&
                            (uv - kfa->observations[ia].pixel).squaredNorm() <= geo_gate_sq)
                            ++geo_inliers;
                    }
                }
            }

            if (geo_inliers < 8) {
                if (!allow_pnp_bridge || matches.size() < 18)
                    continue;
                // Cross-ring / drifted loop bridge: verify geometrically via P3P RANSAC
                // with strict pose-consistency + spread gates to reject symmetric false matches.
                std::vector<PnpObservation> pnp_obs;
                std::vector<std::pair<int, int>> pnp_match_pairs;
                pnp_obs.reserve(matches.size());
                pnp_match_pairs.reserve(matches.size());
                for (const auto& [ia, ib] : matches) {
                    const uint32_t lma = kfa->landmark_ids[ia];
                    if (lma == 0)
                        continue;
                    if (const auto lm = map_.getLandmark(lma)) {
                        const auto& ob = kfb->observations[ib];
                        const unsigned sb = camera_.effectiveSensor(ob.sensor, kfb->mono_camera_index);
                        pnp_obs.push_back({lm->position, ob.rig_dir, ob.pixel, sb, int(ib)});
                        pnp_match_pairs.emplace_back(ia, ib);
                    }
                }
                if (pnp_obs.size() < 18)
                    continue;
                const auto pnp = solvePnpRansac(
                    camera_, pnp_obs, 4.5, 160,
                    0x53504154ULL ^ (uint64_t(kfa->id) << 16) ^ uint64_t(kfb->id));
                if (!pnp.success || pnp.inlier_count < 18)
                    continue;
                double rot_diff_deg =
                    logSO3(pnp.pose_cw.R * kfb->pose_cw.R.transpose()).norm() * kRadToDeg;
                const double raw_rot_diff_deg = rot_diff_deg;
                if (gimbal_fit.valid && kfb->motion.attitude_is_gimbal && kfb->motion.world_from_camera_attitude) {
                    const Eigen::Matrix3d R_gim = gimbal_fit.priorRcw(*kfb->motion.world_from_camera_attitude);
                    const double rot_gim_deg = logSO3(pnp.pose_cw.R * R_gim.transpose()).norm() * kRadToDeg;
                    if (rot_gim_deg > 30.0)
                        continue;
                    rot_diff_deg = std::min(rot_diff_deg, rot_gim_deg);
                }
                double center_diff = (pnp.pose_cw.center() - kfb->pose_cw.center()).norm();
                const double raw_center_diff = center_diff;
                if (gps_fit.valid) {
                    if (const auto eb = framePositionEnu(kfb->motion, gps_fit.timeOffsetFor(kfb->clip_id, kfb->motion))) {
                        const double c_gps = (pnp.pose_cw.center() - gps_fit.mapCenter(*eb)).norm();
                        center_diff = std::min(center_diff, c_gps);
                    }
                }
                double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0;
                Eigen::Vector3d pnp_bearing_sum = Eigen::Vector3d::Zero();
                size_t pnp_bearing_cnt = 0;
                size_t cnt = 0;
                for (size_t m = 0; m < pnp_obs.size(); ++m) {
                    if (!pnp.inliers[m])
                        continue;
                    const double px = pnp_obs[m].pixel.x();
                    const double py = pnp_obs[m].pixel.y();
                    sx += px;
                    sy += py;
                    sxx += px * px;
                    syy += py * py;
                    if (camera_.isRig()) {
                        const Eigen::Vector3d p_rig = pnp.pose_cw * pnp_obs[m].world;
                        const double pn = p_rig.norm();
                        if (std::isfinite(pn) && pn > 1e-4) {
                            pnp_bearing_sum += p_rig / pn;
                            ++pnp_bearing_cnt;
                        }
                    }
                    ++cnt;
                }
                if (cnt < 18)
                    continue;
                const double pnp_rbar =
                    (pnp_bearing_cnt > 0) ? (pnp_bearing_sum.norm() / double(pnp_bearing_cnt)) : 0.0;
                const double mx = sx / double(cnt);
                const double my = sy / double(cnt);
                const double spread = std::sqrt(std::max(0.0, sxx / double(cnt) - mx * mx)) +
                                      std::sqrt(std::max(0.0, syy / double(cnt) - my * my));
                const double enrich_res_scale =
                    spreadScale(camera_, camera_.primarySensor(kfb->mono_camera_index));
                if (spread < 120.0 * enrich_res_scale)
                    continue;

                if (pose_votes != nullptr && !camera_.isRig() && cnt >= 40 && spread >= 160.0 * enrich_res_scale &&
                    kfa->clip_id == kfb->clip_id && candidates[ci].b >= candidates[ci].a + 10) {
                    detail::LoopPoseVote vote;
                    vote.kf_id = kfb->id;
                    vote.ref_kf_id = kfa->id;
                    vote.pose_cw = pnp.pose_cw;
                    vote.inliers = uint32_t(cnt);
                    vote.links.reserve(cnt);
                    std::vector<double> log_ratios;
                    for (size_t m = 0; m < pnp_obs.size(); ++m) {
                        if (!pnp.inliers[m])
                            continue;
                        const auto [ia, ib] = pnp_match_pairs[m];
                        vote.links.emplace_back(uint32_t(ib), kfa->landmark_ids[ia]);
                        const uint32_t own = kfb->landmark_ids[ib];
                        const auto lm = own != 0 ? map_.getLandmark(own) : nullptr;
                        if (!lm)
                            continue;
                        const double own_range = (kfb->pose_cw * lm->position).norm();
                        const double ref_range = (pnp.pose_cw * pnp_obs[m].world).norm();
                        if (std::isfinite(own_range) && own_range > 1e-6 && ref_range > 1e-6)
                            log_ratios.push_back(std::log(own_range / ref_range));
                    }
                    if (log_ratios.size() >= 5) {
                        const double center = medianOf(log_ratios);
                        const auto agreeing = std::count_if(log_ratios.begin(), log_ratios.end(), [&](const double r) {
                            return std::abs(r - center) <= std::log(1.25);
                        });
                        vote.scale_lost = size_t(agreeing) * 5 < log_ratios.size() * 2;
                    }
                    pose_votes->push_back(std::move(vote));
                }

                // If P3P found a significant pose/scale disagreement on a non-local loop pair or
                // detected temporal/relocalization seam, verify a bidirectional Sim3 (or tightly-scaled
                // P3P) loop seed to snap drifted loops via Sim3 pose graph before Global BA!
                // Even a 3-5 deg / 8-15% drift creates 30-90 px cross-loop residuals that cause
                // double-sheeted geometry unless closed cleanly by Sim3 or kept through Huber BA.
                const bool is_seam_cand = ci < base_seam_count;
                const bool large_disagreement = rot_diff_deg > 2.5 || center_diff > 0.08 * median_depth;
                const bool severe_disagreement = rot_diff_deg > 8.5 || center_diff > 0.25 * median_depth;
                const bool metric_endpoints = areEndpointsTrustedMetricLocked(kfb->id, kfa->id);
                const bool rigid_endpoints = areEndpointsRigidScaleLockedLocked(kfb->id, kfa->id);
                // On 360-degree rigs, repetitive symmetric architecture often yields high-inlier
                // matches confined to a single narrow 3D viewing cone (rbar > 0.88) with a large
                // rotational/translational warp. dS is expressed in kfb's frame (so dS.t includes
                // lever-arm rotation error for nearby spatial pairs). Scale drift alone is NOT
                // rejected here so concentric free-scale rigs can still close scale-drifted loops.
                auto rig_narrow_cone_reject = [&](const Sim3& S_ba, double rbar) -> bool {
                    if (!camera_.isRig() || !(rbar > kRigNarrowConeRbar))
                        return false;
                    const SE3 T_rel = kfb->pose_cw * kfa->pose_cw.inverse();
                    const Sim3 dS = S_ba * Sim3{1.0, T_rel.R, T_rel.t}.inverse();
                    const double warp_rot_deg = Eigen::AngleAxisd(dS.R).angle() * kRadToDeg;
                    const double warp_trans_ratio = dS.t.norm() / std::max(1e-3, median_depth);
                    if (warp_rot_deg > kRigNarrowConeRotDeg || warp_trans_ratio > kRigNarrowConeTransRatio) {
                        LOG_INFO("Deferred loop seed rejected (narrow 3D bearing cone rbar={:.3f}, "
                                 "rot={:.1f}deg, trans_ratio={:.2f}, s={:.3f}): kf {} <-> kf {}",
                                 rbar, warp_rot_deg, warp_trans_ratio, S_ba.s, kfb->id, kfa->id);
                        return true;
                    }
                    return false;
                };
                if (large_disagreement && loop_seeds != nullptr &&
                    (is_seam_cand || candidates[ci].b >= candidates[ci].a + 10) &&
                    cnt >= 22 && spread >= 130.0 * enrich_res_scale) {
                    const auto span_info = analyzeSpanningPath(map_, kfa->id, kfb->id);
                    const auto scale_plausible_for_chain = [&](const double s_cand) -> bool {
                        if (!std::isfinite(s_cand) || s_cand <= 0.0)
                            return false;
                        if (span_info.connected && span_info.same_clip && span_info.seams == 0 && span_info.hops > 0) {
                            // An unbroken tracked odometry chain of H hops cannot physically
                            // accumulate extreme Sim(3) scale drift in just a handful of keyframes.
                            const double max_chain_log_s =
                                camera_.isRig()
                                    ? std::min(std::log(3.0), std::log(1.18) + 0.005 * double(span_info.hops))
                                    : (std::log(1.35) + 0.08 * double(span_info.hops));
                            if (std::abs(std::log(s_cand)) > max_chain_log_s)
                                return false;
                        }
                        return true;
                    };
                    const auto odometry_plausible_for_chain = [&](const Sim3& S_ba) -> bool {
                        if (!scale_plausible_for_chain(S_ba.s))
                            return false;
                        if (!(span_info.same_clip && span_info.connected && span_info.seams == 0 && span_info.hops > 0))
                            return true;
                        const SE3 T_rel = kfb->pose_cw * kfa->pose_cw.inverse();
                        const Sim3 dS = S_ba * Sim3{1.0, T_rel.R, T_rel.t}.inverse();
                        const double warp_rot_deg = Eigen::AngleAxisd(dS.R).angle() * kRadToDeg;
                        const Sim3 S_b_pred_cw = S_ba * Sim3{1.0, kfa->pose_cw.R, kfa->pose_cw.t};
                        const Eigen::Vector3d c_pred =
                            -(S_b_pred_cw.R.transpose() * (S_b_pred_cw.t / S_b_pred_cw.s));
                        const double d_center = (c_pred - kfb->pose_cw.center()).norm();
                        const double max_rot_deg =
                            camera_.isRig()
                                ? std::min(60.0, 12.0 + 0.30 * double(span_info.hops))
                                : std::min(75.0, 18.0 + 0.45 * double(span_info.hops));
                        const double arc_frac =
                            camera_.isRig()
                                ? 0.28
                                : std::min(0.85, 0.50 + 0.0025 * double(span_info.hops));
                        const double max_center =
                            camera_.isRig()
                                ? std::max(arc_frac * span_info.arc_len + 2.5 * med_span, 3.0 * med_span)
                                : std::max(arc_frac * span_info.arc_len + 4.0 * med_span, 4.0 * med_span);
                        if (warp_rot_deg > max_rot_deg || (med_span > 1e-4 && d_center > max_center)) {
                            LOG_INFO("Deferred loop seed rejected by unbroken odometry gate: kf {} <-> kf {} "
                                     "(hops={}, arc={:.2f}, d_center={:.2f} vs {:.2f}, rot={:.1f} vs {:.1f}deg, s={:.3f})",
                                     kfb->id, kfa->id, span_info.hops, span_info.arc_len,
                                     d_center, max_center, warp_rot_deg, max_rot_deg, S_ba.s);
                            return false;
                        }
                        return true;
                    };
                    std::vector<Sim3Observation> sim3_obs;
                    sim3_obs.reserve(matches.size());
                    for (const auto& [ia, ib] : matches) {
                        const uint32_t lma = kfa->landmark_ids[ia];
                        const uint32_t lmb = kfb->landmark_ids[ib];
                        if (lma == 0 || lmb == 0)
                            continue;
                        const auto pa = map_.getLandmark(lma);
                        const auto pb = map_.getLandmark(lmb);
                        if (!pa || !pb)
                            continue;
                        const unsigned sa =
                            camera_.effectiveSensor(kfa->observations[ia].sensor, kfa->mono_camera_index);
                        const unsigned sb =
                            camera_.effectiveSensor(kfb->observations[ib].sensor, kfb->mono_camera_index);
                        sim3_obs.push_back({pb->position, pa->position,
                                            kfb->observations[ib].pixel, kfa->observations[ia].pixel,
                                            sb, sa});
                    }
                    bool seed_ok = false;
                    bool narrow_cone_rejected = false;
                    Sim3 S_b_from_a;
                    size_t seed_inliers = 0;
                    if (sim3_obs.size() >= 18) {
                        bool opt_fix_scale = rigid_endpoints;
                        auto ransac = solveSim3Ransac(
                            camera_, kfb->pose_cw, kfa->pose_cw, sim3_obs, opt_fix_scale, 4.5, 260,
                            0x454E5243ULL ^ (uint64_t(kfb->id) << 16) ^ uint64_t(kfa->id));
                        if (ransac.success && ransac.inlier_count >= 16) {
                            if (!opt_fix_scale && metric_endpoints &&
                                std::abs(std::log(std::max(1e-6, ransac.S_a_from_b.s))) <= std::log(1.06)) {
                                auto rigid_ransac = solveSim3Ransac(
                                    camera_, kfb->pose_cw, kfa->pose_cw, sim3_obs, true, 4.5, 180,
                                    0x454E5243ULL ^ (uint64_t(kfb->id) << 16) ^ uint64_t(kfa->id));
                                if (rigid_ransac.success && rigid_ransac.inlier_count >= 16) {
                                    ransac = std::move(rigid_ransac);
                                    opt_fix_scale = true;
                                }
                            }
                            S_b_from_a = ransac.S_a_from_b;
                            seed_inliers = optimizeSim3Bidirectional(
                                camera_, kfb->pose_cw, kfa->pose_cw, S_b_from_a, sim3_obs, ransac.inliers,
                                opt_fix_scale, 3.5, 15);
                            const double max_s = camera_.isRig() ? 8.0 : 40.0;
                            const double min_s = 1.0 / max_s;
                            const bool extreme_mono_scale =
                                !camera_.isRig() && (S_b_from_a.s < 0.125 || S_b_from_a.s > 8.0);
                            const size_t min_seed_inliers = extreme_mono_scale ? 28 : 18;
                            if (seed_inliers >= min_seed_inliers && std::isfinite(S_b_from_a.s) &&
                                S_b_from_a.s >= min_s && S_b_from_a.s <= max_s &&
                                scale_plausible_for_chain(S_b_from_a.s)) {
                                const bool wide_scale = std::abs(std::log(S_b_from_a.s)) > std::log(1.55);
                                const Sim3 S_a_from_b = S_b_from_a.inverse();
                                std::vector<double> errs_b, errs_a;
                                Eigen::Vector3d sim3_bearing_sum = Eigen::Vector3d::Zero();
                                size_t sim3_bearing_cnt = 0;
                                for (size_t oi = 0; oi < sim3_obs.size(); ++oi) {
                                    Eigen::Vector2d uvb;
                                    const Eigen::Vector3d p_a = kfa->pose_cw * sim3_obs[oi].point_b;
                                    const Eigen::Vector3d p_b_pred = S_b_from_a * p_a;
                                    if (camera_.projectRig(sim3_obs[oi].sensor_a, p_b_pred, uvb, true)) {
                                        const double e = (uvb - sim3_obs[oi].pixel_a).norm();
                                        if (e <= 4.0) {
                                            errs_b.push_back(e);
                                            if (camera_.isRig()) {
                                                const double pn = p_b_pred.norm();
                                                if (std::isfinite(pn) && pn > 1e-4) {
                                                    sim3_bearing_sum += p_b_pred / pn;
                                                    ++sim3_bearing_cnt;
                                                }
                                            }
                                        }
                                    }
                                    Eigen::Vector2d uva;
                                    const Eigen::Vector3d p_b = kfb->pose_cw * sim3_obs[oi].point_a;
                                    if (camera_.projectRig(sim3_obs[oi].sensor_b, S_a_from_b * p_b, uva, true)) {
                                        const double e = (uva - sim3_obs[oi].pixel_b).norm();
                                        if (e <= 4.0)
                                            errs_a.push_back(e);
                                    }
                                }
                                const size_t req_eb = extreme_mono_scale ? 26 : 16;
                                const size_t req_ea = extreme_mono_scale ? 24 : 15;
                                const double max_med = extreme_mono_scale ? 2.0 : (wide_scale ? 2.2 : 2.5);
                                if (errs_b.size() >= req_eb && errs_a.size() >= req_ea) {
                                    std::nth_element(errs_b.begin(), errs_b.begin() + errs_b.size() / 2, errs_b.end());
                                    std::nth_element(errs_a.begin(), errs_a.begin() + errs_a.size() / 2, errs_a.end());
                                    if (errs_b[errs_b.size() / 2] <= max_med &&
                                        errs_a[errs_a.size() / 2] <= max_med) {
                                        const double sim3_rbar =
                                            (sim3_bearing_cnt > 0)
                                                ? (sim3_bearing_sum.norm() / double(sim3_bearing_cnt))
                                                : 0.0;
                                        if (rig_narrow_cone_reject(S_b_from_a, sim3_rbar))
                                            narrow_cone_rejected = true;
                                        else if (odometry_plausible_for_chain(S_b_from_a))
                                            seed_ok = true;
                                    }
                                }
                            } else if (seed_inliers >= 20) {
                                LOG_INFO("Deferred loop seed rejected by scale/inliers: kf {} <-> kf {} (inliers={}, s={:.3f})",
                                         kfb->id, kfa->id, seed_inliers, S_b_from_a.s);
                            }
                        } else if (opt_fix_scale && sim3_obs.size() >= 24) {
                            const auto diag = solveSim3Ransac(
                                camera_, kfb->pose_cw, kfa->pose_cw, sim3_obs, false, 4.5, 150,
                                0x454E5243ULL ^ (uint64_t(kfb->id) << 16) ^ uint64_t(kfa->id));
                            if (diag.success && diag.inlier_count >= 16 &&
                                std::abs(std::log(std::max(1e-6, diag.S_a_from_b.s))) > std::log(1.06)) {
                                LOG_WARN("Deferred metric loop quarantined (free-scale s={:.3f}, inliers={} "
                                         "failed rigid SE(3) verification): kf {} <-> kf {}",
                                         diag.S_a_from_b.s, diag.inlier_count, kfb->id, kfa->id);
                            }
                        }
                    }
                    if (!seed_ok && !narrow_cone_rejected && cnt >= 26 && spread >= 145.0 * enrich_res_scale) {
                        // Estimate actual relative scale s_ba = depth_in_kfb / depth_in_pnp
                        // instead of hardcoding s = 1.0 (which tears drifted monocular loops).
                        std::vector<double> point_scales;
                        point_scales.reserve(cnt);
                        for (size_t m = 0; m < pnp_obs.size(); ++m) {
                            if (!pnp.inliers[m])
                                continue;
                            const Eigen::Vector3d p_pnp = pnp.pose_cw * pnp_obs[m].world;
                            const auto [ia, ib] = pnp_match_pairs[m];
                            const uint32_t lmb = kfb->landmark_ids[ib];
                            if (lmb == 0)
                                continue;
                            if (const auto pb = map_.getLandmark(lmb)) {
                                const double db = (kfb->pose_cw * pb->position).norm();
                                const double da = p_pnp.norm();
                                if (std::isfinite(db) && std::isfinite(da) && db > 1e-3 && da > 1e-3)
                                    point_scales.push_back(db / da);
                            }
                        }
                        double s_est = 0.0;
                        size_t mode_cnt = 0;
                        size_t scale_total = 0;
                        if (point_scales.size() >= 6) {
                            std::vector<double> log_scales;
                            log_scales.reserve(point_scales.size());
                            for (const double sv : point_scales) {
                                if (sv > 1e-4 && std::isfinite(sv))
                                    log_scales.push_back(std::log(sv));
                            }
                            std::sort(log_scales.begin(), log_scales.end());
                            scale_total = log_scales.size();
                            // Find the tightest consensus mode in log-scale (width <= log(1.50))
                            // so poorly triangulated 2-view depth outliers or smoothly ramping
                            // scale-drift segments do not spoil a rock-solid P3P loop seed.
                            const double max_band = std::log(1.50);
                            size_t best_l = 0, best_cnt = 0;
                            size_t r = 0;
                            for (size_t l = 0; l < log_scales.size(); ++l) {
                                while (r < log_scales.size() && log_scales[r] - log_scales[l] <= max_band)
                                    ++r;
                                if (r - l > best_cnt) {
                                    best_cnt = r - l;
                                    best_l = l;
                                }
                            }
                            const size_t min_mode = std::max<size_t>(5, (log_scales.size() * 40 + 99) / 100);
                            if (best_cnt >= min_mode ||
                                (cnt >= 40 && best_cnt >= 8 && best_cnt * 100 >= log_scales.size() * 35)) {
                                s_est = std::exp(log_scales[best_l + best_cnt / 2]);
                                mode_cnt = best_cnt;
                            }
                        }
                        const double max_pnp_s = (!camera_.isRig() && cnt >= 30 && point_scales.size() >= 10) ? 50.0 : 4.0;
                        const double min_pnp_s = 1.0 / max_pnp_s;
                        const bool extreme_pnp_s =
                            std::isfinite(s_est) && s_est > 0.0 && (s_est < 0.25 || s_est > 4.0);
                        const size_t req_extreme_mode = std::min<size_t>(10, std::max<size_t>(5, (scale_total * 55) / 100));
                        const bool mode_ok =
                            !extreme_pnp_s || (mode_cnt >= req_extreme_mode && mode_cnt * 100 >= scale_total * 45);
                        const bool metric_pnp_scale_ok =
                            !rigid_endpoints ||
                            (std::isfinite(s_est) && s_est > 0.0 &&
                             std::abs(std::log(s_est)) <= std::log(1.15));
                        if (std::isfinite(s_est) && s_est >= min_pnp_s && s_est <= max_pnp_s &&
                            mode_ok && metric_pnp_scale_ok && scale_plausible_for_chain(s_est)) {
                            const bool pnp_use_rigid =
                                rigid_endpoints ||
                                (metric_endpoints && std::abs(std::log(s_est)) <= std::log(1.06));
                            const SE3 T_ba = pnp.pose_cw * kfa->pose_cw.inverse();
                            const Sim3 raw_S = pnp_use_rigid ? Sim3{1.0, T_ba.R, T_ba.t}
                                                             : Sim3{s_est, T_ba.R, s_est * T_ba.t};
                            // Optionally refine the raw 3-point P3P + median-depth Sim(3) seed jointly
                            // against bidirectional pixel reprojections so mild scale/pose bias does not
                            // cause true loops to fail rev_errs. Kept only if it passes the full
                            // bidirectional gate (falling back to raw_S otherwise so optimizing on the
                            // dual-landmark subset can never degrade fwd_errs on P3P-only landmarks).
                            std::optional<Sim3> refined_cand;
                            {
                                std::vector<Sim3Observation> pnp_sim3_obs;
                                pnp_sim3_obs.reserve(point_scales.size());
                                for (size_t m = 0; m < pnp_obs.size(); ++m) {
                                    if (!pnp.inliers[m])
                                        continue;
                                    const auto [ia, ib] = pnp_match_pairs[m];
                                    if (ia >= kfa->observations.size() || ib >= kfb->landmark_ids.size())
                                        continue;
                                    const uint32_t lmb = kfb->landmark_ids[ib];
                                    if (lmb == 0)
                                        continue;
                                    const auto pb = map_.getLandmark(lmb);
                                    if (!pb)
                                        continue;
                                    const double db = (kfb->pose_cw * pb->position).norm();
                                    const double da = (pnp.pose_cw * pnp_obs[m].world).norm();
                                    if (!std::isfinite(db) || !std::isfinite(da) || db <= 1e-3 || da <= 1e-3)
                                        continue;
                                    const double ratio = (db / da) / s_est;
                                    if (ratio < 1.0 / 1.50 || ratio > 1.50)
                                        continue;
                                    const unsigned sa =
                                        camera_.effectiveSensor(kfa->observations[ia].sensor, kfa->mono_camera_index);
                                    const unsigned sb = pnp_obs[m].sensor;
                                    pnp_sim3_obs.push_back({pb->position, pnp_obs[m].world,
                                                            pnp_obs[m].pixel, kfa->observations[ia].pixel,
                                                            sb, sa});
                                }
                                if (pnp_sim3_obs.size() >= 8) {
                                    std::vector<uint8_t> pnp_sim3_inl(pnp_sim3_obs.size(), 1);
                                    Sim3 refined_S = raw_S;
                                    const bool pnp_fix_scale = pnp_use_rigid;
                                    const size_t ref_inl = optimizeSim3Bidirectional(
                                        camera_, kfb->pose_cw, kfa->pose_cw, refined_S, pnp_sim3_obs, pnp_sim3_inl,
                                        pnp_fix_scale, 4.5, 12);
                                    const bool refined_extreme =
                                        refined_S.s < 0.25 || refined_S.s > 4.0;
                                    const bool refined_mode_ok =
                                        !refined_extreme ||
                                        (mode_cnt >= req_extreme_mode && mode_cnt * 100 >= scale_total * 45);
                                    const double refined_rot_delta_deg =
                                        Eigen::AngleAxisd(refined_S.R * raw_S.R.transpose()).angle() * kRadToDeg;
                                    if (ref_inl >= 8 && refined_S.finite() &&
                                        refined_S.s >= min_pnp_s && refined_S.s <= max_pnp_s &&
                                        refined_S.s >= s_est / 1.50 && refined_S.s <= s_est * 1.50 &&
                                        std::isfinite(refined_rot_delta_deg) && refined_rot_delta_deg <= 6.0 &&
                                        refined_mode_ok && scale_plausible_for_chain(refined_S.s)) {
                                        refined_cand = refined_S;
                                    }
                                }
                            }
                            struct PnpSeedEval {
                                bool passed = false;
                                bool narrow_cone = false;
                                size_t fwd_cnt = 0, req_fwd = 0;
                                size_t rev_cnt = 0, req_rev = 0;
                            };
                            auto eval_pnp_seed = [&](const Sim3& cand_S, bool use_sim3_fwd) -> PnpSeedEval {
                                PnpSeedEval ev;
                                // Keep extreme-scale thresholds active whenever either the raw estimate
                                // or the refined scale lies outside [0.25, 4.0] so refinement never loosens gating.
                                const bool extreme_cand_s =
                                    extreme_pnp_s ||
                                    (std::isfinite(cand_S.s) && cand_S.s > 0.0 && (cand_S.s < 0.25 || cand_S.s > 4.0));
                                const Sim3 cand_S_inv = cand_S.inverse();
                                std::vector<double> fwd_errs, rev_errs;
                                fwd_errs.reserve(cnt);
                                rev_errs.reserve(point_scales.size());
                                Eigen::Vector3d pnp_seed_bearing_sum = Eigen::Vector3d::Zero();
                                size_t pnp_seed_bearing_cnt = 0;
                                for (size_t m = 0; m < pnp_obs.size(); ++m) {
                                    if (!pnp.inliers[m])
                                        continue;
                                    const Eigen::Vector3d p_fwd =
                                        use_sim3_fwd ? (cand_S * (kfa->pose_cw * pnp_obs[m].world))
                                                     : (pnp.pose_cw * pnp_obs[m].world);
                                    Eigen::Vector2d uvb;
                                    if (camera_.projectRig(pnp_obs[m].sensor, p_fwd, uvb, true)) {
                                        const double ef = (uvb - pnp_obs[m].pixel).norm();
                                        if (ef <= 4.5) {
                                            fwd_errs.push_back(ef);
                                            if (camera_.isRig()) {
                                                const double pn = p_fwd.norm();
                                                if (std::isfinite(pn) && pn > 1e-4) {
                                                    pnp_seed_bearing_sum += p_fwd / pn;
                                                    ++pnp_seed_bearing_cnt;
                                                }
                                            }
                                        }
                                    }
                                    const auto [ia, ib] = pnp_match_pairs[m];
                                    if (ia >= kfa->observations.size() || ib >= kfb->landmark_ids.size())
                                        continue;
                                    const uint32_t lmb = kfb->landmark_ids[ib];
                                    if (lmb == 0)
                                        continue;
                                    if (const auto pb = map_.getLandmark(lmb)) {
                                        const Eigen::Vector3d p_b = kfb->pose_cw * pb->position;
                                        const unsigned sa =
                                            camera_.effectiveSensor(kfa->observations[ia].sensor, kfa->mono_camera_index);
                                        Eigen::Vector2d uva;
                                        if (camera_.projectRig(sa, cand_S_inv * p_b, uva, true)) {
                                            const double er = (uva - kfa->observations[ia].pixel).norm();
                                            if (er <= 6.0)
                                                rev_errs.push_back(er);
                                        }
                                    }
                                }
                                ev.fwd_cnt = fwd_errs.size();
                                ev.rev_cnt = rev_errs.size();
                                ev.req_fwd = extreme_cand_s ? 26 : 22;
                                ev.req_rev = extreme_cand_s ? std::max<size_t>(8, mode_cnt / 2)
                                                            : std::max<size_t>(5, mode_cnt / 2);
                                const double max_fwd_med = extreme_cand_s ? 2.2 : 2.5;
                                const double max_rev_med = extreme_cand_s ? 3.5 : 4.0;
                                if (fwd_errs.size() >= ev.req_fwd && rev_errs.size() >= ev.req_rev) {
                                    std::nth_element(fwd_errs.begin(), fwd_errs.begin() + fwd_errs.size() / 2, fwd_errs.end());
                                    std::nth_element(rev_errs.begin(), rev_errs.begin() + rev_errs.size() / 2, rev_errs.end());
                                    if (fwd_errs[fwd_errs.size() / 2] <= max_fwd_med &&
                                        rev_errs[rev_errs.size() / 2] <= max_rev_med) {
                                        const double pnp_seed_rbar =
                                            (pnp_seed_bearing_cnt > 0)
                                                ? (pnp_seed_bearing_sum.norm() / double(pnp_seed_bearing_cnt))
                                                : 0.0;
                                        if (rig_narrow_cone_reject(cand_S, pnp_seed_rbar)) {
                                            ev.narrow_cone = true;
                                        } else {
                                            ev.passed = true;
                                        }
                                    }
                                }
                                return ev;
                            };
                            Sim3 chosen_S = raw_S;
                            PnpSeedEval ev;
                            if (refined_cand) {
                                ev = eval_pnp_seed(*refined_cand, /*use_sim3_fwd=*/true);
                                if (ev.passed)
                                    chosen_S = *refined_cand;
                            }
                            if (!ev.passed) {
                                ev = eval_pnp_seed(raw_S, /*use_sim3_fwd=*/false);
                                chosen_S = raw_S;
                            }
                            if (ev.passed && odometry_plausible_for_chain(chosen_S)) {
                                S_b_from_a = chosen_S;
                                seed_inliers = cnt;
                                seed_ok = true;
                            } else if (ev.narrow_cone) {
                                narrow_cone_rejected = true;
                            } else if (cnt >= 35) {
                                ++pnp_seed_rejected_reproj;
                                LOG_DEBUG("P3P loop seed rejected by bidirectional reproj: kf {} <-> kf {} "
                                          "(cnt={}, s={:.3f}, mode={}/{}, fwd={}/{}, rev={}/{})",
                                          kfb->id, kfa->id, cnt, chosen_S.s, mode_cnt, scale_total,
                                          ev.fwd_cnt, ev.req_fwd, ev.rev_cnt, ev.req_rev);
                            }
                        } else if (cnt >= 35 && scale_total >= 6) {
                            ++pnp_seed_rejected_scale_mode;
                            LOG_DEBUG("P3P loop seed rejected by scale/mode/chain: kf {} <-> kf {} "
                                      "(cnt={}, s={:.3f}, mode={}/{}, mode_ok={}, chain_ok={})",
                                      kfb->id, kfa->id, cnt, s_est, mode_cnt, scale_total,
                                      mode_ok ? 1 : 0, scale_plausible_for_chain(s_est) ? 1 : 0);
                        }
                    }
                    if (seed_ok) {
                        ++pnp_seed_accepted;
                        pnp_seed_min_inliers = std::min(pnp_seed_min_inliers, seed_inliers);
                        pnp_seed_max_inliers = std::max(pnp_seed_max_inliers, seed_inliers);
                        pnp_seed_min_scale = std::min(pnp_seed_min_scale, S_b_from_a.s);
                        pnp_seed_max_scale = std::max(pnp_seed_max_scale, S_b_from_a.s);
                        loop_seeds->push_back({kfb->id, kfa->id, S_b_from_a,
                                               uint32_t(matches.size()), uint32_t(seed_inliers)});
                        continue;
                    }
                    if (severe_disagreement || narrow_cone_rejected)
                        continue;
                }
                if (rot_diff_deg > 25.0 || center_diff > 0.55 * median_depth)
                    continue;
                // Same narrow-cone symmetry guard for direct P3P fusion when the seed branch is
                // skipped (e.g., polish passes where loop_seeds == nullptr). Uses raw pose
                // disagreement (before gimbal/GPS prior damping) to match rig_narrow_cone_reject.
                if (camera_.isRig() && pnp_rbar > kRigNarrowConeRbar &&
                    (raw_rot_diff_deg > kRigNarrowConeRotDeg || raw_center_diff > kRigNarrowConeTransRatio * median_depth))
                    continue;

                size_t added_here = 0;
                for (size_t m = 0; m < pnp_obs.size(); ++m) {
                    if (!pnp.inliers[m])
                        continue;
                    const auto [ia, ib] = pnp_match_pairs[m];
                    const uint32_t lma = kfa->landmark_ids[ia];
                    const uint32_t lmb = kfb->landmark_ids[ib];
                    if (lma == 0)
                        continue;
                    const auto pa = map_.getLandmark(lma);
                    if (!pa)
                        continue;
                    const auto& ob = kfb->observations[ib];
                    const unsigned sb = camera_.effectiveSensor(ob.sensor, kfb->mono_camera_index);
                    Eigen::Vector2d uvb;
                    if (!camera_.projectRig(sb, pnp.pose_cw * pa->position, uvb, true) ||
                        (uvb - ob.pixel).squaredNorm() > 16.0)
                        continue;
                    if (lmb == 0) {
                        map_.addObservation(kfb->id, uint32_t(ib), lma);
                        map_.updateLandmarkGeometry(*pa);
                        ++added_here;
                    } else if (lma != lmb) {
                        const auto pb = map_.getLandmark(lmb);
                        if (pb) {
                            const auto& oa = kfa->observations[ia];
                            const unsigned sa = camera_.effectiveSensor(oa.sensor, kfa->mono_camera_index);
                            Eigen::Vector2d uva;
                            const bool ok_b = camera_.projectRig(sa, kfa->pose_cw * pb->position, uva, true) &&
                                              (uva - oa.pixel).squaredNorm() <= 2500.0;
                            if (ok_b) {
                                if (pa->observations.size() >= pb->observations.size())
                                    map_.replaceLandmark(lmb, lma);
                                else
                                    map_.replaceLandmark(lma, lmb);
                                ++added_here;
                            }
                        }
                    }
                }
                if (added_here > 0) {
                    touched_kfs.insert(kfa->id);
                    touched_kfs.insert(kfb->id);
                    enriched_links += added_here;
                    ++pnp_bridged_pairs;
                }
                continue;
            }

            for (const auto& [ia, ib] : matches) {
                const uint32_t lma = kfa->landmark_ids[ia];
                const uint32_t lmb = kfb->landmark_ids[ib];
                const auto& oa = kfa->observations[ia];
                const auto& ob = kfb->observations[ib];
                const unsigned sa = camera_.effectiveSensor(oa.sensor, kfa->mono_camera_index);
                const unsigned sb = camera_.effectiveSensor(ob.sensor, kfb->mono_camera_index);
                if (lma != 0 && lmb == 0) {
                    if (const auto lm = map_.getLandmark(lma)) {
                        Eigen::Vector2d uv;
                        if (camera_.projectRig(sb, kfb->pose_cw * lm->position, uv, true) &&
                            (uv - ob.pixel).squaredNorm() <= merge_gate_sq) {
                            map_.addObservation(kfb->id, uint32_t(ib), lma);
                            map_.updateLandmarkGeometry(*lm);
                            touched_kfs.insert(kfb->id);
                            ++enriched_links;
                        }
                    }
                } else if (lmb != 0 && lma == 0) {
                    if (const auto lm = map_.getLandmark(lmb)) {
                        Eigen::Vector2d uv;
                        if (camera_.projectRig(sa, kfa->pose_cw * lm->position, uv, true) &&
                            (uv - oa.pixel).squaredNorm() <= merge_gate_sq) {
                            map_.addObservation(kfa->id, uint32_t(ia), lmb);
                            map_.updateLandmarkGeometry(*lm);
                            touched_kfs.insert(kfa->id);
                            ++enriched_links;
                        }
                    }
                } else if (lma != 0 && lmb != 0 && lma != lmb) {
                    const auto pa = map_.getLandmark(lma);
                    const auto pb = map_.getLandmark(lmb);
                    if (pa && pb) {
                        Eigen::Vector2d uva, uvb;
                        const bool ok_a = camera_.projectRig(sb, kfb->pose_cw * pa->position, uvb, true) &&
                                          (uvb - ob.pixel).squaredNorm() <= merge_gate_sq;
                        const bool ok_b = camera_.projectRig(sa, kfa->pose_cw * pb->position, uva, true) &&
                                          (uva - oa.pixel).squaredNorm() <= merge_gate_sq;
                        if (ok_a && ok_b) {
                            if (pa->observations.size() >= pb->observations.size())
                                map_.replaceLandmark(lmb, lma);
                            else
                                map_.replaceLandmark(lma, lmb);
                            touched_kfs.insert(kfa->id);
                            touched_kfs.insert(kfb->id);
                            ++enriched_links;
                        }
                    }
                } else if (lma == 0 && lmb == 0) {
                    const auto tri = triangulateRigObservations(
                        kfa->pose_cw, oa.rig_origin, oa.rig_dir,
                        kfb->pose_cw, ob.rig_origin, ob.rig_dir);
                    if (!tri.valid)
                        continue;
                    const double parallax_deg = std::acos(std::clamp(tri.cos_parallax, -1.0, 1.0)) * kRadToDeg;
                    if (parallax_deg < 1.5 || parallax_deg > 160.0)
                        continue;
                    Eigen::Vector2d uva, uvb;
                    if (!camera_.projectRig(sa, kfa->pose_cw * tri.position, uva, true) ||
                        !camera_.projectRig(sb, kfb->pose_cw * tri.position, uvb, true))
                        continue;
                    if ((uva - oa.pixel).squaredNorm() > 6.25 || (uvb - ob.pixel).squaredNorm() > 6.25)
                        continue;
                    auto lm = map_.createLandmark(tri.position, kfa->id, oa.color);
                    map_.addObservation(kfa->id, uint32_t(ia), lm->id);
                    map_.addObservation(kfb->id, uint32_t(ib), lm->id);
                    map_.updateLandmarkGeometry(*lm);
                    touched_kfs.insert(kfa->id);
                    touched_kfs.insert(kfb->id);
                    ++enriched_links;
                }
            }
        }
        for (const uint32_t id : touched_kfs)
            map_.updateCovisibility(id);
        const size_t pnp_seed_rejected = pnp_seed_rejected_reproj + pnp_seed_rejected_scale_mode;
        if (pnp_seed_accepted > 0 || pnp_seed_rejected > 0) {
            std::string pnp_summary = std::format("P3P loop seeds: {} accepted", pnp_seed_accepted);
            if (pnp_seed_accepted == 1) {
                pnp_summary += std::format(" (inliers={}, scale={:.3f})",
                                           pnp_seed_min_inliers, pnp_seed_min_scale);
            } else if (pnp_seed_accepted > 1) {
                pnp_summary += std::format(" (inliers={}..{}, scale={:.3f}..{:.3f})",
                                           pnp_seed_min_inliers, pnp_seed_max_inliers,
                                           pnp_seed_min_scale, pnp_seed_max_scale);
            }
            if (pnp_seed_rejected > 0) {
                pnp_summary += std::format(", {} rejected (reproj={}, scale/mode={})",
                                           pnp_seed_rejected, pnp_seed_rejected_reproj, pnp_seed_rejected_scale_mode);
            }
            if (config_.quiet_logs)
                LOG_DEBUG("{}", pnp_summary);
            else
                LOG_INFO("{}", pnp_summary);
        }
        if (enriched_links > 0) {
            map_.bumpGeometryVersion();
            if (config_.quiet_logs) {
                LOG_DEBUG("Spatial covisibility enrichment: {} links ({} P3P-bridged pairs) across {} candidates",
                          enriched_links, pnp_bridged_pairs, candidates.size());
            } else {
                LOG_INFO("Spatial covisibility enrichment: {} links ({} P3P-bridged pairs) across {} candidates",
                         enriched_links, pnp_bridged_pairs, candidates.size());
            }
        }
        return enriched_links;
    }

    size_t SlamEngine::reanchorLostKeyframes(const std::vector<detail::LoopPoseVote>& votes) {
        if (votes.empty() || camera_.isRig() || early_vi_rescaled_.load())
            return 0;
        std::lock_guard lock(map_.mutex);
        std::vector<detail::ReanchorKeyframe> ordered;
        ordered.reserve(map_.keyframe_order.size());
        for (const uint32_t id : map_.keyframe_order) {
            if (const auto kf = map_.getKeyframe(id); kf && !kf->erased)
                ordered.push_back({id, kf->clip_id, kf->timestamp, kf->pose_cw});
        }
        const auto plan = detail::planLoopReanchors(ordered, votes);
        if (plan.anchors.empty())
            return 0;

        std::unordered_set<uint32_t> moved(plan.stranded.begin(), plan.stranded.end());
        for (const auto& anchor : plan.anchors)
            moved.insert(anchor.kf_id);

        // Landmarks mapped only from moved keyframes sit in the broken map.
        std::vector<uint32_t> stale;
        for (const auto& [lm_id, lm] : map_.landmarks) {
            if (lm && !lm->erased && !lm->observations.empty() &&
                std::all_of(lm->observations.begin(), lm->observations.end(),
                            [&](const auto& obs) { return moved.contains(obs.first); }))
                stale.push_back(lm_id);
        }
        for (const uint32_t lm_id : stale)
            map_.eraseLandmark(lm_id, 1);

        size_t anchored = 0;
        for (const auto& anchor : plan.anchors) {
            const auto kf = map_.getKeyframe(anchor.kf_id);
            if (!kf)
                continue;
            std::vector<PoseOnlyObs> pose_obs;
            std::vector<std::pair<uint32_t, uint32_t>> links;
            std::unordered_set<uint32_t> used_obs;
            for (const size_t vi : anchor.votes) {
                for (const auto& [obs_idx, lm_id] : votes[vi].links) {
                    const auto lm = map_.getLandmark(lm_id);
                    if (!lm || obs_idx >= kf->observations.size() || !used_obs.insert(obs_idx).second)
                        continue;
                    const auto& obs = kf->observations[obs_idx];
                    const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
                    pose_obs.push_back({lm->position, obs.pixel,
                                        camera_.effectiveSensor(obs.sensor, kf->mono_camera_index), iv, false});
                    links.emplace_back(obs_idx, lm_id);
                }
            }
            const auto refined = optimizePoseOnly(camera_, anchor.pose_cw, pose_obs, std::nullopt, 10);
            const bool refined_ok = refined.inliers >= 25 && refined.pose_cw.finite();
            kf->pose_cw = refined_ok ? refined.pose_cw : anchor.pose_cw;
            for (uint32_t oi = 0; oi < kf->landmark_ids.size(); ++oi) {
                const auto lm = kf->landmark_ids[oi] != 0 ? map_.getLandmark(kf->landmark_ids[oi]) : nullptr;
                Eigen::Vector2d uv;
                if (kf->landmark_ids[oi] != 0 &&
                    (!lm ||
                     !camera_.projectRig(camera_.effectiveSensor(kf->observations[oi].sensor, kf->mono_camera_index),
                                         kf->pose_cw * lm->position, uv, false) ||
                     (uv - kf->observations[oi].pixel).squaredNorm() > 36.0))
                    map_.removeObservation(kf->id, oi);
            }
            for (size_t k = 0; k < links.size(); ++k) {
                const auto [obs_idx, lm_id] = links[k];
                const auto lm = map_.getLandmark(lm_id);
                Eigen::Vector2d uv;
                if (!lm || kf->landmark_ids[obs_idx] != 0 ||
                    !camera_.projectRig(pose_obs[k].sensor, kf->pose_cw * lm->position, uv, true) ||
                    (uv - pose_obs[k].pixel).squaredNorm() > 36.0)
                    continue;
                map_.addObservation(kf->id, obs_idx, lm_id);
                map_.updateLandmarkGeometry(*lm);
            }
            map_.markKeyframePoseDirty(kf->id);
            ++anchored;
        }
        for (const uint32_t id : plan.stranded) {
            const auto kf = map_.getKeyframe(id);
            if (!kf)
                continue;
            // Without observations it is re-localized against its re-anchored neighbours, or removed.
            for (uint32_t oi = 0; oi < kf->landmark_ids.size(); ++oi)
                map_.removeObservation(id, oi);
            const auto nearest = std::min_element(plan.anchors.begin(), plan.anchors.end(), [&](const auto& a, const auto& b) {
                const auto ka = map_.getKeyframe(a.kf_id), kb = map_.getKeyframe(b.kf_id);
                return std::abs(ka->timestamp - kf->timestamp) < std::abs(kb->timestamp - kf->timestamp);
            });
            kf->pose_cw = map_.getKeyframe(nearest->kf_id)->pose_cw;
            map_.markKeyframePoseDirty(id);
        }
        for (const uint32_t id : moved)
            map_.updateCovisibility(id);
        map_.advanceWarpEpoch();
        live_gimbal_anchor_ = {};
        last_local_gps_fit_kfs_ = 0;
        last_local_gps_fit_warp_epoch_ = UINT64_MAX;
        map_.bumpGeometryVersion();
        LOG_INFO("Re-anchored {} keyframes that lost their map scale (kf {}..{}) from earlier passes ({} without a match, {} stale landmarks dropped)",
                 anchored, plan.anchors.front().kf_id, plan.anchors.back().kf_id, plan.stranded.size(), stale.size());
        return anchored;
    }

    std::vector<SlamEngine::LensObservation> SlamEngine::snapshotLensObservations() {
        std::vector<LensObservation> out;
        std::lock_guard lock(map_.mutex);
        out.reserve(map_.landmarks.size() * 4);
        for (const auto& [lm_id, lm] : map_.landmarks) {
            if (!lm || lm->erased || lm->observations.size() < 3)
                continue;
            for (const auto& [kf_id, obs_idx] : lm->observations) {
                const auto kf = map_.getKeyframe(kf_id);
                if (!kf || kf->erased || obs_idx >= kf->observations.size())
                    continue;
                const auto& obs = kf->observations[obs_idx];
                out.push_back({kf_id, lm_id, obs.pixel, 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px))});
            }
        }
        return out;
    }

    bool SlamEngine::selectMonoLensModel(const std::vector<LensObservation>& observations, const double budget_seconds) {
        if (camera_.isRig() || camera_.monoCameraCount() != 1 || !isFisheyeCandidate(camera_.monoCalibration(0)) ||
            !(budget_seconds > 0.5) || stop_.stop_requested())
            return false;
        // Both arms only need enough well-spread tracks, not the whole map.
        constexpr size_t kMaxPoints = 15000;
        std::vector<BaPose> poses;
        std::vector<BaPoint> points;
        std::vector<BaEdge> edges;
        {
            std::lock_guard lock(map_.mutex);
            std::unordered_map<uint32_t, int> kf_index, lm_index;
            for (const uint32_t id : map_.keyframe_order) {
                if (const auto kf = map_.getKeyframe(id); kf && !kf->erased) {
                    kf_index.emplace(id, int(poses.size()));
                    poses.push_back({id, kf->pose_cw, false});
                }
            }
            std::unordered_set<uint32_t> tracked;
            for (const auto& o : observations)
                tracked.insert(o.lm_id);
            const size_t stride = std::max<size_t>(1, (tracked.size() + kMaxPoints - 1) / kMaxPoints);
            for (const auto& o : observations) {
                const auto kit = kf_index.find(o.kf_id);
                if (kit == kf_index.end() || o.lm_id % stride != 0)
                    continue;
                auto [lit, inserted] = lm_index.emplace(o.lm_id, -1);
                if (inserted) {
                    if (const auto lm = map_.getLandmark(o.lm_id); lm && !lm->erased && lm->position.allFinite()) {
                        lit->second = int(points.size());
                        points.push_back({o.lm_id, lm->position, false});
                    }
                }
                if (lit->second < 0)
                    continue;
                // Gross mismatches say nothing about the lens.
                Eigen::Vector2d uv;
                const int pose = kit->second;
                if (!camera_.projectRig(0u, poses[size_t(pose)].pose_cw * points[size_t(lit->second)].pos, uv, false) ||
                    !((uv - o.pixel).squaredNorm() <= 400.0))
                    continue;
                edges.push_back({pose, lit->second, 0u, 0u, o.pixel, o.inv_var, false, 0.0, 0.0});
            }
        }
        const auto comparison = compareLensModels(camera_, poses, points, edges, budget_seconds, stop_);
        if (!comparison.valid)
            return false;
        const auto& radial = camera_.monoCalibration(0);
        const auto& fisheye = comparison.camera.monoCalibration(0);
        LOG_INFO("Lens model comparison on {} observations: OPENCV {:.3f}px, {} inliers (f={:.1f} k1={:.4f} k2={:.4f}); "
                 "OPENCV_FISHEYE {:.3f}px, {} inliers (f={:.1f} k1={:.4f} k2={:.4f}) -> {}",
                 comparison.radial.total, comparison.radial.rmse_px, comparison.radial.inliers,
                 radial.fx, radial.k[0], radial.k[1],
                 comparison.fisheye.rmse_px, comparison.fisheye.inliers,
                 fisheye.fx, fisheye.k[0], fisheye.k[1],
                 comparison.prefer_fisheye ? "OPENCV_FISHEYE" : "OPENCV");
        if (!comparison.prefer_fisheye)
            return false;
        {
            std::lock_guard lock(map_.mutex);
            for (const auto& pose : comparison.poses) {
                if (auto kf = map_.getKeyframe(pose.kf_id); kf && pose.pose_cw.finite()) {
                    kf->pose_cw = pose.pose_cw;
                    map_.markKeyframePoseDirty(kf->id);
                }
            }
            for (const auto& point : comparison.points) {
                if (auto lm = map_.getLandmark(point.lm_id); lm && point.pos.allFinite()) {
                    lm->position = point.pos;
                    map_.dirty_landmarks.insert(lm->id);
                }
            }
            map_.advanceWarpEpoch();
        }
        updateCameraModel(comparison.camera);
        // The next global pass moves the landmarks left out of the comparison to the new lens and poses.
        return true;
    }

    namespace {
        bool hasPostBaSupport(const SlamMap& map, const CameraModel& camera, const Keyframe& kf) {
            size_t valid = 0;
            for (size_t i = 0; i < kf.landmark_ids.size(); ++i) {
                const uint32_t lm_id = kf.landmark_ids[i];
                if (lm_id == 0)
                    continue;
                const auto lm = map.getLandmark(lm_id);
                if (!lm)
                    continue;
                const auto& obs = kf.observations[i];
                const unsigned s = camera.effectiveSensor(obs.sensor, kf.mono_camera_index);
                Eigen::Vector2d uv;
                const bool projected =
                    (camera.isMultiCameraRig() && s < kf.sensor_poses_cw.size())
                        ? camera.projectSensor(s, kf.sensor_poses_cw[s] * lm->position, uv, false)
                        : camera.projectRig(s, kf.pose_cw * lm->position, uv, false);
                if (projected && (uv - obs.pixel).squaredNorm() <= 144.0 && ++valid >= 12)
                    return true;
            }
            return false;
        }
    } // namespace

    void SlamEngine::finalizeDegenerateKeyframes(const bool repair_loop_anchors) {
        std::unordered_set<uint32_t> retained_loops;
        {
            std::lock_guard lock(map_.mutex);
            std::vector<uint32_t> to_prune;
            for (const uint32_t id : map_.keyframe_order) {
                if (id == map_.keyframe_order.front())
                    continue;
                const auto kf = map_.getKeyframe(id);
                if (kf && !kf->erased && !hasPostBaSupport(map_, camera_, *kf))
                    to_prune.push_back(id);
            }
            if (!to_prune.empty() && map_.numKeyframes() > to_prune.size() + 3) {
                size_t removed = 0;
                for (const uint32_t id : to_prune) {
                    map_.eraseKeyframe(id, true);
                    const auto kept = map_.getKeyframe(id);
                    if (!kept)
                        ++removed;
                    else if (repair_loop_anchors && id > 2 && kept->loop_anchor)
                        retained_loops.insert(id);
                }
                if (removed > 0) {
                    map_.bumpGeometryVersion();
                    LOG_WARN("Pruned {} degenerate keyframe(s) with <12 valid observations after Global BA", removed);
                }
            }
        }
        if (retained_loops.size() >= 2 && !stop_.stop_requested())
            (void)repairOutlierKeyframes(true, retained_loops);
    }

    size_t SlamEngine::repairOutlierKeyframes(const bool post_ba_chord_repair,
                                              const std::unordered_set<uint32_t>& retained_loops) {
        // Repair pose glitches via temporal-neighbor P3P + pose-only BA. Only the
        // pre-BA pass can prune a keyframe when the repair fails.
        const bool retry_loops = !retained_loops.empty();
        struct KfInfo {
            uint32_t id = 0;
            std::shared_ptr<Keyframe> kf;
            size_t valid_obs = 0;
            bool is_spike = false;
            bool flagged = false;
            bool retry = false;
        };
        std::vector<KfInfo> kfs;
        std::set<uint64_t> segment_starts;
        {
            std::lock_guard lock(map_.mutex);
            if (retry_loops)
                segment_starts = trajectorySegmentStarts(map_);
            kfs.reserve(map_.keyframe_order.size());
            for (const uint32_t id : map_.keyframe_order) {
                if (auto kf = map_.getKeyframe(id); kf && !kf->erased) {
                    if (post_ba_chord_repair) {
                        // Only the pre-BA rotation and pruning tests use the observation count.
                        kfs.push_back({id, kf});
                        continue;
                    }
                    size_t valid = 0;
                    for (size_t i = 0; i < kf->landmark_ids.size(); ++i) {
                        const uint32_t lm_id = kf->landmark_ids[i];
                        if (lm_id == 0)
                            continue;
                        if (const auto lm = map_.getLandmark(lm_id)) {
                            Eigen::Vector2d uv;
                            if (camera_.projectRig(
                                    camera_.effectiveSensor(kf->observations[i].sensor, kf->mono_camera_index),
                                    kf->pose_cw * lm->position, uv, false) &&
                                (uv - kf->observations[i].pixel).squaredNorm() <= 144.0)
                                ++valid;
                        }
                    }
                    kfs.push_back({id, kf, valid, false, valid < 18});
                }
            }
        }
        if (kfs.size() < 6 || stop_.stop_requested())
            return 0;

        std::vector<std::shared_ptr<Keyframe>> kf_ptrs;
        kf_ptrs.reserve(kfs.size());
        for (const auto& info : kfs)
            kf_ptrs.push_back(info.kf);
        const GimbalWorldFit gimbal_fit = post_ba_chord_repair ? GimbalWorldFit{} : fitGimbalWorldRotation(kf_ptrs);

        double med_step = 0.0;
        double med_rot_step_deg = 12.0;
        if (post_ba_chord_repair) {
            std::vector<double> consec_steps;
            std::vector<double> consec_rots;
            consec_steps.reserve(kfs.size());
            consec_rots.reserve(kfs.size());
            for (size_t i = 1; i < kfs.size(); ++i) {
                if (kfs[i].kf->clip_id != kfs[i - 1].kf->clip_id)
                    continue;
                const double dt = kfs[i].kf->timestamp - kfs[i - 1].kf->timestamp;
                if (dt > 0.0 && dt <= 2.0) {
                    const double d = (kfs[i].kf->pose_cw.center() - kfs[i - 1].kf->pose_cw.center()).norm();
                    if (std::isfinite(d) && d > 1e-6)
                        consec_steps.push_back(d);
                    const double r =
                        logSO3(kfs[i].kf->pose_cw.R * kfs[i - 1].kf->pose_cw.R.transpose()).norm() * kRadToDeg;
                    if (std::isfinite(r))
                        consec_rots.push_back(r);
                }
            }
            if (!consec_steps.empty())
                med_step = medianOf(std::move(consec_steps));
            if (!consec_rots.empty())
                med_rot_step_deg = medianOf(std::move(consec_rots));
        }

        const auto off_chord = [&](const Keyframe& prev, const Keyframe& curr, const Keyframe& next) {
            const double alpha = std::clamp((curr.timestamp - prev.timestamp) / (next.timestamp - prev.timestamp), 0.0, 1.0);
            const Eigen::Vector3d a = prev.pose_cw.center(), b = next.pose_cw.center();
            const double dev = (curr.pose_cw.center() - ((1.0 - alpha) * a + alpha * b)).norm();
            return dev > std::max(0.45 * med_step, 0.30 * (b - a).norm());
        };
        size_t flagged_count = 0;
        for (size_t i = 0; i < kfs.size(); ++i) {
            if (i > 0 && i + 1 < kfs.size() &&
                kfs[i - 1].kf->clip_id == kfs[i].kf->clip_id &&
                kfs[i].kf->clip_id == kfs[i + 1].kf->clip_id) {
                const auto& prev = *kfs[i - 1].kf;
                const auto& curr = *kfs[i].kf;
                const auto& next = *kfs[i + 1].kf;
                if (post_ba_chord_repair) {
                    const double dt_prev = curr.timestamp - prev.timestamp;
                    const double dt_next = next.timestamp - curr.timestamp;
                    const double dt_span = next.timestamp - prev.timestamp;
                    if (med_step > 1e-6 && dt_prev > 0.0 && dt_next > 0.0 &&
                        dt_prev <= 2.0 && dt_next <= 2.0 && dt_span > 1e-6) {
                        kfs[i].flagged = off_chord(prev, curr, next);
                    }
                } else {
                    if (next.timestamp - prev.timestamp <= 4.0) {
                        const double ang_prev =
                            logSO3(curr.pose_cw.R * prev.pose_cw.R.transpose()).norm() * kRadToDeg;
                        const double ang_next =
                            logSO3(curr.pose_cw.R * next.pose_cw.R.transpose()).norm() * kRadToDeg;
                        const double ang_span =
                            logSO3(next.pose_cw.R * prev.pose_cw.R.transpose()).norm() * kRadToDeg;
                        if (kfs[i].valid_obs < 40 && ang_prev > 30.0 && ang_next > 30.0 && ang_span < 20.0) {
                            kfs[i].is_spike = true;
                            kfs[i].flagged = true;
                        }
                    }
                    if (!kfs[i].is_spike && gimbal_fit.valid &&
                        curr.motion.attitude_is_gimbal && curr.motion.world_from_camera_attitude &&
                        prev.motion.world_from_camera_attitude && next.motion.world_from_camera_attitude) {
                        const double g_curr =
                            logSO3(curr.pose_cw.R * gimbal_fit.priorRcw(*curr.motion.world_from_camera_attitude).transpose())
                                .norm() *
                            kRadToDeg;
                        const double g_prev =
                            logSO3(prev.pose_cw.R * gimbal_fit.priorRcw(*prev.motion.world_from_camera_attitude).transpose())
                                .norm() *
                            kRadToDeg;
                        const double g_next =
                            logSO3(next.pose_cw.R * gimbal_fit.priorRcw(*next.motion.world_from_camera_attitude).transpose())
                                .norm() *
                            kRadToDeg;
                        if (g_curr > 22.0 && g_prev < 15.0 && g_next < 15.0) {
                            kfs[i].is_spike = true;
                            kfs[i].flagged = true;
                        }
                    }
                }
            }
            if (kfs[i].flagged)
                ++flagged_count;
        }
        if (flagged_count == 0 || flagged_count > kfs.size() / 4)
            return 0;

        // A pair of displaced loop anchors can also flag both healthy neighbors.
        // Check the latter against the outer chord before using them as references.
        if (retry_loops) {
            const auto candidate = [&](const KfInfo& info) {
                return info.id > 2 && info.kf->loop_anchor && retained_loops.contains(info.id) && info.flagged;
            };
            for (size_t i = 2; i + 3 < kfs.size(); ++i) {
                if (!candidate(kfs[i]) || !candidate(kfs[i + 1]) || kfs[i - 2].flagged || kfs[i + 3].flagged)
                    continue;
                bool continuous = true;
                for (size_t j = i - 2; j < i + 3; ++j) {
                    const auto& a = *kfs[j].kf;
                    const auto& b = *kfs[j + 1].kf;
                    const double dt = b.timestamp - a.timestamp;
                    if (a.clip_id != b.clip_id || a.mono_camera_index != b.mono_camera_index ||
                        a.spanning_root != b.spanning_root || !(dt > 0.0 && dt <= 2.0) ||
                        !sameTrajectorySegment(segment_starts, a.frame_id, b.frame_id) ||
                        !a.pose_cw.center().allFinite() || !b.pose_cw.center().allFinite()) {
                        continuous = false;
                        break;
                    }
                }
                const auto& left = *kfs[i - 2].kf;
                const auto& right = *kfs[i + 3].kf;
                if (!continuous || off_chord(left, *kfs[i - 1].kf, right) || off_chord(left, *kfs[i + 2].kf, right))
                    continue;
                // Pruning can also erase two-view tracks from surviving references,
                // including bootstrap poses. Check only this pair's four references.
                std::lock_guard lock(map_.mutex);
                if (hasPostBaSupport(map_, camera_, left) && hasPostBaSupport(map_, camera_, *kfs[i - 1].kf) &&
                    hasPostBaSupport(map_, camera_, *kfs[i + 2].kf) && hasPostBaSupport(map_, camera_, right)) {
                    kfs[i].retry = kfs[i + 1].retry = true;
                }
            }
            // Only the two anchors are suspect inside each validated +/-2 neighborhood.
            for (auto& info : kfs)
                info.flagged = info.retry;
        }

        size_t repaired = 0;
        size_t removed = 0;
        for (size_t i = 0; i < kfs.size(); ++i) {
            if (!kfs[i].flagged || stop_.stop_requested())
                continue;
            // Never erase the anchor keyframe 0.
            if (i == 0)
                continue;

            std::vector<size_t> nbr_indices;
            for (const int delta : {-2, -1, 1, 2}) {
                const int j = int(i) + delta;
                if (j >= 0 && size_t(j) < kfs.size() && !kfs[size_t(j)].flagged &&
                    kfs[size_t(j)].kf->clip_id == kfs[i].kf->clip_id &&
                    !kfs[size_t(j)].kf->observations.empty())
                    nbr_indices.push_back(size_t(j));
            }
            if (nbr_indices.empty() || kfs[i].kf->observations.empty())
                continue;

            std::vector<DescriptorBatchItem> items;
            std::vector<DescriptorBatchPair> pairs;
            items.reserve(1 + nbr_indices.size());
            items.push_back({kfs[i].kf->descriptors, static_cast<uint32_t>(kfs[i].kf->observations.size())});
            for (const size_t ni : nbr_indices) {
                items.push_back({kfs[ni].kf->descriptors, static_cast<uint32_t>(kfs[ni].kf->observations.size())});
                pairs.push_back({0, static_cast<uint32_t>(items.size() - 1)});
            }

            SiftMatchConfig cfg;
            cfg.max_ratio = 0.80f;
            cfg.max_distance = 0.72f;
            cfg.cross_check = true;
            cfg.min_num_matches = 10;
            const auto batch = matchSiftGpuBatch(items, pairs, cfg);

            std::lock_guard lock(map_.mutex);
            auto kf = map_.getKeyframe(kfs[i].id);
            if (!kf || kf->erased)
                continue;

            std::unordered_map<uint32_t, std::pair<uint32_t, size_t>> obs_to_best_lm;
            for (size_t b = 0; b < batch.size(); ++b) {
                const auto nbr = map_.getKeyframe(kfs[nbr_indices[b]].id);
                if (!nbr || nbr->erased)
                    continue;
                for (const auto& [ic, in] : batch[b]) {
                    const uint32_t lm_id = nbr->landmark_ids[in];
                    if (lm_id == 0)
                        continue;
                    const auto lm = map_.getLandmark(lm_id);
                    if (!lm || lm->erased)
                        continue;
                    const size_t obs_cnt = lm->observations.size();
                    auto [it, ins] = obs_to_best_lm.emplace(uint32_t(ic), std::make_pair(lm_id, obs_cnt));
                    if (!ins && obs_cnt > it->second.second)
                        it->second = {lm_id, obs_cnt};
                }
            }

            bool did_repair = false;
            if (obs_to_best_lm.size() >= 15) {
                // Different neighbors can match one landmark to different features.
                // Give it one vote in the monocular retry, even before pose estimation.
                std::unordered_map<uint32_t, uint32_t> best_obs;
                if (retry_loops) {
                    for (const auto& [oi, match] : obs_to_best_lm) {
                        auto [it, inserted] = best_obs.emplace(match.first, oi);
                        if (inserted)
                            continue;
                        const auto lm = map_.getLandmark(match.first);
                        const auto score = [&](uint32_t idx) {
                            return dotUint8x128(lm->descriptor.data(), kf->descRow(idx));
                        };
                        const int delta = score(oi) - score(it->second);
                        if (delta > 0 || (delta == 0 && oi < it->second))
                            it->second = oi;
                    }
                    if (best_obs.size() < 15)
                        continue;
                }
                std::vector<PnpObservation> pnp_obs;
                std::vector<uint32_t> lm_ids;
                pnp_obs.reserve(obs_to_best_lm.size());
                lm_ids.reserve(obs_to_best_lm.size());
                for (const auto& [obs_idx, lm_pair] : obs_to_best_lm) {
                    if (retry_loops && best_obs.at(lm_pair.first) != obs_idx)
                        continue;
                    const auto lm = map_.getLandmark(lm_pair.first);
                    if (!lm)
                        continue;
                    const auto& obs = kf->observations[obs_idx];
                    pnp_obs.push_back({lm->position, obs.rig_dir, obs.pixel,
                                       camera_.effectiveSensor(obs.sensor, kf->mono_camera_index), int(obs_idx)});
                    lm_ids.push_back(lm_pair.first);
                }
                const auto pnp = solvePnpRansac(camera_, pnp_obs, 3.5, 220, 0x524550ULL ^ uint64_t(kf->id));
                if (pnp.success && pnp.inlier_count >= 15) {
                    std::vector<PoseOnlyObs> pose_obs;
                    pose_obs.reserve(pnp_obs.size());
                    for (size_t k = 0; k < pnp_obs.size(); ++k) {
                        const auto& obs = kf->observations[pnp_obs[k].obs_index];
                        const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
                        pose_obs.push_back({pnp_obs[k].world, obs.pixel,
                                            camera_.effectiveSensor(obs.sensor, kf->mono_camera_index), iv,
                                            !pnp.inliers[k]});
                    }
                    const auto opt = optimizePoseOnly(camera_, pnp.pose_cw, pose_obs, std::nullopt, 10);
                    double min_nbr_ang = 180.0;
                    for (const size_t ni : nbr_indices) {
                        if (const auto nbr = map_.getKeyframe(kfs[ni].id)) {
                            const double a =
                                logSO3(opt.pose_cw.R * nbr->pose_cw.R.transpose()).norm() * kRadToDeg;
                            min_nbr_ang = std::min(min_nbr_ang, a);
                        }
                    }
                    const double max_nbr_ang = std::clamp(std::max(25.0, 1.35 * med_rot_step_deg), 25.0, 55.0);
                    bool accept_pose = (opt.inliers >= 15 && min_nbr_ang <= max_nbr_ang);
                    constexpr size_t kMinChordInliers = 25;
                    std::optional<size_t> left_ni, right_ni;
                    std::vector<uint32_t> retry_links;
                    const auto supported_by_both = [&](const size_t left, const size_t right) {
                        // Only count inlier matches that survive slot conflicts in the final assignment.
                        std::vector<uint32_t> inlier_lm(kf->observations.size());
                        for (size_t k = 0; k < pose_obs.size(); ++k) {
                            const auto oi = pnp_obs[k].obs_index;
                            if (!pose_obs[k].outlier && retry_links[oi] == lm_ids[k])
                                inlier_lm[oi] = lm_ids[k];
                        }
                        size_t supported = 0;
                        for (size_t b = 0; b < batch.size(); ++b) {
                            const auto ni = nbr_indices[b];
                            if (ni != left && ni != right)
                                continue;
                            std::unordered_set<uint32_t> support;
                            for (const auto& [ic, in] : batch[b]) {
                                if (inlier_lm[ic] && inlier_lm[ic] == kfs[ni].kf->landmark_ids[in])
                                    support.insert(inlier_lm[ic]);
                                if (support.size() >= kMinChordInliers) {
                                    ++supported;
                                    break;
                                }
                            }
                        }
                        return supported == 2;
                    };
                    if (accept_pose && post_ba_chord_repair) {
                        // Only accept a post-BA chord repair when temporal P3P has strong support
                        // and moves the keyframe significantly closer to the unflagged chord.
                        accept_pose = false;
                        if (opt.inliers >= kMinChordInliers) {
                            for (const size_t ni : nbr_indices) {
                                if (ni < i)
                                    left_ni = left_ni ? std::max(*left_ni, ni) : ni;
                                else if (ni > i)
                                    right_ni = right_ni ? std::min(*right_ni, ni) : ni;
                            }
                            if (left_ni && right_ni) {
                                const auto lkf = map_.getKeyframe(kfs[*left_ni].id);
                                const auto rkf = map_.getKeyframe(kfs[*right_ni].id);
                                if (lkf && rkf && rkf->timestamp > lkf->timestamp + 1e-6) {
                                    const double alpha = std::clamp(
                                        (kf->timestamp - lkf->timestamp) / (rkf->timestamp - lkf->timestamp),
                                        0.0, 1.0);
                                    const Eigen::Vector3d c_interp =
                                        (1.0 - alpha) * lkf->pose_cw.center() + alpha * rkf->pose_cw.center();
                                    const double old_dev = (kf->pose_cw.center() - c_interp).norm();
                                    const double new_dev = (opt.pose_cw.center() - c_interp).norm();
                                    accept_pose = new_dev < 0.65 * old_dev && old_dev > 0.25 * med_step;
                                }
                            }
                        }
                    }
                    if (retry_loops && stop_.stop_requested())
                        break;
                    if (accept_pose) {
                        if (retry_loops)
                            retry_links = kf->landmark_ids;
                        else
                            kf->pose_cw = opt.pose_cw;
                        for (uint32_t oi = 0; oi < kf->landmark_ids.size(); ++oi) {
                            const uint32_t lm_id = kf->landmark_ids[oi];
                            if (lm_id == 0)
                                continue;
                            const auto lm = map_.getLandmark(lm_id);
                            Eigen::Vector2d uv;
                            if (!lm ||
                                !camera_.projectRig(
                                    camera_.effectiveSensor(kf->observations[oi].sensor, kf->mono_camera_index),
                                    opt.pose_cw * lm->position, uv, false) ||
                                (uv - kf->observations[oi].pixel).squaredNorm() > 144.0) {
                                if (retry_loops)
                                    retry_links[oi] = 0;
                                else
                                    map_.removeObservation(kf->id, oi);
                            } else if (retry_loops) {
                                // Keep an existing valid link even if SIFT preferred another slot.
                                best_obs.erase(lm_id);
                            }
                        }
                        for (size_t k = 0; k < pose_obs.size(); ++k) {
                            if (pose_obs[k].outlier || (retry_loops && !best_obs.contains(lm_ids[k])))
                                continue;
                            const uint32_t oi = pnp_obs[k].obs_index;
                            if (retry_loops) {
                                if (retry_links[oi] == 0)
                                    retry_links[oi] = lm_ids[k];
                            } else if (kf->landmark_ids[oi] == 0) {
                                map_.addObservation(kf->id, oi, lm_ids[k]);
                                if (auto lm = map_.getLandmark(lm_ids[k]))
                                    map_.updateLandmarkGeometry(*lm);
                            }
                        }
                        if (retry_loops) {
                            if (!left_ni || !right_ni || !supported_by_both(*left_ni, *right_ni) || stop_.stop_requested())
                                continue;
                            kf->pose_cw = opt.pose_cw;
                            map_.reassignObservations(kf->id, retry_links);
                        }
                        map_.updateCovisibility(kf->id);
                        map_.markKeyframePoseDirty(kf->id);
                        did_repair = true;
                        ++repaired;
                        LOG_INFO("Repaired {} keyframe {} via temporal neighbor P3P ({} inliers, min_nbr_ang={:.1f}deg)",
                                 post_ba_chord_repair ? "post-BA spike" : "outlier",
                                 kf->id, opt.inliers, min_nbr_ang);
                    }
                }
            }
            if (!did_repair && !post_ba_chord_repair &&
                (kfs[i].valid_obs < 12 || (kfs[i].is_spike && kfs[i].valid_obs < 25)) &&
                map_.numKeyframes() > 4) {
                map_.eraseKeyframe(kf->id, true);
                ++removed;
                LOG_WARN("Removed unrecoverable outlier keyframe {} (valid_obs={}, spike={})",
                         kfs[i].id, kfs[i].valid_obs, kfs[i].is_spike);
            }
        }
        if (repaired > 0 || removed > 0) {
            std::lock_guard lock(map_.mutex);
            map_.bumpGeometryVersion();
        }
        return repaired + removed;
    }

    size_t SlamEngine::retriangulateAndFilterMap(const double reproj_gate_px) {
        // Post-BA filter & wide-baseline multi-view retriangulation using final locked poses and
        // calibrated intrinsics: cleans stale/drifted online observations and recovers crisp
        // foreground + far-background multi-view tracks.
        struct ObsView {
            uint32_t kf_id = 0;
            uint32_t obs_idx = 0;
            SE3 pose_cw;
            Eigen::Vector3d sensor_world = Eigen::Vector3d::Zero();
            Eigen::Vector3d rig_origin = Eigen::Vector3d::Zero();
            Eigen::Vector3d rig_dir = Eigen::Vector3d::UnitZ();
            Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
            uint8_t sensor = 0;
        };

        const bool use_sensor_poses = camera_.isMultiCameraRig();
        const CameraModel proj_cam = use_sensor_poses ? camera_.withIdentityRigExtrinsics() : camera_;
        auto kf_obs_pose = [&](const Keyframe& kf, const unsigned s) -> SE3 {
            if (!use_sensor_poses)
                return kf.pose_cw;
            if (s < kf.sensor_poses_cw.size() && kf.sensor_poses_cw[s].R.allFinite() &&
                kf.sensor_poses_cw[s].t.allFinite()) {
                return kf.sensor_poses_cw[s];
            }
            return SE3{camera_.R_sr(s) * kf.pose_cw.R, camera_.R_sr(s) * kf.pose_cw.t + camera_.t_sr(s)};
        };
        auto kf_obs_origin = [&](const Observation& o) -> Eigen::Vector3d {
            return use_sensor_poses ? Eigen::Vector3d::Zero() : o.rig_origin;
        };
        auto kf_obs_dir = [&](const Observation& o) -> Eigen::Vector3d {
            return use_sensor_poses ? o.bearing_sensor : o.rig_dir;
        };

        auto refine_point_gn = [&](const std::vector<ObsView>& views,
                                   Eigen::Vector3d& pos,
                                   const double max_reproj_px) -> bool {
            if (views.size() < 2 || !pos.allFinite())
                return false;
            const double max_sq = max_reproj_px * max_reproj_px;

            // Check whether current position already explains at least 2 views cleanly;
            // if not, re-seed from the widest-parallax consistent pair.
            auto count_inliers = [&](const Eigen::Vector3d& p, double gate_sq) -> size_t {
                size_t inl = 0;
                for (const auto& v : views) {
                    const Eigen::Vector3d pc = v.pose_cw * p;
                    Eigen::Vector2d uv;
                    if (proj_cam.projectRig(v.sensor, pc, uv, true) &&
                        (uv - v.pixel).squaredNorm() <= gate_sq)
                        ++inl;
                }
                return inl;
            };

            size_t cur_inliers = count_inliers(pos, max_sq);
            if (cur_inliers < views.size()) {
                const size_t n = views.size();
                const size_t step = std::max<size_t>(1, n / 12);
                size_t best_inl = cur_inliers;
                double best_par = -1.0;
                Eigen::Vector3d best_pos = pos;
                for (size_t a = 0; a < n; a += step) {
                    for (size_t b = a + step; b < n; b += step) {
                        const auto tri = triangulateRigObservations(
                            views[a].pose_cw, views[a].rig_origin, views[a].rig_dir,
                            views[b].pose_cw, views[b].rig_origin, views[b].rig_dir);
                        if (!tri.valid || !tri.position.allFinite())
                            continue;
                        const double par_deg =
                            std::acos(std::clamp(tri.cos_parallax, -1.0, 1.0)) * kRadToDeg;
                        if (par_deg < 0.5 || par_deg > 165.0)
                            continue;
                        const size_t inl = count_inliers(tri.position, max_sq * 1.5);
                        if (inl >= 2 && (inl > best_inl || (inl == best_inl && par_deg > best_par))) {
                            best_inl = inl;
                            best_par = par_deg;
                            best_pos = tri.position;
                        }
                    }
                }
                if (best_inl >= 2 && (best_inl > cur_inliers || cur_inliers < 2))
                    pos = best_pos;
            }

            // Refine 3D point via damped Gauss-Newton with Huber weighting across all valid views.
            constexpr double kHuberDelta = 2.0;
            const double active_sq = std::max(16.0, max_sq * 4.0);
            double lambda = 1e-4;
            for (int iter = 0; iter < 4; ++iter) {
                Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
                Eigen::Vector3d g = Eigen::Vector3d::Zero();
                double cost = 0.0;
                size_t used = 0;
                for (const auto& v : views) {
                    const Eigen::Vector3d pc = v.pose_cw * pos;
                    Eigen::Vector2d uv;
                    Eigen::Matrix<double, 2, 3> J_proj;
                    if (!proj_cam.projectRigWithJacobian(v.sensor, pc, uv, J_proj, true))
                        continue;
                    const Eigen::Vector2d r = uv - v.pixel;
                    const double r2 = r.squaredNorm();
                    if (!std::isfinite(r2) || r2 > active_sq)
                        continue;
                    const Eigen::Matrix<double, 2, 3> J = J_proj * v.pose_cw.R;
                    if (!J.allFinite())
                        continue;
                    const double rn = std::sqrt(r2);
                    const double w = (rn > kHuberDelta) ? (kHuberDelta / rn) : 1.0;
                    H.noalias() += w * (J.transpose() * J);
                    g.noalias() += w * (J.transpose() * r);
                    cost += (rn <= kHuberDelta) ? (0.5 * r2) : (kHuberDelta * (rn - 0.5 * kHuberDelta));
                    ++used;
                }
                if (used < 2)
                    break;
                Eigen::Matrix3d Hd = H;
                for (int d = 0; d < 3; ++d)
                    Hd(d, d) += lambda * std::max(1.0, H(d, d));
                const Eigen::Vector3d dx = -Hd.ldlt().solve(g);
                if (!dx.allFinite())
                    break;
                const Eigen::Vector3d cand = pos + dx;
                double cand_cost = 0.0;
                size_t cand_used = 0;
                for (const auto& v : views) {
                    Eigen::Vector2d uv;
                    if (!proj_cam.projectRig(v.sensor, v.pose_cw * cand, uv, true))
                        continue;
                    const double r2 = (uv - v.pixel).squaredNorm();
                    if (!std::isfinite(r2) || r2 > active_sq)
                        continue;
                    const double rn = std::sqrt(r2);
                    cand_cost += (rn <= kHuberDelta) ? (0.5 * r2) : (kHuberDelta * (rn - 0.5 * kHuberDelta));
                    ++cand_used;
                }
                if (cand_used >= used && cand_cost < cost) {
                    pos = cand;
                    lambda = std::max(1e-7, lambda * 0.3);
                    if (dx.norm() < 1e-6)
                        break;
                } else {
                    lambda = std::min(1e6, lambda * 5.0);
                }
            }
            return count_inliers(pos, max_sq) >= 2;
        };

        auto filter_and_refine_landmarks = [&](const std::vector<uint32_t>& lm_ids,
                                               const double max_reproj_px,
                                               const double min_par_2view_deg,
                                               const double min_par_multi_deg,
                                               size_t& out_removed_obs,
                                               size_t& out_erased_lms) {
            const double max_sq = max_reproj_px * max_reproj_px;
            struct FilterOutcome {
                enum class Action : uint8_t { Skip,
                                              Erase,
                                              Update };
                Action action = Action::Skip;
                Eigen::Vector3d pos = Eigen::Vector3d::Zero();
                double par_deg = 0.0;
                std::vector<std::pair<uint32_t, uint32_t>> drop_obs;
            };
            std::vector<FilterOutcome> outcomes(lm_ids.size());

            // Parallel read-only Gauss-Newton refinement and reprojection/parallax evaluation.
            tbb::parallel_for(tbb::blocked_range<size_t>(0, lm_ids.size(), 256),
                              [&](const tbb::blocked_range<size_t>& r) {
                                  std::vector<ObsView> views;
                                  std::vector<Eigen::Vector3d> dirs;
                                  for (size_t idx = r.begin(); idx < r.end(); ++idx) {
                                      const uint32_t lm_id = lm_ids[idx];
                                      const auto lm = map_.getLandmark(lm_id);
                                      if (!lm || lm->erased)
                                          continue;
                                      views.clear();
                                      views.reserve(lm->observations.size());
                                      for (const auto& [kf_id, obs_idx] : lm->observations) {
                                          const auto kf = map_.getKeyframe(kf_id);
                                          if (!kf || kf->erased || obs_idx >= kf->observations.size())
                                              continue;
                                          const auto& o = kf->observations[obs_idx];
                                          const unsigned eff_s = camera_.effectiveSensor(o.sensor, kf->mono_camera_index);
                                          const SE3 obs_pose = kf_obs_pose(*kf, eff_s);
                                          const Eigen::Vector3d obs_origin = kf_obs_origin(o);
                                          const Eigen::Vector3d obs_dir = kf_obs_dir(o);
                                          const SE3 T_wc = obs_pose.inverse();
                                          views.push_back({kf_id, obs_idx, obs_pose, T_wc * obs_origin,
                                                           obs_origin, obs_dir, o.pixel,
                                                           static_cast<uint8_t>(eff_s)});
                                      }
                                      auto& out = outcomes[idx];
                                      if (views.size() < 2) {
                                          out.action = FilterOutcome::Action::Erase;
                                          continue;
                                      }
                                      Eigen::Vector3d pos = lm->position;
                                      if (!refine_point_gn(views, pos, max_reproj_px)) {
                                          out.action = FilterOutcome::Action::Erase;
                                          continue;
                                      }
                                      dirs.clear();
                                      for (const auto& v : views) {
                                          Eigen::Vector2d uv;
                                          const Eigen::Vector3d pc = v.pose_cw * pos;
                                          if (!proj_cam.projectRig(v.sensor, pc, uv, true) ||
                                              (uv - v.pixel).squaredNorm() > max_sq) {
                                              out.drop_obs.emplace_back(v.kf_id, v.obs_idx);
                                          } else {
                                              const Eigen::Vector3d dv = pos - v.sensor_world;
                                              const double dn = dv.norm();
                                              if (dn > 1e-4 && std::isfinite(dn))
                                                  dirs.push_back(dv / dn);
                                          }
                                      }
                                      double min_cos = 1.0;
                                      const size_t dn = std::min<size_t>(dirs.size(), 16);
                                      for (size_t a = 0; a < dn; ++a)
                                          for (size_t b = a + 1; b < dn; ++b)
                                              min_cos = std::min(min_cos, dirs[a].dot(dirs[b]));
                                      out.par_deg = std::acos(std::clamp(min_cos, -1.0, 1.0)) * kRadToDeg;
                                      out.pos = pos;
                                      out.action = FilterOutcome::Action::Update;
                                  }
                              });

            // Deterministic sequential commit in exact lm_ids order.
            for (size_t idx = 0; idx < lm_ids.size(); ++idx) {
                const auto& out = outcomes[idx];
                if (out.action == FilterOutcome::Action::Skip)
                    continue;
                const uint32_t lm_id = lm_ids[idx];
                auto lm = map_.getLandmark(lm_id);
                if (!lm || lm->erased)
                    continue;
                if (out.action == FilterOutcome::Action::Erase) {
                    map_.eraseLandmark(lm_id, 2);
                    ++out_erased_lms;
                    continue;
                }
                for (const auto& [kf_id, obs_idx] : out.drop_obs) {
                    map_.removeObservation(kf_id, obs_idx);
                    ++out_removed_obs;
                }
                const double min_par = (lm->observations.size() <= 2) ? min_par_2view_deg : min_par_multi_deg;
                if (lm->observations.size() < 2 || !std::isfinite(out.par_deg) || out.par_deg < min_par) {
                    map_.eraseLandmark(lm_id, 2);
                    ++out_erased_lms;
                    continue;
                }
                lm->position = out.pos;
                map_.updateLandmarkGeometry(*lm);
                map_.dirty_landmarks.insert(lm_id);
            }
        };

        // Part 1: Filter & re-triangulate existing landmarks with final locked poses and intrinsics.
        struct KfEntry {
            uint32_t id = 0;
            size_t order_idx = 0;
            SE3 pose_cw;
            Eigen::Vector3d center = Eigen::Vector3d::Zero();
            std::shared_ptr<Keyframe> kf;
        };
        std::vector<KfEntry> kfs;
        double median_depth = 3.0;
        size_t part1_removed_obs = 0;
        size_t part1_erased_lms = 0;
        {
            std::lock_guard lock(map_.mutex);
            std::vector<uint32_t> existing_ids;
            existing_ids.reserve(map_.landmarks.size());
            for (const auto& [lm_id, lm] : map_.landmarks) {
                if (lm && !lm->erased)
                    existing_ids.push_back(lm_id);
            }
            filter_and_refine_landmarks(existing_ids, 2.5, 0.8, 0.35, part1_removed_obs, part1_erased_lms);

            kfs.reserve(map_.keyframe_order.size());
            std::vector<double> depths;
            for (const uint32_t id : map_.keyframe_order) {
                if (auto kf = map_.getKeyframe(id); kf && !kf->erased && !kf->observations.empty()) {
                    kfs.push_back({id, kfs.size(), kf->pose_cw, kf->pose_cw.center(), kf});
                    if (depths.size() < 4000) {
                        for (size_t i = 0; i < kf->landmark_ids.size() && depths.size() < 4000; i += 6) {
                            if (const uint32_t lm_id = kf->landmark_ids[i]; lm_id != 0) {
                                if (const auto lm = map_.getLandmark(lm_id)) {
                                    const double d = (kf->pose_cw * lm->position).norm();
                                    if (std::isfinite(d) && d > 1e-3)
                                        depths.push_back(d);
                                }
                            }
                        }
                    }
                }
            }
            if (!depths.empty())
                median_depth = std::max(0.25, medianOf(std::move(depths)));
        }
        if (kfs.size() < 2 || stop_.stop_requested())
            return 0;

        // Part 2: Wide-baseline multi-view retriangulation across overlapping keyframe pairs
        // (wider baseline cap 3.0 * median_depth gives genuine parallax on far background structures).
        struct PairCand {
            size_t a = 0;
            size_t b = 0;
            double score = 0.0;
        };
        const bool is_rig = camera_.isRig();
        const double max_dist = (is_rig ? 3.5 : 4.0) * median_depth;
        const double ideal_wide = 0.75 * median_depth;
        std::vector<PairCand> wide_cands;
        std::vector<PairCand> near_cands;
        wide_cands.reserve(2048);
        near_cands.reserve(2048);
        const size_t stride = std::max<size_t>(1, kfs.size() / (is_rig ? 640 : 320));
        for (size_t i = 0; i < kfs.size(); i += stride) {
            const auto& ka = kfs[i];
            const size_t j_start = (is_rig && !use_sensor_poses) ? (i + 2) : (i + 1);
            for (size_t j = j_start; j < kfs.size(); j += stride) {
                const auto& kb = kfs[j];
                const double d = (ka.center - kb.center).norm();
                if (!std::isfinite(d) || d < 1e-4 || d > max_dist)
                    continue;
                if (!camera_.isRig()) {
                    const Eigen::Vector3d za = ka.pose_cw.R.row(2).transpose();
                    const Eigen::Vector3d zb = kb.pose_cw.R.row(2).transpose();
                    if (za.dot(zb) < 0.20) // allow wide-baseline cross-bay views up to ~78 deg
                        continue;
                }
                const auto cov_it = ka.kf->covisibility.find(kb.id);
                if (cov_it != ka.kf->covisibility.end() && cov_it->second >= 600)
                    continue;
                if (d >= 0.30 * median_depth || (j - i) >= 12)
                    wide_cands.push_back({i, j, std::abs(d - ideal_wide)});
                else
                    near_cands.push_back({i, j, d});
            }
        }
        if (wide_cands.empty() && near_cands.empty()) {
            if (part1_removed_obs > 0 || part1_erased_lms > 0) {
                std::lock_guard lock(map_.mutex);
                map_.bumpGeometryVersion();
            }
            return 0;
        }
        auto by_score = [](const PairCand& x, const PairCand& y) {
            if (x.score != y.score)
                return x.score < y.score;
            if (x.a != y.a)
                return x.a < y.a;
            return x.b < y.b;
        };
        std::sort(wide_cands.begin(), wide_cands.end(), by_score);
        std::sort(near_cands.begin(), near_cands.end(), by_score);

        const size_t kMaxRetriPairs =
            is_rig ? std::clamp<size_t>(kfs.size() * 10, 4400, 8000)
                   : std::clamp<size_t>(kfs.size() * 24, 4800, 9600);
        const size_t kWideReserved = (kMaxRetriPairs * 3) / 5;
        std::vector<PairCand> candidates;
        candidates.reserve(kMaxRetriPairs);
        std::unordered_set<uint64_t> selected_pair_keys;
        selected_pair_keys.reserve(kMaxRetriPairs * 2);
        std::vector<uint8_t> kf_deg(kfs.size(), 0);
        auto add_from = [&](const std::vector<PairCand>& src, size_t limit, uint8_t max_deg) {
            for (const auto& c : src) {
                if (candidates.size() >= limit)
                    break;
                if (kf_deg[c.a] >= max_deg || kf_deg[c.b] >= max_deg)
                    continue;
                const size_t lo = std::min(c.a, c.b);
                const size_t hi = std::max(c.a, c.b);
                const uint64_t key = (uint64_t(lo) << 32) | uint64_t(hi);
                if (!selected_pair_keys.insert(key).second)
                    continue;
                candidates.push_back(c);
                ++kf_deg[c.a];
                ++kf_deg[c.b];
            }
        };
        const uint8_t wide_deg = is_rig ? 22 : 36;
        const uint8_t total_deg = is_rig ? 30 : 48;
        add_from(wide_cands, kWideReserved, is_rig ? 8 : 12);
        add_from(wide_cands, kWideReserved, wide_deg);
        add_from(near_cands, kMaxRetriPairs, total_deg);
        if (candidates.size() < kMaxRetriPairs)
            add_from(wide_cands, kMaxRetriPairs, total_deg);

        if (candidates.empty() || stop_.stop_requested())
            return 0;

        std::unordered_map<size_t, uint32_t> kf_to_item;
        std::vector<DescriptorBatchItem> items;
        std::vector<DescriptorBatchPair> pairs;
        items.reserve(kfs.size());
        pairs.reserve(candidates.size());
        for (const auto& c : candidates) {
            auto add_item = [&](size_t idx) -> uint32_t {
                auto [it, ins] = kf_to_item.emplace(idx, static_cast<uint32_t>(items.size()));
                if (ins) {
                    const auto& kf = *kfs[idx].kf;
                    items.push_back({kf.descriptors, static_cast<uint32_t>(kf.observations.size())});
                }
                return it->second;
            };
            pairs.push_back({add_item(c.a), add_item(c.b)});
        }

        SiftMatchConfig cfg;
        cfg.max_ratio = 0.84f;
        cfg.max_distance = 0.72f;
        cfg.cross_check = true;
        cfg.min_num_matches = 12;
        const auto batch = matchSiftGpuBatch(items, pairs, cfg);
        if (stop_.stop_requested())
            return 0;

        std::lock_guard lock(map_.mutex);
        size_t new_lms = 0;
        size_t added_obs = 0;
        size_t merged_lms = 0;
        std::unordered_set<uint32_t> touched_lms;
        std::unordered_set<uint32_t> touched_kfs;
        const double retri_gate = std::clamp(reproj_gate_px, 1.5, 4.0);
        const double kRetriGateSq = retri_gate * retri_gate;

        for (size_t ci = 0; ci < candidates.size(); ++ci) {
            const auto& matches = batch[ci];
            if (matches.size() < 12)
                continue;
            const auto kfa = map_.getKeyframe(kfs[candidates[ci].a].id);
            const auto kfb = map_.getKeyframe(kfs[candidates[ci].b].id);
            if (!kfa || !kfb || kfa->erased || kfb->erased)
                continue;

            // Verify geometric consistency under final locked poses before creating tracks.
            size_t pair_inliers = 0;
            for (const auto& [ia, ib] : matches) {
                const uint32_t lma = kfa->landmark_ids[ia];
                const uint32_t lmb = kfb->landmark_ids[ib];
                const auto& oa = kfa->observations[ia];
                const auto& ob = kfb->observations[ib];
                const unsigned sa = camera_.effectiveSensor(oa.sensor, kfa->mono_camera_index);
                const unsigned sb = camera_.effectiveSensor(ob.sensor, kfb->mono_camera_index);
                const SE3 pose_a = kf_obs_pose(*kfa, sa);
                const SE3 pose_b = kf_obs_pose(*kfb, sb);
                if (lma != 0) {
                    if (const auto lm = map_.getLandmark(lma)) {
                        Eigen::Vector2d uv;
                        if (proj_cam.projectRig(sb, pose_b * lm->position, uv, true) &&
                            (uv - ob.pixel).squaredNorm() <= 6.25)
                            ++pair_inliers;
                    }
                } else if (lmb != 0) {
                    if (const auto lm = map_.getLandmark(lmb)) {
                        Eigen::Vector2d uv;
                        if (proj_cam.projectRig(sa, pose_a * lm->position, uv, true) &&
                            (uv - oa.pixel).squaredNorm() <= 6.25)
                            ++pair_inliers;
                    }
                } else {
                    const auto tri = triangulateRigObservations(
                        pose_a, kf_obs_origin(oa), kf_obs_dir(oa),
                        pose_b, kf_obs_origin(ob), kf_obs_dir(ob));
                    if (tri.valid) {
                        const double par_deg =
                            std::acos(std::clamp(tri.cos_parallax, -1.0, 1.0)) * kRadToDeg;
                        Eigen::Vector2d uva, uvb;
                        const double min_inlier_par = is_rig ? 0.8 : 0.40;
                        if (par_deg >= min_inlier_par && par_deg <= 160.0 &&
                            proj_cam.projectRig(sa, pose_a * tri.position, uva, true) &&
                            proj_cam.projectRig(sb, pose_b * tri.position, uvb, true) &&
                            (uva - oa.pixel).squaredNorm() <= kRetriGateSq &&
                            (uvb - ob.pixel).squaredNorm() <= kRetriGateSq)
                            ++pair_inliers;
                    }
                }
            }
            if (pair_inliers < 10)
                continue;

            for (const auto& [ia, ib] : matches) {
                const uint32_t lma = kfa->landmark_ids[ia];
                const uint32_t lmb = kfb->landmark_ids[ib];
                const auto& oa = kfa->observations[ia];
                const auto& ob = kfb->observations[ib];
                const unsigned sa = camera_.effectiveSensor(oa.sensor, kfa->mono_camera_index);
                const unsigned sb = camera_.effectiveSensor(ob.sensor, kfb->mono_camera_index);
                const SE3 pose_a = kf_obs_pose(*kfa, sa);
                const SE3 pose_b = kf_obs_pose(*kfb, sb);
                if (lma != 0 && lmb == 0) {
                    if (const auto lm = map_.getLandmark(lma)) {
                        Eigen::Vector2d uv;
                        if (proj_cam.projectRig(sb, pose_b * lm->position, uv, true) &&
                            (uv - ob.pixel).squaredNorm() <= kRetriGateSq) {
                            map_.addObservation(kfb->id, uint32_t(ib), lma);
                            touched_lms.insert(lma);
                            touched_kfs.insert(kfb->id);
                            ++added_obs;
                        }
                    }
                } else if (lmb != 0 && lma == 0) {
                    if (const auto lm = map_.getLandmark(lmb)) {
                        Eigen::Vector2d uv;
                        if (proj_cam.projectRig(sa, pose_a * lm->position, uv, true) &&
                            (uv - oa.pixel).squaredNorm() <= kRetriGateSq) {
                            map_.addObservation(kfa->id, uint32_t(ia), lmb);
                            touched_lms.insert(lmb);
                            touched_kfs.insert(kfa->id);
                            ++added_obs;
                        }
                    }
                } else if (lma != 0 && lmb != 0 && lma != lmb) {
                    const auto pa = map_.getLandmark(lma);
                    const auto pb = map_.getLandmark(lmb);
                    if (pa && pb) {
                        Eigen::Vector2d uva, uvb;
                        const bool ok_a = proj_cam.projectRig(sb, pose_b * pa->position, uvb, true) &&
                                          (uvb - ob.pixel).squaredNorm() <= kRetriGateSq;
                        const bool ok_b = proj_cam.projectRig(sa, pose_a * pb->position, uva, true) &&
                                          (uva - oa.pixel).squaredNorm() <= kRetriGateSq;
                        if (ok_a && ok_b) {
                            const uint32_t keep = pa->observations.size() >= pb->observations.size() ? lma : lmb;
                            const uint32_t drop = (keep == lma) ? lmb : lma;
                            map_.replaceLandmark(drop, keep);
                            touched_lms.insert(keep);
                            touched_kfs.insert(kfa->id);
                            touched_kfs.insert(kfb->id);
                            ++merged_lms;
                        }
                    }
                } else if (lma == 0 && lmb == 0) {
                    const auto tri = triangulateRigObservations(
                        pose_a, kf_obs_origin(oa), kf_obs_dir(oa),
                        pose_b, kf_obs_origin(ob), kf_obs_dir(ob));
                    if (!tri.valid || !tri.position.allFinite())
                        continue;
                    const double par_deg =
                        std::acos(std::clamp(tri.cos_parallax, -1.0, 1.0)) * kRadToDeg;
                    if (par_deg < 0.40 || par_deg > 160.0)
                        continue;
                    Eigen::Vector2d uva, uvb;
                    if (!proj_cam.projectRig(sa, pose_a * tri.position, uva, true) ||
                        !proj_cam.projectRig(sb, pose_b * tri.position, uvb, true))
                        continue;
                    if ((uva - oa.pixel).squaredNorm() > kRetriGateSq ||
                        (uvb - ob.pixel).squaredNorm() > kRetriGateSq)
                        continue;
                    auto lm = map_.createLandmark(tri.position, kfa->id, oa.color);
                    map_.addObservation(kfa->id, uint32_t(ia), lm->id);
                    map_.addObservation(kfb->id, uint32_t(ib), lm->id);
                    touched_lms.insert(lm->id);
                    touched_kfs.insert(kfa->id);
                    touched_kfs.insert(kfb->id);
                    ++new_lms;
                }
            }
        }

        // Part 3: Multi-view refine & strictly filter all newly created / grown tracks.
        size_t part3_removed_obs = 0;
        size_t part3_erased_lms = 0;
        if (!touched_lms.empty()) {
            std::vector<uint32_t> touched_vec(touched_lms.begin(), touched_lms.end());
            filter_and_refine_landmarks(touched_vec, retri_gate, 0.8, 0.35, part3_removed_obs, part3_erased_lms);
        }
        for (const uint32_t id : touched_kfs)
            map_.updateCovisibility(id);
        map_.bumpGeometryVersion();

        if (config_.quiet_logs) {
            LOG_DEBUG("Post-BA filter & retriangulation: pruned {} obs / {} lms, created {} new lms, +{} track obs, merged {} lms (kept {} total lms across {} wide+near pairs)",
                      part1_removed_obs + part3_removed_obs, part1_erased_lms + part3_erased_lms,
                      new_lms, added_obs, merged_lms, map_.numLandmarks(), candidates.size());
        } else {
            LOG_INFO("Post-BA filter & retriangulation: pruned {} obs / {} lms, created {} new lms, +{} track obs, merged {} lms (kept {} total lms across {} wide+near pairs)",
                     part1_removed_obs + part3_removed_obs, part1_erased_lms + part3_erased_lms,
                     new_lms, added_obs, merged_lms, map_.numLandmarks(), candidates.size());
        }
        return new_lms + added_obs + merged_lms;
    }

    BaStats SlamEngine::refineSoftRigPerSensorPoses(const double budget_seconds,
                                                    const bool refine_intrinsics,
                                                    const double outlier_chi2) {
        BaStats result;
        if (!camera_.isMultiCameraRig() || camera_.sensorCount() < 2 || !(budget_seconds > 0.25) ||
            stop_.stop_requested()) {
            return result;
        }

        const unsigned n_sensors = camera_.sensorCount();
        std::vector<unsigned> active_sensors;
        active_sensors.reserve(n_sensors);
        std::vector<int> sensor_to_slot(n_sensors, -1);
        for (unsigned s = 0; s < n_sensors; ++s) {
            if (camera_.usesSensor(s)) {
                sensor_to_slot[s] = int(active_sensors.size());
                active_sensors.push_back(s);
            }
        }
        if (active_sensors.size() < 2)
            return result;
        const unsigned s0 = active_sensors.front();
        const size_t n_active = active_sensors.size();

        std::vector<std::shared_ptr<Keyframe>> ordered_kfs;
        std::vector<BaPose> ba_poses;
        std::vector<SE3> init_sensor_poses;
        std::vector<BaPoint> ba_points;
        std::vector<BaEdge> ba_edges;
        std::vector<size_t> pose_obs_count;
        std::vector<double> pre_errs;

        const CameraModel per_sensor_cam = camera_.asPerSensorMonoModel();
        {
            std::lock_guard lock(map_.mutex);
            std::unordered_map<uint32_t, size_t> kf_to_idx;
            ordered_kfs.reserve(map_.keyframe_order.size());
            for (const uint32_t id : map_.keyframe_order) {
                const auto kf = map_.getKeyframe(id);
                if (!kf || kf->erased)
                    continue;
                kf_to_idx[kf->id] = ordered_kfs.size();
                ordered_kfs.push_back(kf);
            }
            if (ordered_kfs.size() < 3)
                return result;

            const size_t total_poses = ordered_kfs.size() * n_active;
            ba_poses.reserve(total_poses);
            init_sensor_poses.reserve(total_poses);
            pose_obs_count.assign(total_poses, 0);
            for (size_t ki = 0; ki < ordered_kfs.size(); ++ki) {
                const auto& kf = ordered_kfs[ki];
                for (size_t si = 0; si < n_active; ++si) {
                    const unsigned s = active_sensors[si];
                    SE3 pose_sw;
                    if (s < kf->sensor_poses_cw.size() && kf->sensor_poses_cw[s].R.allFinite() &&
                        kf->sensor_poses_cw[s].t.allFinite()) {
                        pose_sw = kf->sensor_poses_cw[s];
                    } else if (s < kf->sensor_subframe_R.size() && kf->sensor_subframe_R[s].allFinite()) {
                        const Eigen::Matrix3d& dR = kf->sensor_subframe_R[s];
                        pose_sw = SE3{dR * camera_.R_sr(s) * kf->pose_cw.R,
                                      dR * (camera_.R_sr(s) * kf->pose_cw.t + camera_.t_sr(s))};
                    } else {
                        pose_sw = SE3{camera_.R_sr(s) * kf->pose_cw.R,
                                      camera_.R_sr(s) * kf->pose_cw.t + camera_.t_sr(s)};
                    }
                    const bool fixed = (ki == 0 && si == 0);
                    ba_poses.push_back({kf->id, pose_sw, fixed});
                    init_sensor_poses.push_back(pose_sw);
                }
            }

            constexpr double kPreGateSq = 225.0; // 15 px gate preserves flexed / slightly miscalibrated rig obs
            ba_points.reserve(map_.landmarks.size());
            ba_edges.reserve(map_.landmarks.size() * 4);
            pre_errs.reserve(map_.landmarks.size() * 4);
            for (const auto& [lm_id, lm] : map_.landmarks) {
                if (!lm || lm->erased || lm->observations.size() < 2 || !lm->position.allFinite())
                    continue;
                const int pt_idx = int(ba_points.size());
                const size_t edges_before = ba_edges.size();
                for (const auto& [okf_id, obs_idx] : lm->observations) {
                    const auto kit = kf_to_idx.find(okf_id);
                    if (kit == kf_to_idx.end())
                        continue;
                    const size_t ki = kit->second;
                    const auto& kf = ordered_kfs[ki];
                    if (obs_idx >= kf->observations.size())
                        continue;
                    const auto& obs = kf->observations[obs_idx];
                    if (obs.sensor >= n_sensors)
                        continue;
                    const int slot = sensor_to_slot[obs.sensor];
                    if (slot < 0)
                        continue;
                    const int pose_idx = int(ki * n_active + size_t(slot));
                    Eigen::Vector2d uv;
                    if (!per_sensor_cam.projectRig(obs.sensor, ba_poses[size_t(pose_idx)].pose_cw * lm->position, uv, false))
                        continue;
                    const double e2 = (uv - obs.pixel).squaredNorm();
                    if (!std::isfinite(e2) || e2 > kPreGateSq)
                        continue;
                    const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
                    ba_edges.push_back({pose_idx, pt_idx, obs_idx, obs.sensor, obs.pixel, iv, false});
                    ++pose_obs_count[size_t(pose_idx)];
                    pre_errs.push_back(std::sqrt(e2));
                }
                if (ba_edges.size() - edges_before >= 2) {
                    ba_points.push_back({lm_id, lm->position, false});
                } else {
                    for (size_t ei = edges_before; ei < ba_edges.size(); ++ei)
                        --pose_obs_count[size_t(ba_edges[ei].pose_idx)];
                    ba_edges.resize(edges_before);
                    pre_errs.resize(edges_before);
                }
            }
        }

        if (ba_points.size() < 30 || ba_edges.size() < 120 || pre_errs.empty())
            return result;

        std::nth_element(pre_errs.begin(), pre_errs.begin() + pre_errs.size() / 2, pre_errs.end());
        const double pre_med_px = pre_errs[pre_errs.size() / 2];
        const size_t pre_edge_count = ba_edges.size();

        const double max_b = std::max(camera_.maxPairwiseBaseline(), 0.05);
        std::vector<BaRelRotPrior> rel_rot_priors;
        std::vector<BaDistPrior> dist_priors;
        std::vector<BaPosPrior> pos_priors;
        std::vector<BaAbsRotPrior> abs_rot_priors;
        rel_rot_priors.reserve(ordered_kfs.size() * (n_active - 1));
        dist_priors.reserve(ordered_kfs.size() * (n_active * (n_active - 1) / 2));

        for (size_t ki = 0; ki < ordered_kfs.size(); ++ki) {
            const int p0 = int(ki * n_active);
            for (size_t si1 = 0; si1 < n_active; ++si1) {
                const unsigned s1 = active_sensors[si1];
                const int p1 = int(ki * n_active + si1);
                for (size_t si2 = si1 + 1; si2 < n_active; ++si2) {
                    const unsigned s2 = active_sensors[si2];
                    const double b = camera_.baseline(s1, s2);
                    if (b > 1e-4) {
                        const double sigma_d = std::clamp(0.04 * b, 0.012, 0.04);
                        dist_priors.push_back({p1, int(ki * n_active + si2), b, 1.0 / (sigma_d * sigma_d)});
                    }
                }
                if (si1 > 0) {
                    const auto& sub_R = ordered_kfs[ki]->sensor_subframe_R;
                    const Eigen::Matrix3d R_sr0 =
                        (s0 < sub_R.size() && sub_R[s0].allFinite())
                            ? Eigen::Matrix3d(sub_R[s0] * camera_.R_sr(s0))
                            : camera_.R_sr(s0);
                    const Eigen::Matrix3d R_sr1 =
                        (s1 < sub_R.size() && sub_R[s1].allFinite())
                            ? Eigen::Matrix3d(sub_R[s1] * camera_.R_sr(s1))
                            : camera_.R_sr(s1);
                    const Eigen::Matrix3d R_rel = R_sr1 * R_sr0.transpose();
                    const bool well_observed = (pose_obs_count[size_t(p1)] >= 25 && pose_obs_count[size_t(p0)] >= 25);
                    const double sigma_rot_rad = (well_observed ? 3.5 : 0.40) * kDegToRad;
                    rel_rot_priors.push_back(
                        {p0, p1, R_rel, 1.0 / (sigma_rot_rad * sigma_rot_rad), 3.0});
                }
                if (pose_obs_count[size_t(p1)] < 25) {
                    const double sigma_pos = std::clamp(0.05 * max_b, 0.015, 0.05);
                    pos_priors.push_back(
                        {p1, init_sensor_poses[size_t(p1)].center(), 1.0 / (sigma_pos * sigma_pos), 3.0});
                    const double sigma_abs_rad = 0.5 * kDegToRad;
                    abs_rot_priors.push_back(
                        {p1, init_sensor_poses[size_t(p1)].R, 1.0 / (sigma_abs_rad * sigma_abs_rad), 3.0});
                }
            }
        }

        const bool opt_intr = refine_intrinsics && ordered_kfs.size() >= 10 && ba_points.size() >= 200;
        BaOptions ba_opts;
        ba_opts.max_iterations = opt_intr ? 30 : 25;
        ba_opts.second_pass_iterations = 10;
        ba_opts.huber_delta_px = 2.447;
        ba_opts.outlier_chi2 = outlier_chi2;
        ba_opts.budget_seconds = budget_seconds;
        ba_opts.initial_lambda = 1e-4;
        ba_opts.reject_outliers = true;
        ba_opts.optimize_mono_intrinsics = opt_intr;
        ba_opts.optimize_principal_point = opt_intr;
        ba_opts.optimize_distortion = opt_intr;
        if (opt_intr)
            ba_opts.optimize_mono_camera_indices = active_sensors;

        CameraModel refined_per_sensor_cam = per_sensor_cam;
        result = optimizeBundleAdjustment(
            per_sensor_cam, ba_poses, ba_points, ba_edges, rel_rot_priors, ba_opts, stop_,
            opt_intr ? &refined_per_sensor_cam : nullptr,
            pos_priors, abs_rot_priors, dist_priors);
        if (!result.applied)
            return result;

        // Guard refined per-sensor intrinsics tightly around the prior calibration.
        CameraModel eval_cam = per_sensor_cam;
        std::vector<bool> intr_updated(n_sensors, false);
        std::vector<Calibration> accepted_cals(n_sensors);
        for (unsigned s = 0; s < n_sensors; ++s)
            accepted_cals[s] = camera_.multiCameraSensorCalibration(s);
        if (opt_intr) {
            for (const unsigned s : active_sensors) {
                const Calibration& c_old = per_sensor_cam.monoCalibration(s);
                const Calibration& c_new = refined_per_sensor_cam.monoCalibration(s);
                const double f_old = 0.5 * (c_old.fx + c_old.fy);
                const double f_new = 0.5 * (c_new.fx + c_new.fy);
                const bool ok =
                    std::isfinite(f_new) && std::isfinite(c_new.cx) && std::isfinite(c_new.cy) &&
                    std::isfinite(c_new.k[0]) && std::isfinite(c_new.k[1]) &&
                    f_old > 10.0 && std::abs(f_new - f_old) <= 0.12 * f_old &&
                    std::abs(c_new.cx - c_old.cx) <= 0.04 * double(std::max(1, c_old.width)) &&
                    std::abs(c_new.cy - c_old.cy) <= 0.04 * double(std::max(1, c_old.height));
                if (ok && (std::abs(f_new - f_old) > 1e-3 || std::abs(c_new.cx - c_old.cx) > 1e-3 ||
                           std::abs(c_new.cy - c_old.cy) > 1e-3 || std::abs(c_new.k[0] - c_old.k[0]) > 1e-5 ||
                           std::abs(c_new.k[1] - c_old.k[1]) > 1e-5)) {
                    accepted_cals[s] = c_new;
                    eval_cam.setMonoCalibration(c_new, s);
                    intr_updated[s] = true;
                }
            }
        }

        // Count per-pose non-outlier observations after optimization.
        std::vector<size_t> pose_inliers(ba_poses.size(), 0);
        for (const auto& e : ba_edges) {
            if (!e.outlier && !ba_points[size_t(e.point_idx)].outlier)
                ++pose_inliers[size_t(e.pose_idx)];
        }

        // Estimate refined static rig extrinsics (R_sr, t_sr) from well-observed keyframes.
        std::vector<Eigen::Matrix3d> refined_R_sr(n_sensors);
        std::vector<Eigen::Vector3d> refined_t_sr(n_sensors);
        std::vector<bool> extr_updated(n_sensors, false);
        for (unsigned s = 0; s < n_sensors; ++s) {
            refined_R_sr[s] = camera_.R_sr(s);
            refined_t_sr[s] = camera_.t_sr(s);
        }
        for (size_t si = 1; si < n_active; ++si) {
            const unsigned s = active_sensors[si];
            Eigen::Matrix3d R_sum = Eigen::Matrix3d::Zero();
            std::vector<double> tx, ty, tz;
            size_t count = 0;
            for (size_t ki = 0; ki < ordered_kfs.size(); ++ki) {
                const size_t p0 = ki * n_active;
                const size_t ps = ki * n_active + si;
                if (pose_inliers[p0] < 25 || pose_inliers[ps] < 25)
                    continue;
                const SE3& T0 = ba_poses[p0].pose_cw;
                const SE3& Ts = ba_poses[ps].pose_cw;
                if (!T0.R.allFinite() || !T0.t.allFinite() || !Ts.R.allFinite() || !Ts.t.allFinite())
                    continue;
                const Eigen::Matrix3d R_rel = Ts.R * T0.R.transpose();
                const Eigen::Vector3d t_rel = Ts.t - R_rel * T0.t;
                R_sum += R_rel;
                tx.push_back(t_rel.x());
                ty.push_back(t_rel.y());
                tz.push_back(t_rel.z());
                ++count;
            }
            if (count >= 5) {
                Eigen::JacobiSVD<Eigen::Matrix3d> svd(R_sum, Eigen::ComputeFullU | Eigen::ComputeFullV);
                Eigen::Matrix3d R_avg = svd.matrixU() * svd.matrixV().transpose();
                if (R_avg.determinant() < 0.0) {
                    Eigen::Matrix3d U = svd.matrixU();
                    U.col(2) *= -1.0;
                    R_avg = U * svd.matrixV().transpose();
                }
                auto med = [](std::vector<double>& v) {
                    const size_t m = v.size() / 2;
                    std::nth_element(v.begin(), v.begin() + m, v.end());
                    return v[m];
                };
                const Eigen::Vector3d t_med(med(tx), med(ty), med(tz));
                const Eigen::Matrix3d R_sr_cand = R_avg * camera_.R_sr(s0);
                const Eigen::Vector3d t_sr_cand = R_avg * camera_.t_sr(s0) + t_med;
                const double rot_shift_deg =
                    Eigen::AngleAxisd(R_sr_cand * camera_.R_sr(s).transpose()).angle() * kRadToDeg;
                const double b_nom = std::max(camera_.baseline(s0, s), 0.1);
                const double t_shift_m = (t_sr_cand - camera_.t_sr(s)).norm();
                if (std::isfinite(rot_shift_deg) && rot_shift_deg <= 5.0 &&
                    std::isfinite(t_shift_m) && t_shift_m <= std::max(0.05, 0.15 * b_nom)) {
                    refined_R_sr[s] = R_sr_cand;
                    refined_t_sr[s] = t_sr_cand;
                    extr_updated[s] = true;
                }
            }
        }

        // Guard individual sensor poses against unconstrained drift.
        const double max_pos_dev = std::max(0.20, 0.6 * max_b);
        size_t clamped_poses = 0;
        for (size_t ki = 0; ki < ordered_kfs.size(); ++ki) {
            const size_t p0 = ki * n_active;
            if (!ba_poses[p0].pose_cw.R.allFinite() || !ba_poses[p0].pose_cw.t.allFinite())
                ba_poses[p0].pose_cw = init_sensor_poses[p0];
            const SE3& T0 = ba_poses[p0].pose_cw;
            const SE3 T_rig{camera_.R_sr(s0).transpose() * T0.R,
                            camera_.R_sr(s0).transpose() * (T0.t - camera_.t_sr(s0))};
            for (size_t si = 1; si < n_active; ++si) {
                const unsigned s = active_sensors[si];
                const size_t ps = ki * n_active + si;
                const SE3 expected_s{refined_R_sr[s] * T_rig.R,
                                     refined_R_sr[s] * T_rig.t + refined_t_sr[s]};
                const SE3& cand = ba_poses[ps].pose_cw;
                bool ok = cand.R.allFinite() && cand.t.allFinite() && pose_inliers[ps] >= 12;
                if (ok) {
                    const double rot_dev =
                        Eigen::AngleAxisd(cand.R * expected_s.R.transpose()).angle() * kRadToDeg;
                    const double pos_dev = (cand.center() - expected_s.center()).norm();
                    if (!std::isfinite(rot_dev) || rot_dev > 6.0 || !std::isfinite(pos_dev) || pos_dev > max_pos_dev)
                        ok = false;
                }
                if (!ok) {
                    ba_poses[ps].pose_cw = expected_s;
                    ++clamped_poses;
                }
            }
        }

        // Fail-closed verification: require strict median reprojection improvement and preserved inlier support.
        std::vector<double> post_errs;
        post_errs.reserve(ba_edges.size());
        for (const auto& e : ba_edges) {
            if (e.outlier || ba_points[size_t(e.point_idx)].outlier)
                continue;
            Eigen::Vector2d uv;
            if (eval_cam.projectRig(e.sensor, ba_poses[size_t(e.pose_idx)].pose_cw * ba_points[size_t(e.point_idx)].pos,
                                    uv, false)) {
                const double err = (uv - e.pixel).norm();
                if (std::isfinite(err))
                    post_errs.push_back(err);
            }
        }
        if (post_errs.size() < size_t(0.75 * double(pre_edge_count))) {
            result.applied = false;
            return result;
        }
        std::nth_element(post_errs.begin(), post_errs.begin() + post_errs.size() / 2, post_errs.end());
        const double post_med_px = post_errs[post_errs.size() / 2];
        if (!(post_med_px < pre_med_px)) {
            result.applied = false;
            return result;
        }

        // Commit updated static extrinsics, per-sensor intrinsics, per-sensor keyframe poses, and sharpened landmarks.
        bool any_intr_updated = false;
        for (unsigned s = 0; s < n_sensors; ++s) {
            if (intr_updated[s]) {
                const Calibration& c_old = camera_.multiCameraSensorCalibration(s);
                const Calibration& c_new = accepted_cals[s];
                LOG_INFO("Soft-rig intrinsics update sensor {}: f={:.2f}->{:.2f}, cx={:.2f}->{:.2f}, cy={:.2f}->{:.2f}, "
                         "k1={:.4f}->{:.4f}, k2={:.4f}->{:.4f}",
                         s, 0.5 * (c_old.fx + c_old.fy), 0.5 * (c_new.fx + c_new.fy),
                         c_old.cx, c_new.cx, c_old.cy, c_new.cy,
                         c_old.k[0], c_new.k[0], c_old.k[1], c_new.k[1]);
                camera_.setMultiCameraSensorCalibration(s, c_new);
                any_intr_updated = true;
            }
            if (extr_updated[s]) {
                const double d_rot =
                    Eigen::AngleAxisd(refined_R_sr[s] * camera_.R_sr(s).transpose()).angle() * kRadToDeg;
                const double d_t_mm = (refined_t_sr[s] - camera_.t_sr(s)).norm() * 1000.0;
                LOG_INFO("Soft-rig static extrinsic update sensor {}: dRot={:.3f} deg, dt={:.1f} mm",
                         s, d_rot, d_t_mm);
                camera_.setMultiCameraRigExtrinsics(s, refined_R_sr[s], refined_t_sr[s]);
            }
        }

        {
            std::lock_guard lock(map_.mutex);
            for (size_t ki = 0; ki < ordered_kfs.size(); ++ki) {
                auto& kf = ordered_kfs[ki];
                const SE3& T0 = ba_poses[ki * n_active].pose_cw;
                const SE3 T_rig{camera_.R_sr(s0).transpose() * T0.R,
                                camera_.R_sr(s0).transpose() * (T0.t - camera_.t_sr(s0))};
                kf->pose_cw = T_rig;
                kf->sensor_poses_cw.resize(n_sensors);
                for (unsigned s = 0; s < n_sensors; ++s) {
                    const int slot = sensor_to_slot[s];
                    if (slot >= 0) {
                        kf->sensor_poses_cw[s] = ba_poses[ki * n_active + size_t(slot)].pose_cw;
                    } else {
                        kf->sensor_poses_cw[s] = SE3{camera_.R_sr(s) * T_rig.R,
                                                     camera_.R_sr(s) * T_rig.t + camera_.t_sr(s)};
                    }
                }
                for (auto& obs : kf->observations) {
                    if (obs.sensor < n_sensors) {
                        if (any_intr_updated) {
                            if (const auto b = camera_.unprojectSensor(obs.sensor, obs.pixel))
                                obs.bearing_sensor = *b;
                        }
                        obs.rig_origin = camera_.sensorOriginInRig(obs.sensor);
                        obs.rig_dir = (camera_.R_sr(obs.sensor).transpose() * obs.bearing_sensor).normalized();
                    }
                }
                map_.markKeyframePoseDirty(kf->id);
            }
            for (const auto& xp : ba_points) {
                if (xp.outlier)
                    continue;
                if (auto lm = map_.getLandmark(xp.lm_id); lm && !lm->erased && xp.pos.allFinite()) {
                    lm->position = xp.pos;
                    map_.dirty_landmarks.insert(lm->id);
                }
            }
            for (const auto& e : ba_edges) {
                if (e.outlier)
                    map_.removeObservation(ba_poses[size_t(e.pose_idx)].kf_id, e.obs_idx);
            }
            for (const auto& xp : ba_points) {
                if (auto lm = map_.getLandmark(xp.lm_id); lm && !lm->erased) {
                    if (lm->observations.size() < 2) {
                        map_.eraseLandmark(xp.lm_id, 2);
                    } else {
                        map_.updateLandmarkGeometry(*lm);
                    }
                }
            }
            map_.advanceWarpEpoch();
            map_.publication_reset = true;
            map_.bumpGeometryVersion();
        }

        LOG_INFO("Soft-rig per-sensor BA: {} KFs x {} sensors, median reproj {:.2f}px -> {:.2f}px (inliers {}/{}, clamped {})",
                 ordered_kfs.size(), n_active, pre_med_px, post_med_px,
                 post_errs.size(), pre_edge_count, clamped_poses);
        return result;
    }

    namespace {
        void appendConsecutiveRelRotPriors(const std::vector<std::shared_ptr<Keyframe>>& ordered_kfs,
                                           std::vector<BaRelRotPrior>& rot_priors,
                                           const bool vi_active = false,
                                           const uint32_t vi_clip_id = 0,
                                           const ImuMeasurements* vi_imu_src = nullptr,
                                           const Eigen::Vector3d& vi_gyro_bias = Eigen::Vector3d::Zero(),
                                           const double vi_timeshift_s = 0.0,
                                           const double vi_base_rot_sig = 0.005,
                                           const Eigen::Matrix3d& R_vi_delta = Eigen::Matrix3d::Identity()) {
            for (size_t i = 1; i < ordered_kfs.size(); ++i) {
                const auto& ka = ordered_kfs[i - 1];
                const auto& kb = ordered_kfs[i];
                if (ka->clip_id != kb->clip_id)
                    continue;
                if (!ka->motion.rotation_enabled || !kb->motion.rotation_enabled)
                    continue;
                if (kb->timestamp - ka->timestamp > 1.5)
                    continue;
                const bool use_vi_cal =
                    vi_active && ka->clip_id == vi_clip_id && kb->motion.source.get() == vi_imu_src;
                const auto interval =
                    use_vi_cal ? integrateRelativeRotation(ka->motion, kb->motion, vi_gyro_bias, 2.0, vi_timeshift_s)
                               : integrateRelativeRotation(ka->motion, kb->motion);
                if (!interval)
                    continue;
                double sigma = std::max(0.004, interval->sigma_rad);
                double mult = 1.0;
                Eigen::Matrix3d R_ji = interval->current_from_previous;
                if (use_vi_cal) {
                    sigma = std::hypot(vi_base_rot_sig, 0.0007 * std::sqrt(interval->dt));
                    mult = 25.0;
                    R_ji = R_vi_delta * R_ji * R_vi_delta.transpose();
                } else if (kb->motion.source && kb->motion.source->has_calibrated_accel) {
                    sigma = std::max(0.012, interval->sigma_rad);
                }
                rot_priors.push_back(
                    {int(i - 1), int(i), R_ji, mult / (sigma * sigma), 2.5 * std::sqrt(mult)});
            }
        }

        // Anchor every connected component in monocular BA that lacks sufficient per-component GPS
        // coverage (never leaving a GPS-less disconnected component unanchored just because another
        // component has GPS priors).
        std::vector<std::vector<int>> anchorMonocularBaComponents(std::vector<BaPose>& ba_poses,
                                                                  const std::vector<BaPoint>& ba_points,
                                                                  const std::vector<BaEdge>& ba_edges,
                                                                  const std::vector<uint32_t>& pose_clips,
                                                                  const std::vector<BaPosPrior>& pos_priors,
                                                                  std::vector<BaDistPrior>& dist_priors,
                                                                  const bool opt_mono_intrinsics) {
            const size_t n_kf = ba_poses.size();
            if (n_kf == 0)
                return {};
            std::vector<int> uf(n_kf);
            std::iota(uf.begin(), uf.end(), 0);
            auto uf_find = [&](int x) {
                while (uf[x] != x) {
                    uf[x] = uf[uf[x]];
                    x = uf[x];
                }
                return x;
            };
            std::vector<int> pt_first(ba_points.size(), -1);
            std::vector<int> pose_edges(n_kf, 0);
            for (const auto& e : ba_edges) {
                if (e.outlier || e.pose_idx < 0 || size_t(e.pose_idx) >= n_kf ||
                    e.point_idx < 0 || size_t(e.point_idx) >= ba_points.size())
                    continue;
                ++pose_edges[size_t(e.pose_idx)];
                int& fp = pt_first[size_t(e.point_idx)];
                if (fp < 0) {
                    fp = e.pose_idx;
                } else {
                    const int ra = uf_find(fp);
                    const int rb = uf_find(e.pose_idx);
                    if (ra != rb)
                        uf[rb] = ra;
                }
            }
            for (size_t i = 0; i < n_kf; ++i) {
                if (pose_edges[i] < 12)
                    ba_poses[i].fixed = true;
            }
            std::unordered_map<int, std::vector<int>> comp_map;
            for (size_t i = 0; i < n_kf; ++i)
                comp_map[uf_find(int(i))].push_back(int(i));

            std::unordered_map<int, size_t> comp_gps_count;
            for (const auto& pp : pos_priors) {
                if (pp.pose_idx >= 0 && size_t(pp.pose_idx) < n_kf)
                    ++comp_gps_count[uf_find(pp.pose_idx)];
            }

            std::vector<std::pair<int, std::vector<int>>> comps;
            comps.reserve(comp_map.size());
            for (auto& [root, members] : comp_map) {
                std::sort(members.begin(), members.end());
                comps.emplace_back(root, std::move(members));
            }
            std::sort(comps.begin(), comps.end(), [](const auto& a, const auto& b) {
                return a.second.front() < b.second.front();
            });

            std::vector<double> steps;
            for (size_t i = 1; i < n_kf; ++i) {
                if (pose_clips[i] == pose_clips[i - 1]) {
                    const double d = (ba_poses[i].pose_cw.center() - ba_poses[i - 1].pose_cw.center()).norm();
                    if (std::isfinite(d) && d > 1e-6)
                        steps.push_back(d);
                }
            }
            const double med_b = steps.empty() ? 0.1 : std::max(1e-4, medianOf(std::move(steps)));

            std::vector<std::vector<int>> independent_groups;
            for (auto& [root, members] : comps) {
                if (members.empty())
                    continue;
                if (comp_gps_count[root] >= 10)
                    continue;
                const int anchor_a = *std::max_element(
                    members.begin(), members.end(), [&](int x, int y) {
                        if (pose_edges[size_t(x)] != pose_edges[size_t(y)])
                            return pose_edges[size_t(x)] < pose_edges[size_t(y)];
                        return x > y; // prefer smaller index on tie
                    });
                ba_poses[size_t(anchor_a)].fixed = true;
                if (members.size() >= 2) {
                    const Eigen::Vector3d c0 = ba_poses[size_t(anchor_a)].pose_cw.center();
                    std::sort(members.begin(), members.end(), [&](int x, int y) {
                        const int dx = std::abs(x - anchor_a);
                        const int dy = std::abs(y - anchor_a);
                        return dx != dy ? dx < dy : x < y;
                    });
                    int anchor_b = members.back();
                    double d_ab = (ba_poses[size_t(anchor_b)].pose_cw.center() - c0).norm();
                    for (size_t k = 1; k < members.size(); ++k) {
                        const int idx = members[k];
                        const double d = (ba_poses[size_t(idx)].pose_cw.center() - c0).norm();
                        if (std::isfinite(d) && d >= med_b) {
                            anchor_b = idx;
                            d_ab = d;
                            break;
                        }
                    }
                    if (opt_mono_intrinsics && std::isfinite(d_ab) && d_ab > 1e-5) {
                        const double sig_d = std::max(1e-4, 0.01 * d_ab);
                        dist_priors.push_back({anchor_a, anchor_b, d_ab, 1.0 / (sig_d * sig_d)});
                    } else {
                        ba_poses[size_t(anchor_b)].fixed = true;
                    }
                    if (comps.size() > 1)
                        independent_groups.push_back(std::move(members));
                }
            }
            return independent_groups;
        }

        struct LandmarkSnapshotObs {
            uint32_t kf_id = 0;
            uint32_t obs_idx = 0;
            Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
            double inv_var = 1.0;
        };

        struct LandmarkSnapshot {
            uint32_t lm_id = 0;
            Eigen::Vector3d orig_pos = Eigen::Vector3d::Zero();
            std::vector<LandmarkSnapshotObs> obs;
        };

        double exactMedian(std::vector<double>& v) {
            if (v.empty())
                return 0.0;
            const size_t n = v.size();
            const size_t mid = n / 2;
            std::nth_element(v.begin(), v.begin() + mid, v.end());
            const double hi = v[mid];
            if ((n & 1u) != 0)
                return hi;
            const double lo = *std::max_element(v.begin(), v.begin() + mid);
            return 0.5 * (lo + hi);
        }

        struct HrKfData {
            uint32_t kf_id = 0;
            uint32_t clip_id = 0;
            std::shared_ptr<Keyframe> orig;
            SE3 pose_cw;
            Eigen::Vector3d center = Eigen::Vector3d::Zero();
            Eigen::Vector3d z_dir = Eigen::Vector3d::UnitZ();
            int extract_width = 0;
            int extract_height = 0;
            std::vector<Eigen::Vector2d> pixels;
            std::vector<float> sigmas;
            std::vector<uint8_t> descriptors;
        };

        struct VoxelKey {
            int64_t x = 0;
            int64_t y = 0;
            int64_t z = 0;
            bool operator==(const VoxelKey& o) const = default;
        };

        struct VoxelKeyHash {
            size_t operator()(const VoxelKey& k) const noexcept {
                uint64_t h = static_cast<uint64_t>(k.x) * 73856093ULL;
                h ^= static_cast<uint64_t>(k.y) * 19349663ULL;
                h ^= static_cast<uint64_t>(k.z) * 83492791ULL;
                return static_cast<size_t>(h ^ (h >> 33));
            }
        };

        bool selectHighResCandidatePairs(const std::vector<HrKfData>& hr_kfs,
                                         const std::unordered_map<uint32_t, size_t>& kf_id_to_hr,
                                         const SlamMap& map,
                                         const bool is_fisheye,
                                         const double median_depth,
                                         const std::stop_token& stop,
                                         const std::chrono::steady_clock::time_point deadline,
                                         std::vector<std::pair<uint32_t, uint32_t>>& cand_pairs) {
            cand_pairs.clear();
            const size_t n_kf = hr_kfs.size();
            const size_t kMaxHrPairs = std::clamp<size_t>(n_kf * 26, 3200, 8000);
            cand_pairs.reserve(kMaxHrPairs);
            std::unordered_set<uint64_t> seen_pairs;
            seen_pairs.reserve(kMaxHrPairs * 2);
            std::vector<uint32_t> kf_deg(n_kf, 0);
            auto try_add_pair = [&](size_t a, size_t b, uint32_t max_deg, size_t limit) -> bool {
                if (a == b || cand_pairs.size() >= limit)
                    return false;
                if (a > b)
                    std::swap(a, b);
                if (max_deg > 0 && (kf_deg[a] >= max_deg || kf_deg[b] >= max_deg))
                    return false;
                const uint64_t key = (uint64_t(a) << 32) | uint64_t(b);
                if (!seen_pairs.insert(key).second)
                    return false;
                cand_pairs.emplace_back(static_cast<uint32_t>(a), static_cast<uint32_t>(b));
                ++kf_deg[a];
                ++kf_deg[b];
                return true;
            };
            auto is_aborted = [&]() {
                return stop.stop_requested() ||
                       (deadline != std::chrono::steady_clock::time_point::max() &&
                        std::chrono::steady_clock::now() >= deadline);
            };

            // 1. Temporal chain (i+1..i+5 within same clip) for unbroken local tracks.
            for (size_t i = 0; i < n_kf; ++i) {
                for (size_t j = i + 1; j < std::min(n_kf, i + 6); ++j) {
                    if (hr_kfs[i].clip_id == hr_kfs[j].clip_id)
                        try_add_pair(i, j, 0, kMaxHrPairs);
                }
            }
            // 2. Existing strong covisibility neighbors and loop edges from the converged tracking map.
            {
                std::lock_guard lock(map.mutex);
                for (size_t i = 0; i < n_kf; ++i) {
                    const auto& okf = *hr_kfs[i].orig;
                    std::vector<uint32_t> sorted_loops(okf.loop_edges.begin(), okf.loop_edges.end());
                    std::sort(sorted_loops.begin(), sorted_loops.end());
                    for (const uint32_t lid : sorted_loops) {
                        if (const auto it = kf_id_to_hr.find(lid); it != kf_id_to_hr.end())
                            try_add_pair(i, it->second, 0, kMaxHrPairs);
                    }
                    std::vector<std::pair<int, size_t>> covs;
                    covs.reserve(okf.covisibility.size());
                    for (const auto& [nid, weight] : okf.covisibility) {
                        if (weight < 18)
                            continue;
                        if (const auto it = kf_id_to_hr.find(nid); it != kf_id_to_hr.end())
                            covs.emplace_back(weight, it->second);
                    }
                    std::sort(covs.begin(), covs.end(), [](const auto& x, const auto& y) {
                        return x.first != y.first ? x.first > y.first : x.second < y.second;
                    });
                    for (size_t k = 0; k < std::min<size_t>(10, covs.size()); ++k)
                        try_add_pair(i, covs[k].second, 24, kMaxHrPairs);
                }
            }
            if (is_aborted())
                return false;

            // 3. Sub-quadratic 3D spatial voxel hash for balanced near-revisit and wide-baseline pairs.
            struct GeoPair {
                uint32_t a = 0;
                uint32_t b = 0;
                double score = 0.0;
            };
            auto geo_cmp = [](const GeoPair& x, const GeoPair& y) {
                if (x.score != y.score)
                    return x.score < y.score;
                if (x.a != y.a)
                    return x.a < y.a;
                return x.b < y.b;
            };
            const double max_geo_dist = 3.5 * median_depth;
            const double ideal_wide = 0.85 * median_depth;
            const double cell_size = std::max(0.25, max_geo_dist);
            const double inv_cell = 1.0 / cell_size;
            auto to_voxel = [inv_cell](const Eigen::Vector3d& p) -> VoxelKey {
                return {static_cast<int64_t>(std::floor(p.x() * inv_cell)),
                        static_cast<int64_t>(std::floor(p.y() * inv_cell)),
                        static_cast<int64_t>(std::floor(p.z() * inv_cell))};
            };
            std::unordered_map<VoxelKey, std::vector<uint32_t>, VoxelKeyHash> grid;
            grid.reserve(n_kf);
            for (size_t i = 0; i < n_kf; ++i) {
                if (hr_kfs[i].center.allFinite())
                    grid[to_voxel(hr_kfs[i].center)].push_back(static_cast<uint32_t>(i));
            }

            constexpr size_t kPerKfNear = 16;
            constexpr size_t kPerKfWide = 24;
            constexpr size_t kMaxBucketVisit = 256;
            std::vector<GeoPair> near_cands;
            std::vector<GeoPair> wide_cands;
            near_cands.reserve(std::min<size_t>(n_kf * kPerKfNear, kMaxHrPairs * 4));
            wide_cands.reserve(std::min<size_t>(n_kf * kPerKfWide, kMaxHrPairs * 6));
            std::vector<GeoPair> row_near;
            std::vector<GeoPair> row_wide;
            for (size_t i = 0; i < n_kf; ++i) {
                if ((i & 63u) == 0 && is_aborted())
                    return false;
                if (!hr_kfs[i].center.allFinite())
                    continue;
                row_near.clear();
                row_wide.clear();
                const VoxelKey base = to_voxel(hr_kfs[i].center);
                for (int64_t dx = -1; dx <= 1; ++dx) {
                    for (int64_t dy = -1; dy <= 1; ++dy) {
                        for (int64_t dz = -1; dz <= 1; ++dz) {
                            const auto git = grid.find({base.x + dx, base.y + dy, base.z + dz});
                            if (git == grid.end())
                                continue;
                            const auto& bucket = git->second;
                            const size_t stride = std::max<size_t>(1, bucket.size() / kMaxBucketVisit);
                            for (size_t bi = 0; bi < bucket.size(); bi += stride) {
                                const size_t j = bucket[bi];
                                if (std::abs(int64_t(i) - int64_t(j)) < 6)
                                    continue;
                                const double d = (hr_kfs[i].center - hr_kfs[j].center).norm();
                                if (!std::isfinite(d) || d < 1e-4 || d > max_geo_dist)
                                    continue;
                                if (!is_fisheye && hr_kfs[i].z_dir.dot(hr_kfs[j].z_dir) < 0.20)
                                    continue;
                                const uint32_t lo = static_cast<uint32_t>(std::min(i, j));
                                const uint32_t hi = static_cast<uint32_t>(std::max(i, j));
                                row_near.push_back({lo, hi, d});
                                row_wide.push_back({lo, hi, std::abs(d - ideal_wide)});
                            }
                        }
                    }
                }
                if (row_near.size() > kPerKfNear) {
                    std::nth_element(row_near.begin(), row_near.begin() + kPerKfNear, row_near.end(), geo_cmp);
                    row_near.resize(kPerKfNear);
                }
                if (row_wide.size() > kPerKfWide) {
                    std::nth_element(row_wide.begin(), row_wide.begin() + kPerKfWide, row_wide.end(), geo_cmp);
                    row_wide.resize(kPerKfWide);
                }
                near_cands.insert(near_cands.end(), row_near.begin(), row_near.end());
                wide_cands.insert(wide_cands.end(), row_wide.begin(), row_wide.end());
            }
            if (!near_cands.empty()) {
                std::sort(near_cands.begin(), near_cands.end(), geo_cmp);
                for (const auto& gp : near_cands)
                    try_add_pair(gp.a, gp.b, 26, (kMaxHrPairs * 3) / 5);
            }
            if (!wide_cands.empty()) {
                std::sort(wide_cands.begin(), wide_cands.end(), geo_cmp);
                for (const auto& gp : wide_cands)
                    try_add_pair(gp.a, gp.b, 42, (kMaxHrPairs * 9) / 10);
                for (const auto& gp : wide_cands)
                    try_add_pair(gp.a, gp.b, 56, kMaxHrPairs);
            }
            return !cand_pairs.empty() && !is_aborted();
        }

        // Bounded-VRAM chunked GPU RootSIFT matching: uploads at most kMaxChunkKfs / kMaxChunkDescBytes
        // per GPU call so peak descriptor VRAM remains bounded on long captures, and releases all host
        // descriptor buffers immediately upon completion.
        bool matchHighResPairsChunked(std::vector<HrKfData>& hr_kfs,
                                      const std::vector<std::pair<uint32_t, uint32_t>>& cand_pairs,
                                      const std::stop_token& stop,
                                      const std::chrono::steady_clock::time_point deadline,
                                      std::vector<std::vector<std::pair<int, int>>>& match_batch) {
            struct ReleaseDescsGuard {
                std::vector<HrKfData>& kfs;
                ~ReleaseDescsGuard() {
                    for (auto& hk : kfs) {
                        hk.descriptors.clear();
                        hk.descriptors.shrink_to_fit();
                    }
                }
            } release_guard{hr_kfs};

            match_batch.assign(cand_pairs.size(), {});
            if (cand_pairs.empty())
                return false;
            auto is_aborted = [&]() {
                return stop.stop_requested() ||
                       (deadline != std::chrono::steady_clock::time_point::max() &&
                        std::chrono::steady_clock::now() >= deadline);
            };
            if (is_aborted())
                return false;

            SiftMatchConfig mcfg;
            mcfg.max_ratio = 0.82f;
            mcfg.max_distance = 0.72f;
            mcfg.cross_check = true;
            mcfg.min_num_matches = 12;

            constexpr size_t kMaxChunkKfs = 320;
            constexpr size_t kMaxChunkDescBytes = 192ULL * 1024ULL * 1024ULL;
            constexpr size_t kMaxChunkPairs = 2500;
            size_t total_desc_bytes = 0;
            for (const auto& hk : hr_kfs)
                total_desc_bytes += hk.descriptors.size();

            if (hr_kfs.size() <= kMaxChunkKfs && total_desc_bytes <= kMaxChunkDescBytes &&
                cand_pairs.size() <= kMaxChunkPairs) {
                std::vector<DescriptorBatchItem> items;
                std::vector<DescriptorBatchPair> gpu_pairs;
                items.reserve(hr_kfs.size());
                gpu_pairs.reserve(cand_pairs.size());
                for (const auto& hk : hr_kfs)
                    items.push_back({hk.descriptors, static_cast<uint32_t>(hk.pixels.size())});
                for (const auto& [a, b] : cand_pairs)
                    gpu_pairs.push_back({a, b});
                match_batch = matchSiftGpuBatch(items, gpu_pairs, mcfg);
                return !is_aborted();
            }

            std::vector<int32_t> kf_to_local(hr_kfs.size(), -1);
            std::vector<uint32_t> touched_local;
            std::vector<DescriptorBatchItem> items;
            std::vector<DescriptorBatchPair> gpu_pairs;
            std::vector<size_t> orig_indices;
            size_t pi = 0;
            while (pi < cand_pairs.size()) {
                if (is_aborted())
                    return false;
                items.clear();
                gpu_pairs.clear();
                orig_indices.clear();
                touched_local.clear();
                size_t chunk_bytes = 0;
                while (pi < cand_pairs.size() && gpu_pairs.size() < kMaxChunkPairs) {
                    const auto [a, b] = cand_pairs[pi];
                    const bool need_a = kf_to_local[a] < 0;
                    const bool need_b = (b != a) && (kf_to_local[b] < 0);
                    const size_t add_kfs = (need_a ? 1u : 0u) + (need_b ? 1u : 0u);
                    const size_t add_bytes =
                        (need_a ? hr_kfs[a].descriptors.size() : 0u) + (need_b ? hr_kfs[b].descriptors.size() : 0u);
                    if (!gpu_pairs.empty() &&
                        (items.size() + add_kfs > kMaxChunkKfs || chunk_bytes + add_bytes > kMaxChunkDescBytes)) {
                        break;
                    }
                    auto map_kf = [&](const uint32_t idx) -> uint32_t {
                        int32_t& loc = kf_to_local[idx];
                        if (loc < 0) {
                            loc = static_cast<int32_t>(items.size());
                            items.push_back({hr_kfs[idx].descriptors, static_cast<uint32_t>(hr_kfs[idx].pixels.size())});
                            touched_local.push_back(idx);
                            chunk_bytes += hr_kfs[idx].descriptors.size();
                        }
                        return static_cast<uint32_t>(loc);
                    };
                    gpu_pairs.push_back({map_kf(a), map_kf(b)});
                    orig_indices.push_back(pi);
                    ++pi;
                }
                auto chunk_res = matchSiftGpuBatch(items, gpu_pairs, mcfg);
                for (size_t j = 0; j < orig_indices.size(); ++j)
                    match_batch[orig_indices[j]] = std::move(chunk_res[j]);
                for (const uint32_t idx : touched_local)
                    kf_to_local[idx] = -1;
            }
            return !is_aborted();
        }

        size_t buildHighResBaProblem(const std::vector<HrKfData>& hr_kfs,
                                     const std::vector<uint32_t>& kf_kp_offset,
                                     const std::vector<std::pair<uint32_t, uint32_t>>& cand_pairs,
                                     const std::vector<std::vector<std::pair<int, int>>>& match_batch,
                                     const std::vector<SE3>& poses_in,
                                     const CameraModel& cam_in,
                                     const double res_ratio,
                                     const double tri_gate_px,
                                     const double epi_gate_px,
                                     const double final_obs_gate_px,
                                     const double min_2view_par_deg,
                                     const size_t max_ba_pts,
                                     const size_t max_ba_obs,
                                     const std::stop_token& stop,
                                     const std::chrono::steady_clock::time_point deadline,
                                     std::vector<BaPoint>& out_points,
                                     std::vector<BaEdge>& out_edges) {
            out_points.clear();
            out_edges.clear();
            const size_t n_kf = hr_kfs.size();
            const uint32_t total_kps = kf_kp_offset[n_kf];
            std::atomic<bool> aborted{false};
            auto check_abort = [&]() {
                if (aborted.load(std::memory_order_relaxed))
                    return true;
                if (stop.stop_requested() ||
                    (deadline != std::chrono::steady_clock::time_point::max() &&
                     std::chrono::steady_clock::now() >= deadline)) {
                    aborted.store(true, std::memory_order_relaxed);
                    return true;
                }
                return false;
            };
            if (check_abort())
                return 0;

            const double focal_px = std::max(50.0, cam_in.focal(0));
            std::vector<Eigen::Vector3d> bearings(total_kps, Eigen::Vector3d::Zero());
            std::vector<uint8_t> bearing_ok(total_kps, 0);
            tbb::parallel_for(tbb::blocked_range<size_t>(0, n_kf, 4), [&](const tbb::blocked_range<size_t>& r) {
                if (check_abort())
                    return;
                for (size_t ki = r.begin(); ki < r.end(); ++ki) {
                    const uint32_t base = kf_kp_offset[ki];
                    const auto& pix = hr_kfs[ki].pixels;
                    for (size_t j = 0; j < pix.size(); ++j) {
                        if (const auto b = cam_in.unprojectSensor(0, pix[j])) {
                            bearings[base + j] = *b;
                            bearing_ok[base + j] = 1;
                        }
                    }
                }
            });
            if (aborted.load(std::memory_order_relaxed))
                return 0;

            struct VerifiedPair {
                size_t ci = 0;
                double med_err = 1e9;
                std::vector<std::pair<uint32_t, uint32_t>> matches;
            };
            std::vector<VerifiedPair> ver_pairs(cand_pairs.size());
            const double tri_gate_sq = tri_gate_px * tri_gate_px;
            tbb::parallel_for(tbb::blocked_range<size_t>(0, cand_pairs.size(), 64),
                              [&](const tbb::blocked_range<size_t>& r) {
                                  if (check_abort())
                                      return;
                                  std::vector<double> errs;
                                  for (size_t ci = r.begin(); ci < r.end(); ++ci) {
                                      if ((ci & 31u) == 0 && check_abort())
                                          return;
                                      const auto& raw = match_batch[ci];
                                      if (raw.size() < 12)
                                          continue;
                                      const auto [ia_kf, ib_kf] = cand_pairs[ci];
                                      const SE3& Ta = poses_in[ia_kf];
                                      const SE3& Tb = poses_in[ib_kf];
                                      const SE3 T_ba = Tb * Ta.inverse();
                                      const double tn = T_ba.t.norm();
                                      const Eigen::Matrix3d E =
                                          (tn > 1e-6) ? Eigen::Matrix3d(skew(T_ba.t / tn) * T_ba.R)
                                                      : Eigen::Matrix3d::Zero();
                                      const uint32_t base_a = kf_kp_offset[ia_kf];
                                      const uint32_t base_b = kf_kp_offset[ib_kf];
                                      const auto& pixa = hr_kfs[ia_kf].pixels;
                                      const auto& pixb = hr_kfs[ib_kf].pixels;

                                      auto& vp = ver_pairs[ci];
                                      vp.ci = ci;
                                      errs.clear();
                                      errs.reserve(raw.size());
                                      vp.matches.reserve(raw.size());
                                      for (const auto& [ka, kb] : raw) {
                                          const uint32_t ga = base_a + uint32_t(ka);
                                          const uint32_t gb = base_b + uint32_t(kb);
                                          if (!bearing_ok[ga] || !bearing_ok[gb])
                                              continue;
                                          const Eigen::Vector3d& ba = bearings[ga];
                                          const Eigen::Vector3d& bb = bearings[gb];
                                          double epi_px = 0.0;
                                          if (tn > 1e-6) {
                                              const Eigen::Vector3d Eba = E * ba;
                                              const Eigen::Vector3d Etbb = E.transpose() * bb;
                                              const double denom = std::sqrt(Eba.squaredNorm() + Etbb.squaredNorm());
                                              if (denom > 1e-9) {
                                                  epi_px = focal_px * std::abs(bb.dot(Eba)) / denom;
                                                  if (!std::isfinite(epi_px) || epi_px > epi_gate_px)
                                                      continue;
                                              }
                                          }
                                          const auto tri = triangulateRigObservations(
                                              Ta, Eigen::Vector3d::Zero(), ba, Tb, Eigen::Vector3d::Zero(), bb);
                                          bool ok = false;
                                          double err_score = epi_px;
                                          if (tri.valid && tri.position.allFinite()) {
                                              const double par_deg =
                                                  std::acos(std::clamp(tri.cos_parallax, -1.0, 1.0)) * kRadToDeg;
                                              Eigen::Vector2d uva, uvb;
                                              if (par_deg >= 0.35 && par_deg <= 165.0 &&
                                                  cam_in.projectRig(0, Ta * tri.position, uva, true) &&
                                                  cam_in.projectRig(0, Tb * tri.position, uvb, true)) {
                                                  const double ea2 = (uva - pixa[size_t(ka)]).squaredNorm();
                                                  const double eb2 = (uvb - pixb[size_t(kb)]).squaredNorm();
                                                  if (ea2 <= tri_gate_sq && eb2 <= tri_gate_sq) {
                                                      ok = true;
                                                      err_score = 0.5 * (std::sqrt(ea2) + std::sqrt(eb2));
                                                  }
                                              } else if (par_deg < 0.35 && ba.dot(T_ba.R.transpose() * bb) > 0.70 &&
                                                         epi_px <= 0.70 * epi_gate_px) {
                                                  ok = true;
                                                  err_score = epi_px + 0.5;
                                              }
                                          } else if (ba.dot(T_ba.R.transpose() * bb) > 0.85 &&
                                                     epi_px <= 0.60 * epi_gate_px) {
                                              ok = true;
                                              err_score = epi_px + 0.5;
                                          }
                                          if (ok) {
                                              vp.matches.emplace_back(uint32_t(ka), uint32_t(kb));
                                              errs.push_back(err_score);
                                          }
                                      }
                                      if (vp.matches.size() < 10) {
                                          vp.matches.clear();
                                      } else {
                                          vp.med_err = exactMedian(errs);
                                      }
                                  }
                              });
            if (aborted.load(std::memory_order_relaxed))
                return 0;

            // Compact conflict-free Union-Find over matched keypoints with inline singletons.
            std::vector<size_t> active_vp;
            active_vp.reserve(ver_pairs.size());
            for (size_t i = 0; i < ver_pairs.size(); ++i) {
                if (!ver_pairs[i].matches.empty())
                    active_vp.push_back(i);
            }
            if (active_vp.empty())
                return 0;
            std::sort(active_vp.begin(), active_vp.end(), [&](size_t a, size_t b) {
                if (ver_pairs[a].med_err != ver_pairs[b].med_err)
                    return ver_pairs[a].med_err < ver_pairs[b].med_err;
                return a < b;
            });

            std::vector<int32_t> kp_to_node(total_kps, -1);
            std::vector<uint32_t> node_kf;
            std::vector<uint32_t> node_kp;
            std::vector<uint32_t> uf_parent;
            std::vector<int32_t> comp_multi_idx;
            std::vector<std::vector<uint32_t>> multi_kfs;
            const size_t init_reserve = std::min<size_t>(total_kps, active_vp.size() * 32);
            node_kf.reserve(init_reserve);
            node_kp.reserve(init_reserve);
            uf_parent.reserve(init_reserve);
            comp_multi_idx.reserve(init_reserve);
            auto get_node = [&](uint32_t gid, uint32_t ki, uint32_t local_kp) -> uint32_t {
                int32_t& id = kp_to_node[gid];
                if (id < 0) {
                    id = static_cast<int32_t>(node_kf.size());
                    node_kf.push_back(ki);
                    node_kp.push_back(local_kp);
                    uf_parent.push_back(static_cast<uint32_t>(id));
                    comp_multi_idx.push_back(-1);
                }
                return static_cast<uint32_t>(id);
            };
            auto uf_find = [&](uint32_t x) {
                uint32_t r = x;
                while (uf_parent[r] != r)
                    r = uf_parent[r];
                while (uf_parent[x] != r) {
                    const uint32_t nxt = uf_parent[x];
                    uf_parent[x] = r;
                    x = nxt;
                }
                return r;
            };
            auto has_overlap_sorted = [](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
                size_t i = 0, j = 0;
                while (i < a.size() && j < b.size()) {
                    if (a[i] == b[j])
                        return true;
                    if (a[i] < b[j])
                        ++i;
                    else
                        ++j;
                }
                return false;
            };
            std::vector<uint32_t> merged_buf;
            merged_buf.reserve(128);
            for (size_t av_i = 0; av_i < active_vp.size(); ++av_i) {
                if ((av_i & 255u) == 0 && check_abort())
                    return 0;
                const auto& vp = ver_pairs[active_vp[av_i]];
                const auto [ia_kf, ib_kf] = cand_pairs[vp.ci];
                const uint32_t base_a = kf_kp_offset[ia_kf];
                const uint32_t base_b = kf_kp_offset[ib_kf];
                for (const auto& [ka, kb] : vp.matches) {
                    const uint32_t na = get_node(base_a + ka, ia_kf, ka);
                    const uint32_t nb = get_node(base_b + kb, ib_kf, kb);
                    uint32_t ra = uf_find(na);
                    uint32_t rb = uf_find(nb);
                    if (ra == rb)
                        continue;
                    const int32_t ma = comp_multi_idx[ra];
                    const int32_t mb = comp_multi_idx[rb];
                    if (ma < 0 && mb < 0) {
                        if (node_kf[ra] == node_kf[rb])
                            continue;
                        const int32_t midx = static_cast<int32_t>(multi_kfs.size());
                        if (node_kf[ra] < node_kf[rb])
                            multi_kfs.push_back({node_kf[ra], node_kf[rb]});
                        else
                            multi_kfs.push_back({node_kf[rb], node_kf[ra]});
                        comp_multi_idx[ra] = midx;
                        uf_parent[rb] = ra;
                    } else if (ma >= 0 && mb < 0) {
                        auto& va = multi_kfs[size_t(ma)];
                        const auto pos = std::lower_bound(va.begin(), va.end(), node_kf[rb]);
                        if (pos != va.end() && *pos == node_kf[rb])
                            continue;
                        va.insert(pos, node_kf[rb]);
                        uf_parent[rb] = ra;
                    } else if (ma < 0 && mb >= 0) {
                        auto& vb = multi_kfs[size_t(mb)];
                        const auto pos = std::lower_bound(vb.begin(), vb.end(), node_kf[ra]);
                        if (pos != vb.end() && *pos == node_kf[ra])
                            continue;
                        vb.insert(pos, node_kf[ra]);
                        uf_parent[ra] = rb;
                    } else {
                        auto& va = multi_kfs[size_t(ma)];
                        auto& vb = multi_kfs[size_t(mb)];
                        if (has_overlap_sorted(va, vb))
                            continue;
                        if (va.size() < vb.size()) {
                            std::swap(ra, rb);
                            merged_buf.clear();
                            merged_buf.resize(vb.size() + va.size());
                            std::merge(vb.begin(), vb.end(), va.begin(), va.end(), merged_buf.begin());
                            vb = merged_buf;
                            va.clear();
                            va.shrink_to_fit();
                            comp_multi_idx[rb] = -1;
                            uf_parent[rb] = ra;
                        } else {
                            merged_buf.clear();
                            merged_buf.resize(va.size() + vb.size());
                            std::merge(va.begin(), va.end(), vb.begin(), vb.end(), merged_buf.begin());
                            va = merged_buf;
                            vb.clear();
                            vb.shrink_to_fit();
                            comp_multi_idx[rb] = -1;
                            uf_parent[rb] = ra;
                        }
                    }
                }
            }
            multi_kfs.clear();
            multi_kfs.shrink_to_fit();
            comp_multi_idx.clear();
            comp_multi_idx.shrink_to_fit();
            kp_to_node.clear();
            kp_to_node.shrink_to_fit();

            struct RawObs {
                uint32_t kf_idx = 0;
                uint32_t kp_idx = 0;
            };
            const size_t n_nodes = node_kf.size();
            std::vector<uint32_t> root_to_track(n_nodes, std::numeric_limits<uint32_t>::max());
            std::vector<std::vector<RawObs>> raw_tracks;
            raw_tracks.reserve(n_nodes / 3);
            for (size_t ni = 0; ni < n_nodes; ++ni) {
                const uint32_t r = uf_find(static_cast<uint32_t>(ni));
                uint32_t& ti = root_to_track[r];
                if (ti == std::numeric_limits<uint32_t>::max()) {
                    ti = static_cast<uint32_t>(raw_tracks.size());
                    raw_tracks.emplace_back();
                }
                raw_tracks[ti].push_back({node_kf[ni], node_kp[ni]});
            }
            for (auto& trk : raw_tracks) {
                if (trk.size() >= 2) {
                    std::sort(trk.begin(), trk.end(), [](const RawObs& x, const RawObs& y) {
                        return x.kf_idx != y.kf_idx ? x.kf_idx < y.kf_idx : x.kp_idx < y.kp_idx;
                    });
                }
            }
            if (check_abort())
                return 0;

            struct BuiltTrack {
                bool valid = false;
                Eigen::Vector3d pos = Eigen::Vector3d::Zero();
                double parallax_deg = 0.0;
                std::vector<RawObs> inliers;
            };
            std::vector<BuiltTrack> built(raw_tracks.size());
            const double obs_gate_sq = final_obs_gate_px * final_obs_gate_px;
            const double seed_gate_sq = std::max(obs_gate_sq * 1.6, tri_gate_sq);
            const double gn_huber = 1.5 * res_ratio;
            const double gn_active_sq = std::max(16.0 * res_ratio * res_ratio, obs_gate_sq * 4.0);
            tbb::parallel_for(tbb::blocked_range<size_t>(0, raw_tracks.size(), 128),
                              [&](const tbb::blocked_range<size_t>& r) {
                                  if (check_abort())
                                      return;
                                  std::vector<Eigen::Vector3d> dirs;
                                  dirs.reserve(16);
                                  for (size_t ti = r.begin(); ti < r.end(); ++ti) {
                                      if ((ti & 127u) == 0 && check_abort())
                                          return;
                                      const auto& obs_list = raw_tracks[ti];
                                      const size_t n = obs_list.size();
                                      if (n < 2)
                                          continue;
                                      const double min_par_req = (n == 2) ? min_2view_par_deg : 0.35;
                                      const size_t step = std::max<size_t>(1, n / 10);
                                      size_t best_inl = 0;
                                      double best_par = -1.0;
                                      Eigen::Vector3d best_pos = Eigen::Vector3d::Zero();
                                      for (size_t a = 0; a < n; a += step) {
                                          const auto& oa = obs_list[a];
                                          const uint32_t ga = kf_kp_offset[oa.kf_idx] + oa.kp_idx;
                                          for (size_t b = a + step; b < n; b += step) {
                                              const auto& ob = obs_list[b];
                                              const uint32_t gb = kf_kp_offset[ob.kf_idx] + ob.kp_idx;
                                              const auto tri = triangulateRigObservations(
                                                  poses_in[oa.kf_idx], Eigen::Vector3d::Zero(), bearings[ga],
                                                  poses_in[ob.kf_idx], Eigen::Vector3d::Zero(), bearings[gb]);
                                              if (!tri.valid || !tri.position.allFinite())
                                                  continue;
                                              const double par_deg =
                                                  std::acos(std::clamp(tri.cos_parallax, -1.0, 1.0)) * kRadToDeg;
                                              if (par_deg < min_par_req || par_deg > 165.0)
                                                  continue;
                                              size_t inl = 0;
                                              for (const auto& oc : obs_list) {
                                                  Eigen::Vector2d uv;
                                                  if (cam_in.projectRig(0, poses_in[oc.kf_idx] * tri.position, uv,
                                                                        true) &&
                                                      (uv - hr_kfs[oc.kf_idx].pixels[oc.kp_idx]).squaredNorm() <=
                                                          seed_gate_sq)
                                                      ++inl;
                                              }
                                              if (inl >= 2 &&
                                                  (inl > best_inl || (inl == best_inl && par_deg > best_par))) {
                                                  best_inl = inl;
                                                  best_par = par_deg;
                                                  best_pos = tri.position;
                                              }
                                          }
                                      }
                                      if (best_inl < 2)
                                          continue;

                                      Eigen::Vector3d pos = best_pos;
                                      double lam = 1e-4;
                                      for (int iter = 0; iter < 4; ++iter) {
                                          Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
                                          Eigen::Vector3d g = Eigen::Vector3d::Zero();
                                          double cost = 0.0;
                                          size_t used = 0;
                                          for (const auto& oc : obs_list) {
                                              const SE3& Tc = poses_in[oc.kf_idx];
                                              Eigen::Vector2d uv;
                                              Eigen::Matrix<double, 2, 3> Jp;
                                              if (!cam_in.projectRigWithJacobian(0, Tc * pos, uv, Jp, true))
                                                  continue;
                                              const Eigen::Vector2d res = uv - hr_kfs[oc.kf_idx].pixels[oc.kp_idx];
                                              const double r2 = res.squaredNorm();
                                              if (!std::isfinite(r2) || r2 > gn_active_sq)
                                                  continue;
                                              const Eigen::Matrix<double, 2, 3> J = Jp * Tc.R;
                                              if (!J.allFinite())
                                                  continue;
                                              const double rn = std::sqrt(r2);
                                              const double w = (rn > gn_huber) ? (gn_huber / rn) : 1.0;
                                              H.noalias() += w * (J.transpose() * J);
                                              g.noalias() += w * (J.transpose() * res);
                                              cost +=
                                                  (rn <= gn_huber) ? (0.5 * r2) : (gn_huber * (rn - 0.5 * gn_huber));
                                              ++used;
                                          }
                                          if (used < 2)
                                              break;
                                          Eigen::Matrix3d Hd = H;
                                          for (int d = 0; d < 3; ++d)
                                              Hd(d, d) += lam * std::max(1.0, H(d, d));
                                          const Eigen::Vector3d dx = -Hd.ldlt().solve(g);
                                          if (!dx.allFinite())
                                              break;
                                          const Eigen::Vector3d cand = pos + dx;
                                          double cand_cost = 0.0;
                                          size_t cand_used = 0;
                                          for (const auto& oc : obs_list) {
                                              Eigen::Vector2d uv;
                                              if (!cam_in.projectRig(0, poses_in[oc.kf_idx] * cand, uv, true))
                                                  continue;
                                              const double r2 =
                                                  (uv - hr_kfs[oc.kf_idx].pixels[oc.kp_idx]).squaredNorm();
                                              if (!std::isfinite(r2) || r2 > gn_active_sq)
                                                  continue;
                                              const double rn = std::sqrt(r2);
                                              cand_cost +=
                                                  (rn <= gn_huber) ? (0.5 * r2) : (gn_huber * (rn - 0.5 * gn_huber));
                                              ++cand_used;
                                          }
                                          if (cand_used >= used && cand_cost < cost) {
                                              pos = cand;
                                              lam = std::max(1e-7, lam * 0.3);
                                              if (dx.norm() < 1e-6)
                                                  break;
                                          } else {
                                              lam = std::min(1e6, lam * 5.0);
                                          }
                                      }

                                      auto& bt = built[ti];
                                      bt.inliers.reserve(obs_list.size());
                                      dirs.clear();
                                      for (const auto& oc : obs_list) {
                                          Eigen::Vector2d uv;
                                          if (cam_in.projectRig(0, poses_in[oc.kf_idx] * pos, uv, true) &&
                                              (uv - hr_kfs[oc.kf_idx].pixels[oc.kp_idx]).squaredNorm() <= obs_gate_sq) {
                                              bt.inliers.push_back(oc);
                                              if (dirs.size() < 16) {
                                                  const Eigen::Vector3d dv = pos - poses_in[oc.kf_idx].center();
                                                  const double dn = dv.norm();
                                                  if (dn > 1e-4 && std::isfinite(dn))
                                                      dirs.push_back(dv / dn);
                                              }
                                          }
                                      }
                                      if (bt.inliers.size() < 2) {
                                          bt.inliers.clear();
                                          continue;
                                      }
                                      double min_cos = 1.0;
                                      for (size_t a = 0; a < dirs.size(); ++a)
                                          for (size_t b = a + 1; b < dirs.size(); ++b)
                                              min_cos = std::min(min_cos, dirs[a].dot(dirs[b]));
                                      const double par_deg = std::acos(std::clamp(min_cos, -1.0, 1.0)) * kRadToDeg;
                                      const double min_final_par = (bt.inliers.size() <= 2) ? min_2view_par_deg : 0.35;
                                      if (!std::isfinite(par_deg) || par_deg < min_final_par) {
                                          bt.inliers.clear();
                                          continue;
                                      }
                                      bt.valid = true;
                                      bt.pos = pos;
                                      bt.parallax_deg = par_deg;
                                  }
                              });
            if (aborted.load(std::memory_order_relaxed))
                return 0;

            std::vector<size_t> valid_idx;
            valid_idx.reserve(built.size());
            for (size_t i = 0; i < built.size(); ++i) {
                if (built[i].valid)
                    valid_idx.push_back(i);
            }
            if (valid_idx.size() < 40)
                return 0;

            std::sort(valid_idx.begin(), valid_idx.end(), [&](size_t a, size_t b) {
                const auto& ta = built[a];
                const auto& tb = built[b];
                if (ta.inliers.size() != tb.inliers.size())
                    return ta.inliers.size() > tb.inliers.size();
                const double pa = std::min(ta.parallax_deg, 35.0);
                const double pb = std::min(tb.parallax_deg, 35.0);
                if (pa != pb)
                    return pa > pb;
                return a < b;
            });

            constexpr size_t kMinKfObsFloor = 900;
            std::vector<uint8_t> selected(built.size(), 0);
            std::vector<size_t> kf_obs_cnt(n_kf, 0);
            size_t tot_obs = 0;
            size_t tot_pts = 0;
            for (const size_t idx : valid_idx) {
                if (tot_obs >= max_ba_obs || tot_pts >= max_ba_pts)
                    break;
                const auto& bt = built[idx];
                bool helps_floor = bt.inliers.size() >= 4;
                if (!helps_floor) {
                    for (const auto& ob : bt.inliers) {
                        if (kf_obs_cnt[ob.kf_idx] < kMinKfObsFloor) {
                            helps_floor = true;
                            break;
                        }
                    }
                }
                if (!helps_floor)
                    continue;
                selected[idx] = 1;
                ++tot_pts;
                tot_obs += bt.inliers.size();
                for (const auto& ob : bt.inliers)
                    ++kf_obs_cnt[ob.kf_idx];
            }
            for (const size_t idx : valid_idx) {
                if (tot_obs >= max_ba_obs || tot_pts >= max_ba_pts)
                    break;
                if (selected[idx])
                    continue;
                selected[idx] = 1;
                ++tot_pts;
                tot_obs += built[idx].inliers.size();
            }

            out_points.reserve(tot_pts);
            out_edges.reserve(tot_obs);
            for (const size_t idx : valid_idx) {
                if (!selected[idx])
                    continue;
                const auto& bt = built[idx];
                const int pt_idx = static_cast<int>(out_points.size());
                out_points.push_back({static_cast<uint32_t>(pt_idx + 1), bt.pos, false});
                for (const auto& ob : bt.inliers) {
                    const float sig = hr_kfs[ob.kf_idx].sigmas[ob.kp_idx];
                    const double iv = 1.0 / std::max(0.08, double(sig) * double(sig));
                    out_edges.push_back({int(ob.kf_idx), pt_idx, ob.kp_idx, 0u,
                                         hr_kfs[ob.kf_idx].pixels[ob.kp_idx], iv, false, 0.0, 0.0});
                }
            }
            return out_points.size();
        }

        struct LandmarkRefineCandidate {
            Eigen::Vector3d pos = Eigen::Vector3d::Zero();
            bool ok = false;
            std::vector<std::pair<uint32_t, uint32_t>> drop_obs;
        };

        bool refineLandmarksOnSnapshot(const std::vector<LandmarkSnapshot>& snaps,
                                       const std::unordered_map<uint32_t, SE3>& kf_poses,
                                       const CameraModel& cam,
                                       const std::stop_token& stop,
                                       const std::chrono::steady_clock::time_point deadline,
                                       std::vector<LandmarkRefineCandidate>& outs,
                                       const std::vector<size_t>* subset_indices = nullptr) {
            const size_t work_count = subset_indices ? subset_indices->size() : snaps.size();
            if (outs.size() != snaps.size())
                outs.resize(snaps.size());
            std::atomic<bool> aborted{false};
            auto check_abort = [&]() {
                if (aborted.load(std::memory_order_relaxed))
                    return true;
                if (stop.stop_requested() ||
                    (deadline != std::chrono::steady_clock::time_point::max() &&
                     std::chrono::steady_clock::now() >= deadline)) {
                    aborted.store(true, std::memory_order_relaxed);
                    return true;
                }
                return false;
            };
            constexpr double kLmDelta = 2.0;
            constexpr double kLmDelta2 = kLmDelta * kLmDelta;
            constexpr double kLmPruneSq = 4.0 * 4.0;
            tbb::parallel_for(tbb::blocked_range<size_t>(0, work_count, 128), [&](const tbb::blocked_range<size_t>& r) {
                if (check_abort())
                    return;
                struct ObsRef {
                    uint32_t kf_id = 0;
                    uint32_t obs_idx = 0;
                    SE3 pose_cw;
                    Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
                    double inv_var = 1.0;
                };
                std::vector<ObsRef> obs_refs;
                obs_refs.reserve(16);
                std::vector<double> init_errs;
                init_errs.reserve(16);
                for (size_t wi = r.begin(); wi < r.end(); ++wi) {
                    if ((wi & 63u) == 0 && check_abort())
                        return;
                    const size_t li = subset_indices ? (*subset_indices)[wi] : wi;
                    const auto& snap = snaps[li];
                    auto& out = outs[li];
                    out = LandmarkRefineCandidate{};
                    obs_refs.clear();
                    for (const auto& o : snap.obs) {
                        const auto pit = kf_poses.find(o.kf_id);
                        if (pit == kf_poses.end())
                            continue;
                        obs_refs.push_back({o.kf_id, o.obs_idx, pit->second, o.pixel, o.inv_var});
                    }
                    if (obs_refs.size() < 2)
                        continue;

                    auto eval_cost = [&](const Eigen::Vector3d& P, size_t& valid_cnt, double& med_err) -> double {
                        double c = 0.0;
                        valid_cnt = 0;
                        init_errs.clear();
                        for (const auto& o : obs_refs) {
                            Eigen::Vector2d uv;
                            if (!cam.projectRig(0, o.pose_cw * P, uv, true))
                                continue;
                            const double r2 = (uv - o.pixel).squaredNorm();
                            if (!std::isfinite(r2))
                                continue;
                            const double e2 = o.inv_var * r2;
                            c += (e2 <= kLmDelta2) ? e2 : (2.0 * kLmDelta * std::sqrt(e2) - kLmDelta2);
                            init_errs.push_back(std::sqrt(r2));
                            ++valid_cnt;
                        }
                        med_err = init_errs.empty() ? 1e9 : exactMedian(init_errs);
                        return c;
                    };

                    Eigen::Vector3d X = snap.orig_pos;
                    size_t valid0 = 0;
                    double med0 = 1e9;
                    double cur_cost = X.allFinite() ? eval_cost(X, valid0, med0) : 1e18;

                    if (!X.allFinite() || valid0 < 2 || med0 > 2.0) {
                        const size_t n = obs_refs.size();
                        const size_t step = std::max<size_t>(1, n / 8);
                        size_t best_inl = valid0;
                        double best_med = med0;
                        Eigen::Vector3d best_X = X;
                        for (size_t a = 0; a < n; a += step) {
                            const auto ba = cam.unprojectSensor(0, obs_refs[a].pixel);
                            if (!ba)
                                continue;
                            for (size_t b = a + step; b < n; b += step) {
                                const auto bb = cam.unprojectSensor(0, obs_refs[b].pixel);
                                if (!bb)
                                    continue;
                                const auto tri = triangulateRigObservations(
                                    obs_refs[a].pose_cw, Eigen::Vector3d::Zero(), *ba,
                                    obs_refs[b].pose_cw, Eigen::Vector3d::Zero(), *bb);
                                if (!tri.valid || !tri.position.allFinite())
                                    continue;
                                size_t vc = 0;
                                double mc = 1e9;
                                const double tc = eval_cost(tri.position, vc, mc);
                                if (vc >= 2 && (vc > best_inl || (vc == best_inl && mc < best_med))) {
                                    best_inl = vc;
                                    best_med = mc;
                                    best_X = tri.position;
                                    cur_cost = tc;
                                }
                            }
                        }
                        if (best_X.allFinite() && best_inl >= 2) {
                            X = best_X;
                            valid0 = best_inl;
                        }
                    }
                    if (!X.allFinite() || valid0 < 2)
                        continue;

                    double lam = 1e-4;
                    size_t cur_valid = valid0;
                    for (int iter = 0; iter < 8; ++iter) {
                        Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
                        Eigen::Vector3d g = Eigen::Vector3d::Zero();
                        int used = 0;
                        for (const auto& o : obs_refs) {
                            Eigen::Vector2d uv;
                            Eigen::Matrix<double, 2, 3> Jp;
                            if (!cam.projectRigWithJacobian(0, o.pose_cw * X, uv, Jp, true))
                                continue;
                            const Eigen::Vector2d res = uv - o.pixel;
                            const double e2 = o.inv_var * res.squaredNorm();
                            if (!std::isfinite(e2))
                                continue;
                            const double w = e2 <= kLmDelta2 ? 1.0 : std::sqrt(kLmDelta2 / e2);
                            const Eigen::Matrix<double, 2, 3> J = Jp * o.pose_cw.R;
                            if (!J.allFinite())
                                continue;
                            H.noalias() += (w * o.inv_var) * (J.transpose() * J);
                            g.noalias() += (w * o.inv_var) * (J.transpose() * res);
                            ++used;
                        }
                        if (used < 2)
                            break;
                        Eigen::Matrix3d Hd = H;
                        for (int d = 0; d < 3; ++d)
                            Hd(d, d) += lam * std::max(1.0, H(d, d));
                        const Eigen::Vector3d dX = Hd.ldlt().solve(-g);
                        if (!dX.allFinite())
                            break;
                        const Eigen::Vector3d cand = X + dX;
                        size_t cand_valid = 0;
                        double cand_med = 1e9;
                        const double cand_cost = eval_cost(cand, cand_valid, cand_med);
                        if (cand_valid >= cur_valid && cand_cost < cur_cost) {
                            X = cand;
                            cur_cost = cand_cost;
                            cur_valid = cand_valid;
                            lam = std::max(1e-7, lam * 0.3);
                            if (dX.squaredNorm() < 1e-10)
                                break;
                        } else {
                            lam = std::min(1e6, lam * 5.0);
                        }
                    }

                    out.pos = X;
                    size_t kept = 0;
                    for (const auto& o : obs_refs) {
                        Eigen::Vector2d uv;
                        if (!cam.projectRig(0, o.pose_cw * X, uv, true) ||
                            (uv - o.pixel).squaredNorm() > kLmPruneSq) {
                            out.drop_obs.emplace_back(o.kf_id, o.obs_idx);
                        } else {
                            ++kept;
                        }
                    }
                    out.ok = kept >= 2;
                }
            });
            return !aborted.load(std::memory_order_relaxed);
        }

        struct FrozenSupportEval {
            bool accepted = false;
            bool aborted = false;
            double pre_cost = 0.0;
            double post_cost = 0.0;
            double max_cost = 0.0;
            double pre_med_px = 0.0;
            double post_med_px = 0.0;
            double max_med_px = 0.0;
            double pre_high3_frac = 0.0;
            double post_high3_frac = 0.0;
            size_t total_frozen_lms = 0;
            size_t retained_lms = 0;
            size_t surviving_frozen_obs = 0;
            size_t degraded_kfs = 0;
        };

        FrozenSupportEval evaluateFrozenSupportGuard(const CameraModel& orig_cam,
                                                     const CameraModel& cand_cam,
                                                     const std::vector<BaPose>& orig_ba_poses,
                                                     const std::vector<BaPoint>& orig_ba_points,
                                                     const std::vector<BaEdge>& orig_ba_edges,
                                                     const std::unordered_map<uint32_t, SE3>& cand_kf_poses,
                                                     const std::vector<LandmarkSnapshot>& lm_snaps,
                                                     const std::vector<LandmarkRefineCandidate>& lm_outs,
                                                     const std::stop_token& stop,
                                                     const std::chrono::steady_clock::time_point deadline) {
            FrozenSupportEval ev;
            auto is_aborted = [&]() {
                return stop.stop_requested() ||
                       (deadline != std::chrono::steady_clock::time_point::max() &&
                        std::chrono::steady_clock::now() >= deadline);
            };
            if (is_aborted()) {
                ev.aborted = true;
                return ev;
            }
            if (orig_ba_edges.size() < 100 || orig_ba_poses.empty() || lm_snaps.empty())
                return ev;

            // Count distinct landmarks participating in the frozen original observation support.
            std::vector<uint8_t> lm_in_frozen(lm_snaps.size(), 0);
            for (const auto& e : orig_ba_edges) {
                if (e.point_idx >= 0 && size_t(e.point_idx) < lm_snaps.size())
                    lm_in_frozen[size_t(e.point_idx)] = 1;
            }
            for (size_t li = 0; li < lm_snaps.size(); ++li) {
                if (!lm_in_frozen[li])
                    continue;
                ++ev.total_frozen_lms;
                if (lm_outs[li].ok && lm_outs[li].pos.allFinite())
                    ++ev.retained_lms;
            }
            // Require non-empty, meaningful frozen original tracking support (never pass automatically).
            if (ev.total_frozen_lms < 20)
                return ev;

            constexpr double kFrozenCutoffSq = 9.0; // 3-sigma truncated squared error for cost guard
            constexpr double kUnclippedPenaltyPx = 100.0;
            constexpr double kHighErrThreshPx = 3.0;
            constexpr double kMaxHighErrFracDelta = 0.028; // Strictly < 3% while tolerating ~2% post-truncation bow-fix crossings
            constexpr double kSurviveGatePx = 4.0;

            ev.pre_cost =
                frozenReprojectionCost(orig_cam, orig_ba_poses, orig_ba_points, orig_ba_edges, kFrozenCutoffSq,
                                       is_aborted);
            if (is_aborted()) {
                ev.aborted = true;
                return ev;
            }

            std::vector<BaPose> cand_ba_poses = orig_ba_poses;
            for (auto& bp : cand_ba_poses)
                bp.pose_cw = cand_kf_poses.at(bp.kf_id);
            std::vector<BaPoint> cand_ba_points = orig_ba_points;
            for (size_t li = 0; li < lm_snaps.size(); ++li) {
                if (lm_outs[li].ok && lm_outs[li].pos.allFinite()) {
                    cand_ba_points[li].pos = lm_outs[li].pos;
                } else {
                    // Erased landmarks incur the saturated penalty on every frozen observation.
                    cand_ba_points[li].pos.setConstant(std::numeric_limits<double>::quiet_NaN());
                }
            }
            ev.post_cost =
                frozenReprojectionCost(cand_cam, cand_ba_poses, cand_ba_points, orig_ba_edges, kFrozenCutoffSq,
                                       is_aborted);
            if (is_aborted()) {
                ev.aborted = true;
                return ev;
            }

            const size_t n_kfs = orig_ba_poses.size();
            const size_t n_edges = orig_ba_edges.size();
            std::vector<double> pre_errs;
            std::vector<double> post_errs;
            pre_errs.reserve(n_edges);
            post_errs.reserve(n_edges);
            std::vector<std::vector<double>> pre_kf_errs(n_kfs);
            std::vector<std::vector<double>> post_kf_errs(n_kfs);
            std::vector<size_t> orig_kf_obs(n_kfs, 0);
            std::vector<size_t> post_kf_obs(n_kfs, 0);
            size_t pre_high3_sig = 0;
            size_t post_high3_sig = 0;

            for (size_t ei = 0; ei < n_edges; ++ei) {
                if ((ei & 1023u) == 0 && is_aborted()) {
                    ev.aborted = true;
                    return ev;
                }
                const auto& e = orig_ba_edges[ei];
                const size_t kidx = size_t(e.pose_idx);
                const size_t pidx = size_t(e.point_idx);
                ++orig_kf_obs[kidx];

                double pre_px = kUnclippedPenaltyPx;
                Eigen::Vector2d uv_pre;
                if (orig_ba_points[pidx].pos.allFinite() &&
                    orig_cam.projectRig(e.sensor, orig_ba_poses[kidx].pose_cw * orig_ba_points[pidx].pos, uv_pre,
                                        false) &&
                    uv_pre.allFinite()) {
                    pre_px = (uv_pre - e.pixel).norm();
                    if (!std::isfinite(pre_px))
                        pre_px = kUnclippedPenaltyPx;
                }

                double post_px = kUnclippedPenaltyPx;
                Eigen::Vector2d uv_post;
                if (lm_outs[pidx].ok && cand_ba_points[pidx].pos.allFinite() &&
                    cand_cam.projectRig(e.sensor, cand_ba_poses[kidx].pose_cw * cand_ba_points[pidx].pos, uv_post,
                                        false) &&
                    uv_post.allFinite()) {
                    post_px = (uv_post - e.pixel).norm();
                    if (!std::isfinite(post_px))
                        post_px = kUnclippedPenaltyPx;
                }

                const double inv_sig = std::sqrt(std::max(1e-6, e.inv_var));
                pre_errs.push_back(pre_px);
                post_errs.push_back(post_px);
                pre_kf_errs[kidx].push_back(pre_px);
                post_kf_errs[kidx].push_back(post_px);
                if (pre_px * inv_sig >= kHighErrThreshPx)
                    ++pre_high3_sig;
                if (post_px * inv_sig >= kHighErrThreshPx)
                    ++post_high3_sig;
                bool dropped_by_refine = false;
                if (lm_outs[pidx].ok && !lm_outs[pidx].drop_obs.empty()) {
                    const uint32_t kf_id = orig_ba_poses[kidx].kf_id;
                    for (const auto& [dkf, dobs] : lm_outs[pidx].drop_obs) {
                        if (dkf == kf_id && dobs == e.obs_idx) {
                            dropped_by_refine = true;
                            break;
                        }
                    }
                }
                if (lm_outs[pidx].ok && !dropped_by_refine && post_px <= kSurviveGatePx) {
                    ++ev.surviving_frozen_obs;
                    ++post_kf_obs[kidx];
                }
            }

            ev.pre_med_px = exactMedian(pre_errs);
            ev.post_med_px = exactMedian(post_errs);
            ev.pre_high3_frac = double(pre_high3_sig) / double(n_edges);
            ev.post_high3_frac = double(post_high3_sig) / double(n_edges);

            for (size_t k = 0; k < n_kfs; ++k) {
                if ((k & 31u) == 0 && is_aborted()) {
                    ev.aborted = true;
                    return ev;
                }
                const size_t orig_cnt = orig_kf_obs[k];
                if (orig_cnt == 0)
                    continue;
                if (orig_cnt >= 8) {
                    // Never allow a keyframe at or above Stage 4's 12-obs pruning threshold to drop below 12.
                    const size_t floor_obs = (orig_cnt >= 12) ? 12u : 8u;
                    const size_t min_surv = std::max<size_t>(floor_obs, (orig_cnt * 65 + 99) / 100);
                    const double kf_pre_med = exactMedian(pre_kf_errs[k]);
                    const double kf_post_med = exactMedian(post_kf_errs[k]);
                    const double kf_med_lim = std::max(2.0, kf_pre_med * 2.0);
                    if (post_kf_obs[k] < min_surv || !std::isfinite(kf_post_med) || kf_post_med > kf_med_lim)
                        ++ev.degraded_kfs;
                } else {
                    if (post_kf_obs[k] < (orig_cnt + 1) / 2)
                        ++ev.degraded_kfs;
                }
            }

            ev.max_cost = detail::frozenCostLimit(ev.pre_cost, n_edges);
            ev.max_med_px = std::max(1.25, ev.pre_med_px * 1.50);
            const bool cost_ok = std::isfinite(ev.post_cost) && ev.post_cost <= ev.max_cost;
            const bool med_ok = std::isfinite(ev.post_med_px) && ev.post_med_px <= ev.max_med_px;
            const bool high3_ok = ev.post_high3_frac <= ev.pre_high3_frac + kMaxHighErrFracDelta;
            const bool lm_ok = ev.retained_lms * 100 >= ev.total_frozen_lms * 85;
            const bool obs_ok = ev.surviving_frozen_obs * 100 >= n_edges * 85;
            const bool kf_ok = (ev.degraded_kfs == 0);
            ev.accepted = cost_ok && med_ok && high3_ok && lm_ok && obs_ok && kf_ok;
            return ev;
        }

        struct Stage3EKfSnapshot {
            uint32_t kf_id = 0;
            std::shared_ptr<Keyframe> kf;
            SE3 orig_pose;
            std::vector<Eigen::Vector2d> obs_pixels;
            std::vector<unsigned> obs_sensors;
            std::vector<uint8_t> obs_had_valid_bearing;
        };

        struct Stage3ECommitPlan {
            struct PrecomputedBearing {
                bool valid = false;
                Eigen::Vector3d bearing_sensor = Eigen::Vector3d::Zero();
                Eigen::Vector3d rig_origin = Eigen::Vector3d::Zero();
                Eigen::Vector3d rig_dir = Eigen::Vector3d::Zero();
            };
            struct PreparedLandmark {
                uint32_t lm_id = 0;
                std::shared_ptr<Landmark> lm;
                bool erase = false;
                Eigen::Vector3d pos = Eigen::Vector3d::Zero();
                Eigen::Vector3d mean_normal = Eigen::Vector3d::UnitZ();
                double min_dist = 0.0;
                double max_dist = 1e6;
                float max_parallax_deg = 0.0f;
                QuantizedDesc descriptor{};
                bool update_descriptor = false;
                std::vector<std::pair<uint32_t, uint32_t>> new_obs;
                std::vector<std::pair<uint32_t, uint32_t>> drop_obs;
            };

            bool opt_mono_intrinsics = false;
            CameraModel next_cam;
            std::optional<Initializer> next_submap_init;
            std::vector<std::shared_ptr<Keyframe>> kfs;
            std::vector<SE3> new_kf_poses;
            std::vector<std::vector<PrecomputedBearing>> bearings;
            std::vector<PreparedLandmark> landmarks;
            std::vector<std::unordered_map<uint32_t, uint32_t>> new_covisibility;
            std::vector<std::vector<std::pair<uint32_t, uint32_t>>> new_ordered_covisibles;
            std::vector<uint8_t> covis_changed;
            std::unordered_set<uint32_t> next_dirty_keyframes;
            std::unordered_set<uint32_t> next_dirty_pose_keyframes;
            std::unordered_set<uint32_t> next_dirty_covisibility_keyframes;
            std::unordered_set<uint32_t> next_dirty_landmarks;
            std::unordered_set<uint32_t> next_removed_landmarks;
            std::unordered_map<uint32_t, uint8_t> next_landmark_erasures;
            std::vector<TrackedPoseRecord> next_trajectory;
            uint64_t next_warp_epoch = 0;
            size_t covis_rebuilt_count = 0;
        };

        // Precompute EVERY allocating structure before touching live map_ or camera_.
        // Rejects the candidate if any previously valid observation fails unprojection under cand_cam
        // (preventing stale calibration-dependent bearings) or if deadline/stop expires.
        bool prepareTransactionalStage3ECommit(const SlamMap& map,
                                               const std::vector<Stage3EKfSnapshot>& kf_snaps,
                                               const std::unordered_map<uint32_t, size_t>& kf_id_to_snap,
                                               const std::unordered_map<uint32_t, SE3>& cand_kf_poses,
                                               const std::vector<LandmarkSnapshot>& lm_snaps,
                                               const std::vector<LandmarkRefineCandidate>& lm_outs,
                                               const CameraModel& cand_cam,
                                               const bool opt_mono_intrinsics,
                                               const std::stop_token& stop,
                                               const std::chrono::steady_clock::time_point deadline,
                                               Stage3ECommitPlan& plan) {
            auto is_aborted = [&]() {
                return stop.stop_requested() ||
                       (deadline != std::chrono::steady_clock::time_point::max() &&
                        std::chrono::steady_clock::now() >= deadline);
            };
            if (is_aborted())
                return false;

            const size_t n_kfs = kf_snaps.size();
            plan.opt_mono_intrinsics = opt_mono_intrinsics;
            plan.kfs.resize(n_kfs);
            plan.new_kf_poses.resize(n_kfs);
            for (size_t k = 0; k < n_kfs; ++k) {
                plan.kfs[k] = kf_snaps[k].kf;
                plan.new_kf_poses[k] = cand_kf_poses.at(kf_snaps[k].kf_id);
            }

            if (opt_mono_intrinsics) {
                plan.next_cam = cand_cam;
                plan.next_submap_init.emplace(cand_cam);
                plan.bearings.resize(n_kfs);
                std::atomic<bool> bearing_failed{false};
                std::atomic<bool> aborted{false};
                tbb::parallel_for(tbb::blocked_range<size_t>(0, n_kfs, 4), [&](const tbb::blocked_range<size_t>& r) {
                    if (bearing_failed.load(std::memory_order_relaxed) || aborted.load(std::memory_order_relaxed))
                        return;
                    if (is_aborted()) {
                        aborted.store(true, std::memory_order_relaxed);
                        return;
                    }
                    for (size_t k = r.begin(); k < r.end(); ++k) {
                        const auto& ks = kf_snaps[k];
                        auto& dst = plan.bearings[k];
                        dst.resize(ks.obs_pixels.size());
                        for (size_t oi = 0; oi < ks.obs_pixels.size(); ++oi) {
                            const unsigned s = ks.obs_sensors[oi];
                            const auto b = cand_cam.unprojectSensor(s, ks.obs_pixels[oi]);
                            if (!b) {
                                if (ks.obs_had_valid_bearing[oi]) {
                                    bearing_failed.store(true, std::memory_order_relaxed);
                                    return;
                                }
                                continue;
                            }
                            dst[oi].valid = true;
                            dst[oi].bearing_sensor = *b;
                            dst[oi].rig_origin = cand_cam.sensorOriginInRig(s);
                            dst[oi].rig_dir = (cand_cam.R_sr(s).transpose() * (*b)).normalized();
                        }
                    }
                });
                if (aborted.load(std::memory_order_relaxed))
                    return false;
                if (bearing_failed.load(std::memory_order_relaxed)) {
                    LOG_WARN("High-res monocular refinement rejected: candidate intrinsics failed unprojection on active observations");
                    return false;
                }
            }
            if (is_aborted())
                return false;

            // Prepare landmark updates & precompute geometry/medoids off-lock under read-only snapshot.
            const size_t n_lms = lm_snaps.size();
            plan.landmarks.resize(n_lms);
            std::vector<uint8_t> lm_need_desc(n_lms, 0);
            {
                std::lock_guard lock(map.mutex);
                plan.next_dirty_keyframes = map.dirty_keyframes;
                plan.next_dirty_pose_keyframes = map.dirty_pose_keyframes;
                plan.next_dirty_covisibility_keyframes = map.dirty_covisibility_keyframes;
                plan.next_dirty_landmarks = map.dirty_landmarks;
                plan.next_removed_landmarks = map.removed_landmarks;
                plan.next_landmark_erasures = map.landmark_erasures;
                plan.next_trajectory = map.trajectory;
                plan.next_warp_epoch = map.warp_epoch + 1;
                for (size_t li = 0; li < n_lms; ++li) {
                    const auto lm = map.getLandmark(lm_snaps[li].lm_id);
                    plan.landmarks[li].lm_id = lm_snaps[li].lm_id;
                    plan.landmarks[li].lm = lm;
                    if (lm) {
                        plan.landmarks[li].mean_normal = lm->mean_normal;
                        plan.landmarks[li].min_dist = lm->min_dist;
                        plan.landmarks[li].max_dist = lm->max_dist;
                        plan.landmarks[li].max_parallax_deg = lm->max_parallax_deg;
                        plan.landmarks[li].descriptor = lm->descriptor;
                        lm_need_desc[li] = lm->descriptor_dirty ? 1 : 0;
                    }
                }
            }

            std::atomic<bool> prep_aborted{false};
            tbb::parallel_for(tbb::blocked_range<size_t>(0, n_lms, 128), [&](const tbb::blocked_range<size_t>& r) {
                if (prep_aborted.load(std::memory_order_relaxed))
                    return;
                std::vector<Eigen::Vector3d> view_dirs;
                view_dirs.reserve(16);
                std::vector<const uint8_t*> descs;
                descs.reserve(16);
                for (size_t li = r.begin(); li < r.end(); ++li) {
                    if ((li & 63u) == 0 && is_aborted()) {
                        prep_aborted.store(true, std::memory_order_relaxed);
                        return;
                    }
                    auto& pl = plan.landmarks[li];
                    if (!pl.lm || pl.lm->erased) {
                        pl.erase = false;
                        continue;
                    }
                    const auto& snap = lm_snaps[li];
                    const auto& out = lm_outs[li];
                    if (!out.ok) {
                        pl.erase = true;
                        continue;
                    }
                    pl.drop_obs = out.drop_obs;
                    pl.new_obs.reserve(snap.obs.size());
                    for (const auto& o : snap.obs) {
                        const bool dropped = std::any_of(out.drop_obs.begin(), out.drop_obs.end(), [&](const auto& d) {
                            return d.first == o.kf_id && d.second == o.obs_idx;
                        });
                        if (!dropped)
                            pl.new_obs.emplace_back(o.kf_id, o.obs_idx);
                    }
                    if (pl.new_obs.size() < 2) {
                        pl.erase = true;
                        pl.new_obs.clear();
                        continue;
                    }
                    pl.pos = out.pos;
                    const bool need_desc = (lm_need_desc[li] != 0) || !pl.drop_obs.empty();
                    view_dirs.clear();
                    descs.clear();
                    Eigen::Vector3d normal_sum = Eigen::Vector3d::Zero();
                    double min_d = std::numeric_limits<double>::infinity();
                    double max_d = 0.0;
                    size_t valid_views = 0;
                    for (const auto& [kf_id, obs_idx] : pl.new_obs) {
                        const auto kit = kf_id_to_snap.find(kf_id);
                        if (kit == kf_id_to_snap.end())
                            continue;
                        const size_t k = kit->second;
                        const auto& kf = *plan.kfs[k];
                        if (obs_idx >= kf.observations.size())
                            continue;
                        const auto& obs = kf.observations[obs_idx];
                        const Eigen::Vector3d rig_origin =
                            (opt_mono_intrinsics && obs_idx < plan.bearings[k].size() && plan.bearings[k][obs_idx].valid)
                                ? plan.bearings[k][obs_idx].rig_origin
                                : obs.rig_origin;
                        const SE3 T_wc = plan.new_kf_poses[k].inverse();
                        const Eigen::Vector3d sensor_w = T_wc * rig_origin;
                        const Eigen::Vector3d vec = pl.pos - sensor_w;
                        const double dist = vec.norm();
                        if (dist > 1e-4 && std::isfinite(dist)) {
                            const Eigen::Vector3d unit_dir = vec / dist;
                            normal_sum += unit_dir;
                            if (view_dirs.size() < 16)
                                view_dirs.push_back(unit_dir);
                            const double sf = std::max(0.5, double(obs.sigma_px));
                            min_d = std::min(min_d, dist / (sf * 2.5));
                            max_d = std::max(max_d, dist * sf * 2.5);
                            ++valid_views;
                        }
                        if (need_desc)
                            descs.push_back(kf.descRow(obs_idx));
                    }
                    if (valid_views > 0 && normal_sum.squaredNorm() > 1e-12) {
                        pl.mean_normal = normal_sum.normalized();
                        pl.min_dist = std::max(0.01, min_d);
                        pl.max_dist = std::max(pl.min_dist * 4.0, max_d);
                        double min_cos = 1.0;
                        for (size_t a = 0; a < view_dirs.size(); ++a) {
                            for (size_t b = a + 1; b < view_dirs.size(); ++b)
                                min_cos = std::min(min_cos, view_dirs[a].dot(view_dirs[b]));
                        }
                        pl.max_parallax_deg =
                            view_dirs.size() >= 2
                                ? float(std::acos(std::clamp(min_cos, -1.0, 1.0)) * kRadToDeg)
                                : 0.0f;
                    }
                    if (need_desc && !descs.empty()) {
                        pl.update_descriptor = true;
                        if (descs.size() == 1) {
                            std::memcpy(pl.descriptor.data(), descs[0], kRootSiftDim);
                        } else {
                            const size_t m = std::min<size_t>(descs.size(), 16);
                            size_t best_idx = 0;
                            int64_t best_score = std::numeric_limits<int64_t>::min();
                            for (size_t i = 0; i < m; ++i) {
                                int64_t sum = 0;
                                for (size_t j = 0; j < m; ++j) {
                                    if (i != j)
                                        sum += dotUint8x128(descs[i], descs[j]);
                                }
                                if (sum > best_score) {
                                    best_score = sum;
                                    best_idx = i;
                                }
                            }
                            std::memcpy(pl.descriptor.data(), descs[best_idx], kRootSiftDim);
                        }
                    }
                }
            });
            if (prep_aborted.load(std::memory_order_relaxed) || is_aborted())
                return false;

            // Update prepared dirty/removed/erasure sets for all keyframes and landmarks.
            for (const auto& ks : kf_snaps) {
                plan.next_dirty_keyframes.insert(ks.kf_id);
                plan.next_dirty_pose_keyframes.insert(ks.kf_id);
            }
            for (const auto& pl : plan.landmarks) {
                if (!pl.lm || pl.lm->erased)
                    continue;
                if (pl.erase) {
                    plan.next_dirty_landmarks.erase(pl.lm_id);
                    plan.next_removed_landmarks.insert(pl.lm_id);
                    plan.next_landmark_erasures[pl.lm_id] = 2;
                } else {
                    plan.next_dirty_landmarks.insert(pl.lm_id);
                }
            }

            // Precompute full symmetric covisibility graph off-lock matching SlamMap::updateCovisibility().
            std::vector<std::unordered_map<uint32_t, uint32_t>> raw_counts(n_kfs);
            std::vector<size_t> lm_kf_indices;
            lm_kf_indices.reserve(16);
            size_t pair_ops = 0;
            for (size_t li = 0; li < plan.landmarks.size(); ++li) {
                if ((li & 511u) == 0 && is_aborted())
                    return false;
                const auto& pl = plan.landmarks[li];
                if (!pl.lm || pl.lm->erased || pl.erase)
                    continue;
                lm_kf_indices.clear();
                for (const auto& [kf_id, obs_idx] : pl.new_obs) {
                    (void)obs_idx;
                    if (const auto kit = kf_id_to_snap.find(kf_id); kit != kf_id_to_snap.end())
                        lm_kf_indices.push_back(kit->second);
                }
                std::sort(lm_kf_indices.begin(), lm_kf_indices.end());
                lm_kf_indices.erase(std::unique(lm_kf_indices.begin(), lm_kf_indices.end()), lm_kf_indices.end());
                for (size_t a = 0; a < lm_kf_indices.size(); ++a) {
                    const size_t ka = lm_kf_indices[a];
                    const uint32_t id_a = kf_snaps[ka].kf_id;
                    for (size_t b = a + 1; b < lm_kf_indices.size(); ++b) {
                        if ((pair_ops++ & 1023u) == 0 && is_aborted())
                            return false;
                        const size_t kb = lm_kf_indices[b];
                        const uint32_t id_b = kf_snaps[kb].kf_id;
                        ++raw_counts[ka][id_b];
                        ++raw_counts[kb][id_a];
                    }
                }
            }
            if (is_aborted())
                return false;

            constexpr uint32_t kMinCovisWeight = 12;
            plan.new_covisibility.resize(n_kfs);
            plan.new_ordered_covisibles.resize(n_kfs);
            plan.covis_changed.assign(n_kfs, 0);
            for (size_t k = 0; k < n_kfs; ++k) {
                if ((k & 31u) == 0 && is_aborted())
                    return false;
                uint32_t best_other = 0;
                uint32_t best_weight = 0;
                for (const auto& [other_id, w] : raw_counts[k]) {
                    if (w > best_weight || (w == best_weight && other_id < best_other)) {
                        best_weight = w;
                        best_other = other_id;
                    }
                    if (w >= kMinCovisWeight)
                        plan.new_covisibility[k][other_id] = w;
                }
                if (plan.new_covisibility[k].empty() && best_other != 0)
                    plan.new_covisibility[k][best_other] = best_weight;
            }
            // Enforce reciprocal symmetry including strongest-neighbor fallback.
            for (size_t k = 0; k < n_kfs; ++k) {
                if ((k & 31u) == 0 && is_aborted())
                    return false;
                const uint32_t kf_id = kf_snaps[k].kf_id;
                for (const auto& [other_id, w] : plan.new_covisibility[k]) {
                    if (const auto oit = kf_id_to_snap.find(other_id); oit != kf_id_to_snap.end())
                        plan.new_covisibility[oit->second][kf_id] = w;
                }
            }
            for (size_t k = 0; k < n_kfs; ++k) {
                if ((k & 31u) == 0 && is_aborted())
                    return false;
                auto& ord = plan.new_ordered_covisibles[k];
                ord.reserve(plan.new_covisibility[k].size());
                for (const auto& [other_id, w] : plan.new_covisibility[k])
                    ord.emplace_back(other_id, w);
                std::sort(ord.begin(), ord.end(), [](const auto& a, const auto& b) {
                    return a.second != b.second ? a.second > b.second : a.first < b.first;
                });
                if (plan.kfs[k]->covisibility != plan.new_covisibility[k]) {
                    plan.covis_changed[k] = 1;
                    plan.next_dirty_covisibility_keyframes.insert(kf_snaps[k].kf_id);
                    ++plan.covis_rebuilt_count;
                }
            }

            // Precompute warped & interval-smoothed trajectory off-lock via SlamMap's shared helper
            // so applyTransactionalStage3ECommit() performs zero allocations inside noexcept.
            if (!plan.next_trajectory.empty()) {
                const auto cand_lookup = [&](const uint32_t kf_id, SE3& out_pose, uint32_t& out_clip,
                                             uint64_t& out_frame) -> bool {
                    const auto kit = kf_id_to_snap.find(kf_id);
                    if (kit == kf_id_to_snap.end())
                        return false;
                    const auto& kf = *plan.kfs[kit->second];
                    if (kf.erased)
                        return false;
                    out_pose = plan.new_kf_poses[kit->second];
                    out_clip = kf.clip_id;
                    out_frame = kf.frame_id;
                    return true;
                };
                if (!SlamMap::prepareAdvancedWarpEpoch(plan.next_trajectory, plan.next_warp_epoch, n_kfs, cand_lookup,
                                                       is_aborted)) {
                    return false;
                }
            }
            return !is_aborted();
        }

        // Strictly non-throwing prepare-and-swap commit: zero allocations or throwing copies occur
        // after the first live state write.
        void applyTransactionalStage3ECommit(SlamMap& map,
                                             CameraModel& camera,
                                             Initializer& submap_initializer,
                                             Stage3ECommitPlan& plan) noexcept {
            static_assert(std::is_nothrow_swappable_v<CameraModel>);
            static_assert(std::is_nothrow_swappable_v<Initializer>);
            static_assert(std::is_nothrow_swappable_v<decltype(Landmark::observations)>);
            static_assert(std::is_nothrow_swappable_v<decltype(Keyframe::covisibility)>);
            static_assert(std::is_nothrow_swappable_v<decltype(Keyframe::ordered_covisibles)>);
            static_assert(std::is_nothrow_swappable_v<decltype(map.trajectory)>);
            static_assert(std::is_nothrow_swappable_v<decltype(map.dirty_keyframes)>);
            static_assert(std::is_nothrow_swappable_v<decltype(map.landmark_erasures)>);
            const size_t n_kfs = plan.kfs.size();
            for (size_t k = 0; k < n_kfs; ++k) {
                auto& kf = *plan.kfs[k];
                if (kf.erased)
                    continue;
                kf.pose_cw = plan.new_kf_poses[k];
            }
            if (plan.opt_mono_intrinsics) {
                std::swap(camera, plan.next_cam);
                if (plan.next_submap_init)
                    std::swap(submap_initializer, *plan.next_submap_init);
                for (size_t k = 0; k < n_kfs; ++k) {
                    auto& kf = *plan.kfs[k];
                    if (kf.erased)
                        continue;
                    const auto& pb = plan.bearings[k];
                    const size_t n_obs = std::min(kf.observations.size(), pb.size());
                    for (size_t oi = 0; oi < n_obs; ++oi) {
                        if (!pb[oi].valid)
                            continue;
                        kf.observations[oi].bearing_sensor = pb[oi].bearing_sensor;
                        kf.observations[oi].rig_origin = pb[oi].rig_origin;
                        kf.observations[oi].rig_dir = pb[oi].rig_dir;
                    }
                }
            }
            for (auto& pl : plan.landmarks) {
                if (!pl.lm || pl.lm->erased)
                    continue;
                auto& lm = *pl.lm;
                if (pl.erase) {
                    lm.erased = true;
                    for (const auto& [kf_id, obs_idx] : lm.observations) {
                        if (const auto kit = map.keyframes.find(kf_id);
                            kit != map.keyframes.end() && kit->second && obs_idx < kit->second->landmark_ids.size() &&
                            kit->second->landmark_ids[obs_idx] == pl.lm_id) {
                            kit->second->landmark_ids[obs_idx] = 0;
                            ++kit->second->landmark_revision;
                        }
                    }
                    lm.observations.clear();
                    if (const auto lit = map.landmarks.find(pl.lm_id); lit != map.landmarks.end())
                        map.landmarks.erase(lit);
                    continue;
                }
                for (const auto& [kf_id, obs_idx] : pl.drop_obs) {
                    if (const auto kit = map.keyframes.find(kf_id);
                        kit != map.keyframes.end() && kit->second && obs_idx < kit->second->landmark_ids.size() &&
                        kit->second->landmark_ids[obs_idx] == pl.lm_id) {
                        kit->second->landmark_ids[obs_idx] = 0;
                        ++kit->second->landmark_revision;
                    }
                }
                lm.observations.swap(pl.new_obs);
                lm.position = pl.pos;
                lm.mean_normal = pl.mean_normal;
                lm.min_dist = pl.min_dist;
                lm.max_dist = pl.max_dist;
                lm.max_parallax_deg = pl.max_parallax_deg;
                if (pl.update_descriptor) {
                    lm.descriptor = pl.descriptor;
                    lm.descriptor_dirty = false;
                }
            }
            for (size_t k = 0; k < n_kfs; ++k) {
                if (!plan.covis_changed[k])
                    continue;
                auto& kf = *plan.kfs[k];
                if (kf.erased)
                    continue;
                kf.covisibility.swap(plan.new_covisibility[k]);
                kf.ordered_covisibles.swap(plan.new_ordered_covisibles[k]);
            }
            map.dirty_keyframes.swap(plan.next_dirty_keyframes);
            map.dirty_pose_keyframes.swap(plan.next_dirty_pose_keyframes);
            map.dirty_covisibility_keyframes.swap(plan.next_dirty_covisibility_keyframes);
            map.dirty_landmarks.swap(plan.next_dirty_landmarks);
            map.removed_landmarks.swap(plan.next_removed_landmarks);
            map.landmark_erasures.swap(plan.next_landmark_erasures);
            map.trajectory.swap(plan.next_trajectory);
            map.warp_epoch = plan.next_warp_epoch;
            map.publication_reset = true;
            map.bumpGeometryVersion();
        }
    } // namespace

    BaStats SlamEngine::refineHighResMonocular(const HighResExtractFn& on_extract_highres,
                                               const double budget_seconds,
                                               const bool opt_mono_intrinsics) {
        BaStats result;
        last_highres_diag_ = {};
        if (!on_extract_highres || camera_.isRig() || camera_.monoCameraCount() != 1 ||
            !(budget_seconds > 1.0) || stop_.stop_requested()) {
            return result;
        }
        const auto t_start = Clock::now();
        const bool finite_budget = std::isfinite(budget_seconds);
        const auto deadline =
            finite_budget
                ? (t_start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(budget_seconds)))
                : Clock::time_point::max();
        auto rem_seconds = [&]() {
            if (!finite_budget)
                return std::numeric_limits<double>::infinity();
            const double el = std::chrono::duration<double>(Clock::now() - t_start).count();
            return std::max(0.0, budget_seconds - el);
        };
        auto expired = [&](const double margin_s = 0.0) {
            return stop_.stop_requested() || rem_seconds() <= margin_s;
        };

        std::vector<HighResKeyframeRequest> requests;
        std::vector<std::shared_ptr<Keyframe>> orig_kfs;
        double median_depth = 3.0;
        {
            std::lock_guard lock(map_.mutex);
            requests.reserve(map_.keyframe_order.size());
            orig_kfs.reserve(map_.keyframe_order.size());
            std::vector<double> depths;
            for (const uint32_t id : map_.keyframe_order) {
                const auto kf = map_.getKeyframe(id);
                if (!kf || kf->erased)
                    continue;
                HighResKeyframeRequest req;
                req.kf_id = kf->id;
                req.clip_id = kf->clip_id;
                req.timestamp = kf->timestamp;
                req.source_local_timestamp = kf->source_local_timestamp;
                req.source_pts = kf->source_pts;
                req.source_width = kf->source_image_width;
                req.source_height = kf->source_image_height;
                req.video_stream_index = kf->video_stream_index;
                req.source_video_path = kf->source_video_path;
                req.source_image_path = kf->source_image_path;
                requests.push_back(std::move(req));
                orig_kfs.push_back(kf);
                if (depths.size() < 4000) {
                    for (size_t i = 0; i < kf->landmark_ids.size() && depths.size() < 4000; i += 8) {
                        if (const uint32_t lm_id = kf->landmark_ids[i]; lm_id != 0) {
                            if (const auto lm = map_.getLandmark(lm_id)) {
                                const double d = (kf->pose_cw * lm->position).norm();
                                if (std::isfinite(d) && d > 1e-3)
                                    depths.push_back(d);
                            }
                        }
                    }
                }
            }
            if (!depths.empty())
                median_depth = std::max(0.25, exactMedian(depths));
        }
        if (requests.size() < 8 ||
            requests.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
            expired(0.8)) {
            return result;
        }

        // 1. Extract high-resolution SIFT keypoints + quantized RootSIFT descriptors on surviving keyframes only.
        const auto extract_deadline =
            finite_budget
                ? (t_start + std::chrono::duration_cast<Clock::duration>(
                                 std::chrono::duration<double>(std::max(0.5, budget_seconds * 0.60))))
                : Clock::time_point::max();
        std::vector<HighResKeyframeFeatures> extracted;
        if (!on_extract_highres(requests, extracted, extract_deadline) || expired(0.8))
            return result;
        const double t_extract = std::chrono::duration<double>(Clock::now() - t_start).count();

        std::unordered_map<uint32_t, size_t> kf_id_to_orig;
        kf_id_to_orig.reserve(orig_kfs.size());
        for (size_t i = 0; i < orig_kfs.size(); ++i)
            kf_id_to_orig[orig_kfs[i]->id] = i;

        std::vector<HrKfData> hr_kfs;
        hr_kfs.reserve(extracted.size());
        std::unordered_map<uint32_t, size_t> kf_id_to_hr;
        kf_id_to_hr.reserve(extracted.size());
        for (auto& feat : extracted) {
            const auto oit = kf_id_to_orig.find(feat.kf_id);
            if (oit == kf_id_to_orig.end() || kf_id_to_hr.contains(feat.kf_id))
                continue;
            const size_t n_pts = feat.pixels.size();
            if (n_pts < 60 || feat.sigmas.size() != n_pts || feat.descriptors.size() != n_pts * kRootSiftDim)
                continue;
            const auto& orig = orig_kfs[oit->second];
            HrKfData hk;
            hk.kf_id = feat.kf_id;
            hk.clip_id = orig->clip_id;
            hk.orig = orig;
            hk.pose_cw = orig->pose_cw;
            hk.center = orig->pose_cw.center();
            hk.z_dir = orig->pose_cw.R.row(2).transpose();
            hk.extract_width = feat.extract_width;
            hk.extract_height = feat.extract_height;
            hk.pixels = std::move(feat.pixels);
            hk.sigmas = std::move(feat.sigmas);
            hk.descriptors = std::move(feat.descriptors);
            kf_id_to_hr[hk.kf_id] = hr_kfs.size();
            hr_kfs.push_back(std::move(hk));
        }
        extracted.clear();
        extracted.shrink_to_fit();

        // Require >= 85% keyframe extraction coverage across ALL active keyframes.
        if (hr_kfs.size() < 8 || hr_kfs.size() * 100 < orig_kfs.size() * 85 || expired(0.8))
            return result;

        // 2. Select candidate pairs via O(N*K) 3D voxel hash and run chunked bounded-VRAM GPU matching.
        std::vector<std::pair<uint32_t, uint32_t>> cand_pairs;
        if (!selectHighResCandidatePairs(hr_kfs, kf_id_to_hr, map_, camera_.isFisheye(), median_depth,
                                         stop_, deadline, cand_pairs) ||
            expired(0.6)) {
            return result;
        }
        const auto t_match0 = Clock::now();
        std::vector<std::vector<std::pair<int, int>>> match_batch;
        if (!matchHighResPairsChunked(hr_kfs, cand_pairs, stop_, deadline, match_batch) || expired(0.6))
            return result;
        const double t_match = std::chrono::duration<double>(Clock::now() - t_match0).count();

        const size_t n_kf = hr_kfs.size();
        std::vector<uint32_t> kf_kp_offset(n_kf + 1, 0);
        size_t total_kps_sz = 0;
        for (size_t i = 0; i < n_kf; ++i) {
            total_kps_sz += hr_kfs[i].pixels.size();
            if (total_kps_sz > static_cast<size_t>(std::numeric_limits<uint32_t>::max() / 2))
                return result;
            kf_kp_offset[i + 1] = static_cast<uint32_t>(total_kps_sz);
        }
        if (kf_kp_offset[n_kf] == 0)
            return result;

        const Calibration& trk_cal0 = camera_.monoCalibration(0);
        const int ext_w = hr_kfs.front().extract_width > 0 ? hr_kfs.front().extract_width : trk_cal0.width;
        const int ext_h = hr_kfs.front().extract_height > 0 ? hr_kfs.front().extract_height : trk_cal0.height;
        const double res_ratio =
            (trk_cal0.width > 0 && ext_w > 0) ? std::clamp(double(trk_cal0.width) / double(ext_w), 0.25, 1.0) : 1.0;

        // Prepare GPS / gimbal / consecutive relative-rotation priors once.
        std::vector<std::shared_ptr<Keyframe>> ordered_orig;
        std::vector<uint32_t> pose_clips;
        ordered_orig.reserve(n_kf);
        pose_clips.reserve(n_kf);
        for (const auto& hk : hr_kfs) {
            ordered_orig.push_back(hk.orig);
            pose_clips.push_back(hk.clip_id);
        }
        const GpsSim3Fit gps_fit = fitGpsSim3(ordered_orig);
        const GimbalWorldFit gimbal_fit = fitGimbalWorldRotation(ordered_orig);
        std::vector<BaRelRotPrior> hr_rot_priors;
        appendConsecutiveRelRotPriors(ordered_orig, hr_rot_priors);

        std::vector<SE3> cur_poses(n_kf);
        for (size_t i = 0; i < n_kf; ++i)
            cur_poses[i] = hr_kfs[i].pose_cw;
        CameraModel cur_cam = camera_;

        std::vector<std::vector<int>> independent_groups;
        auto run_hr_ba_pass = [&](std::vector<SE3>& poses_io,
                                  CameraModel& cam_io,
                                  std::vector<BaPoint>& ba_points,
                                  std::vector<BaEdge>& ba_edges,
                                  const double pass_budget,
                                  const int max_iters,
                                  const int second_pass_iters,
                                  const double huber_px,
                                  const double outlier_chi2) -> BaStats {
            BaStats ps;
            if (ba_points.size() < 40 || ba_edges.size() < 200 || !(pass_budget > 0.35) || expired(0.0))
                return ps;
            std::vector<BaPose> ba_poses(n_kf);
            for (size_t i = 0; i < n_kf; ++i)
                ba_poses[i] = {hr_kfs[i].kf_id, poses_io[i], false};

            std::vector<BaPosPrior> pos_priors;
            std::vector<BaAbsRotPrior> abs_rot_priors;
            std::vector<BaDistPrior> dist_priors;
            if (gps_fit.valid) {
                const double eff_sigma_m = effectiveGpsSigmaM(1.5, gps_fit.median_err_m, 2.5);
                const double sigma_map = gps_fit.scale * eff_sigma_m;
                const double inv_var = 1.0 / std::max(1e-8, sigma_map * sigma_map);
                for (size_t i = 0; i < n_kf; ++i) {
                    if (const auto p_enu = framePositionEnu(
                            hr_kfs[i].orig->motion,
                            gps_fit.timeOffsetFor(hr_kfs[i].clip_id, hr_kfs[i].orig->motion))) {
                        pos_priors.push_back({int(i), gps_fit.mapCenter(*p_enu), inv_var, 2.5});
                    }
                }
            }
            if (gimbal_fit.valid) {
                const double sigma_rad = 3.0 * kDegToRad;
                const double inv_var = 1.0 / std::max(1e-8, sigma_rad * sigma_rad);
                for (size_t i = 0; i < n_kf; ++i) {
                    if (hr_kfs[i].orig->motion.attitude_is_gimbal &&
                        hr_kfs[i].orig->motion.world_from_camera_attitude) {
                        abs_rot_priors.push_back(
                            {int(i), gimbal_fit.priorRcw(*hr_kfs[i].orig->motion.world_from_camera_attitude),
                             inv_var, 2.5});
                    }
                }
            }
            auto groups = anchorMonocularBaComponents(ba_poses, ba_points, ba_edges, pose_clips, pos_priors, dist_priors,
                                                      opt_mono_intrinsics);

            BaOptions opts;
            opts.max_iterations = max_iters;
            opts.second_pass_iterations = second_pass_iters;
            opts.huber_delta_px = huber_px;
            opts.outlier_chi2 = outlier_chi2;
            opts.budget_seconds = pass_budget;
            opts.reject_outliers = true;
            opts.optimize_mono_intrinsics = opt_mono_intrinsics;
            opts.relative_gain_tol = opt_mono_intrinsics ? 2e-6 : 1e-5;
            opts.optimize_principal_point =
                opt_mono_intrinsics && (ba_poses.size() >= 15 && ba_points.size() >= 500);
            opts.initial_lambda = 1e-5;

            CameraModel refined_cam = cam_io;
            const std::vector<BaImuTripletPrior> no_imu_triplets;
            ps = optimizeBundleAdjustment(
                cam_io, ba_poses, ba_points, ba_edges, hr_rot_priors, opts, stop_,
                opt_mono_intrinsics ? &refined_cam : nullptr, pos_priors, abs_rot_priors, dist_priors,
                no_imu_triplets);
            if (!ps.applied || stop_.stop_requested()) {
                ps.applied = false;
                return ps;
            }
            for (const auto& bp : ba_poses) {
                if (!bp.pose_cw.R.allFinite() || !bp.pose_cw.t.allFinite()) {
                    ps.applied = false;
                    return ps;
                }
            }
            const double pre_f = cam_io.focal(0);
            const double post_f = refined_cam.focal(0);
            if (!std::isfinite(post_f) || post_f < 0.70 * pre_f || post_f > 1.40 * pre_f) {
                ps.applied = false;
                return ps;
            }
            independent_groups = std::move(groups);
            for (size_t i = 0; i < n_kf; ++i)
                poses_io[i] = ba_poses[i].pose_cw;
            if (opt_mono_intrinsics)
                cam_io = refined_cam;
            return ps;
        };

        // 3. Pass 1: Generous track build + warm-started Global BA.
        const auto t_trk1_0 = Clock::now();
        std::vector<BaPoint> ba_pts1;
        std::vector<BaEdge> ba_edges1;
        const size_t n_pts1 = buildHighResBaProblem(
            hr_kfs, kf_kp_offset, cand_pairs, match_batch, cur_poses, cur_cam, res_ratio,
            4.5, 3.0, 4.0, 1.2, 48000, 220000, stop_, deadline, ba_pts1, ba_edges1);
        const double t_trk1 = std::chrono::duration<double>(Clock::now() - t_trk1_0).count();
        if (n_pts1 < 40 || expired(0.4))
            return result;

        const auto t_ba1_0 = Clock::now();
        const double ba1_budget = std::min(12.0, rem_seconds() * 0.55);
        const auto pass1 = run_hr_ba_pass(
            cur_poses, cur_cam, ba_pts1, ba_edges1, ba1_budget, 32, 12, 2.0, 6.25);
        const double t_ba1 = std::chrono::duration<double>(Clock::now() - t_ba1_0).count();
        if (!pass1.applied || expired(0.2))
            return result;

        result = pass1;
        last_highres_diag_.ran_ba = true;

        // 4. Pass 2: Tight re-verification of cached matches under straightened Pass-1 poses/intrinsics + polish BA.
        double t_trk2 = 0.0;
        double t_ba2 = 0.0;
        size_t final_pts = ba_pts1.size();
        std::vector<BaPoint> final_ba_pts = std::move(ba_pts1);
        std::vector<BaEdge> final_ba_edges = std::move(ba_edges1);
        if (!expired(0.8)) {
            const auto t_trk2_0 = Clock::now();
            std::vector<BaPoint> ba_pts2;
            std::vector<BaEdge> ba_edges2;
            const size_t n_pts2 = buildHighResBaProblem(
                hr_kfs, kf_kp_offset, cand_pairs, match_batch, cur_poses, cur_cam, res_ratio,
                2.0, 1.5, 1.6, 0.9, 60000, 270000, stop_, deadline, ba_pts2, ba_edges2);
            t_trk2 = std::chrono::duration<double>(Clock::now() - t_trk2_0).count();
            if (n_pts2 >= 40 && !expired(0.5)) {
                const auto t_ba2_0 = Clock::now();
                // Reserve at least 0.35s for post-BA landmark refinement, frozen-support verification, and commit.
                const double ba2_budget = std::min(10.0, std::max(0.0, rem_seconds() - 0.35));
                const auto pass2 = run_hr_ba_pass(
                    cur_poses, cur_cam, ba_pts2, ba_edges2, ba2_budget, 26, 12, 1.5, 4.0);
                t_ba2 = std::chrono::duration<double>(Clock::now() - t_ba2_0).count();
                if (stop_.stop_requested())
                    return {};
                if (pass2.applied) {
                    result.iterations += pass2.iterations;
                    result.outlier_edges += pass2.outlier_edges;
                    result.initial_cost = pass2.initial_cost;
                    result.final_cost = pass2.final_cost;
                    result.final_lambda = pass2.final_lambda;
                    result.budget_exhausted = result.budget_exhausted || pass2.budget_exhausted;
                    final_pts = ba_pts2.size();
                    final_ba_pts = std::move(ba_pts2);
                    final_ba_edges = std::move(ba_edges2);
                }
            }
        }
        if (expired(0.0))
            return {};

        // Verify post-BA high-res reprojection quality AND total-active-KF HR coverage (>= 85% of orig_kfs).
        std::vector<double> hr_errs;
        hr_errs.reserve(final_ba_edges.size());
        std::vector<size_t> hr_kf_surviving_obs(n_kf, 0);
        for (const auto& e : final_ba_edges) {
            if (e.outlier || e.point_idx < 0 || size_t(e.point_idx) >= final_ba_pts.size() ||
                e.pose_idx < 0 || size_t(e.pose_idx) >= n_kf)
                continue;
            Eigen::Vector2d uv;
            if (cur_cam.projectRig(0, cur_poses[size_t(e.pose_idx)] * final_ba_pts[size_t(e.point_idx)].pos, uv,
                                   true)) {
                const double err = (uv - e.pixel).norm();
                if (std::isfinite(err)) {
                    hr_errs.push_back(err);
                    ++hr_kf_surviving_obs[size_t(e.pose_idx)];
                }
            }
        }
        if (hr_errs.size() < 200)
            return {};
        const double med_err_trk = exactMedian(hr_errs);
        if (!std::isfinite(med_err_trk) || med_err_trk > 1.5)
            return {};
        const auto well_supported = [&](size_t i) { return hr_kf_surviving_obs[i] >= 20; };
        const auto covered = [](size_t count, size_t total) { return count * 100 >= total * 85; };
        size_t hr_well_supported_kfs = 0;
        for (size_t i = 0; i < n_kf; ++i) {
            if (well_supported(i))
                ++hr_well_supported_kfs;
        }
        if (!covered(hr_well_supported_kfs, orig_kfs.size())) {
            LOG_WARN("High-res monocular refinement rejected: insufficient post-BA total-KF coverage ({}/{})",
                     hr_well_supported_kfs, orig_kfs.size());
            return {};
        }

        // 5. Snapshot tracking map, refine landmarks off-lock, align excluded KFs, verify frozen support,
        // and execute a strictly non-throwing prepare-and-swap commit (enforcing deadline throughout).
        const auto t_commit0 = Clock::now();
        std::vector<Stage3EKfSnapshot> kf_snaps;
        std::unordered_map<uint32_t, size_t> kf_id_to_snap;
        std::vector<LandmarkSnapshot> lm_snaps;
        std::vector<BaPose> orig_ba_poses;
        std::vector<BaPoint> orig_ba_points;
        std::vector<BaEdge> orig_ba_edges;
        {
            std::lock_guard lock(map_.mutex);
            kf_snaps.reserve(map_.keyframe_order.size());
            kf_id_to_snap.reserve(map_.keyframe_order.size());
            orig_ba_poses.reserve(map_.keyframe_order.size());
            for (const uint32_t id : map_.keyframe_order) {
                const auto kf = map_.getKeyframe(id);
                if (!kf || kf->erased)
                    continue;
                const size_t sidx = kf_snaps.size();
                kf_id_to_snap[kf->id] = sidx;
                Stage3EKfSnapshot ks;
                ks.kf_id = kf->id;
                ks.kf = kf;
                ks.orig_pose = kf->pose_cw;
                if (opt_mono_intrinsics) {
                    ks.obs_pixels.reserve(kf->observations.size());
                    ks.obs_sensors.reserve(kf->observations.size());
                    ks.obs_had_valid_bearing.reserve(kf->observations.size());
                    for (const auto& obs : kf->observations) {
                        ks.obs_pixels.push_back(obs.pixel);
                        ks.obs_sensors.push_back(camera_.effectiveSensor(obs.sensor, kf->mono_camera_index));
                        ks.obs_had_valid_bearing.push_back(
                            (obs.bearing_sensor.allFinite() && obs.bearing_sensor.squaredNorm() > 0.5) ? 1 : 0);
                    }
                }
                kf_snaps.push_back(std::move(ks));
                orig_ba_poses.push_back({kf->id, kf->pose_cw, false});
            }
            lm_snaps.reserve(map_.landmarks.size());
            orig_ba_points.reserve(map_.landmarks.size());
            for (const auto& [lm_id, lm] : map_.landmarks) {
                if (!lm || lm->erased || lm->observations.size() < 2)
                    continue;
                LandmarkSnapshot ls;
                ls.lm_id = lm->id;
                ls.orig_pos = lm->position;
                ls.obs.reserve(lm->observations.size());
                for (const auto& [kf_id, obs_idx] : lm->observations) {
                    const auto kf = map_.getKeyframe(kf_id);
                    if (!kf || kf->erased || obs_idx >= kf->observations.size())
                        continue;
                    const auto& obs = kf->observations[obs_idx];
                    const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
                    ls.obs.push_back({kf_id, obs_idx, obs.pixel, iv});
                }
                if (ls.obs.size() < 2)
                    continue;
                const int pt_idx = static_cast<int>(orig_ba_points.size());
                orig_ba_points.push_back({ls.lm_id, ls.orig_pos, false});
                for (const auto& o : ls.obs) {
                    const auto kit = kf_id_to_snap.find(o.kf_id);
                    if (kit == kf_id_to_snap.end())
                        continue;
                    Eigen::Vector2d uv_pre;
                    if (ls.orig_pos.allFinite() &&
                        camera_.projectRig(0, kf_snaps[kit->second].orig_pose * ls.orig_pos, uv_pre, false) &&
                        uv_pre.allFinite()) {
                        orig_ba_edges.push_back(
                            {int(kit->second), pt_idx, o.obs_idx, 0u, o.pixel, o.inv_var, false, 0.0, 0.0});
                    }
                }
                lm_snaps.push_back(std::move(ls));
            }
        }
        if (expired(0.0))
            return {};

        // A well-covered component cannot constrain a disconnected one. Keep the tracking
        // poses as seeds for the existing pose-only alignment in under-covered groups.
        for (const auto& group : independent_groups) {
            const size_t count = std::count_if(group.begin(), group.end(), well_supported);
            if (!covered(count, group.size())) {
                for (const int idx : group)
                    kf_id_to_hr.erase(hr_kfs[size_t(idx)].kf_id);
            }
        }

        std::unordered_map<uint32_t, SE3> cand_kf_poses;
        cand_kf_poses.reserve(kf_snaps.size());
        std::vector<uint32_t> unoptimized_kf_ids;
        for (const auto& ks : kf_snaps) {
            const auto hit = kf_id_to_hr.find(ks.kf_id);
            if (hit != kf_id_to_hr.end() && hr_kf_surviving_obs[hit->second] >= 12) {
                cand_kf_poses[ks.kf_id] = cur_poses[hit->second];
            } else {
                cand_kf_poses[ks.kf_id] = ks.orig_pose;
                unoptimized_kf_ids.push_back(ks.kf_id);
            }
        }

        std::vector<LandmarkRefineCandidate> lm_outs;
        if (!refineLandmarksOnSnapshot(lm_snaps, cand_kf_poses, cur_cam, stop_, deadline, lm_outs))
            return {};

        // Align any active KF excluded from HR BA via pose-only BA against candidate landmarks + calibration.
        if (!unoptimized_kf_ids.empty()) {
            std::unordered_set<uint32_t> unopt_set(unoptimized_kf_ids.begin(), unoptimized_kf_ids.end());
            std::unordered_map<uint32_t, std::vector<PoseOnlyObs>> unopt_obs;
            std::vector<size_t> touched_lm_indices;
            for (size_t li = 0; li < lm_snaps.size(); ++li) {
                bool touches_unopt = false;
                for (const auto& o : lm_snaps[li].obs) {
                    if (unopt_set.contains(o.kf_id)) {
                        touches_unopt = true;
                        if (lm_outs[li].ok && lm_outs[li].pos.allFinite())
                            unopt_obs[o.kf_id].push_back({lm_outs[li].pos, o.pixel, 0u, o.inv_var, false});
                    }
                }
                if (touches_unopt)
                    touched_lm_indices.push_back(li);
            }
            for (const uint32_t uid : unoptimized_kf_ids) {
                if (expired(0.0))
                    return {};
                auto& pobs = unopt_obs[uid];
                if (pobs.size() < 12) {
                    LOG_WARN("High-res monocular refinement rejected: excluded KF {} has only {} landmark obs for pose alignment",
                             uid, pobs.size());
                    return {};
                }
                const auto opt = optimizePoseOnly(cur_cam, cand_kf_poses[uid], pobs, std::nullopt, 10);
                if (opt.inliers < 12 || !opt.pose_cw.R.allFinite() || !opt.pose_cw.t.allFinite()) {
                    LOG_WARN("High-res monocular refinement rejected: excluded KF {} failed pose alignment (inliers={})",
                             uid, opt.inliers);
                    return {};
                }
                cand_kf_poses[uid] = opt.pose_cw;
            }
            if (!touched_lm_indices.empty() &&
                !refineLandmarksOnSnapshot(lm_snaps, cand_kf_poses, cur_cam, stop_, deadline, lm_outs,
                                           &touched_lm_indices)) {
                return {};
            }
        }
        if (expired(0.0))
            return {};

        const FrozenSupportEval guard = evaluateFrozenSupportGuard(
            camera_, cur_cam, orig_ba_poses, orig_ba_points, orig_ba_edges, cand_kf_poses, lm_snaps, lm_outs,
            stop_, deadline);
        if (guard.aborted)
            return {};
        last_highres_diag_.frozen_guard_evaluated = true;
        last_highres_diag_.frozen_guard_accepted = guard.accepted;
        last_highres_diag_.degraded_kfs = guard.degraded_kfs;
        last_highres_diag_.pre_high3_frac = guard.pre_high3_frac;
        last_highres_diag_.post_high3_frac = guard.post_high3_frac;
        if (!guard.accepted) {
            LOG_WARN("High-res monocular refinement rejected by frozen-support guard: "
                     "frozen_cost {:.1f}->{:.1f} (limit {:.1f}), frozen_med {:.3f}->{:.3f}px (limit {:.3f}px), "
                     "high3 {:.2f}%->{:.2f}%, retained_lms {}/{}, surviving_frozen_obs {}/{}, degraded_kfs {}",
                     guard.pre_cost, guard.post_cost, guard.max_cost,
                     guard.pre_med_px, guard.post_med_px, guard.max_med_px,
                     guard.pre_high3_frac * 100.0, guard.post_high3_frac * 100.0,
                     guard.retained_lms, guard.total_frozen_lms,
                     guard.surviving_frozen_obs, orig_ba_edges.size(), guard.degraded_kfs);
            return {};
        }

        Stage3ECommitPlan plan;
        if (!prepareTransactionalStage3ECommit(map_, kf_snaps, kf_id_to_snap, cand_kf_poses, lm_snaps, lm_outs,
                                               cur_cam, opt_mono_intrinsics, stop_, deadline, plan)) {
            return {};
        }

        if (highres_before_commit_hook_)
            highres_before_commit_hook_();

        {
            std::lock_guard lock(map_.mutex);
            if (expired(0.0))
                return {};
            applyTransactionalStage3ECommit(map_, camera_, submap_initializer_, plan);
        }
        last_highres_diag_.committed = true;

        // Report matched frozen-support pre/post costs so Stage 3E and finish() telemetry always describe
        // the same tracking observation domain.
        result.initial_cost = guard.pre_cost;
        result.final_cost = guard.post_cost;

        const double t_commit = std::chrono::duration<double>(Clock::now() - t_commit0).count();
        const double t_total = std::chrono::duration<double>(Clock::now() - t_start).count();
        const Calibration& fin_cal = camera_.monoCalibration(0);
        const double ext_med_px = med_err_trk / res_ratio;
        LOG_INFO("High-res monocular keyframe refinement ({}x{}): {} KFs, {} pairs, {} tracks, {} obs, "
                 "reproj med {:.3f}px @ {}x{} ({:.3f}px @ {}x{}), "
                 "frozen_cost {:.1f}->{:.1f}, frozen_med {:.3f}->{:.3f}px, high3 {:.2f}%->{:.2f}%, "
                 "retained_lms {}/{}, surviving_obs {}/{}, covis_rebuilt {}, "
                 "intr f={:.2f} cx={:.2f} cy={:.2f} k1={:.5f} k2={:.5f}, "
                 "t={:.2f}s (extract={:.2f}s match={:.2f}s trk={:.2f}s ba={:.2f}s commit={:.2f}s)",
                 ext_w, ext_h, n_kf, cand_pairs.size(), final_pts, hr_errs.size(),
                 ext_med_px, ext_w, ext_h, med_err_trk, fin_cal.width, fin_cal.height,
                 guard.pre_cost, guard.post_cost, guard.pre_med_px, guard.post_med_px,
                 guard.pre_high3_frac * 100.0, guard.post_high3_frac * 100.0,
                 guard.retained_lms, guard.total_frozen_lms, guard.surviving_frozen_obs, orig_ba_edges.size(),
                 plan.covis_rebuilt_count, fin_cal.fx, fin_cal.cx, fin_cal.cy, fin_cal.k[0], fin_cal.k[1],
                 t_total, t_extract, t_match, t_trk1 + t_trk2, t_ba1 + t_ba2, t_commit);
        return result;
    }

    BaStats SlamEngine::finish(const std::function<void()>& on_progress,
                               const std::function<bool(SlamMap&, CameraModel&)>& on_refine_camera,
                               const HighResExtractFn& on_extract_highres,
                               const std::function<void(std::string_view)>& on_stage) {
        const auto report_stage = [&](const std::string_view stage_msg) {
            if (on_stage)
                on_stage(stage_msg);
        };
        // Drain mapping & loop queues cooperatively while allowing UI progress updates.
        if (!config_.deterministic_ordered_mapping) {
            drainMapping(on_progress);
            if (config_.enable_loop_closure) {
                for (;;) {
                    bool done = false;
                    {
                        std::unique_lock lock(loop_queue_mutex_);
                        done = loop_queue_cv_.wait_for(lock, std::chrono::milliseconds(100), [&] {
                            return (loop_queue_.empty() && reloc_bridge_queue_.empty() && !loop_busy_) || loop_stop_;
                        });
                    }
                    if (done)
                        break;
                    if (on_progress)
                        on_progress();
                }
            }
        }
        stopWorkers();
        rethrowWorkerErrorIfAny();
        maybeLogTrackingProgress(/*force=*/true);

        BaStats stats;
        const double total_budget = final_global_ba_budget_seconds_.load();
        if (!(total_budget > 0.0) || stop_.stop_requested()) {
            if (!stop_.stop_requested() &&
                (early_mono_calibrated_ || early_mono_calib_passes_ > 0 || map_.warp_epoch > 0)) {
                std::lock_guard lock(map_.mutex);
                (void)map_.refineTrajectoryAgainstMap(camera_);
            }
            return stats;
        }

        // Stage 1: Repair isolated single-keyframe pose glitches and enrich cross-frame spatial & PlaceDB covisibility.
        report_stage("Enriching spatial covisibility");
        (void)repairOutlierKeyframes();
        std::vector<DeferredLoopSeed> deferred_loops;
        std::vector<detail::LoopPoseVote> pose_votes;
        (void)enrichSpatialCovisibility(/*allow_pnp_bridge=*/true, &deferred_loops, /*reproj_gate_px=*/5.5,
                                        /*wide_baseline=*/false, &pose_votes);
        if (config_.enable_loop_closure && !stop_.stop_requested() && reanchorLostKeyframes(pose_votes) > 0 &&
            !stop_.stop_requested()) {
            (void)repairOutlierKeyframes();
            // The first seeds measured the poses that just moved.
            deferred_loops.clear();
            (void)enrichSpatialCovisibility(/*allow_pnp_bridge=*/true, &deferred_loops, /*reproj_gate_px=*/5.5);
        }
        if (!deferred_loops.empty() && config_.enable_loop_closure && !stop_.stop_requested()) {
            std::sort(deferred_loops.begin(), deferred_loops.end(),
                      [](const DeferredLoopSeed& x, const DeferredLoopSeed& y) {
                          return x.opt_inliers > y.opt_inliers;
                      });
            std::vector<DeferredLoopSeed> selected_seeds;
            for (const auto& seed : deferred_loops) {
                if (selected_seeds.size() >= 16 || stop_.stop_requested())
                    break;
                bool near_applied = false;
                for (const auto& prev : selected_seeds) {
                    if (std::abs(int64_t(seed.curr_kf_id) - int64_t(prev.curr_kf_id)) < 6 &&
                        std::abs(int64_t(seed.cand_kf_id) - int64_t(prev.cand_kf_id)) < 6) {
                        near_applied = true;
                        break;
                    }
                }
                if (near_applied)
                    continue;
                selected_seeds.push_back(seed);
            }
            if (!selected_seeds.empty() && applyDeferredLoopSeeds(selected_seeds) > 0 && !stop_.stop_requested())
                (void)enrichSpatialCovisibility(/*allow_pnp_bridge=*/true, nullptr, /*reproj_gate_px=*/5.5);
        }
        if (on_progress)
            on_progress();

        // Stage 2: Optional post-SLAM global rig calibration refinement (moved after pre-BA VI
        // metric rescaling when a metric IMU is attached, so non-concentric rig baselines match scale=1.0).
        bool ran_stage2_refine = false;
        const bool has_vi_imu_kfs = [&]() {
            std::lock_guard lock(map_.mutex);
            size_t cnt = 0;
            for (const uint32_t id : map_.keyframe_order) {
                const auto kf = map_.getKeyframe(id);
                if (kf && !kf->erased && kf->motion.source && kf->motion.source->has_calibrated_accel &&
                    kf->motion.source->samples.size() >= 100) {
                    if (++cnt >= 12)
                        return true;
                }
            }
            return false;
        }();
        if (on_refine_camera && !has_vi_imu_kfs && !stop_.stop_requested()) {
            report_stage("Refining rig calibration");
            CameraModel refined = camera_;
            if (on_refine_camera(map_, refined))
                updateCameraModel(refined);
            ran_stage2_refine = true;
            if (on_progress)
                on_progress();
        }

        const auto ba_start = std::chrono::steady_clock::now();
        // Refine monocular intrinsics automatically for auto-estimated profiles
        // (auto pinhole or auto circular fisheye) and nominal embedded fisheye profiles
        // (anchored tightly to their factory prior); preserve supplied calibration files intact.
        const bool opt_mono_intrinsics =
            !camera_.isRig() && camera_.monoCameraCount() == 1 &&
            (camera_.monoCalibration().isAutoEstimated() ||
             camera_.monoCalibration().isNominalEmbeddedFisheye());

        struct ViMetricState {
            bool active = false;
            bool deskewed = false;
            bool map_rescaled = false;
            double last_rescale = 1.0;
            double gyro_med_deg = 1.0;
            double vel_rms_mps = 0.0;
            uint32_t clip_id = 0;
            std::shared_ptr<const ImuMeasurements> imu_src;
            double timeshift_s = 0.0;
            double readout_s = 0.0;
            double readout_reduction = 0.0;
            Eigen::Matrix3d R_rig_imu = Eigen::Matrix3d::Identity();
            Eigen::Vector3d gyro_bias = Eigen::Vector3d::Zero();
            Eigen::Vector3d accel_bias = Eigen::Vector3d::Zero();
            Eigen::Vector3d gravity_world = Eigen::Vector3d(0.0, 0.0, -9.80665);
        } vi_state;
        vi_state.map_rescaled = early_vi_rescaled_;

        auto run_global_ba_pass = [&](double budget_seconds, int max_iters, int second_pass_iters,
                                      double pre_ba_max_err_sq, bool opt_mono,
                                      double gps_sigma_m, double gimbal_sigma_deg,
                                      double initial_lambda,
                                      double outlier_chi2 = 5.991,
                                      double imu_weight_mult = 75.0,
                                      bool lock_metric_scale = false,
                                      double gps_noise_mult = 1.5,
                                      double relative_gain_tol_override = 0.0) -> BaStats {
            BaStats pass_stats;
            if (!(budget_seconds > 0.25) || stop_.stop_requested())
                return pass_stats;

            constexpr double kNearDepthM = 10.0;
            std::vector<BaPose> ba_poses;
            std::vector<BaPoint> ba_points;
            std::vector<BaEdge> ba_edges;
            std::vector<uint32_t> ba_pose_clips;
            std::vector<BaRelRotPrior> rot_priors;
            std::vector<BaPosPrior> pos_priors;
            std::vector<BaAbsRotPrior> abs_rot_priors;
            std::vector<BaDistPrior> dist_priors;
            std::vector<BaImuTripletPrior> imu_triplets;
            std::vector<std::pair<uint32_t, uint32_t>> pre_ba_outliers;
            GpsSim3Fit gps_fit;
            GimbalWorldFit gimbal_fit;

            {
                std::lock_guard lock(map_.mutex);
                if (map_.numKeyframes() < 3 || map_.numLandmarks() < 30)
                    return pass_stats;

                std::unordered_map<uint32_t, int> kf_to_idx;
                std::vector<std::shared_ptr<Keyframe>> ordered_kfs;
                for (const uint32_t id : map_.keyframe_order) {
                    if (auto kf = map_.getKeyframe(id)) {
                        kf_to_idx[id] = int(ba_poses.size());
                        ba_poses.push_back({id, kf->pose_cw, ba_poses.empty()}); // fix first surviving KF
                        ba_pose_clips.push_back(kf->clip_id);
                        ordered_kfs.push_back(kf);
                    }
                }

                std::unordered_map<uint32_t, int> lm_to_idx;
                ba_points.reserve(map_.landmarks.size());
                ba_edges.reserve(map_.landmarks.size() * 4);

                for (const auto& [lm_id, lm] : map_.landmarks) {
                    if (!lm || lm->erased || lm->observations.size() < 2)
                        continue;
                    int valid_obs = 0;
                    for (const auto& [okf_id, obs_idx] : lm->observations)
                        if (kf_to_idx.contains(okf_id))
                            ++valid_obs;
                    if (valid_obs < 2)
                        continue;
                    const int pidx = int(ba_points.size());
                    lm_to_idx[lm_id] = pidx;
                    ba_points.push_back({lm_id, lm->position, false});
                    for (const auto& [okf_id, obs_idx] : lm->observations) {
                        const auto it = kf_to_idx.find(okf_id);
                        if (it == kf_to_idx.end())
                            continue;
                        const auto okf = map_.getKeyframe(okf_id);
                        if (!okf || obs_idx >= okf->observations.size())
                            continue;
                        const auto& obs = okf->observations[obs_idx];
                        const unsigned s = camera_.effectiveSensor(obs.sensor, okf->mono_camera_index);
                        Eigen::Vector2d uv_chk;
                        if (!camera_.projectRig(s, okf->pose_cw * lm->position, uv_chk, false) ||
                            (uv_chk - obs.pixel).squaredNorm() > pre_ba_max_err_sq) {
                            pre_ba_outliers.emplace_back(okf_id, obs_idx);
                            continue;
                        }
                        const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
                        // Keep the full low-parallax near-field sample for estimating the fallback scale.
                        const double raw_depth_m =
                            (lm->max_parallax_deg < 4.0f && okf->has_mono_depth &&
                             obs_idx < okf->obs_mono_depth.size() &&
                             okf->obs_mono_depth[obs_idx] <= kNearDepthM)
                                ? double(okf->obs_mono_depth[obs_idx])
                                : 0.0;
                        ba_edges.push_back({it->second, pidx, obs_idx, s, obs.pixel, iv, false, raw_depth_m, 0.0});
                    }
                }

                // Consecutive & multi-stride qualified IMU relative rotation priors across global keyframes.
                const double vi_base_rot_sig =
                    std::clamp(vi_state.gyro_med_deg * kDegToRad * 1.6, 0.0028, 0.012);
                const Eigen::Matrix3d R_vi_delta =
                    (vi_state.active && vi_state.imu_src)
                        ? Eigen::Matrix3d(vi_state.R_rig_imu * vi_state.imu_src->rig_from_imu.transpose())
                        : Eigen::Matrix3d::Identity();
                appendConsecutiveRelRotPriors(ordered_kfs, rot_priors, vi_state.active, vi_state.clip_id,
                                              vi_state.imu_src.get(), vi_state.gyro_bias, vi_state.timeshift_s,
                                              vi_base_rot_sig, R_vi_delta);

                // Multi-stride calibrated gyro rotation priors (2s..12s spans) directly stiffen
                // low-frequency corridor yaw bending that consecutive-only edges cannot resist.
                if (vi_state.active && vi_state.imu_src && vi_state.gyro_med_deg < 0.60) {
                    constexpr std::array<size_t, 4> kRotStrides = {4, 10, 22, 36};
                    for (const size_t stride : kRotStrides) {
                        const size_t step = (stride <= 4) ? 2 : (stride / 2);
                        for (size_t i = 0; i + stride < ordered_kfs.size(); i += step) {
                            const auto& ka = ordered_kfs[i];
                            const auto& kb = ordered_kfs[i + stride];
                            if (ka->clip_id != vi_state.clip_id || kb->clip_id != vi_state.clip_id)
                                continue;
                            if (ka->motion.source != vi_state.imu_src || kb->motion.source != vi_state.imu_src)
                                continue;
                            const double dt = kb->timestamp - ka->timestamp;
                            if (dt < 0.8 || dt > 12.0)
                                continue;
                            const auto interval = integrateRelativeRotation(
                                ka->motion, kb->motion, vi_state.gyro_bias, 12.5, vi_state.timeshift_s);
                            if (!interval)
                                continue;
                            const double sigma = std::hypot(vi_base_rot_sig, 0.0007 * std::sqrt(interval->dt));
                            constexpr double kStrideMult = 20.0;
                            const Eigen::Matrix3d R_ji =
                                R_vi_delta * interval->current_from_previous * R_vi_delta.transpose();
                            rot_priors.push_back({int(i), int(i + stride), R_ji,
                                                  kStrideMult / (sigma * sigma),
                                                  2.5 * std::sqrt(kStrideMult)});
                        }
                    }
                }

                // Velocity-eliminated 3-pose IMU preintegration priors in metric Z-up world coordinates
                // (and/or soft macro-chord anchors when preserving global metric scale during pure
                // visual+gyro polish).
                if (vi_state.active && vi_state.imu_src && (imu_weight_mult > 0.0 || lock_metric_scale)) {
                    std::vector<int> vi_kf_indices;
                    vi_kf_indices.reserve(ordered_kfs.size());
                    for (size_t i = 0; i < ordered_kfs.size(); ++i) {
                        if (ordered_kfs[i]->clip_id == vi_state.clip_id &&
                            ordered_kfs[i]->motion.source == vi_state.imu_src)
                            vi_kf_indices.push_back(int(i));
                    }
                    if (vi_kf_indices.size() >= 6) {
                        if (imu_weight_mult > 0.0) {
                            const Eigen::Matrix3d& R_ri = vi_state.R_rig_imu;
                            const Eigen::Vector3d& l_r = vi_state.imu_src->t_rig_imu;
                            const Eigen::Vector3d& g_world = vi_state.gravity_world;
                            struct TripletKey {
                                int a = 0;
                                int b = 0;
                                int c = 0;
                                bool operator==(const TripletKey&) const = default;
                            };
                            struct TripletKeyHash {
                                size_t operator()(const TripletKey& k) const noexcept {
                                    size_t h = std::hash<int>{}(k.a);
                                    h ^= std::hash<int>{}(k.b) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                                    h ^= std::hash<int>{}(k.c) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                                    return h;
                                }
                            };
                            std::unordered_set<TripletKey, TripletKeyHash> seen_triplets;
                            auto add_macro_chain = [&](size_t start_offset, double min_span_s, double max_span_s,
                                                       double weight_scale, bool skip_seen) {
                                std::vector<int> chain;
                                chain.reserve(vi_kf_indices.size());
                                for (size_t j = start_offset; j < vi_kf_indices.size(); ++j) {
                                    const int idx = vi_kf_indices[j];
                                    if (chain.empty()) {
                                        chain.push_back(idx);
                                    } else {
                                        const double dt = ordered_kfs[size_t(idx)]->timestamp -
                                                          ordered_kfs[size_t(chain.back())]->timestamp;
                                        if (dt >= min_span_s)
                                            chain.push_back(idx);
                                    }
                                }
                                const double min_dt = std::min(0.30, 0.85 * min_span_s);
                                for (size_t m = 0; m + 2 < chain.size(); ++m) {
                                    const int ia = chain[m];
                                    const int ib = chain[m + 1];
                                    const int ic = chain[m + 2];
                                    const TripletKey tkey{ia, ib, ic};
                                    if (skip_seen && seen_triplets.contains(tkey))
                                        continue;
                                    const double ta = ordered_kfs[size_t(ia)]->timestamp + vi_state.timeshift_s;
                                    const double tb = ordered_kfs[size_t(ib)]->timestamp + vi_state.timeshift_s;
                                    const double tc = ordered_kfs[size_t(ic)]->timestamp + vi_state.timeshift_s;
                                    const auto pre1 = preintegrateImuInterval(
                                        *vi_state.imu_src, ta, tb, vi_state.gyro_bias, vi_state.accel_bias);
                                    const auto pre2 = preintegrateImuInterval(
                                        *vi_state.imu_src, tb, tc, vi_state.gyro_bias, vi_state.accel_bias);
                                    if (!pre1.valid || !pre2.valid ||
                                        pre1.dt < min_dt || pre2.dt < min_dt ||
                                        pre1.dt > max_span_s || pre2.dt > max_span_s ||
                                        std::abs(pre1.dt - (tb - ta)) > 0.02 ||
                                        std::abs(pre2.dt - (tc - tb)) > 0.02)
                                        continue;
                                    const double alpha_a = 1.0 / pre1.dt;
                                    const double alpha_b = -(1.0 / pre1.dt + 1.0 / pre2.dt);
                                    const double alpha_c = 1.0 / pre2.dt;
                                    const Eigen::Vector3d m_a = R_ri * (pre1.dv - pre1.dp / pre1.dt);
                                    const Eigen::Vector3d m_b = R_ri * (pre2.dp / pre2.dt);
                                    // Adapt velocity-change noise floor to empirically measured VI alignment
                                    // residual so calibrated IMUs get tight coupling without over-weighting noisy IMUs.
                                    const double sigma_mps = std::max({
                                        0.025,
                                        0.035 * std::sqrt(pre1.dt + pre2.dt),
                                        1.5 * vi_state.vel_rms_mps,
                                    });
                                    // Weight each macro-triplet to balance correlated visual observation multiplicity
                                    // (~1000 obs/KF) while keeping the Huber transition at exactly 2.5 * sigma_mps.
                                    const double kImuWeightMult = std::max(1.0, imu_weight_mult * weight_scale);
                                    BaImuTripletPrior tp;
                                    tp.pose_a = ia;
                                    tp.pose_b = ib;
                                    tp.pose_c = ic;
                                    tp.alpha_a = alpha_a;
                                    tp.alpha_b = alpha_b;
                                    tp.alpha_c = alpha_c;
                                    tp.v_a = alpha_a * l_r - m_a;
                                    tp.v_b = alpha_b * l_r - m_b;
                                    tp.v_c = alpha_c * l_r;
                                    tp.g_term = 0.5 * g_world * (pre1.dt + pre2.dt);
                                    tp.inv_var = kImuWeightMult / (sigma_mps * sigma_mps);
                                    tp.huber_delta = 2.5 * std::sqrt(kImuWeightMult);
                                    seen_triplets.insert(tkey);
                                    imu_triplets.push_back(tp);
                                }
                            };
                            add_macro_chain(0, 0.60, 1.80, 1.0, /*skip_seen=*/false);
                            // Interleaved half-shifted chain so intermediate keyframes also receive direct IMU coupling.
                            size_t mid_start = 1;
                            while (mid_start < vi_kf_indices.size() &&
                                   ordered_kfs[size_t(vi_kf_indices[mid_start])]->timestamp -
                                           ordered_kfs[size_t(vi_kf_indices[0])]->timestamp <
                                       0.30) {
                                ++mid_start;
                            }
                            if (mid_start < vi_kf_indices.size())
                                add_macro_chain(mid_start, 0.60, 1.80, 1.0, /*skip_seen=*/false);
                            // Wide-span triplet chain (1.25s..3.2s legs) captures larger velocity changes
                            // across turns and corridor accelerations for stronger local horizontal scale observability.
                            add_macro_chain(0, 1.25, 3.20, 0.8, /*skip_seen=*/false);
                            // Short-span chain (~0.25-1.0s) captures sub-second velocity changes (e.g., ~2 Hz
                            // motion oscillations) that longer integration windows average out, skipping any
                            // triplet already emitted by the longer chains.
                            add_macro_chain(0, 0.25, 1.00, 0.7, /*skip_seen=*/true);
                        }
                        if (lock_metric_scale && vi_kf_indices.size() >= 6) {
                            // Soft macro-chord anchors spanning the trajectory preserve global metric scale
                            // against tiny-baseline rig drift without coupling to local IMU accelerations.
                            std::vector<int> anchors;
                            const size_t num_anchors = (imu_weight_mult <= 0.0) ? 7 : 5;
                            for (size_t a = 0; a < num_anchors; ++a) {
                                const size_t pos = (a * (vi_kf_indices.size() - 1)) / (num_anchors - 1);
                                anchors.push_back(vi_kf_indices[pos]);
                            }
                            const double rel_sig = 0.015;
                            for (size_t a = 0; a < anchors.size(); ++a) {
                                for (size_t b = a + 1; b < anchors.size(); ++b) {
                                    const int ia = anchors[a], ib = anchors[b];
                                    const double d = (ba_poses[size_t(ib)].pose_cw.center() -
                                                      ba_poses[size_t(ia)].pose_cw.center())
                                                         .norm();
                                    if (std::isfinite(d) && d >= 1.0) {
                                        const double sig_d = std::max(0.03, rel_sig * d);
                                        dist_priors.push_back({ia, ib, d, 1.0 / (sig_d * sig_d)});
                                    }
                                }
                            }
                        }
                    }
                }

                // Soft global GPS ENU position priors and global gimbal attitude priors (if present & verified).
                gps_fit = fitGpsSim3(ordered_kfs);
                if (gps_fit.valid && gps_sigma_m > 0.0) {
                    const double eff_sigma_m =
                        effectiveGpsSigmaM(gps_sigma_m, gps_fit.median_err_m, gps_noise_mult);
                    const double sigma_map = gps_fit.scale * eff_sigma_m;
                    const double inv_var = 1.0 / std::max(1e-8, sigma_map * sigma_map);
                    pos_priors.reserve(ordered_kfs.size());
                    for (size_t i = 0; i < ordered_kfs.size(); ++i) {
                        if (const auto p_enu = framePositionEnu(
                                ordered_kfs[i]->motion,
                                gps_fit.timeOffsetFor(ordered_kfs[i]->clip_id, ordered_kfs[i]->motion))) {
                            pos_priors.push_back({int(i), gps_fit.mapCenter(*p_enu), inv_var, 2.5});
                        }
                    }
                }
                gimbal_fit = fitGimbalWorldRotation(ordered_kfs);
                if (gimbal_fit.valid && gimbal_sigma_deg > 0.0) {
                    const double sigma_rad = gimbal_sigma_deg * kDegToRad;
                    const double inv_var = 1.0 / std::max(1e-8, sigma_rad * sigma_rad);
                    abs_rot_priors.reserve(ordered_kfs.size());
                    for (size_t i = 0; i < ordered_kfs.size(); ++i) {
                        if (ordered_kfs[i]->motion.attitude_is_gimbal &&
                            ordered_kfs[i]->motion.world_from_camera_attitude) {
                            abs_rot_priors.push_back(
                                {int(i), gimbal_fit.priorRcw(*ordered_kfs[i]->motion.world_from_camera_attitude),
                                 inv_var, 2.5});
                        }
                    }
                }
                // When global GPS + gimbal priors fix all gauge DOFs, allow KF 0 to refine freely as well.
                if (pos_priors.size() >= 10 && abs_rot_priors.size() >= 10 && !ba_poses.empty())
                    ba_poses[0].fixed = false;
            }

            if (ba_poses.size() < 3 || ba_points.size() < 30)
                return pass_stats;

            std::string ba_pass_msg = std::format(
                "Global BA pass: {} KFs, {} pts, {} edges",
                ba_poses.size(), ba_points.size(), ba_edges.size());
            if (!pre_ba_outliers.empty())
                ba_pass_msg += std::format(" (pre_ba_out={})", pre_ba_outliers.size());
            if (!rot_priors.empty())
                ba_pass_msg += std::format(", {} rot priors", rot_priors.size());
            if (!imu_triplets.empty())
                ba_pass_msg += std::format(", {} IMU triplets", imu_triplets.size());
            if (!pos_priors.empty()) {
                ba_pass_msg += std::format(", {} GPS priors (med={:.2f}m, s={:.4f}, dt={:+.2f}s)",
                                           pos_priors.size(),
                                           gps_fit.valid ? gps_fit.median_err_m : 0.0,
                                           gps_fit.valid ? gps_fit.scale : 0.0,
                                           gps_fit.valid ? gps_fit.time_offset_s : 0.0);
            }
            if (!abs_rot_priors.empty()) {
                ba_pass_msg += std::format(", {} gimbal priors (med={:.2f}deg)",
                                           abs_rot_priors.size(),
                                           gimbal_fit.valid ? gimbal_fit.median_err_deg : 0.0);
            }
            if (config_.quiet_logs)
                LOG_DEBUG("{}", ba_pass_msg);
            else
                LOG_INFO("{}", ba_pass_msg);

            // Measure pre-BA median consecutive KF baseline for monocular / concentric-rig scale gauge preservation.
            auto median_baseline = [&](const std::vector<BaPose>& ps) {
                std::vector<double> d;
                d.reserve(ps.size());
                for (size_t i = 1; i < ps.size(); ++i) {
                    if (i < ba_pose_clips.size() && ba_pose_clips[i] != ba_pose_clips[i - 1])
                        continue;
                    const double b = (ps[i].pose_cw.center() - ps[i - 1].pose_cw.center()).norm();
                    if (std::isfinite(b) && b > 1e-6)
                        d.push_back(b);
                }
                return d.empty() ? 0.0 : medianOf(std::move(d));
            };
            const double max_rig_baseline = camera_.maxPairwiseBaseline();
            const bool has_metric_imu = imu_triplets.size() >= 10;
            const bool free_scale_gauge =
                (!camera_.isRig() || max_rig_baseline < 0.10) && pos_priors.size() < 10 &&
                !has_metric_imu && dist_priors.empty();
            const double pre_mono_scale = free_scale_gauge ? median_baseline(ba_poses) : 0.0;

            // Camera-balanced adaptive metric depth priors for free-scale non-fisheye monocular Global BA
            // (both calibrated and auto-calibrated): stays whisper-quiet on coherent closed maps while
            // arresting open-loop monocular scale drift. Falls back to near-field low-parallax anchoring
            // when monocular depth lacks cross-view consensus or on fisheye lenses.
            bool global_depth_priors_applied = false;
            if (!camera_.isRig() && free_scale_gauge && !camera_.isFisheye() && !config_.enable_inertial_recovery &&
                !lock_metric_scale && !vi_state.active && !vi_state.map_rescaled &&
                pos_priors.empty() && imu_triplets.empty() &&
                loop_closures_.load(std::memory_order_relaxed) == 0 &&
                mono_metric_scale_initialized_.load(std::memory_order_acquire)) {
                std::lock_guard lock(map_.mutex);
                global_depth_priors_applied = addGlobalDepthPriors(map_, ba_poses, ba_points, ba_edges);
            }
            if (!global_depth_priors_applied && !camera_.isRig() && free_scale_gauge &&
                loop_closures_.load(std::memory_order_relaxed) == 0 &&
                mono_metric_scale_initialized_.load(std::memory_order_acquire)) {
                const auto visual_depth = [&](const BaEdge& e) {
                    return (ba_poses[size_t(e.pose_idx)].pose_cw * ba_points[size_t(e.point_idx)].pos).z();
                };
                std::vector<double> all_ratios;
                all_ratios.reserve(std::min<size_t>(ba_edges.size(), 4096));
                for (const auto& e : ba_edges) {
                    if (e.outlier || !(e.depth_prior > 0.20))
                        continue;
                    const double zc = visual_depth(e);
                    if (std::isfinite(zc) && zc > 0.05) {
                        all_ratios.push_back(zc / e.depth_prior);
                        if (all_ratios.size() >= 4096)
                            break;
                    }
                }
                if (all_ratios.size() >= 30) {
                    const double s_global = medianOf(std::move(all_ratios));
                    if (std::isfinite(s_global) && s_global >= 0.10 && s_global <= 10.0) {
                        std::lock_guard lock(map_.mutex);
                        // Reject a distant visual point only if both the keyframe's metric gauge
                        // and the fitted scale place it beyond the near field. Either can drift.
                        const auto is_distant = [&](const BaEdge& e) {
                            const double z = visual_depth(e);
                            if (!(z > kNearDepthM * s_global))
                                return false;
                            const auto kf = map_.getKeyframe(ba_poses[size_t(e.pose_idx)].kf_id);
                            if (!kf || !(kf->map_units_per_meter > 0.0 && z > kNearDepthM * kf->map_units_per_meter))
                                return false;
                            const auto lm = map_.getLandmark(ba_points[size_t(e.point_idx)].lm_id);
                            if (!lm)
                                return false;
                            // Approximate both ends of the disparity with this observation's sigma.
                            // The map stores the maximum parallax but not the pair that produced it.
                            // Vanishing parallax makes the lower bound nonpositive and keeps the prior.
                            const double angular_sigma = 1.0 / (std::sqrt(e.inv_var) * std::max(100.0, camera_.focal(e.sensor)));
                            const double uncertainty = relativeDepthUncertainty(angular_sigma, lm->max_parallax_deg * kDegToRad);
                            const double lower_z = z * (1.0 - 2.0 * uncertainty);
                            return lower_z > e.depth_prior * std::max(kf->map_units_per_meter, s_global);
                        };
                        for (auto& e : ba_edges) {
                            if (e.depth_prior > 0.20 && !is_distant(e)) {
                                e.depth_prior *= s_global;
                                e.depth_inv_var = 1.5;
                            }
                        }
                    }
                }
            }

            // Anchor gauge (and scale for monocular / concentric zero-baseline rigs) per connected
            // covisibility component so neither free-scale damping nor post-dropout islands can collapse.
            if (pos_priors.size() < 10 && ba_poses.size() >= 2) {
                std::vector<int> uf(ba_poses.size());
                for (size_t i = 0; i < uf.size(); ++i)
                    uf[i] = int(i);
                auto uf_find = [&](int x) {
                    while (uf[x] != x) {
                        uf[x] = uf[uf[x]];
                        x = uf[x];
                    }
                    return x;
                };
                std::vector<int> pt_first_pose(ba_points.size(), -1);
                for (const auto& e : ba_edges) {
                    if (e.outlier || e.point_idx < 0 || size_t(e.point_idx) >= ba_points.size())
                        continue;
                    int& fp = pt_first_pose[e.point_idx];
                    if (fp < 0) {
                        fp = e.pose_idx;
                    } else {
                        const int ra = uf_find(fp);
                        const int rb = uf_find(e.pose_idx);
                        if (ra != rb)
                            uf[rb] = ra;
                    }
                }
                std::unordered_map<int, std::vector<int>> comps;
                for (size_t i = 0; i < ba_poses.size(); ++i)
                    comps[uf_find(int(i))].push_back(int(i));
                std::vector<int> pose_edges(ba_poses.size(), 0);
                for (const auto& e : ba_edges) {
                    if (!e.outlier && e.pose_idx >= 0 && size_t(e.pose_idx) < pose_edges.size())
                        ++pose_edges[e.pose_idx];
                }
                ba_poses[0].fixed = false;
                for (auto& [root, members] : comps) {
                    if (members.empty())
                        continue;
                    // Anchor each component on its best-constrained KF rather than the two-view init pair.
                    const int anchor_a = *std::max_element(
                        members.begin(), members.end(),
                        [&](int x, int y) { return pose_edges[x] < pose_edges[y]; });
                    if (has_metric_imu && comps.size() == 1) {
                        // Metric IMU triplets lock scale and 2-DOF gravity roll/pitch; soft-pin
                        // translation and yaw gauge on anchor_a without creating local tension.
                        pos_priors.push_back({anchor_a, ba_poses[anchor_a].pose_cw.center(), 1.0 / (0.10 * 0.10), 10.0});
                        abs_rot_priors.push_back({anchor_a, ba_poses[anchor_a].pose_cw.R, 1.0 / (0.25 * 0.25), 10.0});
                    } else {
                        ba_poses[anchor_a].fixed = true;
                    }
                    if (free_scale_gauge && members.size() >= 2) {
                        const double med_b = std::max(1e-4, pre_mono_scale);
                        const Eigen::Vector3d c0 = ba_poses[anchor_a].pose_cw.center();
                        std::sort(members.begin(), members.end(),
                                  [&](int x, int y) { return std::abs(x - anchor_a) < std::abs(y - anchor_a); });
                        int anchor_b = members.back();
                        double d_ab = (ba_poses[anchor_b].pose_cw.center() - c0).norm();
                        for (size_t k = 1; k < members.size(); ++k) {
                            const int idx = members[k];
                            const double d = (ba_poses[idx].pose_cw.center() - c0).norm();
                            if (std::isfinite(d) && d >= med_b) {
                                anchor_b = idx;
                                d_ab = d;
                                break;
                            }
                        }
                        if ((opt_mono || vi_state.active) && std::isfinite(d_ab) && d_ab > 1e-5) {
                            // Use a 1-DOF scalar baseline distance prior instead of fixing all 6 DOF of
                            // anchor_b so monocular focal / VI gyro refinement is not locked to the initial R_b*R_a^T.
                            const double sigma_d = std::max(1e-4, 0.01 * d_ab);
                            dist_priors.push_back({anchor_a, anchor_b, d_ab, 1.0 / (sigma_d * sigma_d)});
                        } else {
                            ba_poses[anchor_b].fixed = true;
                        }
                    }
                }
            }

            // Add forward-motion smoothness priors only after visual gauge anchoring and only
            // when cross-view metric depth consensus did not apply and no loop closure closed the route.
            if (!global_depth_priors_applied && free_scale_gauge && !camera_.isRig() && !camera_.isFisheye() &&
                !config_.enable_inertial_recovery && !lock_metric_scale && !vi_state.active &&
                !vi_state.map_rescaled && pos_priors.empty() && imu_triplets.empty() && rot_priors.empty() &&
                loop_closures_.load(std::memory_order_relaxed) == 0) {
                std::lock_guard lock(map_.mutex);
                addForwardMotionPriors(map_, ba_poses, imu_triplets);
            }

            BaOptions opts;
            opts.max_iterations = max_iters;
            opts.second_pass_iterations = second_pass_iters;
            opts.huber_delta_px = 2.447;
            opts.outlier_chi2 = outlier_chi2;
            opts.budget_seconds = budget_seconds;
            opts.reject_outliers = true;
            const bool opt_nominal_embedded = opt_mono && camera_.monoCalibration().isNominalEmbeddedFisheye();
            opts.optimize_mono_intrinsics = opt_mono;
            opts.relative_gain_tol =
                relative_gain_tol_override > 0.0 ? relative_gain_tol_override
                                                 : ((opt_mono && !camera_.isRig()) ? 2e-6 : 1e-5);
            opts.optimize_principal_point =
                opt_mono && (opt_nominal_embedded ? (ba_poses.size() >= 10 && ba_points.size() >= 80)
                                                  : (ba_poses.size() >= 15 && ba_points.size() >= 500));
            opts.initial_lambda = initial_lambda;
            opts.quiet_logs = config_.quiet_logs;

            CameraModel refined_cam = camera_;
            pass_stats = optimizeBundleAdjustment(
                camera_, ba_poses, ba_points, ba_edges, rot_priors, opts, stop_,
                opt_mono ? &refined_cam : nullptr, pos_priors, abs_rot_priors, dist_priors, imu_triplets);
            if (!pass_stats.applied)
                return pass_stats;

            // Commit globally optimized poses & landmarks.
            {
                std::lock_guard lock(map_.mutex);
                for (const auto& bp : ba_poses) {
                    if (bp.fixed)
                        continue;
                    if (auto kf = map_.getKeyframe(bp.kf_id)) {
                        kf->pose_cw = bp.pose_cw;
                        map_.markKeyframePoseDirty(kf->id);
                    }
                }
                for (const auto& xp : ba_points) {
                    if (auto lm = map_.getLandmark(xp.lm_id)) {
                        if (xp.pos.allFinite()) {
                            lm->position = xp.pos;
                            map_.dirty_landmarks.insert(lm->id);
                        }
                    }
                }
                for (const auto& [okf_id, obs_idx] : pre_ba_outliers) {
                    map_.removeObservation(okf_id, obs_idx);
                }
                for (const auto& e : ba_edges) {
                    if (e.outlier)
                        map_.removeObservation(ba_poses[e.pose_idx].kf_id, e.obs_idx);
                }
                for (const auto& xp : ba_points) {
                    if (auto lm = map_.getLandmark(xp.lm_id)) {
                        if (lm->observations.size() < 2) {
                            map_.eraseLandmark(xp.lm_id, 2);
                        } else {
                            map_.updateLandmarkGeometry(*lm);
                        }
                    }
                }
                map_.bumpGeometryVersion();
            }

            if (opt_mono) {
                updateCameraModel(refined_cam);
            }
            return pass_stats;
        };

        // Visual-Inertial metric rescaling, gravity Z-up alignment, and automatic gyro-driven
        // rotational rolling-shutter self-calibration & deskewing (when a calibrated metric IMU
        // is attached to keyframes).
        bool clean_vi_fit = false;
        auto run_vi_metric_calibration = [&](bool apply_rescale, bool run_rs_calib) -> bool {
            clean_vi_fit = false;
            struct ViClipGroup {
                uint32_t clip_id = 0;
                std::shared_ptr<const ImuMeasurements> imu_src;
                std::vector<std::shared_ptr<Keyframe>> kfs;
            };
            std::vector<ViClipGroup> clip_groups;
            {
                std::lock_guard lock(map_.mutex);
                for (const uint32_t id : map_.keyframe_order) {
                    const auto kf = map_.getKeyframe(id);
                    if (!kf || kf->erased || !kf->motion.source || !kf->motion.source->has_calibrated_accel ||
                        kf->motion.source->samples.size() < 100)
                        continue;
                    auto it = std::find_if(clip_groups.begin(), clip_groups.end(), [&](const ViClipGroup& g) {
                        return g.clip_id == kf->clip_id && g.imu_src == kf->motion.source;
                    });
                    if (it == clip_groups.end()) {
                        clip_groups.push_back({kf->clip_id, kf->motion.source, {kf}});
                    } else {
                        it->kfs.push_back(kf);
                    }
                }
            }
            std::stable_sort(clip_groups.begin(), clip_groups.end(),
                             [](const ViClipGroup& a, const ViClipGroup& b) { return a.kfs.size() > b.kfs.size(); });

            std::shared_ptr<const ImuMeasurements> imu_src;
            uint32_t imu_clip = 0;
            std::vector<std::shared_ptr<Keyframe>> vi_kf_ptrs;
            ViMetricAlignResult aligned;
            bool have_candidate = false;
            const auto passes_observability = [](const ViMetricAlignResult& r) {
                const Eigen::Vector3d ba(r.accel_bias_mps2[0], r.accel_bias_mps2[1], r.accel_bias_mps2[2]);
                return r.valid && (r.metres_per_unit > 1e-3 && r.metres_per_unit < 1e3) &&
                       r.intervals_used >= 10 &&
                       std::isfinite(r.eiv_spread) && r.eiv_spread <= 0.35 &&
                       std::isfinite(r.scale_std_rel) && r.scale_std_rel <= 0.25 &&
                       ba.allFinite() && ba.norm() <= 0.65 &&
                       r.pos_residual_rms_m <= 0.35 && r.vel_residual_rms_mps <= 0.50 &&
                       r.gyro_median_error_deg <= 0.60;
            };

            for (auto& group : clip_groups) {
                if (group.kfs.size() < 12)
                    continue;
                std::sort(group.kfs.begin(), group.kfs.end(),
                          [](const auto& a, const auto& b) { return a->timestamp < b->timestamp; });
                const double t_base = std::min(group.kfs.front()->timestamp, group.imu_src->samples.front().time) - 1.0;
                std::vector<ViImuSample> vi_imu;
                vi_imu.reserve(group.imu_src->samples.size());
                for (const auto& s : group.imu_src->samples) {
                    ViImuSample out;
                    out.timestamp_ns = uint64_t(std::max<long long>(0LL, std::llround((s.time - t_base) * 1e9)));
                    out.gyro_radps = {s.angular_velocity.x(), s.angular_velocity.y(), s.angular_velocity.z()};
                    out.accel_mps2 = {s.acceleration.x(), s.acceleration.y(), s.acceleration.z()};
                    vi_imu.push_back(out);
                }
                std::vector<ViKeyframePose> vi_kfs;
                vi_kfs.reserve(group.kfs.size());
                for (const auto& kf : group.kfs) {
                    const SE3 T_wc = kf->pose_cw.inverse();
                    ViKeyframePose kp;
                    kp.timestamp_ns = uint64_t(std::max<long long>(0LL, std::llround((kf->timestamp - t_base) * 1e9)));
                    kp.p_w_c0 = {T_wc.t.x(), T_wc.t.y(), T_wc.t.z()};
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c)
                            kp.R_w_c0[size_t(3 * r + c)] = T_wc.R(r, c);
                    vi_kfs.push_back(kp);
                }
                std::array<double, 9> R_ri_arr{};
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        R_ri_arr[size_t(3 * r + c)] = group.imu_src->rig_from_imu(r, c);
                const std::array<double, 3> t_ri_arr{
                    group.imu_src->t_rig_imu.x(), group.imu_src->t_rig_imu.y(), group.imu_src->t_rig_imu.z()};

                ViMetricAlignOptions aopts;
                aopts.refine_timeshift = true;
                const auto cand = alignVisualInertialMetric(vi_kfs, vi_imu, R_ri_arr, t_ri_arr, aopts);
                if (!cand.valid || !(cand.metres_per_unit > 1e-3 && cand.metres_per_unit < 1e3))
                    continue;
                const bool obs_ok = passes_observability(cand);
                if (!have_candidate || obs_ok) {
                    imu_src = group.imu_src;
                    imu_clip = group.clip_id;
                    vi_kf_ptrs = group.kfs;
                    aligned = cand;
                    have_candidate = true;
                }
                if (obs_ok || !apply_rescale)
                    break;
            }
            if (!have_candidate || !imu_src)
                return false;

            clean_vi_fit = passes_observability(aligned) && aligned.gyro_median_error_deg < 0.15;
            const ViMetricState prev_vi_state = vi_state;
            vi_state.active = true;
            vi_state.last_rescale = aligned.metres_per_unit;
            vi_state.gyro_med_deg = aligned.gyro_median_error_deg;
            vi_state.vel_rms_mps =
                std::isfinite(aligned.vel_residual_rms_mps) ? std::max(0.0, aligned.vel_residual_rms_mps) : 0.0;
            vi_state.clip_id = imu_clip;
            vi_state.imu_src = imu_src;
            vi_state.timeshift_s = aligned.timeshift_cam_imu_s;
            if (aligned.has_refined_extrinsic) {
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        vi_state.R_rig_imu(r, c) = aligned.R_cam0_imu_refined[size_t(3 * r + c)];
            } else {
                vi_state.R_rig_imu = imu_src->rig_from_imu;
            }
            vi_state.gyro_bias = Eigen::Vector3d(
                aligned.gyro_bias_radps[0], aligned.gyro_bias_radps[1], aligned.gyro_bias_radps[2]);
            vi_state.accel_bias = Eigen::Vector3d(
                aligned.accel_bias_mps2[0], aligned.accel_bias_mps2[1], aligned.accel_bias_mps2[2]);

            auto refine_structure_fixed_poses = [&]() {
                std::lock_guard lock(map_.mutex);
                constexpr double kDelta2 = 2.447 * 2.447;
                std::vector<Landmark*> active_lms;
                active_lms.reserve(map_.landmarks.size());
                for (auto& [lm_id, lm] : map_.landmarks) {
                    (void)lm_id;
                    if (lm && !lm->erased && lm->observations.size() >= 2)
                        active_lms.push_back(lm.get());
                }
                std::vector<Eigen::Vector3d> refined_pos(active_lms.size());
                std::vector<uint8_t> refined_ok(active_lms.size(), 0);
                tbb::parallel_for(tbb::blocked_range<size_t>(0, active_lms.size(), 256),
                                  [&](const tbb::blocked_range<size_t>& r) {
                                      for (size_t idx = r.begin(); idx < r.end(); ++idx) {
                                          const Landmark* lm = active_lms[idx];
                                          Eigen::Vector3d X = lm->position;
                                          for (int iter = 0; iter < 5; ++iter) {
                                              Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
                                              Eigen::Vector3d g = Eigen::Vector3d::Zero();
                                              int valid_obs = 0;
                                              for (const auto& [kf_id, obs_idx] : lm->observations) {
                                                  const auto kf = map_.getKeyframe(kf_id);
                                                  if (!kf || kf->erased || obs_idx >= kf->observations.size())
                                                      continue;
                                                  const auto& obs = kf->observations[obs_idx];
                                                  const unsigned s = camera_.effectiveSensor(obs.sensor, kf->mono_camera_index);
                                                  Eigen::Vector2d uv;
                                                  Eigen::Matrix<double, 2, 3> J_proj;
                                                  if (!camera_.projectRigWithJacobian(s, kf->pose_cw * X, uv, J_proj, false))
                                                      continue;
                                                  const Eigen::Vector2d r_vec = uv - obs.pixel;
                                                  const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
                                                  const double e2 = iv * r_vec.squaredNorm();
                                                  const double w = e2 <= kDelta2 ? 1.0 : std::sqrt(kDelta2 / e2);
                                                  const Eigen::Matrix<double, 2, 3> J = J_proj * kf->pose_cw.R;
                                                  H.noalias() += (w * iv) * (J.transpose() * J);
                                                  g.noalias() += (w * iv) * (J.transpose() * r_vec);
                                                  ++valid_obs;
                                              }
                                              if (valid_obs < 2)
                                                  break;
                                              H.diagonal().array() += 1e-4;
                                              const Eigen::Vector3d dX = H.ldlt().solve(-g);
                                              if (!dX.allFinite() || dX.squaredNorm() > 4.0)
                                                  break;
                                              X += dX;
                                              if (dX.squaredNorm() < 1e-8)
                                                  break;
                                          }
                                          if (X.allFinite()) {
                                              refined_pos[idx] = X;
                                              refined_ok[idx] = 1;
                                          }
                                      }
                                  });
                for (size_t idx = 0; idx < active_lms.size(); ++idx) {
                    if (!refined_ok[idx])
                        continue;
                    Landmark* lm = active_lms[idx];
                    lm->position = refined_pos[idx];
                    map_.updateLandmarkGeometry(*lm);
                    map_.dirty_landmarks.insert(lm->id);
                }
                map_.bumpGeometryVersion();
            };

            const double sc = aligned.metres_per_unit;
            Eigen::Matrix3d Rz_align = Eigen::Matrix3d::Identity();
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    Rz_align(r, c) = aligned.R_zup_world[size_t(3 * r + c)];
            if (apply_rescale) {
                // Gate metric rescaling on scale observability and fit quality regardless of whether
                // early online VI rescaling succeeded, preventing weak-excitation runs from locking in bogus scale.
                const bool poor_observability =
                    aligned.intervals_used < 10 ||
                    !std::isfinite(aligned.eiv_spread) || aligned.eiv_spread > 0.35 ||
                    !std::isfinite(aligned.scale_std_rel) || aligned.scale_std_rel > 0.25 ||
                    !vi_state.accel_bias.allFinite() || vi_state.accel_bias.norm() > 0.65 ||
                    aligned.pos_residual_rms_m > 0.35 || aligned.vel_residual_rms_mps > 0.50 ||
                    aligned.gyro_median_error_deg > 0.60;
                const bool already_metric = prev_vi_state.map_rescaled;
                const bool metric_outlier =
                    poor_observability || (already_metric && !(sc > 0.05 && sc < 20.0));
                if (metric_outlier) {
                    clean_vi_fit = false;
                    LOG_WARN("VI metric map rescaling rejected (metric={}, s={:.5f}, eiv={:.4f}, s_std={:.3f}, "
                             "|ba|={:.3f}, pos_rms={:.3f}m, vel_rms={:.3f}m/s, gmed={:.3f}deg)",
                             already_metric ? 1 : 0, sc, aligned.eiv_spread, aligned.scale_std_rel,
                             vi_state.accel_bias.norm(), aligned.pos_residual_rms_m, aligned.vel_residual_rms_mps,
                             aligned.gyro_median_error_deg);
                    if (already_metric) {
                        if (prev_vi_state.active) {
                            vi_state = prev_vi_state;
                        } else if (live_vi_state_.valid) {
                            vi_state.timeshift_s = live_vi_state_.timeshift_s;
                            vi_state.gyro_bias = live_vi_state_.gyro_bias;
                            vi_state.accel_bias = live_vi_state_.accel_bias;
                            vi_state.gravity_world = live_vi_state_.gravity_world;
                            vi_state.vel_rms_mps = prev_vi_state.vel_rms_mps;
                        } else {
                            vi_state.vel_rms_mps = prev_vi_state.vel_rms_mps;
                        }
                        vi_state.active = true;
                        vi_state.map_rescaled = true;
                        vi_state.last_rescale = 1.0;
                    } else {
                        vi_state = prev_vi_state;
                        vi_state.active = false;
                        return false;
                    }
                } else {
                    vi_state.map_rescaled = true;
                    vi_state.gravity_world = Eigen::Vector3d(0.0, 0.0, -9.80665);
                    // Rescale & gravity-align the entire map in-place into metric Z-up coordinates so
                    // physical rig baselines (t_sr) and IMU triplet priors operate at exact scale 1.0 m/unit.
                    const Eigen::Matrix3d& Rz = Rz_align;
                    {
                        std::lock_guard lock(map_.mutex);
                        for (auto& [id, kf] : map_.keyframes) {
                            if (!kf || kf->erased)
                                continue;
                            const Eigen::Matrix3d R_new = kf->pose_cw.R * Rz.transpose();
                            const Eigen::Vector3d c_new = sc * (Rz * kf->pose_cw.center());
                            kf->pose_cw = SE3(R_new, -(R_new * c_new));
                            map_.markKeyframePoseDirty(kf->id);
                        }
                        for (auto& [id, lm] : map_.landmarks) {
                            if (!lm || lm->erased)
                                continue;
                            lm->position = sc * (Rz * lm->position);
                            map_.updateLandmarkGeometry(*lm);
                            map_.dirty_landmarks.insert(lm->id);
                        }
                        map_.rescaleCameraUnits([&](uint32_t) { return sc; });
                        for (auto& rec : map_.trajectory) {
                            rec.rel_pose_from_ref.t *= sc;
                            const Eigen::Matrix3d R_new = rec.cached_pose_cw.R * Rz.transpose();
                            const Eigen::Vector3d c_new = sc * (Rz * rec.cached_pose_cw.center());
                            rec.cached_pose_cw = SE3(R_new, -(R_new * c_new));
                        }
                        map_.advanceWarpEpoch();
                        map_.bumpGeometryVersion();
                    }
                    LOG_INFO("VI metric map rescaling: s={:.5f} m/unit, shift={:+.3f} ms, gyro_med={:.3f} deg, "
                             "ba=[{:.4f},{:.4f},{:.4f}], |t_sr1|={:.4f}",
                             sc, aligned.timeshift_cam_imu_s * 1e3, aligned.gyro_median_error_deg,
                             vi_state.accel_bias.x(), vi_state.accel_bias.y(), vi_state.accel_bias.z(),
                             camera_.sensorCount() > 1 ? camera_.t_sr(1).norm() : 0.0);
                    if (std::abs(sc - 1.0) > 0.03)
                        refine_structure_fixed_poses();
                }
            } else {
                vi_state.gravity_world = Eigen::Vector3d(
                    aligned.gravity_world[0], aligned.gravity_world[1], aligned.gravity_world[2]);
                LOG_INFO("VI metric recalibration: scale={:.5f}, shift={:+.3f} ms, gyro_med={:.3f} deg, "
                         "pos_rms={:.4f} m, vel_rms={:.4f} m/s",
                         aligned.metres_per_unit, aligned.timeshift_cam_imu_s * 1e3,
                         aligned.gyro_median_error_deg, aligned.pos_residual_rms_m,
                         aligned.vel_residual_rms_mps);
            }

            // Automatic rolling-shutter calibration & in-place rotational deskewing.
            // Uses calm-keyframe landmarks projected into fast-rotating keyframes with pose-only
            // re-centering so landmark triangulation and per-KF rotation cannot absorb rolling-shutter shear.
            if (run_rs_calib && !vi_state.deskewed) {
                std::unordered_map<uint32_t, Eigen::Vector3d> kf_omega_imu;
                std::unordered_set<uint32_t> calm_kfs;
                for (size_t ki = 0; ki < vi_kf_ptrs.size(); ++ki) {
                    const auto& kf = vi_kf_ptrs[ki];
                    const auto w_opt = sampleAngularVelocity(
                        *imu_src, kf->timestamp + vi_state.timeshift_s, vi_state.gyro_bias, 0.008);
                    if (!w_opt)
                        continue;
                    kf_omega_imu.emplace(kf->id, *w_opt);
                    if (w_opt->norm() < 0.22)
                        calm_kfs.insert(kf->id);
                }

                struct RsRotKf {
                    SE3 pose_cw;
                    Eigen::Vector3d omega_rig = Eigen::Vector3d::Zero();
                    struct Obs {
                        Eigen::Vector3d world;
                        Eigen::Vector3d b_raw;
                        double row_centered = 0.0;
                        unsigned sensor = 0;
                        double inv_var = 1.0;
                    };
                    std::vector<Obs> obs;
                };
                std::vector<RsRotKf> rot_kfs;
                {
                    std::lock_guard lock(map_.mutex);
                    // Build rolling-shutter-free 3D positions using ONLY calm keyframes (||w|| < 0.22 rad/s)
                    // so landmarks triangulated during turns cannot mask rolling-shutter shear!
                    std::unordered_map<uint32_t, Eigen::Vector3d> calm_lm_pos;
                    constexpr double kCalmDelta2 = 2.447 * 2.447;
                    for (const auto& [lm_id, lm] : map_.landmarks) {
                        if (!lm || lm->erased || lm->observations.size() < 2)
                            continue;
                        size_t calm_cnt = 0;
                        for (const auto& [okf_id, obs_idx] : lm->observations) {
                            if (calm_kfs.contains(okf_id))
                                ++calm_cnt;
                        }
                        if (calm_cnt < 2)
                            continue;
                        Eigen::Vector3d X = lm->position;
                        for (int iter = 0; iter < 5; ++iter) {
                            Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
                            Eigen::Vector3d g = Eigen::Vector3d::Zero();
                            int used = 0;
                            for (const auto& [okf_id, obs_idx] : lm->observations) {
                                if (!calm_kfs.contains(okf_id))
                                    continue;
                                const auto okf = map_.getKeyframe(okf_id);
                                if (!okf || okf->erased || obs_idx >= okf->observations.size())
                                    continue;
                                const auto& oo = okf->observations[obs_idx];
                                const unsigned s = camera_.effectiveSensor(oo.sensor, okf->mono_camera_index);
                                Eigen::Vector2d uv;
                                Eigen::Matrix<double, 2, 3> Jp;
                                if (!camera_.projectRigWithJacobian(s, okf->pose_cw * X, uv, Jp, false))
                                    continue;
                                const Eigen::Vector2d r = uv - oo.pixel;
                                const double iv = 1.0 / std::max(0.25, double(oo.sigma_px) * double(oo.sigma_px));
                                const double e2 = iv * r.squaredNorm();
                                const double w = e2 <= kCalmDelta2 ? 1.0 : std::sqrt(kCalmDelta2 / e2);
                                const Eigen::Matrix<double, 2, 3> J = Jp * okf->pose_cw.R;
                                H.noalias() += (w * iv) * (J.transpose() * J);
                                g.noalias() += (w * iv) * (J.transpose() * r);
                                ++used;
                            }
                            if (used < 2)
                                break;
                            H.diagonal().array() += 1e-4;
                            const Eigen::Vector3d dX = H.ldlt().solve(-g);
                            if (!dX.allFinite() || dX.squaredNorm() > 4.0)
                                break;
                            X += dX;
                            if (dX.squaredNorm() < 1e-8)
                                break;
                        }
                        if (X.allFinite())
                            calm_lm_pos.emplace(lm_id, X);
                    }
                    const bool use_calm_filter = calm_lm_pos.size() >= 1000;
                    struct CandKf {
                        double omega_norm = 0.0;
                        std::shared_ptr<Keyframe> kf;
                        Eigen::Vector3d w_rig;
                    };
                    std::vector<CandKf> cands;
                    for (const auto& kf : vi_kf_ptrs) {
                        const auto wit = kf_omega_imu.find(kf->id);
                        if (wit == kf_omega_imu.end() || wit->second.norm() < 0.35)
                            continue;
                        cands.push_back({wit->second.norm(), kf, vi_state.R_rig_imu * wit->second});
                    }
                    std::sort(cands.begin(), cands.end(),
                              [](const CandKf& a, const CandKf& b) { return a.omega_norm > b.omega_norm; });
                    for (const auto& c : cands) {
                        if (rot_kfs.size() >= 28)
                            break;
                        RsRotKf rk;
                        rk.pose_cw = c.kf->pose_cw;
                        rk.omega_rig = c.w_rig;
                        for (size_t oi = 0; oi < c.kf->observations.size(); ++oi) {
                            const uint32_t lm_id = c.kf->landmark_ids[oi];
                            if (lm_id == 0)
                                continue;
                            Eigen::Vector3d lm_pos;
                            if (use_calm_filter) {
                                const auto cit = calm_lm_pos.find(lm_id);
                                if (cit == calm_lm_pos.end())
                                    continue;
                                lm_pos = cit->second;
                            } else {
                                const auto lm = map_.getLandmark(lm_id);
                                if (!lm || lm->erased)
                                    continue;
                                lm_pos = lm->position;
                            }
                            const auto& o = c.kf->observations[oi];
                            const unsigned s = camera_.effectiveSensor(o.sensor, c.kf->mono_camera_index);
                            Eigen::Vector2d uv_chk;
                            if (!camera_.projectRig(s, rk.pose_cw * lm_pos, uv_chk, false) ||
                                (uv_chk - o.pixel).squaredNorm() > 400.0)
                                continue;
                            const double h = double(std::max(1, camera_.height(s)));
                            const Eigen::Matrix3d& R_sr = camera_.R_sr(s);
                            rk.obs.push_back({
                                lm_pos,
                                (R_sr * o.rig_dir).normalized(),
                                o.pixel.y() / h - 0.5,
                                s,
                                1.0 / std::max(0.25, double(o.sigma_px) * double(o.sigma_px)),
                            });
                        }
                        if (rk.obs.size() >= 35)
                            rot_kfs.push_back(std::move(rk));
                    }
                }

                if (rot_kfs.size() >= 6) {
                    auto eval_rs_cost = [&](double t_r) -> double {
                        double total = 0.0;
                        size_t count = 0;
                        constexpr double kDelta = 4.0;
                        for (const auto& rk : rot_kfs) {
                            std::vector<PoseOnlyObs> po;
                            po.reserve(rk.obs.size());
                            for (const auto& o : rk.obs) {
                                const double dt_row = t_r * o.row_centered;
                                const Eigen::Matrix3d& R_sr = camera_.R_sr(o.sensor);
                                const Eigen::Vector3d w_s = R_sr * rk.omega_rig;
                                const Eigen::Vector3d b_gs = (expSO3(w_s * dt_row) * o.b_raw).normalized();
                                Eigen::Vector2d uv_gs;
                                if (!camera_.projectSensor(o.sensor, b_gs, uv_gs, false))
                                    continue;
                                po.push_back({o.world, uv_gs, o.sensor, o.inv_var, false});
                            }
                            if (po.size() < 20)
                                continue;
                            const auto res = optimizePoseOnly(camera_, rk.pose_cw, po, std::nullopt, 5);
                            for (const auto& p : po) {
                                Eigen::Vector2d uv;
                                if (!camera_.projectRig(p.sensor, res.pose_cw * p.world, uv, false)) {
                                    total += 2.0 * kDelta * kDelta;
                                } else {
                                    const double e = (uv - p.pixel).norm();
                                    total += (e <= kDelta) ? (0.5 * e * e) : (kDelta * (e - 0.5 * kDelta));
                                }
                                ++count;
                            }
                        }
                        return count > 0 ? (total / double(count)) : 1e9;
                    };

                    const double zero_cost = eval_rs_cost(0.0);
                    double best_tr = 0.0;
                    double best_cost = zero_cost;
                    const double hint_s =
                        (std::isfinite(config_.sensor_readout_seconds) &&
                         config_.sensor_readout_seconds > 1e-4 &&
                         config_.sensor_readout_seconds <= 0.10)
                            ? config_.sensor_readout_seconds
                            : 0.0;
                    const double max_grid_tr = hint_s > 0.0 ? std::clamp(hint_s * 1.15, 0.006, 0.040) : 0.040;
                    const double max_bound_tr = hint_s > 0.0 ? std::clamp(hint_s * 1.15, 0.006, 0.045) : 0.045;
                    constexpr int kGrid = 16;
                    for (int g = 0; g <= kGrid; ++g) {
                        const double tr = -max_grid_tr + (2.0 * max_grid_tr) * double(g) / double(kGrid);
                        const double c = eval_rs_cost(tr);
                        if (c < best_cost) {
                            best_cost = c;
                            best_tr = tr;
                        }
                    }
                    if (hint_s > 0.0) {
                        for (const double frac : {0.5, 0.75, 1.0}) {
                            for (const double sign : {-1.0, 1.0}) {
                                const double tr = sign * frac * hint_s;
                                if (std::abs(tr) > max_bound_tr)
                                    continue;
                                const double c = eval_rs_cost(tr);
                                if (c < best_cost) {
                                    best_cost = c;
                                    best_tr = tr;
                                }
                            }
                        }
                    }
                    const double step_tr = (2.0 * max_grid_tr) / double(kGrid);
                    double lo = std::max(-max_bound_tr, best_tr - step_tr);
                    double hi = std::min(max_bound_tr, best_tr + step_tr);
                    constexpr double kPhi = 0.6180339887498949;
                    double c1 = hi - kPhi * (hi - lo);
                    double c2 = lo + kPhi * (hi - lo);
                    double f1 = eval_rs_cost(c1);
                    double f2 = eval_rs_cost(c2);
                    for (int it = 0; it < 9; ++it) {
                        if (f1 < f2) {
                            hi = c2;
                            c2 = c1;
                            f2 = f1;
                            c1 = hi - kPhi * (hi - lo);
                            f1 = eval_rs_cost(c1);
                        } else {
                            lo = c1;
                            c1 = c2;
                            f1 = f2;
                            c2 = lo + kPhi * (hi - lo);
                            f2 = eval_rs_cost(c2);
                        }
                    }
                    best_tr = 0.5 * (lo + hi);
                    best_cost = eval_rs_cost(best_tr);
                    const double rel_red = (zero_cost - best_cost) / std::max(1e-9, zero_cost);
                    if (std::abs(best_tr) >= 0.004 && rel_red >= 0.022) {
                        size_t deskewed_obs = 0;
                        {
                            std::lock_guard lock(map_.mutex);
                            for (const auto& kf : vi_kf_ptrs) {
                                const auto wit = kf_omega_imu.find(kf->id);
                                if (wit == kf_omega_imu.end())
                                    continue;
                                const Eigen::Vector3d w_rig = vi_state.R_rig_imu * wit->second;
                                std::vector<uint8_t> changed_sensors(camera_.sensorCount(), 0);
                                bool any_changed = false;
                                for (auto& obs : kf->observations) {
                                    const unsigned s = camera_.effectiveSensor(obs.sensor, kf->mono_camera_index);
                                    const double h = double(std::max(1, camera_.height(s)));
                                    const double dt_row = best_tr * (obs.pixel.y() / h - 0.5);
                                    const Eigen::Matrix3d& R_sr = camera_.R_sr(s);
                                    const Eigen::Vector3d b_raw = R_sr * obs.rig_dir;
                                    const Eigen::Vector3d w_s = R_sr * w_rig;
                                    const Eigen::Vector3d b_gs = (expSO3(w_s * dt_row) * b_raw).normalized();
                                    Eigen::Vector2d uv_gs;
                                    if (camera_.projectSensor(s, b_gs, uv_gs, true)) {
                                        obs.pixel = uv_gs;
                                        obs.bearing_sensor = b_gs;
                                        obs.rig_dir = (R_sr.transpose() * b_gs).normalized();
                                        if (s < changed_sensors.size())
                                            changed_sensors[s] = 1;
                                        any_changed = true;
                                        ++deskewed_obs;
                                    }
                                }
                                if (any_changed) {
                                    if (camera_.isRig()) {
                                        for (unsigned s = 0; s < camera_.sensorCount(); ++s) {
                                            if (changed_sensors[s]) {
                                                kf->gridForSensor(s).build(
                                                    kf->observations, s, camera_.width(s), camera_.height(s));
                                            }
                                        }
                                    } else {
                                        const unsigned s = camera_.effectiveSensor(0, kf->mono_camera_index);
                                        kf->gridForSensor(0).build(
                                            kf->observations, kf->mono_camera_index, camera_.width(s), camera_.height(s));
                                    }
                                }
                            }
                            map_.bumpGeometryVersion();
                        }
                        refine_structure_fixed_poses();
                        vi_state.readout_s = best_tr;
                        vi_state.readout_reduction = rel_red;
                        vi_state.deskewed = true;
                        {
                            std::lock_guard rslock(rs_mutex_);
                            rs_state_.calibrated = true;
                            rs_state_.readout_s = best_tr;
                            rs_state_.residual_reduction = rel_red;
                            rs_state_.clip_id = vi_state.clip_id;
                            rs_state_.imu_src = vi_state.imu_src;
                            rs_state_.timeshift_s = vi_state.timeshift_s;
                            rs_state_.R_rig_imu = vi_state.R_rig_imu;
                            rs_state_.gyro_bias = vi_state.gyro_bias;
                        }
                        LOG_INFO("Rolling-shutter deskew calibrated: readout={:+.2f} ms (hint={:.2f} ms, {:.1f}% rotating-frame cost reduction across {} KFs, {} obs deskewed)",
                                 best_tr * 1e3, hint_s * 1e3, rel_red * 100.0, rot_kfs.size(), deskewed_obs);
                    } else {
                        LOG_INFO("Rolling-shutter check: readout={:+.2f} ms (hint={:.2f} ms, {:.1f}% reduction across {} KFs < 2.2% gate); keeping global shutter",
                                 best_tr * 1e3, hint_s * 1e3, rel_red * 100.0, rot_kfs.size());
                    }
                }
            }
            return true;
        };

        // Prune any unmerged single-clip Atlas orphan submaps BEFORE Global BA so disconnected
        // gauge-free components never degrade Schur-complement conditioning during full-map BA.
        auto prune_single_clip_atlas_orphans = [&]() {
            std::lock_guard lock(map_.mutex);
            if (atlas_submap_roots_.empty())
                return;
            std::vector<uint32_t> active_kfs;
            active_kfs.reserve(map_.keyframe_order.size());
            std::optional<uint32_t> single_clip_id;
            bool multi_clip = false;
            for (const uint32_t id : map_.keyframe_order) {
                const auto kf = map_.getKeyframe(id);
                if (!kf || kf->erased)
                    continue;
                active_kfs.push_back(id);
                if (!single_clip_id)
                    single_clip_id = kf->clip_id;
                else if (*single_clip_id != kf->clip_id)
                    multi_clip = true;
            }
            if (multi_clip || active_kfs.size() < 4)
                return;
            std::unordered_map<uint32_t, size_t> id_to_idx;
            id_to_idx.reserve(active_kfs.size());
            for (size_t i = 0; i < active_kfs.size(); ++i)
                id_to_idx[active_kfs[i]] = i;
            std::vector<std::vector<size_t>> adj(active_kfs.size());
            auto link_pair = [&](size_t a, size_t b) {
                if (a != b) {
                    adj[a].push_back(b);
                    adj[b].push_back(a);
                }
            };
            for (size_t i = 0; i < active_kfs.size(); ++i) {
                const auto kf = map_.getKeyframe(active_kfs[i]);
                if (!kf)
                    continue;
                if (kf->spanning_parent != 0) {
                    if (const auto it = id_to_idx.find(kf->spanning_parent); it != id_to_idx.end())
                        link_pair(i, it->second);
                }
                for (const uint32_t le : kf->loop_edges) {
                    if (const auto it = id_to_idx.find(le); it != id_to_idx.end())
                        link_pair(i, it->second);
                }
                for (const auto& [nb_id, w] : kf->covisibility) {
                    if (w >= 12) {
                        if (const auto it = id_to_idx.find(nb_id); it != id_to_idx.end())
                            link_pair(i, it->second);
                    }
                }
            }
            std::vector<int> comp_id(active_kfs.size(), -1);
            std::vector<std::vector<uint32_t>> comps;
            std::vector<size_t> q;
            for (size_t i = 0; i < active_kfs.size(); ++i) {
                if (comp_id[i] >= 0)
                    continue;
                const int cid = int(comps.size());
                comps.emplace_back();
                q.clear();
                q.push_back(i);
                comp_id[i] = cid;
                for (size_t h = 0; h < q.size(); ++h) {
                    const size_t u = q[h];
                    comps.back().push_back(active_kfs[u]);
                    for (const size_t v : adj[u]) {
                        if (comp_id[v] < 0) {
                            comp_id[v] = cid;
                            q.push_back(v);
                        }
                    }
                }
            }
            if (comps.size() <= 1)
                return;
            size_t best_comp = 0;
            for (size_t c = 1; c < comps.size(); ++c) {
                if (comps[c].size() > comps[best_comp].size())
                    best_comp = c;
            }
            std::unordered_set<uint32_t> orphan_kfs;
            for (size_t c = 0; c < comps.size(); ++c) {
                if (c == best_comp)
                    continue;
                for (const uint32_t kid : comps[c])
                    orphan_kfs.insert(kid);
            }
            if (!orphan_kfs.empty() && comps[best_comp].size() >= 4) {
                const size_t traj_before = map_.trajectory.size();
                map_.discardComponent(orphan_kfs);
                LOG_WARN("Pruned {} unmerged Atlas orphan submap keyframe(s) and {} trajectory frame(s) "
                         "(kept dominant component with {} KFs)",
                         orphan_kfs.size(), traj_before - map_.trajectory.size(), comps[best_comp].size());
            }
        };
        prune_single_clip_atlas_orphans();

        // Pre-Stage-3A metric alignment: bring calibrated VI maps into exact metric Z-up BEFORE
        // rig calibration polish and primary Global BA so both use exact scale 1.0 m/unit and t_sr.
        const bool pre_vi_ok = !stop_.stop_requested() &&
                               run_vi_metric_calibration(/*apply_rescale=*/true, /*run_rs_calib=*/false);
        if (on_refine_camera && !ran_stage2_refine && !stop_.stop_requested()) {
            CameraModel refined = camera_;
            if (on_refine_camera(map_, refined))
                updateCameraModel(refined);
            if (on_progress)
                on_progress();
        }
        const bool stage3a_lock_scale = pre_vi_ok && std::abs(vi_state.last_rescale - 1.0) > 0.06;

        // Stage 3A: Primary full-map Global Bundle Adjustment (jointly refining monocular intrinsics when perspective).
        report_stage("Running Global BA");
        // Use a wide pre-BA rejection gate (100 px) so P3P-bridged cross-loop observations from
        // slightly drifted passes survive into Huber-loss BA instead of being stripped pre-solve;
        // BA's own second-pass chi2=5.991 gate prunes true outliers after poses converge.
        const bool is_multi_cam_rig = camera_.isMultiCameraRig() && camera_.sensorCount() >= 2;
        const double rigid_ba_outlier_chi2 = is_multi_cam_rig && config_.enable_soft_rig_refinement ? 36.0 : 5.991;
        const auto cal_pre_stage3a = opt_mono_intrinsics ? camera_.monoCalibration() : Calibration{};
        const auto lens_observations =
            opt_mono_intrinsics ? snapshotLensObservations() : std::vector<LensObservation>{};
        const bool pre_deskew_rig_vi =
            pre_vi_ok && !opt_mono_intrinsics && camera_.isRig() && !camera_.isMultiCameraRig() && !vi_state.deskewed;
        const double pass1_budget =
            total_budget * (opt_mono_intrinsics ? 0.60 : (pre_deskew_rig_vi ? 0.22 : 0.45));
        const int pass1_max_iterations = opt_mono_intrinsics ? 80 : (pre_deskew_rig_vi ? 16 : 45);
        const int pass1_second_pass = opt_mono_intrinsics ? 35 : (pre_deskew_rig_vi ? 4 : 14);
        stats = run_global_ba_pass(
            pass1_budget,
            pass1_max_iterations,
            pass1_second_pass,
            10000.0,
            opt_mono_intrinsics,
            1.5,
            3.0,
            1e-5,
            rigid_ba_outlier_chi2,
            stage3a_lock_scale ? 140.0 : 90.0,
            stage3a_lock_scale,
            1.5,
            pre_deskew_rig_vi ? 5e-5 : 0.0);
        // Capture the primary solve before recalibration and settling accumulate into stats.
        bool short_rig_polish = false;
        if (offlineRigWithFinalBA() && hasLiveRigVi() && pre_vi_ok && clean_vi_fit && !stage3a_lock_scale &&
            stats.applied && !stats.budget_exhausted && stats.iterations > 0 && stats.iterations < pass1_max_iterations &&
            std::isfinite(stats.initial_cost) && stats.final_cost < 0.5 * stats.initial_cost) {
            std::lock_guard lock(map_.mutex);
            short_rig_polish = map_.numKeyframes() >= 500;
        }
        if (on_progress)
            on_progress();

        // Stage 3A.2: A two-term radial polynomial cannot follow a wide barrel lens to the image edge.
        if (stats.applied && opt_mono_intrinsics && !stop_.stop_requested()) {
            const auto remaining = [&] {
                return total_budget - std::chrono::duration<double>(std::chrono::steady_clock::now() - ba_start).count();
            };
            if (selectMonoLensModel(lens_observations, std::min(8.0, 0.30 * remaining()))) {
                const auto pass_lens = run_global_ba_pass(
                    std::max(0.5, 0.50 * remaining()), 40, 16, 400.0, /*opt_mono=*/true, 1.5, 3.0, 1e-5,
                    rigid_ba_outlier_chi2, stage3a_lock_scale ? 140.0 : 90.0, stage3a_lock_scale);
                if (pass_lens.applied) {
                    stats.iterations += pass_lens.iterations;
                    stats.outlier_edges += pass_lens.outlier_edges;
                    stats.final_cost = pass_lens.final_cost;
                    stats.final_lambda = pass_lens.final_lambda;
                    stats.budget_exhausted = pass_lens.budget_exhausted;
                }
            }
            if (on_progress)
                on_progress();
        }

        // Stage 3A.5: Post-Stage-3A VI recalibration & rolling-shutter self-calibration on clean metric poses.
        if (stats.applied && !stop_.stop_requested()) {
            const bool need_fallback_rescale = !vi_state.active;
            if (run_vi_metric_calibration(/*apply_rescale=*/need_fallback_rescale, /*run_rs_calib=*/true)) {
                // If Stage 3A shifted global map scale by >1.5%, re-align map back to exact 1.0 m/unit
                // so subsequent Stage 3B IMU triplets never fight a scale-shifted map.
                bool did_post3a_rescale = need_fallback_rescale;
                if (!need_fallback_rescale && std::abs(vi_state.last_rescale - 1.0) > 0.015 &&
                    std::abs(vi_state.last_rescale - 1.0) < 0.35) {
                    did_post3a_rescale =
                        run_vi_metric_calibration(/*apply_rescale=*/true, /*run_rs_calib=*/false);
                }
                // Re-polish rig calibration once after rolling-shutter deskewing on converged metric poses
                // so rolling-shutter shear cannot bias focal length or cross-lens extrinsics.
                if (vi_state.deskewed && on_refine_camera && !stop_.stop_requested()) {
                    CameraModel refined = camera_;
                    if (on_refine_camera(map_, refined))
                        updateCameraModel(refined);
                }
                const bool need_settle = did_post3a_rescale || stage3a_lock_scale || vi_state.deskewed;
                short_rig_polish = short_rig_polish && !need_settle;
                if (need_settle && !stop_.stop_requested()) {
                    const double elapsed_vi =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - ba_start).count();
                    const double rem_vi = std::max(0.0, total_budget - elapsed_vi);
                    const bool guarantee_settle = vi_state.deskewed || did_post3a_rescale;
                    const double min_settle =
                        guarantee_settle ? (std::isfinite(total_budget) ? std::min(12.0, total_budget) : 12.0) : 0.0;
                    const double vi_budget = std::max(std::min(14.0, rem_vi * 0.40), min_settle);
                    if (vi_budget > 0.5) {
                        const bool lock_fb = need_fallback_rescale && std::abs(vi_state.last_rescale - 1.0) > 0.06;
                        const auto pass_vi = run_global_ba_pass(
                            vi_budget, 22, 8, 400.0, /*opt_mono=*/false, 1.5, 3.0, 1e-5,
                            5.991, lock_fb ? 140.0 : 60.0, lock_fb);
                        if (pass_vi.applied) {
                            stats.iterations += pass_vi.iterations;
                            stats.outlier_edges += pass_vi.outlier_edges;
                            stats.final_cost = pass_vi.final_cost;
                            stats.final_lambda = pass_vi.final_lambda;
                            stats.budget_exhausted = pass_vi.budget_exhausted;
                            (void)run_vi_metric_calibration(/*apply_rescale=*/false, /*run_rs_calib=*/false);
                            if (std::abs(vi_state.last_rescale - 1.0) > 0.015 &&
                                std::abs(vi_state.last_rescale - 1.0) < 0.35) {
                                (void)run_vi_metric_calibration(/*apply_rescale=*/true, /*run_rs_calib=*/false);
                            }
                        }
                    }
                }
                if (on_progress)
                    on_progress();
            }
        }

        // Stage 3B: Iterative spatial covisibility enrichment + Global BA polish using aligned rings
        // and refined intrinsics. Continues up to 4 passes while significant cross-pass links unlock
        // or focal/principal-point calibration keeps refining.
        if (stats.applied && !stop_.stop_requested())
            report_stage("Polishing covisibility & Global BA");
        auto intr_shifted_since = [&](const Calibration& prev) -> bool {
            if (!opt_mono_intrinsics || !(prev.fx > 50.0))
                return false;
            const auto& cur = camera_.monoCalibration();
            const double rel_f = std::abs(cur.fx - prev.fx) / prev.fx;
            const double pp_shift = std::hypot(cur.cx - prev.cx, cur.cy - prev.cy);
            return rel_f > 0.0015 || pp_shift > 0.4;
        };
        bool prev_intr_shifted = intr_shifted_since(cal_pre_stage3a);
        bool any_intr_shifted = prev_intr_shifted;
        size_t prev_pass_links = 0;
        const bool can_run_highres = [&]() -> bool {
            if (is_multi_cam_rig || vi_state.active || !on_extract_highres ||
                camera_.isRig() || camera_.monoCameraCount() != 1) {
                return false;
            }
            const Calibration& trk_cal = camera_.monoCalibration(0);
            const int trk_max = std::max(trk_cal.width, trk_cal.height);
            if (trk_max <= 0)
                return false;
            size_t active_kfs = 0;
            size_t eligible_kfs = 0;
            {
                std::lock_guard lock(map_.mutex);
                for (const uint32_t id : map_.keyframe_order) {
                    const auto kf = map_.getKeyframe(id);
                    if (!kf || kf->erased)
                        continue;
                    ++active_kfs;
                    const int nat_max = std::max(kf->source_image_width, kf->source_image_height);
                    if (nat_max > 0 && nat_max * 4 >= trk_max * 5)
                        ++eligible_kfs;
                }
            }
            if (active_kfs < 8 || eligible_kfs * 100 < active_kfs * 85)
                return false;
            const double elapsed_now =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - ba_start).count();
            return (total_budget - elapsed_now) > 3.0;
        }();
        // When Stage 3E high-res keyframe refinement is genuinely eligible, or when a metric-locked
        // rolling-shutter-deskewed rig has already settled through Pass 1 + VI + RS + Pass 2,
        // one wide-baseline Stage 3B covisibility-enrichment + BA pass suffices and avoids
        // late Sim3 P3P warps destabilizing an already-converged metric map.
        const bool metric_deskewed_rig =
            !opt_mono_intrinsics && camera_.isRig() && !camera_.isMultiCameraRig() &&
            vi_state.active && vi_state.map_rescaled && vi_state.deskewed && clean_vi_fit;
        const int max_polish_passes =
            (can_run_highres || metric_deskewed_rig) ? 1 : (opt_mono_intrinsics ? 4 : 2);
        const double reserve_stage3d = !opt_mono_intrinsics ? std::min(16.0, 0.25 * total_budget) : 0.0;
        const auto remaining_polish = [&] {
            const double elapsed = std::chrono::duration<double>(Clock::now() - ba_start).count();
            return total_budget - elapsed - reserve_stage3d;
        };
        for (int polish = 0; polish < max_polish_passes && stats.applied && !stop_.stop_requested(); ++polish) {
            if (remaining_polish() <= (polish == 0 ? 0.8 : 0.6))
                break;
            if (polish > 0 && !prev_intr_shifted && prev_pass_links < 200)
                break;

            const bool allow_pnp = (polish == 0) || prev_intr_shifted || (any_intr_shifted && prev_pass_links >= 300);
            const double gate_px = (polish == 0) ? 4.5 : 3.5;
            std::vector<DeferredLoopSeed> polish_seeds;
            size_t links = enrichSpatialCovisibility(
                /*allow_pnp_bridge=*/allow_pnp,
                (polish == 0 && config_.enable_loop_closure && !metric_deskewed_rig) ? &polish_seeds : nullptr,
                gate_px,
                /*wide_baseline=*/true);
            bool applied_polish_seeds = false;
            if (!polish_seeds.empty() && config_.enable_loop_closure && !stop_.stop_requested()) {
                std::sort(polish_seeds.begin(), polish_seeds.end(),
                          [](const DeferredLoopSeed& x, const DeferredLoopSeed& y) {
                              return x.opt_inliers > y.opt_inliers;
                          });
                std::vector<DeferredLoopSeed> sel;
                for (const auto& seed : polish_seeds) {
                    if (sel.size() >= 12 || stop_.stop_requested())
                        break;
                    bool near_applied = false;
                    for (const auto& prev : sel) {
                        if (std::abs(int64_t(seed.curr_kf_id) - int64_t(prev.curr_kf_id)) < 6 &&
                            std::abs(int64_t(seed.cand_kf_id) - int64_t(prev.cand_kf_id)) < 6) {
                            near_applied = true;
                            break;
                        }
                    }
                    if (!near_applied)
                        sel.push_back(seed);
                }
                if (!sel.empty() && !stop_.stop_requested() && applyDeferredLoopSeeds(sel) > 0) {
                    applied_polish_seeds = true;
                    // Prefer settling the loop to looking for more matches on a tight budget.
                    if (!stop_.stop_requested() && remaining_polish() > kMinPolishSeconds)
                        links += enrichSpatialCovisibility(/*allow_pnp_bridge=*/true, nullptr, gate_px,
                                                           /*wide_baseline=*/true);
                }
            }
            prev_pass_links = links;
            const double rel_drop = (stats.initial_cost - stats.final_cost) / std::max(1.0, stats.initial_cost);
            // Keep the full budget after loop corrections or an uncertain post-BA VI fit.
            if (applied_polish_seeds)
                short_rig_polish = false;
            double pass_budget = detail::polishBaBudget(remaining_polish(), applied_polish_seeds);
            if ((short_rig_polish || metric_deskewed_rig) && clean_vi_fit &&
                std::abs(vi_state.last_rescale - 1.0) <= 0.015) {
                pass_budget = std::min(pass_budget, metric_deskewed_rig ? 7.5 : 12.0);
            }
            const bool worth_running =
                (polish == 0) ? (links >= 100 || rel_drop >= 1e-3 || !polish_seeds.empty())
                              : (links >= 150 || prev_intr_shifted);
            if (pass_budget <= 0.0 || !worth_running || stop_.stop_requested())
                break;

            const auto cal_pre_pass = opt_mono_intrinsics ? camera_.monoCalibration() : Calibration{};
            const double pre_ba_sq = allow_pnp ? 3600.0 : 225.0;
            const auto pass_p = run_global_ba_pass(
                pass_budget,
                opt_mono_intrinsics ? 45 : (metric_deskewed_rig ? 8 : 22),
                opt_mono_intrinsics ? 20 : (metric_deskewed_rig ? 4 : 8),
                pre_ba_sq,
                opt_mono_intrinsics,
                2.0,
                4.0,
                polish == 0 ? std::clamp(stats.final_lambda, 1e-6, 1e-2) : 1e-5,
                rigid_ba_outlier_chi2,
                polish == 0 ? 55.0 : 35.0);
            if (!pass_p.applied) {
                if (applied_polish_seeds && pass_p.budget_exhausted && !stop_.stop_requested()) {
                    stats.budget_exhausted = true;
                    LOG_WARN("Global BA ran out of time before accepting a step after loop correction");
                }
                break;
            }
            stats.iterations += pass_p.iterations;
            stats.outlier_edges += pass_p.outlier_edges;
            stats.final_cost = pass_p.final_cost;
            stats.final_lambda = pass_p.final_lambda;
            stats.budget_exhausted = pass_p.budget_exhausted;
            prev_intr_shifted = intr_shifted_since(cal_pre_pass);
            any_intr_shifted = any_intr_shifted || prev_intr_shifted;
        }

        // Stage 3C: Repair any remaining isolated single-keyframe pose spike left behind after
        // Global BA (e.g. a loop-seam keyframe whose foreground temporal tracks were pruned during
        // live Sim3 warping) without disturbing global loop constraints, then polish briefly.
        if (stats.applied && !stop_.stop_requested() && repairOutlierKeyframes(/*post_ba_chord_repair=*/true) > 0) {
            const double elapsed_3 = std::chrono::duration<double>(std::chrono::steady_clock::now() - ba_start).count();
            const double pass3_budget = std::min(8.0, std::max(0.0, (total_budget - elapsed_3) * 0.45));
            if (pass3_budget > 0.35 && !stop_.stop_requested()) {
                const auto pass3 = run_global_ba_pass(
                    pass3_budget,
                    12,
                    6,
                    144.0,
                    /*opt_mono=*/false,
                    1.5,
                    3.0,
                    1e-5,
                    rigid_ba_outlier_chi2,
                    0.0,
                    /*lock_metric_scale=*/vi_state.active);
                if (pass3.applied) {
                    stats.iterations += pass3.iterations;
                    stats.outlier_edges += pass3.outlier_edges;
                    stats.final_cost = pass3.final_cost;
                    stats.final_lambda = pass3.final_lambda;
                    stats.budget_exhausted = pass3.budget_exhausted;
                }
            }
        }

        // Stage 3D: For multi-camera rigs, run soft-rig per-sensor Bundle Adjustment to refine
        // static rig extrinsics and absorb per-frame mount flex or sub-frame sync jitter while
        // preserving physical baseline scale. For all other camera modes, run post-BA wide-baseline
        // retriangulation and tight final BA polish.
        bool soft_rig_refined = false;
        if (is_multi_cam_rig && config_.enable_soft_rig_refinement && stats.applied && !stop_.stop_requested()) {
            report_stage("Refining multi-camera rig BA");
            const double elapsed_sr =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - ba_start).count();
            const double sr_total = std::min(30.0, std::max(6.0, total_budget - elapsed_sr));
            const auto sr_stats = refineSoftRigPerSensorPoses(sr_total * 0.55, /*refine_intrinsics=*/true, 5.991);
            if (sr_stats.applied) {
                soft_rig_refined = true;
                stats.iterations += sr_stats.iterations;
                stats.outlier_edges += sr_stats.outlier_edges;
                stats.final_cost = sr_stats.final_cost;
                stats.final_lambda = sr_stats.final_lambda;
                stats.budget_exhausted = stats.budget_exhausted || sr_stats.budget_exhausted;
                // Re-triangulate and merge cross-sensor + wide-baseline tracks under the relaxed
                // per-sensor poses and refined intrinsics, then run a tight second soft-rig polish.
                const size_t retri_links = retriangulateAndFilterMap();
                if (retri_links >= 100 && !stop_.stop_requested()) {
                    const double elapsed_sr2 =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - ba_start).count();
                    const double sr2_budget = std::min(16.0, std::max(3.0, total_budget - elapsed_sr2));
                    const auto sr2 = refineSoftRigPerSensorPoses(sr2_budget, /*refine_intrinsics=*/true, 4.0);
                    if (sr2.applied) {
                        stats.iterations += sr2.iterations;
                        stats.outlier_edges += sr2.outlier_edges;
                        stats.final_cost = sr2.final_cost;
                        stats.final_lambda = sr2.final_lambda;
                        stats.budget_exhausted = stats.budget_exhausted || sr2.budget_exhausted;
                    }
                }
            }
            if (on_progress)
                on_progress();
        }
        // Stage 3E: High-resolution keyframes-only SIFT refinement for monocular captures whose native
        // source resolution exceeds live tracking resolution (e.g. 4K video tracked at 1080p).
        // Sharpens intrinsics (f, cx, cy, k1, k2) and reduces wide-baseline pose bow while reserving
        // fallback budget for Stage 3D if Stage 3E declines to commit or encounters a recoverable error.
        bool highres_refined = false;
        if (!soft_rig_refined && can_run_highres && stats.applied && !stop_.stop_requested()) {
            const double elapsed_hr =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - ba_start).count();
            const double rem_hr = std::max(0.0, total_budget - elapsed_hr);
            const double reserve_stage3d_fallback =
                std::isfinite(total_budget) ? std::min(6.0, 0.25 * rem_hr) : 0.0;
            const double hr_budget = std::min(25.0, std::max(0.0, rem_hr - reserve_stage3d_fallback));
            if (hr_budget > 1.5) {
                report_stage("High-res keyframe refinement");
                try {
                    const auto hr_stats = refineHighResMonocular(
                        on_extract_highres, hr_budget, opt_mono_intrinsics);
                    if (hr_stats.applied) {
                        highres_refined = true;
                        stats.iterations += hr_stats.iterations;
                        stats.outlier_edges += hr_stats.outlier_edges;
                        stats.initial_cost = hr_stats.initial_cost;
                        stats.final_cost = hr_stats.final_cost;
                        stats.final_lambda = hr_stats.final_lambda;
                        stats.budget_exhausted = stats.budget_exhausted || hr_stats.budget_exhausted;
                        if (on_progress)
                            on_progress();
                    }
                } catch (const std::exception& e) {
                    LOG_WARN("High-res monocular refinement skipped due to error (falling back to Stage 3D): {}",
                             e.what());
                } catch (...) {
                    LOG_WARN("High-res monocular refinement skipped due to unknown error (falling back to Stage 3D)");
                }
            }
        }
        // Fallback Stage 3D for non-rig maps (or when Stage 3E was unavailable / did not apply).
        if (!soft_rig_refined && !highres_refined && stats.applied && !stop_.stop_requested()) {
            const int max_retri_rounds = opt_mono_intrinsics ? 3 : 1;
            for (int r_round = 0; r_round < max_retri_rounds && !stop_.stop_requested(); ++r_round) {
                const double retri_gate = (opt_mono_intrinsics && r_round == 0) ? 2.75 : 2.0;
                const size_t retri_links = retriangulateAndFilterMap(retri_gate);
                if (retri_links < 200 || stop_.stop_requested())
                    break;
                const double elapsed_r =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - ba_start).count();
                const double rem_r = std::max(0.0, total_budget - elapsed_r);
                const bool concise_rig_retri =
                    offlineRigWithFinalBA() && !opt_mono_intrinsics && vi_state.deskewed && clean_vi_fit;
                const double reserve_u = (vi_state.active && rem_r > 3.5) ? 2.0 : 0.0;
                const double retri_budget =
                    std::min(concise_rig_retri ? 10.0 : 24.0, std::max(0.0, rem_r - reserve_u));
                if (retri_budget <= 0.5)
                    break;
                const auto cal_pre_r = opt_mono_intrinsics ? camera_.monoCalibration() : Calibration{};
                // Jointly optimize the newly retriangulated wide-baseline tracks with light IMU
                // triplets (when VI is active) to preserve long-span corridor geometry, followed
                // by a brief damped visual-only polish (3 iterations at initial_lambda = 1e-1)
                // to relax high-frequency per-keyframe pose residuals off local accelerometer
                // noise without unwinding long-span corridor scale.
                const auto pass_r = run_global_ba_pass(
                    retri_budget,
                    opt_mono_intrinsics ? (r_round == 0 ? 60 : 35) : (concise_rig_retri ? 10 : 35),
                    opt_mono_intrinsics ? 20 : (concise_rig_retri ? 4 : 12),
                    16.0,
                    opt_mono_intrinsics,
                    1.5,
                    3.0,
                    1e-5,
                    4.0,
                    vi_state.active ? 25.0 : 0.0,
                    /*lock_metric_scale=*/vi_state.active,
                    /*gps_noise_mult=*/2.5);
                if (!pass_r.applied)
                    break;
                stats.iterations += pass_r.iterations;
                stats.outlier_edges += pass_r.outlier_edges;
                stats.final_cost = pass_r.final_cost;
                stats.final_lambda = pass_r.final_lambda;
                stats.budget_exhausted = stats.budget_exhausted || pass_r.budget_exhausted;
                if (vi_state.active && !stop_.stop_requested()) {
                    const double elapsed_u =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - ba_start).count();
                    const double unbias_budget =
                        std::min(concise_rig_retri ? 3.0 : 6.0, std::max(0.0, total_budget - elapsed_u));
                    if (unbias_budget > 0.4) {
                        // Generous reprojection gate (1e6) keeps collapsed-depth pre-gating active
                        // while avoiding destructive pruning after pass_r already filtered outliers.
                        const auto pass_u = run_global_ba_pass(
                            unbias_budget,
                            3,
                            0,
                            1e6,
                            /*opt_mono=*/false,
                            1.5,
                            3.0,
                            1e-1,
                            1e6,
                            0.0,
                            /*lock_metric_scale=*/true);
                        if (pass_u.applied) {
                            stats.iterations += pass_u.iterations;
                            stats.final_cost = pass_u.final_cost;
                            stats.final_lambda = pass_u.final_lambda;
                            stats.budget_exhausted = stats.budget_exhausted || pass_u.budget_exhausted;
                        }
                    }
                }
                if (r_round + 1 < max_retri_rounds && !intr_shifted_since(cal_pre_r))
                    break;
            }
            if (on_progress)
                on_progress();
        }

        // Stage 4: Prune any remaining unmerged single-clip Atlas orphan submaps and any
        // degenerate keyframes with <12 valid observations.
        prune_single_clip_atlas_orphans();
        finalizeDegenerateKeyframes(stats.applied && !stop_.stop_requested() &&
                                    !camera_.isRig() && !vi_state.active && !vi_state.deskewed && !highres_refined);

        // Stage 4.5: Pure metric gauge rescaling (1.0 m/unit) for free-scale and concentric
        // maps when global GPS alignment is verified. Rigs with a non-zero calibrated baseline
        // (maxPairwiseBaseline >= 1e-3) keep their physical rig scale untouched.
        if (!stop_.stop_requested())
            report_stage("Refining trajectory & scale");
        last_gps_metric_report_ = {};
        if (!stop_.stop_requested() && !vi_state.active &&
            (!camera_.isRig() || camera_.maxPairwiseBaseline() < 1e-3)) {
            std::vector<std::shared_ptr<Keyframe>> final_kfs;
            {
                std::lock_guard lock(map_.mutex);
                final_kfs.reserve(map_.keyframe_order.size());
                for (const uint32_t id : map_.keyframe_order) {
                    if (auto kf = map_.getKeyframe(id); kf && !kf->erased)
                        final_kfs.push_back(std::move(kf));
                }
            }
            const GpsSim3Fit final_gps = fitGpsSim3(final_kfs);
            last_gps_metric_report_.valid = final_gps.valid;
            last_gps_metric_report_.has_enu_orientation = final_gps.has_enu_orientation;
            last_gps_metric_report_.scale = final_gps.scale;
            last_gps_metric_report_.R_map_from_enu = final_gps.R_map_from_enu;
            last_gps_metric_report_.t_map = final_gps.t_map;
            last_gps_metric_report_.median_err_m = final_gps.median_err_m;
            last_gps_metric_report_.span_m = final_gps.span_m;
            last_gps_metric_report_.inliers = final_gps.inliers;
            last_gps_metric_report_.time_offset_s = final_gps.time_offset_s;
            last_gps_metric_report_.clip_time_offsets.clear();
            for (const auto& [cid, dt] : final_gps.clip_time_offsets)
                last_gps_metric_report_.clip_time_offsets[cid] = dt;
            const double max_metric_err_m = std::min(3.5, 0.06 * final_gps.span_m);
            if (final_gps.valid && final_gps.span_m >= 15.0 && final_gps.inliers >= 15 &&
                final_gps.median_err_m <= max_metric_err_m) {
                const double sc = 1.0 / final_gps.scale;
                if (std::isfinite(sc) && sc >= 1e-3 && sc <= 1e3) {
                    if (std::abs(sc - 1.0) > 1e-3)
                        rescaleWorld(sc);
                    last_gps_metric_report_.rescaled = true;
                    last_gps_metric_report_.scale_applied = sc;
                    last_gps_metric_report_.scale = 1.0;
                    last_gps_metric_report_.t_map = final_gps.t_map * sc;
                    LOG_INFO("GPS metric map rescaling: s={:.5f} m/unit (span={:.1f}m, inliers={}, med={:.2f}m, dt={:+.2f}s, enu_orient={})",
                             sc, final_gps.span_m, final_gps.inliers, final_gps.median_err_m,
                             final_gps.time_offset_s, final_gps.has_enu_orientation ? 1 : 0);
                }
            }
        }

        // Stage 5: Refine non-keyframe trajectory poses against the final BA map and final intrinsics
        // (skipped if keyframe observations were rolling-shutter deskewed in place while anchors are raw).
        if (!stop_.stop_requested()) {
            if (vi_state.deskewed) {
                std::lock_guard lock(map_.mutex);
                map_.advanceWarpEpoch();
                map_.publication_reset = true;
                map_.bumpGeometryVersion();
                if (config_.quiet_logs) {
                    LOG_DEBUG("Non-KF trajectory refinement skipped (rolling-shutter deskew active); committed smoothed poses");
                } else {
                    LOG_INFO("Non-KF trajectory refinement skipped (rolling-shutter deskew active); committed smoothed poses");
                }
            } else {
                std::lock_guard lock(map_.mutex);
                const auto rstats = map_.refineTrajectoryAgainstMap(camera_);
                if (rstats.total_non_kf > 0) {
                    if (config_.quiet_logs) {
                        LOG_DEBUG("Non-KF trajectory refinement: refined {}/{} (bridged {}, fallback {}), median anchor error {:.2f}px -> {:.2f}px",
                                  rstats.refined, rstats.total_non_kf, rstats.bridged, rstats.fallback,
                                  rstats.median_err_before_px, rstats.median_err_after_px);
                    } else {
                        LOG_INFO("Non-KF trajectory refinement: refined {}/{} (bridged {}, fallback {}), median anchor error {:.2f}px -> {:.2f}px",
                                 rstats.refined, rstats.total_non_kf, rstats.bridged, rstats.fallback,
                                 rstats.median_err_before_px, rstats.median_err_after_px);
                    }
                }
            }
        }

        if (vi_state.active || vi_state.deskewed) {
            std::lock_guard rslock(rs_mutex_);
            if (vi_state.deskewed && std::abs(vi_state.readout_s) > 1e-6) {
                rs_state_.calibrated = true;
                rs_state_.readout_s = vi_state.readout_s;
                rs_state_.residual_reduction = vi_state.readout_reduction;
            }
            if (vi_state.imu_src) {
                rs_state_.clip_id = vi_state.clip_id;
                rs_state_.imu_src = vi_state.imu_src;
                rs_state_.timeshift_s = vi_state.timeshift_s;
                rs_state_.R_rig_imu = vi_state.R_rig_imu;
                rs_state_.gyro_bias = vi_state.gyro_bias;
            }
        }

        return stats;
    }

    namespace detail {
        double polishBaBudget(const double remaining_seconds, const bool loop_applied) {
            // A committed loop has already warped poses and fused tracks. Give BA a
            // chance to settle them before filtering, even if the warp used the last slice.
            if (loop_applied)
                return std::clamp(remaining_seconds, kMinPolishSeconds, 24.0);
            return remaining_seconds > kMinPolishSeconds ? std::min(remaining_seconds, 20.0) : 0.0;
        }

        OdometryGate judgeLoopAgainstOdometry(const bool rig, const bool free_scale, const size_t hops,
                                              const double arc_len, const double median_span,
                                              const double warp_rot_deg, const double warp_abs_log_s,
                                              const double center_shift) {
            const double h = double(hops);
            const double max_rot_deg = rig ? std::min(60.0, 12.0 + 0.30 * h) : std::min(75.0, 18.0 + 0.45 * h);
            const double max_center = rig ? std::max(0.28 * arc_len + 2.5 * median_span, 3.0 * median_span)
                                          : std::max(0.55 * arc_len + 4.0 * median_span, 4.0 * median_span);
            if (!std::isfinite(warp_rot_deg) || !std::isfinite(warp_abs_log_s) || warp_rot_deg > max_rot_deg ||
                (median_span > 1e-4 && !(center_shift <= max_center)))
                return OdometryGate::Reject;
            const double max_log_s = rig ? std::min(std::log(2.5), std::log(1.15) + 0.004 * h)
                                         : std::min(std::log(3.5), std::log(1.25) + 0.008 * h);
            if (warp_abs_log_s <= max_log_s)
                return OdometryGate::Pass;
            // Fast forward motion can drift monocular scale well past the usual per-keyframe rate while
            // rotation and position stay plausible. Several keyframes measuring the same warp tell such
            // drift from a chance match, which would not repeat its scale.
            const double max_corroborated_log_s = std::min(std::log(3.5), std::log(1.25) + kMaxLogScaleDriftPerHop * h);
            return (!rig && free_scale && warp_abs_log_s <= max_corroborated_log_s) ? OdometryGate::NeedsCorroboration
                                                                                    : OdometryGate::Reject;
        }

        std::vector<uint8_t> isolatedScaleDips(const std::span<const LoopScaleClaim> claims) {
            constexpr int kWitnessHops = 40;
            const auto hops = [](const LoopScaleClaim& a, const LoopScaleClaim& b) {
                return std::abs(a.curr - b.curr) + std::abs(a.cand - b.cand);
            };
            const auto conflict = [&](const LoopScaleClaim& a, const LoopScaleClaim& b) {
                return std::abs(a.log_s - b.log_s) > std::log(1.25) + kMaxLogScaleDriftPerHop * double(hops(a, b));
            };
            const auto supports = [&](const LoopScaleClaim& a, const LoopScaleClaim& b) {
                return hops(a, b) <= kWitnessHops && !conflict(a, b);
            };
            std::vector<uint8_t> dips(claims.size(), 0);
            for (size_t x = 0; x < claims.size(); ++x) {
                const auto& claim = claims[x];
                std::vector<const LoopScaleClaim*> before, after;
                bool supported = false;
                for (size_t o = 0; o < claims.size() && !supported; ++o) {
                    const auto& other = claims[o];
                    if (o == x || other.chain != claim.chain)
                        continue;
                    supported = supports(claim, other);
                    if (other.curr != claim.curr && conflict(claim, other))
                        (other.curr < claim.curr ? before : after).push_back(&other);
                }
                dips[x] = !supported && std::any_of(before.begin(), before.end(), [&](const auto* a) {
                    return std::any_of(after.begin(), after.end(), [&](const auto* b) { return supports(*a, *b); });
                });
            }
            return dips;
        }

        double frozenCostLimit(const double pre_cost, const size_t edge_count) {
            // Landmarks are re-fitted to the frozen observations under the candidate poses and lens, so any
            // real increase means the candidate explains the tracked images worse. The absolute term only
            // covers maps whose residuals start near zero.
            return std::max(1.10 * pre_cost, pre_cost + 0.05 * double(edge_count));
        }

        double computeCompoundLoopScaleBound(std::vector<LoopScaleInterval> intervals) {
            std::vector<LoopScaleInterval> clean;
            clean.reserve(intervals.size());
            for (auto iv : intervals) {
                if (!std::isfinite(iv.abs_log_s) || iv.abs_log_s < 0.0)
                    continue;
                if (iv.lo_idx > iv.hi_idx)
                    std::swap(iv.lo_idx, iv.hi_idx);
                clean.push_back(iv);
            }
            if (clean.empty())
                return 0.0;

            std::sort(clean.begin(), clean.end(), [](const LoopScaleInterval& a, const LoopScaleInterval& b) {
                if (a.abs_log_s != b.abs_log_s)
                    return a.abs_log_s > b.abs_log_s;
                if (a.lo_idx != b.lo_idx)
                    return a.lo_idx < b.lo_idx;
                return a.hi_idx < b.hi_idx;
            });

            const double kCompoundFloor = std::log(1.35);
            std::vector<LoopScaleInterval> selected;
            selected.reserve(clean.size());
            double max_single_log_s = 0.0;
            double significant_compound_log_s = 0.0;
            for (const auto& iv : clean) {
                bool redundant = false;
                const int64_t span_iv = int64_t(iv.hi_idx) - int64_t(iv.lo_idx);
                for (const auto& sel : selected) {
                    const int64_t d_lo = std::abs(int64_t(iv.lo_idx) - int64_t(sel.lo_idx));
                    const int64_t d_hi = std::abs(int64_t(iv.hi_idx) - int64_t(sel.hi_idx));
                    if (d_lo <= 20 && d_hi <= 20) {
                        redundant = true;
                        break;
                    }
                    const int64_t ov = std::max<int64_t>(
                        0, std::min<int64_t>(iv.hi_idx, sel.hi_idx) - std::max<int64_t>(iv.lo_idx, sel.lo_idx));
                    const int64_t span_sel = int64_t(sel.hi_idx) - int64_t(sel.lo_idx);
                    const int64_t min_span = std::max<int64_t>(1, std::min(span_iv, span_sel));
                    if (ov * 2 >= min_span) {
                        redundant = true;
                        break;
                    }
                }
                if (!redundant) {
                    selected.push_back(iv);
                    max_single_log_s = std::max(max_single_log_s, iv.abs_log_s);
                    if (iv.abs_log_s > kCompoundFloor)
                        significant_compound_log_s += iv.abs_log_s;
                }
            }
            return std::min(std::max(max_single_log_s, significant_compound_log_s), std::log(64.0));
        }
    } // namespace detail

    SlamEngine::GpsMetricReport SlamEngine::fitGpsSim3OnMap(const SlamMap& map) {
        std::vector<std::shared_ptr<Keyframe>> kfs;
        {
            std::lock_guard lock(map.mutex);
            kfs.reserve(map.keyframe_order.size());
            for (const uint32_t id : map.keyframe_order) {
                if (auto kf = map.getKeyframe(id); kf && !kf->erased)
                    kfs.push_back(std::move(kf));
            }
        }
        const GpsSim3Fit fit = fitGpsSim3(kfs);
        GpsMetricReport report;
        report.valid = fit.valid;
        report.has_enu_orientation = fit.has_enu_orientation;
        report.scale = fit.scale;
        report.R_map_from_enu = fit.R_map_from_enu;
        report.t_map = fit.t_map;
        report.median_err_m = fit.median_err_m;
        report.span_m = fit.span_m;
        report.inliers = fit.inliers;
        report.time_offset_s = fit.time_offset_s;
        for (const auto& [cid, dt] : fit.clip_time_offsets)
            report.clip_time_offsets[cid] = dt;
        return report;
    }

    void SlamEngine::rescaleWorld(const double scale) {
        std::lock_guard lock(map_.mutex);
        map_.rescaleWorld(scale);
        // The live camera is published separately from the map's trajectory.
        curr_frame_.pose_cw.t *= scale;
        if (live_gps_anchor_.valid) {
            live_gps_anchor_.scale *= scale;
            live_gps_anchor_.t_map *= scale;
        }
        loop_consistency_.clear();
        prev_median_depth_ *= scale;
        has_velocity_ = false;
    }

    SlamEngine::GpsMetricReport SlamEngine::applyGpsMetricRescalingToMap(SlamMap& map,
                                                                         const CameraModel& camera) {
        GpsMetricReport report = fitGpsSim3OnMap(map);
        if (camera.isRig() && camera.maxPairwiseBaseline() >= 1e-3)
            return report;
        const double max_metric_err_m = std::min(3.5, 0.06 * report.span_m);
        if (!report.valid || report.span_m < 15.0 || report.inliers < 15 ||
            report.median_err_m > max_metric_err_m) {
            return report;
        }
        const double sc = 1.0 / report.scale;
        if (!std::isfinite(sc) || sc < 1e-3 || sc > 1e3)
            return report;
        if (std::abs(sc - 1.0) > 1e-3) {
            std::lock_guard lock(map.mutex);
            map.rescaleWorld(sc);
        }
        report.rescaled = true;
        report.scale_applied = sc;
        report.scale = 1.0;
        report.t_map *= sc;
        LOG_INFO("Merged GPS metric map rescaling: s={:.5f} m/unit (span={:.1f}m, inliers={}, med={:.2f}m, dt={:+.2f}s, enu_orient={})",
                 sc, report.span_m, report.inliers, report.median_err_m,
                 report.time_offset_s, report.has_enu_orientation ? 1 : 0);
        return report;
    }

} // namespace lfs::slam::engine
