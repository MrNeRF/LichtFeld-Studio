/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "engine/slam_engine.hpp"
#include "sift_matcher.hpp"

#include <Eigen/SVD>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <core/logger.hpp>
#include <cstring>
#include <limits>
#include <numbers>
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

        struct GpsSim3Fit {
            bool valid = false;
            double scale = 1.0; // map_units per meter
            Eigen::Matrix3d R_map_from_enu = Eigen::Matrix3d::Identity();
            Eigen::Vector3d t_map = Eigen::Vector3d::Zero();
            double median_err_m = 0.0;
            double span_m = 0.0;
            size_t inliers = 0;

            [[nodiscard]] Eigen::Vector3d mapCenter(const Eigen::Vector3d& p_enu) const {
                return scale * (R_map_from_enu * p_enu) + t_map;
            }
        };

        GpsSim3Fit fitGpsSim3(const std::vector<std::shared_ptr<Keyframe>>& kfs) {
            GpsSim3Fit out;
            std::vector<Eigen::Vector3d> enu_pts;
            std::vector<Eigen::Vector3d> map_pts;
            enu_pts.reserve(kfs.size());
            map_pts.reserve(kfs.size());
            for (const auto& kf : kfs) {
                if (!kf || kf->erased || !kf->motion.position_enu)
                    continue;
                const Eigen::Vector3d c = kf->pose_cw.center();
                if (!c.allFinite() || !kf->motion.position_enu->allFinite())
                    continue;
                enu_pts.push_back(*kf->motion.position_enu);
                map_pts.push_back(c);
            }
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

            // Robust IRLS pass 2: reject outlier KFs / GPS glitches before finalizing alignment.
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
            if (!std::isfinite(med_final) || med_final > std::max(4.0, 0.12 * span_m))
                return out;

            out.valid = true;
            out.scale = s;
            out.R_map_from_enu = R;
            out.t_map = t;
            out.median_err_m = med_final;
            out.span_m = span_m;
            out.inliers = inlier_idx.empty() ? enu_pts.size() : inlier_idx.size();
            return out;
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
    } // namespace

    uint8_t SlamEngine::beginNewClip(const uint32_t clip_id, const Calibration* mono_calibration) {
        // Drain pending async mapping & loop jobs from the previous clip in a loop until
        // BOTH queues are idle simultaneously (loop closures can enqueue mapper work).
        if (!config_.deterministic_ordered_mapping) {
            for (;;) {
                {
                    std::unique_lock lock(map_queue_mutex_);
                    map_queue_cv_.wait(lock, [&] {
                        return (map_queue_.empty() && !mapper_busy_) || mapper_stop_ || stop_.stop_requested();
                    });
                }
                {
                    std::unique_lock lock(loop_queue_mutex_);
                    loop_queue_cv_.wait(lock, [&] {
                        return (loop_queue_.empty() && reloc_bridge_queue_.empty() && !loop_busy_) ||
                               loop_stop_ || stop_.stop_requested();
                    });
                }
                if (mapper_stop_ || loop_stop_ || stop_.stop_requested())
                    break;
                std::lock_guard mlk(map_queue_mutex_);
                std::lock_guard llk(loop_queue_mutex_);
                if (map_queue_.empty() && !mapper_busy_ &&
                    loop_queue_.empty() && reloc_bridge_queue_.empty() && !loop_busy_) {
                    break;
                }
            }
        }

        uint8_t mono_idx = 0;
        if (!camera_.isRig() && mono_calibration) {
            mono_idx = camera_.addMonoCalibration(*mono_calibration);
        }

        current_clip_id_ = clip_id;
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
        : camera_(camera), config_(config), stop_(stop), initializer_(camera) {
        if (!config_.deterministic_ordered_mapping) {
            mapper_thread_ = std::jthread([this] { mappingLoop(); });
            if (config_.enable_loop_closure)
                loop_thread_ = std::jthread([this] { loopLoop(); });
        }
    }

    SlamEngine::~SlamEngine() {
        stopWorkers();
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
        mapper_pause_req_ = true;
        map_queue_cv_.notify_all();
        map_queue_cv_.wait(lock, [&] { return mapper_paused_ || mapper_stop_ || !mapper_busy_; });
    }

    void SlamEngine::resumeMapper() {
        if (config_.deterministic_ordered_mapping)
            return;
        {
            std::lock_guard lock(map_queue_mutex_);
            mapper_pause_req_ = false;
        }
        map_queue_cv_.notify_all();
    }

    void SlamEngine::drainOrdered() {
        if (config_.deterministic_ordered_mapping)
            return;
        {
            std::unique_lock lock(map_queue_mutex_);
            map_queue_cv_.wait(lock, [&] { return (map_queue_.empty() && !mapper_busy_) || mapper_stop_; });
        }
        if (config_.enable_loop_closure) {
            std::unique_lock lock(loop_queue_mutex_);
            loop_queue_cv_.wait(lock, [&] {
                return (loop_queue_.empty() && reloc_bridge_queue_.empty() && !loop_busy_) || loop_stop_;
            });
        }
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
            std::unordered_map<uint32_t, uint32_t> lm_to_ref_obs;
            std::unordered_map<uint32_t, float> lm_depth;
            {
                std::lock_guard lock(map_.mutex);
                ref_kf = map_.getKeyframe(ref_kf_id);
                if (ref_kf) {
                    snap.ref_timestamp = ref_kf->timestamp;
                    for (size_t i = 0; i < ref_kf->landmark_ids.size(); ++i) {
                        const uint32_t lm_id = ref_kf->landmark_ids[i];
                        if (lm_id != 0)
                            lm_to_ref_obs.emplace(lm_id, uint32_t(i));
                    }
                    for (size_t i = 0; i < frame.landmark_ids.size(); ++i) {
                        const uint32_t lm_id = frame.landmark_ids[i];
                        if (lm_id != 0 && lm_to_ref_obs.contains(lm_id)) {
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
                    const auto it = lm_to_ref_obs.find(lm_id);
                    if (it == lm_to_ref_obs.end())
                        continue;
                    const auto& o1 = ref_kf->observations[it->second];
                    const auto& o2 = frame.observations[i];
                    const float d = lm_depth.contains(lm_id) ? lm_depth[lm_id] : 0.0f;
                    snap.pairs.push_back({float(o1.pixel.x()), float(o1.pixel.y()),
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
        TrackingMetrics metrics;
        metrics.features = frame.observations.size();
        frame.landmark_ids.assign(frame.observations.size(), 0);
        frame.pose_valid = false;

        if (status_ == TrackingStatus::Initializing) {
            const auto init = initializer_.tryInitialize(frame);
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
            kf1->source_video_path = init.ref_frame.source_video_path;
            kf1->source_image_path = init.ref_frame.source_image_path;
            kf1->source_mask_path = init.ref_frame.source_mask_path;
            kf1->display_rotation = init.ref_frame.display_rotation;
            kf1->source_image_width = init.ref_frame.source_image_width;
            kf1->source_image_height = init.ref_frame.source_image_height;
            kf1->pose_cw = SE3{};
            kf1->observations = init.ref_frame.observations;
            kf1->descriptors = init.ref_frame.descriptors;
            kf1->grids = init.ref_frame.grids;
            kf1->landmark_ids.assign(kf1->observations.size(), 0);
            kf1->motion = init.ref_frame.motion;
            kf1->place_sig = map_.place_db.computeSignature(kf1->descriptors, kf1->observations.size());
            kf1->spanning_parent = 0;
            kf1->spanning_root = 1;

            auto kf2 = std::make_shared<Keyframe>();
            kf2->frame_id = frame.frame_id;
            kf2->clip_id = frame.clip_id;
            kf2->mono_camera_index = frame.mono_camera_index;
            kf2->timestamp = frame.timestamp;
            kf2->source_local_timestamp = frame.source_local_timestamp;
            kf2->source_pts = frame.source_pts;
            kf2->source_video_path = frame.source_video_path;
            kf2->source_image_path = frame.source_image_path;
            kf2->source_mask_path = frame.source_mask_path;
            kf2->display_rotation = frame.display_rotation;
            kf2->source_image_width = frame.source_image_width;
            kf2->source_image_height = frame.source_image_height;
            kf2->pose_cw = init.curr_pose_cw;
            kf2->observations = frame.observations;
            kf2->descriptors = frame.descriptors;
            kf2->grids = frame.grids;
            kf2->landmark_ids.assign(kf2->observations.size(), 0);
            kf2->motion = frame.motion;
            kf2->place_sig = map_.place_db.computeSignature(kf2->descriptors, kf2->observations.size());
            kf2->spanning_parent = 1;
            kf2->spanning_root = 1;

            {
                std::lock_guard lock(map_.mutex);
                map_.clear();
                auto added1 = map_.addKeyframe(kf1);
                auto added2 = map_.addKeyframe(kf2);
                added1->spanning_children.insert(added2->id);
                for (const auto& pt : init.points) {
                    const auto& color = added2->observations[pt.curr_obs_idx].color;
                    auto lm = map_.createLandmark(pt.world_pos, added2->id, color);
                    map_.addObservation(added1->id, pt.ref_obs_idx, lm->id);
                    map_.addObservation(added2->id, pt.curr_obs_idx, lm->id);
                    map_.updateLandmarkGeometry(*lm);
                    map_.recordProvenance(added1->id, pt.ref_obs_idx, added2->id, pt.curr_obs_idx,
                                          LinkOrigin::Sequential,
                                          added1->observations[pt.ref_obs_idx].sigma_px,
                                          added2->observations[pt.curr_obs_idx].sigma_px);
                    frame.landmark_ids[pt.curr_obs_idx] = lm->id;
                }
                map_.updateCovisibility(added1->id);
                map_.updateCovisibility(added2->id);
                map_.recordTrackedPose(added1->frame_id, added1->timestamp, added1->id, added1->pose_cw, true,
                                       added1->clip_id, added1->mono_camera_index);
                map_.recordTrackedPose(added2->frame_id, added2->timestamp, added2->id, added2->pose_cw, false,
                                       added2->clip_id, added2->mono_camera_index);
                map_.bumpGeometryVersion();
            }

            frame.pose_cw = init.curr_pose_cw;
            frame.pose_valid = true;
            frame.ref_keyframe_id = kf2->id;
            status_ = TrackingStatus::Tracking;
            last_kf_id_ = kf2->id;
            last_kf_clip_id_ = kf2->clip_id;
            last_kf_time_ = kf2->timestamp;
            last_tracked_ref_kf_ = kf2->id;
            frames_since_kf_ = 0;
            consecutive_lost_frames_ = 0;
            const double init_span = double(std::max(1, init.frames_spanned));
            const Eigen::AngleAxisd init_aa(init.curr_pose_cw.R);
            velocity_ = SE3(Eigen::AngleAxisd(init_aa.angle() / init_span, init_aa.axis()).toRotationMatrix(),
                            init.curr_pose_cw.t / init_span);
            has_velocity_ = velocity_.finite();
            prev_frame_ = frame;
            has_prev_frame_ = true;
            curr_frame_ = frame;

            metrics.status = TrackingStatus::Tracking;
            metrics.pose_valid = true;
            metrics.inserted_keyframe = true;
            metrics.ref_keyframe_id = kf2->id;
            metrics.pose_cw = frame.pose_cw;
            metrics.inliers = init.points.size();
            for (const auto& pt : init.points) {
                const unsigned s = camera_.isRig() ? std::min<unsigned>(frame.observations[pt.curr_obs_idx].sensor, 1u) : 0u;
                ++metrics.sensor_inliers[s];
            }
            buildLiveMatches(frame, kf1->id);
            return metrics;
        }

        // Compute predicted pose & optional qualified IMU rotation prior.
        SE3 predicted_pose;
        std::optional<RotationPrior> rot_prior;
        uint64_t start_warp_epoch = 0;
        CachedGpsAnchor gps_anchor;
        CachedGimbalAnchor gimbal_anchor;
        {
            std::lock_guard lock(map_.mutex);
            start_warp_epoch = map_.warp_epoch;
            gps_anchor = live_gps_anchor_;
            gimbal_anchor = live_gimbal_anchor_;
            if (status_ == TrackingStatus::Tracking && has_prev_frame_) {
                if (!map_.trajectory.empty() && map_.trajectory.back().frame_id == prev_frame_.frame_id) {
                    prev_frame_.pose_cw = map_.resolvePose(map_.trajectory.back());
                }
                if (start_warp_epoch != velocity_epoch_) {
                    has_velocity_ = false;
                    recent_steps_.clear();
                    last_confirmed_.reset();
                    const size_t tn = map_.trajectory.size();
                    if (tn >= 2) {
                        const auto& rec_curr = map_.trajectory[tn - 1];
                        const auto& rec_prev = map_.trajectory[tn - 2];
                        if (!rec_curr.starts_segment && rec_curr.frame_id == rec_prev.frame_id + 1) {
                            const SE3 p_curr = map_.resolvePose(rec_curr);
                            const SE3 p_prev = map_.resolvePose(rec_prev);
                            if (p_curr.finite() && p_prev.finite()) {
                                velocity_ = p_curr * p_prev.inverse();
                                has_velocity_ = velocity_.finite();
                            }
                        }
                    }
                    velocity_epoch_ = start_warp_epoch;
                }
            } else if (start_warp_epoch != velocity_epoch_) {
                has_velocity_ = false;
                recent_steps_.clear();
                last_confirmed_.reset();
                velocity_epoch_ = start_warp_epoch;
            }
        }
        if (status_ == TrackingStatus::Tracking && has_prev_frame_) {
            const SE3 prev_pose_cw = prev_frame_.pose_cw;
            if (has_velocity_) {
                predicted_pose = velocity_ * prev_pose_cw;
            } else {
                predicted_pose = prev_pose_cw;
            }

            if (frame.motion.rotation_enabled && prev_frame_.motion.rotation_enabled) {
                const auto interval = integrateRelativeRotation(prev_frame_.motion, frame.motion);
                if (interval) {
                    const Eigen::Matrix3d R_prior = interval->current_from_previous * prev_pose_cw.R;
                    const Eigen::Vector3d C_pred = predicted_pose.center();
                    predicted_pose.R = R_prior;
                    predicted_pose.t = -(R_prior * C_pred);
                    const double sigma = std::max(0.004, interval->sigma_rad);
                    rot_prior = RotationPrior{R_prior, 1.0 / (sigma * sigma)};
                    frame.motion.tracking_rotation_prior = true;
                    metrics.imu_prior_used = true;
                }
            }
        }

        std::optional<PositionPrior> pos_prior;
        std::optional<Eigen::Vector3d> gps_center;
        if (gps_anchor.valid && frame.motion.position_enu) {
            gps_center = gps_anchor.mapCenter(*frame.motion.position_enu);
            const double sigma_map = gps_anchor.scale * 2.0;
            pos_prior = PositionPrior{*gps_center, 1.0 / std::max(1e-8, sigma_map * sigma_map), 2.5};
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
            if (pred_err_m > 3.0) {
                Eigen::Vector3d c_guided = *gps_center;
                if (prev_frame_.motion.position_enu) {
                    const Eigen::Vector3d prev_gps = gps_anchor.mapCenter(*prev_frame_.motion.position_enu);
                    const Eigen::Vector3d c_step = prev_frame_.pose_cw.center() + (*gps_center - prev_gps);
                    if ((c_step - *gps_center).norm() / std::max(1e-8, gps_anchor.scale) < 3.5)
                        c_guided = c_step;
                }
                predicted_pose.t = -(predicted_pose.R * c_guided);
            }
        }

        bool ok = false;
        bool gps_reseeded = false;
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
            // Probation after relocalization: require 3 consecutive confirmed frames before allowing
            // KF insertion; if probation fails, roll back the unconfirmed teleport from the trajectory.
            if (reloc_probation_ > 0) {
                const size_t min_prob_inliers = frame.observations.size() < 420 ? 16 : 22;
                const bool prob_strong = metrics.inliers >= 40 && metrics.rmse_px < 2.3;
                if (ok && metrics.inliers >= min_prob_inliers &&
                    (prob_strong || !has_prev_frame_ ||
                     stepIsPlausible(frame.pose_cw, predicted_pose, rot_prior.has_value()))) {
                    --reloc_probation_;
                    if (reloc_probation_ == 0)
                        probation_from_clip_reloc_ = false;
                } else {
                    {
                        std::lock_guard lock(map_.mutex);
                        if (probation_traj_begin_ <= map_.trajectory.size()) {
                            map_.trajectory.resize(probation_traj_begin_);
                            map_.publication_reset = true;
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
            // Hard GPS runaway guard: if visual pose jumped >6m from GPS or failed completely,
            // immediately reseed from GPS+gimbal and lock onto GPS-nearby map landmarks.
            if (gps_center) {
                const bool runaway =
                    ok && frame.pose_valid &&
                    ((frame.pose_cw.center() - *gps_center).norm() / std::max(1e-8, gps_anchor.scale) > 6.0);
                if (runaway || !ok) {
                    if (runaway) {
                        LOG_WARN("GPS runaway guard: frame {} visual center {:.1f}m from GPS; reseeding from GPS+gimbal",
                                 frame.frame_id,
                                 (frame.pose_cw.center() - *gps_center).norm() / std::max(1e-8, gps_anchor.scale));
                    }
                    FrameData seeded = frame;
                    std::fill(seeded.landmark_ids.begin(), seeded.landmark_ids.end(), 0);
                    seeded.pose_cw = make_gps_gimbal_seed(predicted_pose.R);
                    seeded.pose_valid = true;
                    TrackingMetrics seeded_metrics = metrics;
                    if (trackLocalMap(seeded, rot_prior, seeded_metrics, pos_prior, /*wide_gps_search=*/true)) {
                        const double seeded_err =
                            (seeded.pose_cw.center() - *gps_center).norm() / std::max(1e-8, gps_anchor.scale);
                        if (seeded_err <= 8.0) {
                            frame.pose_cw = seeded.pose_cw;
                            frame.pose_valid = true;
                            frame.landmark_ids = std::move(seeded.landmark_ids);
                            metrics = seeded_metrics;
                            ok = true;
                            gps_reseeded = true;
                        } else {
                            ok = false;
                        }
                    } else if (runaway) {
                        ok = false;
                    }
                }
            }
            if (!ok && coasted_frames_ < 2 && has_prev_frame_ && reloc_probation_ == 0) {
                // Skip an isolated bad/blurred frame without emitting a spike or corrupting velocity.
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
            if (!ok) {
                ok = relocalize(frame, metrics, &reloc_matched_recent);
                metrics.relocalization_ms = elapsedMs(t0);
                if (ok) {
                    const bool low_texture = frame.observations.size() < 420;
                    ok = trackLocalMap(frame, std::nullopt, metrics, pos_prior, false) &&
                         ((metrics.inliers >= 40 && metrics.rmse_px < 3.2) ||
                          (metrics.inliers >= 18 && metrics.rmse_px < 2.2) ||
                          (low_texture && metrics.inliers >= 10 && metrics.rmse_px < 1.85));
                    if (ok && gps_center &&
                        (frame.pose_cw.center() - *gps_center).norm() / std::max(1e-8, gps_anchor.scale) > 10.0) {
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
                        if (spread < 80.0 && metrics.inliers < 45)
                            ok = false;
                    }
                    if (ok && reloc_matched_recent && last_confirmed_ && frame.motion.rotation_enabled &&
                        last_confirmed_->motion.rotation_enabled) {
                        if (const auto gap = integrateRelativeRotation(
                                last_confirmed_->motion, frame.motion, Eigen::Vector3d::Zero(), 60.0)) {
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
                if (clip_started_empty_map_ && !clip_reloc_active_ && kf_count < 15 && consecutive_lost_frames_ >= 8) {
                    pauseMapper();
                    {
                        std::lock_guard lock(map_.mutex);
                        map_.clear();
                    }
                    resumeMapper();
                    initializer_.reset();
                    status_ = TrackingStatus::Initializing;
                    has_prev_frame_ = false;
                    has_velocity_ = false;
                    velocity_epoch_ = 0;
                    last_kf_id_ = 0;
                    frames_since_kf_ = 0;
                    consecutive_lost_frames_ = 0;
                    curr_frame_ = frame;
                    metrics.status = TrackingStatus::Initializing;
                    return metrics;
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
                    map_.recordTrackedPose(frame.frame_id, frame.timestamp, best_ref, frame.pose_cw, metrics.relocalized,
                                           frame.clip_id, frame.mono_camera_index);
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

            // Update constant-velocity model and recent step scale history.
            if (has_prev_frame_ && !metrics.relocalized && !gps_reseeded) {
                velocity_ = frame.pose_cw * prev_frame_.pose_cw.inverse();
                has_velocity_ = velocity_.finite();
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
            if (shouldInsertKeyframe(frame, metrics.inliers)) {
                insertKeyframe(frame);
                metrics.inserted_keyframe = true;
                if (!early_mono_calibrated_ && !camera_.isRig() && camera_.monoCameraCount() == 1 && !camera_.isFisheye()) {
                    const bool auto_pinhole =
                        camera_.monoCalibration().source.find("Automatic pinhole") != std::string::npos;
                    const bool gps_ready = gps_anchor.valid && gps_anchor.span_m >= 25.0;
                    if (gps_ready || auto_pinhole) {
                        size_t n_kfs = 0;
                        {
                            std::lock_guard lock(map_.mutex);
                            n_kfs = map_.numKeyframes();
                        }
                        if ((gps_ready && n_kfs >= 40) ||
                            (auto_pinhole && n_kfs >= 25 && n_kfs <= 85 && (n_kfs % 10 == 5))) {
                            const bool was_calibrated = early_mono_calibrated_;
                            runEarlyMonoIntrinsicsCalibration();
                            if (!was_calibrated && early_mono_calibrated_) {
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
            }

            // Compute sensor inlier counts & build live side-by-side feature matches.
            metrics.sensor_inliers = {0, 0};
            for (size_t i = 0; i < frame.landmark_ids.size(); ++i) {
                if (frame.landmark_ids[i] != 0) {
                    const unsigned s = camera_.isRig() ? std::min<unsigned>(frame.observations[i].sensor, 1u) : 0u;
                    ++metrics.sensor_inliers[s];
                }
            }
            buildLiveMatches(frame, best_ref);

            prev_frame_ = frame;
            has_prev_frame_ = true;
            if (!metrics.relocalized && reloc_probation_ == 0)
                last_confirmed_ = ConfirmedPose{frame.pose_cw, frame.motion, frame.timestamp, frame.frame_id};
            metrics.status = TrackingStatus::Tracking;
            metrics.pose_valid = true;
            metrics.pose_cw = frame.pose_cw;
            metrics.ref_keyframe_id = frame.ref_keyframe_id;
        } else {
            metrics.status = TrackingStatus::Lost;
            metrics.pose_valid = false;
            has_prev_frame_ = false;
        }

        curr_frame_ = frame;
        if (config_.deterministic_ordered_mapping) {
            drainOrdered();
        }
        return metrics;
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
        const std::array<double, 2> radii = {camera_.isFisheye() ? 28.0 : 18.0, camera_.isFisheye() ? 68.0 : 40.0};
        std::vector<PoseOnlyObs> pose_obs;
        std::vector<std::pair<uint32_t, uint32_t>> matched_pairs; // (obs_idx, lm_id)

        for (size_t pass = 0; pass < radii.size(); ++pass) {
            const double radius = radii[pass];
            std::fill(frame.landmark_ids.begin(), frame.landmark_ids.end(), 0);
            pose_obs.clear();
            matched_pairs.clear();
            std::unordered_map<uint32_t, std::pair<uint32_t, int32_t>> obs_best; // obs_idx -> (lm_id, dot)

            const unsigned s_begin = camera_.isRig() ? 0u : unsigned(frame.mono_camera_index);
            const unsigned s_end = camera_.isRig() ? camera_.sensorCount() : s_begin + 1u;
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
                // Enforce strict 1-to-1 obs <-> landmark uniqueness on highest-scoring matches.
                std::unordered_map<uint32_t, std::pair<uint32_t, int32_t>> lm_best;
                lm_best.reserve(obs_best.size());
                for (const auto& [obs_idx, lm_dot] : obs_best) {
                    auto it = lm_best.find(lm_dot.first);
                    if (it == lm_best.end() || lm_dot.second > it->second.second)
                        lm_best[lm_dot.first] = {obs_idx, lm_dot.second};
                }
                std::unordered_map<uint32_t, Eigen::Vector3d> lm_pos;
                lm_pos.reserve(prev_lms.size());
                for (const auto& lm : prev_lms)
                    lm_pos[lm.id] = lm.pos;
                pose_obs.reserve(lm_best.size());
                matched_pairs.reserve(lm_best.size());
                for (const auto& [lm_id, obs_dot] : lm_best) {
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
        const bool thin_prev = prev_lm_ids.size() < 50 || frame.observations.size() < 340;
        const size_t min_gate = thin_prev ? 9 : 14;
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
        if (matches.size() < min_gate)
            return false;

        std::vector<PnpObservation> pnp_obs;
        std::vector<uint32_t> match_lm_ids;
        pnp_obs.reserve(matches.size());
        match_lm_ids.reserve(matches.size());
        for (const auto& [pi, ci] : matches) {
            const uint32_t lm_id = prev_lm_ids[pi];
            const auto& obs = frame.observations[ci];
            pnp_obs.push_back({lm_pos[lm_id], obs.rig_dir, obs.pixel, obs.sensor, ci});
            match_lm_ids.push_back(lm_id);
        }

        const auto pnp = solvePnpRansac(camera_, pnp_obs, 3.5, 220, 0x50524556ULL ^ frame.frame_id);
        if (!pnp.success || pnp.inlier_count < min_gate)
            return false;

        std::vector<PoseOnlyObs> pose_obs;
        pose_obs.reserve(pnp_obs.size());
        for (size_t i = 0; i < pnp_obs.size(); ++i) {
            const auto& obs = frame.observations[pnp_obs[i].obs_index];
            const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
            pose_obs.push_back({pnp_obs[i].world, obs.pixel, obs.sensor, iv, !pnp.inliers[i]});
        }
        const auto opt = optimizePoseOnly(camera_, pnp.pose_cw, pose_obs, rot_prior, 10, pos_prior);
        const bool ok_low_tex = thin_prev && opt.inliers >= 9 && opt.rmse_px < 2.0;
        if (opt.inliers < 16 && !ok_low_tex)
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
        struct RefCand {
            std::vector<uint8_t> descs;
            std::vector<uint32_t> lm_ids;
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
            for (const uint32_t kf_id : source_kfs) {
                const auto kf = map_.getKeyframe(kf_id);
                if (!kf)
                    continue;
                RefCand single;
                for (size_t i = 0; i < kf->landmark_ids.size(); ++i) {
                    const uint32_t lm_id = kf->landmark_ids[i];
                    if (lm_id == 0 || single.lm_pos.contains(lm_id))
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
                if (single.lm_ids.size() >= 10)
                    cands.push_back(std::move(single));
            }
            if (pooled.lm_ids.size() >= 10 && cands.size() > 1)
                cands.push_back(std::move(pooled));
        }
        if (cands.empty())
            return false;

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

        size_t best_inliers = 0;
        double best_rmse = 1e9;
        SE3 best_pose;
        std::vector<std::pair<int, uint32_t>> best_obs_lms;

        for (size_t k = 0; k < batch.size(); ++k) {
            const auto& matches = batch[k];
            if (matches.size() < 8)
                continue;
            const auto& cd = cands[k];
            std::vector<PnpObservation> pnp_obs;
            pnp_obs.reserve(matches.size());
            std::vector<uint32_t> match_lm_ids;
            match_lm_ids.reserve(matches.size());
            for (const auto& [ri, ci] : matches) {
                const uint32_t lm_id = cd.lm_ids[ri];
                const auto& obs = frame.observations[ci];
                pnp_obs.push_back({cd.lm_pos.at(lm_id), obs.rig_dir, obs.pixel, obs.sensor, ci});
                match_lm_ids.push_back(lm_id);
            }
            const auto pnp = solvePnpRansac(camera_, pnp_obs, 4.5, 220, 0x524546ULL ^ frame.frame_id ^ uint64_t(k));
            if (!pnp.success || pnp.inlier_count < 8)
                continue;

            std::vector<PoseOnlyObs> pose_obs;
            pose_obs.reserve(pnp_obs.size());
            for (size_t i = 0; i < pnp_obs.size(); ++i) {
                const auto& obs = frame.observations[pnp_obs[i].obs_index];
                const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
                pose_obs.push_back({pnp_obs[i].world, obs.pixel, obs.sensor, iv, !pnp.inliers[i]});
            }
            const auto opt = optimizePoseOnly(camera_, pnp.pose_cw, pose_obs, rot_prior, 10, pos_prior);
            double rot_deg = 0.0;
            const bool have_prev = (status_ == TrackingStatus::Tracking && has_prev_frame_);
            if (have_prev) {
                rot_deg = Eigen::AngleAxisd(opt.pose_cw.R * prev_frame_.pose_cw.R.transpose()).angle() * kRadToDeg;
            }
            const bool ok_fast_turn = (!have_prev || rot_deg < 60.0) && opt.inliers >= 12 && opt.rmse_px < 2.2;
            const bool ok_low_tex = (!have_prev || rot_deg < 28.0) && opt.inliers >= 8 && opt.rmse_px < 1.50;
            if (opt.inliers < 14 && !ok_fast_turn && !ok_low_tex)
                continue;
            if (opt.inliers > best_inliers || (opt.inliers == best_inliers && opt.rmse_px < best_rmse)) {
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

    bool SlamEngine::trackLocalMap(FrameData& frame, const std::optional<RotationPrior>& rot_prior,
                                   TrackingMetrics& metrics,
                                   const std::optional<PositionPrior>& pos_prior,
                                   const bool wide_gps_search) {
        const auto t_search = Clock::now();
        std::vector<LocalMapCandidate> candidates;
        std::unordered_map<uint32_t, Eigen::Vector3d> matched_lm_pos;
        std::unordered_set<uint32_t> already_matched;

        for (const uint32_t lm_id : frame.landmark_ids) {
            if (lm_id != 0)
                already_matched.insert(lm_id);
        }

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
            const size_t top_direct = std::min<size_t>(16, ranked_kfs.size());
            for (size_t i = 0; i < top_direct; ++i)
                local_kfs.insert(ranked_kfs[i].first);

            // Expand 1-hop covisible neighbors up to 26 total local keyframes.
            for (size_t i = 0; i < std::min<size_t>(8, top_direct) && local_kfs.size() < 26; ++i) {
                if (const auto kf = map_.getKeyframe(ranked_kfs[i].first)) {
                    for (const auto& [nb_id, w] : kf->ordered_covisibles) {
                        local_kfs.insert(nb_id);
                        if (local_kfs.size() >= 26)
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
            if (live_gps_anchor_.valid && frame.motion.position_enu) {
                const Eigen::Vector3d frame_enu = *frame.motion.position_enu;
                const Eigen::Vector3d frame_z = frame.pose_cw.R.row(2).transpose();
                std::vector<std::pair<double, uint32_t>> gps_kfs;
                gps_kfs.reserve(map_.keyframe_order.size());
                for (const uint32_t id : map_.keyframe_order) {
                    if (local_kfs.contains(id))
                        continue;
                    const auto kf = map_.getKeyframe(id);
                    if (!kf || kf->erased || !kf->motion.position_enu)
                        continue;
                    const double dist_m = (*kf->motion.position_enu - frame_enu).norm();
                    if (dist_m > 45.0)
                        continue;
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
                    gps_kfs.emplace_back(dist_m, id);
                }
                const size_t max_gps_kfs = wide_gps_search ? 16 : 10;
                if (gps_kfs.size() > max_gps_kfs) {
                    std::nth_element(gps_kfs.begin(), gps_kfs.begin() + std::ptrdiff_t(max_gps_kfs), gps_kfs.end());
                    gps_kfs.resize(max_gps_kfs);
                }
                for (const auto& [d, id] : gps_kfs)
                    local_kfs.insert(id);
            }

            std::unordered_set<uint32_t> seen_lm = already_matched;
            candidates.reserve(2500);
            for (const uint32_t kf_id : local_kfs) {
                const auto kf = map_.getKeyframe(kf_id);
                if (!kf)
                    continue;
                for (const uint32_t lm_id : kf->landmark_ids) {
                    if (lm_id == 0 || !seen_lm.insert(lm_id).second)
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
        const bool thin_support = already_matched.size() < 35;
        const double search_radius = wide_gps_search ? (camera_.isFisheye() ? 32.0 : 26.0)
                                     : thin_support  ? (camera_.isFisheye() ? 18.0 : 14.0)
                                                     : (camera_.isFisheye() ? 14.0 : 11.0);
        // Keep strict descriptor quality when expanding a thin-support pose so repetitive
        // low-texture corners cannot corrupt an accurate 9-15 inlier PnP estimate.
        const int32_t min_match_dot = kStrictMatchDot;
        const double ratio_thresh = 0.80;
        std::unordered_map<uint32_t, std::pair<uint32_t, int32_t>> new_matches; // obs_idx -> (lm_id, dot)
        std::vector<uint32_t> visible_lms;
        visible_lms.reserve(candidates.size() / 2);

        const unsigned s_begin = camera_.isRig() ? 0u : unsigned(frame.mono_camera_index);
        const unsigned s_end = camera_.isRig() ? camera_.sensorCount() : s_begin + 1u;
        for (const auto& cand : candidates) {
            const Eigen::Vector3d p_rig = frame.pose_cw * cand.pos;
            bool projected_any = false;
            for (unsigned s = s_begin; s < s_end; ++s) {
                if (!camera_.usesSensor(s))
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
                    frame, camera_.isRig() ? s : 0u, uv, search_radius, cand.desc.data(), min_match_dot, ratio_thresh, true, &dot);
                if (idx >= 0) {
                    auto it = new_matches.find(uint32_t(idx));
                    if (it == new_matches.end() || dot > it->second.second)
                        new_matches[uint32_t(idx)] = {cand.id, dot};
                }
            }
            if (projected_any)
                visible_lms.push_back(cand.id);
        }

        // Attach new matches with strict 1-to-1 landmark uniqueness.
        std::unordered_map<uint32_t, std::pair<uint32_t, int32_t>> lm_best;
        for (const auto& [obs_idx, lm_dot] : new_matches) {
            auto it = lm_best.find(lm_dot.first);
            if (it == lm_best.end() || lm_dot.second > it->second.second)
                lm_best[lm_dot.first] = {obs_idx, lm_dot.second};
        }
        for (const auto& [lm_id, obs_dot] : lm_best) {
            frame.landmark_ids[obs_dot.first] = lm_id;
        }
        // Build position map for newly added landmarks too.
        std::unordered_map<uint32_t, Eigen::Vector3d> cand_pos;
        cand_pos.reserve(new_matches.size() + matched_lm_pos.size());
        for (const auto& [id, p] : matched_lm_pos)
            cand_pos[id] = p;
        for (const auto& c : candidates) {
            if (already_matched.empty() || !cand_pos.contains(c.id))
                cand_pos[c.id] = c.pos;
        }

        std::vector<PoseOnlyObs> pose_obs;
        std::vector<uint32_t> obs_indices;
        pose_obs.reserve(frame.observations.size() / 4);
        obs_indices.reserve(frame.observations.size() / 4);

        for (size_t i = 0; i < frame.landmark_ids.size(); ++i) {
            const uint32_t lm_id = frame.landmark_ids[i];
            if (lm_id == 0)
                continue;
            const auto it = cand_pos.find(lm_id);
            if (it == cand_pos.end()) {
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

        // Update landmark observability counters under brief lock.
        {
            std::lock_guard lock(map_.mutex);
            for (const uint32_t id : visible_lms)
                if (auto lm = map_.getLandmark(id))
                    ++lm->visible_count;
            for (const uint32_t id : found_lms)
                if (auto lm = map_.getLandmark(id))
                    ++lm->found_count;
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

        frame.pose_cw = opt.pose_cw;
        frame.pose_valid = true;
        metrics.inliers = opt.inliers;
        metrics.rmse_px = opt.rmse_px;
        return true;
    }

    bool SlamEngine::stepIsPlausible(const SE3& pose_cw, const SE3& predicted_cw, const bool imu_rot) const {
        if (recent_steps_.size() < 8 || !(prev_median_depth_ > 0.0))
            return true;
        std::vector<double> s(recent_steps_.begin(), recent_steps_.end());
        const size_t k = (s.size() * 9) / 10;
        std::nth_element(s.begin(), s.begin() + static_cast<std::ptrdiff_t>(k), s.end());
        const double max_dev = std::max(4.5 * s[k], 0.06 * prev_median_depth_);
        const double dev = (pose_cw.center() - predicted_cw.center()).norm();
        const double rot = Eigen::AngleAxisd(pose_cw.R * predicted_cw.R.transpose()).angle() * kRadToDeg;
        if (!std::isfinite(dev) || !std::isfinite(rot) || dev > max_dev || rot > (imu_rot ? 15.0 : 75.0))
            return false;
        if (has_prev_frame_ && has_velocity_) {
            const Eigen::Vector3d step = pose_cw.center() - prev_frame_.pose_cw.center();
            const Eigen::Vector3d pred_step = predicted_cw.center() - prev_frame_.pose_cw.center();
            const double sn = step.norm();
            const double pn = pred_step.norm();
            if (pn > 1.5 * s[k] && sn > 1.5 * s[k] && step.dot(pred_step) < -0.5 * sn * pn)
                return false;
        }
        return true;
    }

    bool SlamEngine::relocalize(FrameData& frame, TrackingMetrics& metrics, bool* matched_recent) {
        // Vocabulary-free PlaceDatabase top-K query (strictly sorted & capped at K=6 -> ZERO stalls!).
        const auto query_sig = map_.place_db.computeSignature(frame.descriptors, frame.observations.size());
        std::vector<PlaceDatabase::Candidate> cands;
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
            const size_t query_k = clip_reloc_active_ ? 16 : 6;
            const float query_min_score = clip_reloc_active_ ? 0.08f : 0.14f;
            cands = map_.place_db.query(query_sig, query_k, query_min_score);
            std::unordered_set<uint32_t> cand_ids;
            std::unordered_set<uint32_t> recent_ids;
            std::vector<uint32_t> ordered_cand_ids;
            ordered_cand_ids.reserve(cands.size() + 5);
            if (!clip_reloc_active_) {
                for (auto it = map_.keyframe_order.rbegin();
                     it != map_.keyframe_order.rend() && recent_ids.size() < 5; ++it) {
                    if (const auto rkf = map_.getKeyframe(*it); rkf && rkf->clip_id == frame.clip_id)
                        recent_ids.insert(*it);
                }
            }
            for (const auto& c : cands) {
                if (cand_ids.insert(c.keyframe_id).second)
                    ordered_cand_ids.push_back(c.keyframe_id);
            }
            // Always also check the 5 most recent same-clip keyframes for fast local recovery across tight hallways.
            if (!clip_reloc_active_) {
                for (auto it = map_.keyframe_order.rbegin();
                     it != map_.keyframe_order.rend() && ordered_cand_ids.size() < cands.size() + 5; ++it) {
                    if (const auto rkf = map_.getKeyframe(*it);
                        rkf && rkf->clip_id == frame.clip_id && cand_ids.insert(*it).second)
                        ordered_cand_ids.push_back(*it);
                }
            }
            cand_data.reserve(ordered_cand_ids.size() + (clip_reloc_active_ ? 4 : 1));
            for (const uint32_t cid : ordered_cand_ids) {
                const auto kf = map_.getKeyframe(cid);
                if (!kf)
                    continue;
                CandData cd;
                cd.kf_id = kf->id;
                cd.is_recent = recent_ids.contains(kf->id);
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
            const auto pnp = solvePnpRansac(camera_, pnp_obs, 3.5, 220, 0x52454CULL ^ frame.frame_id ^ cd.kf_id);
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
                    spread_ok = std_sum >= 120.0;
                }
            }
            const bool accepted = cd.is_recent
                                      ? ((opt.inliers >= 15 && opt.rmse_px < 2.1) ||
                                         (low_texture_frame && opt.inliers >= 10 && opt.rmse_px < 1.65))
                                      : (spread_ok &&
                                         (clip_reloc_active_
                                              ? ((opt.inliers >= 16 && opt.rmse_px < 2.2) ||
                                                 (low_texture_frame && opt.inliers >= 12 && opt.rmse_px < 1.85))
                                              : (opt.inliers >= 20 && opt.rmse_px < 1.9)));
            if (accepted) {
                std::fill(frame.landmark_ids.begin(), frame.landmark_ids.end(), 0);
                for (size_t i = 0; i < pose_obs.size(); ++i) {
                    if (!pose_obs[i].outlier)
                        frame.landmark_ids[pnp_obs[i].obs_index] = match_lm_ids[i];
                }
                frame.pose_cw = opt.pose_cw;
                frame.pose_valid = true;
                last_tracked_ref_kf_ = cd.kf_id;
                if (matched_recent)
                    *matched_recent = cd.is_recent;
                metrics.inliers = opt.inliers;
                metrics.rmse_px = opt.rmse_px;
                return true;
            }
        }
        return false;
    }

    bool SlamEngine::shouldInsertKeyframe(const FrameData& frame, const size_t inliers) const {
        if (frames_since_kf_ == 0 || reloc_probation_ > 0)
            return false;
        // Avoid overwhelming mapper queue on normal high-support KFs, but NEVER block doorway/low-support KFs!
        if (!config_.deterministic_ordered_mapping && inliers >= 65) {
            std::lock_guard lock(const_cast<std::mutex&>(map_queue_mutex_));
            if (map_queue_.size() >= 3)
                return false;
        }
        if (frames_since_kf_ < 3 && inliers >= 50)
            return false;

        SE3 last_kf_pose;
        size_t ref_landmarks = 0;
        double median_depth = 1.0;
        {
            std::lock_guard lock(map_.mutex);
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
        if (frames_since_kf_ < 3) {
            if (inliers < 35 && (trans > 0.012 * median_depth || rot_deg > 8.0))
                return true;
            return inliers < 50 && (trans > 0.025 * median_depth || rot_deg > 15.0);
        }

        // On low-fps / subsampled sequences, thin support, or rapid turns, admit a keyframe
        // as soon as real geometric motion occurs instead of flooding zero-motion KFs.
        if (frames_since_kf_ < 9) {
            if (inliers < 40 && (trans > 0.015 * median_depth || rot_deg > 7.0))
                return true;
            if (inliers < 55 && frames_since_kf_ >= 5 && (trans > 0.03 * median_depth || rot_deg > 10.0))
                return true;
            const bool rapid_turn = rot_deg > 18.0;
            const bool rapid_shift = trans > 0.16 * median_depth;
            const bool rapid_drop = ref_landmarks > 0 && inliers < size_t(0.45 * double(ref_landmarks));
            return rapid_turn || rapid_shift || rapid_drop;
        }

        const bool low_overlap = ref_landmarks > 0 && inliers < size_t(0.55 * double(ref_landmarks));
        const bool moved_enough = trans > 0.16 * median_depth;
        const bool rotated_enough = rot_deg > 18.0 && (trans > 0.02 * median_depth || dt >= 0.45);
        const bool time_coverage = dt >= 1.25 && (trans > 0.04 * median_depth || rot_deg > 10.0);
        const bool low_count = inliers < 75 && trans > 0.025 * median_depth;

        return low_overlap || moved_enough || rotated_enough || time_coverage || low_count;
    }

    void SlamEngine::insertKeyframe(FrameData& frame) {
        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = frame.frame_id;
        kf->clip_id = frame.clip_id;
        kf->mono_camera_index = frame.mono_camera_index;
        kf->timestamp = frame.timestamp;
        kf->source_local_timestamp = frame.source_local_timestamp;
        kf->source_pts = frame.source_pts;
        kf->source_video_path = frame.source_video_path;
        kf->source_image_path = frame.source_image_path;
        kf->source_mask_path = frame.source_mask_path;
        kf->display_rotation = frame.display_rotation;
        kf->source_image_width = frame.source_image_width;
        kf->source_image_height = frame.source_image_height;
        kf->pose_cw = frame.pose_cw;
        kf->observations = frame.observations;
        kf->descriptors = frame.descriptors;
        kf->grids = frame.grids;
        kf->landmark_ids.assign(kf->observations.size(), 0);
        kf->motion = frame.motion;
        kf->place_sig = map_.place_db.computeSignature(kf->descriptors, kf->observations.size());

        uint32_t new_kf_id = 0;
        {
            std::lock_guard lock(map_.mutex);
            auto added = map_.addKeyframe(kf);
            new_kf_id = added->id;
            for (size_t i = 0; i < frame.landmark_ids.size(); ++i) {
                const uint32_t lm_id = frame.landmark_ids[i];
                if (lm_id != 0)
                    map_.addObservation(new_kf_id, uint32_t(i), lm_id);
            }
            // Also triangulate cross-lens stereo pairs on calibrated dual-fisheye rigs!
            if (camera_.isRig()) {
                for (size_t i = 0; i < added->observations.size(); ++i) {
                    if (added->landmark_ids[i] != 0)
                        continue;
                    const int32_t partner = added->observations[i].stereo_partner;
                    if (partner < 0 || size_t(partner) >= added->observations.size())
                        continue;
                    if (added->landmark_ids[partner] != 0)
                        continue;
                    const auto& o1 = added->observations[i];
                    const auto& o2 = added->observations[partner];
                    const auto tri = triangulateRigObservations(
                        added->pose_cw, o1.rig_origin, o1.rig_dir,
                        added->pose_cw, o2.rig_origin, o2.rig_dir);
                    const double pair_baseline = (o1.rig_origin - o2.rig_origin).norm();
                    const double max_stereo_depth = 80.0 * std::max(1e-4, pair_baseline);
                    if (!tri.valid || tri.depth1 > max_stereo_depth || tri.depth2 > max_stereo_depth)
                        continue;
                    const double parallax_deg = std::acos(std::clamp(tri.cos_parallax, -1.0, 1.0)) * kRadToDeg;
                    if (parallax_deg < 1.2)
                        continue;
                    Eigen::Vector2d uv1, uv2;
                    if (!camera_.projectRig(o1.sensor, added->pose_cw * tri.position, uv1, true) ||
                        !camera_.projectRig(o2.sensor, added->pose_cw * tri.position, uv2, true))
                        continue;
                    if ((uv1 - o1.pixel).squaredNorm() > 6.25 || (uv2 - o2.pixel).squaredNorm() > 6.25)
                        continue;
                    auto lm = map_.createLandmark(tri.position, new_kf_id, o1.color);
                    map_.addObservation(new_kf_id, uint32_t(i), lm->id);
                    map_.addObservation(new_kf_id, uint32_t(partner), lm->id);
                    map_.updateLandmarkGeometry(*lm);
                    frame.landmark_ids[i] = lm->id;
                    frame.landmark_ids[partner] = lm->id;
                }
            }
            map_.updateCovisibility(new_kf_id);
            // Update the trajectory record just pushed for this frame to reference its own KF.
            if (!map_.trajectory.empty() && map_.trajectory.back().frame_id == frame.frame_id) {
                map_.trajectory.back().ref_kf_id = new_kf_id;
                map_.trajectory.back().rel_pose_from_ref = SE3{};
            }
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
            processKeyframeMapping(new_kf_id);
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
            // When tracking support is thin or rotating rapidly (doorway entry, fast turn, or subsampled
            // sequence), triangulate new landmarks synchronously (~5-12ms on GPU) so the very next frame tracks them.
            if (new_kf_id > 10 && (frame_inliers < 90 || rot_from_prev_deg > 18.0)) {
                triangulateWithNeighbors(new_kf_id);
                std::lock_guard lock(map_.mutex);
                if (const auto mapped_kf = map_.getKeyframe(new_kf_id))
                    frame.landmark_ids = mapped_kf->landmark_ids;
            }
            {
                std::stop_callback wake_on_stop(stop_, [&] {
                    std::lock_guard lock(map_queue_mutex_);
                    map_queue_cv_.notify_all();
                });
                std::unique_lock lock(map_queue_mutex_);
                // Bounded backpressure prevents high-motion offline streams from outrunning Local BA.
                map_queue_cv_.wait(lock, [&] {
                    return mapper_stop_ || stop_.stop_requested() || map_queue_.size() < 4;
                });
                if (bridge_to_run.pre_kf_id != 0)
                    pending_mapped_bridges_[new_kf_id] = bridge_to_run;
                map_queue_.push_back(new_kf_id);
            }
            map_queue_cv_.notify_all();
            // Bootstrap the first 10 keyframes synchronously (~5 ms each) so early triangulation
            // and Local BA finish before subsequent frames track and before IMU qualification runs.
            if (new_kf_id <= 10) {
                std::stop_callback wake_on_stop(stop_, [&] {
                    std::lock_guard lock(map_queue_mutex_);
                    map_queue_cv_.notify_all();
                });
                {
                    std::unique_lock lock(map_queue_mutex_);
                    map_queue_cv_.wait(lock, [&] {
                        return mapper_stop_ || stop_.stop_requested() || (map_queue_.empty() && !mapper_busy_);
                    });
                }
                std::lock_guard lock(map_.mutex);
                if (const auto mapped_kf = map_.getKeyframe(new_kf_id)) {
                    frame.pose_cw = mapped_kf->pose_cw;
                    frame.landmark_ids = mapped_kf->landmark_ids;
                }
            }
        }
    }

    void SlamEngine::mappingLoop() {
        for (;;) {
            uint32_t kf_id = 0;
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
                kf_id = map_queue_.front();
                map_queue_.pop_front();
                mapper_busy_ = true;
            }

            if (!stop_.stop_requested()) {
                processKeyframeMapping(kf_id);
                RelocBridgeJob mapped_bridge;
                {
                    std::lock_guard lock(map_queue_mutex_);
                    if (auto it = pending_mapped_bridges_.find(kf_id); it != pending_mapped_bridges_.end()) {
                        mapped_bridge = it->second;
                        pending_mapped_bridges_.erase(it);
                    }
                }
                if (config_.enable_loop_closure && !stop_.stop_requested()) {
                    {
                        std::lock_guard lock(loop_queue_mutex_);
                        if (mapped_bridge.pre_kf_id != 0)
                            reloc_bridge_queue_.push_back(mapped_bridge);
                        loop_queue_.push_back(kf_id);
                    }
                    loop_queue_cv_.notify_all();
                }
            }
        }
        std::lock_guard lock(map_queue_mutex_);
        mapper_busy_ = false;
        mapper_paused_ = true;
        map_queue_cv_.notify_all();
    }

    void SlamEngine::processKeyframeMapping(const uint32_t kf_id) {
        triangulateWithNeighbors(kf_id);
        fuseWithNeighbors(kf_id);

        // Shed Local BA only if mapping queue has >= 3 waiting keyframes!
        size_t queued = 0;
        if (!config_.deterministic_ordered_mapping) {
            std::lock_guard lock(map_queue_mutex_);
            queued = map_queue_.size();
        }
        if (queued < 3) {
            runLocalBA(kf_id);
        }
        cullLandmarksAndKeyframes(kf_id);
        if (queued < 2) {
            runLiveGpsGlobalBA();
        }
    }

    void SlamEngine::triangulateWithNeighbors(const uint32_t kf_id) {
        struct KfSnap {
            uint32_t id = 0;
            SE3 pose_cw;
            std::vector<Observation> obs;
            std::vector<uint8_t> descs;
            std::vector<uint32_t> lm_ids;
        };
        KfSnap cur;
        std::vector<KfSnap> neighbors;

        {
            std::lock_guard lock(map_.mutex);
            const auto kf = map_.getKeyframe(kf_id);
            if (!kf)
                return;
            cur = {kf->id, kf->pose_cw, kf->observations, kf->descriptors, kf->landmark_ids};
            auto nb_ids = kf->topCovisibles(6);
            // Also include immediate previous KF and multi-stride recent temporal KFs (up to 12 KFs back)
            // so rapid turns have BOTH immediate overlap and wide enough baseline to triangulate new walls!
            if (kf->spanning_parent != 0 &&
                std::find(nb_ids.begin(), nb_ids.end(), kf->spanning_parent) == nb_ids.end()) {
                nb_ids.push_back(kf->spanning_parent);
            }
            constexpr std::array<size_t, 6> kTemporalStrides = {1, 2, 3, 5, 8, 12};
            const size_t total_kfs = map_.keyframe_order.size();
            size_t cur_pos = total_kfs;
            for (size_t i = total_kfs; i > 0; --i) {
                if (map_.keyframe_order[i - 1] == kf_id) {
                    cur_pos = i - 1;
                    break;
                }
            }
            if (cur_pos < total_kfs) {
                for (const size_t stride : kTemporalStrides) {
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
            return;

        // Gather unmatched observations of `cur` and each neighbor -> ONE batched GPU call!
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
        size_t cur_mapped = 0;
        for (const uint32_t lm_id : cur.lm_ids)
            if (lm_id != 0)
                ++cur_mapped;
        const bool thin_kf = cur_mapped < 65 || cur.obs.size() < 450;
        const size_t min_unmatched = thin_kf ? 4 : 10;
        if (cur_unmatched.size() < min_unmatched)
            return;

        std::vector<std::vector<uint32_t>> nb_unmatched(neighbors.size());
        std::vector<std::vector<uint8_t>> nb_descs(neighbors.size());
        std::vector<DescriptorBatchItem> items;
        std::vector<DescriptorBatchPair> pairs;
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
        }
        if (pairs.empty())
            return;

        SiftMatchConfig cfg;
        cfg.max_ratio = thin_kf ? 0.82f : 0.78f;
        cfg.max_distance = thin_kf ? 0.72f : 0.65f;
        cfg.cross_check = true;
        cfg.min_num_matches = thin_kf ? 4 : 6;
        const auto batch = matchSiftGpuBatch(items, pairs, cfg);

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

        size_t pair_cursor = 0;
        for (size_t n = 0; n < neighbors.size(); ++n) {
            if (nb_unmatched[n].size() < min_unmatched)
                continue;
            const auto& nb = neighbors[n];
            const double baseline = (cur.pose_cw.center() - nb.pose_cw.center()).norm();
            if (baseline < 1e-4)
                continue;
            const auto& matches = batch[pair_cursor++];
            for (const auto& [ci_sub, ni_sub] : matches) {
                const uint32_t ci = cur_unmatched[ci_sub];
                const uint32_t ni = nb_unmatched[n][ni_sub];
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
                if (ang_sigma / std::max(1e-6, parallax_rad) > 0.18)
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
                // Tighter reprojection gate for low-parallax far points.
                if (parallax_deg < 1.5 && (err1_sq > 2.0 || err2_sq > 2.0))
                    continue;
                // Scale consistency check across octaves.
                const double depth_ratio = tri.depth1 / std::max(1e-6, tri.depth2);
                const double scale_ratio = double(o2.sigma_px) / std::max(0.25, double(o1.sigma_px));
                if (depth_ratio > 2.5 * scale_ratio || depth_ratio < 0.4 * scale_ratio)
                    continue;

                best_by_cur[ci] = {parallax_deg, NewTriangulated{ci, nb.id, ni, tri.position, o1.color, o1.sigma_px, o2.sigma_px}};
            }
        }

        if (best_by_cur.empty())
            return;
        std::vector<NewTriangulated> created;
        created.reserve(best_by_cur.size());
        for (auto& [_, best_entry] : best_by_cur)
            created.push_back(std::move(best_entry.second));

        std::lock_guard lock(map_.mutex);
        const auto kf = map_.getKeyframe(kf_id);
        if (!kf)
            return;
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
    }

    void SlamEngine::fuseWithNeighbors(const uint32_t kf_id) {
        std::lock_guard lock(map_.mutex);
        const auto kf = map_.getKeyframe(kf_id);
        if (!kf)
            return;
        const auto nb_ids = kf->topCovisibles(8);
        if (nb_ids.empty())
            return;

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
                for (const auto& [okf, oidx] : lm->observations) {
                    if (okf == dst_kf->id) {
                        already = true;
                        break;
                    }
                }
                if (already)
                    continue;

                const Eigen::Vector3d p_rig = dst_kf->pose_cw * lm->position;
                const unsigned s_begin = camera_.isRig() ? 0u : unsigned(dst_kf->mono_camera_index);
                const unsigned s_end = camera_.isRig() ? camera_.sensorCount() : s_begin + 1u;
                for (unsigned s = s_begin; s < s_end; ++s) {
                    if (!camera_.usesSensor(s))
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

    void SlamEngine::runLocalBA(const uint32_t kf_id) {
        std::vector<BaPose> ba_poses;
        std::vector<BaPoint> ba_points;
        std::vector<BaEdge> ba_edges;
        std::vector<BaRelRotPrior> rot_priors;
        std::vector<BaPosPrior> pos_priors;
        std::vector<BaAbsRotPrior> abs_rot_priors;

        {
            std::lock_guard lock(map_.mutex);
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
            const auto nb_ids = center_kf->topCovisibles(config_.max_local_ba_keyframes - 1);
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
                    ba_edges.push_back({pidx, int(xi), obs_idx, obs.sensor, obs.pixel, iv, false});
                }
            }

            // Anchor scale gauge during early local BAs when scale is not yet constrained by
            // a calibrated multi-sensor rig baseline (monocular always needs 2 fixed poses when
            // KF #1 is the sole anchor; calibrated rigs unlock scale once both lenses observe).
            double max_rig_baseline = 0.0;
            for (unsigned s = 0; s < camera_.sensorCount(); ++s) {
                if (camera_.usesSensor(s))
                    max_rig_baseline = std::max(max_rig_baseline, camera_.sensorOriginInRig(s).norm());
            }
            bool rig_scale_observable = false;
            if (camera_.isRig() && max_rig_baseline > 1e-4 && ba_poses.size() >= 4) {
                std::array<size_t, 2> sensor_obs{0, 0};
                for (const auto& e : ba_edges) {
                    if (e.sensor < 2)
                        ++sensor_obs[e.sensor];
                }
                rig_scale_observable = (sensor_obs[0] >= 25 && sensor_obs[1] >= 25);
            }
            if (!rig_scale_observable && ba_poses.size() >= 3) {
                size_t fixed_count = 0;
                for (const auto& bp : ba_poses)
                    if (bp.fixed)
                        ++fixed_count;
                if (fixed_count < 2) {
                    int second_idx = -1;
                    uint32_t second_id = UINT32_MAX;
                    for (size_t i = 0; i < ba_poses.size(); ++i) {
                        if (!ba_poses[i].fixed && ba_poses[i].kf_id < second_id) {
                            second_id = ba_poses[i].kf_id;
                            second_idx = int(i);
                        }
                    }
                    if (second_idx >= 0)
                        ba_poses[second_idx].fixed = true;
                }
            }

            // Add qualified IMU relative rotation priors between consecutive local keyframes.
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
                const auto interval = integrateRelativeRotation(ka->motion, kb->motion);
                if (!interval)
                    continue;
                const int ia = kf_to_idx.at(ka->id);
                const int ib = kf_to_idx.at(kb->id);
                if (ba_poses[ia].fixed && ba_poses[ib].fixed)
                    continue;
                const double sigma = std::max(0.004, interval->sigma_rad);
                rot_priors.push_back({ia, ib, interval->current_from_previous, 1.0 / (sigma * sigma)});
            }

            // Soft live GPS ENU position priors and global gimbal attitude priors prevent
            // monocular scale and yaw drift across multi-orbit flights during live tracking.
            std::vector<std::shared_ptr<Keyframe>> all_kfs;
            all_kfs.reserve(map_.keyframe_order.size());
            for (const uint32_t id : map_.keyframe_order) {
                if (auto k = map_.getKeyframe(id); k && !k->erased)
                    all_kfs.push_back(std::move(k));
            }
            const GpsSim3Fit gps_fit = fitGpsSim3(all_kfs);
            if (gps_fit.valid && gps_fit.span_m >= 8.0 && gps_fit.median_err_m < 4.5) {
                live_gps_anchor_ = {true, gps_fit.scale, gps_fit.R_map_from_enu, gps_fit.t_map,
                                    gps_fit.median_err_m, gps_fit.span_m};
            }
            if (live_gps_anchor_.valid) {
                constexpr double kLiveGpsSigmaM = 1.8;
                const double sigma_map = live_gps_anchor_.scale * kLiveGpsSigmaM;
                const double inv_var = 1.0 / std::max(1e-8, sigma_map * sigma_map);
                for (size_t i = 0; i < ba_poses.size(); ++i) {
                    if (ba_poses[i].fixed)
                        continue;
                    if (auto k = map_.getKeyframe(ba_poses[i].kf_id); k && k->motion.position_enu) {
                        pos_priors.push_back(
                            {int(i), live_gps_anchor_.mapCenter(*k->motion.position_enu), inv_var, 2.5});
                    }
                }
            }
            const GimbalWorldFit gimbal_fit = fitGimbalWorldRotation(all_kfs);
            if (gimbal_fit.valid && gimbal_fit.median_err_deg < 8.0) {
                live_gimbal_anchor_ = {true, gimbal_fit.R_map_from_enu, gimbal_fit.median_err_deg};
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
        }

        BaOptions opts;
        opts.max_iterations = 8;
        opts.second_pass_iterations = 4;
        opts.huber_delta_px = 2.447;
        opts.outlier_chi2 = 5.991;
        const auto stats = optimizeBundleAdjustment(
            camera_, ba_poses, ba_points, ba_edges, rot_priors, opts, stop_, nullptr, pos_priors, abs_rot_priors);
        if (!stats.applied)
            return;

        local_ba_runs_.fetch_add(1, std::memory_order_relaxed);

        // Commit optimized poses, points, and outlier pruning under lock.
        std::lock_guard lock(map_.mutex);
        for (const auto& bp : ba_poses) {
            if (bp.fixed)
                continue;
            if (auto kf = map_.getKeyframe(bp.kf_id)) {
                kf->pose_cw = bp.pose_cw;
                map_.dirty_keyframes.insert(kf->id);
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
        map_.bumpGeometryVersion();
    }

    void SlamEngine::runLiveGpsGlobalBA() {
        std::vector<std::shared_ptr<Keyframe>> ordered_kfs;
        std::vector<BaPose> ba_poses;
        std::vector<BaPoint> ba_points;
        std::vector<BaEdge> ba_edges;
        std::vector<BaRelRotPrior> rot_priors;
        std::vector<BaPosPrior> pos_priors;
        std::vector<BaAbsRotPrior> abs_rot_priors;
        GpsSim3Fit gps_fit;
        GimbalWorldFit gimbal_fit;

        {
            std::lock_guard lock(map_.mutex);
            const size_t n_kfs = map_.numKeyframes();
            if (n_kfs < 20 || n_kfs < last_live_gps_ba_kfs_ + 35)
                return;
            ordered_kfs.reserve(n_kfs);
            for (const uint32_t id : map_.keyframe_order) {
                if (auto kf = map_.getKeyframe(id); kf && !kf->erased)
                    ordered_kfs.push_back(std::move(kf));
            }
            gps_fit = fitGpsSim3(ordered_kfs);
            if (gps_fit.valid && gps_fit.span_m >= 8.0 && gps_fit.median_err_m < 4.5) {
                live_gps_anchor_ = {true, gps_fit.scale, gps_fit.R_map_from_enu, gps_fit.t_map,
                                    gps_fit.median_err_m, gps_fit.span_m};
            }
            if (!live_gps_anchor_.valid)
                return;
            const CachedGpsAnchor active_gps = live_gps_anchor_;
            last_live_gps_ba_kfs_ = ordered_kfs.size();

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

            const double sigma_map = active_gps.scale * 1.5;
            const double pos_iv = 1.0 / std::max(1e-8, sigma_map * sigma_map);
            pos_priors.reserve(ordered_kfs.size());
            for (size_t i = 0; i < ordered_kfs.size(); ++i) {
                if (ordered_kfs[i]->motion.position_enu) {
                    pos_priors.push_back(
                        {int(i), active_gps.mapCenter(*ordered_kfs[i]->motion.position_enu), pos_iv, 2.5});
                }
            }

            gimbal_fit = fitGimbalWorldRotation(ordered_kfs);
            if (gimbal_fit.valid && gimbal_fit.median_err_deg < 8.0) {
                live_gimbal_anchor_ = {true, gimbal_fit.R_map_from_enu, gimbal_fit.median_err_deg};
            }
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

        BaOptions opts;
        opts.max_iterations = 8;
        opts.second_pass_iterations = 2;
        opts.huber_delta_px = 2.447;
        opts.outlier_chi2 = 5.991;
        opts.budget_seconds = 1.2;
        opts.reject_outliers = true;
        opts.optimize_mono_intrinsics = false;

        const auto stats = optimizeBundleAdjustment(
            camera_, ba_poses, ba_points, ba_edges, rot_priors, opts, stop_, nullptr, pos_priors, abs_rot_priors);
        if (!stats.applied)
            return;

        LOG_INFO("Live GPS Global BA: {} KFs, {} pts, {} GPS priors (med={:.2f}m, s={:.4f}), {} gimbal priors, {} iters",
                 ba_poses.size(), ba_points.size(), pos_priors.size(), gps_fit.median_err_m, gps_fit.scale,
                 abs_rot_priors.size(), stats.iterations);

        std::lock_guard lock(map_.mutex);
        for (const auto& bp : ba_poses) {
            if (bp.fixed)
                continue;
            if (auto kf = map_.getKeyframe(bp.kf_id)) {
                kf->pose_cw = bp.pose_cw;
                map_.dirty_keyframes.insert(kf->id);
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
        ++map_.warp_epoch;
        map_.bumpGeometryVersion();
    }

    void SlamEngine::runEarlyMonoIntrinsicsCalibration() {
        if (early_mono_calibrated_ || camera_.isRig() || camera_.monoCameraCount() != 1 || camera_.isFisheye())
            return;
        const bool auto_pinhole =
            camera_.monoCalibration().source.find("Automatic pinhole") != std::string::npos;
        pauseMapper();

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
            gps_fit = fitGpsSim3(ordered_kfs);
            if (gps_fit.valid && gps_fit.span_m >= 15.0) {
                live_gps_anchor_ = {true, gps_fit.scale, gps_fit.R_map_from_enu, gps_fit.t_map,
                                    gps_fit.median_err_m, gps_fit.span_m};
            }
            const bool use_gps = live_gps_anchor_.valid;
            if (ordered_kfs.size() < 25 || (!use_gps && !auto_pinhole)) {
                resumeMapper();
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
                if (max_rot_deg < 18.0) {
                    resumeMapper();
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
                const double sigma_map = live_gps_anchor_.scale * 1.2;
                const double pos_iv = 1.0 / std::max(1e-8, sigma_map * sigma_map);
                for (size_t i = 0; i < ordered_kfs.size(); ++i) {
                    if (ordered_kfs[i]->motion.position_enu) {
                        pos_priors.push_back(
                            {int(i), live_gps_anchor_.mapCenter(*ordered_kfs[i]->motion.position_enu), pos_iv, 2.5});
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

        if (ba_poses.size() >= 25 && ba_points.size() >= 250) {
            BaOptions opts;
            opts.max_iterations = 35;
            opts.second_pass_iterations = 10;
            opts.huber_delta_px = 2.447;
            opts.outlier_chi2 = 5.991;
            opts.budget_seconds = 2.5;
            opts.reject_outliers = true;
            opts.optimize_mono_intrinsics = true;
            opts.optimize_principal_point = false;

            CameraModel refined_cam = camera_;
            BaStats stats = optimizeBundleAdjustment(
                camera_, ba_poses, ba_points, ba_edges, rot_priors, opts, stop_,
                &refined_cam, pos_priors, abs_rot_priors, dist_priors);
            const auto& c0 = camera_.monoCalibration();
            const auto& c1 = refined_cam.monoCalibration();
            const double f0 = std::max(50.0, 0.5 * (c0.fx + c0.fy));
            const bool cam_sane = std::isfinite(c1.fx) && c1.fx >= 0.25 * f0 && c1.fx <= 2.8 * f0 &&
                                  stats.final_cost <= stats.initial_cost;
            if (stats.applied && cam_sane) {
                // Normalize scale around KF 0 to preserve pre-calibration median consecutive KF baseline
                // (so the post-calibration map stays aligned with the existing trajectory scale).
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
                early_mono_calibrated_ = true;
                LOG_INFO("Early mono intrinsics lock ({} KFs, {} iters, {}): f {:.1f}->{:.1f}, c ({:.1f},{:.1f})->({:.1f},{:.1f}), k1={:.4f} k2={:.4f}",
                         ba_poses.size(), stats.iterations, pos_priors.size() >= 10 ? "gps" : "visual",
                         c0.fx, c1.fx, c0.cx, c0.cy, c1.cx, c1.cy, c1.k[0], c1.k[1]);
                std::vector<double> post_depths;
                {
                    std::lock_guard lock(map_.mutex);
                    for (const auto& bp : ba_poses) {
                        if (bp.fixed)
                            continue;
                        if (auto kf = map_.getKeyframe(bp.kf_id)) {
                            kf->pose_cw = bp.pose_cw;
                            map_.dirty_keyframes.insert(kf->id);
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
                    if (post_gps.valid && post_gps.median_err_m < 4.5) {
                        live_gps_anchor_ = {true, post_gps.scale, post_gps.R_map_from_enu, post_gps.t_map,
                                            post_gps.median_err_m, post_gps.span_m};
                    }
                    const auto post_gimbal = fitGimbalWorldRotation(ordered_kfs);
                    if (post_gimbal.valid && post_gimbal.median_err_deg < 8.0) {
                        live_gimbal_anchor_ = {true, post_gimbal.R_map_from_enu, post_gimbal.median_err_deg};
                    }
                    last_live_gps_ba_kfs_ = ordered_kfs.size();
                    ++map_.warp_epoch;
                    map_.bumpGeometryVersion();
                }
                updateCameraModel(refined_cam);
                has_velocity_ = false;
                recent_steps_.clear();
                if (!post_depths.empty())
                    prev_median_depth_ = medianOf(std::move(post_depths));
            }
        }
        resumeMapper();
    }

    void SlamEngine::cullLandmarksAndKeyframes(const uint32_t kf_id) {
        std::lock_guard lock(map_.mutex);
        // Cull weak/outlier landmarks created recently.
        std::vector<uint32_t> bad_lms;
        for (const auto& [id, lm] : map_.landmarks) {
            if (!lm || lm->erased)
                continue;
            if (lm->observations.size() < 2) {
                bad_lms.push_back(id);
                continue;
            }
            if (kf_id > lm->created_kf_id + 2 && lm->observations.size() <= 2 &&
                lm->visible_count >= 5 && double(lm->found_count) < 0.25 * double(lm->visible_count)) {
                bad_lms.push_back(id);
            }
        }
        for (const uint32_t id : bad_lms)
            map_.eraseLandmark(id, 2);

        // Conservative redundant KF culling (keep dense enough keyframes for MoGe-3 & 3DGS!).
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
                if (min_dt < 0.35) {
                    map_.eraseKeyframe(nb_id);
                }
            }
        }
    }

    void SlamEngine::loopLoop() {
        for (;;) {
            uint32_t kf_id = 0;
            RelocBridgeJob bridge;
            bool run_bridge = false;
            {
                std::unique_lock lock(loop_queue_mutex_);
                loop_busy_ = false;
                loop_queue_cv_.notify_all();
                loop_queue_cv_.wait(lock, [&] {
                    return loop_stop_ || !reloc_bridge_queue_.empty() || !loop_queue_.empty();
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
                if (run_bridge)
                    checkRelocBridge(bridge);
                else
                    checkLoopClosure(kf_id);
            }
        }
        std::lock_guard lock(loop_queue_mutex_);
        loop_busy_ = false;
        loop_queue_cv_.notify_all();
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
            std::vector<Observation> obs;
            std::vector<uint8_t> descs;
            std::vector<uint32_t> lm_ids;
            std::unordered_map<uint32_t, Eigen::Vector3d> lm_pos;
        };
        std::vector<BridgeCand> cands;
        {
            std::lock_guard lock(map_.mutex);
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
            auto ransac = solveSim3Ransac(camera_, cur_pose_cw, lc.pose_cw, sim3_obs, false, 4.5, 280,
                                          0x42524447ULL ^ job.post_kf_id ^ lc.kf_id);
            if (!ransac.success || ransac.inlier_count < 20)
                continue;
            Sim3 S_cur_from_cand = ransac.S_a_from_b;
            const size_t opt_inliers = optimizeSim3Bidirectional(
                camera_, cur_pose_cw, lc.pose_cw, S_cur_from_cand, sim3_obs, ransac.inliers, false, 3.5, 15);
            if (opt_inliers < 24 || !std::isfinite(S_cur_from_cand.s) ||
                S_cur_from_cand.s < 0.125 || S_cur_from_cand.s > 8.0)
                continue;
            std::vector<double> errs;
            double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0;
            for (size_t oi = 0; oi < sim3_obs.size(); ++oi) {
                Eigen::Vector2d uv;
                const Eigen::Vector3d p_cand = lc.pose_cw * sim3_obs[oi].point_b;
                if (!camera_.projectRig(sim3_obs[oi].sensor_a, S_cur_from_cand * p_cand, uv, true))
                    continue;
                const double err = (uv - sim3_obs[oi].pixel_a).norm();
                if (err <= 4.0) {
                    errs.push_back(err);
                    sx += sim3_obs[oi].pixel_a.x();
                    sy += sim3_obs[oi].pixel_a.y();
                    sxx += sim3_obs[oi].pixel_a.x() * sim3_obs[oi].pixel_a.x();
                    syy += sim3_obs[oi].pixel_a.y() * sim3_obs[oi].pixel_a.y();
                }
            }
            if (errs.size() < 22)
                continue;
            std::nth_element(errs.begin(), errs.begin() + errs.size() / 2, errs.end());
            const double med_err = errs[errs.size() / 2];
            const double mx = sx / double(errs.size());
            const double my = sy / double(errs.size());
            const double spread = std::sqrt(std::max(0.0, sxx / double(errs.size()) - mx * mx)) +
                                  std::sqrt(std::max(0.0, syy / double(errs.size()) - my * my));
            if (med_err > 2.6 || spread < 130.0)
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
            const unsigned s_begin = camera_.isRig() ? 0u : unsigned(cur_kf_ptr->mono_camera_index);
            const unsigned s_end = camera_.isRig() ? camera_.sensorCount() : s_begin + 1u;
            for (const auto& [pos_w, desc] : nb_lms) {
                const Eigen::Vector3d p_rig = S_cur_from_w_cand * pos_w;
                for (unsigned s = s_begin; s < s_end; ++s) {
                    if (!camera_.usesSensor(s))
                        continue;
                    Eigen::Vector2d uv;
                    if (!camera_.projectRig(s, p_rig, uv, true, 4.0))
                        continue;
                    if (searchKeyframeGridForDescriptor(*cur_kf_ptr, camera_.isRig() ? s : 0u, uv, 7.0, desc.data(), kStrictMatchDot, 0.78) >= 0) {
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
                                 /*correct_poses=*/true, job.anchor_kf_id);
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
            std::vector<Observation> obs;
            std::vector<uint8_t> descs;
            std::vector<uint32_t> lm_ids;
            std::unordered_map<uint32_t, Eigen::Vector3d> lm_pos;
        };
        std::vector<LoopCand> cands;

        {
            std::lock_guard lock(map_.mutex);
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

            // ORB-SLAM style covisibility-group score accumulation over top-30 PlaceDB hits.
            const auto raw_hits = map_.place_db.query(kf->place_sig, 30, 0.22f, &excluded);
            if (raw_hits.empty())
                return;
            std::unordered_map<uint32_t, float> hit_score;
            hit_score.reserve(raw_hits.size() * 2);
            for (const auto& h : raw_hits)
                hit_score[h.keyframe_id] = h.score;
            std::vector<std::pair<float, uint32_t>> grouped;
            grouped.reserve(raw_hits.size());
            for (const auto& h : raw_hits) {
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
            std::vector<PlaceDatabase::Candidate> hits;
            std::unordered_set<uint32_t> taken;
            const float top_acc = grouped.front().first;
            for (const auto& [acc, id] : grouped) {
                if (acc >= 0.72f * top_acc && taken.insert(id).second) {
                    hits.push_back({id, acc});
                    if (hits.size() >= 6)
                        break;
                }
            }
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

            const bool fix_scale = false; // Allow Sim(3) scale drift correction for mono & temporally-init rigs!
            auto ransac = solveSim3Ransac(camera_, cur_pose_cw, lc.pose_cw, sim3_obs, fix_scale, 4.5, 280,
                                          0x4C4F4F50ULL ^ kf_id ^ lc.kf_id);
            if (!ransac.success || ransac.inlier_count < 22)
                continue;

            Sim3 S_cur_from_cand = ransac.S_a_from_b;
            const size_t opt_inliers = optimizeSim3Bidirectional(
                camera_, cur_pose_cw, lc.pose_cw, S_cur_from_cand, sim3_obs, ransac.inliers, fix_scale, 3.5, 15);
            if (!std::isfinite(S_cur_from_cand.s) || S_cur_from_cand.s <= 0.0)
                continue;
            const double loop_log_s = std::log(S_cur_from_cand.s);
            const bool large_scale_jump = std::abs(loop_log_s) > std::log(1.55);
            if (opt_inliers < 28 || std::abs(loop_log_s) > std::log(8.0))
                continue;

            // Verify geometric spread and tight reprojection error on Sim3 inliers so repetitive
            // local textures (windows, cobbles, wood grain) cannot trigger false loop closures.
            {
                const Sim3 S_cur_w = S_cur_from_cand * Sim3{1.0, lc.pose_cw.R, lc.pose_cw.t};
                std::vector<double> errs;
                errs.reserve(opt_inliers);
                double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0;
                for (size_t oi = 0; oi < sim3_obs.size(); ++oi) {
                    if (!ransac.inliers[oi])
                        continue;
                    Eigen::Vector2d uv;
                    if (!camera_.projectRig(sim3_obs[oi].sensor_a, S_cur_w * sim3_obs[oi].point_b, uv, true))
                        continue;
                    const double err = (uv - sim3_obs[oi].pixel_a).norm();
                    if (err <= 4.0) {
                        errs.push_back(err);
                        sx += sim3_obs[oi].pixel_a.x();
                        sy += sim3_obs[oi].pixel_a.y();
                        sxx += sim3_obs[oi].pixel_a.x() * sim3_obs[oi].pixel_a.x();
                        syy += sim3_obs[oi].pixel_a.y() * sim3_obs[oi].pixel_a.y();
                    }
                }
                if (errs.size() < 24)
                    continue;
                std::nth_element(errs.begin(), errs.begin() + errs.size() / 2, errs.end());
                const double med_err = errs[errs.size() / 2];
                const double mx = sx / double(errs.size());
                const double my = sy / double(errs.size());
                const double spread = std::sqrt(std::max(0.0, sxx / double(errs.size()) - mx * mx)) +
                                      std::sqrt(std::max(0.0, syy / double(errs.size()) - my * my));
                if (med_err > 2.4 || spread < 140.0)
                    continue;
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
            double psx = 0.0, psy = 0.0, psxx = 0.0, psyy = 0.0;
            const unsigned s_begin = camera_.isRig() ? 0u : unsigned(cur_kf_ptr->mono_camera_index);
            const unsigned s_end = camera_.isRig() ? camera_.sensorCount() : s_begin + 1u;
            for (const auto& [pos_w, desc] : nb_lms) {
                const Eigen::Vector3d p_rig = S_cur_from_w_cand * pos_w;
                for (unsigned s = s_begin; s < s_end; ++s) {
                    if (!camera_.usesSensor(s))
                        continue;
                    Eigen::Vector2d uv;
                    if (!camera_.projectRig(s, p_rig, uv, true, 4.0))
                        continue;
                    if (searchKeyframeGridForDescriptor(*cur_kf_ptr, camera_.isRig() ? s : 0u, uv, 7.0, desc.data(), kStrictMatchDot, 0.78) >= 0) {
                        ++proj_matches;
                        psx += uv.x();
                        psy += uv.y();
                        psxx += uv.x() * uv.x();
                        psyy += uv.y() * uv.y();
                        break;
                    }
                }
            }

            const size_t min_proj = camera_.isRig() ? 55 : 42;
            const double proj_spread = proj_matches > 0
                                           ? (std::sqrt(std::max(0.0, psxx / double(proj_matches) - (psx / double(proj_matches)) * (psx / double(proj_matches)))) +
                                              std::sqrt(std::max(0.0, psyy / double(proj_matches) - (psy / double(proj_matches)) * (psy / double(proj_matches)))))
                                           : 0.0;
            if (proj_matches >= min_proj && proj_spread >= 160.0) {
                // Require temporal covisibility consistency across >= 2 nearby keyframes so an
                // isolated repetitive texture cannot trigger a false loop closure on a straight path.
                std::vector<uint32_t> cand_group;
                {
                    std::lock_guard lock(map_.mutex);
                    if (const auto cand_kf = map_.getKeyframe(lc.kf_id)) {
                        cand_group = cand_kf->topCovisibles(10);
                    }
                }
                cand_group.push_back(lc.kf_id);
                std::unordered_set<uint32_t> cand_set(cand_group.begin(), cand_group.end());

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
                        std::abs(entry.log_scale - loop_log_s) < 0.15)
                        best_streak = std::max(best_streak, entry.streak + 1);
                    kept.push_back(entry);
                }
                kept.push_back({kf_id, lc.kf_id, std::move(cand_group), best_streak, loop_log_s});
                loop_consistency_ = std::move(kept);

                const bool overwhelming = !large_scale_jump && (proj_matches >= 140 && opt_inliers >= 65);
                if (best_streak >= 2 || overwhelming) {
                    loop_consistency_.clear();
                    // Check if current poses already agree with the verified Sim3; if so, fuse
                    // the loop seam without injecting noisy pose-graph warp!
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
                    const bool already_consistent =
                        dS.t.norm() < 0.01 * cur_med_depth &&
                        Eigen::AngleAxisd(dS.R).angle() * kRadToDeg < 1.0 &&
                        std::abs(std::log(std::max(1e-6, dS.s))) < 0.01;
                    applyLoopClosure(kf_id, lc.kf_id, S_cur_from_cand,
                                     uint32_t(matches.size()), uint32_t(opt_inliers), uint32_t(proj_matches),
                                     /*correct_poses=*/!already_consistent, lc.kf_id);
                    return;
                }
            }
        }
    }

    void SlamEngine::applyLoopClosure(const uint32_t curr_kf_id, const uint32_t cand_kf_id,
                                      const Sim3& S_curr_from_cand,
                                      const uint32_t raw_matches, const uint32_t opt_inliers,
                                      const uint32_t proj_matches,
                                      const bool correct_poses, const uint32_t anchor_kf_id) {
        pauseMapper();

        bool applied = false;
        double cur_time = 0.0, cand_time = 0.0;
        const uint32_t effective_anchor = (anchor_kf_id != 0) ? anchor_kf_id : cand_kf_id;

        {
            std::lock_guard lock(map_.mutex);
            const auto curr_kf = map_.getKeyframe(curr_kf_id);
            const auto cand_kf = map_.getKeyframe(cand_kf_id);
            if (curr_kf && cand_kf) {
                cur_time = curr_kf->timestamp;
                cand_time = cand_kf->timestamp;

                bool ready_to_fuse = !correct_poses;
                if (correct_poses) {
                    // Build Essential Graph over all active keyframes.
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

                    if (kf_to_node.contains(curr_kf_id) && kf_to_node.contains(cand_kf_id) && nodes.size() >= 3) {
                        std::vector<PoseGraphEdge> pg_edges;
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
                        add_pg_edge(curr_kf_id, cand_kf_id, S_curr_from_cand, 12.0, 16.0);

                        // Spanning tree edges + existing loop edges + top covisibility edges.
                        // Keep covisibility scale weight modest (and relax scale weight across
                        // tracking-loss/relocalization seams) so a loop closure rescales an entire
                        // drifted/relocalized subgraph cleanly instead of dumping scale jumps onto
                        // a single doorway neck.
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
                                    const bool seam_edge =
                                        std::abs(k->timestamp - parent->timestamp) > 0.8 || shared < 20;
                                    add_pg_edge(k->id, parent->id, Si * Sp.inverse(), parent_w, seam_edge ? 0.25 : 1.0);
                                }
                            }
                            for (const uint32_t le : k->loop_edges) {
                                if (const auto other = map_.getKeyframe(le)) {
                                    const Sim3 So{1.0, other->pose_cw.R, other->pose_cw.t};
                                    add_pg_edge(k->id, other->id, Si * So.inverse(), 5.0, 6.0);
                                }
                            }
                            int cov_added = 0;
                            for (const auto& [nb_id, w] : k->ordered_covisibles) {
                                if (w < 40 || cov_added >= 6)
                                    break;
                                if (const auto other = map_.getKeyframe(nb_id)) {
                                    const Sim3 So{1.0, other->pose_cw.R, other->pose_cw.t};
                                    const double cov_w = std::clamp(double(w) / 100.0, 0.5, 4.0);
                                    add_pg_edge(k->id, other->id, Si * So.inverse(), cov_w, 0.25);
                                    ++cov_added;
                                }
                            }
                        }

                        // Solve Sim(3) Pose Graph!
                        if (optimizePoseGraphSim3(nodes, pg_edges, false, 40)) {
                            // Sanity-gate the Sim(3) pose graph solution before mutating map geometry:
                            // allow node scales consistent with the verified loop scale while rejecting
                            // any warp that explodes scale or tears scale-normalized spanning baselines.
                            bool pg_sane = true;
                            const double max_node_log_s =
                                std::abs(std::log(std::max(1e-6, S_curr_from_cand.s))) + std::log(1.85);
                            std::vector<double> old_span_dists;
                            old_span_dists.reserve(nodes.size());
                            for (size_t i = 0; i < nodes.size(); ++i) {
                                const auto& s_new = nodes[i].S_cw;
                                if (!std::isfinite(s_new.s) || s_new.s <= 0.0 ||
                                    std::abs(std::log(s_new.s)) > max_node_log_s ||
                                    !s_new.R.allFinite() || !s_new.t.allFinite()) {
                                    pg_sane = false;
                                    break;
                                }
                                if (const auto k = map_.getKeyframe(nodes[i].kf_id); k && k->spanning_parent != 0) {
                                    if (const auto pit = kf_to_node.find(k->spanning_parent); pit != kf_to_node.end()) {
                                        const Eigen::Vector3d c_i = -(old_cw[i].R.transpose() * old_cw[i].t);
                                        const Eigen::Vector3d c_p = -(old_cw[pit->second].R.transpose() * old_cw[pit->second].t);
                                        const double d = (c_i - c_p).norm();
                                        if (std::isfinite(d) && d > 1e-6)
                                            old_span_dists.push_back(d);
                                    }
                                }
                            }
                            if (pg_sane && !old_span_dists.empty()) {
                                const double med_span = medianOf(std::move(old_span_dists));
                                for (size_t i = 0; i < nodes.size(); ++i) {
                                    const auto k = map_.getKeyframe(nodes[i].kf_id);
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
                                    const auto kp = map_.getKeyframe(k->spanning_parent);
                                    const auto cov_p = k->covisibility.find(k->spanning_parent);
                                    const int shared_p = (cov_p != k->covisibility.end()) ? cov_p->second : 0;
                                    const bool seam_edge =
                                        kp && (k->clip_id != kp->clip_id ||
                                               std::abs(k->timestamp - kp->timestamp) > 0.8 || shared_p < 20);
                                    const double min_ratio = seam_edge ? 0.25 : 0.45;
                                    const double max_ratio = seam_edge ? 4.0 : 2.25;
                                    const double max_drot = seam_edge ? 50.0 : 25.0;
                                    const double avg_s = std::sqrt(nodes[i].S_cw.s * nodes[j].S_cw.s);
                                    if (d_old > 0.25 * med_span) {
                                        // Under a uniform local Sim3 scale s, c_new scales by 1/s, so
                                        // d_new * sqrt(s_i * s_j) / d_old stays ~1.0 unless the edge tears.
                                        const double norm_ratio = (d_new * avg_s) / d_old;
                                        if (!std::isfinite(norm_ratio) || norm_ratio < min_ratio || norm_ratio > max_ratio) {
                                            LOG_WARN("Loop pose graph sanity reject (norm_ratio={:.3f} vs [{:.2f},{:.2f}] on kf {}->parent {} seam={})",
                                                     norm_ratio, min_ratio, max_ratio, k->id, k->spanning_parent, seam_edge ? 1 : 0);
                                            pg_sane = false;
                                            break;
                                        }
                                    } else if (!std::isfinite(d_new) || d_new * avg_s > max_ratio * med_span) {
                                        LOG_WARN("Loop pose graph sanity reject (short-edge tear d_new*s={:.3f} > {:.3f} on kf {}->parent {} seam={})",
                                                 d_new * avg_s, max_ratio * med_span, k->id, k->spanning_parent, seam_edge ? 1 : 0);
                                        pg_sane = false;
                                        break;
                                    }
                                    const Eigen::Matrix3d R_old_rel = old_cw[i].R * old_cw[j].R.transpose();
                                    const Eigen::Matrix3d R_new_rel = nodes[i].S_cw.R * nodes[j].S_cw.R.transpose();
                                    const double drot_deg = Eigen::AngleAxisd(R_new_rel * R_old_rel.transpose()).angle() * kRadToDeg;
                                    if (!std::isfinite(drot_deg) || drot_deg > max_drot) {
                                        LOG_WARN("Loop pose graph sanity reject (drot={:.1f}deg > {:.1f} on kf {}->parent {} seam={})",
                                                 drot_deg, max_drot, k->id, k->spanning_parent, seam_edge ? 1 : 0);
                                        pg_sane = false;
                                        break;
                                    }
                                }
                                // Also guard consecutive temporal keyframes against single-node trajectory tears.
                                for (size_t i = 1; pg_sane && i < nodes.size(); ++i) {
                                    const auto k_prev = map_.getKeyframe(nodes[i - 1].kf_id);
                                    const auto k_curr = map_.getKeyframe(nodes[i].kf_id);
                                    if (!k_prev || !k_curr || k_prev->clip_id != k_curr->clip_id)
                                        continue;
                                    const double dt = k_curr->timestamp - k_prev->timestamp;
                                    if (dt <= 0.0 || dt > 1.0)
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
                                    const double max_step = std::max(4.5 * med_span, 3.0 * d_old_t);
                                    const Eigen::Matrix3d R_old_t = old_cw[i].R * old_cw[i - 1].R.transpose();
                                    const Eigen::Matrix3d R_new_t = nodes[i].S_cw.R * nodes[i - 1].S_cw.R.transpose();
                                    const double drot_t =
                                        Eigen::AngleAxisd(R_new_t * R_old_t.transpose()).angle() * kRadToDeg;
                                    if (!std::isfinite(d_new_t) || d_new_t * avg_s_t > max_step ||
                                        !std::isfinite(drot_t) || drot_t > 40.0) {
                                        LOG_WARN("Loop pose graph sanity reject (temporal tear d_new*s={:.3f} vs max={:.3f}, drot={:.1f}deg on kf {}->{})",
                                                 d_new_t * avg_s_t, max_step, drot_t, k_prev->id, k_curr->id);
                                        pg_sane = false;
                                        break;
                                    }
                                }
                            }
                            if (!pg_sane) {
                                LOG_WARN("Loop pose graph rejected by sanity gate: kf {} <-> kf {} (s={:.3f})",
                                         curr_kf_id, cand_kf_id, S_curr_from_cand.s);
                                nodes.clear();
                            }
                        } else {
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
                                    map_.dirty_keyframes.insert(k->id);
                                }
                            }
                            for (auto& rec : map_.trajectory) {
                                if (const auto it = kf_scale.find(rec.ref_kf_id); it != kf_scale.end() && it->second > 1e-6) {
                                    rec.rel_pose_from_ref.t /= it->second;
                                }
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
                            ++map_.warp_epoch;
                            ready_to_fuse = true;
                        }
                    }
                }
                if (ready_to_fuse) {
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
                            const unsigned s_begin = camera_.isRig() ? 0u : unsigned(curr_kf->mono_camera_index);
                            const unsigned s_end = camera_.isRig() ? camera_.sensorCount() : s_begin + 1u;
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
                            if (!camera_.projectRig(obs.sensor, skf->pose_cw * lm->position, uv, true) ||
                                (uv - obs.pixel).squaredNorm() > 6.5 * 6.5) {
                                map_.removeObservation(skid, uint32_t(oi));
                                if (lm->observations.size() < 2)
                                    map_.eraseLandmark(lm_id, 1);
                            }
                        }
                    }
                    map_.bumpGeometryVersion();
                    last_loop_kf_id_ = curr_kf_id;
                    loop_closures_.fetch_add(1, std::memory_order_relaxed);
                    applied = true;
                    LOG_INFO("Loop closure applied: kf {} <-> kf {} (anchor={}, scale={:.3f}, inliers={}, proj={}, warp={})",
                             curr_kf_id, cand_kf_id, effective_anchor, S_curr_from_cand.s,
                             opt_inliers, proj_matches, correct_poses ? 1 : 0);
                }
            }
        }

        if (applied) {
            runLocalBA(curr_kf_id);
        }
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
            double max_seed_log_s = 0.0;
            for (const auto& seed : seeds) {
                const auto cur = map_.getKeyframe(seed.curr_kf_id);
                const auto cand = map_.getKeyframe(seed.cand_kf_id);
                if (!cur || !cand || cur->erased || cand->erased || seed.curr_kf_id == seed.cand_kf_id)
                    continue;
                if (!std::isfinite(seed.S_curr_from_cand.s) || seed.S_curr_from_cand.s <= 0.0)
                    continue;
                valid_seeds.push_back(seed);
                effective_anchor = std::min(effective_anchor, seed.cand_kf_id);
                max_seed_log_s = std::max(max_seed_log_s, std::abs(std::log(seed.S_curr_from_cand.s)));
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

            std::vector<PoseGraphEdge> pg_edges;
            pg_edges.reserve(nodes.size() * 6 + valid_seeds.size());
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

            for (const auto& seed : valid_seeds) {
                add_pg_edge(seed.curr_kf_id, seed.cand_kf_id, seed.S_curr_from_cand, 12.0, 16.0);
            }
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
                        const bool seam_edge =
                            std::abs(k->timestamp - parent->timestamp) > 0.8 || shared < 20;
                        add_pg_edge(k->id, parent->id, Si * Sp.inverse(), parent_w, seam_edge ? 0.25 : 1.0);
                    }
                }
                for (const uint32_t le : k->loop_edges) {
                    if (const auto other = map_.getKeyframe(le)) {
                        const Sim3 So{1.0, other->pose_cw.R, other->pose_cw.t};
                        add_pg_edge(k->id, other->id, Si * So.inverse(), 5.0, 6.0);
                    }
                }
                int cov_added = 0;
                for (const auto& [nb_id, w] : k->ordered_covisibles) {
                    if (w < 40 || cov_added >= 6)
                        break;
                    if (const auto other = map_.getKeyframe(nb_id)) {
                        const Sim3 So{1.0, other->pose_cw.R, other->pose_cw.t};
                        const double cov_w = std::clamp(double(w) / 100.0, 0.5, 4.0);
                        add_pg_edge(k->id, other->id, Si * So.inverse(), cov_w, 0.25);
                        ++cov_added;
                    }
                }
            }

            bool solved = optimizePoseGraphSim3(nodes, pg_edges, false, 50);
            if (solved) {
                bool pg_sane = true;
                const double max_node_log_s = max_seed_log_s + std::log(1.85);
                std::vector<double> old_span_dists;
                old_span_dists.reserve(nodes.size());
                for (size_t i = 0; i < nodes.size(); ++i) {
                    const auto& s_new = nodes[i].S_cw;
                    if (!std::isfinite(s_new.s) || s_new.s <= 0.0 ||
                        std::abs(std::log(s_new.s)) > max_node_log_s ||
                        !s_new.R.allFinite() || !s_new.t.allFinite()) {
                        pg_sane = false;
                        break;
                    }
                    if (const auto k = map_.getKeyframe(nodes[i].kf_id); k && k->spanning_parent != 0) {
                        if (const auto pit = kf_to_node.find(k->spanning_parent); pit != kf_to_node.end()) {
                            const Eigen::Vector3d c_i = -(old_cw[i].R.transpose() * old_cw[i].t);
                            const Eigen::Vector3d c_p = -(old_cw[pit->second].R.transpose() * old_cw[pit->second].t);
                            const double d = (c_i - c_p).norm();
                            if (std::isfinite(d) && d > 1e-6)
                                old_span_dists.push_back(d);
                        }
                    }
                }
                if (pg_sane && !old_span_dists.empty()) {
                    const double med_span = medianOf(std::move(old_span_dists));
                    for (size_t i = 0; i < nodes.size(); ++i) {
                        const auto k = map_.getKeyframe(nodes[i].kf_id);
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
                        const auto kp = map_.getKeyframe(k->spanning_parent);
                        const auto cov_p = k->covisibility.find(k->spanning_parent);
                        const int shared_p = (cov_p != k->covisibility.end()) ? cov_p->second : 0;
                        const bool seam_edge =
                            kp && (k->clip_id != kp->clip_id ||
                                   std::abs(k->timestamp - kp->timestamp) > 0.8 || shared_p < 20);
                        const double min_ratio = seam_edge ? 0.25 : 0.45;
                        const double max_ratio = seam_edge ? 4.0 : 2.25;
                        const double max_drot = seam_edge ? 50.0 : 25.0;
                        const double avg_s = std::sqrt(nodes[i].S_cw.s * nodes[j].S_cw.s);
                        if (d_old > 0.25 * med_span) {
                            const double norm_ratio = (d_new * avg_s) / d_old;
                            if (!std::isfinite(norm_ratio) || norm_ratio < min_ratio || norm_ratio > max_ratio) {
                                LOG_WARN("Joint pre-BA pose graph sanity reject (norm_ratio={:.3f} on kf {}->parent {})",
                                         norm_ratio, k->id, k->spanning_parent);
                                pg_sane = false;
                                break;
                            }
                        } else if (!std::isfinite(d_new) || d_new * avg_s > max_ratio * med_span) {
                            LOG_WARN("Joint pre-BA pose graph sanity reject (short-edge tear d_new*s={:.3f} > {:.3f} on kf {}->parent {})",
                                     d_new * avg_s, max_ratio * med_span, k->id, k->spanning_parent);
                            pg_sane = false;
                            break;
                        }
                        const Eigen::Matrix3d R_old_rel = old_cw[i].R * old_cw[j].R.transpose();
                        const Eigen::Matrix3d R_new_rel = nodes[i].S_cw.R * nodes[j].S_cw.R.transpose();
                        const double drot_deg = Eigen::AngleAxisd(R_new_rel * R_old_rel.transpose()).angle() * kRadToDeg;
                        if (!std::isfinite(drot_deg) || drot_deg > max_drot) {
                            LOG_WARN("Joint pre-BA pose graph sanity reject (drot={:.1f}deg on kf {}->parent {})",
                                     drot_deg, k->id, k->spanning_parent);
                            pg_sane = false;
                            break;
                        }
                    }
                    // Also guard consecutive temporal keyframes against single-node trajectory tears.
                    for (size_t i = 1; pg_sane && i < nodes.size(); ++i) {
                        const auto k_prev = map_.getKeyframe(nodes[i - 1].kf_id);
                        const auto k_curr = map_.getKeyframe(nodes[i].kf_id);
                        if (!k_prev || !k_curr || k_prev->clip_id != k_curr->clip_id)
                            continue;
                        const double dt = k_curr->timestamp - k_prev->timestamp;
                        if (dt <= 0.0 || dt > 1.0)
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
                        const double max_step = std::max(4.5 * med_span, 3.0 * d_old_t);
                        const Eigen::Matrix3d R_old_t = old_cw[i].R * old_cw[i - 1].R.transpose();
                        const Eigen::Matrix3d R_new_t = nodes[i].S_cw.R * nodes[i - 1].S_cw.R.transpose();
                        const double drot_t =
                            Eigen::AngleAxisd(R_new_t * R_old_t.transpose()).angle() * kRadToDeg;
                        if (!std::isfinite(d_new_t) || d_new_t * avg_s_t > max_step ||
                            !std::isfinite(drot_t) || drot_t > 40.0) {
                            LOG_WARN("Joint pre-BA pose graph sanity reject (temporal tear d_new*s={:.3f} vs max={:.3f}, drot={:.1f}deg on kf {}->{})",
                                     d_new_t * avg_s_t, max_step, drot_t, k_prev->id, k_curr->id);
                            pg_sane = false;
                            break;
                        }
                    }
                }
                if (!pg_sane)
                    solved = false;
            }
            if (!solved)
                return 0;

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
                    map_.dirty_keyframes.insert(k->id);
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
            ++map_.warp_epoch;

            std::unordered_set<uint32_t> seam_kfs;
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
                        const unsigned s_begin = camera_.isRig() ? 0u : unsigned(curr_kf->mono_camera_index);
                        const unsigned s_end = camera_.isRig() ? camera_.sensorCount() : s_begin + 1u;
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
                LOG_INFO("Joint pre-BA loop seed applied: kf {} <-> kf {} (anchor={}, scale={:.3f}, inliers={})",
                         seed.curr_kf_id, seed.cand_kf_id, effective_anchor,
                         seed.S_curr_from_cand.s, seed.opt_inliers);
            }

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
                    if (!camera_.projectRig(obs.sensor, skf->pose_cw * lm->position, uv, true) ||
                        (uv - obs.pixel).squaredNorm() > 6.5 * 6.5) {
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
        camera_ = camera;
        std::lock_guard lock(map_.mutex);
        for (const uint32_t id : map_.keyframe_order) {
            auto kf = map_.getKeyframe(id);
            if (!kf || kf->erased)
                continue;
            for (auto& obs : kf->observations) {
                const auto b = camera_.unprojectSensor(obs.sensor, obs.pixel);
                if (!b)
                    continue;
                obs.bearing_sensor = *b;
                obs.rig_origin = camera_.sensorOriginInRig(obs.sensor);
                obs.rig_dir = (camera_.R_sr(obs.sensor).transpose() * (*b)).normalized();
            }
        }
        map_.bumpGeometryVersion();
    }

    size_t SlamEngine::enrichSpatialCovisibility(const bool allow_pnp_bridge,
                                                 std::vector<DeferredLoopSeed>* loop_seeds) {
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
                    for (const auto& h : hits) {
                        const auto it = id_to_order.find(h.keyframe_id);
                        if (it == id_to_order.end())
                            continue;
                        const size_t j = it->second;
                        const size_t a = std::min(i, j), b = std::max(i, j);
                        if (b - a < 30)
                            continue;
                        auto cov_it = kfs[a].kf->covisibility.find(kfs[b].id);
                        if (cov_it != kfs[a].kf->covisibility.end() && cov_it->second >= 35)
                            continue;
                        const uint64_t key = (uint64_t(a) << 32) | uint64_t(b);
                        if (seen_pairs.insert(key).second)
                            placedb_pairs.emplace_back(a, b, h.score);
                    }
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
        const double max_dist = 1.05 * median_depth;
        std::vector<PairCand> far_candidates;
        std::vector<PairCand> near_candidates;
        far_candidates.reserve(1024);
        near_candidates.reserve(1024);
        const size_t stride = std::max<size_t>(1, kfs.size() / 320);
        for (size_t i = 0; i < kfs.size(); i += stride) {
            const auto& ka = kfs[i];
            for (size_t j = i + 8; j < kfs.size(); j += stride) {
                const auto& kb = kfs[j];
                double d_use = (ka.center - kb.center).norm();
                if (gps_fit.valid && ka.kf->motion.position_enu && kb.kf->motion.position_enu) {
                    const double d_gps = (*ka.kf->motion.position_enu - *kb.kf->motion.position_enu).norm() * gps_fit.scale;
                    if (std::isfinite(d_gps))
                        d_use = std::min(d_use, d_gps);
                }
                if (d_use > max_dist || d_use < 1e-4)
                    continue;
                // Skip pairs that already share >= 35 landmarks.
                auto cov_it = ka.kf->covisibility.find(kb.id);
                if (cov_it != ka.kf->covisibility.end() && cov_it->second >= 35)
                    continue;
                // For monocular cameras, require viewing directions within ~70 deg to avoid opposite-wall matches.
                if (!camera_.isRig()) {
                    const Eigen::Vector3d za = ka.pose_cw.R.row(2).transpose();
                    const Eigen::Vector3d zb = kb.pose_cw.R.row(2).transpose();
                    double cos_dir = za.dot(zb);
                    if (ka.kf->motion.attitude_is_gimbal && kb.kf->motion.attitude_is_gimbal &&
                        ka.kf->motion.world_from_camera_attitude && kb.kf->motion.world_from_camera_attitude) {
                        const double cos_gim = ka.kf->motion.world_from_camera_attitude->col(2).dot(
                            kb.kf->motion.world_from_camera_attitude->col(2));
                        // If gimbal is available and says viewing directions are >75 deg apart, reject opposite walls.
                        if (cos_gim < 0.25)
                            continue;
                        cos_dir = std::max(cos_dir, cos_gim);
                    }
                    if (cos_dir < 0.34)
                        continue;
                }
                const PairCand cand{i, j, d_use};
                if (j - i >= 30)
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
        auto by_dist = [](const PairCand& x, const PairCand& y) { return x.dist < y.dist; };
        std::sort(far_candidates.begin(), far_candidates.end(), by_dist);
        std::sort(near_candidates.begin(), near_candidates.end(), by_dist);
        std::sort(seam_candidates.begin(), seam_candidates.end(), by_dist);
        std::sort(placedb_pairs.begin(), placedb_pairs.end(),
                  [](const auto& x, const auto& y) { return std::get<2>(x) > std::get<2>(y); });

        constexpr size_t kMaxSpatialPairs = 500;
        constexpr size_t kMaxPlaceDbPairs = 350;
        constexpr size_t kMaxSeamPairs = 160;
        constexpr size_t kFarReservedPairs = 350;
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
        select_from(far_candidates, kFarReservedPairs, 6);
        select_from(near_candidates, kMaxSpatialPairs, 8);
        if (candidates.size() < base_seam_count + kMaxSpatialPairs)
            select_from(far_candidates, kMaxSpatialPairs, 8);
        if (!placedb_pairs.empty()) {
            std::vector<uint8_t> pdb_deg(kfs.size(), 0);
            size_t added_pdb = 0;
            for (const auto& [a, b, score] : placedb_pairs) {
                (void)score;
                if (added_pdb >= kMaxPlaceDbPairs)
                    break;
                if (pdb_deg[a] >= 4 || pdb_deg[b] >= 4)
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
        cfg.max_ratio = 0.78f;
        cfg.max_distance = 0.64f;
        cfg.cross_check = true;
        cfg.min_num_matches = 12;
        const auto batch = matchSiftGpuBatch(items, pairs, cfg);

        std::lock_guard lock(map_.mutex);
        size_t enriched_links = 0;
        size_t pnp_bridged_pairs = 0;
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
            size_t geo_inliers = 0;
            for (const auto& [ia, ib] : matches) {
                const uint32_t lma = kfa->landmark_ids[ia];
                const uint32_t lmb = kfb->landmark_ids[ib];
                if (lma != 0) {
                    if (const auto lm = map_.getLandmark(lma)) {
                        Eigen::Vector2d uv;
                        if (camera_.projectRig(kfb->observations[ib].sensor, kfb->pose_cw * lm->position, uv, true) &&
                            (uv - kfb->observations[ib].pixel).squaredNorm() <= 16.0)
                            ++geo_inliers;
                    }
                } else if (lmb != 0) {
                    if (const auto lm = map_.getLandmark(lmb)) {
                        Eigen::Vector2d uv;
                        if (camera_.projectRig(kfa->observations[ia].sensor, kfa->pose_cw * lm->position, uv, true) &&
                            (uv - kfa->observations[ia].pixel).squaredNorm() <= 16.0)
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
                        pnp_obs.push_back({lm->position, ob.rig_dir, ob.pixel, ob.sensor, int(ib)});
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
                if (gimbal_fit.valid && kfb->motion.attitude_is_gimbal && kfb->motion.world_from_camera_attitude) {
                    const Eigen::Matrix3d R_gim = gimbal_fit.priorRcw(*kfb->motion.world_from_camera_attitude);
                    const double rot_gim_deg = logSO3(pnp.pose_cw.R * R_gim.transpose()).norm() * kRadToDeg;
                    if (rot_gim_deg > 30.0)
                        continue;
                    rot_diff_deg = std::min(rot_diff_deg, rot_gim_deg);
                }
                double center_diff = (pnp.pose_cw.center() - kfb->pose_cw.center()).norm();
                if (gps_fit.valid && kfb->motion.position_enu) {
                    const double c_gps = (pnp.pose_cw.center() - gps_fit.mapCenter(*kfb->motion.position_enu)).norm();
                    center_diff = std::min(center_diff, c_gps);
                }
                double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0;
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
                    ++cnt;
                }
                if (cnt < 18)
                    continue;
                const double mx = sx / double(cnt);
                const double my = sy / double(cnt);
                const double spread = std::sqrt(std::max(0.0, sxx / double(cnt) - mx * mx)) +
                                      std::sqrt(std::max(0.0, syy / double(cnt) - my * my));
                if (spread < 120.0)
                    continue;

                // If P3P found a large pose disagreement on a genuinely non-local loop pair
                // (e.g. a drifted/rotated wing!), do NOT discard it or inject bad pre-BA links:
                // verify a bidirectional Sim3 loop seed to snap poses first!
                const bool large_disagreement = rot_diff_deg > 10.0 || center_diff > 0.25 * median_depth;
                if (large_disagreement && loop_seeds != nullptr && candidates[ci].b >= candidates[ci].a + 25 &&
                    cnt >= 22 && spread >= 130.0) {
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
                        sim3_obs.push_back({pb->position, pa->position,
                                            kfb->observations[ib].pixel, kfa->observations[ia].pixel,
                                            kfb->observations[ib].sensor, kfa->observations[ia].sensor});
                    }
                    bool seed_ok = false;
                    Sim3 S_b_from_a;
                    size_t seed_inliers = 0;
                    if (sim3_obs.size() >= 20) {
                        auto ransac = solveSim3Ransac(
                            camera_, kfb->pose_cw, kfa->pose_cw, sim3_obs, false, 4.5, 260,
                            0x454E5243ULL ^ (uint64_t(kfb->id) << 16) ^ uint64_t(kfa->id));
                        if (ransac.success && ransac.inlier_count >= 22) {
                            S_b_from_a = ransac.S_a_from_b;
                            seed_inliers = optimizeSim3Bidirectional(
                                camera_, kfb->pose_cw, kfa->pose_cw, S_b_from_a, sim3_obs, ransac.inliers,
                                false, 3.5, 15);
                            if (seed_inliers >= 26 && std::isfinite(S_b_from_a.s) &&
                                S_b_from_a.s >= 0.125 && S_b_from_a.s <= 8.0) {
                                const bool wide_scale = std::abs(std::log(S_b_from_a.s)) > std::log(1.55);
                                const Sim3 S_a_from_b = S_b_from_a.inverse();
                                std::vector<double> errs_b, errs_a;
                                for (size_t oi = 0; oi < sim3_obs.size(); ++oi) {
                                    Eigen::Vector2d uvb;
                                    const Eigen::Vector3d p_a = kfa->pose_cw * sim3_obs[oi].point_b;
                                    if (camera_.projectRig(sim3_obs[oi].sensor_a, S_b_from_a * p_a, uvb, true)) {
                                        const double e = (uvb - sim3_obs[oi].pixel_a).norm();
                                        if (e <= 4.0)
                                            errs_b.push_back(e);
                                    }
                                    if (wide_scale) {
                                        Eigen::Vector2d uva;
                                        const Eigen::Vector3d p_b = kfb->pose_cw * sim3_obs[oi].point_a;
                                        if (camera_.projectRig(sim3_obs[oi].sensor_b, S_a_from_b * p_b, uva, true)) {
                                            const double e = (uva - sim3_obs[oi].pixel_b).norm();
                                            if (e <= 4.0)
                                                errs_a.push_back(e);
                                        }
                                    }
                                }
                                if (errs_b.size() >= 24 && (!wide_scale || errs_a.size() >= 24)) {
                                    std::nth_element(errs_b.begin(), errs_b.begin() + errs_b.size() / 2, errs_b.end());
                                    bool rev_ok = true;
                                    if (wide_scale) {
                                        std::nth_element(errs_a.begin(), errs_a.begin() + errs_a.size() / 2, errs_a.end());
                                        rev_ok = errs_a[errs_a.size() / 2] <= 2.4;
                                    }
                                    if (errs_b[errs_b.size() / 2] <= (wide_scale ? 2.4 : 2.6) && rev_ok)
                                        seed_ok = true;
                                }
                            } else if (seed_inliers >= 20) {
                                LOG_INFO("Deferred loop seed rejected by scale/inliers: kf {} <-> kf {} (inliers={}, s={:.3f})",
                                         kfb->id, kfa->id, seed_inliers, S_b_from_a.s);
                            }
                        }
                    } else if (cnt >= 36 && spread >= 150.0) {
                        // Estimate actual relative scale s_ba = depth_in_kfb / depth_in_pnp
                        // instead of hardcoding s = 1.0 (which tears drifted monocular loops).
                        std::vector<double> point_scales;
                        std::vector<double> pnp_depths;
                        pnp_depths.reserve(cnt);
                        for (size_t m = 0; m < pnp_obs.size(); ++m) {
                            if (!pnp.inliers[m])
                                continue;
                            const Eigen::Vector3d p_pnp = pnp.pose_cw * pnp_obs[m].world;
                            if (p_pnp.z() > 1e-3 && std::isfinite(p_pnp.z()))
                                pnp_depths.push_back(p_pnp.z());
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
                        if (point_scales.size() >= 6) {
                            s_est = medianOf(std::move(point_scales));
                        } else if (pnp_depths.size() >= 20) {
                            std::vector<double> kfb_depths;
                            kfb_depths.reserve(kfb->landmark_ids.size());
                            for (const uint32_t lmb : kfb->landmark_ids) {
                                if (lmb == 0)
                                    continue;
                                if (const auto pb = map_.getLandmark(lmb)) {
                                    const double zb = (kfb->pose_cw * pb->position).z();
                                    if (std::isfinite(zb) && zb > 1e-3)
                                        kfb_depths.push_back(zb);
                                }
                            }
                            if (kfb_depths.size() >= 20) {
                                const double med_b = medianOf(std::move(kfb_depths));
                                const double med_a = medianOf(std::move(pnp_depths));
                                if (med_b > 1e-3 && med_a > 1e-3)
                                    s_est = med_b / med_a;
                            }
                        }
                        if (std::isfinite(s_est) && s_est >= 0.25 && s_est <= 4.0) {
                            const SE3 T_ba = pnp.pose_cw * kfa->pose_cw.inverse();
                            S_b_from_a = Sim3{s_est, T_ba.R, s_est * T_ba.t};
                            seed_inliers = cnt;
                            seed_ok = true;
                        }
                    }
                    if (seed_ok) {
                        loop_seeds->push_back({kfb->id, kfa->id, S_b_from_a,
                                               uint32_t(matches.size()), uint32_t(seed_inliers)});
                    }
                    continue;
                }
                if (rot_diff_deg > 25.0 || center_diff > 0.55 * median_depth)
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
                    Eigen::Vector2d uvb;
                    if (!camera_.projectRig(ob.sensor, pnp.pose_cw * pa->position, uvb, true) ||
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
                            Eigen::Vector2d uva;
                            const bool ok_b = camera_.projectRig(oa.sensor, kfa->pose_cw * pb->position, uva, true) &&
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
                if (lma != 0 && lmb == 0) {
                    if (const auto lm = map_.getLandmark(lma)) {
                        Eigen::Vector2d uv;
                        if (camera_.projectRig(ob.sensor, kfb->pose_cw * lm->position, uv, true) &&
                            (uv - ob.pixel).squaredNorm() <= 12.25) {
                            map_.addObservation(kfb->id, uint32_t(ib), lma);
                            map_.updateLandmarkGeometry(*lm);
                            touched_kfs.insert(kfb->id);
                            ++enriched_links;
                        }
                    }
                } else if (lmb != 0 && lma == 0) {
                    if (const auto lm = map_.getLandmark(lmb)) {
                        Eigen::Vector2d uv;
                        if (camera_.projectRig(oa.sensor, kfa->pose_cw * lm->position, uv, true) &&
                            (uv - oa.pixel).squaredNorm() <= 12.25) {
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
                        const bool ok_a = camera_.projectRig(ob.sensor, kfb->pose_cw * pa->position, uvb, true) &&
                                          (uvb - ob.pixel).squaredNorm() <= 12.25;
                        const bool ok_b = camera_.projectRig(oa.sensor, kfa->pose_cw * pb->position, uva, true) &&
                                          (uva - oa.pixel).squaredNorm() <= 12.25;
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
                    if (!camera_.projectRig(oa.sensor, kfa->pose_cw * tri.position, uva, true) ||
                        !camera_.projectRig(ob.sensor, kfb->pose_cw * tri.position, uvb, true))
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
        if (enriched_links > 0) {
            map_.bumpGeometryVersion();
            LOG_INFO("Spatial covisibility enrichment: {} links ({} P3P-bridged pairs) across {} candidates",
                     enriched_links, pnp_bridged_pairs, candidates.size());
        }
        return enriched_links;
    }

    size_t SlamEngine::repairOutlierKeyframes(const bool post_ba_chord_repair) {
        // Detect isolated single-keyframe pose glitches (e.g. temporal rotation spikes,
        // sparsely observed keyframes, or post-BA isolated chord jumps left behind by loop-seam
        // pruning) and repair them via temporal-neighbor P3P + pose-only BA, or prune
        // unrecoverable corrupt keyframes before Global BA and export.
        struct KfInfo {
            uint32_t id = 0;
            std::shared_ptr<Keyframe> kf;
            size_t valid_obs = 0;
            bool is_spike = false;
            bool is_chord_jump = false;
            bool flagged = false;
        };
        std::vector<KfInfo> kfs;
        {
            std::lock_guard lock(map_.mutex);
            kfs.reserve(map_.keyframe_order.size());
            for (const uint32_t id : map_.keyframe_order) {
                if (auto kf = map_.getKeyframe(id); kf && !kf->erased) {
                    size_t valid = 0;
                    for (size_t i = 0; i < kf->landmark_ids.size(); ++i) {
                        const uint32_t lm_id = kf->landmark_ids[i];
                        if (lm_id == 0)
                            continue;
                        if (const auto lm = map_.getLandmark(lm_id)) {
                            Eigen::Vector2d uv;
                            if (camera_.projectRig(kf->observations[i].sensor, kf->pose_cw * lm->position, uv, false) &&
                                (uv - kf->observations[i].pixel).squaredNorm() <= 144.0)
                                ++valid;
                        }
                    }
                    kfs.push_back({id, kf, valid, false, false, !post_ba_chord_repair && valid < 18});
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
        if (post_ba_chord_repair) {
            std::vector<double> consec_steps;
            consec_steps.reserve(kfs.size());
            for (size_t i = 1; i < kfs.size(); ++i) {
                if (kfs[i].kf->clip_id != kfs[i - 1].kf->clip_id)
                    continue;
                const double dt = kfs[i].kf->timestamp - kfs[i - 1].kf->timestamp;
                if (dt > 0.0 && dt <= 2.0) {
                    const double d = (kfs[i].kf->pose_cw.center() - kfs[i - 1].kf->pose_cw.center()).norm();
                    if (std::isfinite(d) && d > 1e-6)
                        consec_steps.push_back(d);
                }
            }
            if (!consec_steps.empty())
                med_step = medianOf(std::move(consec_steps));
        }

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
                        dt_prev <= 1.2 && dt_next <= 1.2 && dt_span > 1e-6) {
                        const double alpha = std::clamp(dt_prev / dt_span, 0.0, 1.0);
                        const Eigen::Vector3d c_prev = prev.pose_cw.center();
                        const Eigen::Vector3d c_next = next.pose_cw.center();
                        const Eigen::Vector3d c_interp = (1.0 - alpha) * c_prev + alpha * c_next;
                        const double dev = (curr.pose_cw.center() - c_interp).norm();
                        const double span = (c_next - c_prev).norm();
                        if (dev > std::max(0.45 * med_step, 0.30 * span)) {
                            kfs[i].is_chord_jump = true;
                            kfs[i].flagged = true;
                        }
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
                std::vector<PnpObservation> pnp_obs;
                std::vector<uint32_t> lm_ids;
                pnp_obs.reserve(obs_to_best_lm.size());
                lm_ids.reserve(obs_to_best_lm.size());
                for (const auto& [obs_idx, lm_pair] : obs_to_best_lm) {
                    const auto lm = map_.getLandmark(lm_pair.first);
                    if (!lm)
                        continue;
                    const auto& obs = kf->observations[obs_idx];
                    pnp_obs.push_back({lm->position, obs.rig_dir, obs.pixel, obs.sensor, int(obs_idx)});
                    lm_ids.push_back(lm_pair.first);
                }
                const auto pnp = solvePnpRansac(camera_, pnp_obs, 3.5, 220, 0x524550ULL ^ uint64_t(kf->id));
                if (pnp.success && pnp.inlier_count >= 15) {
                    std::vector<PoseOnlyObs> pose_obs;
                    pose_obs.reserve(pnp_obs.size());
                    for (size_t k = 0; k < pnp_obs.size(); ++k) {
                        const auto& obs = kf->observations[pnp_obs[k].obs_index];
                        const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
                        pose_obs.push_back({pnp_obs[k].world, obs.pixel, obs.sensor, iv, !pnp.inliers[k]});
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
                    bool accept_pose = (opt.inliers >= 15 && min_nbr_ang <= 25.0);
                    if (accept_pose && post_ba_chord_repair) {
                        // Only accept a post-BA chord repair when temporal P3P has strong support
                        // and moves the keyframe significantly closer to the unflagged chord.
                        accept_pose = false;
                        if (opt.inliers >= 25) {
                            std::optional<size_t> left_ni, right_ni;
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
                                    if (new_dev < 0.65 * old_dev && old_dev > 0.25 * med_step) {
                                        accept_pose = true;
                                    }
                                }
                            }
                        }
                    }
                    if (accept_pose) {
                        kf->pose_cw = opt.pose_cw;
                        for (uint32_t oi = 0; oi < kf->landmark_ids.size(); ++oi) {
                            const uint32_t lm_id = kf->landmark_ids[oi];
                            if (lm_id == 0)
                                continue;
                            const auto lm = map_.getLandmark(lm_id);
                            Eigen::Vector2d uv;
                            if (!lm || !camera_.projectRig(kf->observations[oi].sensor, kf->pose_cw * lm->position, uv, false) ||
                                (uv - kf->observations[oi].pixel).squaredNorm() > 144.0) {
                                map_.removeObservation(kf->id, oi);
                            }
                        }
                        for (size_t k = 0; k < pose_obs.size(); ++k) {
                            if (pose_obs[k].outlier)
                                continue;
                            const uint32_t oi = pnp_obs[k].obs_index;
                            if (kf->landmark_ids[oi] == 0) {
                                map_.addObservation(kf->id, oi, lm_ids[k]);
                                if (auto lm = map_.getLandmark(lm_ids[k]))
                                    map_.updateLandmarkGeometry(*lm);
                            }
                        }
                        map_.updateCovisibility(kf->id);
                        map_.dirty_keyframes.insert(kf->id);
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
                map_.eraseKeyframe(kf->id);
                ++removed;
                LOG_WARN("Removed unrecoverable outlier keyframe {} (valid_obs={}, spike={})",
                         kfs[i].id, kfs[i].valid_obs, kfs[i].is_spike);
            }
        }
        if (repaired > 0 || removed > 0)
            map_.bumpGeometryVersion();
        return repaired + removed;
    }

    BaStats SlamEngine::finish(const std::function<void()>& on_progress,
                               const std::function<bool(SlamMap&, CameraModel&)>& on_refine_camera) {
        // Drain mapping & loop queues cooperatively while allowing UI progress updates.
        if (!config_.deterministic_ordered_mapping) {
            for (;;) {
                bool done = false;
                {
                    std::lock_guard lock(map_queue_mutex_);
                    done = (map_queue_.empty() && !mapper_busy_) || mapper_stop_;
                }
                if (done)
                    break;
                if (on_progress)
                    on_progress();
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
            }
            if (config_.enable_loop_closure) {
                for (;;) {
                    bool done = false;
                    {
                        std::lock_guard lock(loop_queue_mutex_);
                        done = (loop_queue_.empty() && reloc_bridge_queue_.empty() && !loop_busy_) || loop_stop_;
                    }
                    if (done)
                        break;
                    if (on_progress)
                        on_progress();
                    std::this_thread::sleep_for(std::chrono::milliseconds(30));
                }
            }
        }
        stopWorkers();

        BaStats stats;
        if (!(config_.final_global_ba_budget_seconds > 0.0) || stop_.stop_requested())
            return stats;

        // Stage 1: Repair isolated single-keyframe pose glitches and enrich cross-frame spatial & PlaceDB covisibility.
        (void)repairOutlierKeyframes();
        std::vector<DeferredLoopSeed> deferred_loops;
        (void)enrichSpatialCovisibility(/*allow_pnp_bridge=*/true, &deferred_loops);
        if (!deferred_loops.empty() && config_.enable_loop_closure && !stop_.stop_requested()) {
            std::sort(deferred_loops.begin(), deferred_loops.end(),
                      [](const DeferredLoopSeed& x, const DeferredLoopSeed& y) {
                          return x.opt_inliers > y.opt_inliers;
                      });
            std::vector<DeferredLoopSeed> selected_seeds;
            for (const auto& seed : deferred_loops) {
                if (selected_seeds.size() >= 8 || stop_.stop_requested())
                    break;
                bool near_applied = false;
                for (const auto& prev : selected_seeds) {
                    if (std::abs(int64_t(seed.curr_kf_id) - int64_t(prev.curr_kf_id)) < 25 &&
                        std::abs(int64_t(seed.cand_kf_id) - int64_t(prev.cand_kf_id)) < 25) {
                        near_applied = true;
                        break;
                    }
                }
                if (near_applied)
                    continue;
                selected_seeds.push_back(seed);
            }
            if (!selected_seeds.empty() && applyDeferredLoopSeeds(selected_seeds) > 0 && !stop_.stop_requested())
                (void)enrichSpatialCovisibility(/*allow_pnp_bridge=*/false);
        }
        if (on_progress)
            on_progress();

        // Stage 2: Optional post-SLAM global rig calibration refinement (intrinsics + extrinsics).
        if (on_refine_camera && !stop_.stop_requested()) {
            CameraModel refined = camera_;
            if (on_refine_camera(map_, refined))
                updateCameraModel(refined);
            if (on_progress)
                on_progress();
        }

        const auto ba_start = std::chrono::steady_clock::now();
        const double total_budget = config_.final_global_ba_budget_seconds;
        const bool opt_mono_intrinsics = !camera_.isRig() && camera_.monoCameraCount() == 1 && !camera_.isFisheye();

        auto run_global_ba_pass = [&](double budget_seconds, int max_iters, int second_pass_iters,
                                      double pre_ba_max_err_sq, bool opt_mono,
                                      double gps_sigma_m, double gimbal_sigma_deg,
                                      double initial_lambda) -> BaStats {
            BaStats pass_stats;
            if (!(budget_seconds > 0.25) || stop_.stop_requested())
                return pass_stats;

            std::vector<BaPose> ba_poses;
            std::vector<BaPoint> ba_points;
            std::vector<BaEdge> ba_edges;
            std::vector<uint32_t> ba_pose_clips;
            std::vector<BaRelRotPrior> rot_priors;
            std::vector<BaPosPrior> pos_priors;
            std::vector<BaAbsRotPrior> abs_rot_priors;
            std::vector<BaDistPrior> dist_priors;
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
                        Eigen::Vector2d uv_chk;
                        if (!camera_.projectRig(obs.sensor, okf->pose_cw * lm->position, uv_chk, false) ||
                            (uv_chk - obs.pixel).squaredNorm() > pre_ba_max_err_sq) {
                            pre_ba_outliers.emplace_back(okf_id, obs_idx);
                            continue;
                        }
                        const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
                        ba_edges.push_back({it->second, pidx, obs_idx, obs.sensor, obs.pixel, iv, false});
                    }
                }

                // Consecutive qualified IMU relative rotation priors across global keyframes.
                for (size_t i = 1; i < ordered_kfs.size(); ++i) {
                    const auto& ka = ordered_kfs[i - 1];
                    const auto& kb = ordered_kfs[i];
                    if (ka->clip_id != kb->clip_id)
                        continue;
                    if (!ka->motion.rotation_enabled || !kb->motion.rotation_enabled)
                        continue;
                    if (kb->timestamp - ka->timestamp > 1.5)
                        continue;
                    const auto interval = integrateRelativeRotation(ka->motion, kb->motion);
                    if (!interval)
                        continue;
                    const double sigma = std::max(0.004, interval->sigma_rad);
                    rot_priors.push_back({int(i - 1), int(i), interval->current_from_previous, 1.0 / (sigma * sigma)});
                }

                // Soft global GPS ENU position priors and global gimbal attitude priors (if present & verified).
                gps_fit = fitGpsSim3(ordered_kfs);
                if (gps_fit.valid && gps_sigma_m > 0.0) {
                    const double sigma_map = gps_fit.scale * gps_sigma_m;
                    const double inv_var = 1.0 / std::max(1e-8, sigma_map * sigma_map);
                    pos_priors.reserve(ordered_kfs.size());
                    for (size_t i = 0; i < ordered_kfs.size(); ++i) {
                        if (ordered_kfs[i]->motion.position_enu) {
                            pos_priors.push_back({int(i), gps_fit.mapCenter(*ordered_kfs[i]->motion.position_enu),
                                                  inv_var, 2.5});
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

            LOG_INFO("Global BA pass: {} KFs, {} pts, {} edges, {} GPS priors (med={:.2f}m, s={:.4f}), {} gimbal priors (med={:.2f}deg)",
                     ba_poses.size(), ba_points.size(), ba_edges.size(),
                     pos_priors.size(), gps_fit.valid ? gps_fit.median_err_m : 0.0, gps_fit.valid ? gps_fit.scale : 0.0,
                     abs_rot_priors.size(), gimbal_fit.valid ? gimbal_fit.median_err_deg : 0.0);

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
            double max_rig_baseline = 0.0;
            for (unsigned s = 0; s < camera_.sensorCount(); ++s) {
                if (camera_.usesSensor(s))
                    max_rig_baseline = std::max(max_rig_baseline, camera_.sensorOriginInRig(s).norm());
            }
            const bool free_scale_gauge = (!camera_.isRig() || max_rig_baseline < 1e-4) && pos_priors.size() < 10;
            const double pre_mono_scale = free_scale_gauge ? median_baseline(ba_poses) : 0.0;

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
                    ba_poses[anchor_a].fixed = true;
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
                        if (opt_mono && std::isfinite(d_ab) && d_ab > 1e-5) {
                            // Use a 1-DOF scalar baseline distance prior instead of fixing all 6 DOF of
                            // anchor_b so monocular focal refinement is not locked to the initial R_b*R_a^T.
                            const double sigma_d = std::max(1e-4, 0.01 * d_ab);
                            dist_priors.push_back({anchor_a, anchor_b, d_ab, 1.0 / (sigma_d * sigma_d)});
                        } else {
                            ba_poses[anchor_b].fixed = true;
                        }
                    }
                }
            }

            BaOptions opts;
            opts.max_iterations = max_iters;
            opts.second_pass_iterations = second_pass_iters;
            opts.huber_delta_px = 2.447;
            opts.outlier_chi2 = 5.991;
            opts.budget_seconds = budget_seconds;
            opts.reject_outliers = true;
            opts.optimize_mono_intrinsics = opt_mono;
            opts.optimize_principal_point = false;
            opts.initial_lambda = initial_lambda;

            CameraModel refined_cam = camera_;
            pass_stats = optimizeBundleAdjustment(
                camera_, ba_poses, ba_points, ba_edges, rot_priors, opts, stop_,
                opt_mono ? &refined_cam : nullptr, pos_priors, abs_rot_priors, dist_priors);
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
                        map_.dirty_keyframes.insert(kf->id);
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

        // Stage 3A: Primary full-map Global Bundle Adjustment (jointly refining monocular intrinsics when perspective).
        const double f_pre_stage3a = opt_mono_intrinsics ? camera_.monoCalibration().fx : 0.0;
        const double pass1_budget = total_budget * (opt_mono_intrinsics ? 0.68 : 0.72);
        stats = run_global_ba_pass(
            pass1_budget,
            opt_mono_intrinsics ? 80 : 32,
            opt_mono_intrinsics ? 35 : 12,
            400.0,
            opt_mono_intrinsics,
            1.5,
            3.0,
            1e-5);
        if (on_progress)
            on_progress();

        // Stage 3B: Second spatial covisibility pass + short Global BA polish using aligned rings & refined intrinsics.
        const double elapsed_1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - ba_start).count();
        const double rem_budget = total_budget - elapsed_1;
        if (stats.applied && rem_budget > 2.5 && !stop_.stop_requested()) {
            const bool focal_shifted = opt_mono_intrinsics && f_pre_stage3a > 50.0 &&
                                       std::abs(camera_.monoCalibration().fx - f_pre_stage3a) / f_pre_stage3a > 0.08;
            const size_t pass2_links = enrichSpatialCovisibility(/*allow_pnp_bridge=*/focal_shifted);
            const double rel_drop = (stats.initial_cost - stats.final_cost) / std::max(1.0, stats.initial_cost);
            const double elapsed_2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - ba_start).count();
            const double pass2_budget = total_budget - elapsed_2;
            if (pass2_budget > 1.5 && (pass2_links >= 100 || rel_drop >= 1e-3) && !stop_.stop_requested()) {
                const auto pass2 = run_global_ba_pass(
                    pass2_budget,
                    opt_mono_intrinsics ? 40 : 20,
                    opt_mono_intrinsics ? 20 : 8,
                    144.0,
                    opt_mono_intrinsics,
                    2.0,
                    4.0,
                    std::clamp(stats.final_lambda, 1e-6, 1e-2));
                if (pass2.applied) {
                    stats.iterations += pass2.iterations;
                    stats.outlier_edges += pass2.outlier_edges;
                    stats.final_cost = pass2.final_cost;
                    stats.final_lambda = pass2.final_lambda;
                    stats.budget_exhausted = pass2.budget_exhausted;
                }
            }
        }

        // Stage 3C: Repair any remaining isolated single-keyframe pose spike left behind after
        // Global BA (e.g. a loop-seam keyframe whose foreground temporal tracks were pruned during
        // live Sim3 warping) without disturbing global loop constraints, then polish briefly.
        if (stats.applied && !stop_.stop_requested() && repairOutlierKeyframes(/*post_ba_chord_repair=*/true) > 0) {
            const double elapsed_3 = std::chrono::duration<double>(std::chrono::steady_clock::now() - ba_start).count();
            const double pass3_budget = std::max(1.0, total_budget - elapsed_3);
            if (!stop_.stop_requested()) {
                const auto pass3 = run_global_ba_pass(
                    pass3_budget,
                    12,
                    6,
                    144.0,
                    /*opt_mono=*/false,
                    1.5,
                    3.0,
                    1e-5);
                if (pass3.applied) {
                    stats.iterations += pass3.iterations;
                    stats.outlier_edges += pass3.outlier_edges;
                    stats.final_cost = pass3.final_cost;
                    stats.final_lambda = pass3.final_lambda;
                    stats.budget_exhausted = pass3.budget_exhausted;
                }
            }
        }

        // Stage 4: Prune any remaining degenerate keyframes with fewer than 12 valid observations
        // so unconstrained/corrupt poses are never exported.
        {
            std::lock_guard lock(map_.mutex);
            std::vector<uint32_t> to_prune;
            for (const uint32_t id : map_.keyframe_order) {
                if (id == map_.keyframe_order.front())
                    continue;
                const auto kf = map_.getKeyframe(id);
                if (!kf || kf->erased)
                    continue;
                size_t valid = 0;
                for (size_t i = 0; i < kf->landmark_ids.size(); ++i) {
                    const uint32_t lm_id = kf->landmark_ids[i];
                    if (lm_id == 0)
                        continue;
                    if (const auto lm = map_.getLandmark(lm_id)) {
                        Eigen::Vector2d uv;
                        if (camera_.projectRig(kf->observations[i].sensor, kf->pose_cw * lm->position, uv, false) &&
                            (uv - kf->observations[i].pixel).squaredNorm() <= 144.0)
                            ++valid;
                    }
                }
                if (valid < 12)
                    to_prune.push_back(id);
            }
            if (!to_prune.empty() && map_.numKeyframes() > to_prune.size() + 3) {
                for (const uint32_t id : to_prune)
                    map_.eraseKeyframe(id);
                map_.bumpGeometryVersion();
                LOG_WARN("Pruned {} degenerate keyframe(s) with <12 valid observations after Global BA", to_prune.size());
            }
        }

        return stats;
    }

} // namespace lfs::slam::engine
