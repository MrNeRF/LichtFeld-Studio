/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "engine/camera_model.hpp"
#include "engine/geometry.hpp"
#include "engine/imu.hpp"
#include "engine/initializer.hpp"
#include "engine/map.hpp"
#include "engine/optimizer.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace lfs::slam::engine {

    enum class TrackingStatus : uint8_t {
        Initializing,
        Tracking,
        Lost,
    };

    struct EngineConfig {
        bool enable_loop_closure = true;
        bool deterministic_ordered_mapping = false;
        bool allow_load_shedding = false; // Shed keyframes/Local BA under backpressure (live causal replay only).
        double final_global_ba_budget_seconds = 10.0;
        bool enable_inertial_recovery = false;
        size_t max_local_ba_keyframes = 14;
        bool enable_soft_rig_refinement = true; // Fixed virtual views share one optical center.
        double sensor_readout_seconds = 0.0;    // Optional hardware rolling-shutter readout upper bound/seed (s).
        bool quiet_logs = false;                // Demote routine tracking/BA logs to LOG_DEBUG (e.g., bootstrap).
    };

    struct LoopReceipt {
        uint64_t closure_serial = 0;
        bool applied = false;
        uint32_t current_keyframe_id = 0;
        uint32_t candidate_keyframe_id = 0;
        double current_timestamp = 0.0;
        double candidate_timestamp = 0.0;
        uint32_t raw_matches = 0;
        uint32_t optimized_inliers = 0;
        uint32_t final_projection_matches = 0;
        double candidate_to_current_scale = 1.0;
        std::array<double, 9> candidate_to_current_rotation{};
        std::array<double, 3> candidate_to_current_translation{};
    };

    struct LiveMatchPair {
        float ref_x = 0.0f;
        float ref_y = 0.0f;
        float curr_x = 0.0f;
        float curr_y = 0.0f;
        uint8_t sensor = 0;
        bool inlier = true;
        float depth = 0.0f;
    };

    struct LiveMatchSnapshot {
        uint32_t ref_keyframe_id = 0;
        double ref_timestamp = 0.0;
        double curr_timestamp = 0.0;
        size_t total_matches = 0;
        size_t inlier_matches = 0;
        std::vector<LiveMatchPair> pairs;
    };

    struct TrackingMetrics {
        TrackingStatus status = TrackingStatus::Initializing;
        InitStatus init_status = InitStatus::None;
        uint32_t init_sharp_promotions = 0;
        bool pose_valid = false;
        bool inserted_keyframe = false;
        // Two-view initialization also promotes the earlier reference frame.
        std::optional<double> inserted_reference_timestamp;
        bool relocalized = false;
        bool imu_prior_used = false;
        uint32_t ref_keyframe_id = 0;
        SE3 pose_cw;
        size_t features = 0;
        size_t inliers = 0;
        std::vector<size_t> sensor_inliers{0, 0};
        double rmse_px = 0.0;
        double motion_track_ms = 0.0;
        double local_map_search_ms = 0.0;
        double pose_optimize_ms = 0.0;
        double relocalization_ms = 0.0;
        size_t relocalization_candidates = 0;
        size_t local_landmarks_considered = 0;
        double map_lock_wait_ms = 0.0;
    };

    namespace detail {
        // Absolute pose of a keyframe measured by P3P against landmarks mapped on an earlier pass.
        struct LoopPoseVote {
            uint32_t kf_id = 0;
            uint32_t ref_kf_id = 0;
            SE3 pose_cw;
            uint32_t inliers = 0;
            bool scale_lost = false;                          // Own landmarks share no common scale with the reference.
            std::vector<std::pair<uint32_t, uint32_t>> links; // Observation index -> reference landmark id.
        };

        struct ReanchorKeyframe {
            uint32_t id = 0;
            uint32_t clip_id = 0;
            double timestamp = 0.0;
            SE3 pose_cw;
        };

        struct ReanchorPlan {
            struct Anchor {
                uint32_t kf_id = 0;
                SE3 pose_cw;
                std::vector<size_t> votes; // Indices of the agreeing votes.
            };
            std::vector<Anchor> anchors;
            std::vector<uint32_t> stranded; // Inside a lost run but without a usable vote.
        };

        // Finds runs of keyframes that lost their map scale and that earlier passes re-localize
        // consistently. Smooth scale drift keeps a common scale and is left to the pose graph.
        [[nodiscard]] ReanchorPlan planLoopReanchors(const std::vector<ReanchorKeyframe>& keyframes,
                                                     const std::vector<LoopPoseVote>& votes);

        enum class OdometryGate : uint8_t { Pass,
                                            NeedsCorroboration,
                                            Reject };

        // Compares a proposed loop warp with what an unbroken tracked chain can have drifted. A warp that
        // exceeds only the scale allowance on a free-scale monocular map needs repeated agreement.
        [[nodiscard]] OdometryGate judgeLoopAgainstOdometry(bool rig, bool free_scale, size_t hops, double arc_len,
                                                            double median_span, double warp_rot_deg,
                                                            double warp_abs_log_s, double center_shift);
        inline constexpr int kCorroboratedLoopStreak = 4;

        // Fastest monocular scale drift per keyframe seen on tracked forward motion.
        inline constexpr double kMaxLogScaleDriftPerHop = 0.020;

        // Scale that one loop measures for its later keyframe, relative to the earlier one.
        struct LoopScaleClaim {
            int curr = 0; // Positions in keyframe order.
            int cand = 0;
            int chain = 0; // Later keyframes tracked without a seam between them share a chain.
            double log_s = 0.0;
        };
        // Marks loops that no loop nearby supports while loops before and after them agree with one
        // another on another scale. Tracked scale drifts or breaks, but does not dip and return.
        [[nodiscard]] std::vector<uint8_t> isolatedScaleDips(std::span<const LoopScaleClaim> claims);

        // Zero skips optional polish. A loop already applied to the map needs a follow-up solve.
        [[nodiscard]] double polishBaBudget(double remaining_seconds, bool loop_applied);

        // Largest frozen tracking cost a High-Res refinement may leave behind.
        [[nodiscard]] double frozenCostLimit(double pre_cost, size_t edge_count);
    } // namespace detail

    class SlamEngine {
    public:
        SlamEngine(const CameraModel& camera, EngineConfig config, std::stop_token stop);
        ~SlamEngine();

        SlamEngine(const SlamEngine&) = delete;
        SlamEngine& operator=(const SlamEngine&) = delete;

        // Track a prepared frame (with observations + quantized RootSIFT + spatial grids).
        TrackingMetrics processFrame(FrameData& frame);

        // Hybrid CUDA SE(2) KLT non-keyframe tracking interface (keeps PopSIFT + PlaceDB + BA on keyframes).
        struct KltSeedPoint {
            uint32_t landmark_id = 0;
            Eigen::Vector3d position = Eigen::Vector3d::Zero();
            Eigen::Vector2d prev_pixel = Eigen::Vector2d::Zero();
            Eigen::Vector2d init_pixel = Eigen::Vector2d::Zero();
            float init_theta = 0.0f;
            float sigma_px = 1.0f;
            int octave = 0;
            std::array<float, 3> color{0.7f, 0.7f, 0.7f};
            QuantizedDesc descriptor{};
            uint8_t sensor = 0;
        };

        struct KltSeedContext {
            SE3 prev_pose_cw;
            SE3 predicted_pose;
            std::optional<RotationPrior> rot_prior;
            std::optional<PositionPrior> pos_prior;
            std::optional<Eigen::Vector3d> gps_center;
            bool gps_valid = false;
            bool gps_uses_track = false;
            double gps_scale = 1.0;
            double gps_median_err_m = 0.0;
            uint64_t start_warp_epoch = 0;
            uint64_t start_ba_epoch = 0;
            uint32_t traj_ref_kf_id = 0;
            SE3 traj_ref_pose_before;
            bool imu_prior_used = false;
            bool use_coarse_level = false;
            size_t seed_budget = 384;
            float max_fb_err_px = 0.50f;
            std::vector<KltSeedPoint> points;
        };

        struct KltTrackedObservation {
            size_t seed_index = 0;
            Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
        };

        enum class KltCommitStatus {
            Accepted,
            LowTracked,
            PoseRejected,
            KeyframeDue,
            WarpChanged,
        };

        [[nodiscard]] bool hasLiveRigVi() const {
            // Early VI publishes this flag once the live calibration is complete.
            return camera_.isRig() && !camera_.isMultiCameraRig() &&
                   early_vi_rescaled_.load(std::memory_order_acquire);
        }
        [[nodiscard]] bool canUseKltNonKeyframe(uint32_t clip_id, uint8_t mono_camera_index) const;
        [[nodiscard]] bool hasKltTrackingSupport(uint32_t clip_id, uint8_t mono_camera_index) const;
        [[nodiscard]] bool prepareKltSeed(uint32_t clip_id, uint8_t mono_camera_index, double timestamp,
                                          const FrameMotion& motion, KltSeedContext& out,
                                          size_t max_points = 384);
        [[nodiscard]] bool commitKltFrame(FrameData& frame, const KltSeedContext& seed,
                                          std::span<const KltTrackedObservation> tracked,
                                          TrackingMetrics& metrics,
                                          bool prev_was_klt = false,
                                          KltCommitStatus* status_out = nullptr);

        // Transition to a new independent video clip inside the same unified map.
        // Non-blocking: allows pending async mapping/loop work from the previous clip to
        // continue draining in the background while immediately resetting foreground
        // continuity without clearing the map, and optionally registering a monocular
        // calibration for the new clip (returning its camera index in CameraModel).
        uint8_t beginNewClip(uint32_t clip_id, const Calibration* mono_calibration = nullptr);

        struct HighResKeyframeRequest {
            uint32_t kf_id = 0;
            uint32_t clip_id = 0;
            double timestamp = 0.0;
            double source_local_timestamp = 0.0;
            int64_t source_pts = std::numeric_limits<int64_t>::min();
            int source_width = 0;
            int source_height = 0;
            int video_stream_index = -1;
            std::filesystem::path source_video_path;
            std::filesystem::path source_image_path;
        };

        struct HighResKeyframeFeatures {
            uint32_t kf_id = 0;
            int extract_width = 0;
            int extract_height = 0;
            std::vector<Eigen::Vector2d> pixels; // Tracking-space sub-pixel coordinates
            std::vector<float> sigmas;           // Tracking-space localization sigma (px)
            std::vector<uint8_t> descriptors;    // Row-major N * 128 quantized RootSIFT
        };

        using HighResExtractFn = std::function<bool(
            const std::vector<HighResKeyframeRequest>& requests,
            std::vector<HighResKeyframeFeatures>& out_features,
            std::chrono::steady_clock::time_point deadline)>;

        struct HighResRefinementDiag {
            bool ran_ba = false;
            bool frozen_guard_evaluated = false;
            bool frozen_guard_accepted = false;
            bool committed = false;
            size_t degraded_kfs = 0;
            double pre_high3_frac = 0.0;
            double post_high3_frac = 0.0;
        };

        [[nodiscard]] HighResRefinementDiag lastHighResRefinementDiag() const {
            return last_highres_diag_;
        }

        // Test hook invoked immediately before acquiring the commit lock after Stage 3E passes all guards.
        void setHighResBeforeCommitHookForTest(std::function<void()> hook) {
            highres_before_commit_hook_ = std::move(hook);
        }

        // Drain async local mapping & loop closing threads, enrich spatial covisibility,
        // optionally refine rig calibration on the full map, and run bounded Global BA.
        BaStats finish(const std::function<void()>& on_progress = {},
                       const std::function<bool(SlamMap&, CameraModel&)>& on_refine_camera = {},
                       const HighResExtractFn& on_extract_highres = {},
                       const std::function<void(std::string_view)>& on_stage = {});

        // Update the active camera model (e.g., after post-SLAM rig refinement) and re-unproject KF bearings.
        void updateCameraModel(const CameraModel& camera);

        // Transactionally apply a refined camera model and run settling BA; if settling BA fails
        // (returns applied == false or cannot run), atomically restore camera_ and all map poses,
        // landmarks, and observation bearings/pixels.
        bool applyFinalCalibrationTransactional(
            const CameraModel& refined,
            double settle_budget_s,
            bool lock_metric_scale,
            BaStats* stats_out = nullptr,
            const std::function<BaStats(double)>& custom_settle_ba = {});

        // Apply rolling-shutter deskew derived strictly from each observation's immutable
        // raw_pixel (capturing raw_pixel once on first use, never overwriting raw_pixel).
        // When `kf_vel_world` is provided, observations linked to finite landmarks also receive
        // exact translational rolling-shutter deskew (d * exp(w_s * dt) * b_raw + v_s * dt) so
        // triangulated near-field landmarks stay consistent with full-RS rolling-shutter.json.
        size_t applyRollingShutterDeskewFromRaw(
            double readout_s,
            const std::unordered_map<uint32_t, Eigen::Vector3d>& kf_omega_rig,
            const std::unordered_map<uint32_t, Eigen::Vector3d>* kf_vel_world = nullptr);

        // Estimate per-keyframe rig center velocities in world coordinates from trajectory/keyframe
        // neighbors for translational rolling-shutter deskew.
        [[nodiscard]] std::unordered_map<uint32_t, Eigen::Vector3d> computeKeyframeWorldVelocities() const;

        // Gauss-Newton structure-only refinement of all active landmarks at fixed keyframe poses.
        void refineStructureFixedPoses();

        // Optional neural global place descriptor + metric depth prior callback (DA3METRIC-LARGE).
        // Must be registered during initialization before processing frames and MUST be thread-safe:
        // it may be invoked concurrently from the tracking thread (during initialization / bootstrap /
        // relocalization) and from the asynchronous mapping worker thread. Exceptions thrown by the
        // callback are treated as non-fatal warnings so optional neural priors never disrupt SLAM.
        struct NeuralPriorOutput {
            PlaceDatabase::NeuralSignature place_desc{};
            bool has_place = false;
            int depth_w = 0;
            int depth_h = 0;
            float canonical_to_metric = 1.0f;
            int encoder_width = 0, encoder_height = 0;
            std::vector<float> depth_m; // [depth_h * depth_w] metric depth in meters (0 = invalid/edge).
        };
        using NeuralPlaceFn = std::function<bool(uint64_t frame_id, bool need_depth, NeuralPriorOutput& out)>;
        using NeuralPlaceImageFn = std::function<bool(uint64_t frame_id, const core::Tensor& rgb,
                                                      uint8_t mono_camera_index, bool need_depth,
                                                      NeuralPriorOutput& out)>;
        [[nodiscard]] bool needsInitializerImage(uint64_t id) const {
            return (status_ == TrackingStatus::Initializing && initializer_.hasReference() &&
                    initializer_.referenceFrame().frame_id == id) ||
                   (submap_initializer_.hasReference() && submap_initializer_.referenceFrame().frame_id == id);
        }
        void setNeuralPlaceCallback(NeuralPlaceFn fn) { neural_place_fn_ = std::move(fn); }
        void setNeuralPlaceImageCallback(NeuralPlaceImageFn fn) { neural_place_image_fn_ = std::move(fn); }
        void setFinalGlobalBaBudgetSeconds(const double budget_seconds) noexcept {
            final_global_ba_budget_seconds_ =
                (std::isfinite(budget_seconds) && budget_seconds > 0.0) ? budget_seconds : 0.0;
        }
        void setSensorReadoutHint(const double readout_seconds) noexcept {
            if (std::isfinite(readout_seconds) && readout_seconds > 1e-4 && readout_seconds <= 0.10)
                config_.sensor_readout_seconds = readout_seconds;
        }

        struct RollingShutterState {
            bool calibrated = false;
            double readout_s = 0.0;          // Signed vertical readout duration (s); >0 top-to-bottom, <0 bottom-to-top.
            double residual_reduction = 0.0; // Relative rotating-frame cost reduction during RS calibration.
            uint32_t clip_id = 0;
            std::shared_ptr<const ImuMeasurements> imu_src;
            double timeshift_s = 0.0;
            Eigen::Matrix3d R_rig_imu = Eigen::Matrix3d::Identity();
            Eigen::Vector3d gyro_bias = Eigen::Vector3d::Zero();

            [[nodiscard]] std::optional<Eigen::Vector3d> sampleRigOmega(const double timestamp,
                                                                        const uint32_t query_clip_id) const {
                if (!imu_src || query_clip_id != clip_id || !std::isfinite(timestamp))
                    return std::nullopt;
                const auto w_imu = sampleAngularVelocity(*imu_src, timestamp + timeshift_s, gyro_bias, 0.008);
                if (!w_imu || !w_imu->allFinite())
                    return std::nullopt;
                const Eigen::Vector3d w_rig = R_rig_imu * (*w_imu);
                if (!w_rig.allFinite())
                    return std::nullopt;
                return w_rig;
            }
        };

        [[nodiscard]] RollingShutterState rollingShutterState() const {
            std::lock_guard lock(rs_mutex_);
            return rs_state_;
        }
        [[nodiscard]] std::optional<Eigen::Vector3d> sampleRigAngularVelocity(const double timestamp,
                                                                              const uint32_t clip_id) const {
            std::lock_guard lock(rs_mutex_);
            return rs_state_.sampleRigOmega(timestamp, clip_id);
        }

        // Lock-free query for frontend workers to defer non-keyframe cross-lens stereo matching.
        [[nodiscard]] bool isTrackingConfidently() const noexcept {
            return tracking_confident_.load(std::memory_order_acquire);
        }

        // True when direct wide-baseline stereo depth constrains metric scale on every keyframe,
        // preventing genuine scale drift so loops between trusted metric components stay rigid SE(3).
        [[nodiscard]] bool isRigidScaleLockedMetricMap() const noexcept {
            return camera_.isRig() && camera_.maxPairwiseBaseline() >= 0.10 &&
                   (early_stereo_scale_confirmed_.load(std::memory_order_acquire) ||
                    early_vi_rescaled_.load(std::memory_order_acquire));
        }

        // Centralized trusted metric-map classification across online, relocalization, and deferred loop paths.
        [[nodiscard]] bool isMetricMap() const noexcept {
            return early_vi_rescaled_.load(std::memory_order_acquire) ||
                   isRigidScaleLockedMetricMap();
        }

        // Drain pending async mapping jobs cooperatively before tearing down external callbacks.
        void drainMapping(const std::function<void()>& on_progress = {});

        // Stop background threads immediately.
        void stopWorkers();

        [[nodiscard]] const CameraModel& camera() const { return camera_; }
        [[nodiscard]] SlamMap& map() { return map_; }
        [[nodiscard]] const SlamMap& map() const { return map_; }
        [[nodiscard]] const FrameData& currentFrame() const { return curr_frame_; }
        [[nodiscard]] std::optional<Eigen::Matrix3d> predictCurrentRotation(
            double timestamp, uint32_t clip_id, const FrameMotion& motion) const;
        [[nodiscard]] uint64_t mapWarpEpoch() const;
        [[nodiscard]] LiveMatchSnapshot liveMatches() const;
        [[nodiscard]] std::vector<LoopReceipt> loopReceipts() const;

        struct GpsMetricReport {
            bool valid = false;
            bool rescaled = false;
            bool has_enu_orientation = false;
            double scale_applied = 1.0;
            double scale = 1.0;
            Eigen::Matrix3d R_map_from_enu = Eigen::Matrix3d::Identity();
            Eigen::Vector3d t_map = Eigen::Vector3d::Zero();
            double median_err_m = 0.0;
            double span_m = 0.0;
            size_t inliers = 0;
            double time_offset_s = 0.0;
            std::map<uint32_t, double> clip_time_offsets;
        };

        [[nodiscard]] size_t localBaRuns() const { return local_ba_runs_.load(std::memory_order_relaxed); }
        [[nodiscard]] size_t loopChecks() const { return loop_checks_.load(std::memory_order_relaxed); }
        [[nodiscard]] size_t loopCandidates() const { return loop_candidates_.load(std::memory_order_relaxed); }
        [[nodiscard]] size_t loopClosures() const { return loop_closures_.load(std::memory_order_relaxed); }
        [[nodiscard]] const GpsMetricReport& lastGpsMetricReport() const { return last_gps_metric_report_; }

        // Uniform metric conversion after tracking has stopped and workers have been drained.
        void rescaleWorld(double scale);
        // Reusable GPS Sim(3) fit & metric rescaling helpers shared with multi-video submap merging.
        [[nodiscard]] static GpsMetricReport fitGpsSim3OnMap(const SlamMap& map);
        [[nodiscard]] static GpsMetricReport applyGpsMetricRescalingToMap(SlamMap& map,
                                                                          const CameraModel& camera);

    private:
        struct LocalMapCandidate {
            uint32_t id = 0;
            Eigen::Vector3d pos = Eigen::Vector3d::Zero();
            Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
            QuantizedDesc desc{};
            double min_dist = 0.0;
            double max_dist = 1e6;
        };

        bool trackFromPrevious(FrameData& frame, const SE3& predicted_pose,
                               const std::optional<RotationPrior>& rot_prior,
                               TrackingMetrics& metrics,
                               const std::optional<PositionPrior>& pos_prior = std::nullopt);
        bool trackFromPreviousGpu(FrameData& frame, const std::optional<RotationPrior>& rot_prior,
                                  TrackingMetrics& metrics,
                                  const std::optional<PositionPrior>& pos_prior = std::nullopt);
        bool trackFromReferenceGpu(FrameData& frame, const std::optional<RotationPrior>& rot_prior,
                                   TrackingMetrics& metrics,
                                   const std::optional<PositionPrior>& pos_prior = std::nullopt);
        bool trackLocalMap(FrameData& frame, const std::optional<RotationPrior>& rot_prior,
                           TrackingMetrics& metrics,
                           const std::optional<PositionPrior>& pos_prior = std::nullopt,
                           bool wide_gps_search = false);
        bool relocalize(FrameData& frame, TrackingMetrics& metrics, bool* matched_recent = nullptr,
                        uint32_t* matched_kf_id = nullptr);
        bool stepIsPlausible(const SE3& pose_cw, const SE3& predicted_cw, bool imu_rot,
                             const SE3* prev_pose_override = nullptr) const;
        void runEarlyMonoIntrinsicsCalibration();
        bool runEarlyViMetricRescale();
        bool runEarlyStereoMetricRescale();
        void initEligibleStereoPairs();
        void populateStereoPartners(std::vector<Observation>& observations,
                                    const std::vector<uint8_t>& descriptors,
                                    const std::vector<Eigen::Matrix3d>& sensor_subframe_R) const;
        void triangulateKeyframeStereo(const std::shared_ptr<Keyframe>& kf, FrameData* frame_to_sync = nullptr);
        bool shouldInsertKeyframe(const FrameData& frame, size_t inliers, size_t klt_seed_count = 0,
                                  size_t frames_since_kf_override = 0) const;
        bool insertKeyframe(FrameData& frame, std::optional<uint64_t> expected_warp_epoch = std::nullopt,
                            bool stable_tracking = false);
        void buildLiveMatches(const FrameData& frame, uint32_t ref_kf_id,
                              const std::vector<std::pair<int, int>>* init_matches = nullptr);

        // Background workers
        struct MapJob {
            uint32_t kf_id = 0;
            bool pre_triangulated = false;
            uint64_t pre_triangulated_warp_epoch = 0;
            bool neural_attempted = false;
            std::shared_ptr<const core::Tensor> neural_rgb;
            uint8_t mono_camera_index = 0;
        };
        void mappingLoop();
        void processKeyframeMapping(uint32_t kf_id, bool skip_triangulation = false,
                                    uint64_t pre_tri_warp_epoch = 0, bool neural_attempted = false,
                                    const core::Tensor* neural_rgb = nullptr,
                                    uint8_t mono_camera_index = 0);
        bool invokeNeuralPlaceSafe(uint64_t frame_id, const core::Tensor* rgb,
                                   uint8_t mono_camera_index, bool need_depth,
                                   NeuralPriorOutput& out) const noexcept;
        void recordWorkerException(std::exception_ptr ep, std::string_view worker_name) noexcept;
        void rethrowWorkerErrorIfAny();
        [[nodiscard]] bool isKeyframeInTrustedMetricComponentLocked(const Keyframe& kf) const;
        [[nodiscard]] bool areEndpointsTrustedMetricLocked(uint32_t kf_a_id, uint32_t kf_b_id) const;
        [[nodiscard]] bool areEndpointsRigidScaleLockedLocked(uint32_t kf_a_id, uint32_t kf_b_id) const;
        bool preTriangulateKeyframe(uint32_t kf_id, uint64_t expected_warp_epoch);
        bool triangulateWithNeighbors(uint32_t kf_id,
                                      std::optional<uint64_t> expected_warp_epoch = std::nullopt,
                                      bool synchronous_pre_mapping = false);
        void seedMonocularDepthLandmarks(uint32_t kf_id,
                                         std::optional<uint64_t> expected_warp_epoch = std::nullopt);
        void applyNeuralPriorToKeyframe(Keyframe& kf, const NeuralPriorOutput& prior) const;
        void fuseWithNeighbors(uint32_t kf_id);
        [[nodiscard]] bool asyncRigMapping() const {
            return camera_.isRig() && !config_.deterministic_ordered_mapping;
        }
        [[nodiscard]] bool offlineRigWithFinalBA() const {
            return asyncRigMapping() && !config_.allow_load_shedding && final_global_ba_budget_seconds_ > 0.0;
        }
        void runLocalBA(uint32_t kf_id, bool lean = false);
        void runLiveGpsGlobalBA();
        void cullLandmarksAndKeyframes(uint32_t kf_id);

        struct RelocBridgeJob {
            uint32_t post_kf_id = 0;
            uint32_t pre_kf_id = 0;
            uint32_t anchor_kf_id = 0;
        };

        struct DeferredLoopSeed {
            uint32_t curr_kf_id = 0;
            uint32_t cand_kf_id = 0;
            Sim3 S_curr_from_cand;
            uint32_t raw_matches = 0;
            uint32_t opt_inliers = 0;
        };

        struct PromisingLoopCandidate {
            uint32_t curr_kf_id = 0;
            uint32_t cand_kf_id = 0;
            uint32_t fwd_inliers = 0;
        };

        // Friend hook for CPU unit tests of the private recovery steps.
        friend struct SlamEngineTestAccess;

        void loopLoop();
        void checkLoopClosure(uint32_t kf_id);
        void checkRelocBridge(const RelocBridgeJob& job);
        void applyLoopClosure(uint32_t curr_kf_id, uint32_t cand_kf_id, const Sim3& S_curr_from_cand,
                              uint32_t raw_matches, uint32_t opt_inliers, uint32_t proj_matches,
                              bool correct_poses = true, uint32_t anchor_kf_id = 0,
                              std::optional<uint64_t> expected_warp_epoch = std::nullopt);
        size_t applyDeferredLoopSeeds(const std::vector<DeferredLoopSeed>& seeds);

        void pauseMapper();
        void resumeMapper();
        void pauseLoopCloser();
        void resumeLoopCloser();
        void pauseWorkers();
        void resumeWorkers();
        size_t enrichSpatialCovisibility(bool allow_pnp_bridge = true,
                                         std::vector<DeferredLoopSeed>* loop_seeds = nullptr,
                                         double reproj_gate_px = 3.5,
                                         bool wide_baseline = false,
                                         std::vector<detail::LoopPoseVote>* pose_votes = nullptr,
                                         std::vector<PromisingLoopCandidate>* promising_loops = nullptr);
        // Component-aware multi-keyframe PnP + camera-center Sim(3) verification and transactional
        // merge for disconnected Atlas submaps and monocular loops with inconsistent query-side depths.
        size_t mergeAtlasAndVerifyMultiKfLoops(const std::vector<PromisingLoopCandidate>& promising_seeds);
        struct LensObservation {
            uint32_t kf_id = 0;
            uint32_t lm_id = 0;
            Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
            double inv_var = 1.0;
        };
        // Observations as tracked, before a bundle adjustment under one lens model drops the others.
        [[nodiscard]] std::vector<LensObservation> snapshotLensObservations();
        // Replaces an automatic radial lens by a fisheye when that clearly explains the observations better.
        bool selectMonoLensModel(const std::vector<LensObservation>& observations, double budget_seconds);
        // Puts keyframes whose local map collapsed back where earlier passes over the same place see them.
        size_t reanchorLostKeyframes(const std::vector<detail::LoopPoseVote>& votes);
        void finalizeDegenerateKeyframes(bool repair_loop_anchors);
        size_t repairOutlierKeyframes(bool post_ba_chord_repair = false,
                                      const std::unordered_set<uint32_t>& retained_loops = {});
        size_t retriangulateAndFilterMap(double reproj_gate_px = 2.0);
        BaStats refineSoftRigPerSensorPoses(double budget_seconds, bool refine_intrinsics = true,
                                            double outlier_chi2 = 5.991);
        BaStats refineHighResMonocular(const HighResExtractFn& on_extract_highres,
                                       double budget_seconds,
                                       bool opt_mono_intrinsics);

        CameraModel camera_;
        EngineConfig config_;
        // Submap finalization can adjust this budget while workers are draining.
        std::atomic<double> final_global_ba_budget_seconds_{config_.final_global_ba_budget_seconds};
        std::stop_token stop_;
        HighResRefinementDiag last_highres_diag_{};
        std::function<void()> highres_before_commit_hook_;

        SlamMap map_;
        Initializer initializer_;
        Initializer submap_initializer_;

        TrackingStatus status_ = TrackingStatus::Initializing;
        FrameData curr_frame_;
        FrameData prev_frame_;
        bool has_prev_frame_ = false;
        Eigen::Matrix<double, 6, 1> velocity_twist_ = Eigen::Matrix<double, 6, 1>::Zero(); // SE(3) twist per second
        double last_velocity_dt_ = 1.0 / 30.0;
        bool has_velocity_ = false;
        uint64_t velocity_epoch_ = 0;
        uint64_t velocity_ba_epoch_ = 0;
        uint32_t last_kf_id_ = 0;
        uint32_t last_kf_clip_id_ = 0;
        uint32_t current_clip_id_ = 0;
        bool clip_started_empty_map_ = true;
        bool clip_reloc_active_ = false;
        bool probation_from_clip_reloc_ = false;
        double last_kf_time_ = -1.0;
        size_t frames_since_kf_ = 0;
        size_t kf_post_sift_inliers_ = 0;
        uint32_t last_tracked_ref_kf_ = 0;
        size_t consecutive_lost_frames_ = 0;
        std::deque<double> recent_steps_;
        double prev_median_depth_ = 0.0;
        uint32_t reloc_probation_ = 0;
        size_t probation_traj_begin_ = 0;
        uint32_t coasted_frames_ = 0;
        uint32_t last_kf_before_loss_ = 0;
        RelocBridgeJob pending_reloc_bridge_;

        // Live feature matching snapshot (for side-by-side viewer preview).
        mutable std::mutex match_mutex_;
        LiveMatchSnapshot live_matches_;

        // Loop closure receipts & temporal covisibility consistency state.
        struct LoopConsistencyEntry {
            uint32_t query_kf_id = 0;
            uint32_t cand_kf_id = 0;
            std::vector<uint32_t> cand_group;
            int streak = 1;
            double log_scale = 0.0;
            Sim3 world_warp; // T_cand_wc * S_cur_from_cand^{-1} * T_cur_cw
        };
        mutable std::mutex receipt_mutex_;
        std::vector<LoopReceipt> loop_receipts_;
        std::vector<LoopConsistencyEntry> loop_consistency_;
        uint64_t next_loop_serial_ = 1;
        uint32_t last_loop_kf_id_ = 0;
        uint32_t last_pose_graph_warp_kf_id_ = 0;

        // Serialize seam fusion and local solves without blocking rig keyframe admission.
        std::mutex rig_mapping_mutex_;

        // Excludes offline rig publication from global warps. Never wait for
        // mapper progress while holding this mutex.
        std::mutex rig_warp_mutex_;
        uint64_t last_rig_admission_epoch_ = UINT64_MAX; // Tracking thread only.

        // Async mapping queue.
        std::mutex map_queue_mutex_;
        std::condition_variable map_queue_cv_;
        std::deque<MapJob> map_queue_;
        bool mapper_stop_ = false;
        bool mapper_pause_req_ = false;
        bool mapper_paused_ = false;
        bool mapper_busy_ = false;
        int mapper_pause_depth_ = 0;
        std::jthread mapper_thread_;

        // Async loop closing queue.
        std::mutex loop_queue_mutex_;
        std::condition_variable loop_queue_cv_;
        std::deque<uint32_t> loop_queue_;
        std::deque<RelocBridgeJob> reloc_bridge_queue_;
        std::unordered_map<uint32_t, RelocBridgeJob> pending_mapped_bridges_;
        struct ConfirmedPose {
            SE3 pose_cw;
            FrameMotion motion;
            double timestamp = 0.0;
            uint64_t frame_id = 0;
        };
        std::optional<ConfirmedPose> last_confirmed_;
        bool loop_stop_ = false;
        bool loop_pause_req_ = false;
        bool loop_paused_ = false;
        bool loop_busy_ = false;
        int loop_pause_depth_ = 0;
        std::jthread loop_thread_;

        std::atomic<size_t> local_ba_runs_{0};
        std::atomic<size_t> loop_checks_{0};
        std::atomic<size_t> loop_candidates_{0};
        std::atomic<size_t> loop_closures_{0};
        std::atomic<size_t> loop_rejections_{0};
        std::atomic<size_t> deferred_kf_insertions_{0};
        std::atomic<double> last_loop_scale_{1.0};
        std::atomic<bool> has_loop_scale_{false};
        std::atomic<size_t> processed_frames_{0};
        std::chrono::steady_clock::time_point tracking_start_time_{};
        std::chrono::steady_clock::time_point last_tracking_log_time_{};
        size_t last_tracking_log_kfs_ = 0;
        void maybeLogTrackingProgress(bool force = false);
        std::atomic<bool> tracking_confident_{false};
        std::atomic<bool> has_any_gps_telemetry_{false};
        size_t last_live_gps_ba_kfs_ = 0;
        size_t last_live_gps_ba_attempted_kfs_ = 0;
        size_t last_gps_dt_search_kfs_ = 0;
        size_t last_local_gps_fit_kfs_ = 0;
        uint64_t last_local_gps_fit_warp_epoch_ = UINT64_MAX;

        // Shared background worker exception boundary (prevents std::terminate from jthread workers).
        std::mutex worker_error_mutex_;
        std::exception_ptr worker_error_;
        std::atomic<bool> worker_failed_{false};
        std::function<void()> triangulation_before_commit_hook_;
        std::function<void()> mapper_fault_hook_;
        std::function<void()> loop_fault_hook_;

        struct StereoPairSpec {
            unsigned s1 = 0;
            unsigned s2 = 0;
            double baseline = 0.0;
        };
        std::vector<StereoPairSpec> eligible_stereo_pairs_;

        // Cached GPS/gimbal alignment anchors (guarded by map_.mutex) for live tracking & recovery.
        struct CachedGpsAnchor {
            bool valid = false;
            bool uses_gps_track = false;
            double scale = 1.0;
            Eigen::Matrix3d R_map_from_enu = Eigen::Matrix3d::Identity();
            Eigen::Vector3d t_map = Eigen::Vector3d::Zero();
            double time_offset_s = 0.0;
            std::vector<std::pair<uint32_t, double>> clip_time_offsets;
            double median_err_m = 0.0;
            double span_m = 0.0;
            [[nodiscard]] Eigen::Vector3d mapCenter(const Eigen::Vector3d& p_enu) const {
                return scale * (R_map_from_enu * p_enu) + t_map;
            }
            [[nodiscard]] double timeOffsetFor(const uint32_t clip_id, const FrameMotion& motion) const {
                if (!motion.gps_track)
                    return 0.0;
                for (const auto& [cid, dt] : clip_time_offsets) {
                    if (cid == clip_id)
                        return dt;
                }
                return 0.0;
            }
        };
        GpsMetricReport last_gps_metric_report_;
        struct CachedGimbalAnchor {
            bool valid = false;
            Eigen::Matrix3d R_map_from_enu = Eigen::Matrix3d::Identity();
            double median_err_deg = 0.0;
            [[nodiscard]] Eigen::Matrix3d priorRcw(const Eigen::Matrix3d& R_enu_cam) const {
                return (R_map_from_enu * R_enu_cam).transpose();
            }
        };
        CachedGpsAnchor live_gps_anchor_;
        CachedGimbalAnchor live_gimbal_anchor_;
        bool early_mono_calibrated_ = false;
        int early_mono_calib_passes_ = 0;
        double early_mono_initial_fx_ = 0.0;
        std::unordered_set<uint32_t> atlas_submap_roots_;
        std::unordered_set<uint32_t> unscaled_submap_roots_;
        NeuralPlaceFn neural_place_fn_;
        NeuralPlaceImageFn neural_place_image_fn_;
        std::atomic<bool> mono_metric_scale_initialized_{false};
        std::atomic<bool> early_vi_rescaled_{false};
        size_t next_early_vi_kf_attempt_ = 25;
        std::atomic<bool> early_stereo_scale_confirmed_{false};
        int early_stereo_rescale_passes_ = 0;
        std::atomic<bool> early_stereo_warned_{false};
        [[nodiscard]] bool shouldDeferCrossSensorWideRig() const {
            return camera_.isRig() && camera_.maxPairwiseBaseline() >= 0.10 &&
                   camera_.hasOverlappingRigSensors() &&
                   !early_stereo_scale_confirmed_.load(std::memory_order_acquire) &&
                   !early_stereo_warned_.load(std::memory_order_acquire) &&
                   !early_vi_rescaled_.load(std::memory_order_acquire);
        }
        struct LiveViState {
            bool valid = false;
            uint32_t clip_id = 0;
            std::shared_ptr<const ImuMeasurements> imu_src;
            double timeshift_s = 0.0;
            double gyro_med_deg = 0.15;
            Eigen::Matrix3d R_rig_imu = Eigen::Matrix3d::Identity();
            Eigen::Vector3d gyro_bias = Eigen::Vector3d::Zero();
            Eigen::Vector3d accel_bias = Eigen::Vector3d::Zero();
            Eigen::Vector3d gravity_world = Eigen::Vector3d(0.0, 0.0, -9.80665);
        };
        struct LocalMapMatchEntry {
            uint32_t obs_idx = 0;
            uint32_t lm_id = 0;
            int32_t dot = 0;
            uint32_t cand_idx = 0;
        };
        struct LocalMapPartitionScratch {
            std::vector<LocalMapMatchEntry> matches;
            std::vector<uint32_t> visible_lms;
        };
        // One active coordinate system (GPS ENU or visual map), guarded by map_.mutex.
        struct LocalKeyframeGrid {
            using Cell = std::array<int, 3>;
            struct Hash {
                size_t operator()(const Cell& c) const noexcept {
                    return uint32_t(c[0]) * 73856093u ^ uint32_t(c[1]) * 19349663u ^ uint32_t(c[2]) * 83492791u;
                }
            };
            std::unordered_map<Cell, std::unordered_set<uint32_t>, Hash> cells;
            std::unordered_map<uint32_t, Cell> locations;
            std::vector<std::pair<uint32_t, double>> gps_offsets;
            double width = 0;
            bool gps = false;
            uint64_t generation = 0;
            uint64_t warp_epoch = 0;
        } local_grid_;
        std::vector<uint32_t> local_grid_candidates_;
        bool keyframeGpsLocked(const Keyframe& kf) const;
        const std::vector<uint32_t>& nearbyKeyframesLocked(const Eigen::Vector3d& center, double radius, bool gps);
        std::vector<LocalMapPartitionScratch> local_map_partitions_;
        std::vector<uint32_t> local_map_obs_lm_;
        std::vector<uint32_t> local_map_obs_cand_;
        std::vector<int32_t> local_map_obs_dot_;
        std::vector<uint32_t> local_map_touched_obs_;
        std::vector<uint32_t> local_map_seen_lm_gen_;
        uint32_t local_map_seen_gen_ = 0;

        LiveViState live_vi_state_;
        mutable std::mutex rs_mutex_;
        RollingShutterState rs_state_;
    };

    namespace detail {
        [[nodiscard]] double fixedDepthScale(double measured, double relative_mad, double gauge);
        [[nodiscard]] std::vector<uint32_t> recoveryCandidates(
            const std::vector<PlaceDatabase::Candidate>& neural, const std::vector<PlaceDatabase::Candidate>& visual,
            const std::vector<uint32_t>& recent);
        [[nodiscard]] std::vector<int> spatialDepthSeeds(const std::array<int, 80>& cells, size_t budget);

        struct LoopScaleInterval {
            int lo_idx = 0;
            int hi_idx = 0;
            double abs_log_s = 0.0;
        };

        // Computes the cumulative per-node |log(scale)| envelope across deferred loop seeds.
        // Parallel seeds covering overlapping trajectory spans share a single cluster max so
        // redundant corridor edges do not inflate the bound; only distinct sequential/chained
        // loops with significant scale drift (> 1.35x) sum their maxima (capped at log(64)).
        [[nodiscard]] double computeCompoundLoopScaleBound(std::vector<LoopScaleInterval> intervals);
    } // namespace detail

} // namespace lfs::slam::engine
