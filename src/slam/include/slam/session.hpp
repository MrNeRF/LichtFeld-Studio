/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <core/error.hpp>
#include <core/nn/models/anycalib_default.hpp>
#include <core/nn/models/da3_default.hpp>
#include <core/tensor.hpp>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <io/capture_range.hpp>
#include <io/loader.hpp>
#include <io/video/video_color.hpp>
#include <memory>
#include <mutex>
#include <optional>
#include <slam/capture_mask.hpp>
#include <slam/covisibility.hpp>
#include <slam/gravity_alignment.hpp>
#include <slam/recording.hpp>
#include <slam/throughput.hpp>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace lfs::slam {

    class CaptureSource;

    enum class DepthMethod : uint8_t { Automatic,
                                       Learned,
                                       None };
    DepthMethod depthMethodFromString(std::string_view value);
    const char* depthMethodName(DepthMethod value);
    enum class SurfaceConsolidationMode : uint8_t { Off,
                                                    On };
    SurfaceConsolidationMode surfaceConsolidationModeFromString(std::string_view value);
    const char* surfaceConsolidationModeName(SurfaceConsolidationMode value);

    enum class SlamPhase : uint8_t {
        Idle = 0,
        Opening = 1,
        Initializing = 2,
        Tracking = 3,
        LoopClosure = 4,
        Refining = 5,
        Colorizing = 6,
        Finished = 7,
        Stopped = 8,
        Error = 9,
    };
    inline const char* slamPhaseName(const SlamPhase phase) noexcept {
        switch (phase) {
        case SlamPhase::Idle:
            return "idle";
        case SlamPhase::Opening:
            return "opening";
        case SlamPhase::Initializing:
            return "initializing";
        case SlamPhase::Tracking:
            return "tracking";
        case SlamPhase::LoopClosure:
            return "loop_closure";
        case SlamPhase::Refining:
            return "refining";
        case SlamPhase::Colorizing:
            return "colorizing";
        case SlamPhase::Finished:
            return "finished";
        case SlamPhase::Stopped:
            return "stopped";
        case SlamPhase::Error:
            return "error";
        }
        return "idle";
    }

    // Ordinary video tracking only. Rig, panorama and LiDAR sessions use separate engines.
    [[nodiscard]] inline int submapWorkers(const size_t clip_count, const double duration,
                                           const io::CaptureRange& range, const bool realtime,
                                           const int requested, const double start_timestamp) {
        const int workers = requested == 0 ? static_cast<int>(std::min<size_t>(4, clip_count))
                                           : std::clamp(requested, 1, 4);
        return !realtime && workers >= 2 && start_timestamp <= 0.0 && range.isDefault(duration) &&
                       (clip_count >= 2 || duration >= 20.0)
                   ? workers
                   : 1;
    }

    struct Options {
        std::filesystem::path video;
        std::vector<std::filesystem::path> videos; // Optional explicit multi-video list (N >= 1); falls back to `video` when empty.
        std::filesystem::path calibration;
        std::optional<PackedFisheyeSource> packed_fisheye;
        bool assume_equirectangular = false;
        std::filesystem::path work_directory;                      // Optional per-run directory for Capture working files.
        std::filesystem::path camera_image_directory;              // Persistent GUI camera images; empty for headless tracking.
        std::filesystem::path depth_weights;                       // DA3METRIC-LARGE .lfw weights for monocular and dual-fisheye rig depth.
        std::filesystem::path calib_weights;                       // AnyCalib .lfw weights for uncalibrated startup camera intrinsics.
        int depth_tokens = core::nn::models::kDa3ProductionTokens; // Requested DA3 patch-token budget.
        std::string decoder = "auto";                              // auto, software, nvdec; fallback is reported.
        CameraVendor camera_vendor = CameraVendor::Auto;
        std::string color_matrix = "legacy"; // legacy swscale default, bt601, bt709.
        int processing_width = 1920;
        double target_fps = 30;
        bool realtime = false;
        bool deterministic_ordered_mapping = false; // Run mapping/loop closure synchronously on the tracking thread for reproducible tests.
        bool use_orientation = true;
        bool gravity_leveling = true; // Presentation/export only; never changes tracker coordinates.
        bool progressive_depth = true;
        double final_drain_budget_seconds = 30; // Optional EOF admissions; zero is unbounded.
        bool feature_overlap = true;            // Fresh extraction and cross-lens SIFT match on the bounded feature worker.
        size_t pipeline_queue_capacity = 4;     // Decode and feature FIFO slots per stage; 1 is lock-step.
        bool no_dense = false;                  // Skip progressive and EOF depth; tracking and sparse map only.
        io::video::VideoColorOptions color{};   // Shared input video color conversion policy.
        bool save_camera_images = false;        // Explicit camera-image capture. no_dense clears camera_image_directory unless this is set.
        int feature_extract_width = 0;          // 0 uses processing_width. SIFT downsample; calibration stays at processing_width.
        int sift_octaves = 4;
        int sift_filter_max_extrema = 4000;
        bool sift_pipeline_overlap = true;                 // Decode/preprocess/detect on separate CUDA streams and PopSift jobs.
        bool tracker_cpu_affinity = false;                 // Pin the decoder/SIFT worker so mapping/tracking cores stay free.
        DepthMethod depth_method = DepthMethod::Automatic; // Resolves to Learned (DA3METRIC-LARGE) whenever !no_dense.
        bool learned_depth_refinement = true;              // Image-supported local refinement of learned depth, agreement gated.
        int learned_depth_refinement_sources = 5;
        bool learned_depth_refinement_diverse = true;
        bool learned_depth_refinement_pyramid = true;
        std::string surface_policy = "balanced";
        SurfaceConsolidationMode surface_consolidation = SurfaceConsolidationMode::On;
        double final_sparse_ba_budget_seconds = 85; // Bounded EOF sparse GBA; 0 disables.
        std::string depth_calibration = "scale";    // affine: z' = a*z+b. scale: z' = a*z, b = 0.
        std::string depth_view_gate = "permissive"; // strict, median (no p90), or permissive.
        double bulk_publish_interval = 0.2;
        double sparse_publish_interval = 0.033;               // Minimum wall seconds between sparse viewport snapshots; zero publishes every pair.
        bool render_live_preview = true;                      // Render CPU feature/match flow preview overlays (disabled in headless CLI).
        int parallel_submap_workers = 0;                      // 0=auto (parallel for offline multi-video), 1=sequential, 2..4=parallel submap workers.
        bool auto_order_clips = true;                         // Fast multi-video pre-scan (timestamps/GPS/PlaceDB) to order overlapping clips.
        double rig_display_interval_s = 0.5;                  // Periodic rig display sample interval.
        int rig_face_size = 512;                              // Rectified cubemap face extent for dual-fisheye depth & export.
        size_t maximum_frames = 0;                            // Optional frame limit; zero means the entire source.
        double start_timestamp = 0;                           // Original source time; zero starts at the beginning.
        io::CaptureRange range;                               // Shared time trim, excluded spans, and density rule.
        std::shared_ptr<const CaptureSource> capture_source;  // Reuse the open panorama timeline while its source is unchanged.
        std::shared_ptr<const CaptureMaskSpec> capture_masks; // Optional unified valid-pixel masks used in tracking, BA, colorization & export.
        bool auto_dynamic_mask = false;                       // Optional pre-tracking & pre-depth dynamic-object and operator/tripod masking for single-lens captures (off by default).
        bool ignore_sky = true;                               // Strictly SLAM-internal sky keypoint filtering via DA3 sky head; never exported to 3DGS masks/.
        bool operator_mask = true;                            // Find and mask the person carrying a dual-fisheye rig before calibration.
        std::filesystem::path trajectory_output_dir;          // Optional directory for TUM trajectory exports (trajectory.txt / trajectory_floorplan.txt).
        std::filesystem::path floorplan_path;                 // Optional 2D architectural floorplan PNG for metric localization.
        double floorplan_resolution = 0.01;                   // Meters per floorplan pixel.
        // Thread-safe notification only; scene mutations remain on the GUI thread.
        std::function<void()> on_update;
        bool ordered_offline_reconstruction = false; // Iteration-limited BA and final-map depth admission for offline mono.

        void resolveDepthDefaults() {
            if (depth_method == DepthMethod::None)
                no_dense = true;
            if (no_dense) {
                depth_method = DepthMethod::None;
                return;
            }
            if (depth_method == DepthMethod::Automatic)
                depth_method = DepthMethod::Learned;
            if (depth_weights.empty())
                depth_weights = core::nn::models::defaultDa3WeightsPath();
        }
    };

    // Copies tracking-budget fields onto the process-wide GPU SIFT extractor
    // and decoder/tracker affinity flags.
    void applyTrackingBudget(const Options& options);

    // Tracking-only clears weights, disables progressive depth, and clears
    // camera_image_directory unless save_camera_images is set.
    void applyTrackingSessionOptions(Options& options);

    // Live rectified-face inventory is enabled whenever rig depth is active.
    inline bool liveDepthInventoryEnabled(const Options& options) {
        return !options.no_dense && options.depth_method != DepthMethod::None;
    }

    // Sparse map copies follow bulk_publish_interval. A new keyframe or depth
    // exposure does not by itself copy the whole map or rebuild every view.
    inline bool sparseMapPublishDue(bool force, bool points_valid, double seconds_since_bulk, double interval) {
        return force || !points_valid || seconds_since_bulk >= interval;
    }

    enum class ObservationOrigin : uint8_t { Unknown,
                                             Sequential,
                                             Loop,
                                             LocalGeometry };
    struct ObservationLink {
        uint64_t observation_id = 0, track_id = 0;
        uint64_t chain_id_a = 0, chain_id_b = 0;
        uint32_t keyframe_a = 0, keyframe_b = 0;
        uint32_t keypoint_a = 0, keypoint_b = 0;
        ObservationOrigin origin = ObservationOrigin::Unknown;
        float empirical_weight = 1.f; // Projection/residual proxy, not calibrated covariance.
        float image_sigma_px = 0;
        glm::dmat2 rectified_covariance{0}; // Mean of the two endpoint confidence proxies; not calibrated covariance.
        glm::dmat2 endpoint_covariance_a{0}, endpoint_covariance_b{0};
        uint8_t quality_flags = 0;
    };

    struct FrameTiming {
        double inertial_recovery_ms = 0, relocalization_ms = 0, inertial_recovery_interval = 0;
        bool inertial_recovery_attempted = false, inertial_recovery_succeeded = false;
        size_t relocalization_candidates = 0;
        size_t frame = 0;
        double source_timestamp = 0;
        uint64_t source_available_ns = 0, decoded_ns = 0, tracking_started_ns = 0;
        uint64_t feature_started_ns = 0, features_ready_ns = 0;
        bool feature_on_decode_worker = false;
        uint64_t pose_published_ns = 0, viewport_consumed_ns = 0, viewport_publish_started_ns = 0;
        uint64_t viewport_sparse_finished_ns = 0, viewport_surface_finished_ns = 0;
        size_t waiting_selected_frames = 0, decoded_source_frames = 0;
        double decode_ms = 0, conversion_ms = 0, video_preview_ms = 0;
        double feature_ms = 0, cross_lens_match_ms = 0, tracking_ms = 0, map_lock_wait_ms = 0;
        double track_lock_hold_ms = 0, motion_track_ms = 0, bow_track_ms = 0, robust_track_ms = 0;
        double local_map_search_ms = 0, pose_optimize_ms = 0, update_last_frame_ms = 0;
        size_t backend_inliers = 0, local_landmarks_considered = 0;
        size_t bounded_visible_landmarks = 0, full_visible_landmarks = 0;
        double bounded_support_ratio = 0, bounded_spatial_ratio = 0;
        bool bounded_association_used = false, association_fell_back = false;
        size_t viewport_batch_size = 0;
        double publish_ms = 0, jpeg_ms = 0, preview_ms = 0, processing_ms = 0;
        double rig_snapshot_ms = 0, rig_pose_publication_ms = 0, rig_anchor_refresh_ms = 0;
        double rig_covisibility_ms = 0, rig_provenance_ms = 0, rig_jpeg_stats_ms = 0;
        double rig_map_lock_wait_ms = 0, rig_point_publication_ms = 0;
        double session_lock_wait_ms = 0, snapshot_copy_ms = 0;
        double rig_sparse_publication_ms = 0, rig_image_preparation_ms = 0, rig_view_publication_ms = 0;
        double foreground_ms = 0;
        size_t features = 0, inliers = 0;
        bool tracked = false, hardware = false;
        uint64_t map_version = 0;
    };

    // Measured detections remain immutable when a pose or an anchor position
    // changes. Snapshots share these arrays; landmark retirement publishes a
    // replacement set without changing observations held by the depth worker.
    struct DepthAnchorObservations {
        std::vector<uint64_t> observation_ids;
        std::vector<uint64_t> physical_observation_ids;
        std::vector<uint32_t> landmark_ids, keypoint_indices;
        std::vector<glm::dvec3> observed_bearings;
    };

    struct ProjectedDepthAnchor {
        uint32_t landmark_id = 0;
        uint64_t source_physical_observation_id = 0;
        glm::dvec3 world{0};
    };

    // Real 2D feature measurement linked to a triangulated SLAM landmark ID for COLMAP track export.
    struct SparseFeatureObservation {
        double x = 0.0; // 0-indexed pixel center x in the reference pixel frame (width x height).
        double y = 0.0; // 0-indexed pixel center y in the reference pixel frame (width x height).
        uint64_t landmark_id = 0;
    };

    struct SparseFeatureObservations {
        int width = 0;  // Reference pixel width for (x, y); 0 falls back to sample/snapshot image_width.
        int height = 0; // Reference pixel height for (x, y); 0 falls back to sample/snapshot image_height.
        std::vector<SparseFeatureObservation> observations;
    };

    struct CameraSample {
        double timestamp = 0;
        glm::dmat3 rotation{1}; // Camera-to-world; +X right, +Y down, +Z forward.
        glm::dvec3 center{0};
        bool starts_segment = false;
        uint32_t id = 0;
        uint64_t pair_index = 0;
        uint64_t sample_revision = 0, pose_revision = 0;
        uint64_t snapshot_ns = 0;
        uint32_t spanning_root_id = UINT32_MAX;
        bool is_slam_keyframe = false;
        std::optional<uint64_t> nearest_slam_pair_index;
        std::filesystem::path image_path;
        std::filesystem::path depth_image_path;
        std::filesystem::path depth_fusion_image_path;
        std::filesystem::path source_image_path; // Original native file on disk for image sequences.
        std::filesystem::path source_mask_path;  // Original native mask file on disk for image sequences.
        uint32_t source_video_index = 0;         // Clip index for multi-video captures.
        uint64_t source_frame_index = 0;         // Global CaptureSource frame index (used for CaptureMaskSpec lookup).
        uint64_t source_frame_uid = UINT64_MAX;  // Full 64-bit worker/frame UID (UINT64_MAX = fallback to clip/id).
        std::filesystem::path source_video_path; // Per-sample native video path for multi-video captures.
        double source_local_timestamp = -1.0;    // Per-clip local presentation timestamp (seconds; < 0 if unset).
        int source_display_rotation = -1;        // >= 0 overrides Snapshot::display_rotation for heterogeneous clips.
        int source_image_width = 0, source_image_height = 0;
        int64_t source_pts = std::numeric_limits<int64_t>::min();
        float sharpness = -1.0f; // Precomputed COMBINED sharpness score (< 0 = unset).
        int video_stream_index = -1;
        int image_width = 0, image_height = 0;
        unsigned lens_index = 0;
        double fx = 0, fy = 0, cx = 0, cy = 0; // Optional per-lens frustum intrinsics, in image pixels.
        double theta_max_rad = 0;              // Optional calibrated half-FOV limit (radians) for fisheye lenses.
        int colmap_model_id = 0;               // Optional per-camera native COLMAP model id (e.g. 5=OPENCV_FISHEYE, 10=THIN_PRISM_FISHEYE).
        std::vector<double> colmap_params;     // Optional per-camera native COLMAP parameters at native resolution.
        int colmap_width = 0, colmap_height = 0;
        core::Tensor native_valid_mask; // Optional immutable CPU uint8 [H,W] native-resolution validity mask.
        // Optional per-frame layers for source_frame_index, composed over native_valid_mask when it is written.
        std::shared_ptr<const CaptureMaskSpec> capture_masks;
        bool depth_rectified = false;           // Explicit calibrated perspective input; never infer this from frustum intrinsics.
        unsigned depth_view_index = 0;          // Stable physical lens/direction for depth admission spacing.
        unsigned depth_image_quarter_turns = 0; // Network input only; predictions return to this camera's original pixel/basis convention.
        bool depth_image_up_available = false;
        glm::dvec3 depth_image_up{0};
        std::string depth_image_up_reason;
        core::Tensor depth_valid_mask; // Optional immutable CPU uint8 [H,W], zero outside the physical lens domain.
        core::Tensor depth_anchors;    // Consistent live observations in this camera's optical frame.
        core::Tensor image_rgb;        // Immutable small RGB image; captured once, no decoder seek.
        // Immutable CPU HWC uint8 source image for boundary-driven depth inference
        // layouts. All stable faces of one physical exposure share this
        // tensor handle; rectified face views use image_rgb.
        core::Tensor physical_rgb;
        uint64_t map_version = 0;
        std::shared_ptr<const DepthAnchorObservations> depth_observations;
        // Real 2D feature tracks (in this view's image pixel space) for bidirectional COLMAP track export.
        std::shared_ptr<const SparseFeatureObservations> sparse_observations;
        // Separate immutable map-projection evidence for depth admission.
        std::shared_ptr<const std::vector<ProjectedDepthAnchor>> projected_depth_anchors;
        // Extra SLAM keyframe exposures support measured links without consuming the
        // original periodic depth-admission clock.
        bool periodic_depth_sample = true;
        // Rolling-shutter kinematics in this camera's frame at mid-frame exposure.
        glm::dvec3 omega_camera{0.0};    // Instantaneous angular velocity (rad/s).
        glm::dvec3 velocity_camera{0.0}; // Instantaneous camera-center velocity (world_units/s).
        bool has_omega_camera = false;
        bool has_velocity_camera = false;
        bool omega_from_gyro = false;
        const DepthAnchorObservations& depthObservations() const {
            static const DepthAnchorObservations empty;
            return depth_observations ? *depth_observations : empty;
        }
    };

    // Row-major 4x4 camera-to-world, OpenCV axes. Same matrix ScenePublisher
    // writes to node.world_transform from CameraSample.rotation/center.
    inline std::array<double, 16> cameraToWorldRowMajor(const CameraSample& camera) {
        std::array<double, 16> matrix{};
        matrix[15] = 1;
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col)
                matrix[row * 4 + col] = camera.rotation[col][row];
            matrix[row * 4 + 3] = camera.center[row];
        }
        return matrix;
    }

    struct TrackedCameraPose {
        uint32_t id = 0;
        double timestamp = 0;
        glm::dmat3 rotation{1};
        glm::dvec3 center{0};
        bool starts_segment = false;
        uint32_t source_video_index = 0;
        double source_local_timestamp = -1.0;
        int64_t source_pts = std::numeric_limits<int64_t>::min();
        int source_image_width = 0;
        int source_image_height = 0;
        int source_display_rotation = -1;
        float sharpness = -1.0f;
        std::filesystem::path source_image_path;
        std::filesystem::path source_mask_path;
        glm::dvec3 omega_camera{0.0};
        glm::dvec3 velocity_camera{0.0};
        bool has_omega_camera = false;
        bool has_velocity_camera = false;
        bool omega_from_gyro = false;
    };

    // Persistent ordered rows. Writers copy only search paths; readers can
    // query revisions without materializing the full vector used by bulk APIs.
    template <typename T>
    class RevisionedBuffer {
        struct Node;
        using Link = std::shared_ptr<const Node>;
        struct Node {
            uint64_t key, revision, newest;
            size_t count;
            std::shared_ptr<const T> value;
            Link left, right;
            Node(uint64_t k, uint64_t r, std::shared_ptr<const T> v, Link l, Link h)
                : key(k), revision(r), newest(std::max({r, l ? l->newest : 0, h ? h->newest : 0})), count(size_t(bool(v)) + (l ? l->count : 0) + (h ? h->count : 0)), value(std::move(v)), left(std::move(l)), right(std::move(h)) {}
        };
        Link root_;
        mutable std::mutex cache_mutex_;
        mutable std::shared_ptr<const std::vector<T>> cache_;

        static uint64_t priority(uint64_t key) {
            key += 0x9e3779b97f4a7c15ULL;
            key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
            key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
            return key ^ (key >> 31);
        }
        static Link put(const Link& node, uint64_t key, uint64_t revision, std::shared_ptr<const T> value) {
            if (!node)
                return std::make_shared<Node>(key, revision, std::move(value), nullptr, nullptr);
            if (key == node->key)
                return std::make_shared<Node>(key, revision, std::move(value), node->left, node->right);
            if (key < node->key) {
                auto left = put(node->left, key, revision, std::move(value));
                if (priority(left->key) > priority(node->key)) {
                    auto right = std::make_shared<Node>(node->key, node->revision, node->value, left->right, node->right);
                    return std::make_shared<Node>(left->key, left->revision, left->value, left->left, std::move(right));
                }
                return std::make_shared<Node>(node->key, node->revision, node->value, std::move(left), node->right);
            }
            auto right = put(node->right, key, revision, std::move(value));
            if (priority(right->key) > priority(node->key)) {
                auto left = std::make_shared<Node>(node->key, node->revision, node->value, node->left, right->left);
                return std::make_shared<Node>(right->key, right->revision, right->value, std::move(left), right->right);
            }
            return std::make_shared<Node>(node->key, node->revision, node->value, node->left, std::move(right));
        }
        template <typename Fn>
        static void visit(const Link& node, uint64_t since, uint64_t first, const Fn& fn) {
            if (!node || node->newest <= since)
                return;
            if (node->key >= first) {
                visit(node->left, since, first, fn);
                if (node->revision > since)
                    fn(node->key, node->value.get(), node->revision);
            }
            visit(node->right, since, first, fn);
        }

    public:
        RevisionedBuffer() = default;
        RevisionedBuffer(const RevisionedBuffer& other) : root_(other.root_) {}
        const T* find(uint64_t key) const {
            auto node = root_.get();
            while (node && node->key != key)
                node = (key < node->key ? node->left : node->right).get();
            return node ? node->value.get() : nullptr;
        }
        void upsert(uint64_t key, T value, uint64_t revision) {
            assert(revision > 0);
            root_ = put(root_, key, revision, std::make_shared<const T>(std::move(value)));
            cache_.reset();
        }
        void erase(uint64_t key, uint64_t revision) {
            if (!find(key))
                return;
            root_ = put(root_, key, revision, nullptr);
            cache_.reset();
        }
        template <typename Fn>
        void changesSince(uint64_t since, const Fn& fn) const { visit(root_, since, 0, fn); }
        template <typename Fn>
        void from(uint64_t first, const Fn& fn) const { visit(root_, 0, first, fn); }
        size_t size() const { return root_ ? root_->count : 0; }
        bool empty() const { return size() == 0; }
        const T& back() const {
            assert(!empty());
            auto node = root_.get();
            while (true) {
                if (node->right && node->right->count)
                    node = node->right.get();
                else if (node->value)
                    return *node->value;
                else
                    node = node->left.get();
            }
        }
        const std::vector<T>& materialized() const {
            std::lock_guard lock(cache_mutex_);
            if (!cache_) {
                auto rows = std::make_shared<std::vector<T>>();
                rows->reserve(size());
                from(0, [&](uint64_t, const T* value, uint64_t) {
                    if (value)
                        rows->push_back(*value);
                });
                cache_ = std::move(rows);
            }
            return *cache_;
        }
        auto begin() const { return materialized().begin(); }
        auto end() const { return materialized().end(); }
    };

    struct CovisibilityRow {
        uint64_t pair_index = 0;
        double timestamp = 0;
        unsigned slam_keyframe_id = 0;
        RevisionedBuffer<CovisibilityNeighbour> neighbours;

        CovisibilityKeyframe materialized() const {
            CovisibilityKeyframe row{pair_index, timestamp, slam_keyframe_id, neighbours.materialized()};
            std::sort(row.neighbours.begin(), row.neighbours.end(), [](const auto& a, const auto& b) {
                return a.shared_landmarks != b.shared_landmarks ? a.shared_landmarks > b.shared_landmarks
                                                                : a.pair_index < b.pair_index;
            });
            return row;
        }
    };

    struct KeyframeSampleSnapshot {
        uint64_t revision = 0;
        RevisionedBuffer<CameraSample> samples; // Ordered by source pair, then lens.
    };

    struct KeyframeSampleChanges {
        uint64_t revision = 0;
        std::vector<CameraSample> samples;
    };

    struct CovisibilityChanges {
        uint64_t revision = 0;
        std::vector<CovisibilityKeyframe> keyframes;
        std::vector<uint64_t> removed_pair_indices;
    };

    struct LiveCameraUpdate {
        size_t frame = 0;
        uint64_t map_version = 0;
        glm::dmat3 rotation{1};
        glm::dvec3 center{0};
    };

    struct GeoReferenceInfo {
        bool valid = false;
        double origin_lat_deg = 0.0;
        double origin_lon_deg = 0.0;
        double origin_alt_m = 0.0; // WGS84 ellipsoidal height (m).
        glm::dmat3 R_enu_from_world{1.0};
        glm::dvec3 t_enu_from_world{0.0};
        bool rtk_pgo_applied = false;
        size_t rtk_factors_used = 0;
        size_t gnss_samples_parsed = 0;
        size_t gnss_matched_keyframes = 0;
        int max_fix_quality = 0;
        double rtk_fixed_fraction = 0.0;
        double median_hrms_m = 0.0;
        double alignment_residual_m = 0.0;
    };

    struct RigSystemTelemetry {
        bool available = false;
        size_t message_count = 0;
        bool lidar_time_sync_seen = false;
        bool lidar_time_sync_all_ok = true;
        size_t lidar_time_sync_false_count = 0;
        std::string lidar_model;
        bool has_lidar_temp = false;
        double lidar_temp_min_c = 0.0;
        double lidar_temp_max_c = 0.0;
        std::string project_name;
        bool has_timezone_offset = false;
        int timezone_offset_min = 0;
        uint64_t state_init_start_ns = 0;
        uint64_t state_init_end_ns = 0;
        bool rtk_rtcm_ever_received = false;
        int rtk_max_sats = 0;
        bool has_rtk_hrms = false;
        double rtk_min_hrms_m = 0.0;
        std::vector<std::string> warnings;
    };

    enum class SubmapWorkerState : uint8_t {
        Queued = 0,
        Tracking = 1,
        Done = 2,
        Merging = 3,
        Failed = 4,
        Cancelled = 5,
    };
    inline const char* submapWorkerStateName(const SubmapWorkerState state) noexcept {
        switch (state) {
        case SubmapWorkerState::Queued:
            return "queued";
        case SubmapWorkerState::Tracking:
            return "tracking";
        case SubmapWorkerState::Done:
            return "done";
        case SubmapWorkerState::Merging:
            return "merging";
        case SubmapWorkerState::Failed:
            return "failed";
        case SubmapWorkerState::Cancelled:
            return "cancelled";
        }
        return "queued";
    }

    struct SubmapWorkerStatus {
        uint32_t clip_index = 0;
        uint32_t chunk_index = 0;
        std::string clip_label;
        int take_group_index = -1;
        std::string take_label;
        SubmapWorkerState state = SubmapWorkerState::Queued;
        float progress = 0.0f;
        size_t frames_processed = 0;
        size_t keyframes = 0;
        double median_reproj_px = 0.0;
        size_t rot_priors = 0;
        size_t orphan_submaps = 0;
        bool has_attitude = false;
        bool empty_warning = false;
        bool high_reproj_warning = false;
        std::string warning_text;
    };

    struct ActiveLandmarkSample {
        uint32_t id = 0;
        std::array<float, 3> position{0.0f, 0.0f, 0.0f};
        uint8_t lens_index = 0;
        uint16_t track_length = 0;
        float parallax_deg = 0.0f;
    };

    struct MergeDiagnostics {
        struct Clip {
            size_t non_kf = 0, fallback = 0;
            bool rejected_intrinsics = false;
        };
        struct Verification {
            size_t verified = 0, matched = 0;
            bool low() const { return matched >= 32 && verified * 20 < matched; }
        };
        std::array<Verification, 2> verification{};
        std::vector<std::pair<uint32_t, Clip>> clips;
        bool depth_requested = false;
        std::vector<double> seam_errors, scales;
        size_t pruned = 0;
        std::vector<uint32_t> disconnected_ids, empty_ids;
        size_t non_kf = 0, refined = 0, bridged = 0, fallback = 0;
        double median_error = 0;
        size_t ba_runs = 0, ba_applied = 0, rejected_cameras = 0;
        double solver_seconds = 0, budget_seconds = 0;
        std::vector<double> focal_lengths;
    };

    struct SubmapMergeSummary {
        MergeDiagnostics diagnostics;
        bool valid = false;
        size_t submaps_total = 0;
        size_t submaps_merged = 0;
        size_t submaps_disconnected = 0;
        size_t submaps_empty = 0;
        size_t submaps_failed = 0;
        size_t submaps_cancelled = 0;
        size_t seam_matches = 0;
        std::vector<std::string> disconnected_clip_names;
        std::vector<std::string> empty_clip_names;
        std::vector<std::string> failed_clip_names;
        size_t fused_landmarks = 0;
        bool global_ba_applied = false;
        bool global_ba_budget_exhausted = false;
        double merge_seconds = 0.0;
    };

    // Worker-local seconds, independent of which submap is being displayed.
    struct SubmapTimeline {
        std::vector<double> keyframe_timestamps;
        std::vector<std::pair<double, double>> fit_trace; // (time, reprojection error in pixels)
    };

    struct Snapshot {
        GravityAlignment gravity_alignment; // All geometry stays raw; consumers apply outputAlignment once.
        bool gravity_leveling = true;       // Output control only. Estimation is identical in both arms.
        glm::dmat3 outputAlignment() const { return gravityOutputRotation(gravity_alignment, gravity_leveling); }
        double inertial_recovery_ms = 0, relocalization_ms = 0, inertial_recovery_interval = 0;
        bool inertial_recovery_attempted = false, inertial_recovery_succeeded = false;
        size_t inertial_recovery_attempts = 0, inertial_recoveries = 0, relocalization_candidates = 0;
        uint64_t revision = 0, depth_revision = 0, pose_revision = 0;
        uint64_t map_version = 0, bulk_revision = 0, depth_map_version = 0;
        uint64_t map_warp_epoch = 0, depth_warp_epoch = 0;
        uint64_t source_available_ns = 0, pose_published_ns = 0;
        uint64_t depth_completed_ns = 0;
        double depth_source_timestamp = 0, depth_work_source_timestamp = 0;
        bool running = false, paused = false;
        SlamPhase phase = SlamPhase::Idle;
        double startup_progress = 0.0;
        OperatorMaskStatus operator_mask_status = OperatorMaskStatus::Off;
        std::string state = "Idle", message, error, calibration_source;
        std::string orientation_status = "No orientation samples";
        bool centered_principal_point = false;
        ThroughputSnapshot throughput{};
        size_t frames = 0, tracked_frames = 0, lost_frames = 0, features = 0, inliers = 0, keyframes = 0, map_points = 0;
        size_t masked_keypoints_rejected = 0;
        size_t masked_keypoints_in_mask = 0;
        size_t sky_masked_keypoints = 0;
        float sky_fraction = 0.0f;
        size_t orientation_samples = 0, orientation_predictions = 0;
        size_t acceleration_predictions = 0;
        double timestamp = 0, duration = 0, rmse = 0, processing_ms = 0;
        double progress_start_time = 0.0, progress_end_time = -1.0;
        double lidar_rmse_m = 0;
        double reprojection_median_px = 0;
        double reprojection_rms_px = 0;
        double feature_ms = 0, tracking_ms = 0, publish_ms = 0;
        double decode_ms = 0, conversion_ms = 0, map_lock_wait_ms = 0, jpeg_ms = 0;
        double jpeg_ms_median = 0, jpeg_ms_mean = 0, jpeg_ms_p95 = 0;
        size_t jpeg_encodes = 0, jpeg_failures = 0, jpeg_copies = 0;
        double jpeg_copy_ms_median = 0, jpeg_copy_ms_mean = 0, jpeg_copy_ms_p95 = 0;
        double track_lock_hold_ms = 0, motion_track_ms = 0, bow_track_ms = 0, robust_track_ms = 0;
        double local_map_search_ms = 0, pose_optimize_ms = 0, update_last_frame_ms = 0;
        size_t backend_inliers = 0, bounded_association_frames = 0, association_fallback_frames = 0;
        size_t local_landmarks_considered = 0, provenance_dropped = 0;
        size_t bounded_visible_landmarks = 0, full_visible_landmarks = 0;
        double bounded_support_ratio = 0, bounded_spatial_ratio = 0;
        bool bounded_association_used = false, association_fell_back = false;
        uint64_t provenance_schema = 0, sequential_identity_hash = 0, loop_identity_hash = 0, local_geometry_identity_hash = 0;
        size_t sequential_records = 0, loop_records = 0, local_geometry_records = 0, sequential_chains = 0;
        double startup_seconds = 0, optimization_drain_seconds = 0, final_depth_drain_seconds = 0;
        double required_drain_seconds = 0;
        double final_ba_seconds = 0;
        bool final_ba_attempted = false, final_ba_applied = false;
        std::string final_ba_status;
        size_t final_ba_iterations = 0;
        double final_ba_initial_cost = 0, final_ba_final_cost = 0;
        double rolling_shutter_readout_s = 0.0;          // Calibrated signed vertical readout time (s); >0 top-to-bottom.
        double rolling_shutter_residual_reduction = 0.0; // Relative rotating-frame cost reduction during RS calibration.
        size_t waiting_selected_frames = 0, peak_waiting_selected_frames = 0;
        size_t camera_images_written = 0, preview_ring_retained = 0, depth_views_refreshed = 0;
        size_t decoded_source_frames = 0, hardware_frames = 0, software_frames = 0;
        size_t color_converted_frames = 0, hw_to_cpu_transfers = 0;
        double hdr_tonemap_init_seconds = 0.0, hdr_tonemap_seconds = 0.0, hdr_tonemap_readback_seconds = 0.0;
        std::string color_conversion_backend = "none";
        size_t depth_pending_views = 0, depth_updates = 0, stale_depth_results = 0;
        size_t learned_depth_refinement_attempts = 0, learned_depth_refinement_skipped = 0;
        size_t depth_dependency_version_matches = 0, depth_dependency_version_failures = 0;
        size_t viewport_queue_overflows = 0;
        bool hardware_decode = false, decoder_fallback = false, depth_surface_stale = false;
        bool depth_surface_map_version_compatible = false;
        uint64_t depth_surface_compatible_map_version = 0;
        bool fisheye = false, loop_detection_enabled = false, loop_ba_running = false;
        size_t loop_checks = 0, loop_candidates = 0, loop_closures = 0, local_ba_runs = 0, relocalizations = 0;
        double image_rmse = 0;
        bool has_orientation = false;
        glm::dquat orientation{1, 0, 0, 0}; // Recorded optical attitude; fusion requires capture qualification.
        std::array<double, 4> radial_distortion{};
        std::array<double, 2> tangential_distortion{};
        core::Tensor points, colors;                            // Immutable CPU float32 [N,3] world points and RGB.
        core::Tensor point_normals;                             // Optional CPU float32 [N,3] outward unit normals for sparse landmarks.
        core::Tensor point_track_lengths;                       // Optional CPU int32 [N] observation counts for sparse landmarks.
        core::Tensor point_parallax_deg;                        // Optional CPU float32 [N] max triangulation parallax (deg) for sparse landmarks.
        std::shared_ptr<const std::vector<uint64_t>> point_ids; // Optional landmark IDs [N] parallel to points for COLMAP track export.
        core::Tensor depth_points, depth_colors, depth_normals; // Inferred surface samples, separate from tracking landmarks.
        core::Tensor depth_reflectivity;                        // Optional CPU float32 [N] normalized LiDAR reflectivity in [0, 1].
        core::Tensor visual_points, visual_colors;              // BA-refined far-field visual landmarks (Zone-B sidecar).
        GeoReferenceInfo geo_reference;
        RigSystemTelemetry rig_telemetry;
        size_t depth_point_count = 0, depth_views = 0, depth_total = 0, depth_accepted = 0;
        bool fusion_rebuilt = false;
        double fusion_rebuild_seconds = 0;
        bool surface_consolidation = false;
        size_t surface_consolidation_points_moved = 0;
        size_t surface_consolidation_coherent_points = 0;
        size_t surface_consolidation_bimodal_points = 0;
        size_t surface_consolidation_clamped_radii = 0;
        size_t surface_consolidation_minor_mode_removed = 0;
        size_t surface_consolidation_free_space_removed = 0;
        size_t surface_carving_see_through_removed = 0;
        size_t surface_carving_tube_removed = 0;
        double surface_carving_seconds = 0;
        size_t surface_carving_peak_extra_bytes = 0;
        double surface_carving_tube_radius = 0;
        double surface_carving_height = 0;
        bool surface_carving_height_valid = false;
        double surface_carving_clearance = 0;
        size_t surface_carving_views = 0;
        std::string surface_carving_up_source;
        std::string surface_carving_tube_radius_source;
        size_t surface_consolidation_peak_extra_bytes = 0;
        double surface_consolidation_median_radius = 0;
        double surface_consolidation_radius_percentile = 0;
        double surface_consolidation_cell_side = 0;
        double surface_consolidation_seconds = 0;
        size_t depth_memory_rectified_rgb_bytes = 0, depth_memory_raw_depth_bytes = 0;
        size_t depth_memory_accepted_depth_bytes = 0, depth_memory_learned_payload_bytes = 0;
        size_t depth_memory_refinement_bytes = 0, depth_memory_fusion_bytes = 0;
        size_t depth_memory_keyframe_preview_bytes = 0, depth_memory_total_bytes = 0;
        size_t depth_memory_cached_views = 0, depth_memory_evicted_views = 0;
        double depth_seconds = 0;
        std::string depth_message, depth_error;
        std::vector<CameraSample> cameras;                                     // Optimized keyframes plus the live camera.
        std::vector<CameraSample> depth_cameras;                               // Calibrated perspective samples of a rig; raw lens cameras stay above.
        std::shared_ptr<const std::vector<CameraSample>> depth_cameras_shared; // Shared COW backing for live snapshots.
        std::vector<CameraSample> tracked_rig_cameras;                         // Per-sensor BA-refined tracked instants for multi-camera rig export.
        int image_width = 0, image_height = 0;
        int display_rotation = 0; // Clockwise from sensor pixels to presentation.
        int source_image_width = 0, source_image_height = 0;
        std::filesystem::path source_video_path;
        bool equirectangular = false;
        std::vector<std::filesystem::path> source_video_paths;
        io::video::VideoColorOptions tracking_color{};
        std::shared_ptr<const io::video::VideoStreamColorTable> resolved_video_colors;
        std::optional<PackedFisheyeSource> packed_fisheye;
        size_t active_video_index = 0;
        size_t video_count = 1;
        bool parallel_submap_active = false;
        int followed_submap_index = -1;
        int requested_submap_index = -1;
        std::string followed_submap_label;
        std::string followed_submap_state;
        size_t followed_submap_loop_closures = 0;
        std::vector<std::pair<double, double>> followed_submap_loop_arcs;
        std::shared_ptr<const SubmapTimeline> followed_submap_timeline;
        double followed_submap_timestamp = 0.0;
        double followed_submap_duration = 0.0;
        bool live_camera_is_ghost = false;
        std::vector<ActiveLandmarkSample> active_tracked_landmarks;
        std::vector<SubmapWorkerStatus> submap_workers;
        SubmapMergeSummary submap_merge_summary;
        std::vector<int> clip_take_group_indices;
        std::vector<std::string> clip_take_labels;
        std::string source_color_matrix = "legacy";
        double fx = 0, fy = 0, cx = 0, cy = 0;
        core::Tensor preview; // Immutable CPU uint8 HWC RGB, owned by this snapshot.
        core::Tensor preview_right;
        core::Tensor preview_ref;       // Clean Reference KF frame for hold-R blink (left / mono).
        core::Tensor preview_ref_right; // Clean Reference KF frame for hold-R blink (right lens).
        uint64_t preview_revision_left = 0;
        uint64_t preview_revision_right = 0;
        uint64_t preview_ref_revision_left = 0;
        uint64_t preview_ref_revision_right = 0;
        uint64_t preview_source_frame_left = 0;
        uint64_t preview_source_frame_right = 0;
        bool has_preview_source_frame_left = false;
        bool has_preview_source_frame_right = false;
        uint8_t preview_source_lens_left = 0;
        uint8_t preview_source_lens_right = 1;
        unsigned lens_count = 1;
        std::array<int64_t, 2> source_pts{};
        int64_t pair_skew_ns = 0;
        std::vector<size_t> lens_inliers{0, 0};
        std::vector<size_t> lens_features{0, 0};
        // Verified loop closures as (from_time_s, to_time_s).
        std::vector<std::pair<double, double>> loop_arcs;
        std::vector<CameraSample> trajectory;            // Tracked camera history.
        std::vector<ObservationLink> observation_links;  // Auxiliary provenance, captured before fusion.
        std::vector<uint32_t> depth_admission_keyframes; // Monocular sequential endpoints, independent of the bounded row log.
        std::shared_ptr<const RevisionedBuffer<CovisibilityRow>> covisibility;
        uint64_t covisibility_revision = 0;
        std::shared_ptr<const KeyframeSampleSnapshot> keyframe_samples;
        // Tracking-only rig snapshots share history and copy only the live tail.
        bool separate_camera_history = false;
        std::shared_ptr<const RevisionedBuffer<TrackedCameraPose>> trajectory_history;
        // Masks and per-clip frame numbering for tracked single-lens frames, which carry no mask of their own.
        std::shared_ptr<const CaptureMaskSpec> capture_masks;
        std::vector<SourceFrameClock> source_clocks;

        const std::vector<CameraSample>& displayCameras() const {
            return separate_camera_history && keyframe_samples ? keyframe_samples->samples.materialized() : cameras;
        }
        std::vector<CameraSample> trajectorySamples() const {
            if (!trajectory_history)
                return trajectory;
            std::vector<CameraSample> result;
            result.reserve(trajectory_history->size() + trajectory.size());
            for (const auto& pose : *trajectory_history) {
                CameraSample sample;
                sample.id = pose.id;
                sample.timestamp = pose.timestamp;
                sample.rotation = pose.rotation;
                sample.center = pose.center;
                sample.starts_segment = pose.starts_segment;
                sample.source_video_index = pose.source_video_index;
                sample.source_local_timestamp = pose.source_local_timestamp;
                sample.source_pts = pose.source_pts;
                sample.source_image_width = pose.source_image_width;
                sample.source_image_height = pose.source_image_height;
                sample.source_display_rotation = pose.source_display_rotation;
                sample.sharpness = pose.sharpness;
                sample.source_image_path = pose.source_image_path;
                sample.source_mask_path = pose.source_mask_path;
                sample.omega_camera = pose.omega_camera;
                sample.velocity_camera = pose.velocity_camera;
                sample.has_omega_camera = pose.has_omega_camera;
                sample.has_velocity_camera = pose.has_velocity_camera;
                sample.omega_from_gyro = pose.omega_from_gyro;
                result.push_back(std::move(sample));
            }
            result.insert(result.end(), trajectory.begin(), trajectory.end());
            return result;
        }
    };

    void updateKeyframeSamples(Snapshot& state, std::vector<CameraSample> samples);
    void patchKeyframeSamples(Snapshot& state, std::vector<CameraSample> changed);
    void updateCovisibility(Snapshot& state, std::shared_ptr<const std::vector<CovisibilityKeyframe>> rows);
    void patchCovisibilityEdges(Snapshot& state, const std::vector<CovisibilityEdgeChanges>& changed,
                                const std::vector<uint64_t>& removed_pairs);
    void patchCovisibility(Snapshot& state, std::vector<CovisibilityKeyframe> changed,
                           const std::vector<uint64_t>& removed_pairs);

    enum class DatasetExportPhase { Preparing,
                                    Images,
                                    Masks,
                                    Undistort,
                                    Writing };
    using DatasetExportProgress = std::function<void(DatasetExportPhase, size_t, size_t)>;

    struct DatasetExportOptions {
        bool binary = true;
        bool undistort = false;
        DatasetExportProgress progress;
        std::optional<io::video::VideoColorOptions> color; // Defaults to Snapshot::tracking_color.
        // Placement in the gravity-aligned output coordinates (translation, rotation, uniform scale).
        std::optional<glm::dmat4> output_transform;
        std::stop_token stop;
    };

    struct DatasetFrameSelectionOptions {
        bool enabled = false;               // False preserves all keyframes (backward-compatible default).
        bool sharp_only = true;             // Drop frames below min_sharpness_ratio * median_sharpness.
        float min_sharpness_ratio = 0.80f;  // Relative sharpness floor (0.0..1.5; default 0.80).
        bool spatial_select = true;         // Sharpness-prioritized spatial-angular overlap selection.
        float max_overlap_pct = 70.0f;      // Spatial-angular overlap cutoff (0..100%; lower = sparser/more distinct).
        size_t target_max_frames = 0;       // Optional explicit frame count override (0 = derive from target_export_fps / default_export_fps).
        float default_export_fps = 2.0f;    // Default video extraction rate in fps when target_max_frames == 0 and target_export_fps == 0.
        float target_export_fps = 0.0f;     // Explicit video extraction rate in fps (0 = use default_export_fps; >0 = duration * target_export_fps, no frame cap).
        bool use_tracked_trajectory = true; // Select post-hoc across all BA-resolved tracked frames when available.
        bool exact_operator_masks = false;  // Refine only final dataset frames with an off-grid operator prompt.
    };

    struct DatasetFrameProposal {
        std::vector<size_t> proposed_by_clip;
        std::vector<uint32_t> selected_camera_ids; // Chronologically ordered selected CameraSample::id values.
        size_t total_keyframes = 0;                // Total candidate frames (or rig pairs for multi-lens rigs).
        size_t proposed_keyframes = 0;             // Surviving proposed frames (or rig pairs).
        size_t blurry_rejected = 0;                // Rejected by sharp_only threshold.
        size_t spatial_rejected = 0;               // Rejected by spatial-angular overlap / target budget.
        float median_sharpness = 0.0f;             // Median optical Laplacian sharpness score across all candidates.
        size_t auto_target_frames = 0;             // Computed Auto or explicit-FPS target count for video captures (0 if non-video).
        size_t total_tracked_frames = 0;           // Total tracked frames in the candidate pool.
        double tracked_duration_sec = 0.0;         // Total tracked video duration in seconds across clips (0 if non-video).
    };

    class Session {
    public:
        Session();
        ~Session();
        Session(const Session&) = delete;
        Session& operator=(const Session&) = delete;
        void start(const Options& options);
        void pause(bool paused);
        void stop();
        void releaseFinishedResources();
        void setFollowedSubmap(int chunk_index);
        [[nodiscard]] int followedSubmap() const noexcept;
        bool interruptFinalDrain(int signal);
        std::shared_ptr<const Snapshot> depthSnapshot() const;
        std::shared_ptr<const Snapshot> snapshot() const;
        std::vector<FrameTiming> frameTimings() const;
        std::vector<LiveCameraUpdate> takeViewportPoses(size_t through_frame) const;
        void recordViewportConsumption(size_t frame, size_t batch_size = 1, uint64_t publish_started_ns = 0,
                                       uint64_t sparse_finished_ns = 0, uint64_t surface_finished_ns = 0) const;
        void recordSurfaceConsumption(uint64_t depth_revision) const;
        [[nodiscard]] DatasetFrameProposal proposeDatasetKeyframes(
            const DatasetFrameSelectionOptions& options) const;
        // Returns the eligible dataset candidate camera pool matching proposeDatasetKeyframes().
        [[nodiscard]] std::vector<CameraSample> datasetCandidateCameras(
            bool use_tracked_trajectory = true) const;
        void exportColmap(const std::filesystem::path& output_dir,
                          size_t max_points = 4000000,
                          const DatasetFrameSelectionOptions& frame_selection = {},
                          const DatasetExportOptions& options = {},
                          std::vector<core::param::CameraMaskSpec>* out_camera_masks = nullptr) const;

        struct InMemoryDatasetResult {
            io::LoadResult load_result;
            size_t camera_count = 0;
            size_t point_count = 0;
            size_t mask_count = 0;
            std::filesystem::path staging_root;
            std::vector<core::param::CameraMaskSpec> camera_masks;
        };
        // Zero-copy in-memory SLAM -> 3DGS handoff payload bypassing disk COLMAP .bin/.ply round-trip.
        // max_points == 0 uses geometry/confidence-aware pruning without an artificial flat point cap.
        [[nodiscard]] InMemoryDatasetResult buildInMemoryDataset(
            const std::filesystem::path& image_cache_dir = {},
            size_t max_points = 0,
            const DatasetFrameSelectionOptions& frame_selection = {},
            const DatasetExportProgress& progress = {},
            bool persist_dataset = false,
            const std::optional<glm::dmat4>& output_transform = std::nullopt,
            std::stop_token stop = {}) const;
        uint64_t poseRevision() const;
        std::vector<CovisibilityKeyframe> covisibility() const;
        CovisibilityChanges covisibilityChanges(uint64_t since_revision = 0) const;
        // Inclusive source-pair cursor; zero returns every published display sample.
        std::vector<CameraSample> keyframeSamples(uint64_t since_pair_index = 0) const;
        KeyframeSampleChanges keyframeSampleChanges(uint64_t since_revision = 0) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    // Validates CLI --camera-mask specifications against the resolved SLAM capture layout and
    // builds a frozen CaptureMaskSpec snapshot ready for Session::start.
    [[nodiscard]] lfs::Result<std::shared_ptr<const CaptureMaskSpec>>
    buildSlamCaptureMasks(const Options& options,
                          std::span<const core::param::CameraMaskSpec> camera_masks);
} // namespace lfs::slam
