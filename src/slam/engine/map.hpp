/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "engine/camera_model.hpp"
#include "engine/geometry.hpp"
#include "engine/imu.hpp"
#include "engine/place_db.hpp"
#include "features.hpp"

#include <Eigen/Core>
#include <array>
#include <core/tensor.hpp>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace lfs::slam::engine {

    struct Observation {
        Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
        // Immutable original measured pixel coordinate preserved across rolling-shutter
        // estimation, VI recalibration, and camera model updates (Astra-3 P1).
        Eigen::Vector2d raw_pixel = Eigen::Vector2d::Zero();
        bool has_raw_pixel = false;
        double observation_row_norm = 0.0; // Centered normalized row (raw_pixel.y / H - 0.5).
        Eigen::Vector3d bearing_sensor = Eigen::Vector3d::UnitZ();
        Eigen::Vector3d rig_origin = Eigen::Vector3d::Zero();
        Eigen::Vector3d rig_dir = Eigen::Vector3d::UnitZ();
        float sigma_px = 1.0f;
        float angle_deg = 0.0f;
        int octave = 0;
        uint8_t sensor = 0;
        uint32_t physical_group = 0;
        uint32_t raw_index = 0; // index into original extracted keypoints of sensor
        std::array<float, 3> color{0.65f, 0.65f, 0.65f};
        int32_t stereo_partner = -1; // optional cross-lens matched obs index in same frame

        void captureRawPixel() noexcept {
            if (!has_raw_pixel && pixel.allFinite()) {
                raw_pixel = pixel;
                has_raw_pixel = true;
            }
        }
        [[nodiscard]] const Eigen::Vector2d& immutableRawPixel() const noexcept {
            return has_raw_pixel ? raw_pixel : pixel;
        }
    };

    // Flat CSR 2D spatial acceleration grid (2 allocations per sensor, cache-friendly).
    struct SpatialGrid {
        static constexpr int kCols = 64;
        static constexpr int kRows = 48;
        static constexpr int kCells = kCols * kRows;

        int width = 1;
        int height = 1;
        double inv_cell_w = 1.0;
        double inv_cell_h = 1.0;
        std::array<uint32_t, kCells + 1> offsets{};
        std::vector<uint32_t> indices;

        void build(const std::vector<Observation>& obs, unsigned sensor, int img_w, int img_h);

        template <typename Fn>
        void queryRadius(double u, double v, double radius, Fn&& fn) const {
            if (indices.empty())
                return;
            const int min_cx = std::clamp(int(std::floor((u - radius) * inv_cell_w)), 0, kCols - 1);
            const int max_cx = std::clamp(int(std::floor((u + radius) * inv_cell_w)), 0, kCols - 1);
            const int min_cy = std::clamp(int(std::floor((v - radius) * inv_cell_h)), 0, kRows - 1);
            const int max_cy = std::clamp(int(std::floor((v + radius) * inv_cell_h)), 0, kRows - 1);
            for (int cy = min_cy; cy <= max_cy; ++cy) {
                const int row_base = cy * kCols;
                for (int cx = min_cx; cx <= max_cx; ++cx) {
                    const uint32_t begin = offsets[row_base + cx];
                    const uint32_t end = offsets[row_base + cx + 1];
                    for (uint32_t k = begin; k < end; ++k) {
                        fn(indices[k]);
                    }
                }
            }
        }
    };

    struct FrameData {
        uint64_t frame_id = 0;
        uint32_t clip_id = 0;
        uint8_t mono_camera_index = 0;
        double timestamp = 0.0;
        double source_local_timestamp = 0.0;
        int64_t source_pts = std::numeric_limits<int64_t>::min();
        int video_stream_index = -1;
        std::filesystem::path source_video_path;
        std::filesystem::path source_image_path;
        std::filesystem::path source_mask_path;
        int display_rotation = 0;
        int source_image_width = 0, source_image_height = 0;
        float sharpness = -1.0f;
        std::vector<Observation> observations;
        std::vector<uint8_t> descriptors; // observations.size() * 128 quantized RootSIFT
        std::vector<SpatialGrid> grids = std::vector<SpatialGrid>(2);
        void ensureGridCount(const size_t n) {
            if (grids.size() < n)
                grids.resize(n);
        }
        SpatialGrid& gridForSensor(const unsigned s) {
            ensureGridCount(size_t(s) + 1);
            return grids[s];
        }
        std::vector<uint32_t> landmark_ids; // 0 = unmapped
        SE3 pose_cw;
        bool pose_valid = false;
        uint32_t ref_keyframe_id = 0;
        FrameMotion motion;
        // Optional per-sensor sub-frame gyro rotation R_cam_s(t_frame_s)_from_cam_s(t_ref_local_s)
        // for asynchronous multi-camera rigs whose nearest frames differ by up to half a frame period.
        std::vector<Eigen::Matrix3d> sensor_subframe_R;
        // Immutable RGB thumbnail/frame captured at tracking admission for optional async neural priors.
        // Stored as shared_ptr<const Tensor> to preserve nothrow move/swap of FrameData and Initializer.
        std::shared_ptr<const core::Tensor> neural_rgb;

        [[nodiscard]] const uint8_t* descRow(size_t i) const {
            return descriptors.data() + i * kRootSiftDim;
        }
    };

    enum class LinkOrigin : uint8_t {
        Sequential = 0,
        Loop = 1,
        LocalGeometry = 3,
    };

    struct ProvenanceLink {
        uint64_t observation_id = 0;
        uint64_t chain_id = 0;
        uint32_t kf_a = 0;
        uint32_t kf_b = 0;
        uint32_t obs_a = 0;
        uint32_t obs_b = 0;
        LinkOrigin origin = LinkOrigin::Sequential;
        float sigma_a = 1.0f;
        float sigma_b = 1.0f;
    };

    struct Keyframe {
        uint32_t id = 0;
        uint64_t frame_id = 0;
        uint32_t clip_id = 0;
        uint8_t mono_camera_index = 0;
        double timestamp = 0.0;
        double source_local_timestamp = 0.0;
        int64_t source_pts = std::numeric_limits<int64_t>::min();
        int video_stream_index = -1;
        std::filesystem::path source_video_path;
        std::filesystem::path source_image_path;
        std::filesystem::path source_mask_path;
        int display_rotation = 0;
        int source_image_width = 0, source_image_height = 0;
        float sharpness = -1.0f;
        SE3 pose_cw;
        std::vector<SE3> sensor_poses_cw;               // Optional soft-rig refined world-to-sensor poses per sensor.
        std::vector<Eigen::Matrix3d> sensor_subframe_R; // Optional per-sensor sub-frame gyro rotation.
        std::vector<Observation> observations;
        std::vector<uint8_t> descriptors;
        std::vector<SpatialGrid> grids = std::vector<SpatialGrid>(2);
        void ensureGridCount(const size_t n) {
            if (grids.size() < n)
                grids.resize(n);
        }
        SpatialGrid& gridForSensor(const unsigned s) {
            ensureGridCount(size_t(s) + 1);
            return grids[s];
        }
        std::vector<uint32_t> landmark_ids; // 0 = unmapped
        PlaceDatabase::Signature place_sig{};
        PlaceDatabase::NeuralSignature neural_place_sig{};
        bool has_neural_place_sig = false;
        std::vector<float> obs_mono_depth; // Per-observation monocular metric depth in meters (0 = invalid/edge).
        bool has_mono_depth = false;
        std::vector<float> canonical_depth;
        double inference_fx = 0.0, inference_fy = 0.0;
        double inference_metric_factor = 1.0;
        // Cached GPS ENU position for the last queried clip time offset (guarded by SlamMap::mutex).
        mutable bool cached_gps_enu_valid = false;
        mutable bool cached_gps_enu_has_value = false;
        mutable double cached_gps_enu_dt = std::numeric_limits<double>::quiet_NaN();
        mutable Eigen::Vector3d cached_gps_enu = Eigen::Vector3d::Zero();
        // Independent unit conversion set by metric initialization and Sim(3)
        // gauge changes. Zero means the component has no metric observation.
        double map_units_per_meter = 0.0;
        double encoder_scale_x = 1.0, encoder_scale_y = 1.0;
        void refreshDepthScale(const Calibration& cal) {
            if (!has_mono_depth || canonical_depth.empty() || inference_fx <= 0 || inference_fy <= 0)
                return;
            // DA3 averages the two focal lengths after encoder resizing.
            const double factor = inference_metric_factor * (cal.fx * encoder_scale_x + cal.fy * encoder_scale_y) /
                                  (inference_fx * encoder_scale_x + inference_fy * encoder_scale_y);
            if (!(factor > 0) || !std::isfinite(factor))
                return;
            obs_mono_depth.resize(canonical_depth.size());
            for (size_t i = 0; i < canonical_depth.size(); ++i)
                obs_mono_depth[i] = float(canonical_depth[i] * factor);
        }
        FrameMotion motion;

        uint32_t spanning_parent = 0;
        uint32_t spanning_root = 1;
        std::unordered_set<uint32_t> spanning_children;
        std::unordered_set<uint32_t> loop_edges;
        std::unordered_map<uint32_t, uint32_t> covisibility;
        std::vector<std::pair<uint32_t, uint32_t>> ordered_covisibles;
        uint64_t landmark_revision = 0;
        bool erased = false;
        bool loop_anchor = false;
        bool compacted = false;

        void compactStorage() {
            if (compacted)
                return;
            // Loop verification, relocalization and final BA still use the feature
            // rows and grids. RGB and masks are not owned by historical keyframes.
            descriptors.shrink_to_fit();
            sensor_poses_cw.shrink_to_fit();
            sensor_subframe_R.shrink_to_fit();
            obs_mono_depth.shrink_to_fit();
            canonical_depth.shrink_to_fit();
            ordered_covisibles.shrink_to_fit();
            grids.shrink_to_fit();
            observations.shrink_to_fit();
            landmark_ids.shrink_to_fit();
            for (auto& g : grids)
                g.indices.shrink_to_fit();
            compacted = true;
        }

        [[nodiscard]] const uint8_t* descRow(size_t i) const {
            return descriptors.data() + i * kRootSiftDim;
        }
        [[nodiscard]] std::vector<uint32_t> topCovisibles(size_t max_count) const;
    };

    struct Landmark {
        uint32_t id = 0;
        Eigen::Vector3d position = Eigen::Vector3d::Zero();
        Eigen::Vector3d mean_normal = Eigen::Vector3d::UnitZ();
        QuantizedDesc descriptor{};
        std::array<float, 3> color{0.65f, 0.65f, 0.65f};
        double min_dist = 0.0;
        double max_dist = 1e6;
        float max_parallax_deg = 0.0f;
        uint32_t visible_count = 1;
        uint32_t found_count = 1;
        uint32_t created_kf_id = 0;
        std::vector<std::pair<uint32_t, uint32_t>> observations; // (kf_id, obs_idx)
        bool descriptor_dirty = true;
        bool erased = false;
        bool mono_depth_seeded = false;
    };

    struct TrackedPoseMeta {
        double source_local_timestamp = -1.0;
        int64_t source_pts = std::numeric_limits<int64_t>::min();
        int source_image_width = 0;
        int source_image_height = 0;
        int display_rotation = -1;
        float sharpness = -1.0f;
        std::filesystem::path source_image_path;
        std::filesystem::path source_mask_path;
        std::vector<Eigen::Matrix3d> sensor_subframe_R;
    };

    struct TrackedPoseAnchor {
        uint32_t lm_id = 0;
        float u = 0.0f;
        float v = 0.0f;
        float sigma_px = 1.0f;
        uint8_t sensor = 0;
    };

    struct TrackedPoseRecord {
        uint64_t frame_id = 0;
        uint32_t clip_id = 0;
        uint8_t mono_camera_index = 0;
        double timestamp = 0.0;
        double source_local_timestamp = -1.0;
        int64_t source_pts = std::numeric_limits<int64_t>::min();
        int source_image_width = 0;
        int source_image_height = 0;
        int display_rotation = -1;
        float sharpness = -1.0f;
        std::filesystem::path source_image_path;
        std::filesystem::path source_mask_path;
        uint32_t ref_kf_id = 0;
        SE3 rel_pose_from_ref; // T_cw = rel_pose_from_ref * T_ref_cw
        SE3 cached_pose_cw;    // online pose in pose_epoch coordinates
        uint64_t pose_epoch = 0;
        bool starts_segment = false;
        bool pruned = false;
        std::vector<SE3> sensor_poses_cw;               // Optional soft-rig refined world-to-sensor poses per sensor.
        std::vector<Eigen::Matrix3d> sensor_subframe_R; // Optional per-sensor sub-frame gyro rotation.
        std::vector<TrackedPoseAnchor> anchors;
    };

    class SlamMap {
    public:
        mutable std::mutex mutex;

        uint32_t next_kf_id = 1;
        uint32_t next_lm_id = 1;
        uint64_t next_prov_id = 1;
        uint64_t geometry_version = 1;
        uint64_t warp_epoch = 0;
        uint64_t local_ba_epoch = 0;

        // Consumed by the tracking spatial index under mutex, independently
        // of the publication dirty sets. Map replacement invalidates all cells.
        uint64_t pose_generation = 0;
        std::unordered_set<uint32_t> spatial_dirty_ids;

        std::unordered_map<uint32_t, std::shared_ptr<Keyframe>> keyframes;
        std::unordered_map<uint32_t, std::shared_ptr<Landmark>> landmarks;
        std::vector<uint32_t> keyframe_order;   // insertion order
        std::vector<uint32_t> recent_landmarks; // recently created landmarks awaiting culling checks
        std::vector<TrackedPoseRecord> trajectory;
        std::vector<ProvenanceLink> provenance;
        std::unordered_map<uint32_t, uint32_t> landmark_replacements;
        std::unordered_map<uint32_t, uint8_t> landmark_erasures;
        PlaceDatabase place_db;

        // Incremental publication dirty sets (for fast incremental snapshots).
        std::unordered_set<uint32_t> dirty_landmarks;
        std::unordered_set<uint32_t> removed_landmarks;
        std::unordered_set<uint32_t> dirty_keyframes;
        std::unordered_set<uint32_t> removed_keyframes;
        std::unordered_set<uint32_t> dirty_pose_keyframes;
        std::unordered_set<uint32_t> dirty_covisibility_keyframes;
        std::unordered_set<uint64_t> removed_keyframe_pairs;
        std::unordered_set<size_t> dirty_trajectory_indices;
        std::unordered_map<uint32_t, std::vector<size_t>> trajectory_by_ref_kf;
        bool publication_reset = false;

        void clear();
        // Moves all map contents from `other` without touching either instance's mutex.
        // Caller must hold both mutexes (or guarantee exclusive access to both maps).
        void moveDataFrom(SlamMap&& other);

        std::shared_ptr<Keyframe> addKeyframe(std::shared_ptr<Keyframe> kf);
        std::shared_ptr<Landmark> createLandmark(
            const Eigen::Vector3d& pos,
            uint32_t creator_kf_id,
            const std::array<float, 3>& color);

        void addObservation(uint32_t kf_id, uint32_t obs_idx, uint32_t lm_id);
        void removeObservation(uint32_t kf_id, uint32_t obs_idx);
        // Caller holds mutex. Install replacements before retiring old links, including swaps.
        void reassignObservations(uint32_t kf_id, const std::vector<uint32_t>& landmark_ids);
        void eraseLandmark(uint32_t lm_id, uint8_t reason = 0);
        void replaceLandmark(uint32_t old_lm_id, uint32_t new_lm_id);
        void eraseKeyframe(uint32_t kf_id, bool invalidate_trajectory = false);
        // Called under the map lock only after identifying an entire disconnected component.
        void discardComponent(const std::unordered_set<uint32_t>& ids);

        // One independent measurement per pair, expressed in current camera units.
        std::map<std::pair<uint32_t, uint32_t>, Sim3> loop_measurements;
        void recordLoop(uint32_t i, uint32_t j, const Sim3& i_from_j);
        // Uniform change of world units on a finished free-scale map. Caller holds mutex.
        void rescaleWorld(double scale);
        template <typename CameraScale>
        void rescaleCameraUnits(CameraScale factor) {
            for (auto& [id, kf] : keyframes)
                if (kf && kf->map_units_per_meter > 0)
                    kf->map_units_per_meter *= factor(id);
            for (auto& [pair, measurement] : loop_measurements) {
                const double fi = factor(pair.first);
                measurement.s *= fi / factor(pair.second);
                measurement.t *= fi;
            }
        }

    private:
        size_t compaction_cursor_ = 0;
        void unlinkLandmarkObservation(uint32_t kf_id, uint32_t obs_idx, uint32_t lm_id);
        void eraseKeyframeImpl(uint32_t kf_id, bool invalidate_trajectory);

    public:
        void updateLandmarkGeometry(Landmark& lm);
        void updateCovisibility(uint32_t kf_id);
        void recordProvenance(uint32_t kf_a, uint32_t obs_a, uint32_t kf_b, uint32_t obs_b,
                              LinkOrigin origin, float sigma_a, float sigma_b);

        void recordTrackedPose(uint64_t frame_id, double timestamp, uint32_t ref_kf_id,
                               const SE3& pose_cw, bool starts_segment, uint32_t clip_id = 0,
                               uint8_t mono_camera_index = 0, const TrackedPoseMeta* meta = nullptr,
                               std::vector<TrackedPoseAnchor> anchors = {});
        void markKeyframePoseDirty(uint32_t kf_id);
        void rebindLastTrajectoryKeyframe(uint64_t frame_id, uint32_t new_kf_id);
        void truncateTrajectory(size_t new_size);
        // Resolves trajectory poses for indices [out_base_idx..n) against active keyframe poses
        // supplied by `lookup_kf` (returning true iff `kf_id` is an active non-erased keyframe).
        // Returns false if `should_abort` triggers during resolution.
        using KeyframePoseLookupFn =
            std::function<bool(uint32_t kf_id, SE3& out_pose, uint32_t& out_clip_id, uint64_t& out_frame_id)>;
        static bool resolveTrajectoryPosesWithLookup(const std::vector<TrackedPoseRecord>& traj,
                                                     size_t start_idx,
                                                     size_t kf_hint_count,
                                                     const KeyframePoseLookupFn& lookup_kf,
                                                     std::vector<SE3>& out_resolved,
                                                     size_t& out_base_idx,
                                                     const std::function<bool()>& should_abort = {});
        // Rebases every non-pruned record in `traj` into candidate keyframe poses with Sim(3)
        // interval smoothing and advances `pose_epoch` to `next_warp_epoch`. Returns false if aborted.
        static bool prepareAdvancedWarpEpoch(std::vector<TrackedPoseRecord>& traj,
                                             uint64_t next_warp_epoch,
                                             size_t kf_hint_count,
                                             const KeyframePoseLookupFn& lookup_kf,
                                             const std::function<bool()>& should_abort = {});
        // Rebases every trajectory record's cached_pose_cw & rel_pose_from_ref into the post-warp
        // coordinate frame before advancing warp_epoch so resolveTrajectoryPoses never mixes frames.
        void advanceWarpEpoch();
        struct ClipPoseCounts {
            size_t total = 0, fallback = 0;
        };
        struct TrajectoryRsDeskew {
            double readout_s = 0.0;
            std::function<std::optional<Eigen::Vector3d>(uint32_t clip_id, double timestamp)> omega_rig_at;
        };
        struct TrajectoryRefineStats {
            size_t total_non_kf = 0;
            size_t refined = 0;
            size_t bridged = 0;
            size_t fallback = 0;
            double median_err_before_px = 0.0;
            double median_err_after_px = 0.0;
        };
        TrajectoryRefineStats refineTrajectoryAgainstMap(
            const CameraModel& camera,
            std::unordered_map<uint32_t, ClipPoseCounts>* by_clip = nullptr,
            const TrajectoryRsDeskew* rs_deskew = nullptr);
        TrajectoryRefineStats refineTrajectoryAgainstMap(
            const CameraModel& camera, const TrajectoryRsDeskew* rs_deskew) {
            return refineTrajectoryAgainstMap(camera, nullptr, rs_deskew);
        }
        [[nodiscard]] SE3 resolvePose(const TrackedPoseRecord& rec) const;
        [[nodiscard]] std::vector<SE3> resolveTrajectoryPoses() const;
        // Resolves trajectory poses for all indices >= start_idx (bit-identical to
        // resolveTrajectoryPoses()[i] for i >= start_idx) by walking back only to the
        // preceding surviving keyframe so incremental map snapshots stay O(N_dirty).
        [[nodiscard]] std::vector<SE3> resolveTrajectoryPosesFrom(size_t start_idx, size_t& out_base_idx) const;

        struct MemoryStats {
            size_t total_keyframes = 0;
            size_t compacted_keyframes = 0;
            size_t keyframe_descriptor_bytes = 0;
            size_t keyframe_observation_bytes = 0;
            size_t landmark_bytes = 0;
        };

        void bumpGeometryVersion() { ++geometry_version; }
        size_t compactHistoricalKeyframes(size_t keep_recent = 24);
        [[nodiscard]] MemoryStats memoryStats() const;

        [[nodiscard]] size_t numKeyframes() const { return keyframes.size(); }
        [[nodiscard]] size_t numLandmarks() const { return landmarks.size(); }
        [[nodiscard]] std::shared_ptr<Keyframe> getKeyframe(uint32_t id) const;
        [[nodiscard]] std::shared_ptr<Landmark> getLandmark(uint32_t id) const;
    };

} // namespace lfs::slam::engine
