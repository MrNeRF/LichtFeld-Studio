/* SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <Eigen/Core>
#include <array>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <slam/covisibility.hpp>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lfs::slam::rig {
    struct RigTrackingState {
        bool initialized = false, lost = false, pose_valid = false;
        bool last_frame_was_keyframe = false; // tracking_module::last_frame_was_keyframe_ for this frame
        uint64_t frame_count = 0;
        size_t landmarks = 0, matches = 0, inliers = 0;
        Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
        Eigen::Vector3d center = Eigen::Vector3d::Zero();
        std::string reason;
        nlohmann::json diagnostics;
    };
    struct MapPoint {
        uint64_t id = 0;
        Eigen::Vector3d position = Eigen::Vector3d::Zero();
        std::array<float, 3> color{};
        std::array<float, 3> normal{};
        uint16_t track_length = 0;
        float parallax_deg = 0.0f;
    };
    struct FramePose {
        uint64_t pair_index = 0;
        double timestamp = 0;
        Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity(); // world to rig
        Eigen::Vector3d center = Eigen::Vector3d::Zero();
        Eigen::Vector3d omega_rig = Eigen::Vector3d::Zero();
        Eigen::Vector3d velocity_world = Eigen::Vector3d::Zero();
        bool has_omega_rig = false;
        bool has_velocity_world = false;
        bool omega_from_gyro = false;
    };
    struct DepthObservation {
        uint64_t landmark_id = 0;
        unsigned lens = 0;
        uint32_t keypoint_index = 0;
        Eigen::Vector3d bearing = Eigen::Vector3d::Zero();  // measured in physical sensor
        Eigen::Vector3d position = Eigen::Vector3d::Zero(); // world
        uint32_t physical_keypoint_index = UINT32_MAX;      // Complete-frame alias representative, before landmark filtering.
        uint64_t pair_index = 0;                            // Exact source pair for keyframe-measured rows; not a nearest timestamp.
        Eigen::Vector2d pixel = Eigen::Vector2d::Zero();    // Measured 2D pixel coordinate in the rig tracking image frame.
    };
    // SLAM provenance remapped onto cube-face depth-view IDs. depth_view_a/b are
    // pair*12+lens*6+face, never SLAM keyframe IDs. keypoint_a/b are the depth
    // observation keypoint indices (2*slam_row for the primary side). Both
    // endpoints are independently measured physical observations of one exact
    // exposure each. Covariances are cube-face pixel proxies via d(cube)/d(raw).
    struct MapObservationLink {
        uint64_t observation_id = 0, track_id = 0, chain_id_a = 0, chain_id_b = 0;
        uint32_t depth_view_a = 0, depth_view_b = 0;
        uint32_t slam_keyframe_a = 0, slam_keyframe_b = 0;
        uint32_t keypoint_a = 0, keypoint_b = 0;
        uint32_t slam_keypoint_a = 0, slam_keypoint_b = 0;
        uint32_t physical_keypoint_index_a = UINT32_MAX, physical_keypoint_index_b = UINT32_MAX;
        uint64_t physical_observation_id_a = 0, physical_observation_id_b = 0;
        uint64_t pair_index_a = 0, pair_index_b = 0;
        uint8_t lens_a = 0, lens_b = 0, face_a = 0, face_b = 0;
        uint8_t origin = 0; // observation_origin_t numeric values
        float empirical_weight = 1.f;
        float image_sigma_px = 0;
        uint8_t quality_flags = 0;
        Eigen::Matrix2d endpoint_covariance_a = Eigen::Matrix2d::Zero();
        Eigen::Matrix2d endpoint_covariance_b = Eigen::Matrix2d::Zero();
        Eigen::Matrix2d rectified_covariance = Eigen::Matrix2d::Zero();
    };
    struct MapProvenanceHandoff {
        size_t provenance_records = 0;
        size_t links_emitted = 0;
        size_t dropped_missing_observation_id = 0;
        size_t dropped_duplicate_observation = 0;
        size_t dropped_duplicate_physical = 0;
        size_t dropped_unknown_origin = 0;
        size_t dropped_missing_keyframe = 0;
        size_t dropped_missing_keypoint = 0;
        size_t dropped_ambiguous_source = 0;
        size_t dropped_missing_source = 0;
        size_t dropped_unmapped_face = 0;
        size_t dropped_invalid_jacobian = 0;
        size_t dropped_invalid_weight = 0;
        size_t dropped_same_depth_view = 0;
        size_t keyframes_unique_source_frame = 0;
        size_t keyframes_ambiguous_source_frame = 0;
        size_t keyframes_missing_source_frame = 0;
        size_t timestamp_collisions = 0;
        size_t identity_cache_hits = 0;
        size_t identity_cache_builds = 0;
        size_t keyframe_measured_observations = 0;
        std::vector<uint64_t> live_keyframe_pair_indices;
    };
    // One SLAM map transaction supplies every pose, point and depth anchor.
    struct TrajectorySparseObservation {
        uint64_t pair_index = 0;
        uint32_t landmark_id = 0;
        unsigned lens = 0;
        Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
    };

    struct MapSnapshot {
        bool covisibility_changed = true;
        bool poses_complete = true;
        bool points_complete = true;
        bool graph_complete = true;
        double covisibility_ms = 0, provenance_ms = 0;
        double map_lock_wait_ms = 0, map_export_ms = 0;
        uint64_t geometry_version = 0;
        uint64_t warp_epoch = 0;
        double rolling_shutter_readout_s = 0.0;
        double rolling_shutter_residual_reduction = 0.0;
        std::vector<MapPoint> points;
        std::vector<uint64_t> removed_point_ids;
        std::unordered_map<unsigned int, unsigned int> landmark_replacements;
        // SLAM lifecycle reason: tracking, BA, keyframe cleanup, merge, loop reassignment.
        std::unordered_map<unsigned int, uint8_t> landmark_erasures;
        std::vector<FramePose> poses;
        std::vector<uint64_t> removed_pose_pair_indices;
        std::vector<DepthObservation> depth_observations;
        // Original-keyframe measured associations, bulk only. Each row is tagged
        // with its exact pair_index; capture still uses depth_observations.
        std::vector<DepthObservation> keyframe_depth_observations;
        // Measured raw KLT anchor associations on non-keyframe exported display pairs
        // (Astra SLAM P0.1: preserves the complete sparse measurement graph for COLMAP
        // export and SfmFreeSpaceCarver without touching depth-view anchoring).
        std::vector<TrajectorySparseObservation> trajectory_sparse_observations;
        std::unordered_map<uint64_t, std::vector<uint64_t>> depth_covisibility_neighbour_pairs;
        std::unordered_map<uint64_t, std::vector<std::pair<uint64_t, unsigned>>> depth_covisibility_neighbour_weights;
        std::vector<CovisibilityEdgeChanges> graph_changes;
        std::vector<uint64_t> removed_graph_pairs;
        std::unordered_map<uint64_t, unsigned> slam_keyframe_id_by_pair;
        std::unordered_map<uint64_t, double> slam_keyframe_time_by_pair;
        std::vector<MapObservationLink> observation_links;
        MapProvenanceHandoff provenance_handoff;
        size_t provenance_dropped = 0;
        uint64_t provenance_schema = 0;
        uint64_t sequential_identity_hash = 0, loop_identity_hash = 0, local_geometry_identity_hash = 0;
        size_t sequential_records = 0, loop_records = 0, local_geometry_records = 0, sequential_chains = 0;
    };
} // namespace lfs::slam::rig
