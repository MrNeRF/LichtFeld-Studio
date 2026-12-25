/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "engine/camera_model.hpp"
#include "engine/geometry.hpp"
#include "engine/map.hpp"
#include "engine/place_db.hpp"
#include "engine/slam_engine.hpp"
#include "video.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <io/video/video_color.hpp>
#include <map>
#include <memory>
#include <optional>
#include <slam/session.hpp>
#include <stop_token>
#include <string>
#include <unordered_map>
#include <vector>

namespace lfs::slam {

    // Metadata and optional lightweight visual signatures gathered during fast multi-video pre-scan.
    struct ClipPreScanInput {
        std::filesystem::path path;
        double start_epoch_s = -1.0; // Unix epoch start time if known (< 0 if unknown).
        double duration_s = 0.0;
        std::optional<Eigen::Vector3d> gps_enu_anchor; // Optional ENU position centroid (meters).
        std::vector<engine::PlaceDatabase::Signature> visual_signatures;
    };

    struct ClipOverlapEdge {
        size_t clip_a = 0;
        size_t clip_b = 0;
        float visual_score = 0.0f;
        double gps_distance_m = -1.0;
        double temporal_overlap_s = 0.0;
        double combined_score = 0.0;
        bool simultaneous = false;
    };

    struct ClipPreScanResult {
        std::vector<size_t> ordered_indices;
        std::vector<std::vector<size_t>> simultaneous_groups;
        std::vector<ClipOverlapEdge> overlap_edges;
    };

    // Fast multi-video pre-scan using timestamps, GPS proximity, and optional PlaceDB visual
    // signatures to auto-order overlapping clips and detect simultaneous multi-camera groups.
    [[nodiscard]] ClipPreScanResult preScanClips(const std::vector<ClipPreScanInput>& clips);

    // Lightweight video probe helper: samples up to `samples_per_clip` frames per clip via
    // shared SlamGpuService PopSIFT to populate PlaceDatabase signatures for preScanClips().
    [[nodiscard]] std::vector<ClipPreScanInput> buildClipPreScanInputs(
        const std::vector<std::filesystem::path>& clip_paths,
        const Options& options,
        std::stop_token stop = {},
        size_t samples_per_clip = 3,
        std::shared_ptr<const io::video::VideoStreamColorTable> resolved_video_colors = nullptr);

    struct VideoChunkPlan {
        size_t chunk_index = 0;
        size_t clip_index = 0;
        std::filesystem::path path;
        double local_start_s = 0.0;
        double local_end_s = 0.0; // <= 0 means until EOF
        double global_offset_s = 0.0;
        double overlap_lead_s = 0.0;
        double overlap_tail_s = 0.0;
        SourceFrameClock clock; // Capture-timeline frame numbers that masks are indexed by.
    };

    // Splits a long recording into `worker_count` (clamped to [2, 4]) overlapping time chunks.
    [[nodiscard]] std::vector<VideoChunkPlan> planOverlappingChunks(
        const std::filesystem::path& video_path,
        double total_duration_s,
        int worker_count,
        double overlap_seconds = 3.0);

    // An independently tracked submap ready to be aligned and fused into a unified SlamMap.
    struct TrackedSubmap {
        uint32_t submap_id = 0;
        uint32_t clip_id = 0;
        engine::CameraModel camera;
        std::unique_ptr<engine::SlamMap> map;
    };

    struct SubmapMergeOptions {
        bool fix_scale = false; // true for metric rigs (SE(3)), false for monocular Sim(3)
        float min_place_score = 0.14f;
        size_t max_place_candidates = 8;
        size_t min_inliers = 10;
        double reprojection_threshold_px = 5.0;
        double fuse_radius_px = 8.0;
        bool run_global_ba = true;
        double global_ba_budget_seconds = 10.0;
    };

    struct SubmapMergeReport {
        size_t submaps_merged = 0;
        size_t submaps_disconnected = 0;
        size_t seam_matches = 0;
        size_t landmarks_fused = 0;
        double initial_ba_cost = 0.0;
        double final_ba_cost = 0.0;
        bool ba_applied = false;
        double merge_seconds = 0.0;
    };

    // Aligns and merges `submaps` into `target_map` / `target_camera` using PlaceDB retrieval,
    // batched GPU SIFT matching, RANSAC Sim(3)/SE(3) verification, duplicate landmark fusion,
    // and bounded sparse Global BA.
    [[nodiscard]] SubmapMergeReport mergeSubmaps(
        engine::SlamMap& target_map,
        engine::CameraModel& target_camera,
        std::vector<TrackedSubmap>& submaps,
        const SubmapMergeOptions& options = {},
        std::stop_token stop = {});

    struct ParallelSubmapResult {
        std::unique_ptr<engine::SlamMap> merged_map;
        engine::CameraModel merged_camera;
        SubmapMergeReport merge_report;
        engine::SlamEngine::GpsMetricReport gps_metric_report;
        size_t total_frames_processed = 0;
        size_t workers_used = 0;
        VideoCounterTotals video_counters;
        bool hardware_decode = false;
        bool decoder_fallback = false;
        std::map<io::video::VideoColorStreamKey, io::video::ResolvedVideoColor> resolved_streams;
        std::unordered_map<uint64_t, core::Tensor> keyframe_thumbnails;
        std::unordered_map<uint64_t, core::Tensor> keyframe_masks;
        std::unordered_map<uint32_t, core::Tensor> clip_native_valid_masks;
        std::unordered_map<uint64_t, std::filesystem::path> keyframe_image_paths;
    };

    // Tracks multiple clips (or overlapping chunks of one long video) in parallel across
    // 2..4 worker threads sharing SlamGpuService, then merges all submaps into one map.
    [[nodiscard]] ParallelSubmapResult runParallelSubmapTracking(
        const std::vector<VideoChunkPlan>& chunks,
        const Options& options,
        int worker_count,
        std::stop_token stop = {},
        const std::function<void(size_t completed_chunks, size_t total_chunks, const std::string& msg)>& on_progress = {},
        std::shared_ptr<const io::video::VideoStreamColorTable> resolved_video_colors = nullptr);

    // Exports a merged SlamMap + CameraModel into a Session Snapshot (cameras, sparse points,
    // trajectory, depth anchors, and provenance links) ready for viewport display, depth, and export.
    void populateSnapshotFromMergedMap(const ParallelSubmapResult& result, Snapshot& state);

} // namespace lfs::slam
