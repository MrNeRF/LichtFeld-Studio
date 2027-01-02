/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "engine/camera_model.hpp"
#include "engine/geometry.hpp"
#include "engine/map.hpp"
#include "engine/place_db.hpp"
#include "engine/slam_engine.hpp"
#include "rig_session.hpp"
#include "video.hpp"

#include <Eigen/Core>
#include <atomic>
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
        double take_clock_shift_s = 0.0;               // Grouping only. Keep ordering on original timestamps.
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

    struct TakeGroupClipInput {
        double start_epoch_s = -1.0;
        double duration_s = 0.0;
        std::string label;
    };

    struct TakeGroupInfo {
        int group_index = -1;
        double start_epoch_s = 0.0;
        double end_epoch_s = 0.0;
        std::string start_label;
        std::vector<size_t> clip_indices;
    };

    struct TakeGroupResult {
        bool has_simultaneous_groups = false;
        std::vector<TakeGroupInfo> groups;
        std::vector<int> clip_group_index;
    };

    // Estimate constant shifts from repeated, unambiguous simultaneous recordings.
    [[nodiscard]] std::vector<double> takeClockShifts(const std::vector<TakeGroupClipInput>& clips,
                                                      const std::vector<std::string>& sources);

    // Strict complete-linkage simultaneous take grouping (>= 50% duration ratio and overlap of shorter clip,
    // without single-link chaining across adjacent takes) for UI display and camera coloring.
    [[nodiscard]] TakeGroupResult computeSimultaneousTakeGroups(const std::vector<TakeGroupClipInput>& clips);

    // Format UTC Unix epoch seconds as "HH:MM" (empty if epoch < 0).
    [[nodiscard]] std::string formatEpochHourMinuteUtc(double epoch_s);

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
        size_t track_count = 1; // 1 = monocular clip, 2 = dual-fisheye 360 rig clip.
        int take_group_index = -1;
        std::string take_label;
        std::string clip_label;

        [[nodiscard]] size_t estimatedSamples(size_t source_frames, double target_fps) const;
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
        size_t submaps_total = 0;
        size_t submaps_merged = 0;
        size_t submaps_disconnected = 0;
        size_t submaps_empty = 0;
        size_t submaps_failed = 0;
        size_t submaps_cancelled = 0;
        std::vector<uint32_t> disconnected_clip_ids;
        std::vector<uint32_t> disconnected_submap_ids;
        std::vector<uint32_t> empty_clip_ids;
        std::vector<std::string> disconnected_chunk_labels;
        std::vector<std::string> empty_chunk_labels;
        std::vector<std::string> failed_chunk_labels;
        size_t seam_matches = 0;
        size_t landmarks_fused = 0;
        double initial_ba_cost = 0.0;
        double final_ba_cost = 0.0;
        bool ba_applied = false;
        bool ba_budget_exhausted = false;
        double merge_seconds = 0.0;
    };

    // Computes the per-submap EOF Global BA time budget (seconds) scaled to actual submap
    // keyframe count while respecting zero (disabled) and tight user session budgets.
    [[nodiscard]] double computeAdaptiveSubmapBaBudgetSeconds(size_t keyframe_count,
                                                              double session_budget_seconds) noexcept;

    // Computes the unified merged Global BA time budget (seconds) scaled for large multi-video
    // keyframe graphs while preserving zero (disabled), normal-sized maps, tight custom caps,
    // and explicit caller budgets above the adaptive cap.
    [[nodiscard]] double computeAdaptiveMergedBaBudgetSeconds(size_t total_keyframes,
                                                              double requested_budget_seconds) noexcept;

    struct MergedBaPassOutcome {
        bool ran = false;
        bool budget_exhausted = false;
        bool skipped_for_budget = false;
    };

    // Aggregates multi-pass merged Global BA outcomes into a single user-facing budget-exhaustion
    // flag. An earlier sub-budgeted pass hitting its slice is cleared if a later BA pass runs and
    // finishes within budget, unless any required enrichment/BA stage was skipped for budget.
    // User cancellation always reports false.
    [[nodiscard]] bool summarizeMergedBaBudgetExhausted(
        const MergedBaPassOutcome& pass1,
        const MergedBaPassOutcome& pass2,
        const MergedBaPassOutcome& pass3,
        bool enrichment_skipped_for_budget,
        bool cancelled) noexcept;

    // Aligns and merges `submaps` into `target_map` / `target_camera` using PlaceDB retrieval,
    // batched GPU SIFT matching, RANSAC Sim(3)/SE(3) verification, duplicate landmark fusion,
    // and bounded sparse Global BA. Successfully merged `TrackedSubmap::map` instances are
    // released once fused into `target_map` to avoid holding duplicate maps during Global BA;
    // unmerged, disconnected, and cancelled submaps retain their maps.
    [[nodiscard]] SubmapMergeReport mergeSubmaps(
        engine::SlamMap& target_map,
        engine::CameraModel& target_camera,
        std::vector<TrackedSubmap>& submaps,
        const SubmapMergeOptions& options = {},
        std::stop_token stop = {});

    struct SubmapTrackingCounts {
        size_t tracked = 0;
        size_t lost = 0;

        void record(const engine::TrackingStatus status) {
            if (status == engine::TrackingStatus::Tracking)
                ++tracked;
            else if (status == engine::TrackingStatus::Lost)
                ++lost;
        }
    };

    struct RigClipExportMeta {
        rig::RigFrontendOptions rig_options;
        std::array<NativeColmapCamera, 2> native_colmap;
        std::array<core::Tensor, 2> native_valid_masks;
        std::array<int, 2> source_width{0, 0};
        std::array<int, 2> source_height{0, 0};
        std::array<int, 2> stream_indices{-1, -1};
        std::array<std::filesystem::path, 2> track_paths;
        SourceFrameClock clock;
        size_t frame_count = 0;
        bool tracks_swapped = false;
        OperatorMaskStatus operator_status = OperatorMaskStatus::Off;
    };

    struct ParallelSubmapResult {
        std::unique_ptr<engine::SlamMap> merged_map;
        engine::CameraModel merged_camera;
        SubmapMergeReport merge_report;
        engine::SlamEngine::GpsMetricReport gps_metric_report;
        size_t total_frames_processed = 0;
        size_t total_lost_frames = 0;
        size_t total_sky_masked_keypoints = 0;
        size_t workers_used = 0;
        VideoCounterTotals video_counters;
        bool hardware_decode = false;
        bool decoder_fallback = false;
        bool has_hybrid_clips = false;
        OperatorMaskStatus operator_mask_status = OperatorMaskStatus::Off;
        std::shared_ptr<const CaptureMaskSpec> effective_capture_masks;
        std::unordered_map<uint32_t, RigClipExportMeta> rig_clip_meta;
        std::unordered_map<uint64_t, std::array<int64_t, 2>> rig_frame_pts;
        std::unordered_map<uint64_t, uint64_t> rig_frame_source_index;
        std::map<io::video::VideoColorStreamKey, io::video::ResolvedVideoColor> resolved_streams;
        std::unordered_map<uint64_t, core::Tensor> keyframe_thumbnails;
        std::unordered_map<uint64_t, core::Tensor> keyframe_masks;
        std::unordered_map<uint32_t, core::Tensor> clip_native_valid_masks;
        using ImagePaths = std::unordered_map<uint64_t, std::filesystem::path>;
        ImagePaths keyframe_image_paths;

        void finishMerge(std::vector<ImagePaths>& worker_images, std::stop_token stop);

        void addChunkCounts(const size_t frames, const SubmapTrackingCounts& counts) {
            total_frames_processed += frames;
            total_lost_frames += counts.lost;
        }
    };

    // Serializes asynchronous parallel-submap preview and status callbacks under the
    // session publication lock so a stale worker frame can never overwrite a newer
    // follow selection or completed-submap pin.
    struct ParallelPreviewPublishGuard {
        uint64_t max_follow_generation = 0;
        uint64_t last_preview_seq = 0;
        uint64_t last_status_seq = 0;

        [[nodiscard]] bool acceptPreview(const uint64_t follow_generation, const uint64_t preview_seq) noexcept {
            if (follow_generation < max_follow_generation || preview_seq <= last_preview_seq)
                return false;
            max_follow_generation = follow_generation;
            last_preview_seq = preview_seq;
            return true;
        }

        [[nodiscard]] bool acceptStatus(const uint64_t follow_generation, const uint64_t status_seq) noexcept {
            if (follow_generation > max_follow_generation)
                max_follow_generation = follow_generation;
            if (status_seq <= last_status_seq)
                return false;
            last_status_seq = status_seq;
            return true;
        }
    };

    struct ParallelSubmapLiveCallbacks {
        bool preview_enabled = true;
        std::function<int()> get_followed_submap;
        std::function<uint64_t()> get_follow_change_seq;
        std::function<void(std::function<void(int)>)> set_completed_follow_handler;
        std::function<void(const std::vector<SubmapWorkerStatus>& statuses,
                           int displayed_chunk_index,
                           int requested_chunk_index,
                           const std::string& displayed_label,
                           double overall_progress,
                           const std::string& message,
                           uint64_t follow_generation,
                           uint64_t status_seq)>
            on_status;
        std::function<void(int chunk_index,
                           int requested_chunk_index,
                           const std::string& chunk_label,
                           const Snapshot& live_snapshot,
                           uint64_t follow_generation,
                           uint64_t preview_seq)>
            on_live_preview;
        std::function<void(const SubmapMergeReport& report)> on_merge_report;
    };

    // Estimates the retained memory footprint (bytes) of a cached parallel preview snapshot.
    [[nodiscard]] size_t estimatePreviewSnapshotBytes(const Snapshot& snap);

    // Compacts a completed parallel submap preview snapshot (decimating sparse points,
    // trajectory poses, and keyframes, and stripping non-preview blobs) to stay strictly
    // within `max_bytes`.
    void compactCompletedPreviewSnapshot(Snapshot& snap, size_t max_bytes = 48u * 1024u * 1024u);

    // Tracks multiple clips (or overlapping chunks of one long video) in parallel across
    // 2..4 worker threads sharing SlamGpuService, then merges all submaps into one map.
    [[nodiscard]] ParallelSubmapResult runParallelSubmapTracking(
        const std::vector<VideoChunkPlan>& chunks,
        const Options& options,
        int worker_count,
        std::stop_token stop = {},
        const std::function<void(size_t completed_chunks, size_t total_chunks, const std::string& msg)>& on_progress = {},
        std::shared_ptr<const io::video::VideoStreamColorTable> resolved_video_colors = nullptr,
        const ParallelSubmapLiveCallbacks* live = nullptr);

    // Exports a merged SlamMap + CameraModel into a Session Snapshot (cameras, sparse points,
    // trajectory, depth anchors, and provenance links) ready for viewport display, depth, and export.
    void populateSnapshotFromMergedMap(const ParallelSubmapResult& result, Snapshot& state);

} // namespace lfs::slam
