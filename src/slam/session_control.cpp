/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "colmap_export.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "image_sequence.hpp"
#include "rig_camera.hpp"
#include "session_runner.hpp"
#include "tersus_mvp_s1.hpp"

#include <algorithm>
#include <cmath>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>
#include <core/slam_capture_path.hpp>
#include <format>
#include <io/mcap_reader.hpp>
#include <slam/capture_source.hpp>
#include <stdexcept>
#include <unordered_set>
namespace lfs::slam {
    namespace {
        void copyDepth(Snapshot& to, const Snapshot& from) {
            to.depth_points = from.depth_points;
            to.depth_colors = from.depth_colors;
            to.depth_normals = from.depth_normals;
            to.depth_reflectivity = from.depth_reflectivity;
            to.depth_point_count = from.depth_point_count;
            to.fusion_rebuilt = from.fusion_rebuilt;
            to.fusion_rebuild_seconds = from.fusion_rebuild_seconds;
            to.surface_consolidation = from.surface_consolidation;
            to.surface_consolidation_points_moved = from.surface_consolidation_points_moved;
            to.surface_consolidation_coherent_points = from.surface_consolidation_coherent_points;
            to.surface_consolidation_bimodal_points = from.surface_consolidation_bimodal_points;
            to.surface_consolidation_clamped_radii = from.surface_consolidation_clamped_radii;
            to.surface_consolidation_minor_mode_removed = from.surface_consolidation_minor_mode_removed;
            to.surface_consolidation_free_space_removed = from.surface_consolidation_free_space_removed;
            to.surface_carving_see_through_removed = from.surface_carving_see_through_removed;
            to.surface_carving_tube_removed = from.surface_carving_tube_removed;
            to.surface_carving_seconds = from.surface_carving_seconds;
            to.surface_carving_peak_extra_bytes = from.surface_carving_peak_extra_bytes;
            to.surface_carving_tube_radius = from.surface_carving_tube_radius;
            to.surface_carving_height = from.surface_carving_height;
            to.surface_carving_height_valid = from.surface_carving_height_valid;
            to.surface_carving_clearance = from.surface_carving_clearance;
            to.surface_carving_views = from.surface_carving_views;
            to.surface_carving_up_source = from.surface_carving_up_source;
            to.surface_carving_tube_radius_source = from.surface_carving_tube_radius_source;
            to.surface_consolidation_peak_extra_bytes = from.surface_consolidation_peak_extra_bytes;
            to.surface_consolidation_median_radius = from.surface_consolidation_median_radius;
            to.surface_consolidation_radius_percentile = from.surface_consolidation_radius_percentile;
            to.surface_consolidation_cell_side = from.surface_consolidation_cell_side;
            to.surface_consolidation_seconds = from.surface_consolidation_seconds;
            to.depth_views = from.depth_views;
            to.depth_total = from.depth_total;
            to.depth_accepted = from.depth_accepted;
            to.depth_seconds = from.depth_seconds;
            to.depth_message = from.depth_message;
            if (to.state == "Draining depth" && !from.depth_message.empty())
                to.message = from.depth_message;
            to.depth_error = from.depth_error;
            to.depth_map_version = from.depth_map_version;
            to.depth_warp_epoch = from.depth_warp_epoch;
            to.depth_surface_stale = from.depth_surface_stale;
            to.depth_surface_map_version_compatible = from.depth_surface_map_version_compatible;
            to.depth_surface_compatible_map_version = from.depth_surface_compatible_map_version;
            to.depth_dependency_version_matches = from.depth_dependency_version_matches;
            to.depth_dependency_version_failures = from.depth_dependency_version_failures;
            to.depth_revision = from.depth_revision;
            to.depth_completed_ns = from.depth_completed_ns;
            to.depth_source_timestamp = from.depth_source_timestamp;
            to.depth_work_source_timestamp = from.depth_work_source_timestamp;
            to.depth_memory_rectified_rgb_bytes = from.depth_memory_rectified_rgb_bytes;
            to.depth_memory_raw_depth_bytes = from.depth_memory_raw_depth_bytes;
            to.depth_memory_accepted_depth_bytes = from.depth_memory_accepted_depth_bytes;
            to.depth_memory_learned_payload_bytes = from.depth_memory_learned_payload_bytes;
            to.depth_memory_refinement_bytes = from.depth_memory_refinement_bytes;
            to.depth_memory_fusion_bytes = from.depth_memory_fusion_bytes;
            to.depth_memory_total_bytes = from.depth_memory_total_bytes + to.depth_memory_keyframe_preview_bytes;
            to.depth_memory_cached_views = from.depth_memory_cached_views;
            to.depth_memory_evicted_views = from.depth_memory_evicted_views;
            if (to.gravity_alignment.source != GravitySource::Gps &&
                (to.gravity_alignment.source != GravitySource::Imu || to.gravity_alignment.stabilized_imu) &&
                from.gravity_alignment.available &&
                from.gravity_alignment.source == GravitySource::VisualNormals) {
                to.gravity_alignment = from.gravity_alignment;
            }
        }
    } // namespace

    void copyDepthStatus(Snapshot& to, const Snapshot& from) {
        to.depth_point_count = to.depth_points.is_valid() ? to.depth_points.shape()[0] : size_t(0);
        to.fusion_rebuilt = from.fusion_rebuilt;
        to.fusion_rebuild_seconds = from.fusion_rebuild_seconds;
        to.surface_consolidation = from.surface_consolidation;
        to.surface_consolidation_points_moved = from.surface_consolidation_points_moved;
        to.surface_consolidation_coherent_points = from.surface_consolidation_coherent_points;
        to.surface_consolidation_bimodal_points = from.surface_consolidation_bimodal_points;
        to.surface_consolidation_clamped_radii = from.surface_consolidation_clamped_radii;
        to.surface_consolidation_minor_mode_removed = from.surface_consolidation_minor_mode_removed;
        to.surface_consolidation_free_space_removed = from.surface_consolidation_free_space_removed;
        to.surface_carving_see_through_removed = from.surface_carving_see_through_removed;
        to.surface_carving_tube_removed = from.surface_carving_tube_removed;
        to.surface_carving_seconds = from.surface_carving_seconds;
        to.surface_carving_peak_extra_bytes = from.surface_carving_peak_extra_bytes;
        to.surface_carving_tube_radius = from.surface_carving_tube_radius;
        to.surface_carving_height = from.surface_carving_height;
        to.surface_carving_height_valid = from.surface_carving_height_valid;
        to.surface_carving_clearance = from.surface_carving_clearance;
        to.surface_carving_views = from.surface_carving_views;
        to.surface_carving_up_source = from.surface_carving_up_source;
        to.surface_carving_tube_radius_source = from.surface_carving_tube_radius_source;
        to.surface_consolidation_peak_extra_bytes = from.surface_consolidation_peak_extra_bytes;
        to.surface_consolidation_median_radius = from.surface_consolidation_median_radius;
        to.surface_consolidation_radius_percentile = from.surface_consolidation_radius_percentile;
        to.surface_consolidation_cell_side = from.surface_consolidation_cell_side;
        to.surface_consolidation_seconds = from.surface_consolidation_seconds;
        to.depth_views = from.depth_views;
        to.depth_total = from.depth_total;
        to.depth_accepted = from.depth_accepted;
        to.depth_seconds = from.depth_seconds;
        to.depth_message = from.depth_message;
        if (to.state == "Draining depth" && !from.depth_message.empty())
            to.message = from.depth_message;
        to.depth_error = from.depth_error;
        to.depth_dependency_version_matches = from.depth_dependency_version_matches;
        to.depth_dependency_version_failures = from.depth_dependency_version_failures;
    }

    void SessionRunner::broadcastSharpnessProgress(const DatasetExportPhase phase, const size_t done, const size_t total) const {
        std::lock_guard lock(sharpness_progress_mutex);
        for (const auto* cb : sharpness_progress_waiters) {
            if (cb && *cb)
                (*cb)(phase, done, total);
        }
    }

    std::pair<DatasetFrameProposal, std::unordered_map<uint32_t, float>> SessionRunner::runCachedProposal(
        const Snapshot& state,
        const DatasetFrameSelectionOptions& options,
        const DatasetExportProgress& progress) const {
        SharpnessProgressGuard guard(this, progress ? &progress : nullptr);
        std::lock_guard compute_lock(sharpness_compute_mutex);
        std::unordered_map<uint32_t, float> cache_copy;
        {
            std::lock_guard cache_lock(sharpness_cache_mutex);
            cache_copy = sharpness_cache;
        }
        const DatasetExportProgress fanout =
            [this](const DatasetExportPhase phase, const size_t done, const size_t total) {
                broadcastSharpnessProgress(phase, done, total);
            };
        auto proposal = lfs::slam::proposeDatasetKeyframes(state, options, &cache_copy, fanout);
        if (!cache_copy.empty()) {
            std::lock_guard cache_lock(sharpness_cache_mutex);
            for (const auto& [k, v] : cache_copy)
                sharpness_cache.emplace(k, v);
        }
        return {std::move(proposal), std::move(cache_copy)};
    }

    void SessionRunner::cleanupOwnedTempStagingDir() noexcept {
        if (owned_temp_staging_dir.empty())
            return;
        std::error_code ec;
        lfs::core::native_fs::remove_all(owned_temp_staging_dir, ec);
        owned_temp_staging_dir.clear();
    }

    void SessionRunner::waitWhilePaused(std::stop_token stop) {
        if (!paused.load(std::memory_order_seq_cst))
            return;
        std::unique_lock lock(mutex);
        condition.wait(lock, stop, [&] { return !paused.load(std::memory_order_seq_cst); });
    }

    void SessionRunner::mergeDepth(Snapshot& snapshot) {
        if (depth_result) {
            copyDepth(snapshot, *depth_result);
            const bool warp_mismatch =
                snapshot.depth_point_count && snapshot.map_warp_epoch != snapshot.depth_warp_epoch;
            if (warp_mismatch) {
                snapshot.depth_surface_map_version_compatible = false;
                snapshot.depth_surface_compatible_map_version = 0;
            }
            snapshot.depth_surface_stale = snapshot.depth_surface_stale || warp_mismatch ||
                                           (snapshot.depth_point_count && snapshot.depth_map_version != snapshot.map_version &&
                                            !(snapshot.depth_surface_map_version_compatible &&
                                              snapshot.depth_surface_compatible_map_version == snapshot.map_version));
        }
        if (depth_result || depth_updates > 0)
            snapshot.depth_updates = depth_updates;
        snapshot.stale_depth_results = stale_depth_results;
        snapshot.depth_dependency_version_matches = depth_dependency_version_matches;
        snapshot.depth_dependency_version_failures = depth_dependency_version_failures;
        snapshot.depth_pending_views = depth_pending;
        snapshot.learned_depth_refinement_attempts = learned_depth_refinement_attempts;
        snapshot.learned_depth_refinement_skipped = learned_depth_refinement_skipped;
        snapshot.viewport_queue_overflows = viewport_queue_overflows;
        if (!depth_failure.empty())
            snapshot.depth_error = depth_failure;
    }

    std::function<void()> SessionRunner::publishNoNotify(Snapshot& snapshot, FrameTiming* timing) {
        const auto began = Clock::now();
        std::unique_lock lock(mutex);
        snapshot.gravity_leveling = last_options.gravity_leveling;
        if (timing)
            timing->session_lock_wait_ms = seconds(began) * 1000;
        mergeDepth(snapshot);
        snapshot.revision = latest->revision + 1;
        snapshot.paused = paused;
        if (timing) {
            timing->pose_published_ns = ns();
            snapshot.pose_published_ns = timing->pose_published_ns;
            if (timing->tracked && !snapshot.cameras.empty() && snapshot.cameras.back().id == UINT32_MAX) {
                const auto& camera = snapshot.cameras.back();
                if (viewport_poses.size() == 2) {
                    viewport_poses.pop_front();
                    ++viewport_queue_overflows;
                }
                viewport_poses.push_back({timing->frame, snapshot.map_version, camera.rotation, camera.center});
                snapshot.viewport_queue_overflows = viewport_queue_overflows;
            }
        }
        const auto copy_begin = Clock::now();
        auto next = std::make_shared<Snapshot>(snapshot);
        if (timing) {
            timing->snapshot_copy_ms = seconds(copy_begin) * 1000;
            timing->pose_published_ns = ns();
            next->pose_published_ns = snapshot.pose_published_ns = timing->pose_published_ns;
            timings.push_back(*timing);
        }
        auto previous = std::move(latest);
        latest = std::move(next);
        auto notify = on_update;
        lock.unlock();
        previous.reset();
        return notify;
    }

    void SessionRunner::publish(Snapshot& snapshot, FrameTiming* timing) {
        if (auto notify = publishNoNotify(snapshot, timing))
            notify();
    }

    void SessionRunner::recordTiming(FrameTiming timing) {
        const auto began = Clock::now();
        std::lock_guard lock(mutex);
        timing.session_lock_wait_ms = seconds(began) * 1000;
        timings.push_back(std::move(timing));
    }

    void SessionRunner::finish(Snapshot& state, const std::stop_token stop) {
        state.running = false;
        if (stop.stop_requested() && state.phase != SlamPhase::Stopped &&
            state.phase != SlamPhase::Finished && state.phase != SlamPhase::Error) {
            state.phase = SlamPhase::Stopped;
            state.state = "Stopped";
            state.message = "Tracking stopped";
            state.error.clear();
            state.preview = {};
            state.preview_right = {};
            state.preview_ref = {};
            state.preview_ref_right = {};
        }
        {
            std::lock_guard lock(mutex);
            paused = false;
        }
        publish(state);
    }

    DepthMethod depthMethodFromString(std::string_view value) {
        if (value == "auto")
            return DepthMethod::Automatic;
        if (value == "learned")
            return DepthMethod::Learned;
        if (value == "none")
            return DepthMethod::None;
        throw std::invalid_argument("Depth method must be auto, learned, or none");
    }
    const char* depthMethodName(DepthMethod value) {
        switch (value) {
        case DepthMethod::Automatic: return "auto";
        case DepthMethod::Learned: return "learned";
        case DepthMethod::None: return "none";
        }
        throw std::invalid_argument("Invalid depth method");
    }
    SurfaceConsolidationMode surfaceConsolidationModeFromString(std::string_view value) {
        if (value == "off")
            return SurfaceConsolidationMode::Off;
        if (value == "on")
            return SurfaceConsolidationMode::On;
        throw std::invalid_argument("surface consolidation must be on or off");
    }
    const char* surfaceConsolidationModeName(SurfaceConsolidationMode value) {
        switch (value) {
        case SurfaceConsolidationMode::Off: return "off";
        case SurfaceConsolidationMode::On: return "on";
        }
        throw std::invalid_argument("Invalid surface consolidation mode");
    }
    Session::Session() : impl_(makeSessionRunner()) {}
    Session::~Session() {
        stop();
        if (impl_)
            impl_->cleanupOwnedTempStagingDir();
    }
    void Session::start(const Options& requested) {
        const bool explicit_learned = requested.depth_method == DepthMethod::Learned;
        Options options = requested;
        if (options.capture_masks && !options.capture_masks->isFrozen())
            options.capture_masks = options.capture_masks->snapshot();
        if (options.capture_source) {
            options.capture_source->validateSplitVideoSources();
            // Capture constructs ImageFolder timestamps on its own display clock (2 FPS),
            // whereas SLAM decodes image sequences at target_fps. Convert range & start_timestamp
            // through source frame ordinals so both sides select the exact same images.
            if (options.capture_source->kind() == CaptureSourceKind::ImageFolder) {
                const auto& times = options.capture_source->frameTimes(0);
                double capture_seq_fps = 2.0;
                if (times.size() >= 2 && times[1] > times[0] && std::isfinite(times[1] - times[0]))
                    capture_seq_fps = 1.0 / (times[1] - times[0]);
                const double slam_seq_fps =
                    (std::isfinite(options.target_fps) && options.target_fps > 0.0) ? options.target_fps : 30.0;
                if (std::abs(capture_seq_fps - slam_seq_fps) > 1e-9) {
                    const double scale = capture_seq_fps / slam_seq_fps;
                    if (options.start_timestamp > 0.0)
                        options.start_timestamp *= scale;
                    if (options.range.in_time > 0.0)
                        options.range.in_time *= scale;
                    if (options.range.out_time >= 0.0)
                        options.range.out_time *= scale;
                    for (auto& span : options.range.excluded_spans) {
                        span.start *= scale;
                        if (span.end >= 0.0)
                            span.end *= scale;
                    }
                    options.range.target_fps /= scale;
                    for (auto& [clip_start, param] : options.range.clip_density_param) {
                        const auto [mode, resolved_param] = options.range.resolvedClipDensity(clip_start);
                        (void)resolved_param;
                        if (mode == io::CaptureDensityMode::Fps)
                            param /= scale;
                    }
                }
            }
        }
        options.resolveDepthDefaults();
        if (options.depth_calibration != "affine" && options.depth_calibration != "scale")
            throw std::invalid_argument("depth_calibration must be affine or scale");
        if (options.depth_view_gate != "strict" && options.depth_view_gate != "median" &&
            options.depth_view_gate != "permissive")
            throw std::invalid_argument("depth_view_gate must be strict, median, or permissive");
        if (options.depth_tokens <= 0 || options.depth_tokens > 20000)
            throw std::invalid_argument("depth_tokens must be between 1 and 20000");
        if (!std::isfinite(options.rig_display_interval_s) || options.rig_display_interval_s <= 0)
            throw std::invalid_argument("rig_display_interval_s must be finite and positive");
        cameraVendorName(options.camera_vendor);
        depthMethodName(options.depth_method);
        if (explicit_learned && !options.no_dense && options.depth_weights.empty())
            throw std::invalid_argument("Learned depth requires DA3 weights");
        if (!std::isfinite(options.start_timestamp) || options.start_timestamp < 0)
            throw std::invalid_argument("Tracking start time must be finite and nonnegative");
        if (!options.videos.empty()) {
            std::vector<std::filesystem::path> expanded;
            for (const auto& entry : options.videos) {
                std::error_code ec;
                if (lfs::core::native_fs::is_directory(entry, ec)) {
                    auto discovered = lfs::core::discover_slam_video_files(entry);
                    if (discovered.empty())
                        throw std::invalid_argument("No video files found in directory");
                    expanded.insert(expanded.end(), discovered.begin(), discovered.end());
                } else if (lfs::core::native_fs::is_regular_file(entry, ec)) {
                    expanded.push_back(entry);
                } else {
                    throw std::invalid_argument("Choose existing video files for multi-video SLAM");
                }
            }
            if (expanded.empty())
                throw std::invalid_argument("Choose at least one existing video file");
            options.videos = std::move(expanded);
            options.video = options.videos.front();
        } else {
            if (options.video.empty() ||
                (!lfs::core::native_fs::is_regular_file(options.video) && !lfs::core::native_fs::is_directory(options.video)))
                throw std::invalid_argument("Choose an existing video file or image sequence directory");
            std::error_code resolve_ec;
            if (lfs::core::native_fs::is_directory(options.video, resolve_ec)) {
                if (const auto resolved = lfs::core::resolve_slam_capture_path(options.video);
                    resolved && *resolved != options.video) {
                    options.video = *resolved;
                } else {
                    auto discovered = lfs::core::discover_slam_video_files(options.video);
                    if (discovered.size() >= 2) {
                        options.videos = std::move(discovered);
                        options.video = options.videos.front();
                    }
                }
            }
        }
        if (!options.packed_fisheye && !options.assume_equirectangular) {
            if (!options.videos.empty()) {
                const bool had_multiple_inputs = options.videos.size() > 1;
                options.videos = resolveRecordingVideoPaths(options.videos, options.camera_vendor);
                options.video = options.videos.front();
                if (had_multiple_inputs && options.videos.size() == 1)
                    options.videos.clear();
            } else {
                options.video = resolveRecordingVideoPaths({options.video}, options.camera_vendor).front();
            }
        }
        if (options.processing_width < 640 || options.processing_width > 2560 || !std::isfinite(options.target_fps) || options.target_fps < 1 || options.target_fps > 60)
            throw std::invalid_argument("Tracking width must be 640-2560 and frame rate 1-60");
        if (options.rig_face_size < 256 || options.rig_face_size > 1536)
            throw std::invalid_argument("Rig depth face size must be between 256 and 1536");
        if (options.decoder != "auto" && options.decoder != "software" && options.decoder != "nvdec")
            throw std::invalid_argument("Unknown video decoder");
        if (options.color_matrix != "legacy" && options.color_matrix != "bt601" && options.color_matrix != "bt709")
            throw std::invalid_argument("Unknown color matrix");
        io::video::validateVideoColorOptions(options.color);
        if (!std::isfinite(options.final_sparse_ba_budget_seconds) || options.final_sparse_ba_budget_seconds < 0 ||
            options.final_sparse_ba_budget_seconds > 600)
            throw std::invalid_argument("Final sparse BA budget must be 0-600 seconds");
        if (!std::isfinite(options.sparse_publish_interval) || options.sparse_publish_interval < 0)
            throw std::invalid_argument("Sparse publish interval must be finite and nonnegative");
        if (options.parallel_submap_workers < 0 || options.parallel_submap_workers > 4)
            throw std::invalid_argument("parallel_submap_workers must be between 0 (auto) and 4");
        bool positional_rig = false;
        std::optional<MultiCameraRigOptions> multi_rig;
        if (options.assume_equirectangular &&
            (options.packed_fisheye || options.videos.size() > 1 || !options.calibration.empty() ||
             !core::native_fs::is_regular_file(options.video)))
            throw std::invalid_argument(LOC("capture.err_panorama_source"));
        if (options.packed_fisheye) {
            const auto& packed_path = options.videos.empty() ? options.video : options.videos.front();
            if (options.videos.size() > 1 || !core::native_fs::is_regular_file(packed_path))
                throw std::invalid_argument(LOC("capture.packed_bad_source"));
        } else if (!options.assume_equirectangular) {
            multi_rig = resolveMultiCameraRigCalibration(
                options.calibration, options.videos.empty() ? std::vector{options.video} : options.videos, &positional_rig);
            if (multi_rig && (options.range.in_time > 0.0 || options.range.out_time >= 0.0 || !options.range.excluded_spans.empty()))
                throw std::invalid_argument(LOC("capture.err_rig_range"));
            if (positional_rig)
                LOG_WARN("Rig camera names do not identify the videos. Pairing cameras and videos in input order ({})",
                         multi_rig->source);
        }
        const auto configured_camera_directory = options.camera_image_directory;
        applyTrackingSessionOptions(options);
        if (snapshot()->running)
            throw std::runtime_error("Stop the current tracking session first");
        stop();
        {
            std::lock_guard lock(impl_->mutex);
            impl_->timings.clear();
            impl_->depth_result.reset();
            impl_->viewport_poses.clear();
            impl_->viewport_queue_overflows = 0;
            impl_->depth_updates = 0;
            impl_->learned_depth_refinement_attempts = 0;
            impl_->learned_depth_refinement_skipped = 0;
            impl_->stale_depth_results = 0;
            impl_->depth_pending = 0;
            impl_->final_drain_signal.store(0);
            impl_->final_drain_interrupt_ns.store(0);
            impl_->depth_dependency_version_matches = 0;
            impl_->depth_dependency_version_failures = 0;
            impl_->depth_failure.clear();
            impl_->last_completed_depth_map_version = 0;
            impl_->consumed_surface_revision = 0;
            impl_->consumed_surface_ns = 0;
            impl_->source_epoch_ns = 0;
            impl_->paused = false;
            impl_->followed_submap_index.store(-1, std::memory_order_relaxed);
            impl_->follow_change_seq.store(0, std::memory_order_relaxed);
            impl_->pause_started_ns = 0;
            impl_->source_pause_total_ns = 0;
            impl_->on_update = options.on_update;
            impl_->last_options = options;
            impl_->last_options.capture_source.reset();
        }
        {
            std::lock_guard cache_lock(impl_->sharpness_cache_mutex);
            impl_->sharpness_cache.clear();
        }
        Snapshot opening;
        opening.running = true;
        opening.phase = SlamPhase::Opening;
        opening.state = "Opening";
        impl_->publish(opening);
        impl_->worker = std::jthread([this, options, multi_rig = std::move(multi_rig), configured_camera_directory](std::stop_token token) {
            impl_->run(options, multi_rig, configured_camera_directory, token);
        });
    }
    void Session::pause(bool paused) {
        std::function<void()> on_update;
        {
            std::lock_guard lock(impl_->mutex);
            if (!impl_->latest->running)
                return;
            if (impl_->paused.load(std::memory_order_seq_cst) == paused)
                return;
            const auto changed_ns = SessionRunner::ns();
            if (paused)
                impl_->pause_started_ns = changed_ns;
            else if (impl_->pause_started_ns) {
                const auto duration = changed_ns - impl_->pause_started_ns;
                if (impl_->source_epoch_ns.load(std::memory_order_seq_cst))
                    impl_->source_pause_total_ns.fetch_add(duration, std::memory_order_seq_cst);
                impl_->pause_started_ns = 0;
            }
            impl_->paused.store(paused, std::memory_order_seq_cst);
            auto updated = std::make_shared<Snapshot>(*impl_->latest);
            updated->paused = paused;
            ++updated->revision;
            impl_->latest = std::move(updated);
            on_update = impl_->on_update;
        }
        impl_->condition.notify_all();
        if (on_update)
            on_update();
    }
    void Session::setFollowedSubmap(const int chunk_index) {
        const int normalized = chunk_index < 0 ? -1 : chunk_index;
        impl_->followed_submap_index.store(normalized, std::memory_order_relaxed);
        impl_->follow_change_seq.fetch_add(1, std::memory_order_relaxed);
        std::function<void(int)> handler;
        {
            std::lock_guard lock(impl_->follow_handler_mutex);
            handler = impl_->completed_follow_handler;
        }
        if (handler)
            handler(normalized);
    }
    int Session::followedSubmap() const noexcept {
        return impl_->followed_submap_index.load(std::memory_order_relaxed);
    }
    void Session::stop() {
        if (impl_->worker.joinable()) {
            impl_->worker.request_stop();
            impl_->condition.notify_all();
            impl_->worker.join();
        }
    }
    bool Session::interruptFinalDrain(int signal) {
        std::lock_guard lock(impl_->mutex);
        uint64_t expected = 0;
        if (signal > 0 && impl_->final_drain_interrupt_ns.compare_exchange_strong(expected, SessionRunner::ns()))
            impl_->final_drain_signal.store(signal);
        return impl_->latest->state == "Draining depth";
    }
    std::shared_ptr<const Snapshot> Session::depthSnapshot() const {
        std::lock_guard lock(impl_->mutex);
        return impl_->depth_result;
    }
    std::shared_ptr<const Snapshot> Session::snapshot() const {
        std::lock_guard lock(impl_->mutex);
        return impl_->latest;
    }
    uint64_t Session::poseRevision() const {
        std::lock_guard lock(impl_->mutex);
        return impl_->latest ? impl_->latest->pose_revision : 0;
    }
    std::vector<CovisibilityKeyframe> Session::covisibility() const {
        const auto state = snapshot();
        std::vector<CovisibilityKeyframe> rows;
        if (state && state->covisibility) {
            rows.reserve(state->covisibility->size());
            state->covisibility->from(0, [&](uint64_t, const CovisibilityRow* row, uint64_t) {
                if (row)
                    rows.push_back(row->materialized());
            });
        }
        return rows;
    }
    namespace {
        CameraSample sampleMetadata(const CameraSample& camera) {
            CameraSample sample = camera;
            sample.image_rgb = {};
            sample.physical_rgb = {};
            sample.depth_valid_mask = {};
            sample.depth_anchors = {};
            return sample;
        }
    } // namespace

    void patchKeyframeSamples(Snapshot& state, std::vector<CameraSample> changed) {
        if (changed.empty())
            return;
        auto next = state.keyframe_samples ? std::make_shared<KeyframeSampleSnapshot>(*state.keyframe_samples)
                                           : std::make_shared<KeyframeSampleSnapshot>();
        const uint64_t revision = next->revision + 1;
        const uint64_t pose_revision = state.pose_revision + 1;
        bool poses_changed = false;
        for (auto& sample : changed) {
            const uint64_t key = sample.pair_index * 2 + sample.lens_index;
            const auto* old = next->samples.find(key);
            const bool pose_changed = !old || old->rotation != sample.rotation || old->center != sample.center;
            const bool metadata_changed = pose_changed || old->is_slam_keyframe != sample.is_slam_keyframe ||
                                          old->nearest_slam_pair_index != sample.nearest_slam_pair_index ||
                                          old->image_path != sample.image_path;
            sample.pose_revision = pose_changed ? pose_revision : old->pose_revision;
            sample.sample_revision = metadata_changed ? revision : old->sample_revision;
            poses_changed |= pose_changed;
            if (metadata_changed)
                next->revision = revision;
            // Buffer eviction changes storage, not the public metadata cursor.
            next->samples.upsert(key, std::move(sample), metadata_changed ? revision : old->sample_revision);
        }
        state.keyframe_samples = std::move(next);
        if (poses_changed)
            state.pose_revision = pose_revision;
    }

    void updateKeyframeSamples(Snapshot& state, std::vector<CameraSample> samples) {
        if (!state.keyframe_samples)
            state.keyframe_samples = std::make_shared<KeyframeSampleSnapshot>();
        patchKeyframeSamples(state, std::move(samples));
    }

    void patchCovisibilityEdges(Snapshot& state, const std::vector<CovisibilityEdgeChanges>& changed,
                                const std::vector<uint64_t>& removed_pairs) {
        if (changed.empty() && removed_pairs.empty())
            return;
        auto next = state.covisibility ? std::make_shared<RevisionedBuffer<CovisibilityRow>>(*state.covisibility)
                                       : std::make_shared<RevisionedBuffer<CovisibilityRow>>();
        const uint64_t revision = state.covisibility_revision + 1;
        bool modified = false;
        for (const auto pair : removed_pairs) {
            if (next->find(pair)) {
                next->erase(pair, revision);
                modified = true;
            }
        }
        for (const auto& change : changed) {
            const auto* old = next->find(change.pair_index);
            CovisibilityRow row = old ? *old : CovisibilityRow{};
            bool row_changed = !old || old->timestamp != change.timestamp || old->slam_keyframe_id != change.slam_keyframe_id;
            row.pair_index = change.pair_index;
            row.timestamp = change.timestamp;
            row.slam_keyframe_id = change.slam_keyframe_id;
            if (change.complete) {
                std::unordered_set<uint64_t> retained;
                for (const auto& edge : change.neighbours)
                    if (edge.shared_landmarks)
                        retained.insert(edge.pair_index);
                if (old)
                    old->neighbours.from(0, [&](uint64_t pair, const CovisibilityNeighbour* edge, uint64_t) {
                        if (edge && !retained.contains(pair)) {
                            row.neighbours.erase(pair, revision);
                            row_changed = true;
                        }
                    });
            }
            for (const auto& edge : change.neighbours) {
                const auto* previous = row.neighbours.find(edge.pair_index);
                if (!edge.shared_landmarks) {
                    if (previous) {
                        row.neighbours.erase(edge.pair_index, revision);
                        row_changed = true;
                    }
                } else if (!previous || *previous != edge) {
                    row.neighbours.upsert(edge.pair_index, edge, revision);
                    row_changed = true;
                }
            }
            if (row_changed) {
                next->upsert(change.pair_index, std::move(row), revision);
                modified = true;
            }
        }
        if (modified) {
            state.covisibility = std::move(next);
            state.covisibility_revision = revision;
        }
    }

    void patchCovisibility(Snapshot& state, std::vector<CovisibilityKeyframe> changed,
                           const std::vector<uint64_t>& removed_pairs) {
        std::vector<CovisibilityEdgeChanges> edges;
        edges.reserve(changed.size());
        for (auto& row : changed)
            edges.push_back({row.pair_index, row.timestamp, row.slam_keyframe_id, std::move(row.neighbours), true});
        patchCovisibilityEdges(state, edges, removed_pairs);
    }

    void updateCovisibility(Snapshot& state, std::shared_ptr<const std::vector<CovisibilityKeyframe>> rows) {
        std::unordered_set<uint64_t> retained;
        for (const auto& row : *rows)
            retained.insert(row.pair_index);
        std::vector<uint64_t> removed;
        if (state.covisibility)
            state.covisibility->from(0, [&](uint64_t pair, const CovisibilityRow* row, uint64_t) {
                if (row && !retained.contains(pair))
                    removed.push_back(pair);
            });
        patchCovisibility(state, *rows, removed);
    }

    CovisibilityChanges Session::covisibilityChanges(uint64_t since_revision) const {
        const auto state = snapshot();
        CovisibilityChanges result;
        if (!state)
            return result;
        result.revision = state->covisibility_revision;
        if (state->covisibility)
            state->covisibility->changesSince(since_revision, [&](uint64_t pair, const CovisibilityRow* row, uint64_t) {
                if (row)
                    result.keyframes.push_back(row->materialized());
                else
                    result.removed_pair_indices.push_back(pair);
            });
        return result;
    }

    std::vector<CameraSample> Session::keyframeSamples(uint64_t since_pair_index) const {
        const auto state = snapshot();
        std::vector<CameraSample> samples;
        if (!state)
            return samples;
        if (state->keyframe_samples) {
            if (since_pair_index > UINT64_MAX / 2)
                return samples;
            state->keyframe_samples->samples.from(since_pair_index * 2, [&](uint64_t, const CameraSample* sample, uint64_t) {
                if (sample)
                    samples.push_back(sampleMetadata(*sample));
            });
            return samples;
        }
        for (const auto& camera : state->cameras) {
            if (camera.id == UINT32_MAX || camera.id == UINT32_MAX - 1 || camera.pair_index < since_pair_index)
                continue;
            samples.push_back(sampleMetadata(camera));
        }
        return samples;
    }

    KeyframeSampleChanges Session::keyframeSampleChanges(uint64_t since_revision) const {
        const auto state = snapshot();
        KeyframeSampleChanges result;
        if (!state || !state->keyframe_samples)
            return result;
        const auto& published = *state->keyframe_samples;
        result.revision = published.revision;
        published.samples.changesSince(since_revision, [&](uint64_t, const CameraSample* sample, uint64_t) {
            if (sample)
                result.samples.push_back(sampleMetadata(*sample));
        });
        return result;
    }
    std::vector<FrameTiming> Session::frameTimings() const {
        std::lock_guard lock(impl_->mutex);
        return impl_->timings;
    }
    std::vector<LiveCameraUpdate> Session::takeViewportPoses(size_t through_frame) const {
        std::vector<LiveCameraUpdate> result;
        std::lock_guard lock(impl_->mutex);
        while (!impl_->viewport_poses.empty() && impl_->viewport_poses.front().frame <= through_frame) {
            result.push_back(impl_->viewport_poses.front());
            impl_->viewport_poses.pop_front();
        }
        return result;
    }
    void Session::recordViewportConsumption(size_t frame, size_t batch_size, uint64_t publish_started_ns,
                                            uint64_t sparse_finished_ns, uint64_t surface_finished_ns) const {
        const auto consumed = SessionRunner::ns();
        std::lock_guard lock(impl_->mutex);
        if (frame && frame <= impl_->timings.size()) {
            auto& timing = impl_->timings[frame - 1];
            if (!timing.viewport_consumed_ns) {
                timing.viewport_consumed_ns = consumed;
                timing.viewport_batch_size = batch_size;
                timing.viewport_publish_started_ns = publish_started_ns;
                timing.viewport_sparse_finished_ns = sparse_finished_ns;
                timing.viewport_surface_finished_ns = surface_finished_ns;
            }
        }
    }
    void Session::recordSurfaceConsumption(uint64_t revision) const {
        const auto consumed = SessionRunner::ns();
        std::lock_guard lock(impl_->mutex);
        if (revision == 0)
            return;
        if (revision > impl_->consumed_surface_revision) {
            impl_->consumed_surface_revision = revision;
            impl_->consumed_surface_ns = consumed;
        }
    }
    DatasetFrameProposal Session::proposeDatasetKeyframes(
        const DatasetFrameSelectionOptions& options) const {
        const auto state = snapshot();
        if (!state)
            return {};
        return impl_->runCachedProposal(*state, options).first;
    }
    std::vector<CameraSample> Session::datasetCandidateCameras(
        const bool use_tracked_trajectory) const {
        const auto state = snapshot();
        if (!state)
            return {};
        return collectDatasetCandidateCameras(*state, use_tracked_trajectory);
    }
    void Session::exportColmap(const std::filesystem::path& output_dir,
                               size_t max_points,
                               const DatasetFrameSelectionOptions& frame_selection,
                               const DatasetExportOptions& options,
                               std::vector<core::param::CameraMaskSpec>* out_camera_masks) const {
        const auto state = snapshot();
        if (!state)
            throw std::runtime_error("No SLAM snapshot available to export");
        std::unordered_map<uint32_t, float> cache_copy;
        if (frame_selection.enabled) {
            if (options.progress)
                options.progress(DatasetExportPhase::Preparing, 0, 0);
            cache_copy = impl_->runCachedProposal(*state, frame_selection, options.progress).second;
        }
        exportColmapDataset(*state, output_dir, max_points, frame_selection,
                            frame_selection.enabled ? &cache_copy : nullptr, options, out_camera_masks);
    }
    Session::InMemoryDatasetResult Session::buildInMemoryDataset(
        const std::filesystem::path& image_cache_dir,
        const size_t max_points,
        const DatasetFrameSelectionOptions& frame_selection,
        const DatasetExportProgress& progress,
        const bool persist_dataset,
        const std::optional<glm::dmat4>& output_transform) const {
        const auto state = snapshot();
        if (!state)
            throw std::runtime_error("No SLAM snapshot available for in-memory handoff");
        PointCloudPruneOptions prune_opts;
        prune_opts.target_max_points = max_points;
        std::unordered_map<uint32_t, float> cache_copy;
        if (frame_selection.enabled) {
            if (progress)
                progress(DatasetExportPhase::Preparing, 0, 0);
            cache_copy = impl_->runCachedProposal(*state, frame_selection, progress).second;
        }
        auto built = buildLoadedSceneFromSnapshot(*state, image_cache_dir, prune_opts, frame_selection,
                                                  frame_selection.enabled ? &cache_copy : nullptr, progress, persist_dataset,
                                                  output_transform);
        return InMemoryDatasetResult{
            .load_result = std::move(built.load_result),
            .camera_count = built.camera_count,
            .point_count = built.point_count,
            .mask_count = built.mask_count,
            .staging_root = std::move(built.staging_root),
            .camera_masks = std::move(built.camera_masks),
        };
    }

    lfs::Result<std::shared_ptr<const CaptureMaskSpec>>
    buildSlamCaptureMasks(const Options& options,
                          const std::span<const core::param::CameraMaskSpec> camera_masks) {
        using MaskResult = lfs::Result<std::shared_ptr<const CaptureMaskSpec>>;
        const auto fail = [](std::string message) -> MaskResult {
            return lfs::make_error({
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::IO,
                .user_message = std::move(message),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        };
        if (camera_masks.empty())
            return std::shared_ptr<const CaptureMaskSpec>{};

        try {
            std::vector<std::filesystem::path> videos;
            std::filesystem::path video = options.video;
            if (!options.videos.empty()) {
                for (const auto& entry : options.videos) {
                    std::error_code ec;
                    if (core::native_fs::is_directory(entry, ec)) {
                        auto discovered = core::discover_slam_video_files(entry);
                        if (discovered.empty())
                            return fail("No video files found in directory");
                        videos.insert(videos.end(), discovered.begin(), discovered.end());
                    } else if (core::native_fs::is_regular_file(entry, ec)) {
                        videos.push_back(entry);
                    } else {
                        return fail("Choose existing video files for multi-video SLAM");
                    }
                }
                if (videos.empty())
                    return fail("Choose at least one existing video file");
                video = videos.front();
            } else {
                std::error_code resolve_ec;
                if (core::native_fs::is_directory(video, resolve_ec)) {
                    if (const auto resolved = core::resolve_slam_capture_path(video);
                        resolved && *resolved != video) {
                        video = *resolved;
                    } else {
                        auto discovered = core::discover_slam_video_files(video);
                        if (discovered.size() >= 2) {
                            videos = std::move(discovered);
                            video = videos.front();
                        }
                    }
                }
            }
            if (!options.packed_fisheye && !options.assume_equirectangular) {
                if (!videos.empty()) {
                    const bool had_multiple = videos.size() > 1;
                    videos = resolveRecordingVideoPaths(videos, options.camera_vendor);
                    video = videos.front();
                    if (had_multiple && videos.size() == 1)
                        videos.clear();
                } else if (!video.empty()) {
                    video = resolveRecordingVideoPaths({video}, options.camera_vendor).front();
                }
            }

            const std::vector<std::filesystem::path> candidate_videos =
                videos.empty() ? std::vector<std::filesystem::path>{video} : videos;

            size_t lens_count = 1;
            std::vector<std::string> lens_names;
            std::vector<std::filesystem::path> lens_paths;
            std::vector<bool> active_lenses;

            if (options.assume_equirectangular) {
                lens_count = 1;
                lens_names = {"equirectangular"};
            } else if (options.packed_fisheye) {
                lens_count = 2;
                lens_names = {"lens0", "lens1"};
            } else if (const auto multi_rig = resolveMultiCameraRigCalibration(
                           options.calibration, candidate_videos)) {
                lens_count = multi_rig->sensors.size();
                lens_names.reserve(lens_count);
                active_lenses.reserve(lens_count);
                for (size_t i = 0; i < lens_count; ++i) {
                    lens_names.push_back(multi_rig->sensors[i].name);
                    active_lenses.push_back(multi_rig->uses_sensor(i));
                }
                lens_paths = candidate_videos;
            } else if (isTersusMvpS1Capture(video)) {
                const auto cap = loadTersusMvpS1Capture(video);
                const auto summary = io::readMcapSummary(cap.mcap_path);
                lens_count = cap.cameras.size();
                lens_names.reserve(lens_count);
                active_lenses.reserve(lens_count);
                for (const auto& c : cap.cameras) {
                    lens_names.push_back(c.name);
                    const auto cid = summary.findChannelByTopic(c.topic);
                    const bool recorded =
                        cid.has_value() &&
                        (summary.channel_message_counts.empty() || summary.channelMessageCount(*cid) > 0);
                    active_lenses.push_back(recorded);
                }
            } else if (isImageSequenceDirectory(video)) {
                const auto seq = discoverImageSequence(video);
                lens_count = seq.tracks.size();
                lens_names.reserve(lens_count);
                lens_paths.reserve(lens_count);
                for (const auto& t : seq.tracks) {
                    lens_names.push_back(t.name);
                    lens_paths.push_back(t.directory);
                }
            } else {
                const auto meta = readRecordingMetadata(video, options.camera_vendor);
                if (meta.report.contains("video_tracks") && meta.report.at("video_tracks").is_array() &&
                    !meta.report.at("video_tracks").empty()) {
                    const auto& tracks = meta.report.at("video_tracks");
                    lens_count = tracks.size();
                    lens_names.reserve(lens_count);
                    for (const auto& tr : tracks)
                        lens_names.push_back(tr.value("name", std::string{}));
                }
                if (lens_count == 1 && candidate_videos.size() == 1)
                    lens_paths = candidate_videos;
            }

            if (lens_count == 0 || lens_count > CaptureMaskSpec::kMaxMaskLenses) {
                return fail(std::format(
                    "Unsupported SLAM capture lens count {}", lens_count));
            }
            if (active_lenses.empty())
                active_lenses.assign(lens_count, true);
            const bool any_active_lens = std::ranges::any_of(active_lenses, [](const bool v) { return v; });
            if (!any_active_lens) {
                return fail("SLAM capture has no active recorded camera channels");
            }

            CaptureMaskSpec mask_spec;
            mask_spec.ensureLensCount(lens_count);
            for (const auto& cm : camera_masks) {
                if (cm.camera.empty()) {
                    for (size_t lens = 0; lens < lens_count; ++lens) {
                        if (!active_lenses[lens])
                            continue;
                        if (!mask_spec.addStaticLensMaskFromFile(lens, cm.file)) {
                            return fail(std::format(
                                "Failed to load camera mask '{}' for SLAM lens {}",
                                core::path_to_utf8(cm.file), lens));
                        }
                    }
                } else {
                    const auto target = resolveSlamCameraMaskTarget(cm.camera, lens_count, lens_names, lens_paths);
                    if (!target) {
                        return fail(std::format(
                            "Camera mask '{}': {}",
                            core::path_to_utf8(cm.file.filename()), target.error().user_message()));
                    }
                    if (!active_lenses[*target]) {
                        return fail(std::format(
                            "Camera mask '{}': SLAM camera '{}' (lens {}) is not active or recorded in this capture",
                            core::path_to_utf8(cm.file.filename()), cm.camera, *target));
                    }
                    if (!mask_spec.addStaticLensMaskFromFile(*target, cm.file)) {
                        return fail(std::format(
                            "Failed to load camera mask '{}' for SLAM lens {}",
                            core::path_to_utf8(cm.file), *target));
                    }
                }
            }
            return mask_spec.snapshot();
        } catch (const std::exception& e) {
            // LFS-CENSUS-OK(empty-catch): translate probe exception into typed lfs::Result error
            return fail(std::format("Failed to resolve SLAM camera masks: {}", e.what()));
        }
    }
} // namespace lfs::slam
